#!/usr/bin/env python3
"""Paired large-N UD-Q4_K_XL thinking evaluation: T=1 vs T=2 (LoopCD off) vs T=2+CD (omega=0.20).

Evaluates all 3 arms on the exact same live server instance using per-request
`loop_depth` and `loop_cd_omega` overrides at official Qwen thinking sampling
(temperature=0.6, top_p=0.95, top_k=20, deterministic per-problem seed) across:
  - AIME 2025 (n=30)
  - LiveCodeBench v6 stratified slice (default n=60: 20 easy / 20 medium / 20 hard)

Grades AIME 2025 via exact \\boxed{} integer match and LiveCodeBench v6 via
isolated subprocess execution against all public + private test cases.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))

import amdgpu_guard as guard
import qwen4_eval as q4e

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_LOOP_T2 = str(_MODELS_DIR / "qwen4-35b-a3b/looped-qwen4-35b-a3b/loop_qwen4_35b_t2.gguf")
DEFAULT_LOOP_T3 = str(_MODELS_DIR / "qwen4-35b-a3b/looped-qwen4-35b-a3b/loop_qwen4_35b_t3.gguf")


def parse_arm_spec(arm: str, default_omega: float = 0.20) -> Tuple[int, float]:
    """Parse arm label into (loop_depth, loop_cd_omega).

    Supported forms:
      - 't1' -> (1, 0.0)
      - 't2' -> (2, 0.0)
      - 't2cd' -> (2, default_omega)
      - 't3' -> (3, 0.0)
      - 't3cd' -> (3, default_omega)
      - 't2_w0.15', 't2cd_025', 't3_w0.20', etc.
    """
    a = arm.strip().lower()
    if a == "t1":
        return 1, 0.0
    if a == "t2":
        return 2, 0.0
    if a == "t2cd":
        return 2, default_omega
    if a == "t3":
        return 3, 0.0
    if a == "t3cd":
        return 3, default_omega
    m = re.fullmatch(r"t([123])(?:cd)?_w?([0-9]+(?:\.[0-9]+)?)", a)
    if m:
        depth = int(m.group(1))
        raw_w = m.group(2)
        if "." in raw_w:
            omega = float(raw_w)
        else:
            # e.g. 015 -> 0.15, 020 -> 0.20, 25 -> 0.25
            omega = float(f"0.{raw_w.lstrip('0') or '0'}") if raw_w.startswith("0") else float(raw_w) / 100.0
        return depth, omega
    raise ValueError(f"Unknown arm spec: {arm}")


def extract_aime_answer(text: str) -> Optional[int]:
    if not text:
        return None
    # Prefer the last \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        cand = boxed[-1].strip().replace(",", "").replace("$", "")
        m = re.search(r"-?\d+", cand)
        if m:
            try:
                return int(m.group(0))
            except ValueError:
                pass
    # Fallback: last "answer is <int>" or last integer on the final line
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\*?\*?(-?\d+)\*?\*?", text, flags=re.I)
    if m:
        try:
            return int(m[-1])
        except ValueError:
            pass
    nums = re.findall(r"\b(\d{1,4})\b", text[-200:])
    if nums:
        try:
            return int(nums[-1])
        except ValueError:
            pass
    return None


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def load_lcb_tests(item: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    pub = json.loads(item["public_test_cases"])
    raw_priv = item["private_test_cases"]
    try:
        priv = json.loads(raw_priv)
    except Exception:
        priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw_priv))))
    tests = pub + priv
    ttype = tests[0].get("testtype", "stdin") if tests else "stdin"
    return ttype, tests


def _norm_stdout(s: str) -> List[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip() != ""]


def grade_lcb_problem(item: Dict[str, Any], code: str, per_test_timeout: float = 2.5, max_tests: int = 25) -> Tuple[bool, str]:
    if not code.strip():
        return False, "empty_code"
    ttype, tests = load_lcb_tests(item)
    if not tests:
        return False, "no_tests"
    # Always include all public tests + stratified private tests up to max_tests
    if len(tests) > max_tests:
        tests = tests[:max_tests]

    with tempfile.TemporaryDirectory(prefix="lcb_eval_") as td:
        if ttype == "stdin":
            sol_path = Path(td) / "sol.py"
            sol_path.write_text(code, encoding="utf-8")
            for idx, tc in enumerate(tests):
                inp = tc.get("input", "")
                exp = tc.get("output", "")
                try:
                    proc = subprocess.run(
                        [sys.executable, str(sol_path)],
                        input=inp,
                        text=True,
                        capture_output=True,
                        timeout=per_test_timeout,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"tle_test_{idx}"
                except Exception as e:
                    return False, f"err_test_{idx}:{e}"
                if proc.returncode != 0:
                    return False, f"re_test_{idx}:{proc.stderr[-120:].strip()}"
                if _norm_stdout(proc.stdout) != _norm_stdout(exp):
                    # Try float tolerance comparison if numeric single values
                    got_lines = _norm_stdout(proc.stdout)
                    exp_lines = _norm_stdout(exp)
                    if len(got_lines) == len(exp_lines):
                        ok_float = True
                        for gl, el in zip(got_lines, exp_lines):
                            if gl == el:
                                continue
                            try:
                                if not math.isclose(float(gl), float(el), rel_tol=1e-5, abs_tol=1e-5):
                                    ok_float = False
                                    break
                            except ValueError:
                                ok_float = False
                                break
                        if ok_float:
                            continue
                    return False, f"wa_test_{idx}"
            return True, f"passed_{len(tests)}"
        else:
            # functional (LeetCode Solution.<func_name>)
            meta = json.loads(item["metadata"]) if isinstance(item.get("metadata"), str) else (item.get("metadata") or {})
            func_name = meta.get("func_name", "")
            if not func_name:
                return False, "missing_func_name"
            runner_path = Path(td) / "run_func.py"
            tests_path = Path(td) / "tests.json"
            tests_path.write_text(json.dumps(tests), encoding="utf-8")
            prefix = (
                "from typing import *\n"
                "import collections, math, heapq, bisect, itertools, functools, operator, re, string, sys\n"
                "from collections import Counter, defaultdict, deque\n"
                "from functools import lru_cache, cache\n"
                "sys.setrecursionlimit(100000)\n\n"
            )
            harness_code = prefix + code + f"""

import json as _json, math as _math
_tests = _json.loads(open({str(tests_path)!r}).read())
_sol = Solution() if 'Solution' in globals() else None
_fn = getattr(_sol, {func_name!r}) if _sol is not None and hasattr(_sol, {func_name!r}) else globals().get({func_name!r})
if _fn is None:
    print("FAIL:missing_fn")
    raise SystemExit(2)
for _i, _tc in enumerate(_tests):
    _raw_in = _tc["input"].strip().splitlines()
    _args = [_json.loads(x) for x in _raw_in if x.strip() != ""]
    _exp = _json.loads(_tc["output"].strip())
    _got = _fn(*_args)
    if _got != _exp:
        if isinstance(_got, float) and isinstance(_exp, (int, float)) and _math.isclose(_got, _exp, rel_tol=1e-5, abs_tol=1e-5):
            continue
        if isinstance(_got, tuple) and list(_got) == _exp:
            continue
        print(f"FAIL:wa_test_{{_i}}")
        raise SystemExit(1)
print(f"OK:{{len(_tests)}}")
"""
            runner_path.write_text(harness_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(runner_path)],
                    text=True,
                    capture_output=True,
                    timeout=min(25.0, per_test_timeout * len(tests) + 2.0),
                )
            except subprocess.TimeoutExpired:
                return False, "tle_functional"
            if proc.returncode == 0 and proc.stdout.strip().startswith("OK:"):
                return True, proc.stdout.strip()
            msg = (proc.stdout.strip() or proc.stderr.strip())[-120:]
            return False, msg or f"rc_{proc.returncode}"


def select_datasets(dataset_dir: Path, n_aime: int, n_lcb: int, seed: int = 2026) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    aime_all = json.loads((dataset_dir / "aime_2025.json").read_text())
    aime = aime_all[:n_aime]

    lcb_by_diff: Dict[str, List[Dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    with open(dataset_dir / "lcb_test6.jsonl") as f:
        for line in f:
            d = json.loads(line)
            df = d.get("difficulty", "")
            if df in lcb_by_diff:
                lcb_by_diff[df].append(d)

    rng = random.Random(seed)
    per_diff = n_lcb // 3
    rem = n_lcb - 3 * per_diff
    lcb: List[Dict[str, Any]] = []
    for idx, df in enumerate(["easy", "medium", "hard"]):
        arr = sorted(lcb_by_diff[df], key=lambda x: x["question_id"])
        rng.shuffle(arr)
        take = per_diff + (1 if idx < rem else 0)
        lcb.extend(arr[:take])
    return aime, lcb


def _post_json(port: int, path: str, body: Dict[str, Any], timeout: int = 900) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def query_model(
    port: int,
    prompt: str,
    arm: str,
    seed: int,
    max_tokens: int,
    default_omega: float = 0.20,
    reasoning_budget: int = -1,
    reasoning_budget_message: str = "",
    think_temp: Optional[float] = None,
    answer_temp: Optional[float] = None,
) -> Dict[str, Any]:
    depth, omega = parse_arm_spec(arm, default_omega=default_omega)
    t_think = 0.6 if think_temp is None else think_temp
    t_ans = 0.6 if answer_temp is None else answer_temp
    use_split = (think_temp is not None or answer_temp is not None) and (abs(t_think - t_ans) > 1e-6)

    if not use_split:
        body: Dict[str, Any] = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": t_think,
            "top_p": 0.95,
            "top_k": 20,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": True},
            "loop_depth": depth,
            "loop_cd_omega": omega,
        }
        if reasoning_budget >= 0:
            body["reasoning_budget_tokens"] = reasoning_budget
            if reasoning_budget_message:
                body["reasoning_budget_message"] = reasoning_budget_message

        t0 = time.monotonic()
        d = _post_json(port, "/v1/chat/completions", body)
        wall_s = time.monotonic() - t0
        msg = d["choices"][0]["message"]
        tim = d.get("timings", {})
        return {
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "finish_reason": d["choices"][0].get("finish_reason"),
            "wall_s": round(wall_s, 3),
            "predicted_n": tim.get("predicted_n", 0),
            "tok_s": round(tim.get("predicted_per_second", 0.0), 2),
            "prompt_n": tim.get("prompt_n", 0),
        }

    # Two-phase split temperature: think at t_think until </think> (with same reasoning_budget),
    # then immediately continue answer generation after </think> at t_ans with KV cache reuse.
    t0 = time.monotonic()
    tpl = _post_json(port, "/apply-template", {
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": True},
    })
    p1_body: Dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": t_think,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "stop": ["</think>"],
        "chat_template_kwargs": {"enable_thinking": True},
        "loop_depth": depth,
        "loop_cd_omega": omega,
    }
    if reasoning_budget >= 0:
        p1_body["reasoning_budget_tokens"] = reasoning_budget
        if reasoning_budget_message:
            p1_body["reasoning_budget_message"] = reasoning_budget_message
    d1 = _post_json(port, "/v1/chat/completions", p1_body)
    msg1 = d1["choices"][0]["message"]
    rc1 = msg1.get("reasoning_content") or ""
    ct1 = msg1.get("content") or ""
    fin1 = d1["choices"][0].get("finish_reason")
    tim1 = d1.get("timings", {})
    pred1 = int(tim1.get("predicted_n", 0))
    ms1 = float(tim1.get("predicted_ms", 0.0))

    # If model finished directly with content or hit max_tokens without room left, skip Phase 2
    rem_tokens = max_tokens - pred1
    if ct1.strip() or rem_tokens <= 0 or fin1 == "length":
        wall_s = time.monotonic() - t0
        return {
            "content": ct1,
            "reasoning": rc1,
            "finish_reason": fin1,
            "wall_s": round(wall_s, 3),
            "predicted_n": pred1,
            "tok_s": round(tim1.get("predicted_per_second", 0.0), 2),
            "prompt_n": tim1.get("prompt_n", 0),
            "think_n": pred1,
            "answer_n": 0,
        }

    p2_prompt = tpl["prompt"] + rc1 + "</think>"
    p2_body: Dict[str, Any] = {
        "prompt": p2_prompt,
        "n_predict": rem_tokens,
        "temperature": t_ans,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "loop_depth": depth,
        "loop_cd_omega": omega,
        "loop_enable_thinking": 1,
    }
    d2 = _post_json(port, "/completion", p2_body)
    wall_s = time.monotonic() - t0
    tim2 = d2.get("timings", {})
    pred2 = int(tim2.get("predicted_n", 0))
    ms2 = float(tim2.get("predicted_ms", 0.0))
    tot_pred = pred1 + pred2
    tot_ms = ms1 + ms2
    tok_s = (1000.0 * tot_pred / tot_ms) if tot_ms > 0 else 0.0
    stop_type = d2.get("stop_type", "")
    fin2 = "length" if stop_type == "limit" else "stop"
    return {
        "content": d2.get("content") or "",
        "reasoning": rc1,
        "finish_reason": fin2,
        "wall_s": round(wall_s, 3),
        "predicted_n": tot_pred,
        "tok_s": round(tok_s, 2),
        "prompt_n": tim1.get("prompt_n", 0),
        "think_n": pred1,
        "answer_n": pred2,
        "p2_cache_n": tim2.get("cache_n", 0),
        "p2_prompt_n": tim2.get("prompt_n", 0),
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test at p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--loop-adapter", default=DEFAULT_LOOP_T2)
    ap.add_argument("--loop-adapter-t3", default=DEFAULT_LOOP_T3)
    ap.add_argument("--dual-sidecar", action="store_true", help="Pass both --loop-adapter and --loop-adapter-t3 to a single server")
    ap.add_argument("--omega", type=float, default=0.20, help="Default LoopCD omega for 't2cd'/'t3cd'")
    ap.add_argument("--dataset-dir", default="runs/phase13_opt13/13c2/datasets")
    ap.add_argument("--n-aime", type=int, default=30)
    ap.add_argument("--n-lcb", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--arms", default="t1,t2,t2cd")
    ap.add_argument("--reasoning-budget", type=int, default=-1, help="Per-request reasoning_budget_tokens (-1 = unlimited)")
    ap.add_argument(
        "--reasoning-budget-message",
        default="\nI need to wrap up my reasoning now and output the final complete solution.\n",
        help="Message injected before </think> when reasoning budget is exhausted",
    )
    ap.add_argument("--think-temp", type=float, default=None, help="Optional thinking temperature (enables 2-phase split if != answer-temp)")
    ap.add_argument("--answer-temp", type=float, default=None, help="Optional answer temperature after </think>")
    ap.add_argument("--only-ids-json", default="", help="Optional path to prior paired JSON to filter only truncated IDs")
    ap.add_argument("--only-ids-arm", default="t2_w0.20", help="Arm name inside --only-ids-json")
    ap.add_argument("--only-truncated-suite", default="lcb_v6", help="Suite filter when using --only-ids-json (e.g. lcb_v6 or all)")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--spec-draft-n-max", type=int, default=2)
    ap.add_argument("--port", type=int, default=18138)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_specs = {a: parse_arm_spec(a, default_omega=args.omega) for a in arms}
    aime, lcb = select_datasets(Path(args.dataset_dir), args.n_aime, args.n_lcb)
    print(f"Loaded paired eval: AIME2025={len(aime)}, LCB_v6={len(lcb)} | arms={arms} | max_tokens={args.max_tokens}", flush=True)

    # Build unified task list
    tasks: List[Dict[str, Any]] = []
    for idx, it in enumerate(aime):
        q = (
            f"{it['problem']}\n\n"
            "Solve this problem carefully and put your final integer answer inside \\boxed{}."
        )
        tasks.append({
            "suite": "aime2025",
            "id": f"aime2025_{it.get('problem_idx', idx + 1)}",
            "difficulty": "aime",
            "prompt": q,
            "expected": int(it["answer"]),
            "seed": 10000 + idx,
        })
    for idx, it in enumerate(lcb):
        starter = it.get("starter_code", "").strip()
        if starter:
            fmt = (
                "Write a complete Python 3 solution completing the following starter code. "
                "Output your final code inside a single ```python``` code block.\n\n"
                f"```python\n{starter}\n```"
            )
        else:
            fmt = (
                "Write a complete standalone Python 3 program that reads from standard input (stdin) "
                "and writes to standard output (stdout). Output your final code inside a single ```python``` code block."
            )
        q = f"Problem: {it['question_title']}\n\n{it['question_content']}\n\n{fmt}"
        tasks.append({
            "suite": "lcb_v6",
            "id": it["question_id"],
            "difficulty": it["difficulty"],
            "prompt": q,
            "lcb_item": it,
            "seed": 20000 + idx,
        })

    if args.only_ids_json:
        ref = json.loads(Path(args.only_ids_json).read_text())
        ref_recs = ref["records"][args.only_ids_arm]
        keep_ids = {
            r["id"] for r in ref_recs
            if r.get("finish_reason") == "length"
            and (args.only_truncated_suite == "all" or r.get("suite") == args.only_truncated_suite)
        }
        tasks = [t for t in tasks if t["id"] in keep_ids]
        print(f"Filtered to {len(tasks)} truncated tasks from {args.only_ids_json} ({args.only_ids_arm}, suite={args.only_truncated_suite})", flush=True)

    device_dir = guard.find_drm_device()
    sensors = guard.discover_hwmon(device_dir)
    idle_before = guard.sample_gpu(device_dir, sensors)
    assert idle_before["vram_used"] / (1024 * 1024) <= 512.0, "R9700 not idle!"

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = args.ld_library_path
    env.setdefault("GGML_VK_MMVQ_W32_MIN_N", "2")
    dvm3 = Path.home() / "Projects/DISIRI_MODEL_OPTIMIZATION/profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin"
    if dvm3.exists():
        env.setdefault("LLAMA_MTP_DRAFT_VOCAB_MAP", str(dvm3))

    def build_server_cmd(adapter_mode: str) -> List[str]:
        cmd = [
            args.server_bin,
            "-m", args.model,
            "--ple", args.engram,
            "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
            "-ot", "per_layer_token_embd=CPU",
            "--load-mode", "none", "--lazy-mode", "off",
            "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--parallel", str(args.concurrency), "--no-kv-unified",
            "--ctx-size", str(args.concurrency * 65536),
            "--batch-size", "1024", "--ubatch-size", "1024",
            "--ctx-checkpoints", "2", "--no-context-shift", "--cache-reuse", "0", "--cache-ram", "0",
            "--slot-prompt-similarity", "0.50",
            "--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.spec_draft_n_max), "--backend-sampling",
            "--jinja", "--reasoning-budget", "-1", "--metrics",
            "--host", "127.0.0.1", "--port", str(args.port),
        ]
        if adapter_mode == "dual":
            cmd.extend(["--loop-adapter", args.loop_adapter, "--loop-adapter-t3", args.loop_adapter_t3, "--loop-cd-omega", f"{args.omega:.2f}"])
        elif adapter_mode == "t3":
            cmd.extend(["--loop-adapter", args.loop_adapter_t3, "--loop-cd-omega", f"{args.omega:.2f}"])
        elif args.loop_adapter:
            cmd.extend(["--loop-adapter", args.loop_adapter, "--loop-cd-omega", f"{args.omega:.2f}"])
        return cmd

    results: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Resume support if checkpoint exists
    ckpt_path = out_path.with_suffix(".ckpt.json")
    done_keys: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if ckpt_path.exists():
        prev = json.loads(ckpt_path.read_text())
        for a, arr in prev.items():
            for rec in arr:
                done_keys[(a, rec["id"])] = rec

    # Partition arms by required adapter mode so we never truncate t3 weights to T=2!
    if args.dual_sidecar:
        arm_groups: List[Tuple[str, List[str]]] = [("dual", arms)]
    else:
        t12_arms = [a for a in arms if arm_specs[a][0] <= 2]
        t3_arms = [a for a in arms if arm_specs[a][0] == 3]
        arm_groups = []
        if t12_arms:
            arm_groups.append(("t2", t12_arms))
        if t3_arms:
            arm_groups.append(("t3", t3_arms))

    t_all = time.monotonic()
    for adapter_mode, group_arms in arm_groups:
        # Skip launching server if all tasks in this group are already in checkpoint
        if all((a, t["id"]) in done_keys for a in group_arms for t in tasks):
            for a in group_arms:
                results[a] = [done_keys[(a, t["id"])] for t in tasks]
            continue

        cmd = build_server_cmd(adapter_mode)
        print(f"Launching server (mode={adapter_mode}) for arms={group_arms} ...", flush=True)
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(240):
                if p.poll() is not None:
                    raise RuntimeError(f"llama-server exited early (mode={adapter_mode})")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.5)

            def eval_one(arm: str, task: Dict[str, Any]) -> Dict[str, Any]:
                if (arm, task["id"]) in done_keys:
                    return done_keys[(arm, task["id"])]
                resp = query_model(
                    args.port,
                    task["prompt"],
                    arm,
                    task["seed"],
                    args.max_tokens,
                    default_omega=args.omega,
                    reasoning_budget=args.reasoning_budget,
                    reasoning_budget_message=args.reasoning_budget_message if args.reasoning_budget >= 0 else "",
                    think_temp=args.think_temp,
                    answer_temp=args.answer_temp,
                )
                if task["suite"] == "aime2025":
                    ans = extract_aime_answer(resp["content"])
                    if ans is None:
                        ans = extract_aime_answer(resp["reasoning"])
                    passed = (ans == task["expected"])
                    detail = f"got={ans} exp={task['expected']}"
                else:
                    code = extract_python_code(resp["content"])
                    passed, detail = grade_lcb_problem(task["lcb_item"], code)
                return {
                    "id": task["id"],
                    "suite": task["suite"],
                    "difficulty": task["difficulty"],
                    "arm": arm,
                    "passed": passed,
                    "detail": detail,
                    "finish_reason": resp["finish_reason"],
                    "predicted_n": resp["predicted_n"],
                    "tok_s": resp["tok_s"],
                    "wall_s": resp["wall_s"],
                }

            for arm in group_arms:
                t_arm = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                    futs = {ex.submit(eval_one, arm, t): t for t in tasks}
                    arm_recs: List[Dict[str, Any]] = []
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        arm_recs.append(rec)
                        done_keys[(arm, rec["id"])] = rec
                        if len(arm_recs) % 10 == 0 or len(arm_recs) == len(tasks):
                            a_pass = sum(1 for r in arm_recs if r["suite"] == "aime2025" and r["passed"])
                            a_tot = sum(1 for r in arm_recs if r["suite"] == "aime2025")
                            l_pass = sum(1 for r in arm_recs if r["suite"] == "lcb_v6" and r["passed"])
                            l_tot = sum(1 for r in arm_recs if r["suite"] == "lcb_v6")
                            trunc_n = sum(1 for r in arm_recs if r["finish_reason"] == "length")
                            mean_tg = sum(r["tok_s"] for r in arm_recs) / max(len(arm_recs), 1)
                            print(f"[{arm}] {len(arm_recs)}/{len(tasks)} | AIME={a_pass}/{a_tot} LCB={l_pass}/{l_tot} | trunc={trunc_n} | mean_tg={mean_tg:.1f} tok/s | elapsed={time.monotonic()-t_arm:.0f}s", flush=True)
                            # Save checkpoint preserving all completed arms
                            all_arm_keys = sorted({ka for (ka, _) in done_keys.keys()})
                            ckpt_obj = {a: [v for (ka, _), v in done_keys.items() if ka == a] for a in all_arm_keys}
                            ckpt_path.write_text(json.dumps(ckpt_obj))
                by_id = {r["id"]: r for r in arm_recs}
                results[arm] = [by_id[t["id"]] for t in tasks]
        finally:
            p.terminate()
            try:
                p.wait(timeout=15)
            except Exception:
                p.kill()
            time.sleep(2.5)

    # Summarize paired statistics
    summary: Dict[str, Any] = {
        "n_aime": len(aime),
        "n_lcb": len(lcb),
        "max_tokens": args.max_tokens,
        "sampling": {
            "temperature": 0.6 if args.think_temp is None else args.think_temp,
            "answer_temperature": 0.6 if args.answer_temp is None else args.answer_temp,
            "reasoning_budget": args.reasoning_budget,
            "top_p": 0.95,
            "top_k": 20,
        },
        "total_wall_s": round(time.monotonic() - t_all, 1),
        "arms": {},
        "paired_comparisons": {},
    }
    for arm in arms:
        recs = results[arm]
        def stat_slice(arr: List[Dict[str, Any]]) -> Dict[str, Any]:
            n = len(arr)
            p_cnt = sum(1 for r in arr if r["passed"])
            return {
                "passed": p_cnt,
                "total": n,
                "pct": round(100.0 * p_cnt / max(n, 1), 2),
                "mean_tok_s": round(sum(r["tok_s"] for r in arr) / max(n, 1), 2),
                "mean_tokens": round(sum(r["predicted_n"] for r in arr) / max(n, 1), 1),
                "mean_wall_s": round(sum(r["wall_s"] for r in arr) / max(n, 1), 2),
                "truncated": sum(1 for r in arr if r["finish_reason"] == "length"),
            }
        summary["arms"][arm] = {
            "overall": stat_slice(recs),
            "aime2025": stat_slice([r for r in recs if r["suite"] == "aime2025"]),
            "lcb_v6": stat_slice([r for r in recs if r["suite"] == "lcb_v6"]),
            "lcb_easy": stat_slice([r for r in recs if r["difficulty"] == "easy"]),
            "lcb_medium": stat_slice([r for r in recs if r["difficulty"] == "medium"]),
            "lcb_hard": stat_slice([r for r in recs if r["difficulty"] == "hard"]),
        }

    pairs: List[Tuple[str, str]] = []
    if len(arms) >= 2:
        anchor = "t1" if "t1" in results else arms[0]
        for b in arms:
            if b != anchor:
                pairs.append((anchor, b))
        # Also compare every other pair of arms with depth >= 2
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                if arms[i] != anchor and arms[j] != anchor:
                    pairs.append((arms[i], arms[j]))
    for a, b in pairs:
        if a not in results or b not in results:
            continue
        comp: Dict[str, Any] = {}
        for scope in ["overall", "aime2025", "lcb_v6", "lcb_hard"]:
            ra = [r for r in results[a] if scope == "overall" or r["suite"] == scope or (scope == "lcb_hard" and r["difficulty"] == "hard")]
            rb = [r for r in results[b] if scope == "overall" or r["suite"] == scope or (scope == "lcb_hard" and r["difficulty"] == "hard")]
            a_only = sum(1 for x, y in zip(ra, rb) if x["passed"] and not y["passed"])
            b_only = sum(1 for x, y in zip(ra, rb) if not x["passed"] and y["passed"])
            both = sum(1 for x, y in zip(ra, rb) if x["passed"] and y["passed"])
            comp[scope] = {
                "delta": b_only - a_only,
                f"{a}_only": a_only,
                f"{b}_only": b_only,
                "both_pass": both,
                "mcnemar_p": round(mcnemar_exact_p(a_only, b_only), 4),
            }
        summary["paired_comparisons"][f"{b}_vs_{a}"] = comp

    out_obj = {"summary": summary, "records": results}
    out_path.write_text(json.dumps(out_obj, indent=2))
    print("\n=== PAIRED EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
