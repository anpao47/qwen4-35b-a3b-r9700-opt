#!/usr/bin/env python3
"""Phase 16A-1: 2-Stage Verifier-Guided Iterative Repair & CodeT Edge-Case Cross-Voting on LCB v6.

Evaluates two complementary verifier-guided Test-Time Scaling (TTS) upgrades on live
`llama-server` (`2x64K` default or `4x32K` accuracy-max):

  Stage 1 — Parallel Best-of-K (K=2 or K=4):
    Dispatches K independent stochastic samples concurrently (T=2+CD, omega=0.20,
    temp=0.6, top_p=0.95, top_k=20, reasoning_budget=12288) and grades each against
    PUBLIC example test cases only (zero private-test leakage), capturing exact failing
    input / expected / actual / stderr diagnostics.

  Stage 2 — Stderr-Guided Parallel Repair (triggered ONLY if 0 Stage-1 candidates pass public tests):
    Selects the best Stage-1 candidate (highest public-test pass count) and feeds its
    code plus the exact failing public test diagnostic (input, expected, actual, stderr)
    into K parallel targeted repair attempts (reasoning_budget=8192).

  Stage 3 — CodeT Self-Generated Edge-Case Cross-Voting (triggered when >= 2 candidates pass public tests):
    Runs a fast T=1 pass (reasoning_budget=768) to synthesize tricky corner/boundary test
    cases from the problem statement, executes all public-passing candidates on those
    edge cases in an isolated sandbox, and picks the candidate with the strongest
    (verifiable self-test match + dual-execution output consensus + non-crash) score.

Reports exact apples-to-apples ablations from a single run:
  single | stage1_shortest | stage1_codet | repair_shortest | repair_codet | oracle_stage1 | oracle_all
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(SCRIPT_DIR))

import amdgpu_guard as guard
import bench_lcb_aime_paired as paired
import qwen4_eval as q4e


def _clip(s: str, limit: int = 600) -> str:
    s = s or ""
    if len(s) <= limit:
        return s
    return s[:limit] + f"\n... [truncated {len(s) - limit} chars]"


def _outputs_match_stdin(got: str, exp: str) -> bool:
    got_lines = paired._norm_stdout(got)
    exp_lines = paired._norm_stdout(exp)
    if got_lines == exp_lines:
        return True
    if len(got_lines) != len(exp_lines):
        return False
    for gl, el in zip(got_lines, exp_lines):
        if gl == el:
            continue
        try:
            if not math.isclose(float(gl), float(el), rel_tol=1e-5, abs_tol=1e-5):
                return False
        except ValueError:
            return False
    return True


def grade_public_detailed(
    item: Dict[str, Any], code: str, per_test_timeout: float = 2.5
) -> Dict[str, Any]:
    """Grade candidate against ALL public tests, returning pass count and exact first-failure diagnostic."""
    pub = json.loads(item["public_test_cases"])
    if not pub:
        return {"pub_pass": False, "passed_cnt": 0, "total_cnt": 0, "first_failure": {"kind": "no_tests"}}
    if not code.strip():
        return {
            "pub_pass": False,
            "passed_cnt": 0,
            "total_cnt": len(pub),
            "first_failure": {"kind": "empty_code", "test_idx": 0, "stderr": "No Python code block extracted."},
        }

    ttype = pub[0].get("testtype", "stdin")
    passed_cnt = 0
    first_failure: Optional[Dict[str, Any]] = None

    with tempfile.TemporaryDirectory(prefix="lcb_pub_") as td:
        if ttype == "stdin":
            sol_path = Path(td) / "sol.py"
            sol_path.write_text(code, encoding="utf-8")
            for idx, tc in enumerate(pub):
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
                    if first_failure is None:
                        first_failure = {
                            "kind": "tle",
                            "test_idx": idx,
                            "input": _clip(inp, 500),
                            "expected": _clip(exp, 400),
                            "actual": "",
                            "stderr": f"Time Limit Exceeded ({per_test_timeout}s)",
                        }
                    continue
                except Exception as exc:
                    if first_failure is None:
                        first_failure = {
                            "kind": "exec_err",
                            "test_idx": idx,
                            "input": _clip(inp, 500),
                            "expected": _clip(exp, 400),
                            "actual": "",
                            "stderr": _clip(str(exc), 400),
                        }
                    continue

                if proc.returncode != 0:
                    if first_failure is None:
                        first_failure = {
                            "kind": "runtime_error",
                            "test_idx": idx,
                            "input": _clip(inp, 500),
                            "expected": _clip(exp, 400),
                            "actual": _clip(proc.stdout, 400),
                            "stderr": _clip(proc.stderr, 600),
                        }
                    continue

                if _outputs_match_stdin(proc.stdout, exp):
                    passed_cnt += 1
                elif first_failure is None:
                    first_failure = {
                        "kind": "wrong_answer",
                        "test_idx": idx,
                        "input": _clip(inp, 500),
                        "expected": _clip(exp, 400),
                        "actual": _clip(proc.stdout, 400),
                        "stderr": _clip(proc.stderr, 300),
                    }
        else:
            meta = json.loads(item["metadata"]) if isinstance(item.get("metadata"), str) else (item.get("metadata") or {})
            func_name = meta.get("func_name", "")
            if not func_name:
                return {
                    "pub_pass": False,
                    "passed_cnt": 0,
                    "total_cnt": len(pub),
                    "first_failure": {"kind": "missing_func_name", "test_idx": 0},
                }
            tests_path = Path(td) / "tests.json"
            tests_path.write_text(json.dumps(pub), encoding="utf-8")
            runner_path = Path(td) / "run_pub_func.py"
            prefix = (
                "from typing import *\n"
                "import collections, math, heapq, bisect, itertools, functools, operator, re, string, sys\n"
                "from collections import Counter, defaultdict, deque\n"
                "from functools import lru_cache, cache\n"
                "sys.setrecursionlimit(100000)\n\n"
            )
            harness = prefix + code + f"""

import json as _json, math as _math, traceback as _tb
_tests = _json.loads(open({str(tests_path)!r}).read())
_res = {{"passed_cnt": 0, "total_cnt": len(_tests), "first_failure": None}}
try:
    _sol = Solution() if 'Solution' in globals() else None
    _fn = getattr(_sol, {func_name!r}) if _sol is not None and hasattr(_sol, {func_name!r}) else globals().get({func_name!r})
except Exception as _e:
    _res["first_failure"] = {{"kind": "runtime_error", "test_idx": 0, "stderr": _tb.format_exc()[-600:]}}
    print("__JSON__" + _json.dumps(_res))
    raise SystemExit(0)

if _fn is None:
    _res["first_failure"] = {{"kind": "missing_fn", "test_idx": 0, "stderr": f"Function {func_name!r} not found"}}
    print("__JSON__" + _json.dumps(_res))
    raise SystemExit(0)

for _i, _tc in enumerate(_tests):
    _raw_in = _tc["input"].strip().splitlines()
    _args = [_json.loads(x) for x in _raw_in if x.strip() != ""]
    _exp = _json.loads(_tc["output"].strip())
    try:
        _got = _fn(*_args)
    except Exception:
        if _res["first_failure"] is None:
            _res["first_failure"] = {{
                "kind": "runtime_error",
                "test_idx": _i,
                "input": _tc["input"][:500],
                "expected": _tc["output"][:400],
                "actual": "",
                "stderr": _tb.format_exc()[-600:],
            }}
        continue
    _ok = (_got == _exp)
    if not _ok and isinstance(_got, float) and isinstance(_exp, (int, float)):
        _ok = _math.isclose(_got, _exp, rel_tol=1e-5, abs_tol=1e-5)
    if not _ok and isinstance(_got, tuple) and list(_got) == _exp:
        _ok = True
    if _ok:
        _res["passed_cnt"] += 1
    elif _res["first_failure"] is None:
        _res["first_failure"] = {{
            "kind": "wrong_answer",
            "test_idx": _i,
            "input": _tc["input"][:500],
            "expected": _tc["output"][:400],
            "actual": repr(_got)[:400],
            "stderr": "",
        }}
print("__JSON__" + _json.dumps(_res))
"""
            runner_path.write_text(harness, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(runner_path)],
                    text=True,
                    capture_output=True,
                    timeout=min(20.0, per_test_timeout * len(pub) + 2.0),
                )
                marker = "__JSON__"
                if marker in proc.stdout:
                    payload = json.loads(proc.stdout.split(marker)[-1].strip().splitlines()[0])
                    passed_cnt = int(payload["passed_cnt"])
                    first_failure = payload["first_failure"]
                else:
                    first_failure = {
                        "kind": "runtime_error",
                        "test_idx": 0,
                        "input": _clip(pub[0].get("input", ""), 500),
                        "expected": _clip(pub[0].get("output", ""), 400),
                        "actual": _clip(proc.stdout, 300),
                        "stderr": _clip(proc.stderr, 600),
                    }
            except subprocess.TimeoutExpired:
                first_failure = {
                    "kind": "tle",
                    "test_idx": 0,
                    "input": _clip(pub[0].get("input", ""), 500),
                    "expected": _clip(pub[0].get("output", ""), 400),
                    "actual": "",
                    "stderr": "Time Limit Exceeded running public tests",
                }

    return {
        "pub_pass": (passed_cnt == len(pub) and len(pub) > 0),
        "passed_cnt": passed_cnt,
        "total_cnt": len(pub),
        "first_failure": first_failure,
    }


def build_repair_prompt(base_prompt: str, prev_code: str, diag: Dict[str, Any]) -> str:
    ff = diag.get("first_failure") or {}
    lines = [
        base_prompt,
        "",
        "### Previous Attempt (FAILED Public Verification)",
        f"Your previous attempt passed {diag.get('passed_cnt', 0)}/{diag.get('total_cnt', 0)} public example tests.",
        "",
        "```python",
        prev_code if prev_code.strip() else "# (empty)",
        "```",
        "",
        f"### Failure Diagnostic (Public Test #{ff.get('test_idx', 0)} — {ff.get('kind', 'failure')})",
    ]
    if ff.get("input"):
        lines.append(f"Input:\n```\n{ff['input']}\n```")
    if ff.get("expected"):
        lines.append(f"Expected Output:\n```\n{ff['expected']}\n```")
    if ff.get("actual"):
        lines.append(f"Actual Output:\n```\n{ff['actual']}\n```")
    if ff.get("stderr"):
        lines.append(f"Stderr / Error:\n```\n{ff['stderr']}\n```")
    lines.extend([
        "",
        "Diagnose the exact logical, algorithmic, complexity, or edge-case bug that caused this failure, "
        "verify your fix mentally against all public examples and boundary cases, and output a complete, "
        "corrected Python 3 solution inside a single ```python``` code block.",
    ])
    return "\n".join(lines)


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    if not text:
        return []
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S | re.I)
    candidates = blocks[::-1] + [text]
    for cand in candidates:
        s = cand.strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]
        except Exception:
            pass
        m = re.search(r"\[.*\]", s, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
            except Exception:
                pass
    return []


def generate_codet_edge_tests(
    port: int,
    item: Dict[str, Any],
    seed: int,
    reasoning_budget: int = 768,
) -> Tuple[List[Dict[str, Any]], float]:
    """Use a fast T=1 pass to synthesize 8 boundary/corner-case tests from the problem statement."""
    pub = json.loads(item["public_test_cases"])
    ttype = pub[0].get("testtype", "stdin") if pub else "stdin"
    sample_in = _clip(pub[0].get("input", ""), 300) if pub else ""
    sample_out = _clip(pub[0].get("output", ""), 200) if pub else ""

    if ttype == "stdin":
        spec = (
            "Generate 8 tricky, valid edge-case test inputs for this competitive programming problem "
            "(minimal sizes N=1/N=2, all-equal elements, ties, boundary limits, negative/zero/max values, off-by-one traps).\n"
            f"Match the EXACT stdin format shown in the example:\nExample input:\n```\n{sample_in}\n```\nExample output:\n```\n{sample_out}\n```\n\n"
            "Return ONLY a JSON array of 8 objects inside a ```json``` block:\n"
            '[{"input": "<exact stdin string ending with newline>", "expected": "<exact expected stdout string if small and 100% certain, else null>"}, ...]\n'
            "Provide exact `expected` for the first 4 tiny hand-verifiable corner cases (where you are 100% certain), "
            "and set `expected` to null for the remaining 4 harder/larger tricky edge-case inputs."
        )
    else:
        meta = json.loads(item["metadata"]) if isinstance(item.get("metadata"), str) else (item.get("metadata") or {})
        func_name = meta.get("func_name", "solve")
        spec = (
            f"Generate 8 tricky, valid edge-case test inputs for Python function `{func_name}` "
            "(minimal sizes, single element, all-equal, duplicates, ties, boundary limits, off-by-one traps).\n"
            f"Example newline-separated JSON args:\n```\n{sample_in}\n```\nExample JSON return value:\n```\n{sample_out}\n```\n\n"
            "Return ONLY a JSON array of 8 objects inside a ```json``` block:\n"
            '[{"args": [<arg1>, <arg2>, ...], "expected": <exact JSON return value if tiny and 100% certain, else "__UNKNOWN__">}, ...]\n'
            "Provide exact `expected` for the first 4 tiny hand-verifiable corner cases (where you are 100% certain), "
            'and set `expected` to "__UNKNOWN__" for the remaining 4 harder/larger tricky edge-case inputs.'
        )

    prompt = f"Problem: {item['question_title']}\n\n{item['question_content']}\n\n{spec}"
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2048,
        "temperature": 0.2,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": True},
        "loop_depth": 1,
        "loop_cd_omega": 0.0,
        "reasoning_budget_tokens": reasoning_budget,
        "reasoning_budget_message": "\nOutput the JSON test array now.\n",
    }
    t0 = time.monotonic()
    try:
        d = paired._post_json(port, "/v1/chat/completions", body, timeout=180)
        wall_s = time.monotonic() - t0
        content = d["choices"][0]["message"].get("content") or ""
        tests = _extract_json_array(content)[:10]
        return tests, round(wall_s, 3)
    except Exception:
        return [], round(time.monotonic() - t0, 3)


def run_codet_cross_vote(
    item: Dict[str, Any],
    cand_codes: List[str],
    cand_pred_n: List[int],
    edge_tests: List[Dict[str, Any]],
    per_test_timeout: float = 2.0,
) -> Tuple[int, Dict[str, Any]]:
    """Run CodeT dual-execution cross-voting across public-passing candidates.

    Returns (winner_local_index, diagnostics).
    """
    m = len(cand_codes)
    if m <= 1:
        return 0, {"scores": [0.0] * m, "n_tests": 0}
    if not edge_tests:
        # Median predicted_n tie-breaker when no edge tests parsed
        order = sorted(range(m), key=lambda i: cand_pred_n[i])
        return order[len(order) // 2], {"scores": [0.0] * m, "n_tests": 0, "fallback": "median_pred"}

    pub = json.loads(item["public_test_cases"])
    ttype = pub[0].get("testtype", "stdin") if pub else "stdin"
    outputs: List[List[Optional[str]]] = [[None] * len(edge_tests) for _ in range(m)]
    valid_tests: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="codet_vote_") as td:
        if ttype == "stdin":
            for tc in edge_tests:
                if isinstance(tc.get("input"), str) and tc["input"].strip():
                    valid_tests.append(tc)
            for ci, code in enumerate(cand_codes):
                sol_path = Path(td) / f"sol_{ci}.py"
                sol_path.write_text(code, encoding="utf-8")
                for ti, tc in enumerate(valid_tests):
                    try:
                        proc = subprocess.run(
                            [sys.executable, str(sol_path)],
                            input=tc["input"],
                            text=True,
                            capture_output=True,
                            timeout=per_test_timeout,
                        )
                        if proc.returncode == 0:
                            norm = "\n".join(paired._norm_stdout(proc.stdout))
                            outputs[ci][ti] = norm
                    except Exception:
                        outputs[ci][ti] = None
        else:
            meta = json.loads(item["metadata"]) if isinstance(item.get("metadata"), str) else (item.get("metadata") or {})
            func_name = meta.get("func_name", "")
            for tc in edge_tests:
                if isinstance(tc.get("args"), list):
                    valid_tests.append(tc)
            if func_name and valid_tests:
                tests_path = Path(td) / "edge_tests.json"
                tests_path.write_text(json.dumps(valid_tests), encoding="utf-8")
                prefix = (
                    "from typing import *\n"
                    "import collections, math, heapq, bisect, itertools, functools, operator, re, string, sys\n"
                    "from collections import Counter, defaultdict, deque\n"
                    "from functools import lru_cache, cache\n"
                    "sys.setrecursionlimit(100000)\n\n"
                )
                for ci, code in enumerate(cand_codes):
                    rpath = Path(td) / f"run_{ci}.py"
                    harness = prefix + code + f"""

import json as _json
_tests = _json.loads(open({str(tests_path)!r}).read())
_sol = Solution() if 'Solution' in globals() else None
_fn = getattr(_sol, {func_name!r}) if _sol is not None and hasattr(_sol, {func_name!r}) else globals().get({func_name!r})
_outs = []
for _tc in _tests:
    try:
        _g = _fn(*_tc["args"])
        _outs.append(_json.dumps(_g, sort_keys=True))
    except Exception:
        _outs.append(None)
print("__OUTS__" + _json.dumps(_outs))
"""
                    rpath.write_text(harness, encoding="utf-8")
                    try:
                        proc = subprocess.run(
                            [sys.executable, str(rpath)],
                            text=True,
                            capture_output=True,
                            timeout=min(15.0, per_test_timeout * len(valid_tests) + 2.0),
                        )
                        if "__OUTS__" in proc.stdout:
                            arr = json.loads(proc.stdout.split("__OUTS__")[-1].strip().splitlines()[0])
                            for ti in range(min(len(arr), len(valid_tests))):
                                outputs[ci][ti] = arr[ti]
                    except Exception:
                        pass

    n_valid = len(valid_tests)
    if n_valid == 0:
        order = sorted(range(m), key=lambda i: cand_pred_n[i])
        return order[len(order) // 2], {"scores": [0.0] * m, "n_tests": 0, "fallback": "median_pred"}

    scores = [0.0] * m
    verif_hits = [0] * m
    consensus_pts = [0.0] * m
    non_crash = [0] * m

    for ti, tc in enumerate(valid_tests):
        col = [outputs[ci][ti] for ci in range(m)]
        non_null = [v for v in col if v is not None]
        if not non_null:
            # All crashed/TLE -> likely invalid generated test input; ignore
            continue
        counts = collections.Counter(non_null)
        # Non-crash & dual-execution consensus cluster reward
        for ci, val in enumerate(col):
            if val is not None:
                non_crash[ci] += 1
                scores[ci] += 0.5
                if counts[val] >= 2:
                    c_bonus = float(counts[val]) / float(m)
                    consensus_pts[ci] += c_bonus
                    scores[ci] += 1.5 * c_bonus

        # Verifiable self-test expected match (ONLY counted if >=1 candidate matches expected,
        # preventing hallucinated expected outputs from corrupting scoring!)
        exp_raw = tc.get("expected", None)
        has_exp = (exp_raw is not None and exp_raw != "__UNKNOWN__")
        if has_exp:
            exp_norm = (
                "\n".join(paired._norm_stdout(str(exp_raw)))
                if ttype == "stdin"
                else json.dumps(exp_raw, sort_keys=True)
            )
            matched_cands = []
            for ci, val in enumerate(col):
                if val is None:
                    continue
                if ttype == "stdin":
                    if _outputs_match_stdin(val, str(exp_raw)):
                        matched_cands.append(ci)
                else:
                    if val == exp_norm:
                        matched_cands.append(ci)
            if 0 < len(matched_cands) < m:
                # Discriminating verifiable test!
                for ci in matched_cands:
                    verif_hits[ci] += 1
                    scores[ci] += 2.0
            elif len(matched_cands) == m:
                for ci in matched_cands:
                    verif_hits[ci] += 1
                    scores[ci] += 0.5

    max_score = max(scores)
    tied = [i for i, s in enumerate(scores) if abs(s - max_score) < 1e-6]
    # Break exact score ties using median predicted_n (proven superior to min_pred on Phase 15 Bo4)
    tied_sorted = sorted(tied, key=lambda i: cand_pred_n[i])
    winner = tied_sorted[len(tied_sorted) // 2]
    return winner, {
        "scores": [round(s, 3) for s in scores],
        "verif_hits": verif_hits,
        "consensus_pts": [round(c, 3) for c in consensus_pts],
        "non_crash": non_crash,
        "n_tests": n_valid,
        "tied": tied,
        "winner_local": winner,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--loop-adapter", default=paired.DEFAULT_LOOP_T2)
    ap.add_argument("--arm", default="t2_w0.20")
    ap.add_argument("--dataset-dir", default="runs/phase13_opt13/13c2/datasets")
    ap.add_argument("--n-lcb", type=int, default=60)
    ap.add_argument("--difficulties", default="medium,hard")
    ap.add_argument("--k", type=int, default=2, choices=[2, 4])
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--reasoning-budget", type=int, default=12288)
    ap.add_argument("--repair-budget", type=int, default=8192)
    ap.add_argument("--codet-budget", type=int, default=768)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--repair-max-tokens", type=int, default=12288)
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--no-codet", action="store_true")
    ap.add_argument("--adaptive", action="store_true", help="Phase 18B-1 adaptive 1x Fast -> Kx Parallel Repair on Stage-0 fail")
    ap.add_argument("--adaptive-mix", choices=["repair", "hybrid", "both"], default="repair", help="Stage-1 mix under --adaptive")
    ap.add_argument("--spec-draft-n-max", type=int, default=2)
    ap.add_argument("--port", type=int, default=18145)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    diffs = {d.strip().lower() for d in args.difficulties.split(",") if d.strip()}
    _, lcb_all = paired.select_datasets(Path(args.dataset_dir), n_aime=0, n_lcb=args.n_lcb)
    lcb = [it for it in lcb_all if it.get("difficulty", "").lower() in diffs]
    depth, omega = paired.parse_arm_spec(args.arm)
    print(
        f"Phase 16A-1 Verifier-Guided TTS (k={args.k}, repair={not args.no_repair}, codet={not args.no_codet}): "
        f"n={len(lcb)} LCB ({sorted(diffs)}) | arm={args.arm} (T={depth}, omega={omega}) | "
        f"ctx={args.ctx_size} | budget={args.reasoning_budget} | repair_budget={args.repair_budget}",
        flush=True,
    )

    tasks: List[Dict[str, Any]] = []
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
        tasks.append({
            "id": it["question_id"],
            "difficulty": it["difficulty"],
            "prompt": f"Problem: {it['question_title']}\n\n{it['question_content']}\n\n{fmt}",
            "lcb_item": it,
            "s1_seeds": [20000 + idx + 30000 * j for j in range(args.k)],
            "s2_seeds": [140000 + idx + 30000 * j for j in range(args.k)],
            "codet_seed": 260000 + idx,
        })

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

    cmd = [
        args.server_bin,
        "-m", args.model,
        "--ple", args.engram,
        "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "none", "--lazy-mode", "off",
        "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--parallel", str(args.k), "--no-kv-unified",
        "--ctx-size", str(args.ctx_size),
        "--batch-size", "1024", "--ubatch-size", "1024",
        "--ctx-checkpoints", "2", "--no-context-shift", "--cache-reuse", "0", "--cache-ram", "0",
        "--slot-prompt-similarity", "0.50",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.spec_draft_n_max),
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "14",
        "--backend-sampling",
        "--jinja", "--reasoning-budget", "-1", "--metrics",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.loop_adapter and depth > 1:
        cmd.extend(["--loop-adapter", args.loop_adapter, "--loop-cd-omega", f"{omega:.2f}"])

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".ckpt.json")
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for rec in json.loads(ckpt_path.read_text()):
            done_by_id[rec["id"]] = rec

    budget_msg = "\nI need to wrap up my reasoning now and output the final complete solution.\n"
    t_all = time.monotonic()

    # Background GPU telemetry sampler (energy Wh, min free VRAM, peak temps)
    telem_stop = threading.Event()
    telem_state: Dict[str, Any] = {
        "energy_j": 0.0,
        "min_free_vram_mib": float("inf"),
        "peak_hotspot_c": 0.0,
        "peak_vram_c": 0.0,
        "samples": 0,
    }
    def _telem_loop() -> None:
        last_t = time.monotonic()
        last_w: Optional[float] = None
        while not telem_stop.is_set():
            try:
                s = guard.sample_gpu(device_dir, sensors)
                now = time.monotonic()
                pw = s.get("power_w")
                if pw is not None and last_w is not None:
                    telem_state["energy_j"] += 0.5 * (float(pw) + float(last_w)) * max(0.0, now - last_t)
                if pw is not None:
                    last_w = float(pw)
                last_t = now
                free_mib = (s["vram_total"] - s["vram_used"]) / (1024 * 1024)
                if free_mib < telem_state["min_free_vram_mib"]:
                    telem_state["min_free_vram_mib"] = free_mib
                if s.get("hotspot_c") is not None:
                    telem_state["peak_hotspot_c"] = max(telem_state["peak_hotspot_c"], float(s["hotspot_c"]))
                if s.get("vram_c") is not None:
                    telem_state["peak_vram_c"] = max(telem_state["peak_vram_c"], float(s["vram_c"]))
                telem_state["samples"] += 1
            except Exception:
                pass
            telem_stop.wait(1.0)

    telem_thr = threading.Thread(target=_telem_loop, daemon=True)
    telem_thr.start()

    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    records: List[Dict[str, Any]] = []
    try:
        for _ in range(240):
            if p.poll() is not None:
                raise RuntimeError("llama-server exited early")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)

        for idx, task in enumerate(tasks):
            if task["id"] in done_by_id:
                records.append(done_by_id[task["id"]])
                continue

            # --- Stage 1: Single fast pass (--adaptive) OR Parallel Best-of-K ---
            s1_seeds_run = [task["s1_seeds"][0]] if args.adaptive else task["s1_seeds"]
            e_s1_0 = telem_state["energy_j"]
            t_s1 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(s1_seeds_run)) as ex:
                futs = [
                    ex.submit(
                        paired.query_model,
                        args.port,
                        task["prompt"],
                        args.arm,
                        s,
                        args.max_tokens,
                        omega,
                        args.reasoning_budget,
                        budget_msg if args.reasoning_budget >= 0 else "",
                    )
                    for s in s1_seeds_run
                ]
                s1_resps = [f.result() for f in futs]
            s1_wall_s = time.monotonic() - t_s1
            s1_energy_j = max(0.0, telem_state["energy_j"] - e_s1_0)

            s1_cands: List[Dict[str, Any]] = []
            s1_codes: List[str] = []
            for r in s1_resps:
                code = paired.extract_python_code(r["content"])
                s1_codes.append(code)
                pub_diag = grade_public_detailed(task["lcb_item"], code)
                full_ok, full_msg = paired.grade_lcb_problem(task["lcb_item"], code)
                s1_cands.append({
                    "stage": 1,
                    "pub_pass": pub_diag["pub_pass"],
                    "pub_passed_cnt": pub_diag["passed_cnt"],
                    "pub_total_cnt": pub_diag["total_cnt"],
                    "first_failure": pub_diag["first_failure"],
                    "full_pass": full_ok,
                    "detail": full_msg,
                    "predicted_n": r["predicted_n"],
                    "tok_s": r["tok_s"],
                    "wall_s": r["wall_s"],
                    "finish_reason": r["finish_reason"],
                })

            def pick_shortest(cands: List[Dict[str, Any]]) -> int:
                pi = [i for i, c in enumerate(cands) if c["pub_pass"]]
                if pi:
                    return min(pi, key=lambda i: cands[i]["predicted_n"])
                return max(range(len(cands)), key=lambda i: (cands[i]["pub_passed_cnt"], -cands[i]["predicted_n"]))

            def pick_median(cands: List[Dict[str, Any]]) -> int:
                pi = [i for i, c in enumerate(cands) if c["pub_pass"]]
                if pi:
                    ordered = sorted(pi, key=lambda i: cands[i]["predicted_n"])
                    return ordered[len(ordered) // 2]
                return max(range(len(cands)), key=lambda i: (cands[i]["pub_passed_cnt"], -cands[i]["predicted_n"]))

            s1_pub_idxs = [i for i, c in enumerate(s1_cands) if c["pub_pass"]]
            s1_shortest_idx = pick_shortest(s1_cands)
            s1_median_idx = pick_median(s1_cands)

            # --- Stage 2: Stderr-Guided Parallel Repair (ONLY if 0 Stage-1 candidates pass public tests) ---
            repair_triggered = (not args.no_repair) and (len(s1_pub_idxs) == 0)
            s2_cands: List[Dict[str, Any]] = []
            s2_codes: List[str] = []
            s2_wall_s = 0.0
            repair_seed_idx = None

            if repair_triggered:
                # Pick Stage-1 candidate with most public tests passed (preferring WA over RE/TLE/empty)
                kind_rank = {"wrong_answer": 3, "tle": 2, "runtime_error": 1, "empty_code": 0}
                def _seed_key(i: int) -> Tuple[int, int, int]:
                    ff = s1_cands[i].get("first_failure") or {}
                    return (
                        s1_cands[i]["pub_passed_cnt"],
                        kind_rank.get(ff.get("kind", ""), 0),
                        -s1_cands[i]["predicted_n"],
                    )
                repair_seed_idx = max(range(len(s1_cands)), key=_seed_key)
                repair_prompt = build_repair_prompt(
                    task["prompt"],
                    s1_codes[repair_seed_idx],
                    {
                        "passed_cnt": s1_cands[repair_seed_idx]["pub_passed_cnt"],
                        "total_cnt": s1_cands[repair_seed_idx]["pub_total_cnt"],
                        "first_failure": s1_cands[repair_seed_idx]["first_failure"],
                    },
                )

                def _run_s2_batch(mix_kind: str) -> Tuple[List[Dict[str, Any]], List[str], float]:
                    jobs = []
                    for ji, s in enumerate(task["s2_seeds"]):
                        if mix_kind == "hybrid" and ji == 0:
                            jobs.append((task["prompt"], task["s1_seeds"][1], args.max_tokens, args.reasoning_budget))
                        else:
                            jobs.append((repair_prompt, s, args.repair_max_tokens, args.repair_budget))
                    t0_b = time.monotonic()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=args.k) as ex:
                        futs = [
                            ex.submit(
                                paired.query_model,
                                args.port,
                                jp,
                                args.arm,
                                js,
                                jm,
                                omega,
                                jb,
                                budget_msg if jb >= 0 else "",
                            )
                            for jp, js, jm, jb in jobs
                        ]
                        resps_b = [f.result() for f in futs]
                    wall_b = time.monotonic() - t0_b
                    cands_b: List[Dict[str, Any]] = []
                    codes_b: List[str] = []
                    for r in resps_b:
                        code = paired.extract_python_code(r["content"])
                        codes_b.append(code)
                        pub_diag = grade_public_detailed(task["lcb_item"], code)
                        full_ok, full_msg = paired.grade_lcb_problem(task["lcb_item"], code)
                        cands_b.append({
                            "stage": 2,
                            "pub_pass": pub_diag["pub_pass"],
                            "pub_passed_cnt": pub_diag["passed_cnt"],
                            "pub_total_cnt": pub_diag["total_cnt"],
                            "first_failure": pub_diag["first_failure"],
                            "full_pass": full_ok,
                            "detail": full_msg,
                            "predicted_n": r["predicted_n"],
                            "tok_s": r["tok_s"],
                            "wall_s": r["wall_s"],
                            "finish_reason": r["finish_reason"],
                        })
                    return cands_b, codes_b, wall_b

                primary_mix = "hybrid" if (args.adaptive and args.adaptive_mix == "hybrid") else "repair"
                e_s2_0 = telem_state["energy_j"]
                s2_cands, s2_codes, s2_wall_s = _run_s2_batch(primary_mix)
                s2_energy_j = max(0.0, telem_state["energy_j"] - e_s2_0)
                s2_alt_cands: List[Dict[str, Any]] = []
                s2_alt_wall_s = 0.0
                s2_alt_energy_j = 0.0
                if args.adaptive and args.adaptive_mix == "both":
                    e_alt_0 = telem_state["energy_j"]
                    s2_alt_cands, _, s2_alt_wall_s = _run_s2_batch("hybrid")
                    s2_alt_energy_j = max(0.0, telem_state["energy_j"] - e_alt_0)
            else:
                s2_energy_j = 0.0
                s2_alt_cands = []
                s2_alt_wall_s = 0.0
                s2_alt_energy_j = 0.0

            all_cands = s1_cands + s2_cands
            all_codes = s1_codes + s2_codes
            all_pub_idxs = [i for i, c in enumerate(all_cands) if c["pub_pass"]]

            # --- Stage 3: CodeT Self-Generated Edge-Case Cross-Voting (ONLY if >= 2 pass public tests) ---
            codet_wall_s = 0.0
            s1_codet_idx = s1_shortest_idx
            all_codet_idx = pick_shortest(all_cands)
            codet_diag: Dict[str, Any] = {"triggered": False}

            if (not args.no_codet) and (len(all_pub_idxs) >= 2):
                edge_tests, codet_wall_s = generate_codet_edge_tests(
                    args.port, task["lcb_item"], task["codet_seed"], args.codet_budget
                )
                # Run CodeT on all public-passing candidates
                local_win, cdiag = run_codet_cross_vote(
                    task["lcb_item"],
                    [all_codes[i] for i in all_pub_idxs],
                    [all_cands[i]["predicted_n"] for i in all_pub_idxs],
                    edge_tests,
                )
                all_codet_idx = all_pub_idxs[local_win]
                codet_diag = {"triggered": True, "pool_idxs": all_pub_idxs, **cdiag}
                if len(s1_pub_idxs) >= 2:
                    if s1_pub_idxs == all_pub_idxs:
                        s1_codet_idx = all_codet_idx
                    else:
                        lw1, _ = run_codet_cross_vote(
                            task["lcb_item"],
                            [s1_codes[i] for i in s1_pub_idxs],
                            [s1_cands[i]["predicted_n"] for i in s1_pub_idxs],
                            edge_tests,
                        )
                        s1_codet_idx = s1_pub_idxs[lw1]

            repair_shortest_idx = pick_shortest(all_cands)
            repair_median_idx = pick_median(all_cands)
            total_wall_s = s1_wall_s + s2_wall_s + codet_wall_s

            # Compact candidate records (strip huge first_failure input strings beyond 200 chars for JSON hygiene)
            def _compact(c: Dict[str, Any]) -> Dict[str, Any]:
                out = dict(c)
                if out.get("first_failure"):
                    ff = dict(out["first_failure"])
                    for k_ in ("input", "expected", "actual", "stderr"):
                        if k_ in ff and isinstance(ff[k_], str):
                            ff[k_] = ff[k_][:200]
                    out["first_failure"] = ff
                return out

            alt_all = s1_cands + s2_alt_cands
            alt_shortest_idx = pick_shortest(alt_all) if s2_alt_cands else 0
            rec = {
                "id": task["id"],
                "difficulty": task["difficulty"],
                "k": args.k,
                "adaptive": args.adaptive,
                "s1_wall_s": round(s1_wall_s, 3),
                "s2_wall_s": round(s2_wall_s, 3),
                "s2_alt_hybrid_wall_s": round(s2_alt_wall_s, 3),
                "s1_energy_wh": round(s1_energy_j / 3600.0, 4),
                "s2_energy_wh": round(s2_energy_j / 3600.0, 4),
                "s2_alt_hybrid_energy_wh": round(s2_alt_energy_j / 3600.0, 4),
                "primary_energy_wh": round((s1_energy_j + s2_energy_j) / 3600.0, 4),
                "alt_hybrid_energy_wh": round((s1_energy_j + s2_alt_energy_j) / 3600.0, 4),
                "codet_wall_s": round(codet_wall_s, 3),
                "total_wall_s": round(total_wall_s, 3),
                "alt_hybrid_total_wall_s": round(s1_wall_s + s2_alt_wall_s, 3),
                "repair_triggered": repair_triggered,
                "repair_seed_idx": repair_seed_idx,
                "codet_diag": codet_diag,
                "s1_cands": [_compact(c) for c in s1_cands],
                "s2_cands": [_compact(c) for c in s2_cands],
                "s2_alt_hybrid_cands": [_compact(c) for c in s2_alt_cands],
                "single_pass": s1_cands[0]["full_pass"],
                "stage1_shortest_pass": s1_cands[s1_shortest_idx]["full_pass"],
                "stage1_median_pass": s1_cands[s1_median_idx]["full_pass"],
                "stage1_codet_pass": s1_cands[s1_codet_idx]["full_pass"],
                "repair_shortest_pass": all_cands[repair_shortest_idx]["full_pass"],
                "repair_median_pass": all_cands[repair_median_idx]["full_pass"],
                "repair_codet_pass": all_cands[all_codet_idx]["full_pass"],
                "alt_hybrid_shortest_pass": alt_all[alt_shortest_idx]["full_pass"] if s2_alt_cands else s1_cands[0]["full_pass"],
                "alt_hybrid_oracle": any(c["full_pass"] for c in alt_all),
                "oracle_stage1": any(c["full_pass"] for c in s1_cands),
                "oracle_all": any(c["full_pass"] for c in all_cands),
                "choices": {
                    "s1_shortest": s1_shortest_idx,
                    "s1_median": s1_median_idx,
                    "s1_codet": s1_codet_idx,
                    "repair_shortest": repair_shortest_idx,
                    "repair_median": repair_median_idx,
                    "repair_codet": all_codet_idx,
                },
            }
            records.append(rec)
            done_by_id[task["id"]] = rec
            ckpt_path.write_text(json.dumps(records, indent=2))

            n_done = len(records)
            if n_done % 4 == 0 or n_done == len(tasks):
                s1 = sum(1 for x in records if x["single_pass"])
                b1 = sum(1 for x in records if x["stage1_shortest_pass"])
                c1 = sum(1 for x in records if x["stage1_codet_pass"])
                r1 = sum(1 for x in records if x["repair_shortest_pass"])
                rc = sum(1 for x in records if x["repair_codet_pass"])
                oa = sum(1 for x in records if x["oracle_all"])
                mw = sum(x["total_wall_s"] for x in records) / n_done
                print(
                    f"[16A-1 k={args.k}] {n_done}/{len(tasks)} | single={s1} | s1_short={b1} | s1_codet={c1} | "
                    f"rep_short={r1} | rep_codet={rc} | oracle={oa} | mean_wall={mw:.1f}s",
                    flush=True,
                )
    finally:
        telem_stop.set()
        telem_thr.join(timeout=5)
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        time.sleep(2.0)

    def summarize(arr: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(arr)
        def cnt(key: str) -> int:
            return sum(1 for x in arr if x[key])
        def pct(c: int) -> float:
            return round(100.0 * c / max(n, 1), 2)
        s1 = cnt("single_pass")
        b1 = cnt("stage1_shortest_pass")
        m1 = cnt("stage1_median_pass")
        c1 = cnt("stage1_codet_pass")
        rs = cnt("repair_shortest_pass")
        rm = cnt("repair_median_pass")
        rc = cnt("repair_codet_pass")
        o1 = cnt("oracle_stage1")
        oa = cnt("oracle_all")
        rep_trig = sum(1 for x in arr if x["repair_triggered"])
        rep_rescued_pub = sum(1 for x in arr if x["repair_triggered"] and any(c["pub_pass"] for c in x["s2_cands"]))
        rep_rescued_full = sum(1 for x in arr if x["repair_triggered"] and any(c["full_pass"] for c in x["s2_cands"]))
        codet_trig = sum(1 for x in arr if x["codet_diag"].get("triggered"))
        mean_single = sum(x["s1_cands"][0]["wall_s"] for x in arr) / max(n, 1)
        mean_s1 = sum(x["s1_wall_s"] for x in arr) / max(n, 1)
        mean_tot = sum(x["total_wall_s"] for x in arr) / max(n, 1)
        alt_hyb = cnt("alt_hybrid_shortest_pass") if any("alt_hybrid_shortest_pass" in x for x in arr) else 0
        alt_hyb_oracle = cnt("alt_hybrid_oracle") if any("alt_hybrid_oracle" in x for x in arr) else 0
        mean_alt_hyb = sum(x.get("alt_hybrid_total_wall_s", x["total_wall_s"]) for x in arr) / max(n, 1)
        mean_primary_wh = sum(x.get("primary_energy_wh", 0.0) for x in arr) / max(n, 1)
        mean_alt_wh = sum(x.get("alt_hybrid_energy_wh", 0.0) for x in arr) / max(n, 1)
        return {
            "total": n,
            "k": args.k,
            "single_pass": s1, "single_pct": pct(s1),
            "stage1_shortest_pass": b1, "stage1_shortest_pct": pct(b1),
            "stage1_median_pass": m1, "stage1_median_pct": pct(m1),
            "stage1_codet_pass": c1, "stage1_codet_pct": pct(c1),
            "repair_shortest_pass": rs, "repair_shortest_pct": pct(rs),
            "repair_median_pass": rm, "repair_median_pct": pct(rm),
            "repair_codet_pass": rc, "repair_codet_pct": pct(rc),
            "alt_hybrid_shortest_pass": alt_hyb, "alt_hybrid_shortest_pct": pct(alt_hyb),
            "alt_hybrid_oracle": alt_hyb_oracle, "alt_hybrid_oracle_pct": pct(alt_hyb_oracle),
            "mean_alt_hybrid_wall_s": round(mean_alt_hyb, 2),
            "mean_primary_wh_per_problem": round(mean_primary_wh, 4),
            "mean_alt_hybrid_wh_per_problem": round(mean_alt_wh, 4),
            "repair_codet_gain_vs_single_pp": round(pct(rc) - pct(s1), 2),
            "repair_codet_gain_vs_s1_shortest_pp": round(pct(rc) - pct(b1), 2),
            "oracle_stage1": o1, "oracle_stage1_pct": pct(o1),
            "oracle_all": oa, "oracle_all_pct": pct(oa),
            "repair_triggered": rep_trig,
            "repair_rescued_pub": rep_rescued_pub,
            "repair_rescued_full": rep_rescued_full,
            "codet_triggered": codet_trig,
            "mean_single_wall_s": round(mean_single, 2),
            "mean_s1_wall_s": round(mean_s1, 2),
            "mean_total_wall_s": round(mean_tot, 2),
            "wall_ratio_vs_single": round(mean_tot / max(mean_single, 1e-6), 3),
        }

    gpu_wh = round(telem_state["energy_j"] / 3600.0, 3)
    min_free_vram = round(telem_state["min_free_vram_mib"], 1) if telem_state["samples"] else None
    summary = {
        "arm": args.arm,
        "k": args.k,
        "adaptive": args.adaptive,
        "adaptive_mix": args.adaptive_mix if args.adaptive else None,
        "ctx_size": args.ctx_size,
        "reasoning_budget": args.reasoning_budget,
        "repair_budget": args.repair_budget,
        "codet_budget": args.codet_budget,
        "enable_repair": not args.no_repair,
        "enable_codet": not args.no_codet,
        "total_wall_s": round(time.monotonic() - t_all, 1),
        "gpu_energy_wh": gpu_wh,
        "gpu_wh_per_problem": round(gpu_wh / max(len(records), 1), 3),
        "min_free_vram_mib": min_free_vram,
        "peak_hotspot_c": round(telem_state["peak_hotspot_c"], 1),
        "peak_vram_c": round(telem_state["peak_vram_c"], 1),
        "overall": summarize(records),
        "by_difficulty": {
            d: summarize([x for x in records if x["difficulty"] == d])
            for d in sorted(diffs)
        },
    }
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except OSError:
            pass
    print(f"\n=== PHASE 16A-1 VERIFIER-GUIDED TTS SUMMARY (k={args.k}) ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
