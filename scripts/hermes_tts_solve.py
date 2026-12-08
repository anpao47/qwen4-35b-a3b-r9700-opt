#!/usr/bin/env python3
"""Reusable Parallel Test-Time Scaling (TTS), Verifier-Guided Repair & CodeT Helper for Hermes.

Works directly against any OpenAI-compatible local `llama-server` endpoint
(default `http://127.0.0.1:8080/v1`) serving Qwen4-35B-A3B with dynamic LoopCD (`T=1` / `T=2+CD`),
per-request `reasoning_budget` (Patch 0053), and `--parallel 2` or `--parallel 4`:

Modes:
  1. `code`: Parallel Best-of-K coding solver (default K=2) with optional `--escalate`
     (`T=1` -> `T=2+CD` BoK), `--repair` (Stage-2 stderr-guided BoK repair on 0-pass),
     and `--codet` (fast `T=1` self-generated edge-case assert cross-voting when >=2 pass).
  2. `code-repair`: Alias for `code --repair --codet` (Phase 16A-1 certified `+5.0 pp` over Bo2 on `2x64K`,
     matching `Bo4` accuracy inside the live `2x64K` default with `90%` LCB Medium accuracy).
  3. `code-codet`: Alias for `code --codet` (parallel Best-of-K + CodeT self-test cross-voting,
     ideal for `4x32K` / `4x64K` Best-of-4 sprints).
  4. `math`: Parallel Best-of-K math solver (`T=2+CD`, `omega=0.20`) with self-consistency
     majority voting on `\\boxed{...}` final answers (median-length tie-break).

Examples:
  python3 scripts/hermes_tts_solve.py code-repair --prompt-file problem.txt --test-cmd "pytest -q" --k 2 --reasoning-budget 12288
  python3 scripts/hermes_tts_solve.py code-codet --prompt-file problem.txt --test-cmd "python3 test_sol.py {solution}" --k 4 --reasoning-budget 12288
  python3 scripts/hermes_tts_solve.py code --prompt-file problem.txt --test-cmd "pytest -q" --k 2 --escalate --repair
  python3 scripts/hermes_tts_solve.py math --prompt "Find the remainder when 2^100 is divided by 17." --k 4 --reasoning-budget 12288
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BASE_URL = os.environ.get("HERMES_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
DEFAULT_API_KEY_FILE = Path.home() / ".config/disiri-llama/api.key"
DEFAULT_BUDGET_MSG = "\nI need to wrap up my reasoning now and output the final complete solution.\n"


def resolve_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    if explicit_key:
        return explicit_key.strip()
    env_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DISIRI_API_KEY")
    if env_key:
        return env_key.strip()
    if DEFAULT_API_KEY_FILE.exists():
        try:
            return DEFAULT_API_KEY_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            return None
    return None


def extract_code_block(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(
        r"```(?:python3?|py|cpp|c\+\+|bash|sh|json|rust|go|js|ts)?\s*\n(.*?)```",
        text,
        flags=re.S | re.I,
    )
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def extract_boxed_answer(text: str) -> Optional[str]:
    if not text:
        return None
    matches = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}", text)
    if matches:
        return matches[-1].strip().replace(",", "").replace("$", "")
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\*?\*?([^\n*]+)\*?\*?", text, flags=re.I)
    if m:
        return m[-1].strip().rstrip(".")
    return None


def query_candidate(
    base_url: str,
    api_key: Optional[str],
    prompt: str,
    *,
    model: str = "default",
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
    max_tokens: int = 16384,
    enable_thinking: bool = True,
    loop_depth: int = 1,
    loop_cd_omega: float = 0.0,
    reasoning_budget: int = -1,
    reasoning_budget_message: str = DEFAULT_BUDGET_MSG,
    timeout_s: int = 900,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "reasoning_budget": reasoning_budget,
    }
    if loop_depth > 1:
        body["loop_depth"] = loop_depth
        body["loop_cd_omega"] = loop_cd_omega
    if reasoning_budget >= 0 and reasoning_budget_message:
        body["reasoning_budget_message"] = reasoning_budget_message

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{base_url.rstrip('/')}/chat/completions"
    t0 = time.monotonic()
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    tim = data.get("timings", {})
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": data["choices"][0].get("finish_reason"),
        "predicted_n": int(tim.get("predicted_n", 0)),
        "tok_s": round(float(tim.get("predicted_per_second", 0.0)), 2),
        "wall_s": round(wall_s, 3),
        "seed": seed,
        "loop_depth": loop_depth,
        "loop_cd_omega": loop_cd_omega,
    }


def run_code_verifier(
    code: str,
    test_cmd: str,
    solution_filename: str = "solution.py",
    timeout_s: float = 15.0,
) -> Tuple[bool, str]:
    """Run a user test command in an isolated temporary directory containing `solution_filename`."""
    if not code.strip():
        return False, "empty_code"
    with tempfile.TemporaryDirectory(prefix="hermes_tts_") as td:
        sol_path = Path(td) / solution_filename
        sol_path.write_text(code, encoding="utf-8")
        cmd_str = test_cmd.replace("{solution}", str(sol_path))
        try:
            proc = subprocess.run(
                shlex.split(cmd_str),
                cwd=td,
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout_{timeout_s}s"
        except Exception as exc:
            return False, f"exec_error:{exc}"
        if proc.returncode == 0:
            return True, (proc.stdout.strip() or "ok")[:400]
        parts = []
        if proc.stdout.strip():
            parts.append(f"STDOUT:\n{proc.stdout.strip()[-600:]}")
        if proc.stderr.strip():
            parts.append(f"STDERR:\n{proc.stderr.strip()[-600:]}")
        detail = "\n".join(parts) or f"rc={proc.returncode}"
        return False, detail


def build_repair_prompt(prompt: str, prev_code: str, failure_detail: str) -> str:
    return (
        f"{prompt}\n\n"
        "### Previous Attempt (FAILED Verification)\n"
        f"```python\n{prev_code if prev_code.strip() else '# (empty)'}\n```\n\n"
        "### Verifier Failure Output\n"
        f"```\n{failure_detail[:1200]}\n```\n\n"
        "Diagnose the exact logical, algorithmic, complexity, or edge-case bug revealed by the "
        "verifier failure above. Output a complete, corrected solution inside a single fenced code block."
    )


def generate_codet_asserts(
    base_url: str,
    api_key: Optional[str],
    prompt: str,
    sample_code: str,
    *,
    seed: int = 90001,
    codet_budget: int = 768,
) -> Tuple[List[str], float]:
    """Fast T=1 pass to synthesize 6-8 standalone Python edge-case assert statements."""
    gen_prompt = (
        f"Original Task:\n{prompt}\n\n"
        f"Reference Interface (from a candidate solution):\n```python\n{sample_code[:1600]}\n```\n\n"
        "Write 6 to 8 independent, concise Python `assert` statements testing tricky boundary and corner cases "
        "(empty/singleton inputs, duplicates, ties, negative/zero values, off-by-one boundaries) using the exact "
        "function or class name defined above.\n"
        "Output ONLY a ```python``` block with one `assert ...` statement per line (no imports needed unless inline, no explanations)."
    )
    t0 = time.monotonic()
    try:
        r = query_candidate(
            base_url,
            api_key,
            gen_prompt,
            temperature=0.2,
            seed=seed,
            max_tokens=1536,
            enable_thinking=True,
            loop_depth=1,
            loop_cd_omega=0.0,
            reasoning_budget=codet_budget,
            reasoning_budget_message="\nOutput the Python assert block now.\n",
            timeout_s=180,
        )
        block = extract_code_block(r["content"])
        asserts = [ln.strip() for ln in block.splitlines() if ln.strip().startswith("assert ")]
        return asserts[:10], round(time.monotonic() - t0, 3)
    except Exception:
        return [], round(time.monotonic() - t0, 3)


def run_codet_assert_vote(
    passing: List[Dict[str, Any]],
    asserts: List[str],
    timeout_s: float = 8.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Score passing candidates against self-generated edge-case asserts with median-length tie-break."""
    m = len(passing)
    if m <= 1:
        return passing[0], {"n_asserts": 0, "scores": [0.0]}
    if not asserts:
        ordered = sorted(passing, key=lambda e: e["predicted_n"])
        return ordered[len(ordered) // 2], {"n_asserts": 0, "fallback": "median_pred"}

    matrix: List[List[bool]] = [[False] * len(asserts) for _ in range(m)]
    with tempfile.TemporaryDirectory(prefix="hermes_codet_") as td:
        asserts_path = Path(td) / "asserts.json"
        asserts_path.write_text(json.dumps(asserts), encoding="utf-8")
        for ci, cand in enumerate(passing):
            rpath = Path(td) / f"cand_{ci}.py"
            harness = (
                cand["code"]
                + f"""

import json as _json
_asserts = _json.loads(open({str(asserts_path)!r}).read())
_res = []
for _stmt in _asserts:
    try:
        exec(_stmt, globals())
        _res.append(True)
    except Exception:
        _res.append(False)
print("__CODET__" + _json.dumps(_res))
"""
            )
            rpath.write_text(harness, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(rpath)],
                    cwd=td,
                    text=True,
                    capture_output=True,
                    timeout=timeout_s,
                )
                if "__CODET__" in proc.stdout:
                    arr = json.loads(proc.stdout.split("__CODET__")[-1].strip().splitlines()[0])
                    for ti in range(min(len(arr), len(asserts))):
                        matrix[ci][ti] = bool(arr[ti])
            except Exception:
                pass

    # Only count asserts that >= 1 candidate passes (filters out hallucinated/invalid asserts)
    scores = [0.0] * m
    active_asserts = 0
    for ti in range(len(asserts)):
        passers = [ci for ci in range(m) if matrix[ci][ti]]
        if not passers:
            continue
        active_asserts += 1
        # Classic CodeT dual weight: discriminating tests passed by a consensus cluster score highest
        w = 1.0 + (float(len(passers)) / float(m))
        for ci in passers:
            scores[ci] += w

    max_s = max(scores)
    tied = [passing[i] for i in range(m) if abs(scores[i] - max_s) < 1e-6]
    tied_sorted = sorted(tied, key=lambda e: e["predicted_n"])
    winner = tied_sorted[len(tied_sorted) // 2]
    return winner, {
        "n_asserts": len(asserts),
        "active_asserts": active_asserts,
        "scores": [round(s, 3) for s in scores],
        "winner_idx": winner["idx"],
    }


def _pick_median(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    ordered = sorted(cands, key=lambda e: e["predicted_n"])
    return ordered[len(ordered) // 2]


def solve_code_tts(
    prompt: str,
    *,
    k: int = 2,
    test_cmd: Optional[str] = None,
    solution_filename: str = "solution.py",
    escalate: bool = False,
    repair: bool = False,
    codet: bool = False,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    loop_depth: int = 2,
    loop_cd_omega: float = 0.20,
    reasoning_budget: int = 12288,
    repair_budget: int = 8192,
    codet_budget: int = 768,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    seed_base: int = 1000,
    test_timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Parallel Best-of-K coding solver with optional T=1 escalation, Stage-2 stderr repair, and CodeT cross-voting."""
    t_start = time.monotonic()
    stages: List[Dict[str, Any]] = []

    if escalate:
        r_fast = query_candidate(
            base_url,
            api_key,
            prompt,
            temperature=temperature,
            seed=seed_base,
            max_tokens=max_tokens,
            loop_depth=1,
            loop_cd_omega=0.0,
            reasoning_budget=reasoning_budget,
        )
        code_fast = extract_code_block(r_fast["content"])
        passed, msg = (
            (True, "no_verifier")
            if not test_cmd
            else run_code_verifier(code_fast, test_cmd, solution_filename, test_timeout_s)
        )
        stages.append({"stage": "t1_fast", "passed": passed, "detail": msg[:240], "predicted_n": r_fast["predicted_n"], "wall_s": r_fast["wall_s"]})
        if passed:
            return {
                "mode": "code",
                "escalated": False,
                "repair_triggered": False,
                "codet_triggered": False,
                "verified_pass": passed,
                "chosen_stage": "t1_fast",
                "chosen_idx": 0,
                "code": code_fast,
                "content": r_fast["content"],
                "total_wall_s": round(time.monotonic() - t_start, 3),
                "stages": stages,
            }

    # Stage 1: Parallel Best-of-K at target depth (e.g. T=2+CD omega=0.20)
    seeds = [seed_base + 10000 * (i + 1) for i in range(k)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        futs = [
            ex.submit(
                query_candidate,
                base_url,
                api_key,
                prompt,
                temperature=temperature,
                seed=s,
                max_tokens=max_tokens,
                loop_depth=loop_depth,
                loop_cd_omega=loop_cd_omega,
                reasoning_budget=reasoning_budget,
            )
            for s in seeds
        ]
        resps = [f.result() for f in futs]

    evaluated: List[Dict[str, Any]] = []
    for idx, r in enumerate(resps):
        code = extract_code_block(r["content"])
        if test_cmd:
            ok, detail = run_code_verifier(code, test_cmd, solution_filename, test_timeout_s)
        else:
            ok, detail = bool(code.strip()), "no_verifier"
        evaluated.append({
            "idx": idx,
            "stage": f"bo{k}_t{loop_depth}",
            "passed": ok,
            "detail": detail,
            "code": code,
            "predicted_n": r["predicted_n"],
            "tok_s": r["tok_s"],
            "wall_s": r["wall_s"],
            "finish_reason": r["finish_reason"],
            "content": r["content"],
        })

    stages.append({
        "stage": f"bo{k}_t{loop_depth}",
        "candidates": [{k_: v_ for k_, v_ in e.items() if k_ not in ("content", "code")} for e in evaluated],
    })

    passing = [e for e in evaluated if e["passed"]]

    # Stage 2: Stderr-Guided Parallel BoK Repair (ONLY if repair=True and 0 Stage-1 candidates passed)
    repair_triggered = bool(repair and test_cmd and not passing)
    if repair_triggered:
        seed_cand = next((e for e in evaluated if e["code"].strip()), evaluated[0])
        rep_prompt = build_repair_prompt(prompt, seed_cand["code"], seed_cand["detail"])
        rep_seeds = [seed_base + 100000 + 10000 * (i + 1) for i in range(k)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
            futs = [
                ex.submit(
                    query_candidate,
                    base_url,
                    api_key,
                    rep_prompt,
                    temperature=temperature,
                    seed=s,
                    max_tokens=min(max_tokens, max(repair_budget + 4096, 8192)),
                    loop_depth=loop_depth,
                    loop_cd_omega=loop_cd_omega,
                    reasoning_budget=repair_budget,
                )
                for s in rep_seeds
            ]
            rep_resps = [f.result() for f in futs]

        rep_eval: List[Dict[str, Any]] = []
        for j, r in enumerate(rep_resps):
            code = extract_code_block(r["content"])
            ok, detail = run_code_verifier(code, test_cmd, solution_filename, test_timeout_s)
            rep_eval.append({
                "idx": len(evaluated) + j,
                "stage": f"repair_bo{k}_t{loop_depth}",
                "passed": ok,
                "detail": detail,
                "code": code,
                "predicted_n": r["predicted_n"],
                "tok_s": r["tok_s"],
                "wall_s": r["wall_s"],
                "finish_reason": r["finish_reason"],
                "content": r["content"],
            })
        evaluated.extend(rep_eval)
        stages.append({
            "stage": f"repair_bo{k}_t{loop_depth}",
            "candidates": [{k_: v_ for k_, v_ in e.items() if k_ not in ("content", "code")} for e in rep_eval],
        })
        passing = [e for e in evaluated if e["passed"]]

    # Stage 3: CodeT self-generated edge-case assert cross-voting (when >=2 pass) + median tie-break
    codet_triggered = False
    codet_diag: Dict[str, Any] = {}
    if len(passing) >= 2 and codet and solution_filename.endswith(".py"):
        codet_triggered = True
        asserts, codet_wall = generate_codet_asserts(
            base_url, api_key, prompt, passing[0]["code"], seed=seed_base + 250000, codet_budget=codet_budget
        )
        chosen, codet_diag = run_codet_assert_vote(passing, asserts)
        codet_diag["gen_wall_s"] = codet_wall
        stages.append({"stage": "codet_cross_vote", **codet_diag})
    elif passing:
        chosen = _pick_median(passing)
    else:
        chosen = evaluated[0]

    return {
        "mode": "code-repair" if repair else ("code-codet" if codet else "code"),
        "escalated": escalate,
        "repair_triggered": repair_triggered,
        "codet_triggered": codet_triggered,
        "codet_diag": codet_diag,
        "verified_pass": bool(passing),
        "chosen_stage": chosen["stage"],
        "chosen_idx": chosen["idx"],
        "code": chosen["code"],
        "content": chosen["content"],
        "total_wall_s": round(time.monotonic() - t_start, 3),
        "stages": stages,
    }


def solve_math_tts(
    prompt: str,
    *,
    k: int = 4,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    loop_depth: int = 2,
    loop_cd_omega: float = 0.20,
    reasoning_budget: int = 12288,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    seed_base: int = 1000,
) -> Dict[str, Any]:
    """Parallel Best-of-K math solver using self-consistency majority voting on \\boxed{} answers."""
    t_start = time.monotonic()
    seeds = [seed_base + 10000 * (i + 1) for i in range(k)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        futs = [
            ex.submit(
                query_candidate,
                base_url,
                api_key,
                prompt,
                temperature=temperature,
                seed=s,
                max_tokens=max_tokens,
                loop_depth=loop_depth,
                loop_cd_omega=loop_cd_omega,
                reasoning_budget=reasoning_budget,
            )
            for s in seeds
        ]
        resps = [f.result() for f in futs]

    answers: List[Optional[str]] = []
    for r in resps:
        ans = extract_boxed_answer(r["content"]) or extract_boxed_answer(r["reasoning"])
        answers.append(ans)

    votes = collections.Counter(a for a in answers if a is not None)
    if votes:
        max_count = max(votes.values())
        tied = [a for a, cnt in votes.items() if cnt == max_count]
        def median_len(ans_val: str) -> int:
            lens = sorted(r["predicted_n"] for r, a in zip(resps, answers) if a == ans_val)
            return lens[len(lens) // 2]
        winner_ans = min(tied, key=median_len)
        matching_idxs = sorted((i for i, a in enumerate(answers) if a == winner_ans), key=lambda i: resps[i]["predicted_n"])
        chosen_idx = matching_idxs[len(matching_idxs) // 2]
    else:
        winner_ans = None
        chosen_idx = 0

    return {
        "mode": "math",
        "k": k,
        "answer": winner_ans,
        "votes": dict(votes),
        "chosen_idx": chosen_idx,
        "content": resps[chosen_idx]["content"],
        "total_wall_s": round(time.monotonic() - t_start, 3),
        "candidates": [
            {
                "idx": i,
                "answer": answers[i],
                "predicted_n": r["predicted_n"],
                "tok_s": r["tok_s"],
                "wall_s": r["wall_s"],
                "finish_reason": r["finish_reason"],
            }
            for i, r in enumerate(resps)
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hermes Parallel Best-of-K TTS, Stderr-Repair & CodeT Solver")
    ap.add_argument("mode", choices=["code", "code-repair", "code-codet", "math"])
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--loop-depth", type=int, default=1)
    ap.add_argument("--loop-cd-omega", type=float, default=0.0)
    ap.add_argument("--reasoning-budget", type=int, default=12288)
    ap.add_argument("--repair-budget", type=int, default=8192)
    ap.add_argument("--codet-budget", type=int, default=768)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--test-cmd", default="", help="(code modes) verifier command; {solution} expands to solution path")
    ap.add_argument("--solution-filename", default="solution.py")
    ap.add_argument("--escalate", action="store_true", help="try fast T=1 first and escalate to T=2+CD BoK on failure")
    ap.add_argument("--repair", action="store_true", help="enable Stage-2 stderr-guided parallel BoK repair on 0-pass")
    ap.add_argument("--codet", action="store_true", help="enable CodeT self-generated edge-case assert cross-voting when >=2 pass")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt.strip():
        ap.error("Provide --prompt or --prompt-file")

    api_key = resolve_api_key(args.api_key or None)
    if args.mode in ("code", "code-repair", "code-codet"):
        use_repair = args.repair or (args.mode == "code-repair")
        use_codet = args.codet or (args.mode == "code-codet")
        res = solve_code_tts(
            prompt,
            k=args.k,
            test_cmd=args.test_cmd or None,
            solution_filename=args.solution_filename,
            escalate=args.escalate,
            repair=use_repair,
            codet=use_codet,
            base_url=args.base_url,
            api_key=api_key,
            loop_depth=args.loop_depth,
            loop_cd_omega=args.loop_cd_omega,
            reasoning_budget=args.reasoning_budget,
            repair_budget=args.repair_budget,
            codet_budget=args.codet_budget,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed_base=args.seed,
        )
    else:
        res = solve_math_tts(
            prompt,
            k=args.k,
            base_url=args.base_url,
            api_key=api_key,
            loop_depth=args.loop_depth,
            loop_cd_omega=args.loop_cd_omega,
            reasoning_budget=args.reasoning_budget,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed_base=args.seed,
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k_: v_ for k_, v_ in res.items() if k_ != "content"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
