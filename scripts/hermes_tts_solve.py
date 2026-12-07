#!/usr/bin/env python3
"""Reusable Parallel Test-Time Scaling (TTS) & Adaptive Depth Escalation Helper for Hermes.

Works directly against any OpenAI-compatible local `llama-server` endpoint
(default `http://127.0.0.1:8080/v1`) serving Qwen4-35B-A3B with dynamic LoopCD (`T=1` / `T=2+CD`)
and `--parallel 2` or `--parallel 4`:

Modes:
  1. `code`: Dispatches K parallel candidates (default K=2 or K=4), runs each candidate against
     a user-provided test script/command in an isolated temp directory, and returns the winning
     verified solution (breaking ties by shortest generated token count).
     Supports `--escalate` (fast `T=1` pass first -> parallel `T=2+CD` Best-of-K retry on failure).
  2. `math`: Dispatches K parallel candidates (default K=2 or K=4) with `T=2+CD` (`omega=0.20`),
     extracts `\\boxed{...}` final answers, and returns the majority-voted answer (breaking ties
     by shortest coherent reasoning chain).

Examples:
  python3 scripts/hermes_tts_solve.py code --prompt-file problem.txt --test-cmd "pytest -q" --k 2 --escalate
  python3 scripts/hermes_tts_solve.py math --prompt "Find the remainder when 2^100 is divided by 17." --k 4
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
    blocks = re.findall(r"```(?:python3?|py|cpp|c\+\+|bash|sh|json|rust|go|js|ts)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def extract_boxed_answer(text: str) -> Optional[str]:
    if not text:
        return None
    # Handle nested braces up to 2 levels inside \boxed{...}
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
    loop_depth: int = 2,
    loop_cd_omega: float = 0.20,
    reasoning_budget: int = -1,
    reasoning_budget_message: str = "\nI need to wrap up my reasoning now and output the final complete solution.\n",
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
        "loop_depth": loop_depth,
        "loop_cd_omega": loop_cd_omega,
    }
    if reasoning_budget >= 0:
        body["reasoning_budget_tokens"] = reasoning_budget
        if reasoning_budget_message:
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


def run_code_verifier(code: str, test_cmd: str, solution_filename: str = "solution.py", timeout_s: float = 15.0) -> Tuple[bool, str]:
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
            return True, (proc.stdout.strip() or "ok")[:240]
        detail = (proc.stderr.strip() or proc.stdout.strip() or f"rc={proc.returncode}")[-240:]
        return False, detail


def solve_code_tts(
    prompt: str,
    *,
    k: int = 2,
    test_cmd: Optional[str] = None,
    solution_filename: str = "solution.py",
    escalate: bool = False,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    loop_depth: int = 2,
    loop_cd_omega: float = 0.20,
    reasoning_budget: int = -1,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    seed_base: int = 1000,
    test_timeout_s: float = 15.0,
) -> Dict[str, Any]:
    """Parallel Best-of-K coding solver with optional T=1 -> T=2+CD adaptive escalation."""
    t_start = time.monotonic()
    stages: List[Dict[str, Any]] = []

    if escalate:
        # Stage 1: Fast T=1 single pass
        r_fast = query_candidate(
            base_url, api_key, prompt,
            temperature=temperature, seed=seed_base, max_tokens=max_tokens,
            loop_depth=1, loop_cd_omega=0.0, reasoning_budget=reasoning_budget,
        )
        code_fast = extract_code_block(r_fast["content"])
        passed, msg = (True, "no_verifier") if not test_cmd else run_code_verifier(code_fast, test_cmd, solution_filename, test_timeout_s)
        stages.append({"stage": "t1_fast", "passed": passed, "detail": msg, "candidate": r_fast})
        if passed:
            return {
                "mode": "code",
                "escalated": False,
                "verified_pass": passed,
                "chosen_stage": "t1_fast",
                "chosen_idx": 0,
                "code": code_fast,
                "content": r_fast["content"],
                "total_wall_s": round(time.monotonic() - t_start, 3),
                "stages": stages,
            }

    # Parallel Best-of-K stage at target depth (e.g. T=2+CD omega=0.20)
    seeds = [seed_base + 10000 * (i + 1) for i in range(k)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        futs = [
            ex.submit(
                query_candidate,
                base_url, api_key, prompt,
                temperature=temperature, seed=s, max_tokens=max_tokens,
                loop_depth=loop_depth, loop_cd_omega=loop_cd_omega,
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
            "passed": ok,
            "detail": detail,
            "code": code,
            "predicted_n": r["predicted_n"],
            "tok_s": r["tok_s"],
            "wall_s": r["wall_s"],
            "finish_reason": r["finish_reason"],
            "content": r["content"],
        })

    passing = [e for e in evaluated if e["passed"]]
    chosen = min(passing, key=lambda e: e["predicted_n"]) if passing else evaluated[0]
    stages.append({"stage": f"bo{k}_t{loop_depth}", "candidates": [{k_: v_ for k_, v_ in e.items() if k_ not in ("content", "code")} for e in evaluated]})

    return {
        "mode": "code",
        "escalated": escalate,
        "verified_pass": bool(passing),
        "chosen_stage": f"bo{k}_t{loop_depth}",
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
    reasoning_budget: int = -1,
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
                base_url, api_key, prompt,
                temperature=temperature, seed=s, max_tokens=max_tokens,
                loop_depth=loop_depth, loop_cd_omega=loop_cd_omega,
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
        # Break ties by shortest predicted_n among candidates producing that answer
        def best_len(ans_val: str) -> int:
            return min(r["predicted_n"] for r, a in zip(resps, answers) if a == ans_val)
        winner_ans = min(tied, key=best_len)
        chosen_idx = min((i for i, a in enumerate(answers) if a == winner_ans), key=lambda i: resps[i]["predicted_n"])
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
    ap = argparse.ArgumentParser(description="Hermes Parallel Best-of-K TTS & Adaptive Escalation Helper")
    ap.add_argument("mode", choices=["code", "math"])
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--loop-depth", type=int, default=2)
    ap.add_argument("--loop-cd-omega", type=float, default=0.20)
    ap.add_argument("--reasoning-budget", type=int, default=-1)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--test-cmd", default="", help="(code mode) shell command to verify solution; {solution} expands to solution file path")
    ap.add_argument("--solution-filename", default="solution.py")
    ap.add_argument("--escalate", action="store_true", help="(code mode) try fast T=1 first and escalate to T=2+CD BoK on failure")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt.strip():
        ap.error("Provide --prompt or --prompt-file")

    api_key = resolve_api_key(args.api_key or None)
    if args.mode == "code":
        res = solve_code_tts(
            prompt,
            k=args.k,
            test_cmd=args.test_cmd or None,
            solution_filename=args.solution_filename,
            escalate=args.escalate,
            base_url=args.base_url,
            api_key=api_key,
            loop_depth=args.loop_depth,
            loop_cd_omega=args.loop_cd_omega,
            reasoning_budget=args.reasoning_budget,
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
