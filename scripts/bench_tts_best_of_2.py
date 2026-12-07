#!/usr/bin/env python3
"""Phase 14B-3: Parallel Slot-2 Test-Time Scaling (Best-of-2 + Unit-Test-Verified Retry) on LCB v6.

Uses a live `--parallel 2` llama-server instance to evaluate:
  1. Single-pass baseline (1 attempt at optimal loop depth & omega)
  2. Parallel Best-of-2 with public-example unit-test verification:
     - Dispatches 2 independent stochastic samples concurrently across Slot 0 and Slot 1
       (temp=0.6, top_p=0.95, top_k=20, distinct deterministic seeds).
     - Runs each candidate against the problem's PUBLIC example test cases only (no private-test leakage!).
     - Selects the first candidate passing all public tests (breaking ties by shorter wall/token count),
       falling back to candidate 0 if neither passes all public tests.
     - Grades the selected solution against ALL public + private LCB v6 test cases.

Measures exact accuracy lift, pass@2 oracle ceiling, and real wall-time overhead under `--parallel 2`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(SCRIPT_DIR))

import amdgpu_guard as guard
import bench_lcb_aime_paired as paired
import qwen4_eval as q4e


def grade_public_only(item: Dict[str, Any], code: str) -> Tuple[bool, str]:
    """Run candidate strictly against public example test cases (zero private-test leakage)."""
    pub_item = dict(item)
    pub_item["private_test_cases"] = "[]"
    return paired.grade_lcb_problem(pub_item, code, per_test_timeout=2.5, max_tests=25)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--loop-adapter", default=paired.DEFAULT_LOOP_T2)
    ap.add_argument("--arm", default="t2_w0.20", help="Arm spec (e.g. t2_w0.20, t2_w0.25, t3)")
    ap.add_argument("--dataset-dir", default="runs/phase13_opt13/13c2/datasets")
    ap.add_argument("--n-lcb", type=int, default=60)
    ap.add_argument("--difficulties", default="medium,hard", help="Comma-separated LCB difficulties to evaluate")
    ap.add_argument("--k", type=int, default=2, choices=[2, 4], help="Number of parallel TTS candidates (2 or 4)")
    ap.add_argument("--ctx-size", type=int, default=131072, help="Total KV context size across --parallel K slots")
    ap.add_argument("--reasoning-budget", type=int, default=-1, help="Per-request reasoning_budget_tokens (-1 = unlimited)")
    ap.add_argument(
        "--reasoning-budget-message",
        default="\nI need to wrap up my reasoning now and output the final complete solution.\n",
        help="Message injected before </think> when reasoning budget is exhausted",
    )
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--port", type=int, default=18144)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    diffs = {d.strip().lower() for d in args.difficulties.split(",") if d.strip()}
    _, lcb_all = paired.select_datasets(Path(args.dataset_dir), n_aime=0, n_lcb=args.n_lcb)
    lcb = [it for it in lcb_all if it.get("difficulty", "").lower() in diffs]
    depth, omega = paired.parse_arm_spec(args.arm)
    print(f"Slot-{args.k} TTS Best-of-{args.k}: n={len(lcb)} LCB problems ({sorted(diffs)}) | arm={args.arm} (T={depth}, omega={omega}) | ctx={args.ctx_size} | budget={args.reasoning_budget} | max_tokens={args.max_tokens}", flush=True)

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
            "seeds": [20000 + idx + 30000 * j for j in range(args.k)],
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
        "--loop-adapter", args.loop_adapter,
        "--loop-cd-omega", f"{omega:.2f}",
        "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "none", "--lazy-mode", "off",
        "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--parallel", str(args.k), "--no-kv-unified",
        "--ctx-size", str(args.ctx_size),
        "--batch-size", "1024", "--ubatch-size", "1024",
        "--ctx-checkpoints", "2", "--no-context-shift", "--cache-reuse", "0", "--cache-ram", "0",
        "--slot-prompt-similarity", "0.50",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--backend-sampling",
        "--jinja", "--reasoning-budget", "-1", "--metrics",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_path.with_suffix(".ckpt.json")
    done_by_id: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for rec in json.loads(ckpt_path.read_text()):
            done_by_id[rec["id"]] = rec

    t_all = time.monotonic()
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

            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.k) as ex:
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
                        args.reasoning_budget_message if args.reasoning_budget >= 0 else "",
                    )
                    for s in task["seeds"]
                ]
                resps = [f.result() for f in futs]
            batch_wall_s = time.monotonic() - t0

            cands: List[Dict[str, Any]] = []
            for r in resps:
                code = paired.extract_python_code(r["content"])
                pub_ok, _ = grade_public_only(task["lcb_item"], code)
                full_ok, full_msg = paired.grade_lcb_problem(task["lcb_item"], code)
                cands.append({
                    "pub_pass": pub_ok,
                    "full_pass": full_ok,
                    "detail": full_msg,
                    "predicted_n": r["predicted_n"],
                    "tok_s": r["tok_s"],
                    "wall_s": r["wall_s"],
                    "finish_reason": r["finish_reason"],
                })

            # Selection policy using ONLY public test verification (zero private leakage)
            def choose_best(sub: List[Dict[str, Any]]) -> int:
                pub_indices = [i for i, c in enumerate(sub) if c["pub_pass"]]
                if pub_indices:
                    return min(pub_indices, key=lambda i: sub[i]["predicted_n"])
                return 0

            chosen_k = choose_best(cands)
            chosen_2 = choose_best(cands[:2])
            rec: Dict[str, Any] = {
                "id": task["id"],
                "difficulty": task["difficulty"],
                "k": args.k,
                "pair_wall_s": round(batch_wall_s, 3),
                "batch_wall_s": round(batch_wall_s, 3),
                "cands": cands,
                "cand0": cands[0],
                "cand1": cands[1],
                "chosen_idx": chosen_k,
                "chosen_bo2_idx": chosen_2,
                "single_pass": cands[0]["full_pass"],
                "bo2_verified_pass": cands[chosen_2]["full_pass"],
                "bok_verified_pass": cands[chosen_k]["full_pass"],
                "oracle_pass_at_2": any(c["full_pass"] for c in cands[:2]),
                "oracle_pass_at_k": any(c["full_pass"] for c in cands),
            }
            records.append(rec)
            done_by_id[task["id"]] = rec
            if (idx + 1) % 5 == 0 or (idx + 1) == len(tasks):
                s1 = sum(1 for x in records if x["single_pass"])
                b2 = sum(1 for x in records if x["bo2_verified_pass"])
                bk = sum(1 for x in records if x["bok_verified_pass"])
                ok = sum(1 for x in records if x["oracle_pass_at_k"])
                mw = sum(x["batch_wall_s"] for x in records) / len(records)
                print(f"[TTS Bo{args.k}] {len(records)}/{len(tasks)} | single={s1}/{len(records)} | bo2={b2}/{len(records)} | bo{args.k}={bk}/{len(records)} | oracle@{args.k}={ok}/{len(records)} | mean_wall={mw:.1f}s", flush=True)
                ckpt_path.write_text(json.dumps(records, indent=2))
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        time.sleep(2.0)

    def summarize(arr: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(arr)
        s1 = sum(1 for x in arr if x["single_pass"])
        b2 = sum(1 for x in arr if x["bo2_verified_pass"])
        bk = sum(1 for x in arr if x.get("bok_verified_pass", x["bo2_verified_pass"]))
        o2 = sum(1 for x in arr if x["oracle_pass_at_2"])
        ok = sum(1 for x in arr if x.get("oracle_pass_at_k", x["oracle_pass_at_2"]))
        return {
            "total": n,
            "k": args.k,
            "single_pass": s1,
            "single_pct": round(100.0 * s1 / max(n, 1), 2),
            "bo2_verified_pass": b2,
            "bo2_verified_pct": round(100.0 * b2 / max(n, 1), 2),
            "bo2_gain_pp": round(100.0 * (b2 - s1) / max(n, 1), 2),
            f"bo{args.k}_verified_pass": bk,
            f"bo{args.k}_verified_pct": round(100.0 * bk / max(n, 1), 2),
            f"bo{args.k}_gain_pp": round(100.0 * (bk - s1) / max(n, 1), 2),
            "oracle_pass_at_2": o2,
            "oracle_pass_at_2_pct": round(100.0 * o2 / max(n, 1), 2),
            f"oracle_pass_at_{args.k}": ok,
            f"oracle_pass_at_{args.k}_pct": round(100.0 * ok / max(n, 1), 2),
            "mean_single_wall_s": round(sum(x["cand0"]["wall_s"] for x in arr) / max(n, 1), 2),
            "mean_batch_wall_s": round(sum(x.get("batch_wall_s", x["pair_wall_s"]) for x in arr) / max(n, 1), 2),
        }

    summary = {
        "arm": args.arm,
        "k": args.k,
        "ctx_size": args.ctx_size,
        "reasoning_budget": args.reasoning_budget,
        "loop_depth": depth,
        "loop_cd_omega": omega,
        "max_tokens": args.max_tokens,
        "total_wall_s": round(time.monotonic() - t_all, 1),
        "overall": summarize(records),
        "by_difficulty": {
            d: summarize([x for x in records if x["difficulty"] == d])
            for d in sorted(diffs)
        },
    }
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(f"\n=== SLOT-{args.k} TTS BEST-OF-{args.k} SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
