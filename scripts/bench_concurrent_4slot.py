#!/usr/bin/env python3
"""Phase 16B / 16E: Guarded 4-Slot Concurrent Decode Throughput & Stress Benchmark.

Measures real multi-slot concurrent aggregate decode throughput (n=12 under D=2 MTP)
and temp=0.6 backend-sampling stability on `--parallel 4` profiles (`UD-Q4_K_XL` 4x32K
and `GSQ-RCO IQ3_S` 4x64K) across both T=1 and T=2+CD (omega=0.20) modes.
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
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))

import amdgpu_guard as guard
import qwen4_eval as q4e

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_LOOP_T2 = str(_MODELS_DIR / "qwen4-35b-a3b/looped-qwen4-35b-a3b/loop_qwen4_35b_t2.gguf")
DEFAULT_MMPROJ = str(_MODELS_DIR / "qwen4-35b-a3b/mmproj-bf16/mmproj-BF16.gguf")

PROMPTS = [
    (
        "Design and implement a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 "
        "with explicit acquire/release memory ordering, cache-line padding to prevent false sharing, "
        "and a formal proof of linearizability. Include full code and complexity analysis."
    ),
    (
        "Explain how a B+ tree with optimistic lock coupling handles concurrent splits and merges under "
        "high contention. Write a clean Python 3 reference implementation supporting range scans, "
        "bulk loading, and delete rebalancing, then analyze worst-case disk I/O."
    ),
    (
        "Derive the Fast Walsh-Hadamard Transform (FWHT) for XOR, AND, and OR convolution in O(N log N). "
        "Provide a complete Python 3 implementation of all three transforms with modular arithmetic "
        "modulo 998244353, plus worked numerical examples verifying each convolution."
    ),
    (
        "Implement a full Aho-Corasick multi-pattern string matcher in Python 3 that constructs failure "
        "links and dictionary suffix links in linear time, handles overlapping matches, and includes "
        "an asymptotic time and memory complexity proof."
    ),
]


def query_slot(
    port: int,
    prompt: str,
    *,
    seed: int,
    max_tokens: int,
    enable_thinking: bool,
    loop_depth: int,
    loop_cd_omega: float,
    reasoning_budget: int = -1,
    temperature: float = 0.6,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "loop_depth": loop_depth,
        "loop_cd_omega": loop_cd_omega,
    }
    if reasoning_budget >= 0:
        body["reasoning_budget"] = reasoning_budget
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    tim = d.get("timings", {})
    msg = d["choices"][0]["message"]
    return {
        "ok": True,
        "predicted_n": int(tim.get("predicted_n", 0)),
        "predicted_ms": round(float(tim.get("predicted_ms", 0.0)), 2),
        "predicted_per_second": round(float(tim.get("predicted_per_second", 0.0)), 2),
        "prompt_n": int(tim.get("prompt_n", 0)),
        "prompt_ms": round(float(tim.get("prompt_ms", 0.0)), 2),
        "wall_s": round(wall_s, 3),
        "finish_reason": d["choices"][0].get("finish_reason"),
        "content_len": len(msg.get("content") or ""),
        "reasoning_len": len(msg.get("reasoning_content") or ""),
    }


def run_wave(
    port: int,
    n_slots: int,
    *,
    label: str,
    max_tokens: int,
    enable_thinking: bool,
    loop_depth: int,
    loop_cd_omega: float,
    reasoning_budget: int,
    seed_base: int,
    temperature: float = 0.6,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_slots) as ex:
        futs = [
            ex.submit(
                query_slot,
                port,
                PROMPTS[i % len(PROMPTS)],
                seed=seed_base + i * 101,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                loop_depth=loop_depth,
                loop_cd_omega=loop_cd_omega,
                reasoning_budget=reasoning_budget,
                temperature=temperature,
                api_key=api_key,
            )
            for i in range(n_slots)
        ]
        results = []
        errors = 0
        for f in futs:
            try:
                results.append(f.result())
            except Exception as exc:
                errors += 1
                results.append({"ok": False, "error": str(exc), "predicted_n": 0, "predicted_per_second": 0.0})
    wall_s = time.monotonic() - t0
    tot_tok = sum(r.get("predicted_n", 0) for r in results)
    sum_slot_tps = sum(r.get("predicted_per_second", 0.0) for r in results)
    agg_wall_tps = tot_tok / max(wall_s, 1e-6)
    return {
        "label": label,
        "n_slots": n_slots,
        "errors": errors,
        "wall_s": round(wall_s, 3),
        "total_predicted_n": tot_tok,
        "agg_wall_tok_s": round(agg_wall_tps, 2),
        "sum_slot_tok_s": round(sum_slot_tps, 2),
        "mean_slot_tok_s": round(sum_slot_tps / max(n_slots, 1), 2),
        "slots": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--loop-adapter", default=DEFAULT_LOOP_T2)
    ap.add_argument("--loop-cd-omega", type=float, default=0.20)
    ap.add_argument("--loop-depth-think", type=int, default=2)
    ap.add_argument("--spec-draft-n-max", type=int, default=2)
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--port", type=int, default=18160)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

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
        "--parallel", str(args.parallel), "--no-kv-unified",
        "--ctx-size", str(args.ctx_size),
        "--batch-size", "1024", "--ubatch-size", "1024",
        "--ctx-checkpoints", "2", "--no-context-shift", "--cache-reuse", "0", "--cache-ram", "0",
        "--slot-prompt-similarity", "0.50",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.spec_draft_n_max),
        "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "14",
        "--backend-sampling",
        "--jinja", "--reasoning-budget", "896", "--reasoning-format", "deepseek", "--metrics",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.loop_adapter:
        cmd.extend(["--loop-adapter", args.loop_adapter, "--loop-cd-omega", str(args.loop_cd_omega), "--loop-auto-thinking"])
    if args.mmproj:
        cmd.extend(["--mmproj", args.mmproj, "--no-mmproj-offload", "--mmproj-idle-unload", "60"])

    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    waves: List[Dict[str, Any]] = []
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

        # Short warmup on slot 0
        query_slot(args.port, "Say ok.", seed=1, max_tokens=16, enable_thinking=False, loop_depth=1, loop_cd_omega=0.0)

        for r_idx in range(args.rounds):
            w_t1 = run_wave(
                args.port, args.parallel,
                label=f"r{r_idx+1}_t1_nonthink",
                max_tokens=args.max_tokens,
                enable_thinking=False,
                loop_depth=1,
                loop_cd_omega=0.0,
                reasoning_budget=0,
                seed_base=1000 + r_idx * 1000,
            )
            print(
                f"[{w_t1['label']}] err={w_t1['errors']} agg_wall={w_t1['agg_wall_tok_s']} tok/s "
                f"sum_slot={w_t1['sum_slot_tok_s']} tok/s mean_slot={w_t1['mean_slot_tok_s']} tok/s wall={w_t1['wall_s']}s",
                flush=True,
            )
            waves.append(w_t1)

            if args.loop_adapter:
                w_t2 = run_wave(
                    args.port, args.parallel,
                    label=f"r{r_idx+1}_t2cd_think",
                    max_tokens=args.max_tokens,
                    enable_thinking=True,
                    loop_depth=args.loop_depth_think,
                    loop_cd_omega=args.loop_cd_omega,
                    reasoning_budget=256,
                    seed_base=5000 + r_idx * 1000,
                )
                print(
                    f"[{w_t2['label']}] err={w_t2['errors']} agg_wall={w_t2['agg_wall_tok_s']} tok/s "
                    f"sum_slot={w_t2['sum_slot_tok_s']} tok/s mean_slot={w_t2['mean_slot_tok_s']} tok/s wall={w_t2['wall_s']}s",
                    flush=True,
                )
                waves.append(w_t2)

        sample_active = guard.sample_gpu(device_dir, sensors)
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        time.sleep(2.0)

    t1_waves = [w for w in waves if "t1_" in w["label"]]
    t2_waves = [w for w in waves if "t2cd_" in w["label"]]
    out = {
        "model": Path(args.model).name,
        "server_bin": args.server_bin,
        "parallel": args.parallel,
        "spec_draft_n_max": args.spec_draft_n_max,
        "ctx_size": args.ctx_size,
        "max_tokens": args.max_tokens,
        "total_errors": sum(w["errors"] for w in waves),
        "t1_mean_agg_wall_tok_s": round(sum(w["agg_wall_tok_s"] for w in t1_waves) / max(len(t1_waves), 1), 2),
        "t1_mean_sum_slot_tok_s": round(sum(w["sum_slot_tok_s"] for w in t1_waves) / max(len(t1_waves), 1), 2),
        "t2cd_mean_agg_wall_tok_s": round(sum(w["agg_wall_tok_s"] for w in t2_waves) / max(len(t2_waves), 1), 2),
        "t2cd_mean_sum_slot_tok_s": round(sum(w["sum_slot_tok_s"] for w in t2_waves) / max(len(t2_waves), 1), 2),
        "active_free_vram_mib": round((sample_active["vram_total"] - sample_active["vram_used"]) / (1024 * 1024), 1),
        "active_gtt_mib": round(sample_active["gtt_used"] / (1024 * 1024), 1),
        "waves": waves,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "waves"}, indent=2))
    return 0 if out["total_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
