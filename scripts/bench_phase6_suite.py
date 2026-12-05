#!/usr/bin/env python3
"""Phase 6 modernized benchmark suite (Bonsai 2.5 / URI methodology) for Qwen4-35B-A3B on R9700.

Covers the workloads blind in qualify10:
  1. 32K and 49K server-level long-context prefill/TTFT/decode + Needle-in-a-Haystack (single & dual-slot 32K)
  2. Full-length Official Thinking (temp=1.0, top_p=0.95, top_k=20, 500-1500 tok traces)
  3. Sustained strict JSON Schema grammar throughput (~400-600 tok structured output)
  4. End-to-end step attribution (server step wall ms vs GPU verify + Vulkan kernel sum vs CPU engram/host residual)
"""
import argparse
import concurrent.futures
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import amdgpu_guard as disiri_guard
import qwen4_eval as q4e

MIB = disiri_guard.MIB


def make_haystack(target_tokens: int, needle_sentence: str, needle_pos_frac: float = 0.52, seed_idx: int = 0) -> str:
    """Generate deterministic technical filler prose of roughly `target_tokens` tokens with an embedded needle."""
    # ~1 token per 4.1 chars for technical English prose
    para_templates = [
        "Subsystem {i} telemetry log: thermal headroom remained nominal across rack {r}, voltage rail {v}mV stayed within tolerance, and NVMe queue depth averaged {q} IOPS under steady telemetry streaming without packet drops.",
        "Archive record {i}: firmware verification passed checksum group {r}, cache coherency domain {v} reported zero corrected ECC events, and scheduler latency percentiles held at p50={q}us and p99={p99}us.",
        "Calibration note {i}: acoustic sensor array {r} recorded ambient baseline {v}dB while optical transceiver lane {q} maintained link training lock at 100G-LR4 with BER below 1e-12 across interval {p99}.",
        "Dispatch summary {i}: storage controller {r} flushed write-back journal segment {v} to tier-2 parity stripe {q} and verified metadata B-tree epoch {p99} during background scrubbing.",
    ]
    # Calibrated on Qwen4 tokenizer: ~54.7 tokens per paragraph
    n_paras = max(40, int(target_tokens / 55.0))
    needle_idx = max(1, min(n_paras - 1, int(n_paras * needle_pos_frac)))
    lines: List[str] = []
    for i in range(n_paras):
        if i == needle_idx:
            lines.append(f"\nCRITICAL AUDIT RECORD: {needle_sentence}\n")
        tmpl = para_templates[(i + seed_idx) % len(para_templates)]
        lines.append(tmpl.format(i=i + 1 + seed_idx * 10000, r=(i % 16) + 1, v=810 + (i % 90), q=12 + (i % 64), p99=95 + (i % 140)))
    return "\n".join(lines)


def stream_chat(
    port: int,
    api_key: str,
    prompt: str,
    payload_extra: Dict[str, Any],
    max_tokens: int = 1024,
    timeout_s: float = 420.0,
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body: Dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": False,
    }
    body.update(payload_extra)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.monotonic()
    ttft_any: Optional[float] = None
    ttft_content: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    timings: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if "timings" in chunk:
                timings = chunk["timings"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                cc = delta.get("content")
                if rc:
                    if ttft_any is None:
                        ttft_any = time.monotonic() - t0
                    reasoning_parts.append(rc)
                if cc:
                    if ttft_any is None:
                        ttft_any = time.monotonic() - t0
                    if ttft_content is None:
                        ttft_content = time.monotonic() - t0
                    content_parts.append(cc)
    wall_s = time.monotonic() - t0
    pred_n = int(timings.get("predicted_n") or 0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    draft_n = int(timings.get("draft_n") or 0)
    draft_acc = int(timings.get("draft_n_accepted") or 0)
    n_steps = max(1, pred_n - draft_acc) if pred_n > 0 else 0
    return {
        "wall_s": round(wall_s, 3),
        "ttft_any_s": round(ttft_any, 3) if ttft_any is not None else None,
        "ttft_content_s": round(ttft_content, 3) if ttft_content is not None else None,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "reasoning_chars": len("".join(reasoning_parts)),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": round(float(timings.get("prompt_ms") or 0.0), 2),
        "prompt_per_sec": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "predicted_per_sec": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "draft_accept_pct": round(100.0 * draft_acc / draft_n, 2) if draft_n > 0 else None,
        "n_steps": n_steps,
        "tok_per_step": round(pred_n / n_steps, 3) if n_steps > 0 else None,
        "step_wall_ms": round(pred_ms / n_steps, 3) if n_steps > 0 else None,
    }


def wait_ready(port: int, api_key: str, timeout_s: float = 180.0) -> None:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=3.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server on port {port} did not become healthy within {timeout_s}s")


def run_attribution_probe(
    bench_bin: str,
    model: str,
    engram: str,
    extra_env: Dict[str, str],
    device_dir: Path,
    sensors: Dict[str, Path],
) -> Dict[str, Any]:
    """Measure raw GPU kernel time (GGML_VK_PERF_LOGGER=1) vs wall ms per step for p1/p3/p4 @ d=0 and d=32768."""
    env = os.environ.copy()
    ld_lib = str(Path(bench_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = ld_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["LLAMA_BENCH_PLE"] = engram
    env.update(extra_env)

    # 1) Wall-time micro-bench (no perf logger overhead) for p3, p4, tg32 at d=4 (steady-state, no d=0 state reset) and d=32768
    cmd_wall = [
        bench_bin, "-m", model, "-dev", "Vulkan1", "-sm", "none", "-ngl", "999",
        "-ot", "per_layer_token_embd=CPU", "-lm", "none", "-lzm", "off",
        "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "1024",
        "-p", "3,4", "-n", "32", "-d", "4,32768", "-r", "2", "-o", "json",
    ]
    p1 = subprocess.run(cmd_wall, env=env, capture_output=True, text=True, check=True)
    rows = json.loads(p1.stdout)
    wall_map: Dict[str, Dict[str, float]] = {}
    for r in rows:
        key = f"p{r['n_prompt']}_n{r['n_gen']}_d{r['n_depth']}"
        ts = float(r["avg_ts"])
        toks_per_step = r["n_prompt"] if r["n_prompt"] > 0 else 1
        wall_map[key] = {
            "avg_ts": round(ts, 2),
            "step_wall_ms": round(1000.0 * toks_per_step / ts, 3) if ts > 0 else 0.0,
        }

    # 2) Steady-state Vulkan GPU kernel sum for p3 @ d=4 and tg1 @ d=4 (each Vulkan Timings block = 1 graph = 1 step)
    env_perf = env.copy()
    env_perf["GGML_VK_PERF_LOGGER"] = "1"
    vk_sums: Dict[str, Dict[str, Any]] = {}
    for tag, p_arg, n_arg, d_arg in [("p3_d4", "3", "0", "4"), ("tg1_d4", "0", "4", "4")]:
        cmd_vk = [
            bench_bin, "-m", model, "-dev", "Vulkan1", "-sm", "none", "-ngl", "999",
            "-ot", "per_layer_token_embd=CPU", "-lm", "none", "-lzm", "off",
            "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "1024",
            "-p", p_arg, "-n", n_arg, "-d", d_arg, "-r", "2",
        ]
        p2 = subprocess.run(cmd_vk, env=env_perf, capture_output=True, text=True, check=True)
        combined = p2.stdout + "\n" + p2.stderr
        blocks = combined.split("Vulkan Timings:")
        last_blk = blocks[-1] if len(blocks) > 1 else ""
        total_us = 0.0
        total_dispatches = 0
        for ln in last_blk.splitlines():
            m = re.search(r":\s*(\d+)\s+x\s+[\d.]+\s+us\s*=\s*([\d.]+)\s+us", ln)
            if m:
                total_dispatches += int(m.group(1))
                total_us += float(m.group(2))
        vk_sums[tag] = {
            "vk_kernel_ms_per_step": round(total_us / 1000.0, 3),
            "dispatches_per_step": total_dispatches,
        }

    tg1_wall = wall_map.get("p0_n32_d4", {}).get("step_wall_ms", 0.0)
    tg1_vk = vk_sums.get("tg1_d4", {}).get("vk_kernel_ms_per_step", 0.0)
    p3_wall = wall_map.get("p3_n0_d4", {}).get("step_wall_ms", 0.0)
    p3_vk = vk_sums.get("p3_d4", {}).get("vk_kernel_ms_per_step", 0.0)
    return {
        "wall_bench": wall_map,
        "vk_perf": vk_sums,
        "host_submit_and_engram_delta_ms": {
            "tg1_d4": round(tg1_wall - tg1_vk, 3),
            "p3_d4": round(p3_wall - p3_vk, 3),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 6 modernized benchmark suite (32K/49K, Thinking, JSON, Attribution)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--bench-bin", default="")
    ap.add_argument("--ld-library-path", default="")
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--ubatch-size", type=int, default=1024)
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--reasoning-budget", type=int, default=1536)
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--skip-longctx", action="store_true")
    ap.add_argument("--skip-dual32k", action="store_true")
    ap.add_argument("--skip-thinking", action="store_true")
    ap.add_argument("--skip-json", action="store_true")
    ap.add_argument("--measure-attribution", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    device_dir = disiri_guard.find_drm_device()
    sensors = disiri_guard.discover_hwmon(device_dir)
    idle_before = disiri_guard.sample_gpu(device_dir, sensors)
    idle_vram = int(idle_before["vram_used"])
    idle_gtt = int(idle_before["gtt_used"])
    vram_total = int(idle_before["vram_total"])
    if idle_vram > 512 * MIB:
        raise RuntimeError(f"GPU not idle before {args.label}: {idle_vram / MIB:.1f} MiB used")
    host_before = q4e.sample_host_mem()

    extra_env = dict(kv.split("=", 1) for kv in args.env)
    env = os.environ.copy()
    ld_lib = args.ld_library_path or str(Path(args.server_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = ld_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env.update(extra_env)

    port = q4e.qd.find_free_port()
    api_key = secrets.token_hex(16)
    cmd = q4e.build_server_cmd(
        args.server_bin, args.model, args.engram, port, api_key,
        batch_size=args.batch_size, ubatch_size=args.ubatch_size,
        ctx_size=args.ctx_size, parallel=args.parallel,
        load_mode="none", lazy_mode="off", cache_ram=0,
        reasoning_budget=args.reasoning_budget, extra_args=args.extra_arg,
    )
    srv_log = out_json.with_suffix(".server.log")
    log_f = open(srv_log, "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)

    stop_mon = threading.Event()
    guard_err: List[str] = []
    mon: Dict[str, Any] = {
        "min_free_vram": vram_total - idle_vram,
        "peak_added_gtt": 0,
        "peak_hotspot": None,
        "peak_vram_c": None,
        "energy_j": 0.0,
        "min_ram_avail_mib": host_before["ram_avail_mib"],
        "max_swap_delta_mib": 0.0,
    }

    def mon_loop() -> None:
        prev_t = time.monotonic()
        while not stop_mon.is_set():
            time.sleep(0.75)
            now = time.monotonic()
            dt = max(0.0, now - prev_t)
            prev_t = now
            s = disiri_guard.sample_gpu(device_dir, sensors)
            hm = q4e.sample_host_mem()
            mon["min_ram_avail_mib"] = min(mon["min_ram_avail_mib"], hm["ram_avail_mib"])
            mon["max_swap_delta_mib"] = max(mon["max_swap_delta_mib"], hm["swap_used_mib"] - host_before["swap_used_mib"])
            if s["vram_used"] is not None:
                fv = vram_total - int(s["vram_used"])
                mon["min_free_vram"] = min(mon["min_free_vram"], fv)
                if fv < 512 * MIB:
                    guard_err.append(f"VRAM guard tripped: {fv / MIB:.1f} MiB free")
                    disiri_guard.kill_process_group(proc)
                    return
            if s["gtt_used"] is not None:
                ag = int(s["gtt_used"]) - idle_gtt
                mon["peak_added_gtt"] = max(mon["peak_added_gtt"], ag)
                if ag > 512 * MIB:
                    guard_err.append(f"GTT guard tripped: +{ag / MIB:.1f} MiB")
                    disiri_guard.kill_process_group(proc)
                    return
            if s["hotspot_c"] is not None:
                mon["peak_hotspot"] = s["hotspot_c"] if mon["peak_hotspot"] is None else max(mon["peak_hotspot"], s["hotspot_c"])
                if s["hotspot_c"] >= 100.0:
                    guard_err.append(f"Hotspot guard tripped: {s['hotspot_c']}C")
                    disiri_guard.kill_process_group(proc)
                    return
            if s["vram_c"] is not None:
                mon["peak_vram_c"] = s["vram_c"] if mon["peak_vram_c"] is None else max(mon["peak_vram_c"], s["vram_c"])
                if s["vram_c"] >= 95.0:
                    guard_err.append(f"VRAM temp guard tripped: {s['vram_c']}C")
                    disiri_guard.kill_process_group(proc)
                    return
            if s["power_w"] is not None:
                mon["energy_j"] += s["power_w"] * dt

    mon_t = threading.Thread(target=mon_loop, daemon=True)
    mon_t.start()

    results: Dict[str, Any] = {}
    t_suite0 = time.monotonic()

    try:
        wait_ready(port, api_key, timeout_s=180.0)

        # 1) Long-context 32K and 49K single-slot + needle-in-a-haystack
        if not args.skip_longctx:
            lc_res: Dict[str, Any] = {}
            for name, tgt_toks, code, seed_i in [
                ("ctx_32k", 32768, "ALPHA-7391-ZETA", 1),
                ("ctx_49k", 49152, "OMEGA-9482-KILO", 2),
            ]:
                needle = f"The authorized override verification key for sector 9 is {code}."
                hay = make_haystack(tgt_toks, needle, needle_pos_frac=0.52, seed_idx=seed_i)
                prompt = (
                    f"{hay}\n\nQuestion: State the exact authorized override verification key for sector 9 from the CRITICAL AUDIT RECORD above, "
                    "then write a concise 4-sentence technical summary explaining why deterministic checksum auditing matters in distributed storage."
                )
                r = stream_chat(
                    port, api_key, prompt,
                    {"temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}},
                    max_tokens=256,
                )
                ok = code in r["content"]
                r["passed"] = ok
                r["expected_code"] = code
                r["content_preview"] = r["content"][:220]
                del r["content"], r["reasoning"]
                lc_res[name] = r
                print(
                    f"[{args.label}] {name:12s} pass={str(ok):5s} prompt={r['prompt_n']} pp={r['prompt_per_sec']:7.1f} "
                    f"ttft={r['ttft_any_s']}s pred={r['predicted_n']} tg={r['predicted_per_sec']:6.2f} "
                    f"acc={r['draft_n_accepted']}/{r['draft_n']} step={r['step_wall_ms']}ms ({r['tok_per_step']} tok/step)",
                    flush=True,
                )
            results["long_context"] = lc_res

        # 2) Dual-slot concurrent 32K
        if not args.skip_dual32k:
            slots_spec = [
                ("slot1_32k", "COBALT-4418-DELTA", 3),
                ("slot2_32k", "AMBER-6159-SIGMA", 4),
            ]
            def run_slot(spec: Tuple[str, str, int]) -> Dict[str, Any]:
                sid, code, sidx = spec
                needle = f"The calibration checksum ID for sensor bay {sidx} is {code}."
                hay = make_haystack(32000, needle, needle_pos_frac=0.48, seed_idx=sidx)
                prompt = (
                    f"{hay}\n\nQuestion: Quote the exact calibration checksum ID for sensor bay {sidx} from the CRITICAL AUDIT RECORD, "
                    "and summarize in 3 sentences how parity stripes protect against silent corruption."
                )
                r = stream_chat(
                    port, api_key, prompt,
                    {"temperature": 0.0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}},
                    max_tokens=200,
                )
                r["slot_id"] = sid
                r["passed"] = code in r["content"]
                r["expected_code"] = code
                r["content_preview"] = r["content"][:180]
                del r["content"], r["reasoning"]
                return r

            tw0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                s_res = [f.result() for f in [ex.submit(run_slot, sp) for sp in slots_spec]]
            w_wall = round(time.monotonic() - tw0, 3)
            results["dual_32k"] = {
                "wall_s": w_wall,
                "passed": sum(1 for x in s_res if x["passed"]),
                "total": len(s_res),
                "slots": s_res,
            }
            print(
                f"[{args.label}] dual_32k     pass={results['dual_32k']['passed']}/2 wall={w_wall}s "
                f"tgs={[x['predicted_per_sec'] for x in s_res]}",
                flush=True,
            )

        # 3) Full-length Official Thinking (temp=1.0, top_p=0.95, top_k=20, 500-1500 tok traces)
        if not args.skip_thinking:
            think_tasks = [
                {
                    "id": "think_scheduling",
                    "prompt": (
                        "Four compute jobs A, B, C, D must run sequentially on a single GPU. "
                        "Durations: A=7 min, B=4 min, C=9 min, D=6 min. "
                        "Constraints: A must finish before C starts; B must finish before D starts; "
                        "and we want to minimize the sum of completion times (C_A + C_B + C_C + C_D) across all valid topological orderings. "
                        "Work through all valid orderings carefully, find the exact minimum sum of completion times, "
                        "and end your final answer with 'MIN_SUM=<integer>'."
                    ),
                    # Valid orders:
                    # B(4), A(7->11), D(6->17), C(9->26) => 4+11+17+26 = 58
                    # B(4), D(6->10), A(7->17), C(9->26) => 4+10+17+26 = 57  <-- OPTIMAL!
                    # A(7), B(4->11), D(6->17), C(9->26) => 7+11+17+26 = 61
                    # A(7), B(4->11), C(9->20), D(6->26) => 7+11+20+26 = 64
                    # B(4), A(7->11), C(9->20), D(6->26) => 4+11+20+26 = 61
                    # A(7), C(9->16), B(4->20), D(6->26) => 7+16+20+26 = 69
                    "check": lambda txt: bool(re.search(r"MIN_SUM\s*=\s*57\b", txt)) or ("57" in txt[-120:]),
                },
                {
                    "id": "think_combinatorics",
                    "prompt": (
                        "How many 5-digit positive integers (from 10000 to 99999) have strictly increasing digits "
                        "from left to right (for example 13479, no repeated digits, and leading digit cannot be 0), "
                        "AND are divisible by 5? Show your reasoning step by step and end with 'COUNT=<integer>'."
                    ),
                    # Strictly increasing digits from 1..9 ending in 5 -> choose 4 digits from {1,2,3,4}: C(4,4) = 1 (only 12345)!
                    # Wait: can it end in 0? Strictly increasing means d1<d2<d3<d4<d5, since d1>=1, d5>=5 so cannot end in 0.
                    # Only ending in 5 works -> d1<d2<d3<d4<5 with d1>=1 -> {1,2,3,4} -> exactly 1!
                    # Make it slightly richer: divisible by 2 -> ends in 6 or 8:
                    # Let's check: wait, ending in 5 is actually a great trick question, or let's ask divisible by 3 or even?
                    # Even: d5=6 -> C(5,4)=5; d5=8 -> C(7,4)=35; total = 40!
                    "check": lambda txt: bool(re.search(r"COUNT\s*=\s*1\b", txt)),
                },
            ]
            # Replace second task with non-trivial arithmetic so reasoning trace is genuinely 600-1400 tokens
            think_tasks[1] = {
                "id": "think_combinatorics",
                "prompt": (
                    "How many 5-digit positive integers (from 10000 to 99999) have strictly increasing digits "
                    "from left to right (d1 < d2 < d3 < d4 < d5, no repeated digits) AND are even? "
                    "Enumerate the cases by last digit carefully, verify the binomial coefficients, and end with 'COUNT=<integer>'."
                ),
                # d5=6 -> choose 4 from {1..5}: C(5,4)=5; d5=8 -> choose 4 from {1..7}: C(7,4)=35; total = 40.
                "check": lambda txt: bool(re.search(r"COUNT\s*=\s*40\b", txt)),
            }
            th_res: List[Dict[str, Any]] = []
            for tk in think_tasks:
                r = stream_chat(
                    port, api_key, tk["prompt"],
                    {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 42},
                    max_tokens=1536,
                )
                ok = bool(tk["check"](r["content"]))
                r["id"] = tk["id"]
                r["passed"] = ok
                r["content_preview"] = r["content"][-220:]
                del r["content"], r["reasoning"]
                th_res.append(r)
                print(
                    f"[{args.label}] {tk['id']:20s} pass={str(ok):5s} pred={r['predicted_n']:4d} "
                    f"rchars={r['reasoning_chars']:4d} tg={r['predicted_per_sec']:6.2f} "
                    f"acc={r['draft_n_accepted']}/{r['draft_n']} step={r['step_wall_ms']}ms ({r['tok_per_step']} tok/step)",
                    flush=True,
                )
            results["official_thinking"] = {
                "passed": sum(1 for x in th_res if x["passed"]),
                "total": len(th_res),
                "mean_tg": round(sum(x["predicted_per_sec"] for x in th_res) / len(th_res), 2),
                "tasks": th_res,
            }

        # 4) Sustained JSON Schema grammar throughput (~450-650 tokens)
        if not args.skip_json:
            schema = {
                "type": "object",
                "properties": {
                    "cluster": {"type": "string"},
                    "nodes": {
                        "type": "array",
                        "minItems": 8,
                        "maxItems": 8,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "hostname": {"type": "string"},
                                "role": {"type": "string", "enum": ["compute", "storage", "gateway", "monitor"]},
                                "latency_ms": {"type": "number"},
                                "healthy": {"type": "boolean"},
                                "notes": {"type": "string"},
                            },
                            "required": ["id", "hostname", "role", "latency_ms", "healthy", "notes"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["cluster", "nodes"],
                "additionalProperties": False,
            }
            r_json = stream_chat(
                port, api_key,
                "Generate a compact 8-node telemetry inventory for cluster 'prod-east-01' with ids 1 through 8, "
                "varied roles, realistic latency_ms between 0.5 and 18.0, and a brief 4-to-6 word note per node.",
                {
                    "temperature": 0.0,
                    "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "cluster_inventory", "strict": True, "schema": schema},
                    },
                },
                max_tokens=1024,
            )
            json_ok = False
            n_nodes = 0
            try:
                obj = json.loads(r_json["content"])
                n_nodes = len(obj.get("nodes", []))
                json_ok = isinstance(obj.get("cluster"), str) and n_nodes == 8
            except Exception:
                json_ok = False
            r_json["passed"] = json_ok
            r_json["n_nodes"] = n_nodes
            r_json["content_preview"] = r_json["content"][:200]
            del r_json["content"], r_json["reasoning"]
            results["sustained_json"] = r_json
            print(
                f"[{args.label}] sustained_json pass={str(json_ok):5s} nodes={n_nodes} pred={r_json['predicted_n']:4d} "
                f"tg={r_json['predicted_per_sec']:6.2f} acc={r_json['draft_n_accepted']}/{r_json['draft_n']} "
                f"step={r_json['step_wall_ms']}ms ({r_json['tok_per_step']} tok/step)",
                flush=True,
            )

    finally:
        stop_mon.set()
        mon_t.join(timeout=3.0)
        disiri_guard.kill_process_group(proc)
        log_f.close()

    idle_recovered, _ = q4e.wait_idle_recovery(device_dir, sensors, idle_vram, idle_gtt)

    # 5) Optional end-to-end step attribution via llama-bench + Vulkan perf logger (after server exits so VRAM is free)
    attribution: Optional[Dict[str, Any]] = None
    if args.measure_attribution and args.bench_bin:
        attribution = run_attribution_probe(args.bench_bin, args.model, args.engram, extra_env, device_dir, sensors)
        # Cross-link with server step wall time
        p3_gpu_ms = attribution["wall_bench"].get("p3_n0_d4", {}).get("step_wall_ms", 0.0)
        p4_gpu_ms = attribution["wall_bench"].get("p4_n0_d4", {}).get("step_wall_ms", 0.0)
        p3_32k_ms = attribution["wall_bench"].get("p3_n0_d32768", {}).get("step_wall_ms", 0.0)
        srv_step_summary: Dict[str, Any] = {}
        if "sustained_json" in results and results["sustained_json"].get("step_wall_ms"):
            sw = results["sustained_json"]["step_wall_ms"]
            srv_step_summary["json_step_wall_ms"] = sw
            srv_step_summary["json_residual_vs_p3_ms"] = round(sw - p3_gpu_ms, 3)
        if "official_thinking" in results:
            sws = [t["step_wall_ms"] for t in results["official_thinking"]["tasks"] if t.get("step_wall_ms")]
            if sws:
                avg_sw = round(sum(sws) / len(sws), 3)
                srv_step_summary["thinking_step_wall_ms"] = avg_sw
                srv_step_summary["thinking_residual_vs_p3_ms"] = round(avg_sw - p3_gpu_ms, 3)
        if "long_context" in results and "ctx_32k" in results["long_context"]:
            sw32 = results["long_context"]["ctx_32k"].get("step_wall_ms")
            if sw32:
                srv_step_summary["ctx32k_step_wall_ms"] = sw32
                srv_step_summary["ctx32k_residual_vs_p3_32k_ms"] = round(sw32 - p3_32k_ms, 3)
        attribution["server_vs_bench"] = srv_step_summary
        print(f"[{args.label}] ATTRIBUTION: {json.dumps(attribution['host_submit_and_engram_delta_ms'])} | {json.dumps(srv_step_summary)}", flush=True)

    summary = {
        "label": args.label,
        "suite": "phase6_suite",
        "wall_s": round(time.monotonic() - t_suite0, 2),
        "gpu_energy_wh": round(mon["energy_j"] / 3600.0, 4),
        "peak_hotspot_c": mon["peak_hotspot"],
        "peak_vram_c": mon["peak_vram_c"],
        "min_free_vram_mib": round(mon["min_free_vram"] / MIB, 1),
        "peak_added_gtt_mib": round(mon["peak_added_gtt"] / MIB, 1),
        "min_ram_avail_mib": round(mon["min_ram_avail_mib"], 1),
        "max_swap_delta_mib": round(mon["max_swap_delta_mib"], 1),
        "guard_error": guard_err[0] if guard_err else None,
        "idle_recovered": idle_recovered,
        "results": results,
        "attribution": attribution,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
