#!/usr/bin/env python3
"""Guarded Qwen4-35B-A3B evaluation, qualification, and soak harness for DISIRI R9700.

Reuses the exact 10-task (`qualify_disiri.py`) and 12-task extended (`qualify_extended.py`)
held-out suites and hardware guard (`disiri_guard.py`) from DISIRI_MODEL_OPTIMIZATION,
while adding:
  - Qwen4-35B-A3B `--ple` + `-ot per_layer_token_embd=CPU` + `--load-mode mmap` + `--lazy-mode`
  - System RAM, Swap, and Engram page-cache residency telemetry in every run & soak checkpoint
  - Greedy (temp=0), Qwen4 official probabilistic (temp=1.0/0.7, top_k=20), and JSON grammar smoke
"""
import argparse
import concurrent.futures
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DISIRI_HARNESS = Path(os.environ.get("DISIRI_HARNESS_DIR", str(Path.home() / "Projects/DISIRI_MODEL_OPTIMIZATION/harness")))
QWEN4_SCRIPTS = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(DISIRI_HARNESS))
sys.path.insert(0, str(QWEN4_SCRIPTS))

import amdgpu_guard as disiri_guard
import qualify_disiri as qd
import qualify_extended as qe
import prewarm_engram

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_MODEL = str(_MODELS_DIR / "qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
DEFAULT_ENGRAM = str(_MODELS_DIR / "qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
MIB = disiri_guard.MIB


def sample_host_mem() -> Dict[str, float]:
    info: Dict[str, float] = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            info[parts[0][:-1]] = int(parts[1]) / 1024.0  # MiB
    mem_total = info.get("MemTotal", 0.0)
    mem_avail = info.get("MemAvailable", 0.0)
    swap_total = info.get("SwapTotal", 0.0)
    swap_free = info.get("SwapFree", 0.0)
    return {
        "ram_avail_mib": round(mem_avail, 1),
        "ram_used_mib": round(mem_total - mem_avail, 1),
        "cached_mib": round(info.get("Cached", 0.0), 1),
        "swap_used_mib": round(swap_total - swap_free, 1),
    }


def build_server_cmd(
    server_bin: str,
    model_path: str,
    engram_path: str,
    port: int,
    api_key: str,
    batch_size: int = 1024,
    ubatch_size: int = 512,
    ctx_size: int = 131072,
    parallel: int = 2,
    load_mode: str = "mmap",
    lazy_mode: str = "off",
    cache_ram: int = 0,
    reasoning_budget: int = 896,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    cmd = [
        server_bin,
        "-m", model_path,
        "--ple", engram_path,
        "--device", "Vulkan1",
        "--split-mode", "none",
        "-ngl", "999",
        "--fit", "off",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", load_mode,
        "--lazy-mode", lazy_mode,
        "--flash-attn", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--parallel", str(parallel),
        "--no-kv-unified",
        "--ctx-size", str(ctx_size),
        "--batch-size", str(batch_size),
        "--ubatch-size", str(ubatch_size),
        "--ctx-checkpoints", "2",
        "--no-context-shift",
        "--cache-reuse", "0",
        "--cache-ram", str(cache_ram),
        "--jinja",
        "--reasoning-budget", str(reasoning_budget),
        "--metrics",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
    ]
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def check_engram_pct(engram_path: str) -> float:
    res, tot = prewarm_engram.check_residency(Path(engram_path))
    return round(100.0 * res / max(tot, 1), 1)


def wait_idle_recovery(device_dir: Path, sensors: Dict[str, Path], idle_vram: int, idle_gtt: int) -> Tuple[bool, Dict[str, Any]]:
    last: Dict[str, Any] = {}
    for _ in range(40):
        ia = disiri_guard.sample_gpu(device_dir, sensors)
        last = ia
        vram_ok = int(ia["vram_used"]) == idle_vram
        gtt_ok = abs(int(ia["gtt_used"]) - idle_gtt) <= 1 * MIB
        if vram_ok and gtt_ok:
            return True, ia
        time.sleep(0.25)
    return False, last


def run_chat_custom(
    port: int,
    api_key: str,
    prompt: str,
    payload_extra: Dict[str, Any],
    max_tokens: int = 512,
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body_obj: Dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": False,
    }
    body_obj.update(payload_extra)
    req = urllib.request.Request(
        url,
        data=json.dumps(body_obj).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.monotonic()
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    timings: Dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=300.0) as resp:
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
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    content_parts.append(delta["content"])
    return {
        "wall_s": round(time.monotonic() - t0, 4),
        "content": "".join(content_parts),
        "reasoning_len": len("".join(reasoning_parts)),
        "timings": timings,
    }


def run_qualify10(args: argparse.Namespace) -> Dict[str, Any]:
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.prewarm:
        prewarm_engram.prewarm(Path(args.engram), min_avail_gib=4.0)

    device_dir = disiri_guard.find_drm_device()
    sensors = disiri_guard.discover_hwmon(device_dir)
    idle_before = disiri_guard.sample_gpu(device_dir, sensors)
    idle_vram = int(idle_before["vram_used"])
    idle_gtt = int(idle_before["gtt_used"])
    vram_total = int(idle_before["vram_total"])
    if idle_vram > 512 * MIB:
        raise RuntimeError(f"GPU not idle before {args.label}: {idle_vram / MIB:.1f} MiB used")
    host_before = sample_host_mem()

    port = qd.find_free_port()
    api_key = secrets.token_hex(16)
    env = os.environ.copy()
    ld_lib = args.ld_library_path or str(Path(args.server_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = ld_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    for kv in args.env or []:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = build_server_cmd(
        args.server_bin, args.model, args.engram, port, api_key,
        batch_size=args.batch_size, ubatch_size=args.ubatch_size,
        ctx_size=args.ctx_size, parallel=args.parallel,
        load_mode=args.load_mode, lazy_mode=args.lazy_mode, cache_ram=args.cache_ram,
        reasoning_budget=args.reasoning_budget, extra_args=args.extra_arg,
    )
    srv_log = out_json.with_suffix(".server.log")
    log_f = open(srv_log, "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)

    task_results: List[Dict[str, Any]] = []
    smoke_results: Dict[str, Any] = {}
    peak_hotspot = None
    peak_vram_c = None
    min_free_vram = vram_total - idle_vram
    peak_added_gtt = 0
    min_ram_avail_mib = host_before["ram_avail_mib"]
    max_swap_delta_mib = 0.0
    energy_j = 0.0
    t_suite_start = time.monotonic()

    def sample_telemetry(prev_t: float) -> float:
        nonlocal peak_hotspot, peak_vram_c, min_free_vram, peak_added_gtt, energy_j, min_ram_avail_mib, max_swap_delta_mib
        now = time.monotonic()
        s = disiri_guard.sample_gpu(device_dir, sensors)
        hm = sample_host_mem()
        min_ram_avail_mib = min(min_ram_avail_mib, hm["ram_avail_mib"])
        max_swap_delta_mib = max(max_swap_delta_mib, hm["swap_used_mib"] - host_before["swap_used_mib"])
        if s["vram_used"] is not None:
            fv = vram_total - int(s["vram_used"])
            min_free_vram = min(min_free_vram, fv)
            if fv < 512 * MIB:
                raise RuntimeError(f"VRAM guard tripped: {fv / MIB:.1f} MiB free")
        if s["gtt_used"] is not None:
            ag = int(s["gtt_used"]) - idle_gtt
            peak_added_gtt = max(peak_added_gtt, ag)
            if ag > 512 * MIB:
                raise RuntimeError(f"GTT guard tripped: +{ag / MIB:.1f} MiB")
        if s["hotspot_c"] is not None:
            peak_hotspot = s["hotspot_c"] if peak_hotspot is None else max(peak_hotspot, s["hotspot_c"])
            if s["hotspot_c"] >= 100.0:
                raise RuntimeError(f"Hotspot guard tripped: {s['hotspot_c']}C")
        if s["vram_c"] is not None:
            peak_vram_c = s["vram_c"] if peak_vram_c is None else max(peak_vram_c, s["vram_c"])
            if s["vram_c"] >= 95.0:
                raise RuntimeError(f"VRAM temp guard tripped: {s['vram_c']}C")
        if s["power_w"] is not None:
            energy_j += s["power_w"] * max(0.0, now - prev_t)
        return now

    try:
        qd.wait_server_ready(port, api_key, timeout_s=180.0)
        engram_after_load_pct = check_engram_pct(args.engram)
        last_t = sample_telemetry(t_suite_start)
        for task in qd.TASKS:
            res = qd.run_chat_stream(port, api_key, task["prompt"], max_tokens=1536)
            last_t = sample_telemetry(last_t)
            passed, reason, halluc = qd.grade_task(task["id"], res["content"])
            entry = {
                "id": task["id"],
                "domain": task["domain"],
                "passed": passed,
                "reason": reason,
                "unsupported_or_hallucinated": halluc,
                "wall_s": res["wall_s"],
                "ttft_any_s": res["ttft_any_s"],
                "ttft_content_s": res["ttft_content_s"],
                "reasoning_len": res["reasoning_len"],
                "prompt_n": res["timings"].get("prompt_n"),
                "prompt_per_sec": res["timings"].get("prompt_per_second"),
                "predicted_n": res["timings"].get("predicted_n"),
                "predicted_per_sec": res["timings"].get("predicted_per_second"),
                "draft_n": res["timings"].get("draft_n"),
                "draft_n_accepted": res["timings"].get("draft_n_accepted"),
                "content_preview": res["content"][:200],
            }
            task_results.append(entry)
            print(
                f"[{args.label}] {task['id']:22s} pass={str(passed):5s} wall={res['wall_s']:6.2f}s "
                f"pp={entry['prompt_per_sec']} tg={entry['predicted_per_sec']} "
                f"draft={entry['draft_n_accepted']}/{entry['draft_n']}",
                flush=True,
            )

        if args.run_sampling_smokes:
            # 1) Qwen4 official thinking probabilistic: temp=1.0, top_p=0.95, top_k=20
            r_think = run_chat_custom(
                port, api_key,
                'Return ONLY valid JSON: {"status": "ok", "sum": 19}',
                {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 42},
                max_tokens=512,
            )
            last_t = sample_telemetry(last_t)
            # 2) Qwen4 official non-thinking probabilistic: temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5
            r_nothink = run_chat_custom(
                port, api_key,
                'Return ONLY valid JSON: {"mode": "fast", "value": 42}',
                {
                    "temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                    "presence_penalty": 1.5, "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                max_tokens=256,
            )
            last_t = sample_telemetry(last_t)
            # 3) JSON schema grammar smoke
            schema = {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}, "code": {"type": "integer"}},
                "required": ["ok", "code"],
                "additionalProperties": False,
            }
            r_gram = run_chat_custom(
                port, api_key,
                'Set ok to true and code to 200.',
                {
                    "temperature": 0.0, "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "response_format": {"type": "json_schema", "json_schema": {"name": "smoke", "strict": True, "schema": schema}},
                },
                max_tokens=128,
            )
            last_t = sample_telemetry(last_t)
            gram_ok = False
            try:
                gobj = json.loads(r_gram["content"])
                gram_ok = (gobj.get("ok") is True and gobj.get("code") == 200)
            except Exception:
                gram_ok = False
            smoke_results = {
                "prob_thinking": {
                    "wall_s": r_think["wall_s"],
                    "tg": r_think["timings"].get("predicted_per_second"),
                    "ok": '"ok"' in r_think["content"] and "19" in r_think["content"],
                    "preview": r_think["content"][:120],
                },
                "prob_nonthinking": {
                    "wall_s": r_nothink["wall_s"],
                    "tg": r_nothink["timings"].get("predicted_per_second"),
                    "ok": '"fast"' in r_nothink["content"] and "42" in r_nothink["content"],
                    "preview": r_nothink["content"][:120],
                },
                "json_grammar": {
                    "wall_s": r_gram["wall_s"],
                    "tg": r_gram["timings"].get("predicted_per_second"),
                    "ok": gram_ok,
                    "preview": r_gram["content"][:120],
                },
            }
            print(f"[{args.label}] SMOKES: {json.dumps(smoke_results)}", flush=True)
    finally:
        disiri_guard.kill_process_group(proc)
        log_f.close()

    idle_recovered, _ = wait_idle_recovery(device_dir, sensors, idle_vram, idle_gtt)
    passed_n = sum(1 for r in task_results if r["passed"])
    total_wall = sum(r["wall_s"] for r in task_results)
    tgs = [r["predicted_per_sec"] for r in task_results if r.get("predicted_per_sec")]
    tot_pred = sum(r["predicted_n"] or 0 for r in task_results)
    tot_pred_s = sum((r["predicted_n"] / r["predicted_per_sec"]) for r in task_results if r.get("predicted_n") and r.get("predicted_per_sec"))
    summary = {
        "label": args.label,
        "suite": "qualify10",
        "passed": passed_n,
        "total": len(task_results),
        "unsupported_count": sum(1 for r in task_results if r["unsupported_or_hallucinated"]),
        "total_task_wall_s": round(total_wall, 3),
        "agg_decode_tok_s": round(tot_pred / tot_pred_s, 2) if tot_pred_s > 0 else None,
        "mean_decode_tok_s": round(sum(tgs) / len(tgs), 2) if tgs else None,
        "gpu_energy_wh": round(energy_j / 3600.0, 4),
        "peak_hotspot_c": peak_hotspot,
        "peak_vram_c": peak_vram_c,
        "min_free_vram_mib": round(min_free_vram / MIB, 1),
        "peak_added_gtt_mib": round(peak_added_gtt / MIB, 1),
        "engram_residency_pct": engram_after_load_pct,
        "min_ram_avail_mib": round(min_ram_avail_mib, 1),
        "max_swap_delta_mib": round(max_swap_delta_mib, 1),
        "idle_recovered": idle_recovered,
        "smokes": smoke_results,
        "tasks": task_results,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_qualify12(args: argparse.Namespace) -> Dict[str, Any]:
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.prewarm:
        prewarm_engram.prewarm(Path(args.engram), min_avail_gib=4.0)

    device_dir = disiri_guard.find_drm_device()
    sensors = disiri_guard.discover_hwmon(device_dir)
    idle_before = disiri_guard.sample_gpu(device_dir, sensors)
    idle_vram = int(idle_before["vram_used"])
    idle_gtt = int(idle_before["gtt_used"])
    vram_total = int(idle_before["vram_total"])
    if idle_vram > 512 * MIB:
        raise RuntimeError(f"GPU not idle before {args.label}: {idle_vram / MIB:.1f} MiB used")
    host_before = sample_host_mem()

    port = qe.find_free_port()
    api_key = secrets.token_hex(16)
    env = os.environ.copy()
    ld_lib = args.ld_library_path or str(Path(args.server_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = ld_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    for kv in args.env or []:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = build_server_cmd(
        args.server_bin, args.model, args.engram, port, api_key,
        batch_size=args.batch_size, ubatch_size=args.ubatch_size,
        ctx_size=args.ctx_size, parallel=args.parallel,
        load_mode=args.load_mode, lazy_mode=args.lazy_mode, cache_ram=args.cache_ram,
        reasoning_budget=args.reasoning_budget, extra_args=args.extra_arg,
    )
    srv_log = out_json.with_suffix(".server.log")
    log_f = open(srv_log, "wb")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)

    stop_mon = threading.Event()
    guard_err: List[str] = []
    mon = {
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
            time.sleep(1.0)
            now = time.monotonic()
            dt = max(0.0, now - prev_t)
            prev_t = now
            s = disiri_guard.sample_gpu(device_dir, sensors)
            hm = sample_host_mem()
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

    mt_results: List[Dict[str, Any]] = []
    wave_results: List[Dict[str, Any]] = []
    engram_after_load_pct = 0.0
    t0_suite = time.monotonic()

    try:
        qe.wait_server_ready(port, api_key, timeout_s=180.0)
        engram_after_load_pct = check_engram_pct(args.engram)
        t0_suite = time.monotonic()
        for task in qe.MULTI_TURN_TASKS:
            r = qe.execute_conversation(port, api_key, task["id"], task["turns"])
            mt_results.append(r)
            tgs = [t.get("predicted_per_sec") for t in r["turns"] if t.get("predicted_per_sec")]
            print(f"[{args.label}] MT {task['id']:24s} pass={str(r['passed']):5s} wall={r['wall_s']:6.2f}s tg={tgs}", flush=True)

        for wave in qe.CONCURRENT_WAVES:
            tw0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [
                    ex.submit(qe.execute_conversation, port, api_key, slot["id"], slot["turns"])
                    for slot in wave["slots"]
                ]
                slot_res = [f.result() for f in futs]
            w_wall = round(time.monotonic() - tw0, 3)
            wave_results.append({"wave_id": wave["wave_id"], "wall_s": w_wall, "slots": slot_res})
            sp = sum(1 for x in slot_res if x["passed"])
            print(f"[{args.label}] WAVE {wave['wave_id']:22s} pass={sp}/{len(slot_res)} wall={w_wall:6.2f}s", flush=True)
    finally:
        stop_mon.set()
        mon_t.join(timeout=3.0)
        disiri_guard.kill_process_group(proc)
        log_f.close()

    suite_wall = round(time.monotonic() - t0_suite, 3)
    idle_recovered, _ = wait_idle_recovery(device_dir, sensors, idle_vram, idle_gtt)
    all_tasks = mt_results + [s for w in wave_results for s in w["slots"]]
    passed_n = sum(1 for x in all_tasks if x["passed"])
    summary = {
        "label": args.label,
        "suite": "qualify12",
        "passed": passed_n,
        "total": len(all_tasks),
        "mt_passed": sum(1 for x in mt_results if x["passed"]),
        "conc_passed": sum(1 for w in wave_results for s in w["slots"] if s["passed"]),
        "suite_wall_s": suite_wall,
        "gpu_energy_wh": round(mon["energy_j"] / 3600.0, 4),
        "peak_hotspot_c": mon["peak_hotspot"],
        "peak_vram_c": mon["peak_vram_c"],
        "min_free_vram_mib": round(mon["min_free_vram"] / MIB, 1),
        "peak_added_gtt_mib": round(mon["peak_added_gtt"] / MIB, 1),
        "engram_residency_pct": engram_after_load_pct,
        "min_ram_avail_mib": round(mon["min_ram_avail_mib"], 1),
        "max_swap_delta_mib": round(mon["max_swap_delta_mib"], 1),
        "guard_error": guard_err[0] if guard_err else None,
        "idle_recovered": idle_recovered,
        "multi_turn": mt_results,
        "waves": wave_results,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_soak(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.prewarm:
        prewarm_engram.prewarm(Path(args.engram), min_avail_gib=4.0)

    device_dir = disiri_guard.find_drm_device()
    sensors = disiri_guard.discover_hwmon(device_dir)
    idle_before = disiri_guard.sample_gpu(device_dir, sensors)
    idle_vram = int(idle_before["vram_used"])
    idle_gtt = int(idle_before["gtt_used"])
    vram_total = int(idle_before["vram_total"])
    if idle_vram > 256 * MIB:
        raise RuntimeError(f"GPU not idle before soak {args.label}: {idle_vram / MIB:.1f} MiB used")
    host_before = sample_host_mem()

    port = qe.find_free_port()
    api_key = secrets.token_hex(16)
    env = os.environ.copy()
    ld_lib = args.ld_library_path or str(Path(args.server_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = ld_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    for kv in args.env or []:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = build_server_cmd(
        args.server_bin, args.model, args.engram, port, api_key,
        batch_size=args.batch_size, ubatch_size=args.ubatch_size,
        ctx_size=args.ctx_size, parallel=args.parallel,
        load_mode=args.load_mode, lazy_mode=args.lazy_mode, cache_ram=args.cache_ram,
        reasoning_budget=args.reasoning_budget, extra_args=args.extra_arg,
    )
    log_f = open(out_dir / f"{args.label}.server.log", "wb")
    ckpt_f = open(out_dir / f"{args.label}.checkpoints.jsonl", "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)

    stop_mon = threading.Event()
    stop_soak = threading.Event()
    guard_err: List[str] = []
    lock = threading.Lock()
    mon = {
        "min_free_vram": vram_total,
        "cur_free_vram": vram_total,
        "peak_added_gtt": 0,
        "cur_added_gtt": 0,
        "peak_hotspot": None,
        "cur_hotspot": None,
        "peak_vram_c": None,
        "cur_vram_c": None,
        "cur_power_w": None,
        "energy_j": 0.0,
        "min_ram_avail_mib": host_before["ram_avail_mib"],
        "cur_ram_avail_mib": host_before["ram_avail_mib"],
        "max_swap_delta_mib": 0.0,
    }
    counters: Dict[str, Any] = {
        "cycles_completed": 0,
        "tasks_total": 0,
        "tasks_passed": 0,
        "tasks_failed": 0,
        "http_errors": 0,
        "recent_tgs": [],
    }
    checkpoints: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    def mon_loop() -> None:
        prev_t = time.monotonic()
        while not stop_mon.is_set():
            time.sleep(1.0)
            now = time.monotonic()
            dt = max(0.0, now - prev_t)
            prev_t = now
            s = disiri_guard.sample_gpu(device_dir, sensors)
            hm = sample_host_mem()
            with lock:
                mon["cur_ram_avail_mib"] = hm["ram_avail_mib"]
                mon["min_ram_avail_mib"] = min(mon["min_ram_avail_mib"], hm["ram_avail_mib"])
                mon["max_swap_delta_mib"] = max(mon["max_swap_delta_mib"], hm["swap_used_mib"] - host_before["swap_used_mib"])
                if s["vram_used"] is not None:
                    fv = vram_total - int(s["vram_used"])
                    mon["cur_free_vram"] = fv
                    mon["min_free_vram"] = min(mon["min_free_vram"], fv)
                    if fv < 512 * MIB:
                        guard_err.append(f"VRAM guard tripped: {fv / MIB:.1f} MiB free")
                        stop_soak.set()
                        disiri_guard.kill_process_group(proc)
                        return
                if s["gtt_used"] is not None:
                    ag = int(s["gtt_used"]) - idle_gtt
                    mon["cur_added_gtt"] = ag
                    mon["peak_added_gtt"] = max(mon["peak_added_gtt"], ag)
                    if ag > 512 * MIB:
                        guard_err.append(f"GTT guard tripped: +{ag / MIB:.1f} MiB")
                        stop_soak.set()
                        disiri_guard.kill_process_group(proc)
                        return
                if s["hotspot_c"] is not None:
                    mon["cur_hotspot"] = s["hotspot_c"]
                    mon["peak_hotspot"] = s["hotspot_c"] if mon["peak_hotspot"] is None else max(mon["peak_hotspot"], s["hotspot_c"])
                    if s["hotspot_c"] >= 100.0:
                        guard_err.append(f"Hotspot guard tripped: {s['hotspot_c']}C")
                        stop_soak.set()
                        disiri_guard.kill_process_group(proc)
                        return
                if s["vram_c"] is not None:
                    mon["cur_vram_c"] = s["vram_c"]
                    mon["peak_vram_c"] = s["vram_c"] if mon["peak_vram_c"] is None else max(mon["peak_vram_c"], s["vram_c"])
                    if s["vram_c"] >= 95.0:
                        guard_err.append(f"VRAM temp guard tripped: {s['vram_c']}C")
                        stop_soak.set()
                        disiri_guard.kill_process_group(proc)
                        return
                if s["power_w"] is not None:
                    mon["cur_power_w"] = s["power_w"]
                    mon["energy_j"] += s["power_w"] * dt

    mon_t = threading.Thread(target=mon_loop, daemon=True)
    mon_t.start()

    t_start = time.monotonic()
    last_ckpt_t = t_start
    deadline = t_start + args.duration_seconds
    engram_start_pct = 0.0
    engram_end_pct = 0.0

    def record_result(res: Dict[str, Any]) -> None:
        with lock:
            counters["tasks_total"] += 1
            if res["passed"]:
                counters["tasks_passed"] += 1
            else:
                counters["tasks_failed"] += 1
                if len(failures) < 50:
                    failures.append({"id": res["id"], "reason": res["reason"], "elapsed_s": round(time.monotonic() - t_start, 1)})
            for t in res["turns"]:
                if t.get("predicted_per_sec"):
                    counters["recent_tgs"].append(float(t["predicted_per_sec"]))
                    if len(counters["recent_tgs"]) > 20:
                        counters["recent_tgs"].pop(0)

    def maybe_checkpoint(force: bool = False) -> None:
        nonlocal last_ckpt_t
        now = time.monotonic()
        if not force and (now - last_ckpt_t) < 60.0:
            return
        last_ckpt_t = now
        with lock:
            avg_tg = round(sum(counters["recent_tgs"]) / len(counters["recent_tgs"]), 2) if counters["recent_tgs"] else None
            ck = {
                "elapsed_s": round(now - t_start, 1),
                "cycles": counters["cycles_completed"],
                "passed": counters["tasks_passed"],
                "total": counters["tasks_total"],
                "failed": counters["tasks_failed"],
                "http_errors": counters["http_errors"],
                "rolling_tg_tok_s": avg_tg,
                "free_vram_mib": round(mon["cur_free_vram"] / MIB, 1),
                "min_free_vram_mib": round(mon["min_free_vram"] / MIB, 1),
                "added_gtt_mib": round(mon["cur_added_gtt"] / MIB, 1),
                "ram_avail_mib": round(mon["cur_ram_avail_mib"], 1),
                "max_swap_delta_mib": round(mon["max_swap_delta_mib"], 1),
                "hotspot_c": mon["cur_hotspot"],
                "peak_hotspot_c": mon["peak_hotspot"],
                "vram_c": mon["cur_vram_c"],
                "peak_vram_c": mon["peak_vram_c"],
                "energy_wh": round(mon["energy_j"] / 3600.0, 3),
            }
        checkpoints.append(ck)
        ckpt_f.write(json.dumps(ck) + "\n")
        ckpt_f.flush()
        print(
            f"[SOAK {args.label}] t={ck['elapsed_s']:6.1f}s/{args.duration_seconds}s cyc={ck['cycles']} "
            f"pass={ck['passed']}/{ck['total']} err={ck['http_errors']} tg={ck['rolling_tg_tok_s']} "
            f"vram_free={ck['free_vram_mib']}MiB gtt+={ck['added_gtt_mib']}MiB ram={ck['ram_avail_mib']}MiB "
            f"hot={ck['hotspot_c']}C/{ck['peak_hotspot_c']}C wh={ck['energy_wh']}",
            flush=True,
        )

    try:
        qe.wait_server_ready(port, api_key, timeout_s=180.0)
        engram_start_pct = check_engram_pct(args.engram)
        cycle_idx = 0
        while not stop_soak.is_set() and time.monotonic() < deadline:
            if guard_err:
                break
            mt_pair = [
                qe.MULTI_TURN_TASKS[(cycle_idx * 2) % len(qe.MULTI_TURN_TASKS)],
                qe.MULTI_TURN_TASKS[(cycle_idx * 2 + 1) % len(qe.MULTI_TURN_TASKS)],
            ]
            wave = qe.CONCURRENT_WAVES[cycle_idx % len(qe.CONCURRENT_WAVES)]
            for task in mt_pair:
                if stop_soak.is_set() or time.monotonic() >= deadline or guard_err:
                    break
                try:
                    record_result(qe.execute_conversation(port, api_key, task["id"], task["turns"]))
                except Exception as exc:
                    with lock:
                        counters["http_errors"] += 1
                    failures.append({"id": task["id"], "error": str(exc), "elapsed_s": round(time.monotonic() - t_start, 1)})
                maybe_checkpoint()
            if stop_soak.is_set() or time.monotonic() >= deadline or guard_err:
                break
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    futs = [ex.submit(qe.execute_conversation, port, api_key, slot["id"], slot["turns"]) for slot in wave["slots"]]
                    for f in futs:
                        record_result(f.result())
            except Exception as exc:
                with lock:
                    counters["http_errors"] += 1
                failures.append({"id": wave["wave_id"], "error": str(exc), "elapsed_s": round(time.monotonic() - t_start, 1)})
            cycle_idx += 1
            with lock:
                counters["cycles_completed"] = cycle_idx
            maybe_checkpoint()
        engram_end_pct = check_engram_pct(args.engram)
        maybe_checkpoint(force=True)
    finally:
        stop_mon.set()
        mon_t.join(timeout=3.0)
        disiri_guard.kill_process_group(proc)
        ckpt_f.close()
        log_f.close()

    elapsed_total = round(time.monotonic() - t_start, 2)
    idle_recovered, _ = wait_idle_recovery(device_dir, sensors, idle_vram, idle_gtt)
    q = max(1, len(checkpoints) // 4)
    fv1 = [c["free_vram_mib"] for c in checkpoints[:q] if c.get("free_vram_mib") is not None]
    fv2 = [c["free_vram_mib"] for c in checkpoints[-q:] if c.get("free_vram_mib") is not None]
    tg1 = [c["rolling_tg_tok_s"] for c in checkpoints[:q] if c.get("rolling_tg_tok_s")]
    tg2 = [c["rolling_tg_tok_s"] for c in checkpoints[-q:] if c.get("rolling_tg_tok_s")]
    t1m = round(sum(tg1) / len(tg1), 2) if tg1 else None
    t2m = round(sum(tg2) / len(tg2), 2) if tg2 else None
    summary = {
        "label": args.label,
        "target_duration_s": args.duration_seconds,
        "actual_duration_s": elapsed_total,
        "cycles_completed": counters["cycles_completed"],
        "tasks_passed": counters["tasks_passed"],
        "tasks_total": counters["tasks_total"],
        "tasks_failed": counters["tasks_failed"],
        "http_errors": counters["http_errors"],
        "guard_error": guard_err[0] if guard_err else None,
        "gpu_energy_wh": round(mon["energy_j"] / 3600.0, 4),
        "peak_hotspot_c": mon["peak_hotspot"],
        "peak_vram_c": mon["peak_vram_c"],
        "min_free_vram_mib": round(mon["min_free_vram"] / MIB, 1),
        "peak_added_gtt_mib": round(mon["peak_added_gtt"] / MIB, 1),
        "min_ram_avail_mib": round(mon["min_ram_avail_mib"], 1),
        "max_swap_delta_mib": round(mon["max_swap_delta_mib"], 1),
        "engram_start_pct": engram_start_pct,
        "engram_end_pct": engram_end_pct,
        "idle_recovered": idle_recovered,
        "drift": {
            "vram_drift_mib": round((sum(fv2) / len(fv2)) - (sum(fv1) / len(fv1)), 2) if (fv1 and fv2) else 0.0,
            "tg_first_quarter": t1m,
            "tg_last_quarter": t2m,
            "tg_drift_pct": round(((t2m - t1m) / t1m) * 100.0, 2) if (t1m and t2m) else None,
        },
        "failures": failures,
    }
    (out_dir / f"{args.label}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--label", required=True)
    p.add_argument("--server-bin", required=True)
    p.add_argument("--ld-library-path", default="")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--engram", default=DEFAULT_ENGRAM)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--ubatch-size", type=int, default=512)
    p.add_argument("--ctx-size", type=int, default=131072)
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--load-mode", default="none")
    p.add_argument("--lazy-mode", default="off")
    p.add_argument("--cache-ram", type=int, default=0)
    p.add_argument("--reasoning-budget", type=int, default=896)
    p.add_argument("--prewarm", action="store_true", default=True)
    p.add_argument("--no-prewarm", dest="prewarm", action="store_false")
    p.add_argument("--extra-arg", action="append", default=[])
    p.add_argument("--env", action="append", default=[])


def main() -> int:
    ap = argparse.ArgumentParser(description="Guarded Qwen4-35B-A3B DISIRI evaluation & soak harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p10 = sub.add_parser("qualify10")
    add_common_args(p10)
    p10.add_argument("--out-json", required=True)
    p10.add_argument("--run-sampling-smokes", action="store_true")

    p12 = sub.add_parser("qualify12")
    add_common_args(p12)
    p12.add_argument("--out-json", required=True)

    ps = sub.add_parser("soak")
    add_common_args(ps)
    ps.add_argument("--duration-seconds", type=int, default=3600)
    ps.add_argument("--out-dir", required=True)

    args = ap.parse_args()
    if args.cmd == "qualify10":
        s = run_qualify10(args)
        print(json.dumps({k: v for k, v in s.items() if k != "tasks"}, indent=2))
    elif args.cmd == "qualify12":
        s = run_qualify12(args)
        print(json.dumps({k: v for k, v in s.items() if k not in ("multi_turn", "waves")}, indent=2))
    elif args.cmd == "soak":
        s = run_soak(args)
        print(json.dumps({k: v for k, v in s.items() if k != "failures"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
