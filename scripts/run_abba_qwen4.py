#!/usr/bin/env python3
"""Guarded counterbalanced ABBA llama-bench harness for Qwen4-35B-A3B (VRAM backbone + CPU Q8_0 engram)."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_HARNESS = Path(__file__).resolve().parent.parent / "harness"
sys.path.insert(0, str(REPO_HARNESS))
import amdgpu_guard as disiri_guard

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_MODEL = str(_MODELS_DIR / "qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
DEFAULT_ENGRAM = str(_MODELS_DIR / "qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file")
MIB = disiri_guard.MIB


def sample_host_mem() -> Dict[str, float]:
    info: Dict[str, float] = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            info[parts[0][:-1]] = int(parts[1]) / 1024.0
    return {
        "ram_avail_mib": round(info.get("MemAvailable", 0.0), 1),
        "swap_used_mib": round(info.get("SwapTotal", 0.0) - info.get("SwapFree", 0.0), 1),
    }


def run_one_arm(
    arm_tag: str,
    bench_bin: str,
    model: str,
    engram: str,
    extra_env: Dict[str, str],
    device_dir: Path,
    sensors: Dict[str, Path],
    p_list: str,
    n_list: str,
    d_list: str,
    reps: int,
    ubatch: int,
) -> Dict[str, Any]:
    idle_before = disiri_guard.sample_gpu(device_dir, sensors)
    idle_vram = int(idle_before["vram_used"])
    idle_gtt = int(idle_before["gtt_used"])
    vram_total = int(idle_before["vram_total"])
    if idle_vram > 512 * MIB:
        raise RuntimeError(f"GPU not idle before {arm_tag}: {idle_vram / MIB:.1f} MiB")
    host_before = sample_host_mem()

    env = os.environ.copy()
    ld_lib = str(Path(bench_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = ld_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    env["LLAMA_BENCH_PLE"] = engram
    env.update(extra_env)

    cmd = [
        bench_bin,
        "-m", model,
        "-dev", "Vulkan1",
        "-sm", "none",
        "-ngl", "999",
        "-ot", "per_layer_token_embd=CPU",
        "-lm", "none",
        "-lzm", "off",
        "-fa", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "1024", "-ub", str(ubatch),
        "-p", p_list,
        "-n", n_list,
        "-d", d_list,
        "-r", str(reps),
        "-o", "json",
    ]

    stop_ev = threading.Event()
    guard_err: List[str] = []
    mon = {
        "peak_hotspot": None,
        "peak_vram_c": None,
        "min_free_vram": vram_total - idle_vram,
        "peak_added_gtt": 0,
        "min_ram_avail": host_before["ram_avail_mib"],
        "max_swap_delta": 0.0,
        "energy_j": 0.0,
    }

    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)

    def watch() -> None:
        prev = time.monotonic()
        while not stop_ev.is_set():
            now = time.monotonic()
            try:
                s = disiri_guard.sample_gpu(device_dir, sensors)
                hm = sample_host_mem()
                mon["min_ram_avail"] = min(mon["min_ram_avail"], hm["ram_avail_mib"])
                mon["max_swap_delta"] = max(mon["max_swap_delta"], hm["swap_used_mib"] - host_before["swap_used_mib"])
                if s["vram_used"] is not None:
                    fv = vram_total - int(s["vram_used"])
                    mon["min_free_vram"] = min(mon["min_free_vram"], fv)
                    if fv < 512 * MIB:
                        guard_err.append(f"VRAM guard tripped: {fv / MIB:.1f} MiB free")
                if s["gtt_used"] is not None:
                    ag = int(s["gtt_used"]) - idle_gtt
                    mon["peak_added_gtt"] = max(mon["peak_added_gtt"], ag)
                    if ag > 512 * MIB:
                        guard_err.append(f"GTT guard tripped: +{ag / MIB:.1f} MiB")
                if s["hotspot_c"] is not None:
                    mon["peak_hotspot"] = s["hotspot_c"] if mon["peak_hotspot"] is None else max(mon["peak_hotspot"], s["hotspot_c"])
                    if s["hotspot_c"] >= 100.0:
                        guard_err.append(f"Hotspot guard tripped: {s['hotspot_c']}C")
                if s["vram_c"] is not None:
                    mon["peak_vram_c"] = s["vram_c"] if mon["peak_vram_c"] is None else max(mon["peak_vram_c"], s["vram_c"])
                    if s["vram_c"] >= 95.0:
                        guard_err.append(f"VRAM temp guard tripped: {s['vram_c']}C")
                if s["power_w"] is not None:
                    mon["energy_j"] += s["power_w"] * max(0.0, now - prev)
                if guard_err:
                    disiri_guard.kill_process_group(proc)
                    return
            except Exception as exc:
                guard_err.append(f"monitor exception: {exc}")
            prev = now
            stop_ev.wait(0.5)

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    t0 = time.monotonic()
    stdout, stderr = proc.communicate()
    wall_s = round(time.monotonic() - t0, 2)
    stop_ev.set()
    t.join(timeout=2.0)

    if guard_err:
        raise RuntimeError(f"[{arm_tag}] {guard_err[0]}")
    if proc.returncode != 0:
        raise RuntimeError(f"[{arm_tag}] llama-bench failed rc={proc.returncode}:\n{stderr[-1000:]}")

    rows = json.loads(stdout)
    idle_ok = False
    for _ in range(40):
        ia = disiri_guard.sample_gpu(device_dir, sensors)
        if int(ia["vram_used"]) == idle_vram and abs(int(ia["gtt_used"]) - idle_gtt) <= 1 * MIB:
            idle_ok = True
            break
        time.sleep(0.25)

    return {
        "arm_tag": arm_tag,
        "wall_s": wall_s,
        "peak_hotspot_c": mon["peak_hotspot"],
        "peak_vram_c": mon["peak_vram_c"],
        "min_free_vram_mib": round(mon["min_free_vram"] / MIB, 1),
        "peak_added_gtt_mib": round(mon["peak_added_gtt"] / MIB, 1),
        "min_ram_avail_mib": round(mon["min_ram_avail"], 1),
        "max_swap_delta_mib": round(mon["max_swap_delta"], 1),
        "gpu_energy_wh": round(mon["energy_j"] / 3600.0, 4),
        "idle_recovered": idle_ok,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", required=True, help="Stock llama-bench with LLAMA_BENCH_PLE")
    ap.add_argument("--bin-b", required=True, help="Optimized llama-bench")
    ap.add_argument("--label-a", default="stock_v1.1.1")
    ap.add_argument("--label-b", default="qwen4_opt_rc1")
    ap.add_argument("--env-a", action="append", default=[])
    ap.add_argument("--env-b", action="append", default=[])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--engram", default=DEFAULT_ENGRAM)
    ap.add_argument("--p-list", default="2,3,4,512,2048,8192")
    ap.add_argument("--n-list", default="128")
    ap.add_argument("--d-list", default="0,8192")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ubatch-a", type=int, default=512)
    ap.add_argument("--ubatch-b", type=int, default=1024)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    env_a = dict(kv.split("=", 1) for kv in args.env_a)
    env_b = dict(kv.split("=", 1) for kv in args.env_b)
    device_dir = disiri_guard.find_drm_device()
    sensors = disiri_guard.discover_hwmon(device_dir)

    schedule = [
        ("A1", args.label_a, args.bin_a, env_a, args.ubatch_a),
        ("B1", args.label_b, args.bin_b, env_b, args.ubatch_b),
        ("B2", args.label_b, args.bin_b, env_b, args.ubatch_b),
        ("A2", args.label_a, args.bin_a, env_a, args.ubatch_a),
    ]
    runs = []
    for slot, lbl, bpath, b_env, ub in schedule:
        print(f"=== Running {slot} ({lbl}, ub={ub}) ===", flush=True)
        res = run_one_arm(f"{slot}_{lbl}", bpath, args.model, args.engram, b_env, device_dir, sensors,
                          args.p_list, args.n_list, args.d_list, args.reps, ub)
        res["slot"] = slot
        res["label"] = lbl
        runs.append(res)
        print(f"  done in {res['wall_s']}s | hotspot={res['peak_hotspot_c']}C | free_vram={res['min_free_vram_mib']} MiB | idle={res['idle_recovered']}", flush=True)

    # Aggregate A vs B by (n_prompt, n_gen, n_depth)
    agg: Dict[str, Dict[str, List[float]]] = {}
    for r in runs:
        side = "A" if r["slot"].startswith("A") else "B"
        for row in r["rows"]:
            key = f"p{row['n_prompt']}_n{row['n_gen']}_d{row['n_depth']}"
            agg.setdefault(key, {"A": [], "B": []})[side].append(float(row["avg_ts"]))

    comparison = []
    for key, vals in agg.items():
        am = sum(vals["A"]) / len(vals["A"])
        bm = sum(vals["B"]) / len(vals["B"])
        comparison.append({
            "case": key,
            "a_tok_s": round(am, 2),
            "b_tok_s": round(bm, 2),
            "delta_pct": round(((bm - am) / am) * 100.0, 2),
        })

    out = {
        "label_a": args.label_a,
        "label_b": args.label_b,
        "ubatch_a": args.ubatch_a,
        "ubatch_b": args.ubatch_b,
        "env_a": env_a,
        "env_b": env_b,
        "comparison": comparison,
        "runs": runs,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ABBA Summary ===")
    for c in comparison:
        print(f"  {c['case']:18s}: A={c['a_tok_s']:8.2f}  B={c['b_tok_s']:8.2f}  delta={c['delta_pct']:+6.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
