#!/usr/bin/env python3
"""Gate 1 Uninterrupted Idle D3cold + Lazy/GPU Vision Wakeup Verifier.

Tests one or more server configurations cleanly on the discrete R9700 GPU:
  1. Verifies idle VRAM <= 512 MiB and captures baseline host swap/RAM.
  2. Launches llama-server with --load-mode none --lazy-mode off --cache-ram 0.
  3. Verifies /props modalities.vision == true, pure-text smoke (399), and Vision smoke (red PNG).
  4. Records active free VRAM, added GTT, and active swap delta.
  5. Sleeps uninterrupted (65s for lazy CPU vision, 25s for GPU-resident vision) with ZERO polling
     of the GPU or server so D3cold (runtime_status == 'suspended') and --mmproj-idle-unload fire.
  6. Samples runtime_status, cold RAM available, cold swap delta, and RSS drop (mmproj_unloaded).
  7. Fires post-D3cold Vision wakeup request and verifies clean reply + VRAM headroom.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))

import amdgpu_guard as guard
import qwen4_eval as q4e

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_LOOP_T2 = str(_MODELS_DIR / "qwen4-35b-a3b/looped-qwen4-35b-a3b/loop_qwen4_35b_t2.gguf")
DEFAULT_MMPROJ = str(_MODELS_DIR / "qwen4-35b-a3b/mmproj-bf16/mmproj-BF16.gguf")


def make_solid_png_b64(r: int = 235, g: int = 20, b: int = 20, w: int = 32, h: int = 32) -> str:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes([r, g, b]) * w for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def read_meminfo_mib() -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            out[parts[0][:-1]] = float(parts[1]) / 1024.0
    out["SwapUsed"] = max(0.0, out.get("SwapTotal", 0.0) - out.get("SwapFree", 0.0))
    return out


def read_pid_rss_mib(pid: int) -> float:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def post_chat(port: int, body: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-name", required=True)
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--loop-adapter", default=DEFAULT_LOOP_T2)
    ap.add_argument("--loop-depth", type=int, default=0, help="Explicit --loop-depth (0 = omit flag)")
    ap.add_argument("--loop-default-depth", type=int, default=0, help="Explicit --loop-default-depth (0 = omit flag)")
    ap.add_argument("--loop-cd-omega", type=float, default=0.20)
    ap.add_argument("--no-loop-auto-thinking", action="store_true", help="Omit --loop-auto-thinking even when --loop-adapter is set")
    ap.add_argument("--spec-draft-n-max", type=int, default=2)
    ap.add_argument("--extra-arg", action="append", default=[], help="Additional llama-server args")
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--gpu-vision", action="store_true")
    ap.add_argument("--mmproj-idle-unload", type=int, default=60)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--idle-sleep-s", type=int, default=0, help="0 = auto (65s lazy, 25s gpu-vision)")
    ap.add_argument("--port", type=int, default=18162)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    idle_sleep = args.idle_sleep_s or (25 if args.gpu_vision else 65)
    device_dir = guard.find_drm_device()
    sensors = guard.discover_hwmon(device_dir)
    idle_before = guard.sample_gpu(device_dir, sensors)
    assert idle_before["vram_used"] / (1024 * 1024) <= 512.0, "R9700 not idle!"
    mem_before = read_meminfo_mib()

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
        "--mmproj", args.mmproj,
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.loop_adapter:
        cmd.extend(["--loop-adapter", args.loop_adapter, "--loop-cd-omega", str(args.loop_cd_omega)])
        if args.loop_depth > 0:
            cmd.extend(["--loop-depth", str(args.loop_depth)])
        if args.loop_default_depth > 0:
            cmd.extend(["--loop-default-depth", str(args.loop_default_depth)])
        if not args.no_loop_auto_thinking:
            cmd.append("--loop-auto-thinking")
    if args.extra_arg:
        cmd.extend(args.extra_arg)
    if not args.gpu_vision:
        cmd.extend(["--no-mmproj-offload", "--mmproj-idle-unload", str(args.mmproj_idle_unload)])

    red_b64 = make_solid_png_b64(235, 20, 20, 32, 32)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    report: Dict[str, Any] = {}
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

        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/props", timeout=5) as r:
            props = json.loads(r.read().decode("utf-8"))
        modalities = props.get("modalities", {})

        rss_before = read_pid_rss_mib(p.pid)
        t0 = time.monotonic()
        r_txt = post_chat(args.port, {
            "messages": [{"role": "user", "content": "What is 19 * 21? Reply with only the integer."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        txt_wall = time.monotonic() - t0
        txt_reply = (r_txt["choices"][0]["message"].get("content") or "").strip()
        rss_after_txt = read_pid_rss_mib(p.pid)

        t0 = time.monotonic()
        r_vis = post_chat(args.port, {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What single color is this image? Reply with one word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{red_b64}"}},
                ],
            }],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        vis_wall = time.monotonic() - t0
        vis_reply = (r_vis["choices"][0]["message"].get("content") or "").strip()
        rss_peak_vis = read_pid_rss_mib(p.pid)

        gpu_active = guard.sample_gpu(device_dir, sensors)
        mem_active = read_meminfo_mib()
        active_free_vram = (gpu_active["vram_total"] - gpu_active["vram_used"]) / (1024 * 1024)
        active_added_gtt = (gpu_active["gtt_used"] - idle_before["gtt_used"]) / (1024 * 1024)
        active_swap_delta = max(0.0, mem_active["SwapUsed"] - mem_before["SwapUsed"])

        # Uninterrupted idle sleep for D3cold + lazy mmproj idle unload (ZERO GPU/server polling!)
        print(f"[Gate 1] {args.profile_name}: sleeping uninterrupted {idle_sleep}s for D3cold...", flush=True)
        time.sleep(idle_sleep)

        rt_status = (device_dir / "power/runtime_status").read_text().strip()
        mem_cold = read_meminfo_mib()
        rss_after_idle = read_pid_rss_mib(p.pid)
        cold_swap_delta = max(0.0, mem_cold["SwapUsed"] - mem_before["SwapUsed"])
        mmproj_unloaded = (not args.gpu_vision) and ((rss_peak_vis - rss_after_idle) >= 400.0)

        t0 = time.monotonic()
        r_wake = post_chat(args.port, {
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What single color is this image? Reply with one word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{red_b64}"}},
                ],
            }],
            "max_tokens": 16,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        wake_wall = time.monotonic() - t0
        wake_reply = (r_wake["choices"][0]["message"].get("content") or "").strip()
        gpu_wake = guard.sample_gpu(device_dir, sensors)
        wake_free_vram = (gpu_wake["vram_total"] - gpu_wake["vram_used"]) / (1024 * 1024)

        passed = (
            bool(modalities.get("vision"))
            and ("399" in txt_reply)
            and ("red" in vis_reply.lower())
            and ("red" in wake_reply.lower())
            and (rt_status == "suspended")
            and (args.gpu_vision or mmproj_unloaded)
            and (active_swap_delta <= 32.0)
            and (active_free_vram >= 2000.0)
        )
        report = {
            "profile": args.profile_name,
            "pass": passed,
            "parallel": args.parallel,
            "ctx_size": args.ctx_size,
            "gpu_vision": args.gpu_vision,
            "modalities": modalities,
            "text_smoke": {
                "pass": "399" in txt_reply,
                "reply": txt_reply,
                "wall_s": round(txt_wall, 3),
                "rss_before_mib": round(rss_before, 1),
                "rss_after_mib": round(rss_after_txt, 1),
                "text_bypassed_mmproj": (rss_after_txt - rss_before) < 250.0,
            },
            "vision_smoke": {
                "pass": "red" in vis_reply.lower(),
                "reply": vis_reply,
                "wall_s": round(vis_wall, 3),
                "rss_peak_vision_mib": round(rss_peak_vis, 1),
            },
            "active_free_vram_mib": round(active_free_vram, 1),
            "active_added_gtt_mib": round(active_added_gtt, 1),
            "active_swap_delta_mib": round(active_swap_delta, 1),
            "d3cold": {
                "idle_sleep_s": idle_sleep,
                "runtime_status": rt_status,
                "cold_ram_avail_mib": round(mem_cold.get("MemAvailable", 0.0), 1),
                "cold_swap_delta_mib": round(cold_swap_delta, 1),
                "rss_after_idle_mib": round(rss_after_idle, 1),
                "mmproj_unloaded": mmproj_unloaded,
            },
            "post_d3cold_vision_wakeup": {
                "pass": "red" in wake_reply.lower(),
                "reply": wake_reply,
                "wall_s": round(wake_wall, 3),
                "free_vram_mib": round(wake_free_vram, 1),
            },
        }
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        time.sleep(2.5)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
