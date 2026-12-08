#!/usr/bin/env python3
"""Phase 14D: Agentic Code-Editing, Diff Rewrite & Tool-Quoting Speculative Benchmark.

Benchmarks strict long-span (>=12 token) prompt-lookup + MTP hybrid vs stock D=2 draft-mtp on
realistic Hermes coding workloads:
  1. Multi-function Python file refactor (modify 1 function, preserve 4 others verbatim)
  2. C++ Vulkan helper file edit (add validation guard, preserve surrounding code verbatim)
  3. Structured JSON config/manifest patching (update 2 fields, preserve nested sections verbatim)
  4. Tool-output / log-quoting summary (reproduce exact failing stacktrace / metrics lines + diagnosis)
  5. Freeform control (no verbatim copy — verifies 0.0% overhead / 100% bit-exact parity)

At temperature=0, verifies 100% bit-exact lossless text parity between lookup-off and lookup-on!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))

import amdgpu_guard as guard
import qwen4_eval as q4e

PYTHON_FILE = '''"""Telemetry ring buffer and sliding-window aggregator for GPU health monitoring."""
from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class TelemetrySample:
    timestamp_s: float
    hotspot_c: float
    vram_c: float
    edge_c: float
    vram_used_mib: float
    gtt_used_mib: float
    power_w: float


@dataclass
class GuardLimits:
    max_hotspot_c: float = 100.0
    max_vram_c: float = 95.0
    min_free_vram_mib: float = 512.0
    max_added_gtt_mib: float = 512.0
    vram_total_mib: float = 32624.0


class TelemetryWindow:
    def __init__(self, capacity: int = 4096, limits: Optional[GuardLimits] = None) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self._capacity = capacity
        self._limits = limits or GuardLimits()
        self._samples: List[TelemetrySample] = []
        self._baseline_gtt_mib: Optional[float] = None
        self._energy_joules: float = 0.0

    @property
    def count(self) -> int:
        return len(self._samples)

    def set_baseline_gtt(self, gtt_mib: float) -> None:
        self._baseline_gtt_mib = float(gtt_mib)

    def append(self, sample: TelemetrySample) -> Optional[str]:
        if self._samples:
            dt = max(0.0, sample.timestamp_s - self._samples[-1].timestamp_s)
            self._energy_joules += 0.5 * (sample.power_w + self._samples[-1].power_w) * dt
        if len(self._samples) >= self._capacity:
            self._samples.pop(0)
        self._samples.append(sample)
        return self.check_limits(sample)

    def check_limits(self, sample: TelemetrySample) -> Optional[str]:
        if sample.hotspot_c >= self._limits.max_hotspot_c:
            return f"hotspot_limit_exceeded:{sample.hotspot_c:.1f}C"
        if sample.vram_c >= self._limits.max_vram_c:
            return f"vram_temp_exceeded:{sample.vram_c:.1f}C"
        free_vram = self._limits.vram_total_mib - sample.vram_used_mib
        if free_vram < self._limits.min_free_vram_mib:
            return f"free_vram_low:{free_vram:.1f}MiB"
        if self._baseline_gtt_mib is not None:
            added_gtt = sample.gtt_used_mib - self._baseline_gtt_mib
            if added_gtt > self._limits.max_added_gtt_mib:
                return f"added_gtt_above_cap:{added_gtt:.1f}MiB"
        return None

    def percentile(self, values: Sequence[float], pct: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        rank = (pct / 100.0) * (len(ordered) - 1)
        lo = int(math.floor(rank))
        hi = min(len(ordered) - 1, lo + 1)
        frac = rank - lo
        return ordered[lo] * (1.0 - frac) + ordered[hi] * frac

    def summary(self) -> Dict[str, float]:
        if not self._samples:
            return {"count": 0.0, "energy_wh": 0.0}
        hotspots = [s.hotspot_c for s in self._samples]
        vram_temps = [s.vram_c for s in self._samples]
        powers = [s.power_w for s in self._samples]
        free_vrams = [self._limits.vram_total_mib - s.vram_used_mib for s in self._samples]
        return {
            "count": float(len(self._samples)),
            "peak_hotspot_c": round(max(hotspots), 2),
            "p95_hotspot_c": round(self.percentile(hotspots, 95.0), 2),
            "peak_vram_c": round(max(vram_temps), 2),
            "min_free_vram_mib": round(min(free_vrams), 2),
            "avg_power_w": round(statistics.fmean(powers), 2),
            "energy_wh": round(self._energy_joules / 3600.0, 6),
        }
'''

CPP_FILE = '''#include <algorithm>
#include <cstdint>
#include <vector>

struct DispatchPlan {
    uint32_t wg_x;
    uint32_t wg_y;
    uint32_t wg_z;
    uint32_t shared_bytes;
    bool use_coopmat;
    bool use_union;
};

struct DeviceLimits {
    uint32_t max_wg_x;
    uint32_t max_wg_y;
    uint32_t max_wg_z;
    uint32_t max_shared_bytes;
    bool has_coopmat_16x16x16_f32;
    bool has_subgroup_size_32;
};

static inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

bool validate_sparse_union_plan(
    const DeviceLimits & lim,
    uint32_t n_tokens,
    uint32_t n_kv_heads,
    uint32_t n_batch_z,
    uint32_t gqa_ratio,
    uint32_t head_dim_k,
    uint32_t head_dim_v,
    DispatchPlan & out_plan
) {
    if (!lim.has_coopmat_16x16x16_f32 || !lim.has_subgroup_size_32) {
        return false;
    }
    if (n_tokens < 32u || n_kv_heads == 0u || n_batch_z == 0u) {
        return false;
    }
    if (head_dim_k < 32u || head_dim_k > 256u || (head_dim_k % 32u) != 0u) {
        return false;
    }
    if (head_dim_v < 64u || head_dim_v > 256u || (head_dim_v % 64u) != 0u) {
        return false;
    }
    if (gqa_ratio != 8u && gqa_ratio != 16u) {
        return false;
    }
    const uint32_t group_g = (gqa_ratio == 8u) ? 8u : 4u;
    const uint32_t blocks_x = ceil_div_u32(n_tokens, group_g);
    const uint32_t shared_req = 26240u;
    if (blocks_x > lim.max_wg_x || n_kv_heads > lim.max_wg_y || n_batch_z > lim.max_wg_z) {
        return false;
    }
    if (shared_req > lim.max_shared_bytes) {
        return false;
    }
    out_plan.wg_x = blocks_x;
    out_plan.wg_y = n_kv_heads;
    out_plan.wg_z = n_batch_z;
    out_plan.shared_bytes = shared_req;
    out_plan.use_coopmat = true;
    out_plan.use_union = true;
    return true;
}
'''

JSON_MANIFEST = json.dumps({
    "service": "disiri-llama-server",
    "profile": "qwen4_opt13_dynamic_t2cd",
    "hardware": {
        "gpu": "AMD Radeon AI PRO R9700",
        "arch": "gfx1201",
        "backend": "Vulkan1",
        "vram_mib": 32624,
        "memory_bw_gb_s": 640,
    },
    "runtime_flags": {
        "ctx_size": 131072,
        "parallel": 2,
        "no_kv_unified": True,
        "batch_size": 1024,
        "ubatch_size": 1024,
        "cache_type_k": "q8_0",
        "cache_type_v": "q8_0",
        "flash_attn": "on",
        "load_mode": "none",
        "lazy_mode": "off",
        "cache_ram": 0,
        "slot_prompt_similarity": 0.50,
        "spec_type": "draft-mtp",
        "spec_draft_n_max": 2,
        "backend_sampling": True,
        "mmproj_offload": False,
        "mmproj_idle_unload_s": 10,
        "loop_cd_omega": 0.20,
        "loop_auto_thinking": True,
    },
    "gates": {
        "gate1_d3cold_idle_s": 20,
        "gate1_max_gtt_mib": 150,
        "gate1_max_swap_mib": 0.0,
        "gate2_vulkan1_ops": 25721,
        "gate4_soak_minutes": 60,
    },
}, indent=2)

LOG_EXCERPT = """2026-12-06T08:12:22Z [INFO] disiri-llama-server: loaded Qwen4-35B-A3B-UD-Q4_K_XL (23.02 GiB VRAM, 20.27 GiB CPU Engram Q8_0)
2026-12-06T08:12:24Z [INFO] disiri-llama-server: initialized 2x64K split Q8_0 KV caches (slot0=65536, slot1=65536, n_ctx=131072)
2026-12-06T08:12:25Z [INFO] disiri-llama-server: loop adapter loop_qwen4_35b_t2.gguf loaded (22.50 MiB VRAM, omega=0.20, auto_thinking=true)
2026-12-06T08:12:25Z [INFO] disiri-llama-server: lazy CPU vision armed (mmproj-BF16.gguf, offload=false, idle_unload=60s, vram=0 MiB)
2026-12-06T08:13:01Z [WARN] harness.guard: dual_32k slot1 prefill latency spike detected (chunk_31=231.4ms, gtt_added=96.2MiB, hotspot=79.0C)
2026-12-06T08:13:02Z [INFO] harness.guard: dual_32k slot0 needle=ALPHA-9142-SIGMA PASS (ttft=19.402s, decode=124.8 tok/s)
2026-12-06T08:13:02Z [INFO] harness.guard: dual_32k slot1 needle=OMEGA-3871-KAPPA PASS (ttft=19.466s, decode=123.9 tok/s)
2026-12-06T08:14:15Z [INFO] harness.guard: D3cold wakeup verified (runtime_status=suspended, free_vram=5012MiB, gtt=95.4MiB, swap=0.0MiB)"""


CASES: List[Dict[str, Any]] = [
    {
        "id": "py_file_edit",
        "kind": "edit",
        "max_tokens": 900,
        "prompt": (
            "Here is `telemetry_window.py`. Update ONLY `check_limits()` to also check "
            "`sample.edge_c >= 90.0` returning `f'edge_temp_exceeded:{sample.edge_c:.1f}C'`, "
            "and add `peak_edge_c` to `summary()`. Output the complete updated Python file verbatim "
            "with all other classes, docstrings, and methods preserved exactly:\n\n"
            f"```python\n{PYTHON_FILE}```"
        ),
    },
    {
        "id": "cpp_file_edit",
        "kind": "edit",
        "max_tokens": 700,
        "prompt": (
            "Here is `sparse_plan.cpp`. Update ONLY `validate_sparse_union_plan()` to also check "
            "`n_kv_heads <= 64u` and return `false` otherwise, and set `out_plan.shared_bytes = 26240u + 128u`. "
            "Output the complete updated C++ file verbatim preserving all other code exactly:\n\n"
            f"```cpp\n{CPP_FILE}```"
        ),
    },
    {
        "id": "json_manifest_patch",
        "kind": "edit",
        "max_tokens": 550,
        "prompt": (
            "Update this JSON manifest by changing ONLY `profile` to `qwen4_opt14_dynamic_t2cd` "
            "and `mmproj_idle_unload_s` to `60`, and adding `spec_mtp_lookup_min: 12` right after "
            "`spec_draft_n_max`. Output the complete updated JSON object verbatim with identical key ordering:\n\n"
            f"```json\n{JSON_MANIFEST}\n```"
        ),
    },
    {
        "id": "log_quote_report",
        "kind": "edit",
        "max_tokens": 500,
        "prompt": (
            "Create a concise incident verification table from the log below. First reproduce the exact "
            "8 raw log lines verbatim inside a ```text``` block, then add a 2-sentence engineering conclusion:\n\n"
            f"```text\n{LOG_EXCERPT}\n```"
        ),
    },
    {
        "id": "freeform_control",
        "kind": "control",
        "max_tokens": 384,
        "prompt": (
            "Explain how cooperative matrix (KHR_coopmat) 16x16x16 matrix-multiply-accumulate "
            "instructions map onto AMD RDNA4 Wave32 subgroups, including LDS staging layout and "
            "register occupancy tradeoffs. Be thorough and technical."
        ),
    },
]


def query_once(port: int, prompt: str, max_tokens: int, messages: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    body = {
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.monotonic()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read())
    wall_s = time.monotonic() - t0
    content = d["choices"][0]["message"].get("content") or ""
    tim = d.get("timings", {})
    return {
        "content": content,
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "predicted_n": int(tim.get("predicted_n", 0)),
        "tok_s": round(float(tim.get("predicted_per_second", 0.0)), 2),
        "prompt_n": int(tim.get("prompt_n", 0)),
        "wall_s": round(wall_s, 3),
    }


MULTITURN_TOOL_OUTPUT = """=== pytest -q tests/test_telemetry.py ===
FAILED tests/test_telemetry.py::test_edge_limit - AssertionError: expected 'edge_temp_exceeded:91.2C', got None
FAILED tests/test_telemetry.py::test_summary_edge - KeyError: 'peak_edge_c'
FAILED tests/test_telemetry.py::test_energy_reset - AttributeError: 'TelemetryWindow' object has no attribute 'reset_energy'
1 passed, 3 failed in 0.14s"""


def run_multiturn_case(port: int) -> Dict[str, Any]:
    """2-turn iterative refactor: Turn 1 edits PYTHON_FILE; Turn 2 receives tool output and refactors Turn 1's assistant code."""
    turn1_prompt = CASES[0]["prompt"]
    r1 = query_once(port, turn1_prompt, 900)
    turn2_messages = [
        {"role": "user", "content": turn1_prompt},
        {"role": "assistant", "content": r1["content"]},
        {
            "role": "user",
            "content": (
                "I ran pytest on your updated `telemetry_window.py` and got this tool output:\n\n"
                f"```text\n{MULTITURN_TOOL_OUTPUT}\n```\n\n"
                "Update your previous `telemetry_window.py` to also add a `reset_energy(self) -> float` method "
                "that returns the accumulated `self._energy_joules` and resets it to `0.0`. "
                "Output the complete updated Python file verbatim preserving everything else from your previous version."
            ),
        },
    ]
    r2 = query_once(port, "", 950, messages=turn2_messages)
    r2["turn1_tok_s"] = r1["tok_s"]
    r2["turn1_sha256"] = r1["sha256"]
    return r2


def run_arm(
    arm_name: str,
    server_bin: str,
    ld_library_path: str,
    model: str,
    engram: str,
    port: int,
    extra_args: List[str],
    include_multiturn: bool = False,
    draft_n_max: int = 2,
) -> Dict[str, Any]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld_library_path
    env.setdefault("GGML_VK_MMVQ_W32_MIN_N", "2")
    dvm3 = Path.home() / "Projects/DISIRI_MODEL_OPTIMIZATION/profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin"
    if dvm3.exists():
        env.setdefault("LLAMA_MTP_DRAFT_VOCAB_MAP", str(dvm3))

    cmd = [
        server_bin,
        "-m", model,
        "--ple", engram,
        "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "none", "--lazy-mode", "off",
        "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--parallel", "2", "--no-kv-unified",
        "--ctx-size", "131072",
        "--batch-size", "1024", "--ubatch-size", "1024",
        "--ctx-checkpoints", "2", "--no-context-shift", "--cache-reuse", "0", "--cache-ram", "0",
        "--slot-prompt-similarity", "0.50",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_n_max), "--backend-sampling",
        "--jinja", "--reasoning-budget", "896", "--reasoning-format", "deepseek", "--metrics",
        "--host", "127.0.0.1", "--port", str(port),
    ] + extra_args

    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out: Dict[str, Any] = {"arm": arm_name, "cases": {}}
    try:
        for _ in range(240):
            if p.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({arm_name})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)

        # Warmup 1 short request
        _ = query_once(port, "Reply with OK.", 8)

        for c in CASES:
            res = query_once(port, c["prompt"], c["max_tokens"])
            out["cases"][c["id"]] = {
                "kind": c["kind"],
                "sha256": res["sha256"],
                "predicted_n": res["predicted_n"],
                "tok_s": res["tok_s"],
                "prompt_n": res["prompt_n"],
                "wall_s": res["wall_s"],
                "preview": res["content"][:160],
            }
            print(f"[{arm_name}] {c['id']:20s} | n={res['predicted_n']:4d} | {res['tok_s']:6.2f} tok/s | sha={res['sha256'][:12]}", flush=True)

        if include_multiturn:
            mt = run_multiturn_case(port)
            out["cases"]["multiturn_refactor"] = {
                "kind": "multiturn_edit",
                "sha256": mt["sha256"],
                "predicted_n": mt["predicted_n"],
                "tok_s": mt["tok_s"],
                "prompt_n": mt["prompt_n"],
                "wall_s": mt["wall_s"],
                "turn1_tok_s": mt["turn1_tok_s"],
                "turn1_sha256": mt["turn1_sha256"],
                "preview": mt["content"][:160],
            }
            print(f"[{arm_name}] {'multiturn_refactor':20s} | n={mt['predicted_n']:4d} | {mt['tok_s']:6.2f} tok/s | sha={mt['sha256'][:12]}", flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=15)
        except Exception:
            p.kill()
        time.sleep(2.5)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--lookup-min", type=int, default=12)
    ap.add_argument("--lookup-max", type=int, default=None, help="Optional --spec-mtp-lookup-max N (requires Phase 15B binary)")
    ap.add_argument("--spec-draft-n-max", type=int, default=2, help="Linear MTP draft length D")
    ap.add_argument("--multiturn", action="store_true", help="Also run 2-turn iterative refactor scenario (15B-2)")
    ap.add_argument("--port", type=int, default=18146)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    device_dir = guard.find_drm_device()
    sensors = guard.discover_hwmon(device_dir)
    idle_before = guard.sample_gpu(device_dir, sensors)
    assert idle_before["vram_used"] / (1024 * 1024) <= 512.0, "R9700 not idle!"

    off_res = run_arm("lookup_off", args.server_bin, args.ld_library_path, args.model, args.engram, args.port, ["--spec-mtp-lookup-min", "0"], include_multiturn=args.multiturn, draft_n_max=args.spec_draft_n_max)
    on_extra = ["--spec-mtp-lookup-min", str(args.lookup_min)]
    arm_label = f"lookup_min{args.lookup_min}"
    if args.lookup_max is not None:
        on_extra.extend(["--spec-mtp-lookup-max", str(args.lookup_max)])
        arm_label += f"_max{args.lookup_max}"
    on_res = run_arm(arm_label, args.server_bin, args.ld_library_path, args.model, args.engram, args.port, on_extra, include_multiturn=args.multiturn, draft_n_max=args.spec_draft_n_max)

    parity_all = True
    edit_off_toks: List[float] = []
    edit_on_toks: List[float] = []
    comparisons: Dict[str, Any] = {}
    all_cids = [c["id"] for c in CASES] + (["multiturn_refactor"] if args.multiturn else [])
    for cid in all_cids:
        a = off_res["cases"][cid]
        b = on_res["cases"][cid]
        exact = (a["sha256"] == b["sha256"]) and (a["predicted_n"] == b["predicted_n"])
        parity_all = parity_all and exact
        gain_pct = round(100.0 * (b["tok_s"] - a["tok_s"]) / max(a["tok_s"], 1e-6), 2)
        comparisons[cid] = {
            "kind": a["kind"],
            "bit_exact": exact,
            "off_tok_s": a["tok_s"],
            "on_tok_s": b["tok_s"],
            "gain_pct": gain_pct,
            "predicted_n": a["predicted_n"],
        }
        if a["kind"] == "edit":
            edit_off_toks.append(a["tok_s"])
            edit_on_toks.append(b["tok_s"])

    edit_mean_off = sum(edit_off_toks) / len(edit_off_toks)
    edit_mean_on = sum(edit_on_toks) / len(edit_on_toks)
    summary = {
        "lookup_min": args.lookup_min,
        "lookup_max": args.lookup_max,
        "bit_exact_all": parity_all,
        "edit_mean_off_tok_s": round(edit_mean_off, 2),
        "edit_mean_on_tok_s": round(edit_mean_on, 2),
        "edit_mean_gain_pct": round(100.0 * (edit_mean_on - edit_mean_off) / max(edit_mean_off, 1e-6), 2),
        "control_gain_pct": comparisons["freeform_control"]["gain_pct"],
        "comparisons": comparisons,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "off": off_res, "on": on_res}, indent=2))
    print("\n=== PHASE 14D CODE-EDIT SPEC SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0 if parity_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
