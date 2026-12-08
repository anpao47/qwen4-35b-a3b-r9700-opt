#!/usr/bin/env python3
"""Guarded Hermes multi-turn prefix-cache, GDN checkpoint & slot-isolation benchmark for Qwen4-35B-A3B.

Tests four real-world production scenarios identified during the Phase 9->10 Hermes audit:
  A. Non-Thinking multi-turn + tool-call loop (5.6K system+tools prefix + 20-25 tok warm appends)
  B. Thinking (enable_thinking=True, stripping reasoning_content from history) multi-turn loop
  C. Late system-prompt mutation (mutating the tail of a 5.6K system prompt, f_sim ~ 0.993)
  D. Auxiliary-request slot isolation (11.3K main Hermes session + interleaved 41-tok aux call)
"""
import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))
import amdgpu_guard as disiri_guard
import qwen4_eval as q4e

MIB = disiri_guard.MIB


def make_system_prompt(target_tokens: int, tail_suffix: str = "Session status: nominal.") -> str:
    """Deterministic ~target_tokens Hermes-style system + tools prompt."""
    header = (
        "You are Hermes, a local engineering assistant operating on an interactive workstation.\n"
        "Follow all safety rules, use tools carefully, and keep replies concise and factual.\n\n"
        "## Available Tool Specifications\n"
    )
    tool_blocks = [
        "### Tool {i}: workspace_inspect_{i}\n"
        "Description: Inspect repository paths, file metadata, checksums, build flags, and telemetry summaries for subsystem {r}.\n"
        "Parameters: {{\"path\": \"string (required)\", \"depth\": \"integer (default {d})\", \"include_metrics\": \"boolean\"}}\n"
        "Usage guideline: Prefer targeted directory queries over recursive scans when latency budget is under {ms}ms.\n",
        "### Tool {i}: telemetry_query_{i}\n"
        "Description: Query structured performance counters, thermal rails, memory residency, and queue depth for channel {r}.\n"
        "Parameters: {{\"channel\": \"string\", \"window_s\": \"integer (default {d})\", \"format\": \"json|table\"}}\n"
        "Usage guideline: Verify baseline variance across at least {ms}ms before concluding a regression.\n",
    ]
    # ~58 tokens per block
    n_blocks = max(10, int((target_tokens - 60) / 58.0))
    parts = [header]
    for i in range(n_blocks):
        tmpl = tool_blocks[i % len(tool_blocks)]
        parts.append(tmpl.format(i=i + 1, r=(i % 12) + 1, d=2 + (i % 6), ms=100 + (i % 9) * 50))
    parts.append(f"\n## Ephemeral Runtime Context\n{tail_suffix}\n")
    return "\n".join(parts)


def post_chat(
    port: int,
    api_key: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 24,
    enable_thinking: bool = False,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body: Dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_ms = (time.monotonic() - t0) * 1000.0
    timings = data.get("timings") or {}
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    cache_n = int(timings.get("cache_n") or 0)
    prompt_n = int(timings.get("prompt_n") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    pred_n = int(timings.get("predicted_n") or 0)
    pred_ms = float(timings.get("predicted_ms") or 0.0)
    pred_per_sec = float(timings.get("predicted_per_second") or (pred_n * 1000.0 / pred_ms if pred_ms > 0 else 0.0))
    total_prompt = cache_n + prompt_n
    hit_pct = round(100.0 * cache_n / max(1, total_prompt), 2)
    return {
        "wall_ms": round(wall_ms, 2),
        "cache_n": cache_n,
        "prompt_n": prompt_n,
        "total_prompt_n": total_prompt,
        "cache_hit_pct": hit_pct,
        "prompt_ms": round(prompt_ms, 2),
        "ms_per_prompt_tok": round(prompt_ms / max(1, prompt_n), 2),
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 2),
        "predicted_per_second": round(pred_per_sec, 2),
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
    }


def wait_health(port: int, api_key: str, timeout_s: float = 180.0) -> None:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"llama-server did not become healthy on port {port} within {timeout_s}s")


def run_suite(args: argparse.Namespace) -> Dict[str, Any]:
    device_dir = disiri_guard.find_drm_device()
    sensors = disiri_guard.discover_hwmon(device_dir)
    idle_before = disiri_guard.sample_gpu(device_dir, sensors)
    idle_vram = int(idle_before["vram_used"])
    idle_gtt = int(idle_before["gtt_used"])
    vram_total = int(idle_before["vram_total"])
    if idle_vram > 512 * MIB:
        raise RuntimeError(f"GPU not idle before bench_hermes_cache: {idle_vram / MIB:.1f} MiB")

    host_before = q4e.sample_host_mem()
    port = args.port
    api_key = secrets.token_hex(16)

    extra_args = list(args.extra_arg or [])
    if args.slot_prompt_similarity is not None:
        extra_args.extend(["--slot-prompt-similarity", str(args.slot_prompt_similarity)])

    cmd = q4e.build_server_cmd(
        server_bin=args.server_bin,
        model_path=args.model,
        engram_path=args.engram,
        port=port,
        api_key=api_key,
        batch_size=args.batch_size,
        ubatch_size=args.ubatch_size,
        ctx_size=args.ctx_size,
        parallel=args.parallel,
        load_mode="none",
        lazy_mode="off",
        cache_ram=args.cache_ram,
        reasoning_budget=args.reasoning_budget,
        extra_args=extra_args,
    )

    env = os.environ.copy()
    ld_lib = args.ld_library_path or str(Path(args.server_bin).resolve().parent)
    env["LD_LIBRARY_PATH"] = ld_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    for item in args.env or []:
        k, v = item.split("=", 1)
        env[k] = v

    log_path = Path(args.out_json).with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w")

    stop_ev = threading.Event()
    guard_err: List[str] = []
    mon = {
        "min_free_vram_mib": round((vram_total - idle_vram) / MIB, 1),
        "peak_added_gtt_mib": 0.0,
        "peak_hotspot_c": 0.0,
        "min_ram_avail_mib": host_before["ram_avail_mib"],
        "max_swap_delta_mib": 0.0,
    }

    proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)

    def watch() -> None:
        while not stop_ev.is_set():
            try:
                s = disiri_guard.sample_gpu(device_dir, sensors)
                hm = q4e.sample_host_mem()
                mon["min_ram_avail_mib"] = min(mon["min_ram_avail_mib"], hm["ram_avail_mib"])
                mon["max_swap_delta_mib"] = max(mon["max_swap_delta_mib"], round(hm["swap_used_mib"] - host_before["swap_used_mib"], 1))
                if s["vram_used"] is not None:
                    fv = (vram_total - int(s["vram_used"])) / MIB
                    mon["min_free_vram_mib"] = min(mon["min_free_vram_mib"], round(fv, 1))
                    if fv < 512.0:
                        guard_err.append(f"VRAM guard tripped: {fv:.1f} MiB free")
                if s["gtt_used"] is not None:
                    ag = (int(s["gtt_used"]) - idle_gtt) / MIB
                    mon["peak_added_gtt_mib"] = max(mon["peak_added_gtt_mib"], round(ag, 1))
                if s["hotspot_c"] is not None:
                    mon["peak_hotspot_c"] = max(mon["peak_hotspot_c"], float(s["hotspot_c"]))
                    if float(s["hotspot_c"]) >= 100.0:
                        guard_err.append(f"Hotspot guard tripped: {s['hotspot_c']}C")
                if guard_err:
                    disiri_guard.kill_process_group(proc)
                    return
            except Exception:
                pass
            time.sleep(0.25)

    wt = threading.Thread(target=watch, daemon=True)
    wt.start()

    results: Dict[str, Any] = {"label": args.label, "slot_prompt_similarity": args.slot_prompt_similarity, "cache_ram": args.cache_ram}
    try:
        wait_health(port, api_key)

        # Warmup GPU clocks with one tiny request
        post_chat(port, api_key, [{"role": "user", "content": "Reply OK."}], max_tokens=4, enable_thinking=False)

        # --- Scenario A: Non-Thinking Multi-Turn + Tool-Call Loop (5.6K prefix + 20-25 tok warm appends) ---
        sys_a = make_system_prompt(5600, "Session A static tail: rev-1.")
        msgs_a: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_a},
            {"role": "user", "content": "Acknowledge workspace ready in five words."},
        ]
        a_turns = []
        r1 = post_chat(port, api_key, msgs_a, max_tokens=16, enable_thinking=False)
        a_turns.append({"turn": 1, "kind": "cold_5.6k", **{k: v for k, v in r1.items() if k not in ("content", "reasoning")}})
        msgs_a.append({"role": "assistant", "content": r1["content"] or "Workspace ready."})

        msgs_a.append({"role": "user", "content": "Step 2: check thermal telemetry status in one short sentence."})
        r2 = post_chat(port, api_key, msgs_a, max_tokens=16, enable_thinking=False)
        a_turns.append({"turn": 2, "kind": "warm_user_append", **{k: v for k, v in r2.items() if k not in ("content", "reasoning")}})
        msgs_a.append({"role": "assistant", "content": r2["content"] or "Thermal status nominal."})

        msgs_a.append({"role": "user", "content": "Tool output: {\"hotspot_c\": 64.0, \"vram_free_mib\": 5400}. Confirm OK briefly."})
        r3 = post_chat(port, api_key, msgs_a, max_tokens=16, enable_thinking=False)
        a_turns.append({"turn": 3, "kind": "warm_tool_append", **{k: v for k, v in r3.items() if k not in ("content", "reasoning")}})
        msgs_a.append({"role": "assistant", "content": r3["content"] or "Confirmed OK."})

        msgs_a.append({"role": "user", "content": "Step 4: summarize status in four words."})
        r4 = post_chat(port, api_key, msgs_a, max_tokens=16, enable_thinking=False)
        a_turns.append({"turn": 4, "kind": "warm_user_append", **{k: v for k, v in r4.items() if k not in ("content", "reasoning")}})

        a_warm_ms = [t["prompt_ms"] for t in a_turns[1:]]
        results["scenario_a_non_thinking"] = {
            "turns": a_turns,
            "warm_prompt_ms_mean": round(sum(a_warm_ms) / len(a_warm_ms), 2),
            "warm_prompt_ms_min": round(min(a_warm_ms), 2),
            "warm_prompt_ms_max": round(max(a_warm_ms), 2),
            "warm_cache_hit_pct_min": min(t["cache_hit_pct"] for t in a_turns[1:]),
        }

        # --- Scenario B: Thinking Multi-Turn (enable_thinking=True, stripping reasoning_content from history) ---
        sys_b = make_system_prompt(5600, "Session B thinking mode: rev-2.")
        msgs_b: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_b},
            {"role": "user", "content": "Compute 17 * 23 and answer with just the number."},
        ]
        b_turns = []
        rb1 = post_chat(port, api_key, msgs_b, max_tokens=48, enable_thinking=True)
        b_turns.append({"turn": 1, "kind": "cold_5.6k_thinking", "has_reasoning": bool(rb1["reasoning"]), **{k: v for k, v in rb1.items() if k not in ("content", "reasoning")}})
        # Strip reasoning_content exactly as Hermes / OpenAI clients do
        msgs_b.append({"role": "assistant", "content": rb1["content"].strip() or "391"})

        msgs_b.append({"role": "user", "content": "Now add 9 to that number and reply with just the number."})
        rb2 = post_chat(port, api_key, msgs_b, max_tokens=48, enable_thinking=True)
        b_turns.append({"turn": 2, "kind": "warm_thinking_t2", "has_reasoning": bool(rb2["reasoning"]), **{k: v for k, v in rb2.items() if k not in ("content", "reasoning")}})
        msgs_b.append({"role": "assistant", "content": rb2["content"].strip() or "400"})

        msgs_b.append({"role": "user", "content": "Divide that result by 8 and reply with just the number."})
        rb3 = post_chat(port, api_key, msgs_b, max_tokens=48, enable_thinking=True)
        b_turns.append({"turn": 3, "kind": "warm_thinking_t3", "has_reasoning": bool(rb3["reasoning"]), **{k: v for k, v in rb3.items() if k not in ("content", "reasoning")}})

        b_warm_ms = [t["prompt_ms"] for t in b_turns[1:]]
        results["scenario_b_thinking"] = {
            "turns": b_turns,
            "warm_prompt_ms_mean": round(sum(b_warm_ms) / len(b_warm_ms), 2),
            "warm_cache_hit_pct_min": min(t["cache_hit_pct"] for t in b_turns[1:]),
        }

        # --- Scenario C: Late System-Prompt Mutation (f_sim ~ 0.993) ---
        sys_c1 = make_system_prompt(5600, "Ephemeral timestamp: 2026-12-05T12:00:00Z, build=opt10.")
        sys_c2 = make_system_prompt(5600, "Ephemeral timestamp: 2026-12-05T12:05:30Z, build=opt10.")
        rc1 = post_chat(port, api_key, [
            {"role": "system", "content": sys_c1},
            {"role": "user", "content": "Say ready."},
        ], max_tokens=8, enable_thinking=False)
        rc2 = post_chat(port, api_key, [
            {"role": "system", "content": sys_c2},
            {"role": "user", "content": "Say ready."},
        ], max_tokens=8, enable_thinking=False)
        results["scenario_c_sys_mutation"] = {
            "turn1_cold": {k: v for k, v in rc1.items() if k not in ("content", "reasoning")},
            "turn2_mutated_tail": {k: v for k, v in rc2.items() if k not in ("content", "reasoning")},
        }

        # --- Scenario D: Aux-Request Slot Isolation (11.3K main Hermes session + 41-tok aux call) ---
        sys_d = make_system_prompt(11300, "Main Hermes 11K workspace session.")
        msgs_d: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_d},
            {"role": "user", "content": "Confirm main 11K session loaded."},
        ]
        rd1 = post_chat(port, api_key, msgs_d, max_tokens=16, enable_thinking=False)
        msgs_d.append({"role": "assistant", "content": rd1["content"] or "Main session loaded."})

        # Interleaved 41-token auxiliary request (title/classifier sharing <|im_start|>system header)
        rd_aux = post_chat(port, api_key, [
            {"role": "system", "content": "Generate a 3-word title for this chat."},
            {"role": "user", "content": "User asked to confirm workspace session."},
        ], max_tokens=8, enable_thinking=False)

        # Follow-up on the 11.3K main Hermes session — must retain cache_n >= 11,000!
        msgs_d.append({"role": "user", "content": "Continue main 11K session: confirm telemetry intact in four words."})
        rd2 = post_chat(port, api_key, msgs_d, max_tokens=16, enable_thinking=False)
        results["scenario_d_aux_isolation"] = {
            "main_turn1_cold": {k: v for k, v in rd1.items() if k not in ("content", "reasoning")},
            "aux_41tok": {k: v for k, v in rd_aux.items() if k not in ("content", "reasoning")},
            "main_turn2_after_aux": {k: v for k, v in rd2.items() if k not in ("content", "reasoning")},
            "retained_11k_slot": rd2["cache_n"] >= 11000,
        }

        if getattr(args, "test_mixed_depth", False):
            # --- Scenario E: Mixed-Depth Dynamic T=2+CD / T=1 Slot Affinity & Throughput ---
            # 1. Start an 11K looped (T=2/T=3+CD) Hermes thinking session
            sys_e = make_system_prompt(11300, "Mixed-depth Hermes T=2+CD session.")
            high_extra = (
                {"loop_depth": args.mixed_high_depth, "loop_cd_omega": args.mixed_cd_omega}
                if getattr(args, "mixed_high_depth", 0) > 1
                else None
            )
            msgs_e: List[Dict[str, Any]] = [
                {"role": "system", "content": sys_e},
                {"role": "user", "content": "Compute 29 * 31 step by step and end with the exact integer."},
            ]
            re1 = post_chat(port, api_key, msgs_e, max_tokens=256, enable_thinking=True, extra_body=high_extra)
            msgs_e.append({"role": "assistant", "content": re1["content"].strip() or "899"})

            # 2. Interleaved 41-tok T=1 aux call (auto-routed to T=1 via --loop-auto-thinking)
            re_aux = post_chat(port, api_key, [
                {"role": "system", "content": "Generate a 3-word title for this chat."},
                {"role": "user", "content": "User asked to multiply 29 by 31."},
            ], max_tokens=16, enable_thinking=False)

            # 3. Back-to-back T=1 sustained JSON call (must stay on T=1 slot and NOT evict the 11K T=2 session!)
            re_json = post_chat(port, api_key, [
                {"role": "user", "content": (
                    "Output ONLY a valid minified JSON object with a single key \"items\" containing an array of "
                    "16 objects, each with keys \"id\" (1..16), \"name\" (\"node_1\"..\"node_16\"), \"active\" (true), "
                    "and \"score\" (id * 10). No markdown fences or prose."
                )},
            ], max_tokens=512, enable_thinking=False)
            json_valid = False
            try:
                parsed = json.loads(re_json["content"].strip())
                json_valid = isinstance(parsed, dict) and len(parsed.get("items", [])) == 16
            except Exception:
                json_valid = False

            # 4. Cross-depth prefix collision test: exact same 11K system prompt, but explicit loop_depth=1!
            # Must NOT reuse the T=2 slot's KV/GDN cache (cache_n must be 0)!
            re_xdepth = post_chat(port, api_key, [
                {"role": "system", "content": sys_e},
                {"role": "user", "content": "Confirm fast T=1 bypass in four words."},
            ], max_tokens=16, enable_thinking=True, extra_body={"loop_depth": 1})

            # 5. Follow-up on the 11K T=2+CD Hermes thinking session — must STILL retain >= 11,000 cached tokens!
            msgs_e.append({"role": "user", "content": "Now add 101 to 899 and state the result clearly."})
            re2 = post_chat(port, api_key, msgs_e, max_tokens=256, enable_thinking=True, extra_body=high_extra)

            results["scenario_e_mixed_depth"] = {
                "t2_turn1_cold": {k: v for k, v in re1.items() if k not in ("content", "reasoning")},
                "t1_aux_41tok": {k: v for k, v in re_aux.items() if k not in ("content", "reasoning")},
                "t1_json_fast": {k: v for k, v in re_json.items() if k not in ("content", "reasoning")},
                "t1_json_valid": json_valid,
                "cross_depth_t1_override": {k: v for k, v in re_xdepth.items() if k not in ("content", "reasoning")},
                "zero_cross_depth_contamination": re_xdepth["cache_n"] == 0,
                "t2_turn2_after_mixed_t1": {k: v for k, v in re2.items() if k not in ("content", "reasoning")},
                "retained_11k_t2_slot": re2["cache_n"] >= max(11000, re1["total_prompt_n"] - 32),
                "t2_turn2_correct": "1000" in (re2["content"] or ""),
            }
    finally:
        stop_ev.set()
        disiri_guard.kill_process_group(proc)
        try:
            proc.wait(timeout=15)
        except Exception:
            pass
        wt.join(timeout=5)
        log_fh.close()

    idle_ok, _ = q4e.wait_idle_recovery(device_dir, sensors, idle_vram, idle_gtt)
    results["guard_errors"] = guard_err
    results["telemetry"] = {**mon, "idle_recovered": idle_ok}
    Path(args.out_json).write_text(json.dumps(results, indent=2))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Hermes multi-turn prefix-cache & slot-isolation benchmark")
    ap.add_argument("--label", required=True)
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", default=None)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--ubatch-size", type=int, default=1024)
    ap.add_argument("--ctx-size", type=int, default=131072)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--cache-ram", type=int, default=0)
    ap.add_argument("--slot-prompt-similarity", type=float, default=None)
    ap.add_argument("--reasoning-budget", type=int, default=896)
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--test-mixed-depth", action="store_true")
    ap.add_argument("--mixed-high-depth", type=int, default=0)
    ap.add_argument("--mixed-cd-omega", type=float, default=0.20)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    res = run_suite(args)
    a = res["scenario_a_non_thinking"]
    b = res["scenario_b_thinking"]
    c = res["scenario_c_sys_mutation"]
    d = res["scenario_d_aux_isolation"]
    print(f"[{args.label}] A (Non-Think 5.6K warm): mean={a['warm_prompt_ms_mean']} ms (min={a['warm_prompt_ms_min']}, max={a['warm_prompt_ms_max']}), min_hit={a['warm_cache_hit_pct_min']}%")
    print(f"[{args.label}] B (Thinking  5.6K warm): mean={b['warm_prompt_ms_mean']} ms, min_hit={b['warm_cache_hit_pct_min']}% (t2={b['turns'][1]['prompt_ms']}ms/{b['turns'][1]['cache_hit_pct']}%, t3={b['turns'][2]['prompt_ms']}ms/{b['turns'][2]['cache_hit_pct']}%)")
    print(f"[{args.label}] C (Sys-Mut   5.6K tail): cache_n={c['turn2_mutated_tail']['cache_n']}/{c['turn2_mutated_tail']['total_prompt_n']} ({c['turn2_mutated_tail']['cache_hit_pct']}%), prompt_ms={c['turn2_mutated_tail']['prompt_ms']} ms")
    print(f"[{args.label}] D (Aux-Iso  11.3K+41t): retained={d['retained_11k_slot']}, cache_n={d['main_turn2_after_aux']['cache_n']}/{d['main_turn2_after_aux']['total_prompt_n']} ({d['main_turn2_after_aux']['cache_hit_pct']}%), prompt_ms={d['main_turn2_after_aux']['prompt_ms']} ms")
    if "scenario_e_mixed_depth" in res:
        e = res["scenario_e_mixed_depth"]
        print(
            f"[{args.label}] E (Mixed-Depth T=2/T=1): retained_11k={e['retained_11k_t2_slot']} "
            f"(hit={e['t2_turn2_after_mixed_t1']['cache_hit_pct']}%, prompt_ms={e['t2_turn2_after_mixed_t1']['prompt_ms']}ms), "
            f"zero_xdepth_leak={e['zero_cross_depth_contamination']} (xdepth_cache_n={e['cross_depth_t1_override']['cache_n']}), "
            f"t1_json={e['t1_json_fast']['predicted_per_second']} tok/s (valid={e['t1_json_valid']}), "
            f"t2_t1={e['t2_turn1_cold']['predicted_per_second']} tok/s, t2_t2={e['t2_turn2_after_mixed_t1']['predicted_per_second']} tok/s (ok={e['t2_turn2_correct']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
