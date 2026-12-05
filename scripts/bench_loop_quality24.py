#!/usr/bin/env python3
"""24-problem 8K-token automated quality benchmark for Looped-Qwen4-35B-A3B on UD-Q4_K_XL.

Evaluates T=1 vs T=2+LoopCD (0.20) vs T=3 (0.0) vs T=3+LoopCD (0.15) with max_tokens=8192
so hard coding/math reasoning traces do not truncate, while also recording exact stock Q5_K
MTP acceptance, decode tok/s, token count savings, VRAM, and GTT.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "harness"))

import bench_loop_gate0 as g0
import bench_phase6_suite as p6

EXTRA_CODING: List[Dict[str, Any]] = [
    {
        "id": "code_7_lazy_segtree_add_max",
        "prompt": (
            "Write a Python function `range_add_max(n: int, ops: list[tuple]) -> list[int]` for an initial "
            "all-zero array of length `n` (0-indexed). Each op in `ops` is either:\n"
            "- `('add', l, r, val)`: add `val` (int, may be negative) to all indices `i` with `l <= i <= r`\n"
            "- `('max', l, r)`: append `max(arr[l..r])` to the output list.\n"
            "Must run in O((n + len(ops)) log n) time using a lazy segment tree. "
            "Output ONLY a single ```python code block."
        ),
        "test_code": """
import random
rng = random.Random(42)
n = 60
arr = [0] * n
ops = []
want = []
for _ in range(300):
    l = rng.randint(0, n - 1)
    r = rng.randint(l, n - 1)
    if rng.random() < 0.6:
        v = rng.randint(-50, 50)
        ops.append(("add", l, r, v))
        for i in range(l, r + 1):
            arr[i] += v
    else:
        ops.append(("max", l, r))
        want.append(max(arr[l:r + 1]))
assert range_add_max(n, ops) == want
# Edge: negative max
assert range_add_max(5, [("add", 0, 4, -10), ("add", 2, 3, 3), ("max", 0, 4), ("max", 0, 1)]) == [-7, -10]
""",
    },
    {
        "id": "code_8_bitmask_tsp_precedence",
        "prompt": (
            "Write a Python function `min_tour_precedence(dist: list[list[int]], prereqs: list[tuple[int, int]]) -> int` "
            "for `n` cities `0..n-1` (`n <= 14`). Start at city `0`, visit every city `0..n-1` EXACTLY ONCE "
            "(do NOT return to 0), minimizing total edge cost `dist[u][v]`. For every `(a, b)` in `prereqs`, "
            "city `a` must be visited strictly BEFORE city `b`. Return `-1` if no valid Hamiltonian path exists. "
            "Output ONLY a single ```python code block."
        ),
        "test_code": """
import itertools
def brute(dist, prereqs):
    n = len(dist)
    best = 10**18
    for perm in itertools.permutations(range(1, n)):
        path = (0,) + perm
        pos = {c: i for i, c in enumerate(path)}
        if all(pos[a] < pos[b] for a, b in prereqs):
            cost = sum(dist[path[i]][path[i+1]] for i in range(n - 1))
            if cost < best:
                best = cost
    return -1 if best == 10**18 else best

d1 = [
    [0, 10, 15, 20, 25],
    [10, 0, 35, 25, 12],
    [15, 35, 0, 30, 18],
    [20, 25, 30, 0, 8],
    [25, 12, 18, 8, 0],
]
assert min_tour_precedence(d1, [(3, 1), (2, 4)]) == brute(d1, [(3, 1), (2, 4)])
assert min_tour_precedence(d1, [(1, 2), (2, 1)]) == -1
assert min_tour_precedence(d1, [(1, 0)]) == -1
assert min_tour_precedence([[0]], []) == 0
""",
    },
    {
        "id": "code_9_optimal_string_alignment_damerau",
        "prompt": (
            "Write a Python function `true_damerau_levenshtein(a: str, b: str) -> int` that computes the "
            "TRUE (unrestricted) Damerau-Levenshtein distance between lowercase ASCII strings `a` and `b`, "
            "allowing single-char insert, delete, substitute, and adjacent transposition (each cost 1), "
            "INCLUDING cases where a transposed substring is later edited (e.g. `true_damerau_levenshtein('ca', 'abc') == 2`: "
            "ca -> ac -> abc, whereas restricted OSA gives 3!). Output ONLY a single ```python code block."
        ),
        "test_code": """
assert true_damerau_levenshtein("ca", "abc") == 2
assert true_damerau_levenshtein("abc", "ca") == 2
assert true_damerau_levenshtein("a_cat", "an_act") == 2
assert true_damerau_levenshtein("kitten", "sitting") == 3
assert true_damerau_levenshtein("", "abcd") == 4
assert true_damerau_levenshtein("ab", "ba") == 1
assert true_damerau_levenshtein("abcd", "badc") == 2
assert true_damerau_levenshtein("ba", "acb") == 2
""",
    },
    {
        "id": "code_10_max_flow_min_cut",
        "prompt": (
            "Write a Python function `max_flow(n: int, edges: list[tuple[int, int, int]], s: int, t: int) -> int` "
            "that computes the exact maximum s-t flow in a directed graph with `n` vertices `0..n-1` and "
            "directed capacities `(u, v, cap)` (`cap >= 0`; parallel edges between the same `(u, v)` must sum "
            "their capacities, and self-loops should be ignored). Use Dinic's algorithm. "
            "Output ONLY a single ```python code block."
        ),
        "test_code": """
assert max_flow(6, [(0,1,16),(0,2,13),(1,2,10),(2,1,4),(1,3,12),(3,2,9),(2,4,14),(4,3,7),(3,5,20),(4,5,4)], 0, 5) == 23
assert max_flow(4, [(0,1,5),(0,1,7),(1,3,10),(0,2,3),(2,3,4),(1,2,2)], 0, 3) == 14
assert max_flow(4, [(0,1,1000000),(0,2,1000000),(1,2,1),(1,3,1000000),(2,3,1000000)], 0, 3) == 2000000
assert max_flow(3, [(0,1,5)], 0, 2) == 0
""",
    },
]

EXTRA_MATH: List[Dict[str, Any]] = [
    {
        "id": "math_6_euler_tower_mod",
        "prompt": (
            "Compute the last three digits (i.e., remainder modulo 1000) of `7^(7^(7^7))`. "
            "Put your final integer (0..999, without leading zeros) inside \\boxed{}."
        ),
        # phi(1000)=400, phi(400)=160, phi(160)=64.
        # 7^7 mod 64: 7^2=49, 7^4=2401=33 mod 64, 7^7 = 33*49*7 = 1617*7 = 17*7 = 119 = 55 mod 64.
        # Wait: 7^4 = 2401 = 37*64 + 33 -> 33. 7^2=49. 33*49 = 1617 = 25*64 + 17. 17*7 = 119 = 64 + 55.
        # Actually ord_160(7): 7^4 = 2401 = 15*160 + 1! So ord_160(7) = 4!
        # 7^7 mod 4 = (-1)^7 = 3 mod 4. So 7^(7^7) mod 160 = 7^3 mod 160 = 343 mod 160 = 23!
        # Next: ord_400(7): 7^4 = 2401 = 6*400 + 1! So ord_400(7) = 4!
        # Wait: 7^(7^7) mod 4 = 3 mod 4 -> 7^(7^(7^7)) mod 1000 = 7^343 mod 1000?
        # Wait: ord_1000(7): 7^20 = 1 mod 1000 (since 7^4=2401=1+2400 -> (1+2400)^5 = 1 mod 1000? 5*2400=12000=0 mod 1000! YES, ord_1000(7)=20!).
        # So we need 7^(7^7) mod 20! ord_20(7)=4 (7^2=49=9, 7^4=81=1 mod 20).
        # 7^7 mod 4 = 3 -> 7^(7^7) mod 20 = 7^3 mod 20 = 343 mod 20 = 3!
        # Therefore 7^(7^(7^7)) mod 1000 = 7^3 mod 1000 = 343!
        "answer": "343",
    },
    {
        "id": "math_7_forbidden_rook_perm",
        "prompt": (
            "How many permutations `(p_1, p_2, p_3, p_4, p_5, p_6)` of `{1, 2, 3, 4, 5, 6}` satisfy "
            "`p_i != i` for ALL `i in {1, 2, 3, 4, 5, 6}` AND `p_1 != 2` AND `p_2 != 1`? "
            "Put your final integer inside \\boxed{}."
        ),
        # Let's verify exact answer in Python when loading or here:
        # D_6 = 265.
        # With p_1=2: remaining {1,3,4,5,6} -> pos 2..6 where pos 2 avoids 2 (already used!), pos 3..6 avoid 3..6.
        #   Number of perms of 5 items with 4 forbidden fixed points = D_5 + D_4 = 44 + 9 = 53.
        # With p_2=1: symmetrically 53.
        # With BOTH p_1=2 and p_2=1: remaining {3,4,5,6} deranged = D_4 = 9.
        # Answer = 265 - 53 - 53 + 9 = 168!
        "answer": "168",
    },
    {
        "id": "math_8_floor_sum_lattice",
        "prompt": (
            "Compute the exact integer value of the sum:\n"
            "`S = sum_{k=1}^{99} floor(sqrt(k)) + sum_{m=1}^{20} floor(20 / m)`.\n"
            "Put your final integer inside \\boxed{}."
        ),
        # Part 1: sum_{k=1}^{99} floor(sqrt(k)):
        # For r=1..9, count is (r+1)^2 - r^2 = 2r + 1 -> sum_{r=1}^9 r*(2r+1) = 2*285 + 45 = 615.
        # Part 2: sum_{m=1}^{20} floor(20/m):
        # 20+10+6+5+4+3+2+2+2+2 + 10*1 = 56 + 10 = 66.
        # Total = 615 + 66 = 681.
        "answer": "681",
    },
]

EXTRA_AGENTIC: List[Dict[str, Any]] = [
    {
        "id": "agent_6_transactional_migration",
        "prompt": (
            "Simulate a 4-step database migration pipeline with rollback rules:\n"
            "Initial state: `schema_v = 1`, `rows = 1000`, `locked = False`, `events = []`.\n"
            "Step 1: Acquire lock (`locked = True`), append `'lock'` to `events`.\n"
            "Step 2: Run migration `v1->v2` (adds 250 rows, sets `schema_v = 2`, appends `'v2'`).\n"
            "Step 3: Validate constraint `rows <= 1200`. If it FAILS, rollback Step 2 (`schema_v = 1`, `rows = 1000`, append `'rollback_v2'`) and SKIP Step 4.\n"
            "Step 4 (only if Step 3 passed): Run migration `v2->v3` (`schema_v = 3`, append `'v3'`).\n"
            "Finally (ALWAYS runs, even after rollback): Release lock (`locked = False`), append `'unlock'`.\n"
            "Return ONLY a JSON object with keys `schema_v`, `rows`, `locked`, `events`."
        ),
        "check": lambda obj: (
            obj.get("schema_v") == 1
            and obj.get("rows") == 1000
            and obj.get("locked") is False
            and obj.get("events") == ["lock", "v2", "rollback_v2", "unlock"]
        ),
    },
]

ALL_CODING = g0.CODING_TASKS + EXTRA_CODING
ALL_MATH = g0.MATH_TASKS + EXTRA_MATH
ALL_AGENTIC = g0.AGENTIC_TASKS + EXTRA_AGENTIC


def run_arm(
    name: str,
    server_bin: Path,
    model: Path,
    engram: Path,
    dvm: Path,
    adapter: Path | None,
    depth: int,
    omega: float,
    ctx_size: int,
    parallel: int,
    max_tokens: int,
    out_dir: Path,
) -> Dict[str, Any]:
    port = 8093
    api_key = secrets.token_hex(16)
    log_path = out_dir / f"q24_{name}.server.log"

    # Wait briefly for VRAM to settle to idle before launching
    guard = g0.GpuMonitor(poll_s=0.25)
    for _ in range(20):
        snap = guard.snapshot()
        if snap["vram_used_mib"] < 512.0:
            break
        time.sleep(0.5)

    guard.start()
    proc = g0.launch_server(
        server_bin, model, engram, dvm,
        port, api_key, log_path,
        adapter, depth, omega, ctx_size, parallel,
    )
    res: Dict[str, Any] = {
        "arm": name,
        "adapter": adapter.name if adapter else None,
        "depth": depth,
        "omega": omega,
        "ctx_size": ctx_size,
        "parallel": parallel,
        "max_tokens": max_tokens,
    }
    try:
        # Warmup
        p6.stream_chat(
            port, api_key, "Reply OK.",
            {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
            max_tokens=16,
        )

        total_draft_n = total_draft_acc = total_pred_n = 0
        total_pred_ms = 0.0
        truncated_count = 0
        tasks_out: List[Dict[str, Any]] = []

        c_pass = m_pass = a_pass = 0
        for item in ALL_CODING:
            r = p6.stream_chat(
                port, api_key, item["prompt"],
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
                max_tokens=max_tokens,
            )
            code = g0.extract_python_code(r["content"])
            ok, err = g0.grade_coding(code, item["test_code"])
            c_pass += int(ok)
            if r["predicted_n"] >= max_tokens:
                truncated_count += 1
            total_draft_n += r["draft_n"]
            total_draft_acc += r["draft_n_accepted"]
            total_pred_n += r["predicted_n"]
            total_pred_ms += r["predicted_ms"]
            tasks_out.append({
                "id": item["id"], "cat": "coding", "pass": ok, "err": err[:180],
                "pred_n": r["predicted_n"], "tok_s": r["predicted_per_sec"],
                "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"],
            })

        for item in ALL_MATH:
            r = p6.stream_chat(
                port, api_key, item["prompt"],
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
                max_tokens=max_tokens,
            )
            got = g0.extract_boxed(r["content"])
            ok = (got == item["answer"])
            m_pass += int(ok)
            if r["predicted_n"] >= max_tokens:
                truncated_count += 1
            total_draft_n += r["draft_n"]
            total_draft_acc += r["draft_n_accepted"]
            total_pred_n += r["predicted_n"]
            total_pred_ms += r["predicted_ms"]
            tasks_out.append({
                "id": item["id"], "cat": "math", "pass": ok, "got": got, "want": item["answer"],
                "pred_n": r["predicted_n"], "tok_s": r["predicted_per_sec"],
                "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"],
            })

        for item in ALL_AGENTIC:
            r = p6.stream_chat(
                port, api_key, item["prompt"],
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
                max_tokens=4096,
            )
            obj = g0.extract_json(r["content"])
            ok = bool(obj is not None and item["check"](obj))
            a_pass += int(ok)
            total_draft_n += r["draft_n"]
            total_draft_acc += r["draft_n_accepted"]
            total_pred_n += r["predicted_n"]
            total_pred_ms += r["predicted_ms"]
            tasks_out.append({
                "id": item["id"], "cat": "agentic", "pass": ok,
                "pred_n": r["predicted_n"], "tok_s": r["predicted_per_sec"],
                "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"],
            })

        res["scores"] = {
            "coding": f"{c_pass}/{len(ALL_CODING)}",
            "math": f"{m_pass}/{len(ALL_MATH)}",
            "agentic": f"{a_pass}/{len(ALL_AGENTIC)}",
            "total": f"{c_pass + m_pass + a_pass}/{len(ALL_CODING) + len(ALL_MATH) + len(ALL_AGENTIC)}",
            "total_int": c_pass + m_pass + a_pass,
            "truncated": truncated_count,
        }
        res["mtp"] = {
            "total_pred_n": total_pred_n,
            "agg_decode_tok_s": round(total_pred_n * 1000.0 / total_pred_ms, 2) if total_pred_ms > 0 else 0.0,
            "draft_n": total_draft_n,
            "draft_accepted": total_draft_acc,
            "accept_pct": round(100.0 * total_draft_acc / total_draft_n, 2) if total_draft_n > 0 else 0.0,
            "tokens_per_step": round(total_pred_n / max(1, total_pred_n - total_draft_acc), 3),
        }
        res["tasks"] = tasks_out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        summary = guard.stop()
        res["guard"] = {
            "min_free_vram_mib": round(summary["min_free_vram_mib"], 1),
            "peak_gtt_mib": round(summary["peak_gtt_used_mib"], 1),
            "active_swap_delta_mib": round(summary["swap_delta_mib"], 1),
            "min_ram_avail_mib": round(summary["min_ram_avail_mib"], 1),
            "peak_hotspot_c": round(summary["peak_hotspot_c"], 1),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--engram", required=True, type=Path)
    ap.add_argument("--dvm", required=True, type=Path)
    ap.add_argument("--adapter-t2", required=True, type=Path)
    ap.add_argument("--adapter-t3", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-tokens", type=int, default=8192)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    server_bin = args.bin_dir / "llama-server"
    arms = [
        ("t1_stock", None, 0, -1.0, 131072, 2),
        ("t2_cd020", args.adapter_t2, 2, 0.20, 131072, 2),
        ("t3_base", args.adapter_t3, 3, 0.0, 98304, 2),
        ("t3_cd015", args.adapter_t3, 3, 0.15, 98304, 2),
    ]
    out: Dict[str, Any] = {}
    for name, adp, depth, omega, ctx_s, par in arms:
        print(f"[Q24] Running {name} (ctx={ctx_s}, max_tok={args.max_tokens}) ...", flush=True)
        r = run_arm(name, server_bin, args.model, args.engram, args.dvm, adp, depth, omega, ctx_s, par, args.max_tokens, args.out_dir)
        out[name] = r
        print(
            f"  -> {name}: total={r['scores']['total']} (code={r['scores']['coding']}, math={r['scores']['math']}, "
            f"agent={r['scores']['agentic']}, trunc={r['scores']['truncated']}), "
            f"tok/s={r['mtp']['agg_decode_tok_s']}, mtp={r['mtp']['accept_pct']}%, pred_n={r['mtp']['total_pred_n']}, "
            f"vram_free={r['guard']['min_free_vram_mib']} MiB, gtt={r['guard']['peak_gtt_mib']} MiB",
            flush=True,
        )
        (args.out_dir / "quality24_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
