#!/usr/bin/env python3
"""Build Qwen4-calibrated nested DVM2 draft vocabulary maps (e.g. 32K/128K, 48K/128K, 64K/128K).

Reads Qwen4's GGUF tokenizer table directly and optionally collects empirical token
frequencies from a running llama-server (/tokenize + /v1/chat/completions on a
disjoint synthetic calibration set — zero held-out evaluation leakage).
"""
import argparse
import collections
import glob
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_MODEL = str(
    _MODELS_DIR
    / "qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)

# Disjoint synthetic calibration prompts (coding, JSON/tools, reasoning, technical prose)
CALIBRATION_PROMPTS: List[Tuple[str, str]] = [
    (
        "You are a concise software engineer. Return valid JSON only.",
        'Write a JSON object describing a binary search function in Python with keys "signature", "time_complexity", "space_complexity", and "edge_cases" (array of 3 strings).',
    ),
    (
        "You are a systems programmer.",
        "Explain lock-free SPSC ring buffer memory ordering in C++20 using std::atomic with memory_order_acquire and memory_order_release. Keep it under 220 words with a short code snippet.",
    ),
    (
        "You are a database architect.",
        "Write an SQL query using a CTE and window function ROW_NUMBER() to deduplicate events by (tenant_id, event_uuid) keeping the latest received_at timestamp, plus explain the composite index needed.",
    ),
    (
        "You are an API tool assistant.",
        'Produce a structured JSON tool call payload for searching flight schedules: {"tool": "search_flights", "arguments": {"origin": "SFO", "destination": "NRT", "depart_date": "2026-05-14", "passengers": 2, "cabin": "economy"}} and explain how to validate the schema.',
    ),
    (
        "You are a numerical methods tutor.",
        "Derive the Newton-Raphson iteration for computing sqrt(x) and show 3 iterations starting from x0 = 2.0 for x = 5.0.",
    ),
    (
        "You are a Linux kernel and GPU performance engineer.",
        "Compare subgroup reductions versus shared memory barriers in Vulkan GLSL compute shaders for matrix-vector multiplication on Wave32 architectures.",
    ),
    (
        "You are a Rust developer.",
        "Show how to implement a small LRU cache struct in Rust using HashMap and VecDeque, handling capacity eviction cleanly.",
    ),
    (
        "You are a technical writer.",
        "Draft a brief incident postmortem template with sections: Summary, Timeline, Root Cause, Remediation, and Action Items.",
    ),
]


def read_gguf_vocab(gguf_path: Path) -> Tuple[List[str], List[int]]:
    def read_str(f) -> bytes:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n)

    def skip_val(f, vtype: int) -> None:
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vtype in sizes:
            f.seek(sizes[vtype], 1)
        elif vtype == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif vtype == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in sizes:
                f.seek(sizes[et] * cnt, 1)
            else:
                for _ in range(cnt):
                    skip_val(f, et)

    tokens = None
    ttypes = None
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            k = read_str(f).decode("utf-8", errors="replace")
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "tokenizer.ggml.tokens":
                _et, cnt = struct.unpack("<IQ", f.read(12))
                tokens = [read_str(f).decode("utf-8", errors="replace") for _ in range(cnt)]
            elif k == "tokenizer.ggml.token_type":
                _et, cnt = struct.unpack("<IQ", f.read(12))
                ttypes = list(struct.unpack(f"<{cnt}i", f.read(4 * cnt)))
            else:
                skip_val(f, vt)
            if tokens is not None and ttypes is not None:
                break

    if tokens is None or ttypes is None:
        raise RuntimeError(f"Missing tokenizer metadata in {gguf_path}")
    return tokens, ttypes


def http_json(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize_text(server_url: str, text: str) -> List[int]:
    resp = http_json(f"{server_url}/tokenize", {"content": text, "add_special": False})
    return [int(t) for t in resp.get("tokens", [])]


def collect_empirical_counts(server_url: str, generate: bool = True) -> collections.Counter:
    counts: collections.Counter = collections.Counter()

    # 1. Tokenize diverse Python standard library source files (clean code/doc/JSON/SQL/typing corpus)
    stdlib_dir = Path(os.__file__).resolve().parent
    sample_modules = [
        "json/decoder.py", "json/encoder.py", "asyncio/locks.py", "asyncio/tasks.py",
        "collections/__init__.py", "dataclasses.py", "pathlib.py", "re/__init__.py",
        "argparse.py", "http/client.py", "sqlite3/dbapi2.py", "typing.py",
        "urllib/request.py", "unittest/case.py", "subprocess.py", "datetime.py",
        "itertools.py", "functools.py", "statistics.py", "csv.py",
    ]
    corpus_chunks = 0
    for rel in sample_modules:
        p = stdlib_dir / rel
        if p.is_file():
            text = p.read_text(errors="ignore")[:32000]
            if text:
                for tok in tokenize_text(server_url, text):
                    counts[tok] += 1
                corpus_chunks += 1
    print(f"[calib] tokenized {corpus_chunks} stdlib modules -> {len(counts)} unique tokens, {sum(counts.values())} total")

    # 2. Generate live Qwen4 responses on the disjoint synthetic calibration prompts (weighted 10x)
    if generate:
        gen_tokens = 0
        for idx, (sys_msg, user_msg) in enumerate(CALIBRATION_PROMPTS):
            for tok in tokenize_text(server_url, sys_msg + "\n" + user_msg):
                counts[tok] += 5
            resp = http_json(
                f"{server_url}/v1/chat/completions",
                {
                    "model": "qwen4",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "max_tokens": 512,
                    "temperature": 0.0,
                },
            )
            msg = resp["choices"][0]["message"]
            out_text = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
            toks = tokenize_text(server_url, out_text)
            for tok in toks:
                counts[tok] += 10
            gen_tokens += len(toks)
            print(f"[calib] prompt {idx+1}/{len(CALIBRATION_PROMPTS)}: {len(toks)} generated tokens")
        print(f"[calib] total generated tokens={gen_tokens}, total unique observed={len(counts)}")

    return counts


def build_nested_dvm(
    tokens: Sequence[str],
    ttypes: Sequence[int],
    counts: Dict[int, int],
    n_tier1: int,
    n_tier2: int,
    out_path: Path,
    n_tier0: int = 0,
) -> None:
    n_full = len(tokens)
    is_dvm3 = n_tier0 > 0
    if is_dvm3:
        assert 0 < n_tier0 < n_tier1 < n_tier2 < n_full
    else:
        assert 0 < n_tier1 < n_tier2 < n_full

    ascii_bpe_chars = set(chr(c) for c in range(33, 127)) | {"\u0120", "\u010a", "\u0109", "\u010d", " "}
    is_ascii = [bool(t) and all(ch in ascii_bpe_chars for ch in t) for t in tokens]
    is_pad = [t.startswith("[PAD") and t.endswith("]") for t in tokens]

    ranked: List[int] = []
    used = [False] * n_full

    def push(tid: int) -> None:
        if 0 <= tid < n_full and not used[tid] and len(ranked) < n_tier2:
            used[tid] = True
            ranked.append(tid)

    # Priority 0: all special/control tokens + all 256 single-byte tokens
    for tid, tt in enumerate(ttypes):
        if tt in (3, 4) and not is_pad[tid]:
            push(tid)
    for tid in range(min(256, n_full)):
        push(tid)

    # Priority 1: empirically observed Qwen4 tokens sorted by (count desc, id asc)
    for tid, _cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if not is_pad[tid]:
            push(tid)

    # Priority 2: pure ASCII-BPE tokens sorted by BPE merge order (id asc)
    for tid in range(n_full):
        if is_ascii[tid] and not is_pad[tid]:
            push(tid)
            if len(ranked) >= n_tier2:
                break

    # Priority 3: remaining low-ID non-pad tokens by merge order
    for tid in range(n_full):
        if not is_pad[tid]:
            push(tid)
            if len(ranked) >= n_tier2:
                break

    assert len(ranked) == n_tier2
    if is_dvm3:
        s0 = sorted(ranked[:n_tier0])
        s1 = sorted(ranked[n_tier0:n_tier1])
        s2 = sorted(ranked[n_tier1:n_tier2])
        all_ids = s0 + s1 + s2
    else:
        s1 = sorted(ranked[:n_tier1])
        s2 = sorted(ranked[n_tier1:n_tier2])
        all_ids = s1 + s2

    assert len(all_ids) == n_tier2 and len(set(all_ids)) == n_tier2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        if is_dvm3:
            f.write(b"DVM3")
            f.write(struct.pack("<4I", n_full, n_tier2, n_tier1, n_tier0))
        else:
            f.write(b"DVM2")
            f.write(struct.pack("<3I", n_full, n_tier2, n_tier1))
        f.write(struct.pack(f"<{n_tier2}i", *all_ids))

    tot_c = sum(counts.values())
    t2_set = set(all_ids)
    if is_dvm3:
        t0_set = set(all_ids[:n_tier0])
        t1_set = set(all_ids[:n_tier1])
        if tot_c > 0:
            c0 = sum(v for k, v in counts.items() if k in t0_set)
            c1 = sum(v for k, v in counts.items() if k in t1_set)
            c2 = sum(v for k, v in counts.items() if k in t2_set)
            print(
                f"[dvm3] wrote {out_path} ({n_tier0}/{n_tier1}/{n_tier2}/{n_full}): "
                f"calib T1={100.0*c0/tot_c:.3f}% T2={100.0*c1/tot_c:.3f}% T3={100.0*c2/tot_c:.3f}% "
                f"ascii_in_T3={sum(1 for i in t2_set if is_ascii[i])}/{sum(is_ascii)}"
            )
    else:
        t1_set = set(all_ids[:n_tier1])
        if tot_c > 0:
            c1 = sum(v for k, v in counts.items() if k in t1_set)
            c2 = sum(v for k, v in counts.items() if k in t2_set)
            print(
                f"[dvm2] wrote {out_path} ({n_tier1}/{n_tier2}/{n_full}): "
                f"calib coverage T1={100.0*c1/tot_c:.3f}% T2={100.0*c2/tot_c:.3f}% "
                f"ascii_in_T2={sum(1 for i in t2_set if is_ascii[i])}/{sum(is_ascii)}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Qwen4-calibrated nested DVM2/DVM3 draft vocab maps")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to Qwen4 GGUF file")
    ap.add_argument("--server-url", default="", help="Running llama-server base URL for empirical calibration")
    ap.add_argument("--no-generate", action="store_true", help="Skip live generation, use /tokenize corpus only")
    ap.add_argument("--tier0", type=int, default=0, help="Optional DVM3 Tier 1 (32K) prefix size (0 = DVM2)")
    ap.add_argument("--tier1", type=int, default=65536, help="Tier 1 (DVM2) / Tier 2 (DVM3, 64K) prefix size")
    ap.add_argument("--tier2", type=int, default=131072, help="Outer pruned vocab size (128K)")
    ap.add_argument("--out", required=True, help="Output DVM2/DVM3 binary path")
    ap.add_argument("--save-counts", default="", help="Optional JSON path to save/load empirical counts")
    args = ap.parse_args()

    tokens, ttypes = read_gguf_vocab(Path(args.model))
    counts: Dict[int, int] = {}
    if args.save_counts and Path(args.save_counts).is_file() and not args.server_url:
        raw = json.loads(Path(args.save_counts).read_text())
        counts = {int(k): int(v) for k, v in raw.items()}
        print(f"[calib] loaded {len(counts)} token counts from {args.save_counts}")
    elif args.server_url:
        counts = dict(collect_empirical_counts(args.server_url.rstrip("/"), generate=not args.no_generate))
        if args.save_counts:
            Path(args.save_counts).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_counts).write_text(json.dumps(counts))
            print(f"[calib] saved counts to {args.save_counts}")

    build_nested_dvm(tokens, ttypes, counts, args.tier1, args.tier2, Path(args.out), n_tier0=args.tier0)


if __name__ == "__main__":
    main()
