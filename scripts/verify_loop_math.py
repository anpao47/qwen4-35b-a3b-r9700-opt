#!/usr/bin/env python3
"""Bit-exact check that converted GGUF loop sidecar matches source safetensors."""

from __future__ import annotations

import array
import json
import math
import struct
import sys
from pathlib import Path


def read_safetensors(path: Path):
    data = path.read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    hdr = json.loads(data[8 : 8 + n].decode("utf-8"))
    return hdr, data, 8 + n


def read_gguf(path: Path):
    data = path.read_bytes()
    assert data[:4] == b"GGUF"
    pos = 4
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, pos)
    pos += 20

    def r_str():
        nonlocal pos
        l = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = data[pos : pos + l].decode("utf-8")
        pos += l
        return s

    kvs = {}
    for _ in range(n_kv):
        k = r_str()
        vtype = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if vtype == 4:
            v = struct.unpack_from("<I", data, pos)[0]
            pos += 4
        elif vtype == 6:
            v = struct.unpack_from("<f", data, pos)[0]
            pos += 4
        elif vtype == 7:
            v = bool(data[pos])
            pos += 1
        elif vtype == 8:
            v = r_str()
        elif vtype == 9:
            atype, alen = struct.unpack_from("<IQ", data, pos)
            pos += 12
            assert atype == 4
            v = list(struct.unpack_from(f"<{alen}I", data, pos))
            pos += 4 * alen
        else:
            raise ValueError(f"Unsupported vtype {vtype}")
        kvs[k] = v

    tinfos = {}
    for _ in range(n_tensors):
        name = r_str()
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        ne = list(struct.unpack_from(f"<{nd}Q", data, pos))
        pos += 8 * nd
        gtype, off = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tinfos[name] = (ne, gtype, off)

    data_off = ((pos + 31) // 32) * 32
    return kvs, tinfos, data, data_off


def bf16_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u << 16))[0]


def main() -> None:
    st_path = Path(sys.argv[1])
    gguf_path = Path(sys.argv[2])
    hdr, st_data, st_base = read_safetensors(st_path)
    kvs, tinfos, g_data, g_base = read_gguf(gguf_path)

    print("GGUF KVs:", json.dumps(kvs, indent=2))

    # 1. Check norm_a (1.0 + weight)
    s, e = hdr["workspace_entry.norm_a.weight"]["data_offsets"]
    st_na = array.array("f")
    st_na.frombytes(st_data[st_base + s : st_base + e])
    ne, gt, off = tinfos["loop.we.norm_a.weight"]
    assert ne == [2048, 4] and gt == 0
    g_na = array.array("f")
    g_na.frombytes(g_data[g_base + off : g_base + off + 4 * 2048 * 4])
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    max_err = max(abs(f32(st_na[i] + 1.0) - g_na[i]) for i in range(len(st_na)))
    assert max_err == 0.0, f"norm_a err={max_err}"

    # 2. Check entry_a transpose bit-exactness:
    # safetensors entry_a_t is [in=16384, out=128] row-major
    # gguf loop.we.entry_a.weight has ne=[16384, 128] -> row-major [out=128, in=16384]
    s, e = hdr["workspace_entry.entry_a_t"]["data_offsets"]
    st_a = array.array("H")
    st_a.frombytes(st_data[st_base + s : st_base + e])
    ne, gt, off = tinfos["loop.we.entry_a.weight"]
    assert ne == [16384, 128] and gt == 30
    g_a = array.array("H")
    g_a.frombytes(g_data[g_base + off : g_base + off + 2 * 16384 * 128])
    for r_in in (0, 1, 513, 8191, 8192, 16383):
        for c_out in (0, 1, 63, 127):
            assert st_a[r_in * 128 + c_out] == g_a[c_out * 16384 + r_in], "transpose mismatch!"

    # 3. Check dot product parity for a deterministic vector x[0..16383]
    x = [math.sin(i * 0.0137) for i in range(16384)]
    for c_out in (0, 17, 127):
        # Reference: sum_k x[k] * entry_a_t[k, c_out]
        ref = sum(x[k] * bf16_to_f32(st_a[k * 128 + c_out]) for k in range(16384))
        # GGML mul_mat row c_out: sum_k x[k] * g_a[c_out, k]
        got = sum(x[k] * bf16_to_f32(g_a[c_out * 16384 + k]) for k in range(16384))
        assert ref == got, f"dot mismatch: {ref} vs {got}"

    print("PASS: GGUF sidecar bit-exact match verified (norm_a, transpose, matvec dot)!")


if __name__ == "__main__":
    main()
