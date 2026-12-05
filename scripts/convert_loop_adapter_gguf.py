#!/usr/bin/env python3
"""Convert Looped-Qwen4-35B-A3B mlx/default_t{2,3} safetensors into a llama.cpp GGUF sidecar.

Pure Python stdlib (no torch/numpy required). Preserves BF16 matmul weights bit-exact
(transposed from safetensors [in_dim, out_dim] into ggml mul_mat layout ne=[in_dim, out_dim],
i.e. row-major [out_dim, in_dim]) and F32 gate/norm tensors, pre-baking GroupedRMSNorm's
(1.0 + weight) parameterization so llama.cpp can use standard ggml_rms_norm * norm_w.
"""

from __future__ import annotations

import argparse
import array
import json
import struct
from pathlib import Path

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_str(key: str, val: str) -> bytes:
    return pack_str(key) + struct.pack("<I", GGUF_TYPE_STRING) + pack_str(val)


def pack_kv_u32(key: str, val: int) -> bytes:
    return pack_str(key) + struct.pack("<II", GGUF_TYPE_UINT32, int(val))


def pack_kv_f32(key: str, val: float) -> bytes:
    return pack_str(key) + struct.pack("<If", GGUF_TYPE_FLOAT32, float(val))


def pack_kv_bool(key: str, val: bool) -> bytes:
    return pack_str(key) + struct.pack("<IB", GGUF_TYPE_BOOL, 1 if val else 0)


def pack_kv_u32_arr(key: str, vals: list[int]) -> bytes:
    out = bytearray()
    out += pack_str(key)
    out += struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_UINT32, len(vals))
    for v in vals:
        out += struct.pack("<I", int(v))
    return bytes(out)


def transpose_bf16_2d(raw: bytes, rows: int, cols: int) -> bytes:
    """Transpose row-major BF16 [rows, cols] -> row-major BF16 [cols, rows]."""
    src = array.array("H")
    src.frombytes(raw)
    assert len(src) == rows * cols, f"expected {rows*cols} bf16 elems, got {len(src)}"
    dst = array.array("H", [0]) * (rows * cols)
    for r in range(rows):
        row_off = r * cols
        for c in range(cols):
            dst[c * rows + r] = src[row_off + c]
    return dst.tobytes()


def add_one_f32(raw: bytes) -> bytes:
    arr = array.array("f")
    arr.frombytes(raw)
    for i in range(len(arr)):
        arr[i] += 1.0
    return arr.tobytes()


def read_safetensors(path: Path) -> tuple[dict, bytes, int]:
    data = path.read_bytes()
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    return hdr, data, 8 + hdr_len


def get_tensor_bytes(hdr: dict, data: bytes, base: int, key: str) -> tuple[str, list[int], bytes]:
    info = hdr[key]
    s, e = info["data_offsets"]
    return info["dtype"], info["shape"], data[base + s : base + e]


def align_up(offset: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % align
    return offset if rem == 0 else offset + (align - rem)


def convert(st_path: Path, meta_path: Path, out_path: Path) -> None:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    hdr, data, base = read_safetensors(st_path)

    num_passes = int(meta["num_passes"])
    core_start = int(meta["core_start"])
    core_end = int(meta["core_end"])
    hc_count = int(meta["hc_count"])
    hidden_size = int(meta["hidden_size"])
    mixer_layers = [int(x) for x in meta["mixer_layers"]]
    delta_rms_match = bool(meta.get("delta_rms_match", True))
    s_hat_mode = str(meta.get("s_hat_mode", "rms_match"))
    loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))

    assert s_hat_mode == "rms_match", f"Unsupported s_hat_mode={s_hat_mode}"
    assert int(meta.get("coda_lora_layers", 0)) == 0, "Only zero-LoRA adapters are supported"

    stream_dim = hc_count * hidden_size
    _, a_shape, a_raw = get_tensor_bytes(hdr, data, base, "workspace_entry.entry_a_t")
    assert a_shape[0] == 2 * stream_dim, f"Unexpected entry_a_t shape {a_shape}"
    rank = int(a_shape[1])

    # Build tensor list: (name, ggml_dims_ne, ggml_type, payload_bytes)
    tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_bf16_mat(st_key: str, gguf_name: str, expected_in: int, expected_out: int) -> None:
        dt, shp, raw = get_tensor_bytes(hdr, data, base, st_key)
        assert dt == "BF16", f"{st_key}: expected BF16, got {dt}"
        assert shp == [expected_in, expected_out], f"{st_key}: expected {[expected_in, expected_out]}, got {shp}"
        # Safetensors stores transposed [in_dim, out_dim]; ggml_mul_mat expects row-major [out_dim, in_dim]
        # with ggml dims ne=[in_dim, out_dim].
        t_bytes = transpose_bf16_2d(raw, expected_in, expected_out)
        tensors.append((gguf_name, [expected_in, expected_out], GGML_TYPE_BF16, t_bytes))

    def add_f32_hc(st_key: str, gguf_name: str, bake_plus_one: bool = False) -> None:
        dt, shp, raw = get_tensor_bytes(hdr, data, base, st_key)
        assert dt == "F32", f"{st_key}: expected F32, got {dt}"
        assert shp == [hc_count, hidden_size], f"{st_key}: expected {[hc_count, hidden_size]}, got {shp}"
        payload = add_one_f32(raw) if bake_plus_one else raw
        # Row-major [hc_count, hidden_size] == ggml ne=[hidden_size, hc_count].
        tensors.append((gguf_name, [hidden_size, hc_count], GGML_TYPE_F32, payload))

    # Shared WorkspaceEntry weights
    add_f32_hc("workspace_entry.norm_a.weight", "loop.we.norm_a.weight", bake_plus_one=True)
    add_f32_hc("workspace_entry.norm_s.weight", "loop.we.norm_s.weight", bake_plus_one=True)
    add_bf16_mat("workspace_entry.entry_a_t", "loop.we.entry_a.weight", 2 * stream_dim, rank)
    add_bf16_mat("workspace_entry.entry_b_t", "loop.we.entry_b.weight", rank, stream_dim)

    # Shared CrossPassMixer weights
    for lid in mixer_layers:
        add_f32_hc(f"mixer.{lid}.norm.weight", f"loop.mixer.{lid}.norm.weight", bake_plus_one=True)
        add_bf16_mat(f"mixer.{lid}.mix_a_t", f"loop.mixer.{lid}.mix_a.weight", stream_dim, rank)
        add_bf16_mat(f"mixer.{lid}.mix_b_t", f"loop.mixer.{lid}.mix_b.weight", rank, stream_dim)

    # Per-pass pre-folded tanh gates
    for p in range(1, num_passes):
        add_f32_hc(f"pass.{p}.workspace_entry.gs_tanh", f"loop.p{p}.we.gs_tanh")
        gm_key = f"pass.{p}.workspace_entry.gm_tanh" if delta_rms_match else f"pass.{p}.workspace_entry.gm"
        add_f32_hc(gm_key, f"loop.p{p}.we.gm_tanh")
        for lid in mixer_layers:
            g_key = f"pass.{p}.mixer.{lid}.gamma_tanh" if delta_rms_match else f"pass.{p}.mixer.{lid}.gamma"
            dk_key = (
                f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"
                if delta_rms_match
                else f"pass.{p}.mixer.{lid}.one_plus_dkappa"
            )
            add_f32_hc(g_key, f"loop.p{p}.mixer.{lid}.gamma_tanh")
            add_f32_hc(dk_key, f"loop.p{p}.mixer.{lid}.one_plus_dkappa_tanh")

    kvs = [
        pack_kv_str("general.architecture", "qwen4loop"),
        pack_kv_str("general.name", f"Looped-Qwen4-35B-A3B-T{num_passes}"),
        pack_kv_u32("loop.num_passes", num_passes),
        pack_kv_u32("loop.core_start", core_start),
        pack_kv_u32("loop.core_end", core_end),
        pack_kv_u32("loop.hc_count", hc_count),
        pack_kv_u32("loop.hidden_size", hidden_size),
        pack_kv_u32("loop.rank", rank),
        pack_kv_u32_arr("loop.mixer_layers", mixer_layers),
        pack_kv_bool("loop.delta_rms_match", delta_rms_match),
        pack_kv_f32("loop.cd_omega_default", loop_cd_omega),
    ]

    # Compute aligned data offsets
    offsets: list[int] = []
    cur_off = 0
    for _, _, _, payload in tensors:
        cur_off = align_up(cur_off, GGUF_DEFAULT_ALIGNMENT)
        offsets.append(cur_off)
        cur_off += len(payload)

    out = bytearray()
    out += GGUF_MAGIC
    out += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for kv in kvs:
        out += kv

    for (name, ne, gtype, _), off in zip(tensors, offsets):
        out += pack_str(name)
        out += struct.pack("<I", len(ne))
        for d in ne:
            out += struct.pack("<Q", int(d))
        out += struct.pack("<IQ", gtype, off)

    data_start = align_up(len(out), GGUF_DEFAULT_ALIGNMENT)
    out += b"\x00" * (data_start - len(out))

    for (_, _, _, payload), off in zip(tensors, offsets):
        pad = (data_start + off) - len(out)
        if pad > 0:
            out += b"\x00" * pad
        out += payload

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out)
    print(f"Wrote {out_path} ({len(out) / (1024*1024):.2f} MiB, {len(tensors)} tensors, T={num_passes}, rank={rank})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Looped-Qwen4 mlx safetensors sidecar to GGUF")
    ap.add_argument("--safetensors", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    convert(args.safetensors, args.meta, args.out)


if __name__ == "__main__":
    main()
