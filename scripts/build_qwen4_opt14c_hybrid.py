#!/usr/bin/env python3
"""Phase 14C: Lossless GGUF v3 surgical tensor-splice builder for Qwen4-35B-A3B.

Builds a separate selective mixed-precision candidate GGUF (~24.17 GiB, +1.16 GiB over UD-Q4_K_XL)
by verbatim-copying Unsloth imatrix-calibrated tensor payloads:
  - Base: UD-Q4_K_XL (23.01 GiB, preserving its superior Q8_0 blk.0..38.attn_qkv_gate.weight!)
  - Upgraded from UD-Q5_K_M (strictly bounded +1.16 GiB total):
      * output.weight: Q6_K -> Q8_0 (+117.5 MiB)
      * token_embd.weight: IQ4_NL -> Q5_K (+60.6 MiB)
      * blk.40.* (embedded MTP layer): Q5_K -> Q6_K (+107.6 MiB)
      * blk.12..27.ffn_{gate,up,down}_exps.weight (looped core): Q4_K->Q5_K / Q5_K->Q6_K (+904.0 MiB)

Never modifies existing GGUF files in place.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
from pathlib import Path
from typing import Dict, List, Tuple

GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256), 16: ("IQ2_XXS", 66, 256), 17: ("IQ2_XS", 74, 256),
    18: ("IQ3_XXS", 98, 256), 19: ("IQ1_S", 50, 256), 20: ("IQ4_NL", 18, 32), 21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256), 23: ("IQ4_XS", 136, 256), 24: ("I8", 1, 1), 25: ("I16", 2, 1),
    26: ("I32", 4, 1), 27: ("I64", 8, 1), 28: ("F64", 8, 1), 29: ("IQ1_M", 56, 256), 30: ("BF16", 2, 1),
}

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_BASE = str(_MODELS_DIR / "qwen4-35b-a3b/unsloth-ud-q4-k-xl-85a5118/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
DEFAULT_DONOR = str(_MODELS_DIR / "qwen4-35b-a3b/unsloth-ud-q5-k-m/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf")
DEFAULT_OUT = str(_MODELS_DIR / "qwen4-35b-a3b/opt14c-selective-hybrid/Qwen4-35B-A3B-Opt14C-Hybrid-00001-of-00002.gguf")


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def skip_val(f, vt: int) -> None:
    if vt in (0, 1, 7):
        f.seek(1, 1)
    elif vt in (2, 3):
        f.seek(2, 1)
    elif vt in (4, 5, 6):
        f.seek(4, 1)
    elif vt in (10, 11, 12):
        f.seek(8, 1)
    elif vt == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in (0, 1, 7):
            f.seek(cnt, 1)
        elif et in (2, 3):
            f.seek(cnt * 2, 1)
        elif et in (4, 5, 6):
            f.seek(cnt * 4, 1)
        elif et in (10, 11, 12):
            f.seek(cnt * 8, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        raise ValueError(f"Unsupported GGUF value type: {vt}")


def read_gguf_index(path: Path) -> Tuple[bytes, int, List[Dict]]:
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not GGUF: {path}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, f"Expected GGUF v3, got v{ver}"
        alignment = 32
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(f, vt)
        kv_end = f.tell()
        tensors: List[Dict] = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offs = struct.unpack("<IQ", f.read(12))
            tname, bsz, blen = GGML_TYPES[ttype]
            nel = 1
            for d in dims:
                nel *= d
            assert nel % blen == 0, f"Unaligned tensor {name}: nel={nel}, blen={blen}"
            nbytes = (nel // blen) * bsz
            tensors.append({
                "name": name,
                "dims": dims,
                "ttype": ttype,
                "tname": tname,
                "offset": offs,
                "nbytes": nbytes,
            })
        data_start = align_up(f.tell(), alignment)
        f.seek(0)
        header_and_kv = f.read(kv_end)
    return header_and_kv, alignment, tensors, data_start


def should_upgrade_from_donor(name: str) -> bool:
    if name in ("output.weight", "token_embd.weight"):
        return True
    if name.startswith("blk.40."):
        return True
    m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
    if m:
        layer = int(m.group(1))
        if 12 <= layer <= 27:
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--donor", default=DEFAULT_DONOR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    base_path = Path(args.base).resolve()
    donor_path = Path(args.donor).resolve()
    out_path = Path(args.out).resolve()
    assert out_path != base_path and out_path != donor_path, "Refusing to overwrite source GGUF!"

    hdr_kv, align_b, base_tensors, base_data_start = read_gguf_index(base_path)
    _, align_d, donor_tensors, donor_data_start = read_gguf_index(donor_path)
    assert align_b == align_d == 32
    donor_map = {t["name"]: t for t in donor_tensors}
    assert len(base_tensors) == len(donor_tensors)

    plan: List[Tuple[str, Dict, int]] = []
    cur_off = 0
    upgraded_cnt = 0
    delta_bytes = 0
    for bt in base_tensors:
        name = bt["name"]
        dt = donor_map[name]
        assert bt["dims"] == dt["dims"], f"Dim mismatch on {name}"
        if should_upgrade_from_donor(name) and dt["ttype"] != bt["ttype"]:
            src = "donor"
            chosen = dt
            upgraded_cnt += 1
            delta_bytes += dt["nbytes"] - bt["nbytes"]
        else:
            src = "base"
            chosen = bt
        cur_off = align_up(cur_off, align_b)
        plan.append((src, chosen, cur_off))
        cur_off += chosen["nbytes"]

    print(f"Plan: {len(plan)} tensors | upgraded={upgraded_cnt} | delta=+{delta_bytes / 1024**2:.1f} MiB (+{delta_bytes / 1024**3:.3f} GiB)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".gguf.tmp")

    # Encode tensor directory
    tdir = bytearray()
    for _, chosen, out_off in plan:
        nb = chosen["name"].encode("utf-8")
        tdir += struct.pack("<Q", len(nb)) + nb
        dims = chosen["dims"]
        tdir += struct.pack("<I", len(dims))
        tdir += struct.pack(f"<{len(dims)}Q", *dims)
        tdir += struct.pack("<IQ", chosen["ttype"], out_off)

    out_data_start = align_up(len(hdr_kv) + len(tdir), align_b)
    pad_len = out_data_start - (len(hdr_kv) + len(tdir))

    buf_sz = 16 * 1024 * 1024
    with open(base_path, "rb") as fb, open(donor_path, "rb") as fd, open(tmp_path, "wb") as fo:
        fo.write(hdr_kv)
        fo.write(tdir)
        if pad_len:
            fo.write(b"\x00" * pad_len)
        for src, chosen, out_off in plan:
            cur_pos = fo.tell() - out_data_start
            if out_off > cur_pos:
                fo.write(b"\x00" * (out_off - cur_pos))
            sf = fd if src == "donor" else fb
            s_start = donor_data_start if src == "donor" else base_data_start
            sf.seek(s_start + chosen["offset"])
            rem = chosen["nbytes"]
            while rem > 0:
                chunk = sf.read(min(buf_sz, rem))
                assert len(chunk) > 0, f"Short read on {chosen['name']}"
                fo.write(chunk)
                rem -= len(chunk)

    tmp_path.rename(out_path)
    # Verify output parses cleanly
    _, _, verify_t, verify_ds = read_gguf_index(out_path)
    assert len(verify_t) == len(base_tensors)
    expected_sz = verify_ds + verify_t[-1]["offset"] + verify_t[-1]["nbytes"]
    actual_sz = out_path.stat().st_size
    assert actual_sz == expected_sz, f"Size mismatch: {actual_sz} != {expected_sz}"
    print(f"Wrote verified hybrid GGUF: {out_path} ({actual_sz / 1024**3:.3f} GiB, {len(verify_t)} tensors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
