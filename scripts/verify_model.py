#!/usr/bin/env python3
"""Verify downloaded Qwen4-35B-A3B model and engram files against model_manifest.json."""
import hashlib
import json
import os
import sys
from pathlib import Path

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "model_manifest.json"
CHUNK_BYTES = 16 * 1024 * 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    manifest = json.loads(MANIFEST_PATH.read_text())
    all_ok = True
    sums_lines: list[str] = []

    for entry in manifest["files"]:
        models_dir = os.environ.get("MODELS_DIR", str(Path.home() / "Models"))
        raw_p = entry["local_path"].replace("${MODELS_DIR:-$HOME/Models}", models_dir)
        path = Path(os.path.expandvars(os.path.expanduser(raw_p)))
        expected_size = int(entry["size_bytes"])
        expected_sha = entry["sha256"]
        print(f"Checking {entry['role']}: {path}")
        if not path.is_file():
            print(f"  MISSING: {path}", file=sys.stderr)
            all_ok = False
            continue
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            print(f"  SIZE MISMATCH: got {actual_size:,}, expected {expected_size:,}", file=sys.stderr)
            all_ok = False
            continue
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            print(f"  SHA256 MISMATCH:\n    got:      {actual_sha}\n    expected: {expected_sha}", file=sys.stderr)
            all_ok = False
            continue
        print(f"  OK ({actual_size / (1024**3):.2f} GiB, sha256={actual_sha[:16]}...)")
        sums_lines.append(f"{actual_sha}  {path}")

    if all_ok:
        models_dir = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
        sums_path = models_dir / "qwen4-35b-a3b/SHA256SUMS"
        sums_path.write_text("\n".join(sums_lines) + "\n")
        print(f"Wrote verified checksums to {sums_path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
