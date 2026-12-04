#!/usr/bin/env python3
"""Pre-warm Qwen4-35B-A3B Q8_0 engram into Linux page cache (system RAM) and verify residency.

Why this exists:
  With `--load-mode mmap --lazy-mode off` (or `on`), Linux keeps mmap'd engram pages in clean
  file-backed page cache rather than locked anonymous RAM. Pre-warming sequentially populates
  the 20.27 GiB engram into RAM at full NVMe speed (~seconds) so cold prompts incur zero SSD
  page faults, while still allowing the kernel to reclaim clean pages cleanly if amdgpu D3cold
  evicts VRAM BOs to GTT during idle periods.
"""
import argparse
import ctypes
import mmap
import os
import sys
import time
from pathlib import Path

DEFAULT_ENGRAM = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models"))) / (
    "qwen4-35b-a3b/engram-q8-0-85a5118/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
)
POSIX_FADV_WILLNEED = 3
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB sequential read chunks


def read_meminfo_gib() -> dict[str, float]:
    out: dict[str, float] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            out[parts[0][:-1]] = int(parts[1]) / (1024.0 * 1024.0)
    return out


def check_residency(path: Path) -> tuple[int, int]:
    """Return (resident_pages, total_pages) via mmap(PROT_READ) + mincore(2) in 256 MiB windows."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    libc.mmap.restype = ctypes.c_void_p
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.mincore.restype = ctypes.c_int

    map_failed = ctypes.c_void_p(-1).value
    page_size = os.sysconf("SC_PAGE_SIZE")
    file_size = path.stat().st_size
    window_size = 256 * 1024 * 1024  # multiple of page_size

    resident_pages = 0
    total_pages = (file_size + page_size - 1) // page_size

    with path.open("rb") as f:
        fd = f.fileno()
        offset = 0
        while offset < file_size:
            length = min(window_size, file_size - offset)
            n_pages = (length + page_size - 1) // page_size
            addr = libc.mmap(None, length, mmap.PROT_READ, mmap.MAP_SHARED, fd, offset)
            if addr == map_failed:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
            try:
                buf = (ctypes.c_ubyte * n_pages)()
                rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(length), buf)
                if rc != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))
                resident_pages += sum(b & 1 for b in buf)
            finally:
                libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(length))
            offset += length

    return resident_pages, total_pages


def prewarm(path: Path, min_avail_gib: float) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Engram file not found: {path}")

    size_bytes = path.stat().st_size
    size_gib = size_bytes / (1024.0 ** 3)
    mem = read_meminfo_gib()
    avail_before = mem.get("MemAvailable", 0.0)

    print(f"Engram: {path}")
    print(f"Size:   {size_gib:.2f} GiB ({size_bytes:,} bytes)")
    print(f"RAM available before warm: {avail_before:.2f} GiB (SwapFree: {mem.get('SwapFree', 0.0):.2f} GiB)")

    res_before, total_pages = check_residency(path)
    pct_before = 100.0 * res_before / max(total_pages, 1)
    print(f"Residency before warm: {pct_before:.1f}% ({res_before}/{total_pages} pages)")

    if pct_before < 99.0 and avail_before < (size_gib * (1.0 - pct_before / 100.0) + min_avail_gib):
        print(
            f"WARNING: Available RAM ({avail_before:.2f} GiB) is below recommended headroom "
            f"(engram delta + {min_avail_gib:.1f} GiB). Stop disiri-llama-server.service first "
            f"if Inkling is currently loaded.",
            file=sys.stderr,
        )

    t0 = time.monotonic()
    with path.open("rb") as f:
        try:
            os.posix_fadvise(f.fileno(), 0, size_bytes, POSIX_FADV_WILLNEED)
        except OSError:
            pass
        read_total = 0
        while True:
            chunk = f.read(CHUNK_BYTES)
            if not chunk:
                break
            read_total += len(chunk)
    dt = max(time.monotonic() - t0, 1e-6)
    bw = (read_total / (1024.0 ** 3)) / dt

    res_after, _ = check_residency(path)
    pct_after = 100.0 * res_after / max(total_pages, 1)
    mem_after = read_meminfo_gib()
    print(f"Read {read_total / (1024.0 ** 3):.2f} GiB in {dt:.2f} s ({bw:.2f} GiB/s)")
    print(f"Residency after warm:  {pct_after:.1f}% ({res_after}/{total_pages} pages)")
    print(
        f"RAM available after warm:  {mem_after.get('MemAvailable', 0.0):.2f} GiB "
        f"(Cached: {mem_after.get('Cached', 0.0):.2f} GiB)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-warm Qwen4 engram file into Linux RAM page cache.")
    parser.add_argument("--engram", type=Path, default=DEFAULT_ENGRAM, help="Path to Q8_0 engram .gguf_file")
    parser.add_argument("--check-only", action="store_true", help="Only report current RAM residency")
    parser.add_argument(
        "--min-avail-gib",
        type=float,
        default=4.0,
        help="Minimum free RAM headroom (GiB) to warn below before warming",
    )
    args = parser.parse_args()

    if args.check_only:
        res, tot = check_residency(args.engram)
        pct = 100.0 * res / max(tot, 1)
        page_gib = (res * os.sysconf("SC_PAGE_SIZE")) / (1024.0 ** 3)
        print(f"{args.engram.name}: {pct:.1f}% resident ({page_gib:.2f} GiB in page cache)")
        return 0

    prewarm(args.engram, args.min_avail_gib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
