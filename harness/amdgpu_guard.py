#!/usr/bin/env python3
"""Guarded execution & sysfs/hwmon telemetry harness for Linux amdgpu discrete GPUs.

Monitors VRAM headroom, GTT growth, hotspot/VRAM temperatures, and power/energy via
`/sys/class/drm/card*/device` (no root required). Automatically kills the child process
group if any thermal or memory guard trips, and verifies idle VRAM/GTT recovery on exit.
"""
import argparse
import errno
import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Optional


MIB = 1024 * 1024


def find_drm_device(pci_slot: Optional[str] = None, drm_root: str = "/sys/class/drm") -> Path:
    """Locate an amdgpu DRM device directory.

    If `pci_slot` (or `AMDGPU_PCI_SLOT`) is provided, matches that exact PCI slot.
    Otherwise auto-detects the discrete amdgpu card with the largest `mem_info_vram_total`.
    """
    slot = pci_slot or os.environ.get("AMDGPU_PCI_SLOT") or None
    best_dev: Optional[Path] = None
    best_vram = -1

    for card_dir in sorted(glob.glob(os.path.join(drm_root, "card[0-9]*"))):
        if "-" in os.path.basename(card_dir):
            continue
        dev = Path(card_dir) / "device"
        uevent = dev / "uevent"
        if not uevent.is_file():
            continue
        text = uevent.read_text(errors="replace")
        if slot is not None:
            if f"PCI_SLOT_NAME={slot}" in text:
                return dev
            continue
        vram_file = dev / "mem_info_vram_total"
        if not vram_file.is_file():
            continue
        vram_total = read_int_file(vram_file)
        if vram_total is not None and vram_total > best_vram:
            best_vram = vram_total
            best_dev = dev

    if best_dev is not None:
        return best_dev
    if slot is not None:
        raise RuntimeError(f"Could not find DRM device for PCI slot {slot} under {drm_root}")
    raise RuntimeError(f"Could not auto-detect an amdgpu DRM device with VRAM sysfs under {drm_root}")


def read_int_file(path: Path) -> Optional[int]:
    try:
        return int(path.read_text().strip())
    except OSError as exc:
        if exc.errno in (errno.EBUSY, errno.EAGAIN, errno.ENODATA):
            return None
        raise


def discover_hwmon(device_dir: Path) -> Dict[str, Path]:
    hwmon_dirs = sorted(device_dir.glob("hwmon/hwmon*"))
    if not hwmon_dirs:
        return {}
    hw = hwmon_dirs[0]
    sensors: Dict[str, Path] = {}
    for label_file in sorted(hw.glob("temp*_label")):
        label = label_file.read_text().strip().lower()
        inp = Path(str(label_file).replace("_label", "_input"))
        if inp.exists():
            sensors[f"temp_{label}"] = inp
    for pfile in ("power1_average", "power1_input"):
        p = hw / pfile
        if p.exists():
            sensors["power_uw"] = p
            break
    return sensors


def sample_gpu(device_dir: Path, sensors: Dict[str, Path]) -> Dict[str, Optional[float]]:
    vram_total = read_int_file(device_dir / "mem_info_vram_total")
    vram_used = read_int_file(device_dir / "mem_info_vram_used")
    gtt_used = read_int_file(device_dir / "mem_info_gtt_used")
    t_edge = read_int_file(sensors["temp_edge"]) if "temp_edge" in sensors else None
    t_junc = read_int_file(sensors["temp_junction"]) if "temp_junction" in sensors else None
    t_mem = read_int_file(sensors["temp_mem"]) if "temp_mem" in sensors else None
    power_uw = read_int_file(sensors["power_uw"]) if "power_uw" in sensors else None
    return {
        "vram_total": vram_total,
        "vram_used": vram_used,
        "gtt_used": gtt_used,
        "edge_c": (t_edge / 1000.0) if t_edge is not None else None,
        "hotspot_c": (t_junc / 1000.0) if t_junc is not None else None,
        "vram_c": (t_mem / 1000.0) if t_mem is not None else None,
        "power_w": (power_uw / 1_000_000.0) if power_uw is not None else None,
    }


def kill_process_group(proc: subprocess.Popen) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5.0)


def run_guarded(
    cmd: list,
    pci_slot: Optional[str] = None,
    drm_root: str = "/sys/class/drm",
    max_hotspot_c: float = 100.0,
    max_vram_c: float = 95.0,
    min_free_vram_mib: float = 512.0,
    max_added_gtt_mib: float = 512.0,
    gtt_idle_tol_mib: float = 1.0,
    poll_interval_s: float = 0.2,
    timeout_s: float = 600.0,
    env: Optional[Dict[str, str]] = None,
    stdout_path: Optional[str] = None,
    stderr_path: Optional[str] = None,
) -> Dict[str, object]:
    device_dir = find_drm_device(pci_slot, drm_root=drm_root)
    sensors = discover_hwmon(device_dir)
    idle_before = sample_gpu(device_dir, sensors)
    if idle_before["vram_total"] is None or idle_before["vram_used"] is None or idle_before["gtt_used"] is None:
        raise RuntimeError("Missing VRAM/GTT sysfs telemetry before launch")

    idle_vram = int(idle_before["vram_used"])
    idle_gtt = int(idle_before["gtt_used"])
    vram_total = int(idle_before["vram_total"])

    if idle_vram > 512 * MIB:
        raise RuntimeError(f"Refusing to launch: GPU is not idle (vram_used={idle_vram / MIB:.1f} MiB)")

    out_f = open(stdout_path, "wb") if stdout_path else None
    err_f = open(stderr_path, "wb") if stderr_path else None
    t0 = time.monotonic()
    last_t = t0
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=out_f if out_f else None,
        stderr=err_f if err_f else None,
        start_new_session=True,
    )

    peak_hotspot = None
    peak_vram_c = None
    peak_edge_c = None
    min_free_vram = vram_total - idle_vram
    peak_added_gtt = 0
    energy_j = 0.0
    power_samples = 0
    power_sum = 0.0
    guard_reason = None
    missing_temp_since = None

    try:
        while True:
            ret = proc.poll()
            now = time.monotonic()
            dt = max(0.0, now - last_t)
            last_t = now
            s = sample_gpu(device_dir, sensors)

            if s["vram_used"] is not None:
                free_v = vram_total - int(s["vram_used"])
                if free_v < min_free_vram:
                    min_free_vram = free_v
                if free_v < min_free_vram_mib * MIB:
                    guard_reason = f"free_vram_below_floor:{free_v / MIB:.1f}MiB<{min_free_vram_mib}MiB"

            if s["gtt_used"] is not None:
                added_gtt = int(s["gtt_used"]) - idle_gtt
                if added_gtt > peak_added_gtt:
                    peak_added_gtt = added_gtt
                if added_gtt > max_added_gtt_mib * MIB:
                    guard_reason = f"added_gtt_above_cap:{added_gtt / MIB:.1f}MiB>{max_added_gtt_mib}MiB"

            if s["hotspot_c"] is not None:
                missing_temp_since = None
                if peak_hotspot is None or s["hotspot_c"] > peak_hotspot:
                    peak_hotspot = s["hotspot_c"]
                if s["hotspot_c"] >= max_hotspot_c:
                    guard_reason = f"hotspot_temp:{s['hotspot_c']:.1f}C>={max_hotspot_c}C"
            elif s["vram_used"] is not None and (int(s["vram_used"]) - idle_vram) > 1024 * MIB:
                if missing_temp_since is None:
                    missing_temp_since = now
                elif now - missing_temp_since > 5.0:
                    guard_reason = "missing_hotspot_telemetry_under_load"

            if s["vram_c"] is not None:
                if peak_vram_c is None or s["vram_c"] > peak_vram_c:
                    peak_vram_c = s["vram_c"]
                if s["vram_c"] >= max_vram_c:
                    guard_reason = f"vram_temp:{s['vram_c']:.1f}C>={max_vram_c}C"

            if s["edge_c"] is not None:
                if peak_edge_c is None or s["edge_c"] > peak_edge_c:
                    peak_edge_c = s["edge_c"]

            if s["power_w"] is not None:
                energy_j += s["power_w"] * dt
                power_sum += s["power_w"]
                power_samples += 1

            if guard_reason is not None:
                kill_process_group(proc)
                break

            if (now - t0) > timeout_s:
                guard_reason = f"timeout:{timeout_s}s"
                kill_process_group(proc)
                break

            if ret is not None:
                break

            time.sleep(poll_interval_s)
    finally:
        if proc.poll() is None:
            kill_process_group(proc)
        if out_f:
            out_f.close()
        if err_f:
            err_f.close()

    wall_s = time.monotonic() - t0

    idle_after = None
    idle_recovered = False
    gtt_tol_bytes = int(gtt_idle_tol_mib * MIB)
    for _ in range(40):
        idle_after = sample_gpu(device_dir, sensors)
        if (
            idle_after["vram_used"] == idle_vram
            and idle_after["gtt_used"] is not None
            and abs(int(idle_after["gtt_used"]) - idle_gtt) <= gtt_tol_bytes
        ):
            idle_recovered = True
            break
        time.sleep(0.25)

    return {
        "device_dir": str(device_dir),
        "exit_code": proc.returncode,
        "guard_tripped": guard_reason,
        "wall_s": round(wall_s, 4),
        "idle_before": {"vram_used": idle_vram, "gtt_used": idle_gtt, "vram_total": vram_total},
        "idle_after": {
            "vram_used": idle_after["vram_used"] if idle_after else None,
            "gtt_used": idle_after["gtt_used"] if idle_after else None,
        },
        "idle_recovered": idle_recovered,
        "peak_hotspot_c": peak_hotspot,
        "peak_vram_c": peak_vram_c,
        "peak_edge_c": peak_edge_c,
        "min_free_vram_mib": round(min_free_vram / MIB, 2),
        "peak_added_gtt_mib": round(peak_added_gtt / MIB, 2),
        "gpu_energy_wh": round(energy_j / 3600.0, 6),
        "avg_power_w": round(power_sum / power_samples, 2) if power_samples else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a command under Linux amdgpu hardware guards.")
    ap.add_argument("--pci-slot", default=None, help="Optional PCI slot (auto-detects largest-VRAM amdgpu if omitted)")
    ap.add_argument("--max-hotspot-c", type=float, default=100.0)
    ap.add_argument("--max-vram-c", type=float, default=95.0)
    ap.add_argument("--min-free-vram-mib", type=float, default=512.0)
    ap.add_argument("--max-added-gtt-mib", type=float, default=512.0)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    ap.add_argument("--stdout", default=None)
    ap.add_argument("--stderr", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Command is required after --")

    res = run_guarded(
        cmd=cmd,
        pci_slot=args.pci_slot,
        max_hotspot_c=args.max_hotspot_c,
        max_vram_c=args.max_vram_c,
        min_free_vram_mib=args.min_free_vram_mib,
        max_added_gtt_mib=args.max_added_gtt_mib,
        timeout_s=args.timeout_s,
        stdout_path=args.stdout,
        stderr_path=args.stderr,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    if res["guard_tripped"] is not None:
        return 2
    return int(res["exit_code"] or 0)


if __name__ == "__main__":
    raise SystemExit(main())
