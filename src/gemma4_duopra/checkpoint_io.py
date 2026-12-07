"""Crash-safe atomic file copy and Drive checkpoint backup utilities."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Sequence


def atomic_copy_fsync(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        with src.open("rb") as f_in, tmp.open("wb") as f_out:
            while True:
                chunk = f_in.read(1024 * 1024)
                if not chunk:
                    break
                f_out.write(chunk)
            f_out.flush()
            os.fsync(f_out.fileno())
        os.replace(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
        raise


def sync_backup_to_drive(
    out_dir: Path,
    drive_backup_dir: str,
    subpaths: Sequence[str],
) -> int:
    if not str(drive_backup_dir or "").strip():
        return 0
    drv = Path(drive_backup_dir).resolve()
    out_resolved = Path(out_dir).resolve()
    if drv == out_resolved:
        return 0
    synced = 0
    for sub in subpaths:
        sub_norm = str(sub).strip()
        if not sub_norm:
            continue
        if sub_norm == ".":
            if out_resolved.is_dir():
                for child in sorted(out_resolved.rglob("*")):
                    if not child.is_file() or ".tmp." in child.name:
                        continue
                    if drv in child.parents:
                        continue
                    rel = child.relative_to(out_resolved)
                    atomic_copy_fsync(child, drv / rel)
                    synced += 1
            continue
        src = out_resolved / sub_norm
        if src.is_file():
            if ".tmp." in src.name:
                continue
            atomic_copy_fsync(src, drv / sub_norm)
            synced += 1
        elif src.is_dir():
            for child in sorted(src.rglob("*")):
                if not child.is_file() or ".tmp." in child.name:
                    continue
                if drv in child.parents:
                    continue
                rel = child.relative_to(src)
                atomic_copy_fsync(child, drv / sub_norm / rel)
                synced += 1
    if synced > 0 and hasattr(os, "sync"):
        os.sync()
    return synced
