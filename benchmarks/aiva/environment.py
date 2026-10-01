"""Environment metadata recorded with every benchmark result."""

from __future__ import annotations

import os
import platform
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def _run(*args: str) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def cpu_model() -> str:
    if sys.platform == "darwin":
        return _run("sysctl", "-n", "machdep.cpu.brand_string")
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def memory_bytes() -> int | None:
    if sys.platform == "darwin":
        value = _run("sysctl", "-n", "hw.memsize")
        return int(value) if value.isdigit() else None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def filesystem(path: str | Path) -> str:
    path = str(Path(path).resolve())
    if sys.platform.startswith("linux"):
        return _run("stat", "-f", "-c", "%T", path)
    best = ("", "")
    for line in _run("mount").splitlines():
        # "/dev/disk3s1 on /Volumes/SSD (apfs, local, journaled)"
        if " on " not in line or "(" not in line:
            continue
        mount_point = line.split(" on ", 1)[1].split(" (", 1)[0]
        if path.startswith(mount_point) and len(mount_point) > len(best[0]):
            best = (mount_point, line.rsplit("(", 1)[1].split(",")[0])
    return f"{best[1]} at {best[0]}" if best[0] else "unknown"


def git_state() -> dict[str, Any]:
    commit = _run("git", "rev-parse", "HEAD")
    dirty = bool(_run("git", "status", "--porcelain"))
    return {"commit": commit, "working_tree_dirty": dirty,
            "note": "uncommitted changes were present; results describe the working tree, not the commit alone" if dirty else ""}


def sqlite_build() -> dict[str, Any]:
    connection = sqlite3.connect(":memory:")
    try:
        options = [row[0] for row in connection.execute("PRAGMA compile_options")]
    finally:
        connection.close()
    return {"version": sqlite3.sqlite_version, "compile_options": options}


def describe(store_path: str | Path | None = None) -> dict[str, Any]:
    try:
        import numpy

        numpy_version = numpy.__version__
    except ImportError:
        numpy_version = None
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "git": git_state(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": memory_bytes(),
        "python": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "sqlite": sqlite_build(),
        "numpy": numpy_version,
        "filesystem": filesystem(store_path) if store_path else None,
        "reference_environment": "plan §14.2: 2 vCPU, 4 GiB RAM, local SSD, no GPU",
        "matches_reference_environment": False,
    }
