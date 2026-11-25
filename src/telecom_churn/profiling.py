"""Process measurements with explicit units and reproducibility context."""

import hashlib
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def process_peak_rss_bytes() -> int | None:
    """Return the process lifetime RSS high-water mark, never a stage delta."""
    if sys.platform not in {"darwin", "linux"}:
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def execution_environment() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=normal"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
    except OSError, subprocess.CalledProcessError:
        revision, dirty = None, None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "git_revision": revision,
        "git_dirty": dirty,
        "source_sha256": {
            str(path.relative_to(Path(__file__).parent)): sha256_file(path)
            for path in sorted(Path(__file__).parent.rglob("*.py"))
        },
        "configuration_sha256": {
            name: sha256_file(root / name)
            for name in ("pyproject.toml", "uv.lock")
            if (root / name).is_file()
        },
        "thread_environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


class RunProfile:
    def __init__(self):
        self.started_at = datetime.now(UTC).isoformat()
        self.wall_start = time.perf_counter()
        self.cpu_start = time.process_time()

    def snapshot(self, rows: int | None = None) -> dict:
        elapsed = time.perf_counter() - self.wall_start
        return {
            "started_at": self.started_at,
            "elapsed_seconds": elapsed,
            "cpu_seconds": time.process_time() - self.cpu_start,
            "rows": rows,
            "rows_per_second": rows / elapsed if rows is not None and elapsed > 0 else None,
            "process_peak_rss_bytes": process_peak_rss_bytes(),
            "memory_scope": "process_lifetime_high_water_mark",
        }
