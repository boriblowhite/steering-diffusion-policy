"""Run directories and metrics files.

Layout::

    results/<experiment>/<method>/beta=<b>/seed=<s>/
        metrics.json   the numbers a figure or table reads
        config.yaml    the exact config that produced them
        meta.json      git commit, command line, timestamp

Every number in the report comes from a ``metrics.json`` that sits next to its config.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def run_dir(root: str | Path, *parts: str, seed: int) -> Path:
    """``run_dir("results", "steer", "am_memoryless", "beta=0.5", seed=0)``."""
    return Path(root).joinpath(*parts, f"seed={seed}")


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def save_run(out_dir: str | Path, metrics: dict[str, Any], config: dict[str, Any]) -> Path:
    """Write metrics, the config and provenance. Returns the metrics path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    meta = {
        "git_commit": _git_commit(),
        "argv": sys.argv,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    path = out / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2))
    return path


def load_runs(parent: str | Path) -> list[dict[str, Any]]:
    """All ``seed=*/metrics.json`` under ``parent``, each with its ``seed`` added."""
    runs = []
    for path in sorted(Path(parent).glob("seed=*/metrics.json")):
        metrics = json.loads(path.read_text())
        metrics["seed"] = int(path.parent.name.split("=")[1])
        runs.append(metrics)
    return runs


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation over seeds (std is 0 for a single seed)."""
    arr = np.asarray(values, dtype=float)
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), std
