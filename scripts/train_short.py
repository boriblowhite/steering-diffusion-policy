"""Table 1, last row: train for 1/10 of the public run's epochs with the official code.

Launches ``third_party/diffusion_policy/train.py`` unchanged, with the config released next to
the checkpoint, and stops it once the rollout evaluation of ``train.stop_after_epoch`` has
been logged. The official code evaluates every 50 epochs on the benchmark's 50 test episodes
(``test/mean_score``); those numbers are what this script stores, next to the public logs'
values at the same epochs.

    python scripts/train_short.py --config configs/train_short.yaml --seed 42
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from _cli import base_parser

from steerdp.config import load_config
from steerdp.results import run_dir, save_run


def read_scores(path: Path) -> dict[int, float]:
    """epoch -> test/mean_score from a logs.json.txt of the official workspace."""
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "test/mean_score" in row:
            out[int(row["epoch"])] = float(row["test/mean_score"])
    return out


def summarize(scores: dict[int, float], until: int) -> dict[str, float]:
    kept = [v for e, v in sorted(scores.items()) if e <= until]
    return {"final": kept[-1], "max": max(kept), "last5_mean": float(np.mean(kept[-5:]))}


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    tr = cfg["train"]
    root = Path.cwd()
    out = (root / tr["out_dir"] / f"seed_{args.seed}").resolve()  # no "=": hydra override syntax
    log = out / "logs.json.txt"
    stop = int(tr["stop_after_epoch"])

    if max(read_scores(log), default=-1) < stop:
        cmd = [sys.executable, "train.py",
               f"--config-dir={(root / tr['config_dir']).resolve()}",
               f"--config-name={tr['config_name']}",
               f"hydra.run.dir={out}", f"training.seed={args.seed}",
               "training.device=cuda:0", "logging.mode=offline",
               f"task.dataset.zarr_path={(root / tr['dataset']).resolve()}"]
        env = {**os.environ, "WANDB_MODE": "offline", "HYDRA_FULL_ERROR": "1"}
        proc = subprocess.Popen(cmd, cwd=root / tr["official_repo"], env=env)
        try:
            while proc.poll() is None and max(read_scores(log), default=-1) < stop:
                time.sleep(20)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()

    ours = read_scores(log)
    if max(ours, default=-1) < stop:
        raise RuntimeError(f"training ended before epoch {stop}; see {out}")
    public = [read_scores(root / p) for p in cfg["public_logs"]]
    metrics = {
        "score": summarize(ours, stop)["final"],
        **{f"score_{k}": v for k, v in summarize(ours, stop).items()},
        "curve": {str(e): v for e, v in sorted(ours.items()) if e <= stop},
        "public_curves": [{str(e): v for e, v in sorted(p.items()) if e <= stop}
                          for p in public],
        **{f"public_{k}": [summarize(p, stop)[k] for p in public]
           for k in ("final", "max", "last5_mean")},
        "public_full_run_max": [max(p.values()) for p in public],
        "public_full_run_last10_mean": [float(np.mean([v for _, v in sorted(p.items())][-10:]))
                                        for p in public],
        "stop_after_epoch": stop,
    }
    path = save_run(run_dir(args.results, "reproduce", "train_short", seed=args.seed),
                    metrics, cfg)
    print({k: v for k, v in metrics.items() if "curve" not in k}, f"\n-> {path}")


if __name__ == "__main__":
    main()
