"""Table 1, cross-check: the official ``eval.py`` on the public checkpoint, unchanged.

The official script does not seed the sampling noise, so this wrapper only sets the torch
seed and then calls it. ``test/mean_score`` is the number the authors log and report.

    python scripts/eval_official.py --config configs/eval_checkpoint.yaml --seed 0
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from _cli import base_parser

from steerdp.config import load_config
from steerdp.results import run_dir, save_run
from steerdp.seed import seed_everything


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    repo = Path("third_party/diffusion_policy").resolve()
    sys.path.insert(0, str(repo))
    import eval as official_eval  # third_party/diffusion_policy/eval.py

    work = Path("outputs/eval_official") / f"seed_{args.seed}"
    shutil.rmtree(work, ignore_errors=True)
    official_eval.main.callback(cfg["policy"]["checkpoint"], str(work), cfg["device"] + ":0")
    log = json.loads((work / "eval_log.json").read_text())
    test = [v for k, v in log.items() if k.startswith("test/sim_max_reward_")]
    metrics = {"score": log["test/mean_score"], "train_score": log["train/mean_score"],
               "success_rate": sum(v >= 1.0 for v in test) / len(test),
               "num_episodes": len(test)}
    path = save_run(run_dir(args.results, "reproduce", "eval_official", seed=args.seed),
                    metrics, cfg)
    print(f"{metrics}\n-> {path}")


if __name__ == "__main__":
    main()
