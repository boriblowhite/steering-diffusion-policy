"""Table 1: score, coverage and success rate of the public checkpoint on Push-T.

    python scripts/eval_checkpoint.py --config configs/eval_checkpoint.yaml --seed 0
    python scripts/eval_checkpoint.py --config configs/eval_checkpoint.yaml --seed 0 \
        --name eval_n20 sampler.num_steps=20          # the extension's sampler

The seed is the seed of the sampling noise; the 50 test initial states are the benchmark's.
"""

from __future__ import annotations

import numpy as np
import torch
from _cli import base_parser

from steerdp import envs, policy
from steerdp.config import load_config
from steerdp.results import run_dir, save_run
from steerdp.seed import seed_everything


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--name", default="eval", help="run group under results/reproduce/")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)

    model = policy.load_policy(cfg["policy"]["checkpoint"], cfg["device"])
    schedule = policy.schedule_for(model, cfg["sampler"]["num_steps"], cfg["sampler"]["eta"])
    gen = torch.Generator(device=cfg["device"]).manual_seed(args.seed)

    def act(obs: np.ndarray) -> np.ndarray:
        o = torch.from_numpy(obs).to(cfg["device"])
        return policy.sample_actions(model, o, schedule, generator=gen).cpu().numpy()

    rolls = envs.rollouts(act, envs.test_envs(cfg["eval"]["num_episodes"],
                                              max_steps=cfg["eval"]["max_steps"]),
                          max_steps=cfg["eval"]["max_steps"])
    metrics = envs.summarize(rolls)
    out = run_dir(args.results, "reproduce", args.name, seed=args.seed)
    path = save_run(out, metrics, cfg)
    np.savez_compressed(
        out / "rollouts.npz",
        obs=np.concatenate([r.obs for r in rolls]),
        episode=np.concatenate([np.full(len(r.obs), i) for i, r in enumerate(rolls)]),
        score=np.array([r.score for r in rolls]),
        coverage=np.array([r.coverage for r in rolls]),
    )
    print(f"{metrics}\n-> {path}")


if __name__ == "__main__":
    main()
