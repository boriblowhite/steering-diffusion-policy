"""How much of the mode is already decided by the initial noise? (memoryless ablation)

For each sampler (eta) and each evaluation state: draw ``--inits`` initial noises, run the
sampler ``--repeats`` times from each with independent step noise, and report

    memory = Var( P(left | initial noise) ) / Var( left )      in [0, 1]

0 means the side is independent of the initial noise (memoryless with respect to the mode),
1 means the initial noise determines it (eta = 0, a deterministic sampler).

    python scripts/memory_diagnostic.py --config configs/steer.yaml --seed 0
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from _cli import base_parser

from steerdp import policy
from steerdp.config import load_config
from steerdp.modes import lateral_offset
from steerdp.results import run_dir, save_run
from steerdp.seed import seed_everything


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--inits", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--etas", type=float, nargs="+", default=[0.0, 0.1, 0.3, 0.5, 0.7, 1.0])
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    dev = cfg["device"]
    model = policy.load_policy(cfg["policy"]["checkpoint"], dev)
    eps_fn = policy.eps_fn_of(model.model)
    states = json.loads(Path(cfg["states"]).read_text())["states"]
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    metrics = {"etas": args.etas, "memory": [], "left_fraction": [], "per_state": []}
    for eta in args.etas:
        sch = policy.schedule_for(model, cfg["sampler"]["num_steps"], eta)
        mems, lefts = [], []
        for s in states:
            obs = torch.tensor(s["obs"], device=dev)[None].repeat(args.inits * args.repeats, 1, 1)
            cond, mask = policy.make_condition(model, obs)
            x0 = torch.randn(args.inits, *cond.shape[1:], device=dev, generator=gen)
            noise = x0.repeat_interleave(args.repeats, dim=0)
            with torch.no_grad():
                x = policy.sample(sch, eps_fn, cond, mask, noise=noise, generator=gen)
                m = lateral_offset(policy.actions_from_sample(model, x)[:, 1:], obs[:, -1])
            left = (m > 0).float().view(args.inits, args.repeats)
            p = left.mean(1)
            total = float(left.mean() * (1 - left.mean()))
            # unbiased between-init variance: subtract the binomial noise of the per-init mean
            between = float(p.var(unbiased=True) - (p * (1 - p)).mean() / (args.repeats - 1))
            mems.append(max(between, 0.0) / total if total > 0 else 0.0)
            lefts.append(float(left.mean()))
        metrics["memory"].append(float(np.mean(mems)))
        metrics["left_fraction"].append(float(np.mean(lefts)))
        metrics["per_state"].append({"eta": eta, "memory": mems, "left_fraction": lefts})
        print(f"eta={eta:g}  memory={np.mean(mems):.3f}  left={np.mean(lefts):.3f}")
    path = save_run(run_dir(args.results, "steer_diag", "memory", seed=args.seed), metrics, cfg)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
