"""Base samples grouped by initial noise, for the initial-value-bias prediction (L22, Thm 3.3).

For each sampler (eta) and each evaluation state: draw ``--inits`` initial noises and run the
base sampler ``--repeats`` times from each with independent step noise. The lateral offsets
m (pixels) are stored as an array (inits, repeats) per state, so that the analysis in
``scripts/start_bias_analysis.py`` can compute, without a GPU:

  * the target p*            (all samples reweighted by e^{r/beta}),
  * the biased optimum       (each init's samples reweighted separately; the start untilted),
  * the start-end correlation used by the Gaussian formula of L22, Example 3.4.

    python scripts/start_bias.py --config configs/steer.yaml --seed 0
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
from steerdp.results import run_dir
from steerdp.seed import seed_everything


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--inits", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--etas", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.3, 0.1])
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    dev = cfg["device"]
    model = policy.load_policy(cfg["policy"]["checkpoint"], dev)
    eps_fn = policy.eps_fn_of(model.model)
    states = json.loads(Path(cfg["states"]).read_text())["states"]
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    per_batch = max(args.batch // args.repeats, 1)

    out = {}
    for eta in args.etas:
        sch = policy.schedule_for(model, cfg["sampler"]["num_steps"], eta)
        for s in states:
            obs1 = torch.tensor(s["obs"], device=dev)[None]
            rows = []
            for start in range(0, args.inits, per_batch):
                k = min(per_batch, args.inits - start)
                obs = obs1.repeat(k * args.repeats, 1, 1)
                cond, mask = policy.make_condition(model, obs)
                x_init = torch.randn(k, *cond.shape[1:], device=dev, generator=gen)
                with torch.no_grad():
                    x = policy.sample(sch, eps_fn, cond, mask,
                                      noise=x_init.repeat_interleave(args.repeats, dim=0),
                                      generator=gen)
                    m = lateral_offset(policy.actions_from_sample(model, x)[:, 1:], obs[:, -1])
                rows.append(m.view(k, args.repeats).cpu().numpy())
            m_all = np.concatenate(rows).astype(np.float32)
            out[f"eta={eta:g}/state={s['env_seed']}"] = m_all
            print(f"eta={eta:g} state={s['env_seed']}  mean m={m_all.mean():.1f}  "
                  f"left={np.mean(m_all > 10):.3f}", flush=True)

    d = run_dir(args.results, "start_bias", seed=args.seed)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "offsets.npz", **out)
    (d / "meta.json").write_text(json.dumps(
        {"inits": args.inits, "repeats": args.repeats, "etas": args.etas,
         "num_steps": cfg["sampler"]["num_steps"], "seed": args.seed}, indent=1))
    print(f"-> {d / 'offsets.npz'}")


if __name__ == "__main__":
    main()
