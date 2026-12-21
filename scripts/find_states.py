"""Choose the initial states at which the mode ratio is measured.

Scans random initial states (the simulator's own reset distribution, seeds disjoint from the
test seeds), samples action chunks from the base policy at each, and keeps the states where
the chunks split most evenly and most cleanly into a left and a right group. The choice uses
only the base policy; no steering result enters it.

    python scripts/find_states.py --config configs/eval_checkpoint.yaml
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from _cli import base_parser

from steerdp import envs, policy
from steerdp.config import load_config
from steerdp.modes import classify_offsets, lateral_offset
from steerdp.seed import seed_everything


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--num-candidates", type=int, default=400)
    parser.add_argument("--chunks", type=int, default=256)
    parser.add_argument("--keep", type=int, default=4)
    parser.add_argument("--start-seed", type=int, default=200000)
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    dev, thr = cfg["device"], cfg["modes"]["threshold"]

    model = policy.load_policy(cfg["policy"]["checkpoint"], dev)
    schedule = policy.schedule_for(model, cfg["sampler"]["num_steps"], cfg["sampler"]["eta"])
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    cands = []
    for i in range(args.num_candidates):
        rs = np.random.RandomState(seed=args.start_seed + i)  # same draw as PushTEnv.reset
        state = np.array([rs.randint(50, 450), rs.randint(50, 450), rs.randint(100, 400),
                          rs.randint(100, 400), rs.randn() * 2 * np.pi - np.pi], dtype=float)
        cands.append((args.start_seed + i, state, envs.initial_observation(state)))

    obs = torch.from_numpy(np.stack([c[2] for c in cands])).to(dev)
    rep = obs.repeat_interleave(args.chunks, dim=0)
    chunks = policy.sample_actions(model, rep, schedule, generator=gen)
    m = lateral_offset(chunks[:, 1:], rep[:, -1]).view(len(cands), args.chunks).cpu().numpy()

    rows = []
    for (seed, state, o), mi in zip(cands, m):
        lab = classify_offsets(mi, thr)
        left, right = float(np.mean(lab == "left")), float(np.mean(lab == "right"))
        none = 1.0 - left - right
        gap = float(np.median(mi[lab == "left"]) - np.median(mi[lab == "right"])) \
            if left > 0 and right > 0 else 0.0
        rows.append({"env_seed": seed, "state": state.tolist(), "obs": o.tolist(),
                     "left": left, "right": right, "none": none, "gap_px": gap,
                     "score": min(left, right) - none})
    rows.sort(key=lambda r: -r["score"])
    keep = rows[: args.keep]
    out = Path(cfg["modes"]["states"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "criterion": "max over candidates of min(left, right) - none",
        "num_candidates": args.num_candidates, "chunks_per_state": args.chunks,
        "threshold_px": thr, "sampler": cfg["sampler"], "states": keep,
        "all_candidates": [{k: r[k] for k in ("env_seed", "left", "right", "none", "gap_px")}
                           for r in rows],
    }, indent=1))
    for r in keep:
        print({k: (round(v, 3) if isinstance(v, float) else v)
               for k, v in r.items() if k != "obs"})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
