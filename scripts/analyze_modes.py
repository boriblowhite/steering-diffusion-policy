"""Fig. 1: how often the base policy goes left, right, or does not commit.

At each evaluation state (scripts/find_states.py) two things are measured:

  chunk level    the side of 2000 action chunks sampled at the initial observation
  rollout level  the side on which the end-effector actually travelled during the first
                 ``modes.horizon`` executed steps of closed-loop rollouts from that state,
                 and whether the rollout kept the side of its first chunk ("committed")
"""

from __future__ import annotations

import json

import numpy as np
import torch
from _cli import base_parser

from steerdp import envs, policy
from steerdp.config import load_config
from steerdp.modes import MODES, classify_offsets, lateral_offset
from steerdp.results import run_dir, save_run
from steerdp.seed import seed_everything


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(args.seed)
    dev, mc = cfg["device"], cfg["modes"]
    thr = mc["threshold"]

    model = policy.load_policy(cfg["policy"]["checkpoint"], dev)
    schedule = policy.schedule_for(model, cfg["sampler"]["num_steps"], cfg["sampler"]["eta"])
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    states = json.loads(open(mc["states"]).read())["states"]

    def act(obs: np.ndarray) -> np.ndarray:
        o = torch.from_numpy(obs).to(dev)
        return policy.sample_actions(model, o, schedule, generator=gen).cpu().numpy()

    per_state = []
    for s in states:
        obs0 = torch.tensor(s["obs"], device=dev)
        rep = obs0[None].repeat(mc["num_chunks"], 1, 1)
        chunks = policy.sample_actions(model, rep, schedule, generator=gen)
        m_chunk = lateral_offset(chunks[:, 1:], rep[:, -1]).cpu().numpy()
        lab_chunk = classify_offsets(m_chunk, thr)

        env_list = [envs.make_env(reset_to_state=np.array(s["state"]),
                                  max_steps=cfg["eval"]["max_steps"])
                    for _ in range(mc["num_rollouts"])]
        rolls = envs.rollouts(act, env_list, max_steps=cfg["eval"]["max_steps"])
        o_last = np.array(s["obs"], dtype=np.float32)[-1]
        m_roll = np.array([lateral_offset(r.agent_xy[1 : 1 + mc["horizon"]], o_last)
                           for r in rolls])
        lab_roll = classify_offsets(m_roll, thr)
        first = classify_offsets(
            np.array([lateral_offset(r.chunks[0][1:], o_last) for r in rolls]), thr)
        committed = float(np.mean((lab_roll == first) & (lab_roll != "none")))
        per_state.append({
            "env_seed": s["env_seed"],
            **{f"chunk_{k}": float(np.mean(lab_chunk == k)) for k in MODES},
            **{f"rollout_{k}": float(np.mean(lab_roll == k)) for k in MODES},
            "committed": committed,
            "rollout_score": float(np.mean([r.score for r in rolls])),
            "chunk_offsets_px": np.round(m_chunk[:500], 1).tolist(),
            "rollout_offsets_px": np.round(m_roll, 1).tolist(),
        })

    def avg(key):
        return float(np.mean([p[key] for p in per_state]))

    metrics = {
        "left": avg("rollout_left"), "right": avg("rollout_right"), "none": avg("rollout_none"),
        "chunk_left": avg("chunk_left"), "chunk_right": avg("chunk_right"),
        "chunk_none": avg("chunk_none"), "committed": avg("committed"),
        "num_states": len(per_state), "num_rollouts": mc["num_rollouts"] * len(per_state),
        "per_state": per_state,
    }
    path = save_run(run_dir(args.results, "reproduce", "modes", seed=args.seed), metrics, cfg)
    print({k: v for k, v in metrics.items() if k != "per_state"}, f"\n-> {path}")


if __name__ == "__main__":
    main()
