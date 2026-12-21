"""One steering run: one method, one beta, one seed (Figs. 2 and 3).

Writes ``results/steer/<method>/beta=<b>/seed=<s>/metrics.json`` with the keys

    left_fraction             measured share of the left mode after steering
    predicted_left_fraction   what p* predicts (theory.predicted_mode_weights), from samples
                              of the base sampler the method starts from
    base_left_fraction        the same share before steering
    abs_error                 |measured - predicted|, averaged over the evaluation states
    mean_reward, predicted_mean_reward
    score, coverage, success_rate    closed-loop task performance on the 50 test episodes

all mode quantities being averages over the evaluation states; ``per_state`` has each one.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from _cli import base_parser

from steerdp import envs, policy, theory
from steerdp.config import load_config
from steerdp.modes import MODES, classify_offsets, lateral_offset
from steerdp.results import run_dir, save_run
from steerdp.reward import make_reward
from steerdp.seed import seed_everything
from steerdp.steering import LABELS, get_methods


def load_obs_pool(cfg: dict, state_obs: torch.Tensor) -> torch.Tensor:
    """Observations for fine-tuning: the evaluation states and states the base policy visits."""
    files = sorted(Path(cfg["obs_pool"]).glob("seed=*/rollouts.npz"))
    if not files:
        return state_obs
    visited = torch.from_numpy(np.concatenate([np.load(f)["obs"] for f in files])).float()
    visited = visited.to(state_obs.device)
    frac = float(cfg["adjoint_matching"]["eval_state_fraction"])
    reps = max(1, round(frac / (1 - frac) * len(visited) / len(state_obs)))
    return torch.cat([visited, state_obs.repeat(reps, 1, 1)])


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--method", required=True, choices=sorted(LABELS))
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--experiment", default="steer", help="run group under results/")
    parser.add_argument("--no-rollouts", action="store_true")
    parser.add_argument("--reeval", action="store_true",
                        help="load model.pt of the finished run and only recompute the "
                             "sample-based metrics (merged into its metrics.json)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    cfg["method"], cfg["beta"], cfg["seed"] = args.method, args.beta, args.seed
    seed_everything(args.seed)
    dev, ev = cfg["device"], cfg["eval"]
    thr = ev["threshold"]

    model = policy.load_policy(cfg["policy"]["checkpoint"], dev)
    reward_fn = make_reward(cfg["reward"])
    states = json.loads(Path(cfg["states"]).read_text())["states"]
    state_obs = torch.tensor([s["obs"] for s in states], device=dev)

    out_dir = run_dir(args.results, args.experiment, args.method, f"beta={args.beta:g}",
                      seed=args.seed)
    run_cfg = cfg
    if args.reeval:
        run_cfg = json.loads(json.dumps(cfg))
        run_cfg["adjoint_matching"].update(load=str(out_dir / "model.pt"), iterations=0)
    t0 = time.time()
    steered = get_methods()[args.method](
        model, reward_fn, args.beta, run_cfg, load_obs_pool(cfg, state_obs))
    train_seconds = time.time() - t0
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    per_state = []
    for s, obs0 in zip(states, state_obs):
        def stats(chunks, n):
            last = obs0[-1][None].expand(n, -1)
            m = lateral_offset(chunks[:, 1:], last).cpu().numpy()
            return m, reward_fn(chunks, last).cpu().numpy(), classify_offsets(m, thr)

        nb, ns = ev["num_base_samples"], ev["num_samples"]
        with torch.no_grad():
            base = policy.sample_actions(model, obs0[None].repeat(nb, 1, 1), steered.schedule,
                                         generator=gen)
        _, r_b, lab_b = stats(base, nb)
        pred = theory.predict_from_samples(r_b, lab_b, args.beta, MODES)
        row = {"env_seed": s["env_seed"]}
        if steered.sample_with_cost is not None:
            nk = ev.get("num_kl_samples", ns)
            out, cost = steered.sample_with_cost(obs0[None].repeat(nk, 1, 1), generator=gen)
            _, r_k, _ = stats(out, nk)
            row["control_energy"] = float(cost.mean())
            row["path_kl"] = float(cost.mean() - r_k.mean() / args.beta
                                   + theory.log_partition(r_b, args.beta))
            out = out[:ns]
        else:
            out = steered.sample(obs0[None].repeat(ns, 1, 1), generator=gen)
        m_s, r_s, lab_s = stats(out, ns)
        for k in MODES:
            row[f"{k}_fraction"] = float(np.mean(lab_s == k))
            row[f"predicted_{k}_fraction"] = pred[k]
            row[f"base_{k}_fraction"] = float(np.mean(lab_b == k))
        row["abs_error"] = abs(row["left_fraction"] - row["predicted_left_fraction"])
        row["mean_reward"] = float(r_s.mean())
        row["predicted_mean_reward"] = theory.tilted_mean(r_b, r_b, args.beta)
        row["base_mean_reward"] = float(r_b.mean())
        row["prediction_ess"] = theory.effective_sample_size(r_b, args.beta)
        row["offsets_px"] = np.round(m_s[:500], 1).tolist()
        per_state.append(row)

    metrics = {k: float(np.mean([p[k] for p in per_state]))
               for k in per_state[0] if k not in ("env_seed", "offsets_px")}
    metrics["train_seconds"] = train_seconds
    if args.reeval:
        old = json.loads((out_dir / "metrics.json").read_text())
        old.update({k: v for k, v in metrics.items() if k != "train_seconds"})
        old["per_state"] = per_state
        (out_dir / "metrics.json").write_text(json.dumps(old, indent=2))
        print({k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in old.items() if k != "per_state"})
        return

    if not args.no_rollouts:
        def act(obs: np.ndarray) -> np.ndarray:
            return steered.sample(torch.from_numpy(obs).to(dev), generator=gen).cpu().numpy()

        rolls = envs.rollouts(act, envs.test_envs(ev["num_episodes"], max_steps=ev["max_steps"]),
                              max_steps=ev["max_steps"], record=False)
        metrics.update(envs.summarize(rolls))
    metrics["per_state"] = per_state

    path = save_run(out_dir, metrics, cfg)
    if steered.log:
        (out_dir / "train_log.json").write_text(json.dumps(steered.log))
    if steered.state_dict is not None:
        torch.save(steered.state_dict, out_dir / "model.pt")
    print({k: (round(v, 4) if isinstance(v, float) else v)
           for k, v in metrics.items() if k != "per_state"}, f"\n-> {path}")


if __name__ == "__main__":
    main()
