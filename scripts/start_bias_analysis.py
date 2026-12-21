"""Predicted effect of a base sampler that remembers its start (Lecture 22, Thm 3.3, Ex. 3.4).

Reads the grouped base samples of ``scripts/start_bias.py`` and, for each sampler (eta),
reward and beta, compares three numbers for the left-mode share, averaged over the states:

  p*            the target: all base samples reweighted by e^{r/beta}
  untilted      the optimum of fine-tuning from this sampler: each initial noise's samples
                reweighted separately (theory.start_untilted_mean); the exact, non-Gaussian
                version of Example 3.4
  Gaussian      base + (1 - rho^2) (p* - base), rho^2 = share of Var(m) fixed by the initial
                noise (theory.start_memory): Example 3.4's formula applied to the mode share

with what adjoint matching measured (results/steer*, results/ablation_eta).

    python scripts/start_bias_analysis.py            # prints a markdown table, writes json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from steerdp import theory
from steerdp.results import load_runs, mean_std

REWARDS = {
    "linear": (lambda m: m / 75.0, "steer"),
    "quadratic": (lambda m: -(((m - 75.0) / 100.0) ** 2), "steer_quad"),
}


def measured(res: Path, experiment: str, eta: float, beta: str):
    """Left share of adjoint matching from the sampler with noise factor eta, if it was run."""
    if eta == 1.0:
        d = res / experiment / "am_memoryless" / f"beta={beta}"
    elif eta == 0.3:
        d = res / experiment / "am_non_memoryless" / f"beta={beta}"
    elif experiment == "steer":
        d = res / "ablation_eta" / f"eta={eta:g}" / "am_non_memoryless" / f"beta={beta}"
    else:
        return None
    runs = load_runs(d)
    return mean_std([r["left_fraction"] for r in runs]) + (len(runs),) if runs else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    res = Path(args.results)
    d = res / "start_bias" / f"seed={args.seed}"
    data = np.load(d / "offsets.npz")
    etas = sorted({float(k.split("/")[0].split("=")[1]) for k in data.files}, reverse=True)
    states = sorted({k.split("/")[1] for k in data.files})

    rows = []
    for reward, (rfn, experiment) in REWARDS.items():
        for eta in etas:
            for beta in ["4", "2", "1", "0.5"]:
                b = float(beta)
                acc = {k: [] for k in ("base", "pstar", "untilted", "gauss", "rho2")}
                for s in states:
                    m = data[f"eta={eta:g}/{s}"].astype(float)
                    left = (m > 10).astype(float)
                    r = rfn(m)
                    base = left.mean()
                    pstar = theory.tilted_mean(left.ravel(), r.ravel(), b)
                    rho2 = theory.start_memory(m)
                    acc["base"].append(base)
                    acc["pstar"].append(pstar)
                    acc["untilted"].append(theory.start_untilted_mean(left, r, b))
                    acc["gauss"].append(base + (1 - rho2) * (pstar - base))
                    acc["rho2"].append(rho2)
                row = {"reward": reward, "eta": eta, "beta": b,
                       **{k: float(np.mean(v)) for k, v in acc.items()}}
                meas = measured(res, experiment, eta, beta)
                if meas is not None:
                    row["measured"], row["measured_std"], row["seeds"] = meas
                rows.append(row)

    (d / "predictions.json").write_text(json.dumps(rows, indent=1))
    print("| Reward | η | β | ρ² (start memory of m) | Base | p* | Untilted optimum (Thm 3.3) "
          "| Gaussian 1−ρ² (Ex. 3.4) | AM measured | Seeds |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "measured" not in r and not (r["beta"] == 1.0):
            continue
        meas = (f"{r['measured']:.3f} ± {r['measured_std']:.3f}" if "measured" in r else "")
        print(f"| {r['reward']} | {r['eta']:g} | {r['beta']:g} | {r['rho2']:.3f} | "
              f"{r['base']:.3f} | {r['pstar']:.3f} | {r['untilted']:.3f} | {r['gauss']:.3f} | "
              f"{meas} | {r.get('seeds', '')} |")
    print(f"-> {d / 'predictions.json'}")


if __name__ == "__main__":
    main()
