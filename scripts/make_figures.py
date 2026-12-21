"""Rebuild a figure or table of the report from the stored metrics (no GPU needed).

    python scripts/make_figures.py --table 1      reproduction
    python scripts/make_figures.py --table 2      every steering run
    python scripts/make_figures.py --fig 1        mode fractions of the base policy
    python scripts/make_figures.py --fig 2        left-mode fraction vs beta, with the prediction
    python scripts/make_figures.py --fig 3        task score vs beta
    python scripts/make_figures.py --fig 4        memoryless ablation: error vs sampler memory
    python scripts/make_figures.py --fig 5        convergence of adjoint matching
    python scripts/make_figures.py --fig 7        distribution of m per method (L22 slide 15 style)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from steerdp import plotting
from steerdp.results import load_runs, mean_std


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fig", type=int, choices=[1, 2, 3, 4, 5, 7])
    group.add_argument("--table", type=int, choices=[1, 2, 7])
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()

    if args.table == 1:
        print(plotting.table_reproduction(args.results))
        return
    if args.table == 2:
        print(plotting.table_steering(args.results))
        return
    if args.table == 7:
        print(plotting.table_distributions(args.results))
        return
    if args.fig == 7:
        paths = plotting.fig_distributions(args.results, args.out)
    elif args.fig == 1:
        paths = plotting.fig_mode_fractions(args.results, args.out)
    elif args.fig == 2:
        paths = plotting.fig_over_beta(
            args.results, args.out, key="left_fraction", ylabel="left-mode fraction",
            name="fig2_left_fraction_vs_beta", theory_key="predicted_left_fraction",
            base_key="base_left_fraction",
        )
        paths += plotting.fig_over_beta(
            args.results, args.out, key="abs_error",
            ylabel=r"$|$measured $-$ predicted$|$ left fraction",
            name="fig2b_error_vs_beta",
        )
        paths += plotting.fig_over_beta(
            args.results, args.out, key="mean_reward", ylabel="mean reward",
            name="fig2c_reward_vs_beta", theory_key="predicted_mean_reward",
        )
    elif args.fig == 3:
        base = load_runs(Path(args.results) / "reproduce" / "eval_n20")
        paths = plotting.fig_over_beta(
            args.results, args.out, key="score", ylabel="task score (target coverage)",
            name="fig3_coverage_vs_beta",
            base_value=mean_std([r["score"] for r in base]) if base else None,
        )
    elif args.fig == 4:
        paths = plotting.fig_memory_ablation(args.results, args.out)
    else:
        paths = plotting.fig_convergence(args.results, args.out)
    print("\n".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
