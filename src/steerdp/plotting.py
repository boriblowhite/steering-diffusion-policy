"""Figures and tables, built only from ``results/**/metrics.json``.

Nothing here runs a model: delete ``figures/`` and it comes back from the stored metrics.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .results import load_runs, mean_std  # noqa: E402
from .steering import LABELS  # noqa: E402

# Okabe-Ito: distinguishable under the common forms of colour blindness.
COLORS = {
    "am_memoryless": "#0072B2",
    "am_non_memoryless": "#E69F00",
    "guidance": "#009E73",
    "best_of_n": "#CC79A7",
    "smc": "#D55E00",
    "theory": "#000000",
    "base": "#555555",
    "left": "#0072B2",
    "right": "#D55E00",
    "none": "#999999",
}
MARKERS = {"am_memoryless": "o", "am_non_memoryless": "s", "guidance": "^", "best_of_n": "D",
           "smc": "v"}


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (3.4, 2.5),  # one NeurIPS column
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
            "lines.linewidth": 1.4,
            "lines.markersize": 4,
            "errorbar.capsize": 2,
        }
    )


def save(fig, out_dir: str | Path, name: str) -> list[Path]:
    """PDF for the report, PNG for the README."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=300)
    plt.close(fig)
    return paths


def _beta_dirs(method_dir: Path) -> list[tuple[float, Path]]:
    pairs = [(float(d.name.split("=")[1]), d) for d in method_dir.glob("beta=*") if d.is_dir()]
    return sorted(pairs)


def _series(method_dir: Path, key: str) -> tuple[list[float], list[float], list[float]]:
    """beta, mean and std of ``key`` over seeds for one method."""
    betas, means, stds = [], [], []
    for beta, d in _beta_dirs(method_dir):
        values = [run[key] for run in load_runs(d) if key in run]
        if values:
            mean, std = mean_std(values)
            betas.append(beta)
            means.append(mean)
            stds.append(std)
    return betas, means, stds


def fig_mode_fractions(results: str | Path, out_dir: str | Path) -> list[Path]:
    """Fig. 1: left / right / none shares of the base policy at each evaluation state.

    Left panel: action chunks sampled at the initial observation. Right panel: the side the
    end-effector actually took in closed-loop rollouts. Mean ± std over seeds.
    """
    runs = load_runs(Path(results) / "reproduce" / "modes")
    if not runs:
        raise FileNotFoundError("no runs under results/reproduce/modes; run `make fig1`")
    use_style()
    if "per_state" not in runs[0]:  # aggregate only
        fig, ax = plt.subplots()
        for i, mode in enumerate(("left", "right", "none")):
            mean, std = mean_std([run[mode] for run in runs])
            ax.bar(i, mean, yerr=std, color=COLORS[mode], width=0.6)
        ax.set_xticks(range(3), ["left", "right", "no commit"])
        ax.set_ylabel("fraction of rollouts")
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        return save(fig, out_dir, "fig1_mode_fractions")

    n_states = len(runs[0]["per_state"])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    for ax, level, title in ((axes[0], "chunk", "action chunks at the initial observation"),
                             (axes[1], "rollout", "closed-loop rollouts")):
        for j, mode in enumerate(("left", "right", "none")):
            means, stds = [], []
            for k in range(n_states):
                m, sd = mean_std([run["per_state"][k][f"{level}_{mode}"] for run in runs])
                means.append(m)
                stds.append(sd)
            xs = [k + (j - 1) * 0.26 for k in range(n_states)]
            ax.bar(xs, means, yerr=stds, width=0.24, color=COLORS[mode],
                   label={"none": "no commit"}.get(mode, mode))
        ax.set_xticks(range(n_states), [f"state {k + 1}" for k in range(n_states)])
        ax.set_title(title, fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("fraction")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               frameon=False)  # above the panels, clear of the bars and the axes
    return save(fig, out_dir, "fig1_mode_fractions")


def fig_over_beta(
    results: str | Path, out_dir: str | Path, key: str, ylabel: str, name: str,
    theory_key: str | None = None, experiment: str = "steer", base_key: str | None = None,
    base_value: tuple[float, float] | None = None, logy: bool = False,
) -> list[Path]:
    """One line per steering method over beta, error bars over seeds.

    With ``theory_key``, the prediction stored alongside the measurements is drawn in black
    (the prediction of the memoryless sampler, which is the one the theory is about).
    ``base_key`` / ``base_value`` draw the unsteered policy as a grey band.
    """
    steer_dir = Path(results) / experiment
    use_style()
    fig, ax = plt.subplots()
    drawn = False
    for method, label in LABELS.items():
        betas, means, stds = _series(steer_dir / method, key)
        if not betas:
            continue
        ax.errorbar(
            betas, means, yerr=stds, label=label, color=COLORS[method], marker=MARKERS[method]
        )
        drawn = True
    if not drawn:
        plt.close(fig)
        raise FileNotFoundError(f"no steering runs with {key!r}; run `make sweep`")
    if theory_key:
        betas, means, _ = _series(steer_dir / "am_memoryless", theory_key)
        ax.plot(betas, means, "--", color=COLORS["theory"], label=r"theory ($p^*$)", zorder=0)
    if base_key:
        betas, means, _ = _series(steer_dir / "am_memoryless", base_key)
        if betas:
            ax.axhline(sum(means) / len(means), color=COLORS["base"], ls=":", lw=1,
                       label="base policy", zorder=0)
    if base_value:
        mean, std = base_value
        ax.axhspan(mean - std, mean + std, color=COLORS["base"], alpha=0.15, lw=0)
        ax.axhline(mean, color=COLORS["base"], ls=":", lw=1, label="base policy", zorder=0)
    ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ticks = sorted({b for m in LABELS for b, _ in _beta_dirs(steer_dir / m)})
    ax.set_xticks(ticks, [f"{b:g}" for b in ticks])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_xlabel(r"temperature $\beta$  (stronger tilt $\rightarrow$)")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return save(fig, out_dir, name)


def _pm(values: list[float]) -> str:
    return "{:.3f} ± {:.3f}".format(*mean_std(values))


def table_reproduction(results: str | Path) -> str:
    """Table 1 as Markdown, from the stored metrics."""
    root = Path(results) / "reproduce"
    lines = ["| Policy / evaluation | Score | Success rate | Coverage | n |",
             "|---|---|---|---|---|"]
    train = load_runs(root / "train_short")
    if train:
        t = train[0]
        lines.append(f"| Public logs, 3 runs: best checkpoint of the full run | "
                     f"{_pm(t['public_full_run_max'])} | | | 3 runs |")
        lines.append(f"| Public logs, 3 runs: mean of the last 10 evaluations | "
                     f"{_pm(t['public_full_run_last10_mean'])} | | | 3 runs |")
    for name, label in (
        ("eval_official", "Public checkpoint, official `eval.py`"),
        ("eval", "Public checkpoint, our rollout code, DDPM 100 steps"),
        ("eval_n20", "Public checkpoint, 20 strided steps, eta = 1"),
        ("eval_n20_eta0.3", "Public checkpoint, 20 strided steps, eta = 0.3"),
    ):
        runs = load_runs(root / name)
        if not runs:
            continue
        suc = _pm([r["success_rate"] for r in runs]) if "success_rate" in runs[0] else ""
        cov = _pm([r["coverage"] for r in runs]) if "coverage" in runs[0] else ""
        lines.append(f"| {label} | {_pm([r['score'] for r in runs])} | {suc} | {cov} | "
                     f"{len(runs)} seeds |")
    if train:
        stop = train[0]["stop_after_epoch"]
        for key, what in (("max", "best"), ("last5_mean", "mean of last 5")):
            lines.append(f"| Ours, trained {stop} epochs: {what} evaluation | "
                         f"{_pm([r[f'score_{key}'] for r in train])} | | | {len(train)} seeds |")
            pub = [v for v in train[0][f"public_{key}"]]
            lines.append(f"| Public logs, first {stop} epochs: {what} evaluation | {_pm(pub)} "
                         f"| | | 3 runs |")
    if len(lines) == 2:
        raise FileNotFoundError("no runs under results/reproduce; run `make table1`")
    return "\n".join(lines)


def table_steering(results: str | Path, experiment: str = "steer") -> str:
    """Table 2 as Markdown: every method and beta, mean ± std over seeds."""
    root = Path(results) / experiment
    lines = ["| Method | beta | Left fraction | Predicted (p*) | Abs. error | Mean reward | "
             "Predicted reward | Score | Seeds |", "|---|---|---|---|---|---|---|---|---|"]
    for method, label in LABELS.items():
        for beta, d in _beta_dirs(root / method):
            runs = load_runs(d)
            if not runs:
                continue
            cells = [_pm([r[k] for r in runs]) if k in runs[0] else "" for k in (
                "left_fraction", "predicted_left_fraction", "abs_error", "mean_reward",
                "predicted_mean_reward", "score")]
            lines.append(f"| {label} | {beta:g} | " + " | ".join(cells) + f" | {len(runs)} |")
    if len(lines) == 2:
        raise FileNotFoundError(f"no runs under results/{experiment}; run `make sweep`")
    return "\n".join(lines)


def fig_memory_ablation(results: str | Path, out_dir: str | Path, beta: str = "1") -> list[Path]:
    """Fig. 4: adjoint matching under samplers with noise factor eta, at one beta.

    Left axis: left-mode fraction after fine-tuning (mean ± std over seeds) with the p*
    prediction and the base fraction of the same sampler. Right axis: how much of the mode
    the initial noise already decides (scripts/memory_diagnostic.py).
    """
    root = Path(results)
    points = {}
    for d in sorted((root / "ablation_eta").glob("eta=*")):
        runs = load_runs(d / "am_non_memoryless" / f"beta={beta}")
        if runs:
            points[float(d.name.split("=")[1])] = runs
    for eta, method in ((0.3, "am_non_memoryless"), (1.0, "am_memoryless")):
        runs = load_runs(root / "steer" / method / f"beta={beta}")
        if runs:
            points[eta] = runs
    if not points:
        raise FileNotFoundError("no ablation runs; run `make ablation`")
    etas = sorted(points)
    use_style()
    fig, ax = plt.subplots()
    for key, label, color, marker in (
        ("left_fraction", "after adjoint matching", COLORS["am_memoryless"], "o"),
        ("predicted_left_fraction", r"theory ($p^*$)", COLORS["theory"], None),
        ("base_left_fraction", "base policy", COLORS["base"], None),
    ):
        stats = [mean_std([r[key] for r in points[e]]) for e in etas]
        if marker:
            ax.errorbar(etas, [s[0] for s in stats], yerr=[s[1] for s in stats], label=label,
                        color=color, marker=marker)
        else:
            ax.plot(etas, [s[0] for s in stats], "--" if "theory" in label else ":",
                    color=color, label=label)
    ax.set_xlabel(r"noise factor $\eta$ of the sampler  (1 = memoryless)")
    ax.set_ylabel(rf"left-mode fraction at $\beta={beta}$")
    ax.set_ylim(0.3, 1.0)
    diag = load_runs(root / "steer_diag" / "memory")
    if diag:
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        ax2.plot(diag[0]["etas"], diag[0]["memory"], color=COLORS["am_non_memoryless"],
                 marker="s", ls="-.", label="memory of the mode")
        ax2.set_ylabel("mode decided by initial noise", color=COLORS["am_non_memoryless"])
        ax2.set_ylim(0, 1.05)
        ax2.grid(False)
        handles = ax.get_legend_handles_labels()
        h2 = ax2.get_legend_handles_labels()
        ax.legend(handles[0] + h2[0], handles[1] + h2[1], fontsize=6, ncol=2,
                  loc="lower center", bbox_to_anchor=(0.5, 1.02))
    else:
        ax.legend()
    return save(fig, out_dir, "fig4_memory_ablation")


def fig_convergence(results: str | Path, out_dir: str | Path) -> list[Path]:
    """Fig. 5: memoryless adjoint matching at beta = 1 against its learning rate.

    Left: left-mode fraction after fine-tuning, with the p* prediction. Right: the path-space
    KL to the optimally controlled chain, which is the quantity the method minimises and the
    criterion by which the learning rate of the sweep was chosen.
    """
    import json

    import yaml

    rows = []
    for group in ("convergence", "convergence_noclip"):
        pattern = f"{group}/*/am_memoryless/beta=1/seed=0/metrics.json"
        for path in sorted(Path(results).glob(pattern)):
            m = json.loads(path.read_text())
            am = yaml.safe_load((path.parent / "config.yaml").read_text())["adjoint_matching"]
            rows.append((group, float(am["lr"]), int(am["iterations"]), m))
    if not rows:
        raise FileNotFoundError("no convergence runs; run `make convergence`")
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
    styles = (("convergence", 450, "o", "-", "450 iterations"),
              ("convergence", 900, "o", "--", "900 iterations"),
              ("convergence_noclip", 450, "^", ":", "450 iterations, no gradient clipping"))
    for ax, key in ((axes[0], "left_fraction"), (axes[1], "path_kl")):
        for group, iters, marker, ls, label in styles:
            pts = sorted((lr, m[key]) for g, lr, it, m in rows
                         if g == group and it == iters and key in m)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ls=ls,
                        color=COLORS["am_memoryless"], label=label,
                        mfc="none" if iters == 900 else None)
        ax.set_xscale("log")
        ax.set_xlabel("learning rate")
    pred = [m["predicted_left_fraction"] for *_, m in rows]
    axes[0].axhline(sum(pred) / len(pred), color=COLORS["theory"], ls="--", lw=1,
                    label=r"theory ($p^*$)")
    axes[0].set_ylabel(r"left-mode fraction at $\beta=1$")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("path-space KL (nats)")
    axes[0].legend(fontsize=6)
    fig.subplots_adjust(wspace=0.32)
    return save(fig, out_dir, "fig5_convergence")


# ---------------------------------------------------------------------------------------------
# Lecture 22, slide 15 style: the distribution of the lateral offset after each method
# ---------------------------------------------------------------------------------------------
_REWARD_OF = {
    "steer": ("linear", lambda m: m / 75.0),
    "steer_quad": ("quadratic", lambda m: -(((m - 75.0) / 100.0) ** 2)),
}


def _weighted_hist(m, w, edges):
    import numpy as np

    h, _ = np.histogram(m, bins=edges, weights=w)
    return h / (h.sum() * np.diff(edges))


def distribution_summary(results: str | Path, experiment: str, beta: str = "1") -> dict:
    """Offsets pooled over states: base, p*, the untilted optimum of eta = 0.3, each method."""
    import numpy as np

    from . import theory

    res = Path(results)
    _, rfn = _REWARD_OF[experiment]
    b = float(beta)
    data = np.load(res / "start_bias" / "seed=0" / "offsets.npz")
    out = {"base": [], "pstar_w": [], "base03": [], "untilted_w": []}
    states = sorted({k.split("/")[1] for k in data.files})
    for s in states:
        m1 = data[f"eta=1/{s}"].astype(float).ravel()
        w = np.exp((rfn(m1) - rfn(m1).max()) / b)
        out["base"].append(m1)
        out["pstar_w"].append(w / w.sum() / len(states))
        m3 = data[f"eta=0.3/{s}"].astype(float)
        w3 = np.exp((rfn(m3) - rfn(m3).max(axis=1, keepdims=True)) / b)
        w3 = w3 / w3.sum(axis=1, keepdims=True) / m3.shape[0] / len(states)
        out["base03"].append(m3.ravel())
        out["untilted_w"].append(w3.ravel())
    summary = {k: np.concatenate(v) for k, v in out.items()}
    summary["methods"] = {}
    for method in LABELS:
        runs = load_runs(res / experiment / method / f"beta={beta}")
        if not runs:
            continue
        m = np.concatenate([np.asarray(ps["offsets_px"]) for r in runs for ps in r["per_state"]])
        summary["methods"][method] = {
            "offsets": m,
            "left": mean_std([r["left_fraction"] for r in runs]),
            "predicted": mean_std([r["predicted_left_fraction"] for r in runs])[0],
            "reward": mean_std([r["mean_reward"] for r in runs]),
            "predicted_reward": mean_std([r["predicted_mean_reward"] for r in runs])[0],
            "seeds": len(runs),
        }
    base = summary["base"]
    summary["base_left"] = float(np.mean(base > 10))
    summary["pstar_left"] = float((summary["pstar_w"] * (base > 10)).sum())
    summary["untilted_left"] = float((summary["untilted_w"] * (summary["base03"] > 10)).sum())
    summary["base_reward"] = float(np.mean(rfn(base)))
    summary["pstar_reward"] = float((summary["pstar_w"] * rfn(base)).sum())
    del theory
    return summary


def fig_distributions(results: str | Path, out_dir: str | Path, beta: str = "1",
                      experiments=("steer", "steer_quad"),
                      name: str = "fig7_distributions") -> list[Path]:
    """One row per reward, one panel per method: histogram of the lateral offset m after
    steering, against the base policy (grey) and the exact p* (black). For adjoint matching
    from the sampler with memory (eta = 0.3) the dashed line is the optimum that Lecture 22,
    Theorem 3.3 predicts for it (start untilted)."""
    import numpy as np

    use_style()
    rows = [e for e in experiments if (Path(results) / e).exists()]
    methods = [m for m in LABELS]
    fig, axes = plt.subplots(len(rows), len(methods), figsize=(7.0, 1.2 * len(rows) + 0.35),
                             sharex=True, squeeze=False)
    edges = np.linspace(-140, 140, 57)
    mid = 0.5 * (edges[1:] + edges[:-1])
    for ri, exp in enumerate(rows):
        s = distribution_summary(results, exp, beta)
        top = 0.0
        for ci, method in enumerate(methods):
            ax = axes[ri, ci]
            ax.grid(False)
            ax.axvspan(-10, 10, color="#000000", alpha=0.05, lw=0)
            hb = _weighted_hist(s["base"], None, edges)
            hp = _weighted_hist(s["base"], s["pstar_w"], edges)
            ax.step(mid, hb, where="mid", color=COLORS["base"], lw=0.9, label="base")
            ax.plot(mid, hp, color=COLORS["theory"], lw=1.1, label=r"exact $p^*$")
            top = max(top, hp.max(), hb.max())
            if method == "am_non_memoryless":
                hu = _weighted_hist(s["base03"], s["untilted_w"], edges)
                ax.plot(mid, hu, color=COLORS["theory"], lw=1.0, ls="--",
                        label="untilted optimum")
            info = s["methods"].get(method)
            if info is None:
                ax.text(0.5, 0.5, "pending", transform=ax.transAxes, ha="center",
                        va="center", color="#999999")
            else:
                hm = _weighted_hist(info["offsets"], None, edges)
                top = max(top, hm.max())
                ax.fill_between(mid, hm, step="mid", color=COLORS[method], alpha=0.55, lw=0)
                ax.text(0.03, 0.97, f"left {info['left'][0]:.2f}\n($p^*$ {s['pstar_left']:.2f})",
                        transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
            if ri == 0:
                ax.set_title(LABELS[method], fontsize=7.5, color=COLORS[method])
            if ci == 0:
                ax.set_ylabel(f"{_REWARD_OF[exp][0]} reward\ndensity", fontsize=7)
            ax.set_yticks([])
            if ri == len(rows) - 1:
                ax.set_xlabel("lateral offset $m$ (px)", fontsize=7)
        for ax in axes[ri]:
            ax.set_ylim(0, top * 1.25)
    handles, labels = [], []
    for ax in axes.ravel():
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, out_dir, name)


def table_distributions(results: str | Path, beta: str = "1",
                        experiments=("steer", "steer_quad")) -> str:
    """Slide 15's table: left-mode share and mean reward per method, pooled over states."""
    out = ["| Reward | | Base | " + " | ".join(LABELS[m] for m in LABELS) + " | Exact p* |",
           "|---|---|---|" + "---|" * (len(LABELS) + 1)]
    for exp in experiments:
        if not (Path(results) / exp).exists():
            continue
        s = distribution_summary(results, exp, beta)
        name = _REWARD_OF[exp][0]
        cells = [f"{s['methods'][m]['left'][0]:.3f}" if m in s["methods"] else "pending"
                 for m in LABELS]
        out.append(f"| {name} | left-mode share | {s['base_left']:.3f} | " + " | ".join(cells)
                   + f" | {s['pstar_left']:.3f} |")
        cells = [f"{s['methods'][m]['reward'][0]:.3f}" if m in s["methods"] else "pending"
                 for m in LABELS]
        out.append(f"| {name} | mean reward | {s['base_reward']:.3f} | " + " | ".join(cells)
                   + f" | {s['pstar_reward']:.3f} |")
    return "\n".join(out)
