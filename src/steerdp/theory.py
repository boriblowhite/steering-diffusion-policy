"""What the tilted distribution predicts for the mode weights."""

from __future__ import annotations

import numpy as np


def _logmeanexp(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    top = x.max()
    return float(top + np.log(np.mean(np.exp(x - top))))


def predicted_mode_weights(
    base_weights: dict[str, float],
    rewards_by_mode: dict[str, np.ndarray],
    beta: float,
) -> dict[str, float]:
    r"""Mode weights under :math:`p^* \propto p_{\text{base}} \, e^{r/\beta}`.

    .. math::
        w_k^* = \frac{w_k \, \mathbb{E}_k[e^{r/\beta}]}{\sum_j w_j \, \mathbb{E}_j[e^{r/\beta}]}

    base_weights:     w_k, the base policy's mode fractions
    rewards_by_mode:  rewards of base samples, grouped by their mode label
    beta:             temperature; beta -> infinity recovers the base weights

    The expectations are Monte Carlo averages over base samples, in log space.
    """
    logs = {}
    for mode, w in base_weights.items():
        r = np.asarray(rewards_by_mode.get(mode, ()), dtype=float)
        if w <= 0 or r.size == 0:
            continue
        logs[mode] = np.log(w) + _logmeanexp(r / beta)
    top = max(logs.values())
    total = sum(np.exp(v - top) for v in logs.values())
    return {m: float(np.exp(logs[m] - top) / total) if m in logs else 0.0 for m in base_weights}


def predict_from_samples(
    rewards: np.ndarray, labels: np.ndarray, beta: float, modes=("left", "right", "none")
) -> dict[str, float]:
    """Convenience wrapper: predicted weights from labelled base samples."""
    labels = np.asarray(labels)
    base = {m: float(np.mean(labels == m)) for m in modes}
    by_mode = {m: np.asarray(rewards)[labels == m] for m in modes}
    return predicted_mode_weights(base, by_mode, beta)


def tilted_mean(values: np.ndarray, rewards: np.ndarray, beta: float) -> float:
    """E_{p*}[values], by self-normalized importance weighting of base samples."""
    logw = np.asarray(rewards, dtype=float) / beta
    w = np.exp(logw - logw.max())
    return float((w * values).sum() / w.sum())


def log_partition(rewards: np.ndarray, beta: float) -> float:
    """log E_base[exp(r / beta)], from base samples."""
    return _logmeanexp(np.asarray(rewards, dtype=float) / beta)


def effective_sample_size(rewards: np.ndarray, beta: float) -> float:
    logw = np.asarray(rewards, dtype=float) / beta
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / (w**2).sum())


def start_untilted_mean(values: np.ndarray, rewards: np.ndarray, beta: float) -> float:
    r"""E[values] under the optimum of fine-tuning with a base chain that remembers its start.

    Lecture 22, Theorem 3.3 (Domingo-Enrich et al., 2025): when the start of the base chain
    is not tilted, the optimal control tilts only the conditional law of the output given the
    start, so the fine-tuned model samples

    .. math::
        q(x_1) = \int p_0(x_0)\, \frac{p(x_1 \mid x_0)\, e^{r(x_1)/\beta}}{h_0(x_0)}\, dx_0,
        \qquad h_0(x_0) = \mathbb{E}[e^{r/\beta} \mid x_0].

    values, rewards:  arrays (inits, repeats) of base samples grouped by initial noise
    returns:          the average over inits of the self-normalized tilted mean within an init

    With one init per group this is the p* prediction; with a memoryless sampler the two agree.
    """
    logw = np.asarray(rewards, dtype=float) / beta
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    return float(np.mean((w * values).sum(1) / w.sum(1)))


def start_memory(values: np.ndarray) -> float:
    """Share of the variance of ``values`` explained by the initial noise (inits, repeats).

    For a Gaussian chain this is rho^2, rho the start-end correlation of Lecture 22,
    Example 3.4, and 1 - rho^2 is the share of the intended mean shift that fine-tuning from
    that chain recovers. The between-init variance is corrected for the noise of the
    per-init means.
    """
    v = np.asarray(values, dtype=float)
    reps = v.shape[1]
    within = v.var(axis=1, ddof=1).mean()
    between = v.mean(axis=1).var(ddof=1) - within / reps
    return float(max(between, 0.0) / (between + within)) if between + within > 0 else 0.0
