"""Specification of the predicted mode weights."""

import numpy as np
import pytest

from steerdp.theory import predicted_mode_weights

BASE = {"left": 0.4, "right": 0.6}


def test_constant_reward_keeps_base_weights():
    rewards = {"left": np.full(100, 2.0), "right": np.full(100, 2.0)}
    out = predicted_mode_weights(BASE, rewards, beta=0.5)
    assert out == pytest.approx(BASE)


def test_known_two_mode_case():
    # r = 1 on the left, 0 on the right, beta = 1: w_L = 0.4 e / (0.4 e + 0.6)
    rewards = {"left": np.ones(10), "right": np.zeros(10)}
    out = predicted_mode_weights(BASE, rewards, beta=1.0)
    expected = 0.4 * np.e / (0.4 * np.e + 0.6)
    assert out["left"] == pytest.approx(expected)
    assert sum(out.values()) == pytest.approx(1.0)


def test_large_beta_recovers_base_and_small_beta_does_not_overflow():
    rewards = {"left": np.ones(10), "right": np.zeros(10)}
    assert predicted_mode_weights(BASE, rewards, beta=1e6) == pytest.approx(BASE, abs=1e-5)
    out = predicted_mode_weights(BASE, rewards, beta=1e-4)
    assert np.isfinite(out["left"]) and out["left"] == pytest.approx(1.0)


def test_prediction_matches_exact_gaussian_mixture():
    # Two Gaussian modes at -1 and +1 (std 0.3), reward r = x: the tilted weights are
    # w_k exp(mu_k / beta) / sum, because the common factor exp(s^2 / 2 beta^2) cancels.
    from steerdp.theory import predict_from_samples

    rng = np.random.default_rng(0)
    n, w_left, beta = 200_000, 0.4, 0.7
    left = rng.random(n) < w_left
    x = np.where(left, 1.0, -1.0) + 0.3 * rng.standard_normal(n)
    labels = np.where(x > 0, "left", "right")
    out = predict_from_samples(x, labels, beta, modes=("left", "right"))
    up, down = w_left * np.exp(1 / beta), (1 - w_left) * np.exp(-1 / beta)
    exact = up / (up + down)
    assert out["left"] == pytest.approx(exact, abs=5e-3)


def test_start_untilted_matches_lecture22_example_3_4():
    """Gaussian chain x1 = rho x0 + sqrt(1 - rho^2) z with rho = 1/2 and a linear reward
    r = x1, beta = 1 (L22, Example 3.4): p* has mean 1, while fine-tuning from this chain
    reaches 1 - rho^2 = 0.75 of it. The within-init estimate is self-normalized, so it needs
    enough repeats per init when the tilt is strong."""
    import numpy as np

    from steerdp import theory

    rng = np.random.default_rng(0)
    rho, inits, reps = 0.5, 2000, 1000
    x0 = rng.standard_normal((inits, 1))
    x1 = rho * x0 + np.sqrt(1 - rho**2) * rng.standard_normal((inits, reps))
    assert abs(theory.start_untilted_mean(x1, x1, 1.0) - 0.75) < 0.03
    assert abs(theory.tilted_mean(x1.ravel(), x1.ravel(), 1.0) - 1.0) < 0.03
    assert abs(theory.start_memory(x1) - rho**2) < 0.03
