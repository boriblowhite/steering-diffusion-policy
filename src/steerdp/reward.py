"""The analytic, differentiable side-preference reward."""

from __future__ import annotations

from .modes import lateral_offset


def side_reward(actions, obs, side: str = "left", scale: float = 75.0, start: int = 1):
    """Reward that grows linearly as an action chunk passes further on one side of the block.

        r(a | o) = +- m(a, o) / scale

    with m the mean lateral offset of the chunk in pixels (``modes.lateral_offset``).

    actions:  (B, Tp, 2) un-normalized actions; differentiable
    obs:      (B, 20) latest keypoint observation
    start:    first chunk index that counts (index To - 1 = 1 is the first executed action)
    returns:  (B,)

    A closed-form function, not a learned reward model, so that E_k[exp(r / beta)] can be
    estimated from base samples (``theory.predicted_mode_weights``). It is linear rather than
    saturating so that its gradient, which adjoint matching and guidance rely on, does not
    vanish inside a mode.
    """
    if side not in ("left", "right"):
        raise ValueError(side)
    sign = 1.0 if side == "left" else -1.0
    return sign * lateral_offset(actions, obs, start=start) / scale


def target_reward(actions, obs, side: str = "left", target: float = 75.0, width: float = 100.0,
                  start: int = 1):
    """Quadratic (non-linear) reward: a bump centred on a lateral offset on one side.

        r(a | o) = -((+-m(a, o) - target) / width)^2

    Its curvature is what Lecture 22 (Example 2.2, slide 15) says gradient guidance gets
    wrong. With target 75 px (the centre of the left mode) and width 100 px, the left-mode
    shares that p* predicts at beta = 4, 2, 1, 0.5 are within 0.03 of those of the linear
    reward, so the two rewards ask for the same re-weighting and differ only in shape.
    """
    if side not in ("left", "right"):
        raise ValueError(side)
    sign = 1.0 if side == "left" else -1.0
    m = sign * lateral_offset(actions, obs, start=start)
    return -(((m - target) / width) ** 2)


def make_reward(cfg: dict):
    """reward_fn(actions, obs) from the ``reward`` section of a config."""
    from functools import partial

    kind = cfg.get("kind", "linear")
    if kind == "linear":
        return partial(side_reward, side=cfg["side"], scale=cfg["scale"])
    if kind == "quadratic":
        return partial(target_reward, side=cfg["side"], target=cfg["target"],
                       width=cfg["width"])
    raise ValueError(f"unknown reward kind {kind!r}")
