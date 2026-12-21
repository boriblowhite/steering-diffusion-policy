"""Which side of the block did a trajectory go around?

The rule. Let p0 be the end-effector position at the time of the observation and c the centre
of the T block (mean of its keypoints). With u the unit vector from p0 to c, the left normal
in image coordinates (x right, y down) is n = (u_y, -u_x). The *lateral offset* of a
trajectory a_1..a_H (a predicted action chunk, or the positions the end-effector actually
visited) is

    m = mean_t  n . (a_t - p0)        [pixels; the workspace is 512 x 512]

A trajectory is "left" if m > threshold, "right" if m < -threshold and "none" otherwise.
The same statistic defines the reward (``reward.side_reward``), which is what makes the mode
weights of the tilted distribution computable in closed form.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

import numpy as np

Mode = Literal["left", "right", "none"]
MODES: tuple[Mode, ...] = ("left", "right", "none")
NUM_BLOCK_KEYPOINTS = 9
DEFAULT_THRESHOLD = 10.0  # pixels


def frame_from_obs(obs):
    """(p0, n_left) from keypoint observations (..., 20): 9 block keypoints then the agent.

    Works on numpy arrays and torch tensors.
    """
    k = 2 * NUM_BLOCK_KEYPOINTS
    p0 = obs[..., k : k + 2]
    kps = obs[..., :k].reshape(*obs.shape[:-1], NUM_BLOCK_KEYPOINTS, 2)
    u = kps.mean(-2) - p0
    norm = (u**2).sum(-1, keepdims=True) ** 0.5 + 1e-6
    u = u / norm
    if isinstance(obs, np.ndarray):
        n = np.stack([u[..., 1], -u[..., 0]], axis=-1)
    else:
        import torch

        n = torch.stack([u[..., 1], -u[..., 0]], dim=-1)
    return p0, n


def lateral_offset(traj, obs, start: int = 0):
    """m for trajectories (..., H, 2) given the latest observation (..., 20)."""
    p0, n = frame_from_obs(obs)
    rel = traj[..., start:, :] - p0[..., None, :]
    return (rel * n[..., None, :]).sum(-1).mean(-1)


def classify_offsets(m: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Vectorised labels (array of 'left' / 'right' / 'none') for lateral offsets."""
    m = np.asarray(m)
    return np.where(m > threshold, "left", np.where(m < -threshold, "right", "none"))


def classify_mode(
    agent_xy: np.ndarray, obs: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> Mode:
    """Label one trajectory (a rollout prefix or a predicted action chunk)."""
    return str(classify_offsets(lateral_offset(agent_xy, obs), threshold))  # type: ignore


def mode_fractions(labels) -> dict[Mode, float]:
    """Fraction of trajectories per mode; the three values sum to 1."""
    labels = list(labels)
    if not labels:
        raise ValueError("no labels")
    counts = Counter(labels)
    return {mode: counts.get(mode, 0) / len(labels) for mode in MODES}
