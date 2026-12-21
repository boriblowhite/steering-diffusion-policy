"""The lateral-offset rule that defines both the mode label and the reward."""

import numpy as np

from steerdp.modes import classify_mode, classify_offsets, lateral_offset
from steerdp.reward import side_reward


def _obs(agent, block):
    """Keypoint observation with all nine block keypoints at the block centre."""
    return np.concatenate([np.tile(block, 9), agent]).astype(float)


def test_left_is_screen_left_when_facing_up():
    # image coordinates: y grows downwards, so the block at smaller y is "up" on screen
    obs = _obs(agent=[256, 400], block=[256, 300])
    go_left = np.array([[236.0, 380.0], [216.0, 340.0], [216.0, 300.0]])
    go_right = go_left.copy()
    go_right[:, 0] = 512 - go_left[:, 0]
    assert lateral_offset(go_left, obs) > 0 > lateral_offset(go_right, obs)
    assert classify_mode(go_left, obs) == "left"
    assert classify_mode(go_right, obs) == "right"
    straight = np.array([[256.0, 380.0], [256.0, 340.0]])
    assert classify_mode(straight, obs) == "none"


def test_offset_is_mean_perpendicular_distance_in_pixels():
    obs = _obs(agent=[100, 100], block=[200, 100])  # facing +x; left is -y (up on screen)
    traj = np.array([[150.0, 80.0], [150.0, 60.0]])
    assert np.isclose(lateral_offset(traj, obs), 30.0)
    assert list(classify_offsets(np.array([30.0, -30.0, 3.0]), 10.0)) == ["left", "right", "none"]


def test_reward_is_offset_over_scale_and_flips_with_side():
    obs = _obs(agent=[100, 100], block=[200, 100])
    traj = np.array([[[100.0, 100.0], [150.0, 80.0], [150.0, 60.0]]])
    r = side_reward(traj, obs[None], side="left", scale=30.0, start=1)
    assert np.allclose(r, 1.0)
    assert np.allclose(side_reward(traj, obs[None], side="right", scale=30.0, start=1), -1.0)
