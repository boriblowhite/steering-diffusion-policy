"""Push-T simulator and closed-loop rollouts.

The environment, the keypoint observations and the multi-step wrapper are the official ones;
the settings are those of the checkpoint's own evaluation (``legacy=True``, 300 steps, test
initial states seeded from 100000). Only the vectorisation is ours: a plain list of
environments stepped in one process, which also lets every trajectory be recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TEST_START_SEED = 100000  # cfg.task.env_runner.test_start_seed of the public checkpoint
OBS_DIM = 20


@dataclass
class Rollout:
    """One episode.

    agent_xy:    (T+1, 2) end-effector positions, the initial one first
    block_pose:  (T+1, 3) T-block x, y, angle
    coverage:    max target overlap reached in the episode, in [0, 1]
    score:       the benchmark's score, max_t min(coverage_t / 0.95, 1)
    success:     coverage above the benchmark threshold of 0.95
    obs:         (R, To, 20) observations the policy was queried with, one per replanning
    chunks:      (R, Tp, 2) action chunks the policy predicted
    """

    agent_xy: np.ndarray
    block_pose: np.ndarray
    coverage: float
    score: float
    success: bool
    obs: np.ndarray = field(default=None, repr=False)
    chunks: np.ndarray = field(default=None, repr=False)


def make_env(seed: int | None = None, reset_to_state=None, n_obs_steps=2, n_action_steps=8,
             max_steps: int = 300):
    """A Push-T keypoint environment with a fixed initial-state seed or a fixed initial state.

    ``reset_to_state`` is (agent_x, agent_y, block_x, block_y, block_angle).
    """
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    from diffusion_policy.gym_util.multistep_wrapper import MultiStepWrapper

    kp_kwargs = _keypoint_kwargs()
    env = MultiStepWrapper(
        PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False,
                          reset_to_state=reset_to_state, **kp_kwargs),
        n_obs_steps=n_obs_steps, n_action_steps=n_action_steps, max_episode_steps=max_steps,
    )
    if seed is not None:
        env.seed(seed)
    return env


_KP_KWARGS = None


def _keypoint_kwargs():
    global _KP_KWARGS
    if _KP_KWARGS is None:
        from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv

        _KP_KWARGS = PushTKeypointsEnv.genenerate_keypoint_manager_params()
    return _KP_KWARGS


def _coverage(env) -> float:
    """Fraction of the goal area covered by the block (the env only returns it clipped)."""
    from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely

    base = env.unwrapped
    goal_body = base._get_goal_pose_body(base.goal_pose)
    goal = pymunk_to_shapely(goal_body, base.block.shapes)
    block = pymunk_to_shapely(base.block, base.block.shapes)
    return float(goal.intersection(block).area / goal.area)


def _state(env) -> tuple[np.ndarray, np.ndarray]:
    base = env.unwrapped
    return (np.array(base.agent.position, dtype=float),
            np.array([*base.block.position, base.block.angle], dtype=float))


def initial_observation(state) -> np.ndarray:
    """(To, 20) observation of a freshly reset environment in the given state."""
    env = make_env(reset_to_state=np.asarray(state, dtype=float))
    return env.reset()[:, :OBS_DIM].astype(np.float32)


def rollouts(act_fn, envs: list, max_steps: int = 300, n_action_steps: int = 8,
             record: bool = True) -> list[Rollout]:
    """Run all environments to the end with receding-horizon control (To=2, Tp=16, Ta=8).

    ``act_fn(obs)`` maps observations (E, To, 20) to predicted chunks (E, Tp, 2); actions
    ``To - 1 .. To - 1 + Ta`` of each chunk are executed, as in the official policy
    (``oa_step_convention``).
    """
    n = len(envs)
    obs = np.stack([env.reset() for env in envs])[..., :OBS_DIM].astype(np.float32)
    to = obs.shape[1]
    agent = [[_state(e)[0]] for e in envs]
    block = [[_state(e)[1]] for e in envs]
    obs_log = [[] for _ in envs]
    chunk_log = [[] for _ in envs]
    done = np.zeros(n, dtype=bool)
    best_cov = np.zeros(n)
    while not done.all():
        chunks = np.asarray(act_fn(obs))
        for i, env in enumerate(envs):
            if done[i]:
                continue
            if record:
                obs_log[i].append(obs[i].copy())
                chunk_log[i].append(chunks[i].copy())
            for a in chunks[i, to - 1 : to - 1 + n_action_steps]:
                if len(env.done) > 0 and env.done[-1]:
                    break
                o, _, _, _ = env.step(a[None])
                p, b = _state(env)
                agent[i].append(p)
                block[i].append(b)
                best_cov[i] = max(best_cov[i], _coverage(env))
            obs[i] = o[:, :OBS_DIM]
            done[i] = env.done[-1]
    out = []
    for i, env in enumerate(envs):
        score = float(np.max(env.reward))
        thr = env.unwrapped.success_threshold
        out.append(Rollout(
            agent_xy=np.array(agent[i]), block_pose=np.array(block[i]),
            coverage=float(best_cov[i]), score=score, success=bool(best_cov[i] > thr),
            obs=np.array(obs_log[i]) if record else None,
            chunks=np.array(chunk_log[i]) if record else None,
        ))
    return out


def test_envs(num_episodes: int = 50, start_seed: int = TEST_START_SEED, max_steps: int = 300):
    """The benchmark's test episodes: initial states seeded start_seed, start_seed + 1, ..."""
    return [make_env(seed=start_seed + i, max_steps=max_steps) for i in range(num_episodes)]


def summarize(rolls: list[Rollout]) -> dict[str, float]:
    return {
        "score": float(np.mean([r.score for r in rolls])),
        "coverage": float(np.mean([r.coverage for r in rolls])),
        "success_rate": float(np.mean([r.success for r in rolls])),
        "num_episodes": len(rolls),
    }
