"""Best-of-N: draw N action chunks from the base policy and keep the highest reward."""

from __future__ import annotations

import torch

from ..policy import sample_actions, schedule_for
from . import Steered


def steer(policy, reward_fn, beta: float, cfg: dict, obs_pool=None) -> Steered:
    """N comes from cfg["best_of_n"]["n"]; beta is unused, and that is the point: the method
    has no knob that corresponds to the temperature of p*."""
    n = int(cfg["best_of_n"]["n"])
    schedule = schedule_for(policy, cfg["sampler"]["num_steps"], cfg["sampler"]["eta"])

    @torch.no_grad()
    def sample(obs: torch.Tensor, generator=None) -> torch.Tensor:
        b = obs.shape[0]
        rep = obs.repeat_interleave(n, dim=0)
        chunks = sample_actions(policy, rep, schedule, generator=generator)
        r = reward_fn(chunks, rep[:, -1]).view(b, n)
        best = r.argmax(dim=1)
        return chunks.view(b, n, *chunks.shape[1:])[torch.arange(b, device=obs.device), best]

    return Steered(sample=sample, schedule=schedule)
