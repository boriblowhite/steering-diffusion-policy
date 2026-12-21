"""Reward steering by sequential Monte Carlo (Feynman-Kac steering; Lecture 22, Def. 2.3).

For every observation, N particles run the base sampler. Before each step the particles get
the potential G_i = exp( r(x0_hat_i) / beta ), x0_hat being the denoised estimate, and the
incremental weight G_i / G_{i-1}; after the last step the weight is exp( r(x) / beta ) / G_last.
Along any lineage these weights multiply to exp( r(x) / beta ), so the weighted particles
target p* whatever the intermediate potentials are; the potentials only decide how even the
weights stay. When the effective sample size of an observation's particles falls below
N / 2, they are resampled (multinomial). At the end one particle per observation is drawn in
proportion to its weight. The proposal is the base sampler itself, so no gradient of the
reward is used and the method is exact as N grows.
"""

from __future__ import annotations

import torch

from ..policy import actions_from_sample, eps_fn_of, make_condition, schedule_for
from . import Steered


def _resample(logw: torch.Tensor, generator) -> torch.Tensor:
    """Indices (B, N) drawn per row in proportion to exp(logw)."""
    p = torch.softmax(logw, dim=1)
    return torch.multinomial(p, logw.shape[1], replacement=True, generator=generator)


def steer(policy, reward_fn, beta: float, cfg: dict, obs_pool=None) -> Steered:
    n = int(cfg["smc"]["n_particles"])
    ess_frac = float(cfg["smc"].get("ess_threshold", 0.5))
    rows = int(cfg["smc"].get("batch_rows", 8192))
    schedule = schedule_for(policy, cfg["sampler"]["num_steps"], cfg["sampler"]["eta"])
    eps_fn = eps_fn_of(policy.model)

    @torch.no_grad()
    def sample_batch(obs: torch.Tensor, generator=None) -> torch.Tensor:
        b = obs.shape[0]
        rep = obs.repeat_interleave(n, dim=0)
        last = rep[:, -1]
        cond, mask = make_condition(policy, rep)
        x = torch.randn(cond.shape, device=cond.device, generator=generator)
        logw = torch.zeros(b, n, device=cond.device)
        prev = torch.zeros(b, n, device=cond.device)
        ar = torch.arange(b, device=cond.device)[:, None]

        def gather(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            return t.view(b, n, *t.shape[1:])[ar, idx].reshape(t.shape)

        for i, t in enumerate(schedule.timesteps):
            x = torch.where(mask, cond, x)
            eps = eps_fn(x, t)
            pot = reward_fn(actions_from_sample(policy, schedule.x0(x, eps, i)), last)
            pot = pot.view(b, n) / beta
            logw = logw + pot - prev
            prev = pot
            # resample the observations whose weights have become uneven
            w = torch.softmax(logw, dim=1)
            ess = 1.0 / (w**2).sum(1)
            low = ess < ess_frac * n
            if low.any():
                idx = torch.arange(n, device=cond.device).expand(b, n).clone()
                idx[low] = _resample(logw[low], generator)
                x, eps = gather(x, idx), gather(eps, idx)
                prev = prev[ar, idx]
                logw = torch.where(low[:, None], torch.zeros_like(logw), logw)
            x = schedule.mean(x, eps, i)
            if schedule.sigma[i] > 0:
                x = x + schedule.sigma[i] * torch.randn(
                    x.shape, device=x.device, generator=generator)
        x = torch.where(mask, cond, x)
        chunks = actions_from_sample(policy, x)
        logw = logw + reward_fn(chunks, last).view(b, n) / beta - prev
        pick = torch.multinomial(torch.softmax(logw, dim=1), 1, generator=generator)[:, 0]
        return chunks.view(b, n, *chunks.shape[1:])[torch.arange(b, device=obs.device), pick]

    def sample(obs: torch.Tensor, generator=None) -> torch.Tensor:
        per = max(rows // n, 1)
        return torch.cat([sample_batch(obs[s:s + per], generator)
                          for s in range(0, obs.shape[0], per)])

    return Steered(sample=sample, schedule=schedule)
