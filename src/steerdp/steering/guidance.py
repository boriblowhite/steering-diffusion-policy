"""Training-free gradient guidance: add the reward gradient at each denoising step."""

from __future__ import annotations

import torch

from ..policy import actions_from_sample, eps_fn_of, make_condition, schedule_for
from ..policy import sample as run_sampler
from . import Steered


def steer(policy, reward_fn, beta: float, cfg: dict, obs_pool=None) -> Steered:
    """Guidance on the denoised estimate, scale 1 / beta.

    At step t the score of the tilted marginal is approximated by
    grad log p_t(x) + (1 / beta) grad_x r(x0_hat(x, t)), i.e. the expectation of exp(r / beta)
    over the posterior is replaced by its value at the posterior mean (as in DPS). In terms
    of the noise prediction: eps <- eps - sqrt(1 - alpha_bar_t) / beta * grad_x r(x0_hat).
    """
    schedule = schedule_for(policy, cfg["sampler"]["num_steps"], cfg["sampler"]["eta"])
    base_eps = eps_fn_of(policy.model)
    batch_size = int(cfg["guidance"].get("batch_size", 2048))

    def sample(obs: torch.Tensor, generator=None) -> torch.Tensor:
        out = []
        for start in range(0, obs.shape[0], batch_size):
            o = obs[start : start + batch_size]
            cond, mask = make_condition(policy, o)
            holder = {}

            def eps_fn(x, t):
                with torch.enable_grad():
                    xg = x.detach().requires_grad_(True)
                    eps = base_eps(xg, t)
                    holder["x"], holder["eps"] = xg, eps
                return eps.detach()

            def guide(x, eps, i):
                with torch.enable_grad():
                    x0 = schedule.x0(holder["x"], holder["eps"], i)
                    r = reward_fn(actions_from_sample(policy, x0), o[:, -1]).sum()
                    grad = torch.autograd.grad(r, holder["x"])[0]
                grad = torch.where(mask, torch.zeros_like(grad), grad)
                return eps - (1 - schedule.a_t[i]) ** 0.5 / beta * grad

            with torch.no_grad():
                x = run_sampler(schedule, eps_fn, cond, mask, generator=generator, guidance=guide)
            out.append(actions_from_sample(policy, x).detach())
        return torch.cat(out)

    return Steered(sample=sample, schedule=schedule)
