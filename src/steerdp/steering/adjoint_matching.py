"""Adjoint matching (Domingo-Enrich et al., ICLR 2025) on the action diffusion.

Discrete-time form used here. The base sampler is a Markov chain with Gaussian steps

    x_{i+1} = mu_base_i(x_i) + sigma_i z_i ,     i = 0 .. N-2,     a = mu_base_{N-1}(x_{N-1})

(the last step has sigma = 0). The fine-tuned network changes the mean of each noisy step,
mu_theta_i = mu_base_i + sigma_i u_i, and adjoint matching regresses the control u_i onto
-sigma_i * (lean adjoint at the next state):

    adj_{N-1} = - grad_x r(mu_base_{N-1}(x)) / beta           at x = x_{N-1}
    adj_i     = (d mu_base_i / d x_i)^T adj_{i+1}             (base drift only)
    loss      = sum_i || u_i(x_i) + sigma_i adj_{i+1} ||^2

with x_0 .. x_{N-1} sampled from the current fine-tuned chain and treated as constants. Its
fixed point is the optimal control, whose samples follow p_base(a) exp(r(a) / beta) when the
chain is memoryless (eta = 1), and p_base(a | x_0) exp(r(a) / beta) averaged over the
initial noise x_0 otherwise, which is a different distribution (the value-function bias).
"""

from __future__ import annotations

import copy

import torch

from ..policy import actions_from_sample, eps_fn_of, make_condition, schedule_for
from ..policy import sample as run_sampler
from . import Steered


def _steer(policy, reward_fn, beta: float, cfg: dict, obs_pool: torch.Tensor,
           eta: float) -> Steered:
    am = cfg["adjoint_matching"]
    schedule = schedule_for(policy, cfg["sampler"]["num_steps"], eta)
    n = schedule.num_steps
    base_eps = eps_fn_of(policy.model)
    model = copy.deepcopy(policy.model)
    if am.get("load"):  # re-evaluate saved weights: set iterations to 0 as well
        model.load_state_dict(torch.load(am["load"], map_location=obs_pool.device))
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()  # the U-Net has no dropout or batch norm; train() only for clarity
    theta_eps = eps_fn_of(model)
    opt = torch.optim.Adam(model.parameters(), lr=float(am["lr"]))
    total = int(am["iterations"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total) \
        if am.get("lr_schedule", "cosine") == "cosine" else None
    # exponential moving average of the weights: the regression target is itself sampled, so
    # single iterates are noisy; the EMA is what gets evaluated and saved
    ema_decay = float(am.get("ema_decay", 0.0))
    ema = copy.deepcopy(model) if ema_decay > 0 else None
    ema_start = int(am.get("ema_start", 0))
    batch, k_steps = int(am["batch_size"]), int(am["loss_steps"])
    clip = float(am.get("grad_clip", 1.0))
    device = obs_pool.device
    gen = torch.Generator(device=device).manual_seed(int(cfg.get("seed", 0)) + 12345)
    controllable = [i for i in range(n - 1) if schedule.sigma[i] > 0]
    log = []

    for it in range(int(am["iterations"])):
        idx = torch.randint(obs_pool.shape[0], (batch,), device=device, generator=gen)
        obs = obs_pool[idx]
        cond, mask = make_condition(policy, obs)
        free = (~mask).float()

        # 1. trajectories of the current fine-tuned chain (no gradient)
        with torch.no_grad():
            _, path = run_sampler(schedule, theta_eps, cond, mask, generator=gen,
                                  last_eps_fn=base_eps, return_path=True)

        # 2. lean adjoint, backwards through the base chain
        mu_base, adj_next = [None] * n, [None] * n
        x = path[n - 1].detach().requires_grad_(True)
        final = schedule.mean(x, base_eps(x, schedule.timesteps[n - 1]), n - 1)
        reward = reward_fn(actions_from_sample(policy, final), obs[:, -1])
        adj = torch.autograd.grad(-(reward / beta).sum(), x)[0] * free
        for i in range(n - 2, -1, -1):
            adj_next[i] = adj
            x = path[i].detach().requires_grad_(True)
            mu = schedule.mean(x, base_eps(x, schedule.timesteps[i]), i)
            mu_base[i] = mu.detach()
            adj = torch.autograd.grad((mu * adj).sum(), x)[0] * free

        # 3. regression of the control on a random subset of the noisy steps
        pick = torch.randperm(len(controllable), generator=gen, device=device)[:k_steps].tolist()
        loss = 0.0
        for j in pick:
            i = controllable[j]
            s = schedule.sigma[i]
            mu_theta = schedule.mean(path[i], theta_eps(path[i], schedule.timesteps[i]), i)
            resid = ((mu_theta - mu_base[i]) / s + s * adj_next[i]) * free
            loss = loss + resid.pow(2).sum(dim=(1, 2)).mean()
        loss = loss * (len(controllable) / len(pick))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if sched is not None:
            sched.step()
        if ema is not None:
            d = ema_decay if it >= ema_start else 0.0
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        if it % int(am.get("log_every", 10)) == 0 or it == int(am["iterations"]) - 1:
            log.append({"iter": it, "loss": float(loss), "reward": float(reward.mean()),
                        "grad_norm": float(gnorm),
                        "adjoint_norm": float(adj_next[0].flatten(1).norm(dim=1).mean())})

    if ema is not None:
        model = ema
        theta_eps = eps_fn_of(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def sample(obs: torch.Tensor, generator=None) -> torch.Tensor:
        out = []
        for start in range(0, obs.shape[0], 4096):
            cond, mask = make_condition(policy, obs[start : start + 4096])
            x = run_sampler(schedule, theta_eps, cond, mask, generator=generator,
                            last_eps_fn=base_eps)
            out.append(actions_from_sample(policy, x))
        return torch.cat(out)

    @torch.no_grad()
    def sample_with_cost(obs: torch.Tensor, generator=None):
        """Chunks and the control energy sum_i |u_i|^2 / 2 spent on each of them.

        E[energy] - E[r] / beta + log E_base[exp(r / beta)] is the KL divergence, on path
        space, from the fine-tuned chain to the optimally controlled one; adjoint matching
        minimises it, so it measures convergence without reference to the mode weights.
        """
        chunks, costs = [], []
        for start in range(0, obs.shape[0], 4096):
            cond, mask = make_condition(policy, obs[start : start + 4096])
            x, path = run_sampler(schedule, theta_eps, cond, mask, generator=generator,
                                  last_eps_fn=base_eps, return_path=True)
            cost = torch.zeros(cond.shape[0], device=cond.device)
            for i in controllable:
                t = schedule.timesteps[i]
                du = (schedule.mean(path[i], theta_eps(path[i], t), i)
                      - schedule.mean(path[i], base_eps(path[i], t), i)) / schedule.sigma[i]
                cost += 0.5 * (du * (~mask).float()).pow(2).sum(dim=(1, 2))
            chunks.append(actions_from_sample(policy, x))
            costs.append(cost)
        return torch.cat(chunks), torch.cat(costs)

    return Steered(sample=sample, schedule=schedule, log=log, sample_with_cost=sample_with_cost,
                   state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})


def steer_memoryless(policy, reward_fn, beta: float, cfg: dict, obs_pool=None) -> Steered:
    """Fine-tune under the memoryless sampler (eta = 1): the fixed point is
    p* ∝ p_base · exp(r / beta)."""
    return _steer(policy, reward_fn, beta, cfg, obs_pool, eta=float(cfg["sampler"]["eta"]))


def steer_non_memoryless(policy, reward_fn, beta: float, cfg: dict, obs_pool=None) -> Steered:
    """Ablation: the same objective under a sampler with less noise (eta < 1).

    The initial noise then stays correlated with the sample, so the fixed point is biased
    away from p* (lecture 22, Thm. 3.3).
    """
    return _steer(policy, reward_fn, beta, cfg, obs_pool,
                  eta=float(cfg["adjoint_matching"]["non_memoryless_eta"]))
