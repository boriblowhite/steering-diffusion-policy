"""Loading the pretrained Diffusion Policy and sampling action chunks from it.

The network, the normalizer and the noise schedule are the official ones
(``third_party/diffusion_policy``). What is added here is a sampler that exposes the mean and
the noise level of every denoising step, which adjoint matching and guidance need.

The public state-based Push-T checkpoint conditions on observations by inpainting: the
diffusion variable is a (Tp=16, 2+20) trajectory of actions and keypoint observations, and
the observation entries of the first To=2 steps are clamped to the measured values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def load_policy(checkpoint: str, device: str = "cuda"):
    """Load the public CNN Diffusion Policy checkpoint for Push-T (EMA weights), in eval mode."""
    import dill
    import hydra

    with open(checkpoint, "rb") as f:
        payload = torch.load(f, pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    policy = hydra.utils.instantiate(cfg.policy)
    key = "ema_model" if cfg.training.use_ema else "model"
    policy.load_state_dict(payload["state_dicts"][key])
    policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy


def make_condition(policy, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inpainting condition for raw observations ``obs`` of shape (B, To, Do).

    Same construction as ``DiffusionUnetLowdimPolicy.predict_action``.
    """
    nobs = policy.normalizer["obs"].normalize(obs)
    b, to, da = nobs.shape[0], policy.n_obs_steps, policy.action_dim
    cond = torch.zeros(b, policy.horizon, da + policy.obs_dim, device=nobs.device)
    mask = torch.zeros_like(cond, dtype=torch.bool)
    cond[:, :to, da:] = nobs[:, :to]
    mask[:, :to, da:] = True
    return cond, mask


def actions_from_sample(policy, x: torch.Tensor) -> torch.Tensor:
    """Un-normalized (B, Tp, 2) action chunk of a sampled trajectory; differentiable in x."""
    return policy.normalizer["action"].unnormalize(x[..., : policy.action_dim])


@dataclass
class Schedule:
    """A strided DDIM-family sampler on the checkpoint's noise schedule.

    num_steps  N denoising steps on "trailing" timesteps (N = 100 gives 99, 98, ..., 0)
    eta        noise factor. eta = 1 is ancestral sampling (the DDPM posterior; for N = 100 it
               is the checkpoint's own sampler) and is memoryless. eta < 1 keeps memory of the
               initial noise.
    """

    alphas_cumprod: torch.Tensor
    num_steps: int = 100
    eta: float = 1.0
    clip: bool = True

    def __post_init__(self) -> None:
        total = len(self.alphas_cumprod)
        ts = np.round(np.arange(total, 0, -total / self.num_steps)).astype(int) - 1
        self.timesteps = [int(t) for t in ts]
        ac = self.alphas_cumprod.double().cpu()
        self.a_t, self.a_prev, self.sigma = [], [], []
        for i, t in enumerate(self.timesteps):
            a_t = float(ac[t])
            a_p = float(ac[self.timesteps[i + 1]]) if i + 1 < self.num_steps else 1.0
            var = (1 - a_p) / (1 - a_t) * (1 - a_t / a_p)
            self.a_t.append(a_t)
            self.a_prev.append(a_p)
            self.sigma.append(self.eta * float(np.sqrt(max(var, 0.0))))

    def mean(self, x: torch.Tensor, eps: torch.Tensor, i: int) -> torch.Tensor:
        """Mean of step i given the state and the predicted noise (differentiable)."""
        a_t, a_p, sigma = self.a_t[i], self.a_prev[i], self.sigma[i]
        x0 = (x - (1 - a_t) ** 0.5 * eps) / a_t**0.5
        if self.clip:
            x0 = x0.clamp(-1.0, 1.0)
            eps = (x - a_t**0.5 * x0) / (1 - a_t) ** 0.5
        return a_p**0.5 * x0 + max(1 - a_p - sigma**2, 0.0) ** 0.5 * eps

    def x0(self, x: torch.Tensor, eps: torch.Tensor, i: int) -> torch.Tensor:
        a_t = self.a_t[i]
        x0 = (x - (1 - a_t) ** 0.5 * eps) / a_t**0.5
        return x0.clamp(-1.0, 1.0) if self.clip else x0


def schedule_for(policy, num_steps: int = 100, eta: float = 1.0) -> Schedule:
    return Schedule(policy.noise_scheduler.alphas_cumprod, num_steps=num_steps, eta=eta)


def eps_fn_of(model):
    """Noise prediction of a ConditionalUnet1D as a function (x, t) -> eps."""

    def eps_fn(x: torch.Tensor, t: int) -> torch.Tensor:
        return model(x, torch.full((x.shape[0],), t, device=x.device, dtype=torch.long))

    return eps_fn


def sample(
    schedule: Schedule,
    eps_fn,
    cond: torch.Tensor,
    mask: torch.Tensor,
    noise: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    last_eps_fn=None,
    guidance=None,
    return_path: bool = False,
):
    """Run the sampler. Returns the final trajectory (B, Tp, D).

    last_eps_fn  network for the final, noise-free step (adjoint matching keeps the base
                 network there, because a step without noise cannot be controlled)
    guidance     optional ``guidance(x, eps, i) -> eps`` hook
    return_path  also return the list of states that entered each step
    """
    x = noise if noise is not None else torch.randn(
        cond.shape, device=cond.device, generator=generator
    )
    path = []
    n = schedule.num_steps
    for i, t in enumerate(schedule.timesteps):
        x = torch.where(mask, cond, x)
        if return_path:
            path.append(x)
        fn = last_eps_fn if (last_eps_fn is not None and i == n - 1) else eps_fn
        eps = fn(x, t)
        if guidance is not None:
            eps = guidance(x, eps, i)
        x = schedule.mean(x, eps, i)
        if schedule.sigma[i] > 0:
            x = x + schedule.sigma[i] * torch.randn(
                x.shape, device=x.device, generator=generator
            )
    x = torch.where(mask, cond, x)
    return (x, path) if return_path else x


@torch.no_grad()
def sample_actions(
    policy,
    obs: torch.Tensor,
    schedule: Schedule | None = None,
    eps_fn=None,
    batch_size: int = 4096,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """One action chunk (Tp, 2) per row of ``obs`` (B, To, Do), from the base policy unless
    another ``eps_fn`` is given."""
    schedule = schedule or schedule_for(policy)
    eps_fn = eps_fn or eps_fn_of(policy.model)
    out = []
    for start in range(0, obs.shape[0], batch_size):
        cond, mask = make_condition(policy, obs[start : start + batch_size])
        x = sample(schedule, eps_fn, cond, mask, generator=generator)
        out.append(actions_from_sample(policy, x))
    return torch.cat(out)
