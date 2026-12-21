"""The ways of putting a reward into the policy that the report compares.

Each method is a function ``steer(policy, reward_fn, beta, cfg, obs_pool) -> Steered``.
``reward_fn(actions, obs)`` takes un-normalized chunks (B, Tp, 2) and the latest observation
(B, 20). A ``Steered`` object samples action chunks for a batch of observations and names the
base sampler it should be compared with.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # keep the light install (figures, CI) free of torch
    from ..policy import Schedule

# Display names and the order used in every figure and table.
LABELS: dict[str, str] = {
    "am_memoryless": "AM (memoryless)",
    "am_non_memoryless": "AM (non-memoryless)",
    "guidance": "Gradient guidance",
    "best_of_n": "Best-of-N",
    "smc": "SMC (FK steering)",
}


@dataclass
class Steered:
    """sample(obs (B, To, 20), generator) -> un-normalized chunks (B, Tp, 2)."""

    sample: Callable
    schedule: Schedule  # the base sampler this method starts from; defines its own p_base
    log: list = field(default_factory=list)  # training curve, if the method trains
    state_dict: dict | None = None  # fine-tuned weights, if the method trains
    sample_with_cost: Callable | None = None  # also returns the control energy per sample


def get_methods() -> dict[str, Callable]:
    from . import adjoint_matching, best_of_n, guidance, smc

    return {
        "am_memoryless": adjoint_matching.steer_memoryless,
        "am_non_memoryless": adjoint_matching.steer_non_memoryless,
        "guidance": guidance.steer,
        "best_of_n": best_of_n.steer,
        "smc": smc.steer,
    }
