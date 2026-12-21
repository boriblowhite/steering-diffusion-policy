"""Seeding. Every script calls this once, with the seed that goes into the run directory name."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # the light install (CI, figures only) has no torch
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
