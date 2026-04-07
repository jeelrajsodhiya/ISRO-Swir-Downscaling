"""
src/utils/seed.py
------------------
Purpose:
    Set global random seeds for reproducibility across PyTorch, NumPy,
    and Python's built-in random module.
"""

import logging
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """
    Fix all random seeds for reproducible runs.

    Args:
        seed: Integer seed value (from cfg.training.seed).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Make cuDNN deterministic — slight performance cost
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logger.info("Random seed set to %d", seed)
