"""Determinism utilities for fully reproducible experiments.

Calling :func:`set_global_determinism` before constructing the environment and
the model fixes every relevant random source: the Python ``random`` module,
NumPy, PyTorch (CPU and CUDA), the ``PYTHONHASHSEED`` environment variable, and
cuDNN's deterministic kernels. The environment additionally re-seeds ``random``
and NumPy inside ``reset(seed=...)``; pass the same seed to both for an
end-to-end deterministic run.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_determinism(seed: int) -> None:
    """Fix all known random sources to make a run reproducible.

    Parameters
    ----------
    seed:
        The master seed applied to every library.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # torch is optional for evaluation-only workflows
        pass
