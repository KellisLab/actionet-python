"""Decomposition of expression matrices.

Two public modules mirroring libactionet's `decomposition/`:

- `svd` — `run_svd` (truncated SVD dispatcher).
- `kernel` — `reduce_kernel`, `reduce_kernel_from_svd`,
  `smooth_kernel` (ACTIONet kernel matrix construction).
"""

from .kernel import reduce_kernel, reduce_kernel_from_svd, smooth_kernel
from .svd import run_svd

__all__ = [
    "reduce_kernel",
    "reduce_kernel_from_svd",
    "run_svd",
    "smooth_kernel",
]
