"""The independent layout engine of phase PL (`layout_network(engine="actionet")`).

Written from the signed-off spec (plans/core_cleanup/PL_umap_layout_spec.md) under the clean-room
protocol of plans/core_cleanup/PL_umap_layout.md. Until PL.4 lands, both functions are placeholders:
`check_arguments` accepts everything and `compute_layout` raises NotImplementedError.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def check_arguments(
    *,
    method: str,
    pcg_rand: bool,
    rng_type: Any,
    grain_size: int,
    ai: Any,
    aj: Any,
) -> None:
    """Validate the arguments that only the uwot engine uses (PL.4: warn and ignore; reject leopold)."""


def compute_layout(G: Any, initial_coords: np.ndarray, **params: Any) -> np.ndarray:
    """Compute the layout with the new engine and return a cells x n_components float64 array."""
    raise NotImplementedError(
        "The layout engine 'actionet' is not implemented yet on this branch (phase PL, PL.4)."
    )
