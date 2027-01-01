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
    """Check the arguments that the uwot engine alone uses (spec §15.2).

    `layout_network` validates `method` against both engines' methods first; `rng_type` is validated
    only on the uwot path, so this function checks its type and value itself before warning.
    """


def compute_layout(G: Any, initial_coords: np.ndarray, **params: Any) -> tuple[np.ndarray, dict]:
    """Compute the layout with the new engine.

    `initial_coords` is passed as `layout_network` found it (any float dtype and strides; at least
    `n_components` columns). Returns the cells x n_components float64 coordinates, and the values the
    engine used as a dict of scalars with the keys `resolved_n_epochs`, `resolved_alpha` and, except for
    largevis, `resolved_a` and `resolved_b`; `layout_network` adds them to `uns[f"{key_added}_params"]`.
    """
    raise NotImplementedError(
        "The layout engine 'actionet' is not implemented yet on this branch (phase PL, PL.4)."
    )
