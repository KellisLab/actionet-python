"""The independent layout engine of phase PL (`layout_network(engine="actionet")`).

Written from the signed-off spec (plans/core_cleanup/PL_umap_layout_spec.md) under the clean-room
protocol of plans/core_cleanup/PL_umap_layout.md. The engine is libactionet's `layoutUmap`, bound as
`_core.layout_umap`. It is in testing: internal users opt in with `engine="actionet"` or
`ACTIONET_LAYOUT_ENGINE=actionet`.

Rules of this engine, next to the uwot engine's:

- `method` is "umap", "tumap" or "largevis"; "leopold" and "leopold2" raise `ValueError`.
- `pcg_rand`, `rng_type`, `grain_size`, `ai` and `aj` are uwot's. They are accepted and ignored, with
  one `UserWarning` when any is set to a non-default value; `rng_type` is still validated.
- `a` and `b` are both 0 (fitted from `spread` and `min_dist`, which then needs `min_dist <= 2 * spread`)
  or both given.
- Batch mode (`batch=True`, the default) is bitwise identical for every thread count. The in-place mode
  (`batch=False`) is plain SGD whatever `opt_method` says, and is deterministic only on one thread.
- In batch mode the clip bounds each term, not the summed step of a vertex, so `opt_method="sgd"` with
  `batch=True` needs a smaller `learning_rate` or `alpha` than the in-place mode.
- `seed` is any integer in [-2**63, 2**64), Python or numpy (`bool` too), reduced modulo 2**64. Floats
  and strings raise `TypeError`; integers outside that range raise `ValueError`, because the parameter
  record could not store them.
- The engine prints its progress to stderr, and only with `verbose=True`.

The private environment switch `ACTIONET_LAYOUT_ATTRACTION_SCALE` sets the weight of the attraction in
batch mode (default 2.0). It exists for the PL.5 benchmark only and goes once PL.5 fixes the value.
"""

from __future__ import annotations

import math
import operator
import os
import warnings
from typing import Any

import numpy as np

from .. import _core

_VALID_RNG = {"pcg", "tausworthe", "deterministic"}
_ATTRACTION_SCALE_ENV = "ACTIONET_LAYOUT_ATTRACTION_SCALE"
_DEFAULT_ATTRACTION_SCALE = 2.0
_MAX_ATTRACTION_SCALE = 1e6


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
    if method in ("leopold", "leopold2"):
        raise ValueError(
            f"`method` '{method}' is not supported by the layout engine 'actionet'; use engine='uwot'."
        )
    if rng_type is not None:
        if not isinstance(rng_type, str):
            raise TypeError("`rng_type` must be a string when provided.")
        if rng_type.strip().lower() not in _VALID_RNG:
            raise ValueError(f"Invalid `rng_type` '{rng_type}'. Must be one of {sorted(_VALID_RNG)}.")

    ignored = []
    if pcg_rand is not True:
        ignored.append("pcg_rand")
    if rng_type is not None:
        ignored.append("rng_type")
    if grain_size != 1:
        ignored.append("grain_size")
    if ai is not None:
        ignored.append("ai")
    if aj is not None:
        ignored.append("aj")
    if ignored:
        names = ", ".join(f"`{name}`" for name in ignored)
        warnings.warn(
            f"The layout engine 'actionet' ignores {names} (arguments of the uwot engine).",
            UserWarning,
            # check_arguments <- layout_network <- its caller
            stacklevel=3,
        )


def _attraction_scale() -> float:
    """The batch attraction scale: `ACTIONET_LAYOUT_ATTRACTION_SCALE` if set, else 2.0."""
    raw = os.environ.get(_ATTRACTION_SCALE_ENV)
    if raw is None:
        return _DEFAULT_ATTRACTION_SCALE
    message = f"{_ATTRACTION_SCALE_ENV} must be a number in (0, {_MAX_ATTRACTION_SCALE:g}]; got {raw!r}."
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(message) from None
    if not (math.isfinite(value) and 0.0 < value <= _MAX_ATTRACTION_SCALE):
        raise ValueError(message)
    return value


def _engine_seed(seed: Any) -> int:
    """`seed` as the engine's unsigned 64-bit seed: an integer in [-2**63, 2**64), modulo 2**64."""
    try:
        value = operator.index(seed)
    except TypeError:
        raise TypeError(f"`seed` must be an integer, got {type(seed).__name__} {seed!r}.") from None
    if not -(2**63) <= value < 2**64:
        raise ValueError(
            f"`seed` must lie in [-2**63, 2**64), the integers the parameter record can store; got {value}."
        )
    return value % 2**64


def compute_layout(G: Any, initial_coords: np.ndarray, **params: Any) -> tuple[np.ndarray, dict]:
    """Compute the layout with the new engine.

    `initial_coords` is passed as `layout_network` found it (any float dtype and strides; at least
    `n_components` columns). Returns the cells x n_components float64 coordinates, and the values the
    engine used as a dict of scalars with the keys `resolved_n_epochs`, `resolved_alpha`, except for
    largevis `resolved_a` and `resolved_b`, and in batch mode `resolved_batch_attraction_scale`;
    `layout_network` adds them to `uns[f"{key_added}_params"]`.
    """
    scale = _attraction_scale()
    seed = _engine_seed(params["seed"])
    n_components = params["n_components"]
    method = params["method"]
    batch = params["batch"]
    coords, used = _core.layout_umap(
        G=G,
        # A view of the columns the layout uses: no copy.
        initial_coords=initial_coords[:, :n_components],
        method=method,
        n_components=n_components,
        spread=params["spread"],
        min_dist=params["min_dist"],
        a=params["a"],
        b=params["b"],
        n_epochs=params["n_epochs"],
        learning_rate=params["learning_rate"],
        repulsion_strength=params["repulsion_strength"],
        negative_sample_rate=params["negative_sample_rate"],
        approx_pow=params["approx_pow"],
        batch=batch,
        opt_method=params["opt_method"].strip().lower(),
        alpha=params["alpha"],
        beta1=params["beta1"],
        beta2=params["beta2"],
        eps=params["eps"],
        batch_attraction_scale=scale,
        seed=seed,
        thread_no=params["n_threads"],
        verbose=params["verbose"],
    )
    resolved = {
        "resolved_n_epochs": int(used["n_epochs"]),
        "resolved_alpha": float(used["alpha"]),
    }
    if method != "largevis":
        resolved["resolved_a"] = float(used["a"])
        resolved["resolved_b"] = float(used["b"])
    if batch:
        resolved["resolved_batch_attraction_scale"] = float(scale)
    return coords, resolved
