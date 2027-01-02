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
- Batch mode (`batch=True`, the default) steps with Adam and is bitwise identical for every thread
  count. `opt_method="sgd"` with `batch=True` raises `ValueError`: batch SGD was removed after the PL.5
  gate, where it broke the layouts at the default step and matched Adam at no step size tried.
- The in-place mode (`batch=False`) is plain SGD, with `opt_method` "adam" (the default) or "sgd" alike,
  and is deterministic only on one thread.
- `approx_pow` is accepted and has no effect: the engine always computes the power the same way, within
  one unit in the last place and faster than `std::pow` (spec §5.5). It is not warned about, because its
  default is `True`.
- The attraction of batch mode always has weight 2, the balance of the in-place mode. The engine's
  `UmapLayoutParams::batch_attraction_scale` exists for the C++ tests and is not passed from Python.
- `seed` is any integer in [-2**63, 2**64), Python or numpy (`bool` too), reduced modulo 2**64. Floats
  and strings raise `TypeError`; integers outside that range raise `ValueError`, because the parameter
  record could not store them.
- The engine prints its progress to stderr, and only with `verbose=True`.
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np

from .. import _core
from .._warnings import warn

_VALID_RNG = {"pcg", "tausworthe", "deterministic"}


def check_arguments(
    *,
    method: str,
    pcg_rand: bool,
    rng_type: Any,
    grain_size: int,
    ai: Any,
    aj: Any,
    opt_method: Any = "adam",
    batch: bool = True,
) -> None:
    """Check the arguments of `layout_network` that this engine treats differently (spec §15.2).

    It runs before `layout_network` looks at the network or computes an initialization. `method`
    has been validated against both engines' methods; `rng_type` is validated only on the uwot path,
    so this function checks its type and value itself. `opt_method` must be "adam" or "sgd", and
    "sgd" needs `batch=False`. The uwot-only arguments then get one warning.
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
    _optimizer(opt_method, batch)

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
        warn(f"The layout engine 'actionet' ignores {names} (arguments of the uwot engine).")


def _optimizer(opt_method: Any, batch: bool) -> str:
    """The optimizer that runs: "adam" in batch mode, "sgd" in place (spec §9, §15.2)."""
    if not isinstance(opt_method, str):
        raise TypeError(f"`opt_method` must be a string, got {type(opt_method).__name__} {opt_method!r}.")
    value = opt_method.strip().lower()
    if value not in ("adam", "sgd"):
        raise ValueError(f"`opt_method` must be 'adam' or 'sgd', got {opt_method!r}.")
    if not batch:
        return "sgd"
    if value == "sgd":
        raise ValueError(
            "The layout engine 'actionet' has no SGD in batch mode (`opt_method='sgd'` with "
            "`batch=True`). Use the default `opt_method='adam'`, or `batch=False` for SGD in place."
        )
    return "adam"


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
    `n_components` columns). `params` holds the layout arguments of `layout_network`; `approx_pow` is
    among them and is ignored. Returns the cells x n_components float64 coordinates, and the values the
    engine used as a dict of scalars with the keys `resolved_n_epochs`, `resolved_alpha`,
    `resolved_opt_method` ("adam" in batch mode, "sgd" in place) and, except for largevis, `resolved_a`
    and `resolved_b`; `layout_network` adds them to `uns[f"{key_added}_params"]`.
    """
    batch = params["batch"]
    # check_arguments has checked opt_method already once layout_network passes it there; the check
    # here also gives the name of the optimizer that runs.
    optimizer = _optimizer(params["opt_method"], batch)
    seed = _engine_seed(params["seed"])
    n_components = params["n_components"]
    method = params["method"]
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
        batch=batch,
        alpha=params["alpha"],
        beta1=params["beta1"],
        beta2=params["beta2"],
        eps=params["eps"],
        seed=seed,
        thread_no=params["n_threads"],
        verbose=params["verbose"],
    )
    resolved = {
        "resolved_n_epochs": int(used["n_epochs"]),
        "resolved_alpha": float(used["alpha"]),
        "resolved_opt_method": optimizer,
    }
    if method != "largevis":
        resolved["resolved_a"] = float(used["a"])
        resolved["resolved_b"] = float(used["b"])
    return coords, resolved
