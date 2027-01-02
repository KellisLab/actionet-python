"""High-performance per-guide GMM calling (fit-first workflow).

This module provides a fit-first guide-calling stack backed by ACTIONet C++ APIs.
The default flow fits compact per-guide mixture parameters once, then derives
thresholds post-hoc without refitting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .. import _core
from ..io.matrix_source import MatrixSource
from ..io.operator import open_backed_operator_for
from .anndata import anndata_to_matrix

ArrayLike1D = Union[np.ndarray, Sequence[float]]
ThresholdMethod = Literal["quantile", "equal_density", "valley"]
ResultMode = Literal["auto", "full", "simple"]
ThresholdScale = Literal["raw", "transformed"]


@dataclass
class _ResolvedInput:
    kind: Literal["sparse", "operator"]
    data: Any
    n_guides: int
    guide_names: np.ndarray | None
    _exit_stack: list = field(default_factory=list, repr=False)


def _as_float64_1d(x: ArrayLike1D, *, name: str, expected_len: int | None = None) -> np.ndarray:
    """Coerce *x* to a contiguous float64 1-D array, optionally length-checked."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"{name} length ({arr.size}) does not match expected length ({expected_len})")
    return arr


def _fmt_quantile_label(prefix: str, q: float) -> str:
    return f"{prefix}_{q}"


def _transform_to_raw(values: np.ndarray, *, apply_log10p1: bool) -> np.ndarray:
    """Inverse-transform thresholds from log10(1+x) space back to raw counts.

    Non-finite values (NaN from failed fits) are preserved unchanged.
    When *apply_log10p1* is False the array is returned as-is (identity).
    """
    out = np.asarray(values, dtype=np.float64).copy()
    if not apply_log10p1:
        return out

    finite = np.isfinite(out)
    out[finite] = np.power(10.0, out[finite]) - 1.0
    return out


def _fit_uses_log10p1(fits: dict) -> bool:
    """Return whether the fit payload was produced with ``apply_log10p1=True``."""
    meta = fits.get("fit_params")
    if isinstance(meta, dict) and "apply_log10p1" in meta:
        return bool(meta["apply_log10p1"])
    return True


def _resolve_input(
    X: AnnData | sp.spmatrix | np.ndarray | Any,
    *,
    layer: str | None,
    backed_chunk_size: int,
    n_threads: int,
    context: str,
    guide_names: Sequence[str] | None = None,
) -> _ResolvedInput:
    """Normalise heterogeneous input into a ``_ResolvedInput``.

    Accepts AnnData (in-memory or backed), scipy sparse, numpy dense, or a
    pre-built ``MatrixOperator``.  Returns the underlying data handle, guide
    count, and (optional) guide names in a uniform container.
    """
    if isinstance(X, AnnData):
        source = MatrixSource(X, layer=layer)
        inferred_names = np.asarray(X.var_names, dtype=object)
        if guide_names is not None:
            inferred_names = np.asarray(guide_names, dtype=object)
            if inferred_names.size != source.n_vars:
                raise ValueError(
                    f"guide_names length ({inferred_names.size}) does not match n_guides ({source.n_vars})"
                )

        if source.reads_file:
            cm = open_backed_operator_for(
                X,
                layer=layer,
                context=context,
                backed_chunk_size=backed_chunk_size,
                n_threads=int(n_threads),
            )
            op = cm.__enter__()
            resolved = _ResolvedInput(
                kind="operator",
                data=op,
                n_guides=source.n_vars,
                guide_names=inferred_names,
            )
            resolved._exit_stack.append(cm)
            return resolved

        mat = anndata_to_matrix(X, layer=layer)
        if not sp.issparse(mat):
            mat = sp.csr_matrix(np.asarray(mat, dtype=np.float64))
        if guide_names is not None:
            inferred_names = np.asarray(guide_names, dtype=object)
            if inferred_names.size != mat.shape[1]:
                raise ValueError(
                    f"guide_names length ({inferred_names.size}) does not match n_guides ({mat.shape[1]})"
                )
        return _ResolvedInput(kind="sparse", data=mat, n_guides=mat.shape[1], guide_names=inferred_names)

    matrix_operator_cls = getattr(_core, "MatrixOperator", None)
    if matrix_operator_cls is not None and isinstance(X, matrix_operator_cls):
        shape = getattr(X, "shape", None)
        if shape is None or len(shape) != 2:
            raise ValueError("Operator input must expose a 2D shape")
        n_guides = int(shape[1])
        inferred_names = np.asarray(guide_names, dtype=object) if guide_names is not None else None
        if inferred_names is not None and inferred_names.size != n_guides:
            raise ValueError(
                f"guide_names length ({inferred_names.size}) does not match n_guides ({n_guides})"
            )
        return _ResolvedInput(kind="operator", data=X, n_guides=n_guides, guide_names=inferred_names)

    if sp.issparse(X):
        inferred_names = np.asarray(guide_names, dtype=object) if guide_names is not None else None
        if inferred_names is not None and inferred_names.size != X.shape[1]:
            raise ValueError(
                f"guide_names length ({inferred_names.size}) does not match n_guides ({X.shape[1]})"
            )
        return _ResolvedInput(kind="sparse", data=X, n_guides=X.shape[1], guide_names=inferred_names)

    if isinstance(X, np.ndarray):
        X_sp = sp.csr_matrix(np.asarray(X, dtype=np.float64))
        inferred_names = np.asarray(guide_names, dtype=object) if guide_names is not None else None
        if inferred_names is not None and inferred_names.size != X_sp.shape[1]:
            raise ValueError(
                f"guide_names length ({inferred_names.size}) does not match n_guides ({X_sp.shape[1]})"
            )
        return _ResolvedInput(kind="sparse", data=X_sp, n_guides=X_sp.shape[1], guide_names=inferred_names)

    raise TypeError(
        "Unsupported input type. Expected AnnData, scipy.sparse matrix, numpy.ndarray, "
        "or ACTIONet MatrixOperator."
    )


def _cleanup_resolved(resolved: _ResolvedInput) -> None:
    for cm in reversed(resolved._exit_stack):
        try:
            cm.__exit__(None, None, None)
        except Exception:
            pass
    resolved._exit_stack.clear()


def _fit_from_resolved(
    resolved: _ResolvedInput,
    *,
    min_points: int,
    min_counts: float,
    n_init: int,
    max_iter: int,
    tol: float,
    sigma_floor: float,
    apply_log10p1: bool,
    seed: int,
    n_threads: int,
    backed_chunk_guides: int,
) -> dict:
    """Dispatch the C++ GMM fit to the correct backend (sparse or operator)."""
    # The core seeds each (guide, start) pair from `seed`, the guide's index in the whole matrix
    # and the start's index, so fits depend neither on `n_threads` nor on `backed_chunk_guides`.
    if resolved.kind == "operator":
        fits = _core.fit_guides_gmm_backed_operator(
            resolved.data,
            min_points=min_points,
            min_counts=min_counts,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            variance_floor=sigma_floor,
            apply_log10p1=apply_log10p1,
            seed=seed,
            n_threads=n_threads,
            backed_chunk_guides=backed_chunk_guides,
        )
    else:
        fits = _core.fit_guides_gmm_sparse(
            resolved.data,
            min_points=min_points,
            min_counts=min_counts,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            variance_floor=sigma_floor,
            apply_log10p1=apply_log10p1,
            seed=seed,
            n_threads=n_threads,
        )
    return fits


def _apply_from_resolved(
    resolved: _ResolvedInput,
    *,
    background_thresholds_raw: np.ndarray,
    foreground_thresholds_raw: np.ndarray,
    backed_chunk_guides: int,
    n_threads: int,
) -> dict:
    """Dispatch threshold application to the correct C++ backend.

    Thresholds must be in raw count space.  Returns a dict with sparse
    indicator matrices ``"background"`` and ``"foreground"``.
    """
    if resolved.kind == "operator":
        return _core.apply_guide_thresholds_backed_operator(
            resolved.data,
            background_thresholds_raw,
            foreground_thresholds_raw,
            chunk_guides=backed_chunk_guides,
        )
    return _core.apply_guide_thresholds_sparse(
        resolved.data,
        background_thresholds_raw,
        foreground_thresholds_raw,
        n_threads=n_threads,
    )


def _dress_fit_result(
    fits: dict,
    resolved: _ResolvedInput,
    *,
    apply_log10p1: bool,
    min_points: int,
    min_counts: float,
    n_init: int,
    max_iter: int,
    tol: float,
    sigma_floor: float,
    seed: int,
    n_threads: int,
    backed_chunk_guides: int,
) -> dict:
    """Attach metadata, guide names, and a summary table to raw C++ fit output.

    Mutates *fits* in place and returns it.  Used by both
    :func:`fit_guides_gmm` and :func:`guide_call_gmm` to avoid duplicating
    the post-fit decoration logic.
    """
    guide_index = None
    if resolved.guide_names is not None:
        guide_index = pd.Index(resolved.guide_names, name="guide")

    fits["fit_params"] = {
        "min_points": int(min_points),
        "min_counts": float(min_counts),
        "n_init": int(n_init),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "sigma_floor": float(sigma_floor),
        "apply_log10p1": bool(apply_log10p1),
        "seed": int(seed),
        "n_threads": int(n_threads),
        "backed_chunk_guides": int(backed_chunk_guides),
    }
    fits["guide_names"] = resolved.guide_names

    table = pd.DataFrame(
        {
            "weight_background": np.asarray(fits["weights"])[:, 0],
            "weight_foreground": np.asarray(fits["weights"])[:, 1],
            "mean_background": np.asarray(fits["means"])[:, 0],
            "mean_foreground": np.asarray(fits["means"])[:, 1],
            "sigma": np.asarray(fits["sigma"]),
            "log_likelihood": np.asarray(fits["log_likelihood"]),
            "n_points": np.asarray(fits["n_points"]),
            "status": np.asarray(fits["status"]),
        },
        index=guide_index,
    )
    fits["table"] = table
    return fits


def fit_guides_gmm(
    X: AnnData | sp.spmatrix | np.ndarray | Any,
    *,
    layer: str | None = None,
    guide_names: Sequence[str] | None = None,
    min_points: int = 5,
    min_counts: float = 10.0,
    n_init: int = 8,
    max_iter: int = 200,
    tol: float = 1e-6,
    sigma_floor: float = 1e-3,
    apply_log10p1: bool = True,
    seed: int = 0,
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    backed_chunk_guides: int = 512,
    return_table: bool = True,
) -> dict:
    """Fit a mixture of two Gaussians to the counts of each guide.

    Each guide (column) gets a background and a foreground component with a shared standard
    deviation, fit by EM from several random starts. Only counts of at least `min_counts` enter
    the fit, as `log10(1 + count)` with `apply_log10p1=True`.
    [`derive_guide_thresholds`][actionet.derive_guide_thresholds] and
    [`sweep_guide_thresholds`][actionet.sweep_guide_thresholds] compute thresholds from the fit
    without fitting again ([the workflow][typical-fit-first-workflow]).

    Parameters
    ----------
    X : AnnData or scipy.sparse matrix or numpy.ndarray or backed operator
        Counts, cells x guides: an `AnnData` in memory or backed, a matrix, or an operator from
        [`open_backed_operator_for`][actionet.io.open_backed_operator_for].
    layer : str or None
        Layer of an `AnnData` to use. `None` uses its `X`. A layer of a backed object is used as
        it is in memory ([layers of a backed object][layers-of-a-backed-object]).
    guide_names : list of str or None
        Name of each guide, for the tables. `None` uses the `var_names` of an `AnnData`, and
        positions otherwise.
    min_points : int
        Fewest counts that a guide needs for a fit (`2` if smaller).
    min_counts : float
        Smallest count that enters the fit. Unstored zeros never do.
    n_init : int
        Number of random starts of EM for each guide; the start with the highest log-likelihood
        is kept.
    max_iter : int
        Most EM iterations of a start.
    tol : float
        EM stops when the log-likelihood changes by at most this fraction in an iteration.
    sigma_floor : float
        Smallest shared standard deviation, in the scale of the fit (`1e-8` if smaller).
    apply_log10p1 : bool
        Fit `log10(1 + count)` instead of the counts.
    seed : int
        Seed of the random starts. Results do not depend on `n_threads` or
        `backed_chunk_guides`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    backed_chunk_guides : int
        Number of guides read at a time from a backed file.
    return_table : bool
        Add the table `"table"` to the result.

    Returns
    -------
    dict
        The fit, one row per guide:

        - `"weights"`, `"means"`: guides x 2, of the background and the foreground component
          (the smaller mean first), in the scale of the fit.
        - `"sigma"`: the shared standard deviation of each guide.
        - `"log_likelihood"`, `"n_points"`: the log-likelihood of the fit, and the number of
          counts it used.
        - `"status"`: `0` for a fit; `1` for fewer than `min_points` counts, `2` if all counts
          are equal, `3` if EM failed. `"status_codes"` maps the names of the codes to them.
        - `"fit_params"`: the parameters of the fit; `"guide_names"`: the names, or `None`.
        - `"table"`: with `return_table=True`, a `pandas.DataFrame` of these values, indexed by
          guide.

    Raises
    ------
    ValueError
        If `guide_names` does not have one name per guide, or `X` is a view of a backed object; if
        `layer` is not in `X.layers`.

    See Also
    --------
    - [`derive_guide_thresholds`][actionet.derive_guide_thresholds]: Thresholds from the fit.
    - [`sweep_guide_thresholds`][actionet.sweep_guide_thresholds]: Thresholds for several
      quantiles.
    - [`guide_call_gmm`][actionet.guide_call_gmm]: Fit, derive thresholds and call guides in one
      step.
    """
    resolved = _resolve_input(
        X,
        layer=layer,
        backed_chunk_size=backed_chunk_size,
        n_threads=n_threads,
        context="fit_guides_gmm",
        guide_names=guide_names,
    )
    try:
        fits = _fit_from_resolved(
            resolved,
            min_points=min_points,
            min_counts=min_counts,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            sigma_floor=sigma_floor,
            apply_log10p1=apply_log10p1,
            seed=seed,
            n_threads=n_threads,
            backed_chunk_guides=backed_chunk_guides,
        )

        fits = _dress_fit_result(
            fits, resolved,
            apply_log10p1=apply_log10p1,
            min_points=min_points, min_counts=min_counts,
            n_init=n_init, max_iter=max_iter, tol=tol,
            sigma_floor=sigma_floor, seed=seed,
            n_threads=n_threads, backed_chunk_guides=backed_chunk_guides,
        )

        if not return_table:
            fits.pop("table", None)

        return fits
    finally:
        _cleanup_resolved(resolved)


def derive_guide_thresholds(
    fits: dict,
    *,
    method: ThresholdMethod = "quantile",
    bg_quantile: float = 0.99,
    fg_quantile: float = 0.01,
    valley_grid_size: int = 256,
    output_scale: ThresholdScale = "raw",
    return_table: bool = True,
) -> dict:
    """Compute a background and a foreground threshold for each guide from its fit.

    [`guide_call_gmm`][actionet.guide_call_gmm] calls a cell for a guide where its count is
    above a threshold. No fit is repeated, so several methods can be tried on one fit.

    Parameters
    ----------
    fits : dict
        The fit, from [`fit_guides_gmm`][actionet.fit_guides_gmm].
    method : str
        How the thresholds are set:

        - `"quantile"`: the background threshold is the `bg_quantile` quantile of the
          background component, the foreground threshold the `fg_quantile` quantile of the
          foreground component.
        - `"equal_density"`: both are the point between the two means where the weighted
          components are equally dense.
        - `"valley"`: both are the minimum of the mixture density between the two means, on a
          grid.
    bg_quantile : float
        Quantile of the background component for `method="quantile"`, in `(0, 1)`.
    fg_quantile : float
        Quantile of the foreground component for `method="quantile"`, in `(0, 1)`.
    valley_grid_size : int
        Number of grid points between the two means for `method="valley"` (`3` if smaller).
    output_scale : str
        Scale of the thresholds: `"raw"` for counts, or `"transformed"` for the scale of the
        fit (`log10(1 + count)` if it was fit with `apply_log10p1=True`).
    return_table : bool
        Add the table `"table"` to the result.

    Returns
    -------
    dict
        - `"background"`, `"foreground"`: the thresholds, one per guide; `NaN` for a guide
          without a fit (`status` not `0`).
        - `"method"`, `"scale"`: `method` and `output_scale`.
        - `"column_names"`: the names of the columns of the table, `f"neg_{bg_quantile}"` and
          `f"pos_{fg_quantile}"` for `"quantile"`, otherwise `"background"` and `"foreground"`.
        - `"table"`: with `return_table=True`, a `pandas.DataFrame` of the thresholds, indexed
          by guide.

    Raises
    ------
    ValueError
        For an unknown `method` or `output_scale`, or with `method="quantile"` a quantile
        outside `(0, 1)`.

    See Also
    --------
    - [`sweep_guide_thresholds`][actionet.sweep_guide_thresholds]: Quantile thresholds for
      several quantiles.
    - [`guide_call_gmm`][actionet.guide_call_gmm]: Call guides with these thresholds.
    """
    weights = np.asarray(fits["weights"], dtype=np.float64)
    means = np.asarray(fits["means"], dtype=np.float64)
    sigma = np.asarray(fits["sigma"], dtype=np.float64)
    status = np.asarray(fits["status"], dtype=np.int32)

    if method == "quantile":
        out = _core.derive_guide_thresholds_quantile(
            weights, means, sigma, status, bg_quantile=bg_quantile, fg_quantile=fg_quantile
        )
        bg_name = _fmt_quantile_label("neg", float(bg_quantile))
        fg_name = _fmt_quantile_label("pos", float(fg_quantile))
    elif method == "equal_density":
        out = _core.derive_guide_thresholds_equal_density(weights, means, sigma, status)
        bg_name = "background"
        fg_name = "foreground"
    elif method == "valley":
        out = _core.derive_guide_thresholds_valley(
            weights, means, sigma, status, grid_size=int(valley_grid_size)
        )
        bg_name = "background"
        fg_name = "foreground"
    else:
        raise ValueError("method must be one of {'quantile', 'equal_density', 'valley'}")

    background = np.asarray(out["background"], dtype=np.float64)
    foreground = np.asarray(out["foreground"], dtype=np.float64)

    apply_log10p1 = _fit_uses_log10p1(fits)
    if output_scale == "raw":
        background_out = _transform_to_raw(background, apply_log10p1=apply_log10p1)
        foreground_out = _transform_to_raw(foreground, apply_log10p1=apply_log10p1)
    elif output_scale == "transformed":
        background_out = background
        foreground_out = foreground
    else:
        raise ValueError("output_scale must be 'raw' or 'transformed'")

    result = {
        "background": background_out,
        "foreground": foreground_out,
        "method": method,
        "scale": output_scale,
        "column_names": (bg_name, fg_name),
    }

    if return_table:
        guide_names = fits.get("guide_names")
        guide_index = pd.Index(guide_names, name="guide") if guide_names is not None else None
        result["table"] = pd.DataFrame(
            {bg_name: background_out, fg_name: foreground_out},
            index=guide_index,
        )

    return result


def sweep_guide_thresholds(
    fits: dict,
    *,
    bg_quantiles: ArrayLike1D,
    fg_quantiles: ArrayLike1D,
    output_scale: ThresholdScale = "raw",
    return_tables: bool = False,
) -> dict:
    """Compute the quantile thresholds of each guide for several quantiles from its fit.

    Each column is the threshold of
    [`derive_guide_thresholds`][actionet.derive_guide_thresholds] with `method="quantile"` for
    one quantile. No fit is repeated.

    Parameters
    ----------
    fits : dict
        The fit, from [`fit_guides_gmm`][actionet.fit_guides_gmm].
    bg_quantiles : array_like
        Quantiles of the background component, each in `(0, 1)`.
    fg_quantiles : array_like
        Quantiles of the foreground component, each in `(0, 1)`.
    output_scale : str
        Scale of the thresholds: `"raw"` for counts, or `"transformed"` for the scale of the
        fit (`log10(1 + count)` if it was fit with `apply_log10p1=True`).
    return_tables : bool
        Add the tables `"background_table"` and `"foreground_table"` to the result.

    Returns
    -------
    dict
        - `"background"`: the background thresholds, guides x `len(bg_quantiles)`;
          `"foreground"`: the foreground thresholds, guides x `len(fg_quantiles)`. `NaN` for a
          guide without a fit (`status` not `0`).
        - `"bg_quantiles"`, `"fg_quantiles"`: the quantiles, as arrays.
        - `"background_labels"`, `"foreground_labels"`: a label for each quantile,
          `f"neg_{q}"` and `f"pos_{q}"`.
        - `"scale"`: `output_scale`.
        - `"background_table"`, `"foreground_table"`: with `return_tables=True`, the thresholds
          as `pandas.DataFrame`s, indexed by guide, with the labels as columns.

    Raises
    ------
    ValueError
        For an unknown `output_scale`, or a quantile outside `(0, 1)`.

    See Also
    --------
    - [`derive_guide_thresholds`][actionet.derive_guide_thresholds]: Thresholds for one quantile
      or another method.
    """
    weights = np.asarray(fits["weights"], dtype=np.float64)
    means = np.asarray(fits["means"], dtype=np.float64)
    sigma = np.asarray(fits["sigma"], dtype=np.float64)
    status = np.asarray(fits["status"], dtype=np.int32)

    bg_q = _as_float64_1d(bg_quantiles, name="bg_quantiles")
    fg_q = _as_float64_1d(fg_quantiles, name="fg_quantiles")

    out = _core.sweep_guide_thresholds_quantile(weights, means, sigma, status, bg_q, fg_q)
    background = np.asarray(out["background"], dtype=np.float64)
    foreground = np.asarray(out["foreground"], dtype=np.float64)

    apply_log10p1 = _fit_uses_log10p1(fits)
    if output_scale == "raw":
        background_out = _transform_to_raw(background, apply_log10p1=apply_log10p1)
        foreground_out = _transform_to_raw(foreground, apply_log10p1=apply_log10p1)
    elif output_scale == "transformed":
        background_out = background
        foreground_out = foreground
    else:
        raise ValueError("output_scale must be 'raw' or 'transformed'")

    bg_labels = [_fmt_quantile_label("neg", float(q)) for q in bg_q]
    fg_labels = [_fmt_quantile_label("pos", float(q)) for q in fg_q]
    result = {
        "background": background_out,
        "foreground": foreground_out,
        "bg_quantiles": bg_q,
        "fg_quantiles": fg_q,
        "background_labels": bg_labels,
        "foreground_labels": fg_labels,
        "scale": output_scale,
    }

    if return_tables:
        guide_names = fits.get("guide_names")
        guide_index = pd.Index(guide_names, name="guide") if guide_names is not None else None
        result["background_table"] = pd.DataFrame(background_out, columns=bg_labels, index=guide_index)
        result["foreground_table"] = pd.DataFrame(foreground_out, columns=fg_labels, index=guide_index)

    return result


def guide_call_gmm(
    X: AnnData | sp.spmatrix | np.ndarray | Any,
    *,
    layer: str | None = None,
    guide_names: Sequence[str] | None = None,
    method: ThresholdMethod = "quantile",
    bg_quantile: float = 0.99,
    fg_quantile: float = 0.01,
    valley_grid_size: int = 256,
    background_thresholds: ArrayLike1D | None = None,
    foreground_thresholds: ArrayLike1D | None = None,
    threshold_scale: ThresholdScale = "raw",
    result_mode: ResultMode = "auto",
    return_fits: bool = False,
    min_points: int = 5,
    min_counts: float = 10.0,
    n_init: int = 8,
    max_iter: int = 200,
    tol: float = 1e-6,
    sigma_floor: float = 1e-3,
    apply_log10p1: bool = True,
    seed: int = 0,
    n_threads: int = 0,
    backed_chunk_size: int = 8192,
    backed_chunk_guides: int = 512,
) -> dict:
    """Call the guides of each cell: fit each guide, derive its thresholds and apply them.

    The fit is that of [`fit_guides_gmm`][actionet.fit_guides_gmm], the thresholds those of
    [`derive_guide_thresholds`][actionet.derive_guide_thresholds], and a cell is called for a
    guide where its count is above a threshold. Thresholds passed as `background_thresholds`
    and `foreground_thresholds` replace the derived ones, and with both no fit is needed
    ([the workflow][typical-fit-first-workflow]).

    Parameters
    ----------
    X : AnnData or scipy.sparse matrix or numpy.ndarray or backed operator
        Counts, cells x guides: an `AnnData` in memory or backed, a matrix, or an operator from
        [`open_backed_operator_for`][actionet.io.open_backed_operator_for].
    layer : str or None
        Layer of an `AnnData` to use. `None` uses its `X`. A layer of a backed object is used as
        it is in memory ([layers of a backed object][layers-of-a-backed-object]).
    guide_names : list of str or None
        Name of each guide, for the tables. `None` uses the `var_names` of an `AnnData`, and
        positions otherwise.
    method : str
        How the thresholds are derived: `"quantile"`, `"equal_density"` or `"valley"`, as in
        [`derive_guide_thresholds`][actionet.derive_guide_thresholds].
    bg_quantile : float
        Quantile of the background component for `method="quantile"`, in `(0, 1)`.
    fg_quantile : float
        Quantile of the foreground component for `method="quantile"`, in `(0, 1)`.
    valley_grid_size : int
        Number of grid points between the two means for `method="valley"` (`3` if smaller).
    background_thresholds : array_like or None
        Background threshold of each guide, instead of a derived one. If only one of the two
        kinds is given, the other is derived from the fit.
    foreground_thresholds : array_like or None
        Foreground threshold of each guide, instead of a derived one.
    threshold_scale : str
        Scale of the given thresholds: `"raw"` for counts, or `"transformed"` for
        `log10(1 + count)` with `apply_log10p1=True`.
    result_mode : str
        Whether the result includes the fit (`"fits"`): `"full"` always, fitting also with given
        thresholds; `"simple"` only with `return_fits=True`; `"auto"` unless both thresholds are
        given, and always with `return_fits=True`.
    return_fits : bool
        Include the fit in the result, fitting also with given thresholds.
    min_points : int
        Fewest counts that a guide needs for a fit (`2` if smaller).
    min_counts : float
        Smallest count that enters the fit. Unstored zeros never do.
    n_init : int
        Number of random starts of EM for each guide; the start with the highest log-likelihood
        is kept.
    max_iter : int
        Most EM iterations of a start.
    tol : float
        EM stops when the log-likelihood changes by at most this fraction in an iteration.
    sigma_floor : float
        Smallest shared standard deviation, in the scale of the fit (`1e-8` if smaller).
    apply_log10p1 : bool
        Fit `log10(1 + count)` instead of the counts.
    seed : int
        Seed of the random starts. Results do not depend on `n_threads` or
        `backed_chunk_guides`.
    n_threads : int
        Number of threads. `0` uses all OpenMP threads.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    backed_chunk_guides : int
        Number of guides read at a time from a backed file, for the fit and for the calls.

    Returns
    -------
    dict
        - `"assignments"`: the calls, two cells x guides `scipy.sparse.csc_matrix` of ones:
          `"background"` where the count is above the background threshold, `"foreground"`
          where it is above the foreground threshold. A guide without a threshold (`NaN`) has
          no calls.
        - `"thresholds"`: a `pandas.DataFrame` of the thresholds in counts, indexed by guide,
          with the columns of [`derive_guide_thresholds`][actionet.derive_guide_thresholds], or
          `"background"` and `"foreground"` if any threshold is given.
        - `"threshold_arrays"`: the thresholds in counts, as arrays `"background"` and
          `"foreground"`.
        - `"metadata"`: the settings of the run, among them `threshold_method` (`"explicit"` if
          both thresholds are given), `fit_performed`, and `result_mode`, where `"auto"` is
          reported as `"full"` if the result includes the fit and `"simple"` otherwise.
        - `"fits"`: the fit, as [`fit_guides_gmm`][actionet.fit_guides_gmm] returns it, if
          `result_mode` and `return_fits` include it.

    Raises
    ------
    ValueError
        For an unknown `method`, `threshold_scale` or `result_mode`, or with `method="quantile"` a
        quantile outside `(0, 1)`, even if both thresholds are given; if `guide_names` or a
        threshold array does not have one value per guide; if `X` is a view of a backed object;
        if `layer` is not in `X.layers`.

    See Also
    --------
    - [`fit_guides_gmm`][actionet.fit_guides_gmm]: Fit once, to derive thresholds several times.
    - [`derive_guide_thresholds`][actionet.derive_guide_thresholds]: Thresholds from a fit.

    Examples
    --------
    >>> import actionet as an
    >>> calls = an.guide_call_gmm(adata)  # adata: cells x guides counts
    >>> calls["assignments"]["foreground"]  # cells x guides, 1 where a guide is called
    >>> calls["thresholds"].head()
    """
    mode = str(result_mode).lower()
    if mode not in {"auto", "full", "simple"}:
        raise ValueError("result_mode must be one of {'auto', 'full', 'simple'}")
    if threshold_scale not in ("raw", "transformed"):
        raise ValueError("threshold_scale must be 'raw' or 'transformed'")
    # Checked before the fit, and also when both thresholds are given and no threshold is derived.
    if method not in ("quantile", "equal_density", "valley"):
        raise ValueError("method must be one of {'quantile', 'equal_density', 'valley'}")
    if method == "quantile":
        for name, q in (("bg_quantile", bg_quantile), ("fg_quantile", fg_quantile)):
            if not 0.0 < float(q) < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")

    resolved = _resolve_input(
        X,
        layer=layer,
        backed_chunk_size=backed_chunk_size,
        n_threads=n_threads,
        context="guide_call_gmm",
        guide_names=guide_names,
    )
    try:
        given = {"background": background_thresholds, "foreground": foreground_thresholds}
        explicit_thresholds = all(values is not None for values in given.values())

        bg_raw: np.ndarray | None = None
        fg_raw: np.ndarray | None = None
        threshold_table: pd.DataFrame | None = None

        given_raw: dict[str, np.ndarray] = {}
        for kind, values in given.items():
            if values is None:
                continue
            values = _as_float64_1d(values, name=f"{kind}_thresholds", expected_len=resolved.n_guides)
            if threshold_scale == "transformed":
                values = _transform_to_raw(values, apply_log10p1=apply_log10p1)
            given_raw[kind] = values
        bg_raw, fg_raw = given_raw.get("background"), given_raw.get("foreground")

        needs_fit = True
        if explicit_thresholds and mode in {"auto", "simple"} and not return_fits:
            needs_fit = False

        fits: dict | None = None
        if needs_fit:
            raw_fits = _fit_from_resolved(
                resolved,
                min_points=min_points,
                min_counts=min_counts,
                n_init=n_init,
                max_iter=max_iter,
                tol=tol,
                sigma_floor=sigma_floor,
                apply_log10p1=apply_log10p1,
                seed=seed,
                n_threads=n_threads,
                backed_chunk_guides=backed_chunk_guides,
            )
            fits = _dress_fit_result(
                raw_fits,
                resolved,
                apply_log10p1=apply_log10p1,
                min_points=min_points,
                min_counts=min_counts,
                n_init=n_init,
                max_iter=max_iter,
                tol=tol,
                sigma_floor=sigma_floor,
                seed=seed,
                n_threads=n_threads,
                backed_chunk_guides=backed_chunk_guides,
            )

        if bg_raw is None or fg_raw is None:
            if fits is None:
                raise RuntimeError("Internal error: thresholds not provided and fits not available")
            derived = derive_guide_thresholds(
                fits,
                method=method,
                bg_quantile=bg_quantile,
                fg_quantile=fg_quantile,
                valley_grid_size=valley_grid_size,
                output_scale="raw",
                return_table=True,
            )
            if bg_raw is None:
                bg_raw = np.asarray(derived["background"], dtype=np.float64)
            if fg_raw is None:
                fg_raw = np.asarray(derived["foreground"], dtype=np.float64)
            threshold_table = derived.get("table")
        if given_raw:
            guide_index = pd.Index(resolved.guide_names, name="guide") if resolved.guide_names is not None else None
            threshold_table = pd.DataFrame({"background": bg_raw, "foreground": fg_raw}, index=guide_index)

        assignments = _apply_from_resolved(
            resolved,
            background_thresholds_raw=bg_raw,
            foreground_thresholds_raw=fg_raw,
            backed_chunk_guides=backed_chunk_guides,
            n_threads=n_threads,
        )

        include_fits = fits is not None and (
            mode == "full" or return_fits or (mode == "auto" and not explicit_thresholds)
        )
        # "auto" is reported as the mode it resolved to: "full" if the result includes the fit.
        final_mode = ("full" if include_fits else "simple") if mode == "auto" else mode

        out = {
            "thresholds": threshold_table,
            "threshold_arrays": {
                "background": bg_raw,
                "foreground": fg_raw,
            },
            "assignments": {
                "background": assignments["background"],
                "foreground": assignments["foreground"],
            },
            "metadata": {
                "result_mode": final_mode,
                "explicit_thresholds": bool(explicit_thresholds),
                "threshold_method": method if not explicit_thresholds else "explicit",
                "threshold_scale": "raw",
                "n_guides": int(resolved.n_guides),
                "n_threads": int(n_threads),
                "apply_log10p1": bool(apply_log10p1),
                "fit_performed": bool(fits is not None),
            },
        }

        if include_fits:
            out["fits"] = fits

        return out
    finally:
        _cleanup_resolved(resolved)
