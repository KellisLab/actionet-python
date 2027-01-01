"""Reusable lazy-transform object and helpers for backed operators."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Optional

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from .matrix_source import MatrixSource
from .operator import _backed_group_path


class LazyTransform:
    """Log-normalization of a backed `X`, applied to each value as it is read from the file.

    Passed as `lazy_transform` to a function such as [`reduce_kernel`][actionet.reduce_kernel],
    it makes the function compute on `log1p(x * target_sum / s) / ln(log_base)` for every value
    `x` of a cell whose values in the file sum to `s`, without a normalized copy of the matrix.
    Zeros stay zero. Creating the transform reads the file once, for the sums of the cells.

    [`create_lazy_transform`][actionet.create_lazy_transform] creates one as well, and can record
    its parameters in `adata.uns`. The parameters `target_sum`, `log_base`, `pseudocount` and
    `key` are attributes of the same names.

    Parameters
    ----------
    adata : AnnData
        A backed object, not a view. Its `X` is used; layers are not supported.
    target_sum : float
        Sum of the values of every cell after scaling.
    log_base : float or None
        Base of the logarithm. `None` uses the natural logarithm.
    pseudocount : float
        Added before the logarithm. Only `1` is supported.
    key : str or None
        Name of the transform, recorded as `lazy_transform_key` in the `uns` parameter records
        of the reductions and corrections computed with it.
    backed_chunk_size : int
        Largest number of rows read at a time to sum the cells of a dense matrix. A sparse
        matrix is summed in one pass over its stored values.
    validation_samples : int
        Number of cells, evenly spaced, whose sums are checked against the file each time the
        transform is used.

    Attributes
    ----------
    row_scale_factors : numpy.ndarray
        Factor of each cell, `target_sum` divided by its sum (`0` for a cell whose sum is `0`).

    Raises
    ------
    ValueError
        If `adata` is not backed; if `target_sum` or `log_base` is not positive, `log_base` is
        `1`, or `pseudocount` is not `1`.

    Notes
    -----
    Results agree with those on the same data normalized by
    [`normalize_anndata`][actionet.normalize_anndata] with `dtype_out="float64"`, up to rounding
    ([lazy transforms][lazy-transforms]).

    A transform belongs to the matrix it was created for. A function that uses it raises
    `ValueError` for the matrix of another file, if the matrix now has another shape, dtype or
    number of stored values (after a subset, for example), or if the sums of the sampled cells
    changed (after [`normalize_anndata`][actionet.normalize_anndata], for example). A change of
    other cells only is not detected: create a new transform after `X` changed.
    """

    def __init__(
        self,
        adata: AnnData,
        *,
        target_sum: float = 1e4,
        log_base: Optional[float] = None,
        pseudocount: float = 1.0,
        key: Optional[str] = None,
        backed_chunk_size: int = 8192,
        validation_samples: int = 16,
    ) -> None:
        if int(backed_chunk_size) <= 0:
            raise ValueError("`backed_chunk_size` must be > 0.")
        if int(validation_samples) <= 0:
            raise ValueError("`validation_samples` must be > 0.")

        _validate_lazy_transform_params(
            lazy_target_sum=target_sum,
            lazy_log_base=log_base,
            lazy_pseudocount=pseudocount,
        )

        source = MatrixSource(adata, layer=None)
        if not source.is_backed:
            raise ValueError(
                "Lazy logcount transform is supported only for backed AnnData inputs."
            )
        if adata.is_view:
            raise ValueError(
                "A lazy transform cannot be created for a view of a backed AnnData: no function reads a "
                "view with it. Subset the file with subset_anndata(), or make the view an object of its "
                "own with materialize_backed()."
            )

        chunk_size = int(max(1, backed_chunk_size))
        row_sums = source.row_sums(chunk_size=chunk_size)
        row_scale_factors = np.divide(
            float(target_sum),
            row_sums,
            out=np.zeros_like(row_sums, dtype=np.float64),
            where=row_sums > 0,
        )

        sample_indices = _sample_row_indices(source.n_obs, max_samples=validation_samples)
        sample_row_sums = np.asarray(row_sums[sample_indices], dtype=np.float64)

        self.target_sum = float(target_sum)
        self.log_base = None if log_base is None else float(log_base)
        self.pseudocount = float(pseudocount)
        self.key = None if key is None else str(key)

        # Operator parameters are materialized once during initialization.
        self.row_scale_factors = np.ascontiguousarray(row_scale_factors, dtype=np.float64)
        self._apply_log1p = True
        self._log_scale = 1.0 if self.log_base is None else float(1.0 / np.log(self.log_base))

        # Validation state used by downstream operators.
        # Always "/X": LazyTransform is restricted to .X (AnnData backed limitation).
        self.source_group_path = _backed_group_path(None)
        self.source_shape = (int(source.n_obs), int(source.n_vars))
        self.matrix_fingerprint = _matrix_fingerprint(source)
        self.validation_row_indices = np.ascontiguousarray(sample_indices, dtype=np.int64)
        self.validation_row_sums = np.ascontiguousarray(sample_row_sums, dtype=np.float64)


def create_lazy_transform(
    adata: AnnData,
    *,
    target_sum: float = 1e4,
    log_base: Optional[float] = None,
    pseudocount: float = 1.0,
    key_added: Optional[str] = None,
    backed_chunk_size: int = 8192,
    validation_samples: int = 16,
) -> "LazyTransform":
    """Create a log-normalization of a backed `X` that is applied as the matrix is read.

    Pass the result as `lazy_transform` to the functions that take one, such as
    [`reduce_kernel`][actionet.reduce_kernel] and [`run_svd`][actionet.run_svd]: they then compute
    on `log1p(x * target_sum / s) / ln(log_base)` for every value `x` of a cell whose values in
    the file sum to `s`, without a normalized copy of the matrix. Creating the transform reads the
    file once, for the sums of the cells. See [`LazyTransform`][actionet.LazyTransform].

    Parameters
    ----------
    adata : AnnData
        A backed object, not a view. Its `X` is used; layers are not supported.
    target_sum : float
        Sum of the values of every cell after scaling.
    log_base : float or None
        Base of the logarithm. `None` uses the natural logarithm.
    pseudocount : float
        Added before the logarithm. Only `1` is supported.
    key_added : str or None
        Key in `adata.uns` for the parameters of the transform (see Returns). It is also
        recorded as `lazy_transform_key` in the `uns` parameter records of the reductions and
        corrections computed with it. `None` writes nothing.
    backed_chunk_size : int
        Largest number of rows read at a time to sum the cells of a dense matrix. A sparse
        matrix is summed in one pass over its stored values.
    validation_samples : int
        Number of cells, evenly spaced, whose sums are checked against the file each time the
        transform is used.

    Returns
    -------
    LazyTransform
        The transform. With `key_added`, `adata.uns[key_added]` is set to a dict of the arguments
        `target_sum`, `log_base`, `pseudocount`, `backed_chunk_size` and `validation_samples`,
        and a description of the matrix, `source_fingerprint`. It is set on the object only and
        reaches the file with the next rewrite, such as a stored result or
        [`checkpoint_backed`][actionet.checkpoint_backed].

    Raises
    ------
    ValueError
        If `adata` is not backed; if `target_sum` or `log_base` is not positive, `log_base` is
        `1`, or `pseudocount` is not `1`.

    See Also
    --------
    - [`normalize_anndata`][actionet.normalize_anndata]: Normalize the matrix and store the result.

    Notes
    -----
    A transform belongs to the matrix it was created for. A function that uses it raises
    `ValueError` for the matrix of another file, if the matrix now has another shape, dtype or
    number of stored values (after a subset, for example), or if the sums of the sampled cells
    changed (after [`normalize_anndata`][actionet.normalize_anndata], for example). A change of
    other cells only is not detected: create a new transform after `X` changed.

    The transform is not saved: in a new session, create it again, with the arguments recorded
    in `adata.uns[key_added]`.

    Examples
    --------
    >>> import anndata as ad
    >>> import actionet as an
    >>> adata = ad.read_h5ad("counts.h5ad", backed="r+")
    >>> lazy = an.create_lazy_transform(adata)
    >>> an.reduce_kernel(adata, n_components=30, lazy_transform=lazy)
    """
    transform = LazyTransform(
        adata,
        target_sum=target_sum,
        log_base=log_base,
        pseudocount=pseudocount,
        key=key_added,
        backed_chunk_size=backed_chunk_size,
        validation_samples=validation_samples,
    )
    if key_added is not None:
        # Only the arguments go into uns: the transform object cannot be written to an h5ad file.
        # They are assigned to the object; a backed file gets them with its next rewrite.
        adata.uns[key_added] = {
            "target_sum": float(target_sum),
            "log_base": None if log_base is None else float(log_base),
            "pseudocount": float(pseudocount),
            "backed_chunk_size": int(backed_chunk_size),
            "validation_samples": int(validation_samples),
            "source_fingerprint": dict(transform.matrix_fingerprint),
        }
    return transform


def _validate_lazy_transform(
    lazy_transform: Optional["LazyTransform"],
    *,
    layer: Optional[str],
    source: "MatrixSource",
) -> None:
    """Consolidated pre-flight validation for a :class:`LazyTransform` argument.

    This is the single validation point for the ``lazy_transform`` parameter
    across all downstream functions.  Call it **before** any expensive
    operation (operator construction, I/O, etc.).

    Does nothing when ``lazy_transform`` is ``None``.

    Raises
    ------
    ValueError
        If ``layer`` is not ``None`` (LazyTransform only supports ``.X``).
    ValueError
        If the AnnData source is not in backed mode.
    """
    if lazy_transform is None:
        return

    if not isinstance(lazy_transform, LazyTransform):
        raise TypeError(
            "`lazy_transform` must be a LazyTransform instance or None."
        )

    if layer is not None:
        raise ValueError(
            "`lazy_transform` is restricted to .X: it is applied while the matrix is streamed, "
            "and AnnData holds the layers of a backed object in memory. Pass `layer=None` (or "
            "omit `layer`) when using `lazy_transform`."
        )

    if not source.is_backed:
        raise ValueError(
            "Lazy logcount transform is supported only for backed AnnData inputs."
        )


def _validate_lazy_transform_params(
    *,
    lazy_target_sum: float,
    lazy_log_base: Optional[float],
    lazy_pseudocount: float,
) -> None:
    if lazy_target_sum <= 0:
        raise ValueError("`lazy_target_sum` must be > 0 when `lazy_logcounts=True`.")
    if lazy_log_base is not None:
        if lazy_log_base <= 0:
            raise ValueError("`lazy_log_base` must be > 0 when provided.")
        if np.isclose(lazy_log_base, 1.0):
            raise ValueError("`lazy_log_base` cannot be 1.0.")
    if lazy_pseudocount <= 0:
        raise ValueError("`lazy_pseudocount` must be > 0 when `lazy_logcounts=True`.")
    if not np.isclose(lazy_pseudocount, 1.0):
        raise ValueError(
            "Stage-1 lazy logcounts currently supports only `lazy_pseudocount=1.0`."
        )


def _matrix_nnz(source: MatrixSource) -> Optional[int]:
    matrix = source.matrix

    if sp.issparse(matrix):
        return int(matrix.nnz)

    nnz = getattr(matrix, "nnz", None)
    if nnz is not None:
        try:
            return int(nnz)
        except Exception:
            pass

    group = getattr(matrix, "group", None)
    if group is not None:
        try:
            if "indptr" in group:
                indptr = group["indptr"]
                return int(indptr[-1])
        except Exception:
            pass

    return None


def _matrix_dtype(source: MatrixSource) -> str:
    matrix = source.matrix
    dtype = getattr(matrix, "dtype", None)
    if dtype is None:
        return "unknown"
    try:
        return str(np.dtype(dtype))
    except Exception:
        return str(dtype)


def _matrix_fingerprint(source: MatrixSource) -> dict[str, Any]:
    file_path = os.path.realpath(str(source.adata.filename))
    payload: dict[str, Any] = {
        "file_path": file_path,
        "group_path": _backed_group_path(source.layer),
        "shape": [int(source.n_obs), int(source.n_vars)],
        "is_sparse": bool(source.is_sparse),
        "dtype": _matrix_dtype(source),
    }
    nnz = _matrix_nnz(source)
    if nnz is not None:
        payload["nnz"] = int(nnz)
    return payload


def _sample_row_indices(n_obs: int, max_samples: int = 16) -> np.ndarray:
    sample_n = int(min(max_samples, max(n_obs, 0)))
    if sample_n <= 0:
        return np.zeros(0, dtype=np.int64)
    if sample_n == n_obs:
        return np.arange(n_obs, dtype=np.int64)
    return np.unique(np.linspace(0, n_obs - 1, num=sample_n, dtype=np.int64))


def _lazy_params_for_metadata(
    lazy_transform: Optional[LazyTransform],
) -> dict[str, Any]:
    if lazy_transform is None:
        return {"lazy_logcounts": False}

    payload: dict[str, Any] = {
        "lazy_logcounts": True,
        "lazy_target_sum": float(lazy_transform.target_sum),
        "lazy_pseudocount": float(lazy_transform.pseudocount),
        "lazy_log_base_mode": "natural" if lazy_transform.log_base is None else "numeric",
        "lazy_apply_log1p": bool(lazy_transform._apply_log1p),
        "lazy_log_scale": float(lazy_transform._log_scale),
    }
    if lazy_transform.log_base is not None:
        payload["lazy_log_base"] = float(lazy_transform.log_base)
    if lazy_transform.key is not None:
        payload["lazy_transform_key"] = str(lazy_transform.key)
    if lazy_transform.matrix_fingerprint is not None:
        payload["lazy_matrix_fingerprint"] = dict(lazy_transform.matrix_fingerprint)
        payload["lazy_transform_fingerprint"] = hashlib.sha256(
            json.dumps(lazy_transform.matrix_fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]
    return payload


def _resolve_lazy_backed_transform(
    source: MatrixSource,
    *,
    lazy_transform: Optional[LazyTransform],
) -> tuple[Optional[np.ndarray], bool, float]:
    """Validate a pre-resolved :class:`LazyTransform` against the current source.

    Callers must already have called :func:`_validate_lazy_transform`
    (which enforces the ``layer=None`` and ``is_backed`` preconditions)
    before reaching this function.
    """
    if lazy_transform is None:
        return None, False, 1.0

    if not (
        lazy_transform.row_scale_factors is not None
        and lazy_transform.matrix_fingerprint is not None
        and lazy_transform.source_shape is not None
        and lazy_transform.source_group_path is not None
        and lazy_transform.validation_row_indices is not None
        and lazy_transform.validation_row_sums is not None
    ):
        raise ValueError(
            "Lazy transform is not initialized. Recreate it with "
            "`create_lazy_transform(backed_adata, ...)`."
        )

    current_group_path = _backed_group_path(source.layer)
    if lazy_transform.source_group_path != current_group_path:
        raise ValueError(
            "Lazy transform source mismatch: requested matrix path "
            f"'{current_group_path}' but transform targets "
            f"'{lazy_transform.source_group_path}'. Recreate the lazy transform "
            "for this source layer."
        )

    shape = (int(source.n_obs), int(source.n_vars))
    if lazy_transform.source_shape != shape:
        raise ValueError(
            "Lazy transform shape mismatch: current source has shape "
            f"{shape}, but transform was initialized with "
            f"{lazy_transform.source_shape}. Recreate the lazy transform."
        )

    current_fingerprint = _matrix_fingerprint(source)
    if current_fingerprint != lazy_transform.matrix_fingerprint:
        raise ValueError(
            "Lazy transform fingerprint mismatch: source matrix metadata changed "
            "since transform initialization. Recreate the lazy transform."
        )

    row_scale_factors = np.asarray(lazy_transform.row_scale_factors, dtype=np.float64)
    if row_scale_factors.ndim != 1 or row_scale_factors.shape[0] != source.n_obs:
        raise ValueError(
            "Lazy transform row scales are invalid for the current source shape. "
            "Recreate the lazy transform."
        )

    # The sampled row sums are compared on every use: a change of the values that keeps shape,
    # dtype and nnz (normalize_anndata in place) passes the fingerprint, and the stale row scales
    # would be applied without an error. Reading the sampled rows costs little next to a solve.
    indices = np.asarray(lazy_transform.validation_row_indices, dtype=np.int64)
    expected = np.asarray(lazy_transform.validation_row_sums, dtype=np.float64)
    if indices.size != expected.size:
        raise ValueError(
            "Lazy transform validation state is corrupt (sample index/row-sum size mismatch). "
            "Recreate the lazy transform."
        )
    if indices.size > 0:
        observed = source.row_sums(row_indices=indices)
        if not np.allclose(observed, expected, rtol=1e-8, atol=1e-8):
            raise ValueError(
                "Lazy transform validation failed: sampled source rows changed since "
                "transform initialization. Recreate the lazy transform."
            )

    return (
        np.ascontiguousarray(row_scale_factors, dtype=np.float64),
        bool(lazy_transform._apply_log1p),
        float(lazy_transform._log_scale),
    )
