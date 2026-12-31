"""Structural rewrites of backed AnnData files (subset, materialize).

- :func:`subset_backed_inplace` — the only safe way to shrink a backed
  AnnData object; atomically rewrites the backing HDF5 file with only the
  selected rows and columns, and selects the content of the object with it.
- :func:`materialize_backed` — turn a backed view (created by e.g.
  ``adata[1:1000, :]``) into a proper backed AnnData that is no longer a
  view.

Both use :func:`actionet.io.rewrite.run_rewrite`.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
from anndata import AnnData

from .backed_adapter import attach_values, backed_view_selection
from .chunking import (
    DEFAULT_BACKED_WRITE_CHUNK_SIZE,
    validate_chunk_size,
)
from .object_writer import copy_value
from .persist import _ensure_backed_writable, is_backed_adata
from .python_writers import _is_identity_index
from .rewrite import run_rewrite


def _normalize_index_array(
    idx,
    axis_size: int,
    *,
    name: str,
    allow_negative: bool,
) -> np.ndarray:
    """Normalize bool/int selectors to validated int64 indices."""
    arr = np.asarray(idx)
    if arr.dtype == bool:
        arr = arr.ravel()
        if arr.size != axis_size:
            raise ValueError(
                f"Boolean selector for {name} has length {arr.size}, expected {axis_size}"
            )
        return np.flatnonzero(arr).astype(np.int64, copy=False)

    out = arr.astype(np.int64, copy=False).ravel()
    if out.size == 0:
        return out

    if allow_negative:
        out = out.copy()
        neg = out < 0
        if np.any(neg):
            out[neg] += int(axis_size)

    if out.min() < 0 or out.max() >= axis_size:
        raise ValueError(
            f"{name} indices are out of bounds for axis size {axis_size}"
        )
    return out


def _warn_if_duplicates(idx: np.ndarray, *, name: str) -> None:
    """Emit a warning when index arrays contain duplicates."""
    if idx.size == 0:
        return
    n_dupes = int(idx.size - np.unique(idx).size)
    if n_dupes > 0:
        warnings.warn(
            f"{name} indices contain {n_dupes} duplicate(s); "
            "rows/columns will be repeated in the output",
            UserWarning,
            stacklevel=3,
        )


def resolve_view(
    adata: AnnData,
    obs_idx: np.ndarray | None,
    var_idx: np.ndarray | None,
) -> tuple[AnnData, np.ndarray | None, np.ndarray | None]:
    """The object that owns the file, and the selectors on it. For a view they include its own selection."""
    if not adata.is_view:
        return adata, obs_idx, var_idx
    parent, view_obs, view_var = backed_view_selection(adata)
    return (
        parent,
        view_obs if obs_idx is None else view_obs[obs_idx],
        view_var if var_idx is None else view_var[var_idx],
    )


def rewrite_selection(
    adata: AnnData,
    obs_idx: np.ndarray | None = None,
    var_idx: np.ndarray | None = None,
    destination: str | os.PathLike | None = None,
    *,
    chunk_size: int,
) -> None:
    """Make a backed object the selected part of itself, in its own file (default) or in another one.

    One rewrite, for a view too. In its own file, the parent of a view becomes the selection as well:
    the file has nothing else any more.
    """
    owner, obs_idx, var_idx = resolve_view(adata, obs_idx, var_idx)
    path = os.path.realpath(owner.filename if destination is None else destination)
    in_place = path == os.path.realpath(owner.filename)
    values = run_rewrite(owner, path, rows=obs_idx, cols=var_idx, chunk_size=chunk_size,
                         keep="share" if in_place or adata is owner else "copy")
    if not in_place:
        attach_values(adata, path, values)
    elif adata is not owner:
        attach_values(adata, path, {name: copy_value(value) for name, value in values.items()})


def materialize_backed(
    adata: AnnData,
    filename: str | os.PathLike | None = None,
    *,
    backed_write_chunk_size: int = DEFAULT_BACKED_WRITE_CHUNK_SIZE,
) -> None:
    """Materialize a backed AnnData view into a standalone backed object.

    Turns a backed view (created by e.g. ``adata[1:1000, :]``) into a
    proper backed AnnData (no longer a view).

    If *adata* is already a non-view backed object this is a no-op.

    Parameters
    ----------
    adata : AnnData
        A backed AnnData view (``adata.is_view`` and ``adata.isbacked``).
    filename : path-like or None
        Destination HDF5 path.  When ``None`` (default), the parent backing
        file is atomically rewritten in place.
    backed_write_chunk_size : int, optional (default: 16384)
        Maximum rows per native transfer batch. The native byte-buffer limit
        may reduce the effective batch size. The rollback Python engine uses
        this as its historical read/write stride.

    Raises
    ------
    ValueError
        If *adata* is not backed.
    """
    backed_write_chunk_size = validate_chunk_size(
        backed_write_chunk_size,
        name="backed_write_chunk_size",
    )
    if not is_backed_adata(adata):
        raise ValueError(
            "materialize_backed requires a backed AnnData object."
        )
    if not getattr(adata, "is_view", False):
        return

    rewrite_selection(adata, destination=filename, chunk_size=backed_write_chunk_size)


def subset_backed_inplace(
    adata: AnnData,
    obs_idx: np.ndarray | None = None,
    var_idx: np.ndarray | None = None,
    *,
    backed_write_chunk_size: int = DEFAULT_BACKED_WRITE_CHUNK_SIZE,
) -> None:
    """Subset a backed AnnData in-place by rewriting the backing file.

    This is the only safe way to shrink the dimensions of a backed AnnData
    object.  The backing HDF5 is atomically rewritten with only the
    selected rows/columns, and the Python handle is refreshed so that
    in-memory metadata and the on-disk file agree on shape.

    Parameters
    ----------
    adata : AnnData
        A backed AnnData opened in ``r+`` mode.
    obs_idx : ndarray of int64 or None
        Row (cell) indices to keep.  ``None`` keeps all rows.
    var_idx : ndarray of int64 or None
        Column (feature) indices to keep.  ``None`` keeps all columns.
    backed_write_chunk_size : int, optional (default: 16384)
        Maximum rows per native transfer batch. The native byte-buffer limit
        may reduce the effective batch size. The rollback Python engine uses
        this as its historical read/write stride.

    Raises
    ------
    ValueError
        If *adata* is not backed or is read-only.
    """
    backed_write_chunk_size = validate_chunk_size(
        backed_write_chunk_size,
        name="backed_write_chunk_size",
    )
    if not is_backed_adata(adata):
        raise ValueError(
            "subset_backed_inplace requires a backed AnnData object. "
            "Open with ad.read_h5ad(path, backed='r+')."
        )
    _ensure_backed_writable(adata)

    if obs_idx is None:
        obs_idx = np.arange(adata.n_obs, dtype=np.int64)
    else:
        obs_idx = _normalize_index_array(
            obs_idx,
            adata.n_obs,
            name="obs",
            allow_negative=False,
        )
        _warn_if_duplicates(obs_idx, name="obs")

    if var_idx is None:
        var_idx = np.arange(adata.n_vars, dtype=np.int64)
    else:
        var_idx = _normalize_index_array(
            var_idx,
            adata.n_vars,
            name="var",
            allow_negative=False,
        )
        _warn_if_duplicates(var_idx, name="var")

    if obs_idx.size == 0:
        raise ValueError("obs_idx selects zero observations; empty AnnData is not supported")
    if var_idx.size == 0:
        raise ValueError("var_idx selects zero variables; empty AnnData is not supported")

    whole = _is_identity_index(obs_idx, adata.n_obs) and _is_identity_index(var_idx, adata.n_vars)
    if not whole or adata.is_view:
        rewrite_selection(adata, obs_idx, var_idx, chunk_size=backed_write_chunk_size)
