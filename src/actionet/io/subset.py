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

import numpy as np
from anndata import AnnData

from .._warnings import warn
from .backed_adapter import attach_values, backed_view_selection
from .chunking import (
    resolve_write_chunk_size,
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
        warn(
            f"{name} indices contain {n_dupes} duplicate(s); "
            "rows/columns will be repeated in the output",
            UserWarning,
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
    backed_write_chunk_size: int | None = None,
) -> None:
    """Turn a view of a backed object into a backed object of its own.

    The selection of the view is written to a file, and the view becomes a backed object on it:
    `adata.is_view` is then `False`. Functions that reject views of backed objects accept it
    ([views][backed-operators-views-shapes-and-open-errors]).

    Parameters
    ----------
    adata : AnnData
        A view of a backed object, such as `adata[mask]`. If `adata` is not a view, nothing is
        done.
    filename : str or os.PathLike or None
        File to write the selection to; the new object is opened on it with `"r+"`, and the
        parent is unchanged. `None` rewrites the file of the parent, and the parent becomes the
        same selection. Go on with one of the two: a rewrite through it makes the other outdated.
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
        at a time. `None` uses `16384`.

    Raises
    ------
    ValueError
        If `adata` is not backed, or is not a view and `filename` is given; if `filename` is `None`
        and the parent was opened read-only.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    See Also
    --------
    - [`subset_anndata`][actionet.subset_anndata]: Subset an object, backed or in memory.
    """
    backed_write_chunk_size = resolve_write_chunk_size(backed_write_chunk_size)
    if not is_backed_adata(adata):
        raise ValueError(
            "materialize_backed requires a backed AnnData object."
        )
    if not getattr(adata, "is_view", False):
        if filename is not None:
            raise ValueError(
                "materialize_backed writes the selection of a view to `filename`, but `adata` is not a view. "
                "Write a copy of an object with subset_anndata(adata, inplace=False, output_file=...)."
            )
        return

    rewrite_selection(adata, destination=filename, chunk_size=backed_write_chunk_size)


def subset_backed_inplace(
    adata: AnnData,
    obs_idx: np.ndarray | None = None,
    var_idx: np.ndarray | None = None,
    *,
    backed_write_chunk_size: int | None = None,
) -> None:
    """Subset a backed `adata` in place, rewriting its file.

    The file is rewritten with the selected cells and genes, in the order given, and `adata`
    becomes the subset. Nothing is written if the selection keeps every cell and gene in order,
    unless `adata` is a view. [`subset_anndata`][actionet.subset_anndata] does the same for
    backed and in-memory objects, and can write the subset to another file.

    Parameters
    ----------
    adata : AnnData
        A backed object opened with `backed="r+"`. For a view, the indices select from the view,
        the file of its parent is rewritten, and the parent becomes the same subset. Go on with
        one of the two: a rewrite through it makes the other outdated.
    obs_idx : array_like of int or bool or None
        Cells to keep: 0-based indices, not negative, or a boolean mask. `None` keeps all cells.
    var_idx : array_like of int or bool or None
        Genes to keep: 0-based indices, not negative, or a boolean mask. `None` keeps all genes.
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
        at a time. `None` uses `16384`.

    Raises
    ------
    ValueError
        If `adata` is not backed, or a backed `adata` was opened read-only; if an index is out of
        range, a mask does not have the length of its axis, or nothing is selected.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If an index is repeated. Its cell or gene is then repeated in the subset.
    """
    backed_write_chunk_size = resolve_write_chunk_size(backed_write_chunk_size)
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

    # Selecting everything in order writes nothing, except for a view, which is materialized.
    whole = _is_identity_index(obs_idx, adata.n_obs) and _is_identity_index(var_idx, adata.n_vars)
    if not whole or adata.is_view:
        rewrite_selection(adata, obs_idx, var_idx, chunk_size=backed_write_chunk_size)
