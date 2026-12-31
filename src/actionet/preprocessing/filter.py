"""Iterative QC filtering and axis-safe subsetting of AnnData objects."""

import contextlib
import os
from functools import partial
from typing import Callable, Union

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from ..io.persist import is_backed_adata
from ..io.python_writers import _adaptive_sparse_chunk_size
from ..io.subset import (
    _normalize_index_array,
    _warn_if_duplicates,
    resolve_view,
    rewrite_selection,
    subset_backed_inplace,
)
from ..io.matrix_source import MatrixSource
from ..io.backed_adapter import (
    BackedAnnDataAdapter,
    BackedMatrixLocation,
    attach_values,
    backed_view_selection,
    init_from_inmemory,
)
from ..io.native_h5ad import backed_io_engine, native_matrix_info, read_natively, report_fallback
from ..io.object_writer import write_object
from ..io.operator import _backed_group_path, open_backed_operator_for
from ..io.rewrite import run_rewrite, scratch_file
from ..io.chunking import (
    DEFAULT_BACKED_READ_CHUNK_SIZE,
    DEFAULT_BACKED_WRITE_CHUNK_SIZE,
    resolve_backed_write_chunk_size,
    validate_chunk_size,
)


def _compute_filter_stats(
    source: MatrixSource,
    obs_idx: np.ndarray,
    var_idx: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass computation of row sums, row nnz, and column nnz.

    Reads each chunk once and accumulates all three statistics
    simultaneously, cutting I/O by 3x compared to three separate passes.

    Returns ``(row_sums, row_nnz, col_nnz)`` where ``row_sums`` and
    ``row_nnz`` have length ``obs_idx.size`` and ``col_nnz`` has length
    ``var_idx.size``.
    """
    row_sums = np.zeros(obs_idx.size, dtype=np.float64)
    row_nnz = np.zeros(obs_idx.size, dtype=np.int64)
    col_nnz = np.zeros(var_idx.size, dtype=np.int64)

    obs_is_full = obs_idx.size == source.n_obs and np.array_equal(
        obs_idx, np.arange(source.n_obs, dtype=np.int64)
    )
    var_is_full = var_idx.size == source.n_vars and np.array_equal(
        var_idx, np.arange(source.n_vars, dtype=np.int64)
    )
    col_indices = None if var_is_full else var_idx

    pos = 0
    if obs_is_full:
        for chunk in source.iter_row_chunks(chunk_size=chunk_size, col_indices=col_indices):
            block = chunk.block
            sz = chunk.end - chunk.start
            if sp.issparse(block):
                row_sums[pos : pos + sz] = np.asarray(block.sum(axis=1)).ravel()
                row_nnz[pos : pos + sz] = np.asarray(block.getnnz(axis=1)).ravel()
                col_nnz += np.asarray(block.getnnz(axis=0)).ravel().astype(np.int64, copy=False)
            else:
                arr = np.asarray(block, dtype=np.float64)
                row_sums[pos : pos + sz] = arr.sum(axis=1)
                row_nnz[pos : pos + sz] = np.count_nonzero(arr, axis=1)
                col_nnz += np.count_nonzero(arr, axis=0)
            pos += sz
    else:
        for _rows, block in source.iter_selected_row_chunks(
            obs_idx,
            chunk_size=chunk_size,
            col_indices=col_indices,
        ):
            sz = _rows.size
            if sp.issparse(block):
                row_sums[pos : pos + sz] = np.asarray(block.sum(axis=1)).ravel()
                row_nnz[pos : pos + sz] = np.asarray(block.getnnz(axis=1)).ravel()
                col_nnz += np.asarray(block.getnnz(axis=0)).ravel().astype(np.int64, copy=False)
            else:
                arr = np.asarray(block, dtype=np.float64)
                row_sums[pos : pos + sz] = arr.sum(axis=1)
                row_nnz[pos : pos + sz] = np.count_nonzero(arr, axis=1)
                col_nnz += np.count_nonzero(arr, axis=0)
            pos += sz

    return row_sums, row_nnz, col_nnz


# (cells kept, features kept) -> (row sums, row counts, column counts) of that part of the
# matrix, or None if they cannot be computed this way.
_FilterStats = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray] | None]


def _chunked_filter_stats(source: MatrixSource, obs_idx: np.ndarray, var_idx: np.ndarray, chunk_size: int):
    """:func:`_compute_filter_stats` in chunks whose size suits the selected part of a backed sparse matrix."""
    if source.is_backed and source.is_sparse:
        chunk_size = _adaptive_sparse_chunk_size(
            source.matrix,
            obs_idx,
            var_idx,
            chunk_size,
            target_block_mb=128,
            overhead_factor=10.0,
        )
    return _compute_filter_stats(source, obs_idx, var_idx, chunk_size)


def _iterate_filter(
    stats: _FilterStats,
    shape: tuple[int, int],
    *,
    min_cells_per_feat: int | float | None,
    min_feats_per_cell: int | None,
    min_umis_per_cell: int | None,
    max_umis_per_cell: int | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Indices of the cells and features that pass, once they no longer change; None if ``stats`` gives None."""
    obs_idx = np.arange(shape[0], dtype=np.int64)
    var_idx = np.arange(shape[1], dtype=np.int64)
    prev_shape = None

    while True:
        result = stats(obs_idx, var_idx)
        if result is None:
            return None
        row_sums, row_nnz, col_nnz = result

        row_mask = np.ones(obs_idx.size, dtype=bool)
        col_mask = np.ones(var_idx.size, dtype=bool)
        if min_umis_per_cell is not None:
            row_mask &= row_sums >= min_umis_per_cell
        if max_umis_per_cell is not None:
            row_mask &= row_sums <= max_umis_per_cell
        if min_feats_per_cell is not None:
            row_mask &= row_nnz >= min_feats_per_cell
        if min_cells_per_feat is not None:
            if isinstance(min_cells_per_feat, float) and 0 < min_cells_per_feat < 1:
                min_fc = int(np.ceil(min_cells_per_feat * obs_idx.size))
            else:
                min_fc = int(min_cells_per_feat)
            col_mask &= col_nnz >= min_fc

        new_shape = (int(row_mask.sum()), int(col_mask.sum()))
        if prev_shape == new_shape:
            return obs_idx, var_idx
        prev_shape = new_shape

        obs_idx = obs_idx[row_mask]
        var_idx = var_idx[col_mask]


def _iterate_filter_native(
    source: MatrixSource,
    iterate: Callable[[_FilterStats], tuple[np.ndarray, np.ndarray] | None],
    *,
    chunk_size: int,
    with_sums: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    """``iterate`` with the statistics of one native operator, or None where row chunks have to be used.

    Every iteration is one pass over the file. A compressed matrix stays decoded in memory
    between them if it fits the resident budget (``resident="auto"``): that saves decompressing
    it each time. An uncompressed one is as fast from the file. A view is read through its parent.

    None if the matrix is dense or in memory, for the ``python`` engine, for a view whose
    selection is unordered or has duplicates (the operator takes masks), for a file with
    duplicate indices (the operator merges them), and if the native library cannot read
    the matrix. The ``native`` engine raises in the last case.
    """
    if not (source.is_backed and source.is_sparse):
        return None
    adata, layer = source.adata, source.layer
    view_rows = np.arange(source.n_obs, dtype=np.int64)
    view_cols = np.arange(source.n_vars, dtype=np.int64)
    if getattr(adata, "is_view", False):
        adata, view_rows, view_cols = backed_view_selection(adata)
        for selected in (view_rows, view_cols):
            if selected.size > 0 and (selected[0] < 0 or np.any(np.diff(selected) <= 0)):
                return None
        source = MatrixSource(adata, layer=layer)
    if not source.reads_file:
        return None

    from .. import _core

    context = "compute_filter_masks"
    adapter = BackedAnnDataAdapter(adata)
    adapter.check_file()
    location = BackedMatrixLocation(adapter.filename, _backed_group_path(layer))
    info = read_natively(adapter, lambda: native_matrix_info(location, preserve_layout=False))
    if info is None:
        return None
    with contextlib.ExitStack() as stack:
        try:
            op = stack.enter_context(
                open_backed_operator_for(adata, layer=layer, context=context, chunk_size=chunk_size,
                                         resident="auto" if info["filtered"] else False)
            )
        except Exception as error:
            if backed_io_engine() == "native":
                raise
            report_fallback(location, str(error))
            return None

        def stats(obs_idx: np.ndarray, var_idx: np.ndarray):
            rows, cols = np.zeros(adata.n_obs, dtype=bool), np.zeros(adata.n_vars, dtype=bool)
            rows[view_rows[obs_idx]] = True
            cols[view_cols[var_idx]] = True
            result = _core.backed_filter_stats(op, rows, cols, with_sums=with_sums)
            if result is None:
                report_fallback(location, "the matrix has duplicate indices, whose entries are counted one by one")
                return None
            row_sums, row_nnz, col_nnz = result
            return row_sums[rows] if with_sums else None, row_nnz[rows], col_nnz[cols]

        return iterate(stats)


def compute_filter_masks(
    adata: AnnData,
    layer_name: str | None = None,
    *,
    min_cells_per_feat: int | float | None = None,
    min_feats_per_cell: int | None = None,
    min_umis_per_cell: int | None = None,
    max_umis_per_cell: int | None = None,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute iterative filtering masks without modifying *adata*.

    Alternately evaluates cell and feature QC thresholds until the set of
    passing cells/features stabilises (typically 1--3 iterations).

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    layer_name : str or None, optional (default: None)
        Layer to compute statistics from.  ``None`` uses ``adata.X``.
    min_cells_per_feat : int or float or None, optional
        Minimum cells expressing a feature.  A ``float`` in ``(0, 1)``
        is interpreted as a fraction of the current number of passing cells.
    min_feats_per_cell : int or None, optional
        Minimum features detected per cell.
    min_umis_per_cell : int or None, optional
        Minimum total UMI count per cell.
    max_umis_per_cell : int or None, optional
        Maximum total UMI count per cell.
    backed_chunk_size : int, optional (default: 8192)
        Rows per streaming chunk (backed mode only). Read-only path.

    Returns
    -------
    obs_mask : ndarray of bool, shape ``(n_obs,)``
    var_mask : ndarray of bool, shape ``(n_vars,)``

    Notes
    -----
    Stored entries count as expressed, explicit zeros included. A backed sparse matrix is
    read by the native engine (:envvar:`ACTIONET_BACKED_IO_ENGINE`), once per iteration.
    A compressed one is read once in total if the decoded matrix fits the budget of
    ``backed_resident="auto"`` of :func:`run_svd`; it then stays in memory until the function
    returns.
    """
    if min_feats_per_cell is not None and min_feats_per_cell == 0:
        min_feats_per_cell = None
    if min_cells_per_feat is not None and min_cells_per_feat == 0:
        min_cells_per_feat = None

    source = MatrixSource(adata, layer=layer_name)
    chunk_size = int(max(1, backed_chunk_size))

    iterate = partial(
        _iterate_filter,
        shape=source.shape,
        min_cells_per_feat=min_cells_per_feat,
        min_feats_per_cell=min_feats_per_cell,
        min_umis_per_cell=min_umis_per_cell,
        max_umis_per_cell=max_umis_per_cell,
    )
    with_sums = min_umis_per_cell is not None or max_umis_per_cell is not None
    kept = _iterate_filter_native(source, iterate, chunk_size=chunk_size, with_sums=with_sums)
    if kept is None:
        kept = iterate(lambda obs_idx, var_idx: _chunked_filter_stats(source, obs_idx, var_idx, chunk_size))
    obs_idx, var_idx = kept

    obs_mask = np.zeros(adata.n_obs, dtype=bool)
    var_mask = np.zeros(adata.n_vars, dtype=bool)
    obs_mask[obs_idx] = True
    var_mask[var_idx] = True
    return obs_mask, var_mask


# ---------------------------------------------------------------------------
# Generic backed-safe subsetting
# ---------------------------------------------------------------------------


def _coerce_to_int_idx(
    mask_or_idx: np.ndarray,
    axis_size: int,
    *,
    name: str,
) -> np.ndarray:
    """Normalise a boolean mask **or** integer index array to int64 indices.

    Parameters
    ----------
    mask_or_idx : ndarray
        Boolean mask of length *axis_size*, or integer index array.
    axis_size : int
        Length of the axis being subsetted (for validation).
    name : str
        Human-readable axis name for error messages.
    """
    arr = np.asarray(mask_or_idx).ravel()
    if arr.dtype != bool and arr.size > 0 and arr.astype(np.int64, copy=False).min() < 0:
        raise ValueError(f"{name} indices contain negative values")
    idx = _normalize_index_array(
        mask_or_idx,
        axis_size,
        name=name,
        allow_negative=False,
    )
    if arr.dtype != bool:
        _warn_if_duplicates(idx, name=name)
    return idx


def _new_backed_subset(
    adata: AnnData,
    obs_idx: np.ndarray,
    var_idx: np.ndarray,
    output_file: str | None,
    chunk_size: int,
) -> AnnData:
    """The selected part of a backed object as a new object: backed by ``output_file``, or in memory."""
    owner, obs_idx, var_idx = resolve_view(adata, obs_idx, var_idx)
    if output_file is None:
        path = scratch_file(owner.filename, prefix=".actionet-subset-")
        try:
            write_object(owner, path, rows=obs_idx, cols=var_idx, chunk_size=chunk_size)
            return ad.read_h5ad(path)
        finally:
            os.unlink(path)
    if os.path.realpath(output_file) == os.path.realpath(owner.filename):
        raise ValueError("output_file must differ from the source when inplace=False")
    values = run_rewrite(owner, output_file, rows=obs_idx, cols=var_idx, keep="copy", chunk_size=chunk_size)
    return attach_values(None, os.fspath(output_file), values)


def subset_anndata(
    adata: AnnData,
    obs_idx: np.ndarray | None = None,
    var_idx: np.ndarray | None = None,
    *,
    inplace: bool = True,
    output_file: str | None = None,
    backed_write_chunk_size: int = DEFAULT_BACKED_WRITE_CHUNK_SIZE,
) -> AnnData | None:
    """Subset an AnnData safely on both axes (backed and in-memory).

    This is the recommended way to shrink a backed AnnData object.
    For backed objects the HDF5 file is atomically rewritten so that the
    on-disk dimensions match the Python object.  For in-memory objects
    the subset is a standard copy.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    obs_idx : ndarray or None, optional
        Cells to keep -- boolean mask *or* integer index array.
        ``None`` keeps all cells.
    var_idx : ndarray or None, optional
        Features to keep -- boolean mask *or* integer index array.
        ``None`` keeps all features.
    inplace : bool, optional (default: True)
        If ``True``, modify *adata* in place and return ``None``.
        If ``False``, return a new AnnData (see ``output_file`` for backed
        objects).
    output_file : str or None, optional
        Only used when *adata* is backed and ``inplace=False``.
        If ``None``, the filtered data is written to a temporary file,
        loaded into memory, and the temporary file is deleted — the
        returned AnnData is **in-memory**.
        If a path is given, the filtered data is written to that path and
        a new **backed** AnnData opened at that path is returned.  The
        returned handle is always opened in ``r+`` (read-write) mode,
        regardless of the mode of the input object.
        Ignored for in-memory objects and when ``inplace=True``.
    backed_write_chunk_size : int, optional (default: 16384)
        Maximum rows per native transfer batch. The native byte-buffer limit
        may reduce the effective batch size. The rollback Python engine uses
        this as its historical read/write stride.

    Returns
    -------
    AnnData or None
        ``None`` when ``inplace=True``; modified copy otherwise.
    """
    backed_write_chunk_size = validate_chunk_size(
        backed_write_chunk_size,
        name="backed_write_chunk_size",
    )
    obs_int = (
        _coerce_to_int_idx(obs_idx, adata.n_obs, name="obs")
        if obs_idx is not None
        else np.arange(adata.n_obs, dtype=np.int64)
    )
    var_int = (
        _coerce_to_int_idx(var_idx, adata.n_vars, name="var")
        if var_idx is not None
        else np.arange(adata.n_vars, dtype=np.int64)
    )

    if obs_int.size == 0 or var_int.size == 0:
        raise ValueError(
            "Subset selects zero observations or variables; empty AnnData is not supported"
        )

    if is_backed_adata(adata):
        if inplace:
            subset_backed_inplace(adata, obs_int, var_int, backed_write_chunk_size=backed_write_chunk_size)
            return None
        return _new_backed_subset(adata, obs_int, var_int, output_file, backed_write_chunk_size)

    # In-memory path.
    if inplace:
        subset = adata[obs_int, var_int].copy()
        init_from_inmemory(adata, subset)  # raw and the file manager point at adata, not at the copy
        return None

    return adata[obs_int, var_int].copy()


# ---------------------------------------------------------------------------
# apply_filter
# ---------------------------------------------------------------------------


def apply_filter(
    adata: AnnData,
    obs_mask: np.ndarray,
    var_mask: np.ndarray,
    *,
    inplace: bool = True,
    output_file: str | None = None,
    backed_write_chunk_size: int = DEFAULT_BACKED_WRITE_CHUNK_SIZE,
) -> AnnData | None:
    """Subset *adata* using precomputed boolean masks.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    obs_mask : ndarray of bool, shape ``(n_obs,)``
        Cells to keep.
    var_mask : ndarray of bool, shape ``(n_vars,)``
        Features to keep.
    inplace : bool, optional (default: True)
        If True, modify *adata* in place (returns ``None``).
        If False, return a new (possibly in-memory) AnnData.
    output_file : str or None, optional
        For backed AnnData, write the filtered result to this path. Bulk
        matrix transfer runs through the native H5AD engine when supported
        and falls back to the constant-memory Python writer otherwise
        (see :envvar:`ACTIONET_BACKED_IO_ENGINE`). If ``None`` and
        ``inplace=True``, the backing file is overwritten in place. If
        ``None`` and ``inplace=False``, an in-memory AnnData is returned
        and the source backing file is left unchanged. Ignored for
        in-memory objects.
    backed_write_chunk_size : int, optional (default: 16384)
        Maximum rows per native transfer batch. The native byte-buffer limit
        may reduce the effective batch size. The rollback Python engine uses
        this as its historical read/write stride.
    """
    backed_write_chunk_size = validate_chunk_size(
        backed_write_chunk_size,
        name="backed_write_chunk_size",
    )
    obs_idx = np.where(obs_mask)[0].astype(np.int64)
    var_idx = np.where(var_mask)[0].astype(np.int64)
    if is_backed_adata(adata):
        if not inplace:
            return _new_backed_subset(adata, obs_idx, var_idx, output_file, backed_write_chunk_size)
        if output_file is None:
            subset_backed_inplace(adata, obs_idx, var_idx, backed_write_chunk_size=backed_write_chunk_size)
        else:
            rewrite_selection(adata, obs_idx, var_idx, output_file, chunk_size=backed_write_chunk_size)
        return None

    # In-memory path.
    if inplace:
        subset = adata[obs_mask, var_mask].copy()
        init_from_inmemory(adata, subset)
        return None

    return adata[obs_mask, var_mask].copy()


# ---------------------------------------------------------------------------
# filter_anndata (backward-compatible wrapper)
# ---------------------------------------------------------------------------


def filter_anndata(
    adata: AnnData,
    layer_name: str | None = None,
    min_cells_per_feat: int | float | None = None,
    min_feats_per_cell: int | None = None,
    min_umis_per_cell: int | None = None,
    max_umis_per_cell: int | None = None,
    inplace: bool = True,
    filter_adata: bool = True,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    backed_write_chunk_size: int | None = None,
) -> Union[AnnData, dict, None]:
    """Iterative QC filtering -- backed-safe, single-pass per iteration.

    Thin wrapper around :func:`compute_filter_masks` and
    :func:`apply_filter`.  Iteratively removes cells and features that
    fail specified thresholds until the dimensions stabilise.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    layer_name : str or None, optional (default: None)
        Layer to compute statistics from.  ``None`` uses ``adata.X``.
    min_cells_per_feat : int or float or None, optional
        Minimum cells expressing a feature.  A ``float`` in ``(0, 1)``
        is interpreted as a fraction of the current number of passing
        cells (recomputed each iteration), not of the original ``n_obs``.
    min_feats_per_cell : int or None, optional
        Minimum features detected per cell.
    min_umis_per_cell : int or None, optional
        Minimum total UMI count per cell.
    max_umis_per_cell : int or None, optional
        Maximum total UMI count per cell.
    inplace : bool, optional (default: True)
        Subset ``adata`` in place.  When False, return a new object.
    filter_adata : bool, optional (default: True)
        If True, apply the filter.  If False, return a dict of masks.
    backed_chunk_size : int, optional (default: 8192)
        Rows per streaming chunk while computing backed filter statistics
        (read-only path).
    backed_write_chunk_size : int or None, optional (default: None)
        Maximum rows per native transfer batch. ``None`` uses the shared
        default of ``16384``; the native byte-buffer limit may reduce the
        effective batch size. The rollback Python engine uses this as its
        historical read/write stride.
    """
    backed_chunk_size, backed_write_chunk_size = resolve_backed_write_chunk_size(
        backed_chunk_size,
        backed_write_chunk_size,
    )

    obs_mask, var_mask = compute_filter_masks(
        adata,
        layer_name=layer_name,
        min_cells_per_feat=min_cells_per_feat,
        min_feats_per_cell=min_feats_per_cell,
        min_umis_per_cell=min_umis_per_cell,
        max_umis_per_cell=max_umis_per_cell,
        backed_chunk_size=backed_chunk_size,
    )

    if filter_adata:
        return apply_filter(
            adata,
            obs_mask,
            var_mask,
            inplace=inplace,
            backed_write_chunk_size=backed_write_chunk_size,
        )

    obs_names = np.array(adata.obs_names)
    var_names = np.array(adata.var_names)
    filtered_obs = pd.DataFrame(
        {"name": obs_names, "idx": np.arange(adata.n_obs), "mask": obs_mask}
    )
    filtered_vars = pd.DataFrame(
        {"name": var_names, "idx": np.arange(adata.n_vars), "mask": var_mask}
    )
    return {"fil_vars": filtered_vars, "fil_obs": filtered_obs}
