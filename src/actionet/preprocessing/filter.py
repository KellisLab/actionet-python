"""Iterative QC filtering and axis-safe subsetting of AnnData objects."""

import contextlib
import os
from collections.abc import Callable
from functools import partial

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from ..io.backed_adapter import (
    BackedAnnDataAdapter,
    BackedMatrixLocation,
    attach_values,
    backed_view_selection,
    init_from_inmemory,
)
from ..io.chunking import (
    DEFAULT_BACKED_READ_CHUNK_SIZE,
    resolve_backed_write_chunk_size,
    resolve_write_chunk_size,
)
from ..io.matrix_source import MatrixSource
from ..io.native_h5ad import backed_io_engine, native_matrix_info, read_natively, report_fallback
from ..io.object_writer import write_object
from ..io.operator import _backed_group_path, open_backed_operator_for
from ..io.persist import is_backed_adata
from ..io.python_writers import _adaptive_sparse_chunk_size
from ..io.rewrite import run_rewrite, scratch_file
from ..io.subset import (
    _normalize_index_array,
    _warn_if_duplicates,
    resolve_view,
    rewrite_selection,
    subset_backed_inplace,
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
    min_cells_per_feat: float | None,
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
                open_backed_operator_for(adata, layer=layer, context=context, backed_chunk_size=chunk_size,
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
    layer: str | None = None,
    *,
    min_cells_per_feat: float | None = None,
    min_feats_per_cell: int | None = None,
    min_umis_per_cell: int | None = None,
    max_umis_per_cell: int | None = None,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the cells and genes that pass quality thresholds, without changing `adata`.

    All thresholds are applied together, then again to the cells and genes that passed, until an
    iteration removes nothing. A gene is detected in a cell if its value is nonzero; in a sparse
    matrix every stored value counts, stored zeros too. A threshold that is `None` is not
    applied.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    min_cells_per_feat : int or float or None
        Fewest cells in which a gene is detected. A float between 0 and 1 is a fraction of the
        cells that passed so far, rounded up.
    min_feats_per_cell : int or None
        Fewest genes detected in a cell.
    min_umis_per_cell : int or None
        Smallest total of a cell: the sum of its values over the genes that passed so far.
    max_umis_per_cell : int or None
        Largest total of a cell, as `min_umis_per_cell`.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.

    Returns
    -------
    obs_mask : numpy.ndarray
        Boolean, one value per cell: `True` for the cells that pass.
    var_mask : numpy.ndarray
        Boolean, one value per gene: `True` for the genes that pass.

    Raises
    ------
    ValueError
        If `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    See Also
    --------
    - [`apply_filter`][actionet.apply_filter]: Keep the cells and genes of the masks.
    - [`filter_anndata`][actionet.filter_anndata]: Compute the masks and apply them in one call.

    Notes
    -----
    A backed `X` is read from its file once per iteration. A compressed sparse `X` is kept in
    memory between iterations if it fits the budget of
    [resident mode][keeping-the-matrix-in-memory-during-a-solve], except through a view that
    reorders or repeats cells or genes; a dense `X` is read in row blocks every iteration.
    """
    # A threshold of 0 removes nothing, like None.
    if min_feats_per_cell is not None and min_feats_per_cell == 0:
        min_feats_per_cell = None
    if min_cells_per_feat is not None and min_cells_per_feat == 0:
        min_cells_per_feat = None

    source = MatrixSource(adata, layer=layer)
    # Not validated here (filter_anndata validates it). It also sizes the row blocks of an
    # in-memory matrix, and the Python path adapts it to the selection of a backed sparse one.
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
    # A backed sparse matrix in the file is counted by a native operator, one pass per iteration;
    # everything else (and ACTIONET_BACKED_IO_ENGINE=python) by row chunks.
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


def _check_not_empty(obs_idx: np.ndarray, var_idx: np.ndarray) -> None:
    if obs_idx.size == 0 or var_idx.size == 0:
        raise ValueError(
            "Subset selects zero observations or variables; empty AnnData is not supported"
        )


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


def _subset_backed_object(adata, obs_idx, var_idx, output_file: str | None, chunk_size: int) -> None:
    """Make a backed object the selected part of itself, in its own file or in ``output_file``."""
    if output_file is None:
        subset_backed_inplace(adata, obs_idx, var_idx, backed_write_chunk_size=chunk_size)
    else:
        rewrite_selection(adata, obs_idx, var_idx, output_file, chunk_size=chunk_size)


def subset_anndata(
    adata: AnnData,
    obs_idx: np.ndarray | None = None,
    var_idx: np.ndarray | None = None,
    *,
    inplace: bool = True,
    output_file: str | None = None,
    backed_write_chunk_size: int | None = None,
) -> AnnData | None:
    """Keep selected cells and genes of an `AnnData`, in memory or backed.

    For a backed `adata` this subsets the file, where `adata[mask]` only gives a view. The new
    file also holds the edits made to the object since it was last written
    ([what a rewrite stores][what-a-backed-file-contains-after-a-rewrite]). With `inplace=True`
    and no `output_file`, nothing is written if the selection keeps every cell and gene in
    order, unless `adata` is a view.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    obs_idx : numpy.ndarray or None
        Cells to keep: a boolean mask, or 0-based positions in the order to keep them. A
        repeated position repeats the cell. `None` keeps all cells.
    var_idx : numpy.ndarray or None
        Genes to keep, as `obs_idx`. `None` keeps all genes.
    inplace : bool
        Subset `adata` itself. If `False`, return the subset as a new object and leave `adata`
        unchanged (see `output_file`).
    output_file : str or None
        For a backed `adata`: the file to write the subset to, which is then opened with
        `"r+"`. Ignored for an in-memory `adata`.

        - `inplace=True`: `adata` becomes the backed object of `output_file`, and its own file
          is unchanged. `None` subsets its own file.
        - `inplace=False`: the backed object of `output_file` is returned. `None` returns the
          subset in memory ([temporary files][safe-rewrites-and-temporary-files]).
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
        at a time. `None` uses `16384`.

    Returns
    -------
    AnnData or None
        `None` if `inplace=True`; otherwise the subset, in memory or as the backed object of
        `output_file`, opened with `"r+"`.

    Raises
    ------
    ValueError
        If the selection keeps no cell or no gene, has a position that is negative or out of
        range, or is a mask of the wrong length; if `inplace=True`, `output_file` is `None`, and
        a backed `adata` was opened read-only; if `inplace=False` and `output_file` is the file
        of `adata`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If a position repeats.

    See Also
    --------
    - [`apply_filter`][actionet.apply_filter]: Subset with two boolean masks.

    Examples
    --------
    >>> import anndata as ad
    >>> import actionet as an
    >>> adata = ad.read_h5ad("counts.h5ad", backed="r+")
    >>> an.subset_anndata(adata, (adata.obs["sample"] == "A").to_numpy())  # rewrites the file
    """
    backed_write_chunk_size = resolve_write_chunk_size(backed_write_chunk_size)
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

    _check_not_empty(obs_int, var_int)

    if is_backed_adata(adata):
        if inplace:
            _subset_backed_object(adata, obs_int, var_int, output_file, backed_write_chunk_size)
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


def _selector_positions(selector, axis_size: int, *, name: str) -> np.ndarray:
    """The positions that ``adata[selector]`` keeps.

    A boolean mask must have one value per position; any other array holds positions, negative
    ones counted from the end, as in numpy and anndata.
    """
    arr = np.asarray(selector)
    if arr.dtype != bool and pd.api.types.is_bool_dtype(getattr(selector, "dtype", None)):
        arr = arr.astype(bool)  # pandas "boolean" arrays convert to object
    idx = _normalize_index_array(arr, axis_size, name=name, allow_negative=True)
    if arr.dtype != bool:
        _warn_if_duplicates(idx, name=name)
    return idx


def apply_filter(
    adata: AnnData,
    obs_mask: np.ndarray,
    var_mask: np.ndarray,
    *,
    inplace: bool = True,
    output_file: str | None = None,
    backed_write_chunk_size: int | None = None,
) -> AnnData | None:
    """Keep the cells and genes selected by two boolean masks.

    Masks as [`compute_filter_masks`][actionet.compute_filter_masks] returns them. For a backed
    `adata` the subset is written as a new file, which also holds the edits made to the object
    since it was last written
    ([what a rewrite stores][what-a-backed-file-contains-after-a-rewrite]). With `inplace=True`
    and no `output_file`, nothing is written if the masks keep every cell and gene in order,
    unless `adata` is a view.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    obs_mask : numpy.ndarray
        Boolean, one value per cell: the cells to keep. An integer array is read as 0-based
        positions, as `adata[obs_mask]` reads it.
    var_mask : numpy.ndarray
        Boolean, one value per gene: the genes to keep, or positions, as `obs_mask`.
    inplace : bool
        Subset `adata` itself. If `False`, return the subset as a new object and leave `adata`
        unchanged (see `output_file`).
    output_file : str or None
        For a backed `adata`: the file to write the subset to, which is then opened with
        `"r+"`. Ignored for an in-memory `adata`.

        - `inplace=True`: `adata` becomes the backed object of `output_file`, and its own file
          is unchanged. `None` subsets its own file.
        - `inplace=False`: the backed object of `output_file` is returned. `None` returns the
          subset in memory ([temporary files][safe-rewrites-and-temporary-files]).
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
        at a time. `None` uses `16384`.

    Returns
    -------
    AnnData or None
        `None` if `inplace=True`; otherwise the subset, in memory or backed by `output_file`.

    Raises
    ------
    ValueError
        If a mask has the wrong length, a position is out of range, or no cell or no gene is
        kept; if `inplace=True`, `output_file` is `None`, and a backed `adata` was opened
        read-only; if `inplace=False` and `output_file` is the file of `adata`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If a position repeats.

    See Also
    --------
    - [`compute_filter_masks`][actionet.compute_filter_masks]: Masks of quality thresholds.
    - [`subset_anndata`][actionet.subset_anndata]: Subset with masks or positions.
    """
    backed_write_chunk_size = resolve_write_chunk_size(backed_write_chunk_size)
    obs_idx = _selector_positions(obs_mask, adata.n_obs, name="obs_mask")
    var_idx = _selector_positions(var_mask, adata.n_vars, name="var_mask")
    _check_not_empty(obs_idx, var_idx)
    if is_backed_adata(adata):
        if not inplace:
            return _new_backed_subset(adata, obs_idx, var_idx, output_file, backed_write_chunk_size)
        _subset_backed_object(adata, obs_idx, var_idx, output_file, backed_write_chunk_size)
        return None

    # In-memory path.
    if inplace:
        subset = adata[obs_idx, var_idx].copy()
        init_from_inmemory(adata, subset)
        return None

    return adata[obs_idx, var_idx].copy()


# ---------------------------------------------------------------------------
# filter_anndata: compute_filter_masks, then apply_filter
# ---------------------------------------------------------------------------


def filter_anndata(
    adata: AnnData,
    layer: str | None = None,
    min_cells_per_feat: float | None = None,
    min_feats_per_cell: int | None = None,
    min_umis_per_cell: int | None = None,
    max_umis_per_cell: int | None = None,
    inplace: bool = True,
    filter_adata: bool = True,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    backed_write_chunk_size: int | None = None,
) -> AnnData | dict | None:
    """Remove the cells and genes that fail quality thresholds.

    All thresholds are applied together, then again to the cells and genes that passed, until an
    iteration removes nothing ([`compute_filter_masks`][actionet.compute_filter_masks]). A gene
    is detected in a cell if its value is nonzero; in a sparse matrix every stored value counts,
    stored zeros too. A threshold that is `None` is not applied. For a backed `adata` the subset
    is written as a new file, which also holds the edits made to the object since it was last
    written ([what a rewrite stores][what-a-backed-file-contains-after-a-rewrite]). With
    `inplace=True`, nothing is written if every cell and gene passes, unless `adata` is a view.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    min_cells_per_feat : int or float or None
        Fewest cells in which a gene is detected. A float between 0 and 1 is a fraction of the
        cells that passed so far, rounded up.
    min_feats_per_cell : int or None
        Fewest genes detected in a cell.
    min_umis_per_cell : int or None
        Smallest total of a cell: the sum of its values over the genes that passed so far.
    max_umis_per_cell : int or None
        Largest total of a cell, as `min_umis_per_cell`.
    inplace : bool
        Change `adata` itself. If `False`, return the result as a new object, in memory also for
        a backed `adata`, and leave `adata` unchanged.
    filter_adata : bool
        Apply the filter. If `False`, only return the masks, as tables.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from a backed file.
        `8192` by default.
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
        at a time. `None` uses `16384`.

    Returns
    -------
    AnnData or dict or None
        With `filter_adata=True`, `None` if `inplace=True`, otherwise the filtered copy. With
        `filter_adata=False`, a dict of two data frames, `"fil_obs"` for the cells and
        `"fil_vars"` for the genes, with the columns `name`, `idx` (the 0-based position) and
        `mask` (`True` if it passes).

    Raises
    ------
    ValueError
        If no cell or no gene passes; if `inplace=True` and a backed `adata` was opened
        read-only; if `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    See Also
    --------
    - [`compute_filter_masks`][actionet.compute_filter_masks]: Only compute the masks.
    - [`apply_filter`][actionet.apply_filter]: Apply masks.

    Examples
    --------
    >>> import actionet as an
    >>> an.filter_anndata(adata, min_feats_per_cell=200, min_cells_per_feat=3)
    """
    backed_chunk_size, backed_write_chunk_size = resolve_backed_write_chunk_size(
        backed_chunk_size,
        backed_write_chunk_size,
    )

    obs_mask, var_mask = compute_filter_masks(
        adata,
        layer=layer,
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
