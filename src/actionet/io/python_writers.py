"""Chunked Python writers for the selected part of one matrix.

The fallback of the native transfers (:mod:`actionet.io.native_h5ad`): used with
``ACTIONET_BACKED_IO_ENGINE=python``, for storage that the native reader does not
support, and for matrices that are handles into another file. Sparse output is CSR,
with ``indices`` and ``indptr`` of one dtype, so that SciPy does not convert the larger
one for every chunk it reads later.
"""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

import numpy as np
import scipy.sparse as sp

from .compression import CompressionPolicy, write_sparse_csr_group_attrs

_INT32_MAX = int(np.iinfo(np.int32).max)
_WriteProfileCallback = Callable[[dict[str, object]], None]


def _emit_write_profile(
    callback: _WriteProfileCallback | None,
    event: str,
    **details: object,
) -> None:
    """Emit one private backed-write profiling event when requested."""
    if callback is not None:
        callback({"event": event, **details})


def _h5_file_size(handle) -> int:
    """Return HDF5's current file-size view, or ``-1`` if unavailable."""
    try:
        return int(handle.id.get_filesize())
    except Exception:
        return -1


def _as_compression_policy(policy) -> CompressionPolicy:
    """Coerce legacy dict / None inputs into a :class:`CompressionPolicy`."""
    if isinstance(policy, CompressionPolicy):
        return policy
    return CompressionPolicy.from_dict(policy)


def _is_identity_index(idx: np.ndarray | None, axis_size: int) -> bool:
    """Return whether *idx* selects an axis once, in its original order."""
    return bool(
        idx is not None
        and idx.size == axis_size
        and np.array_equal(idx, np.arange(axis_size, dtype=np.int64))
    )


def _sparse_storage_format(matrix) -> str | None:
    """Return ``csr``/``csc`` for scipy and backed sparse objects."""
    fmt = getattr(matrix, "format", None)
    if isinstance(fmt, str):
        fmt = fmt.lower()
        if fmt in {"csr", "csc"}:
            return fmt

    for node in (matrix, getattr(matrix, "group", None)):
        attrs = getattr(node, "attrs", None)
        if attrs is None:
            continue
        encoding = attrs.get("encoding-type", "")
        if isinstance(encoding, bytes):
            encoding = encoding.decode("utf-8", errors="ignore")
        if isinstance(encoding, str):
            encoding = encoding.lower()
            if "csr" in encoding:
                return "csr"
            if "csc" in encoding:
                return "csc"
    return None


def _sparse_group(matrix):
    """The HDF5 group of a sparse matrix in a file, or ``None`` for one in memory."""
    import h5py

    group = matrix if isinstance(matrix, h5py.Group) else getattr(matrix, "group", None)
    return group if isinstance(group, h5py.Group) else None


def _extendable_datasets(matrix) -> dict[str, bool]:
    """Which datasets of a sparse output get an unlimited first dimension: at least those whose source has one.

    AnnData writes ``data``, ``indices`` and ``indptr`` so. A matrix in memory is written like that. An output
    whose number of values is known only once it is written grows, and is unlimited too.
    """
    group = _sparse_group(matrix)
    names = ("data", "indices", "indptr")
    if group is None:
        return dict.fromkeys(names, True)
    return {name: group[name].maxshape[0] is None for name in names}


def _sparse_index_dtype(shape: tuple[int, int], nnz: int) -> np.dtype:
    """Choose one coherent scipy index dtype for a sparse matrix."""
    max_required = max(int(shape[0]), int(shape[1]), int(nnz))
    return np.dtype(np.int32 if max_required <= _INT32_MAX else np.int64)


def _normalize_scipy_sparse_for_row_slicing(matrix):
    """Return a CSR matrix whose ``indices`` and ``indptr`` dtypes agree.

    SciPy fancy row indexing promotes both index arrays to their common
    dtype. A mixed ``indices=int32``/``indptr=int64`` CSR therefore converts
    the *entire* indices array on every row chunk. Harmonizing the two arrays
    once avoids that atlas-scale repeated cost. The returned wrapper does not
    mutate *matrix* and shares data/index arrays whenever their dtype already
    matches the safe target.
    """
    if not sp.issparse(matrix):
        return matrix

    source = matrix if sp.isspmatrix_csr(matrix) else sp.csr_matrix(matrix, copy=False)
    target_dtype = _sparse_index_dtype(source.shape, int(source.nnz))

    if (
        np.dtype(source.indices.dtype) == target_dtype
        and np.dtype(source.indptr.dtype) == target_dtype
    ):
        return source

    indices = np.asarray(source.indices, dtype=target_dtype)
    indptr = np.asarray(source.indptr, dtype=target_dtype)
    normalized = sp.csr_matrix(
        (source.data, indices, indptr),
        shape=source.shape,
        copy=False,
    )

    # Preserve already-computed format flags without forcing an O(nnz) check.
    if hasattr(source, "_has_sorted_indices"):
        normalized._has_sorted_indices = source._has_sorted_indices
    if hasattr(source, "_has_canonical_format"):
        normalized._has_canonical_format = source._has_canonical_format
    return normalized


def _source_sparse_indices_dtype(matrix) -> np.dtype | None:
    """Read the source sparse-index dtype without materializing its values."""
    indices = getattr(matrix, "indices", None)
    if indices is not None and hasattr(indices, "dtype"):
        return np.dtype(indices.dtype)

    group = getattr(matrix, "group", None)
    if group is not None and "indices" in group:
        return np.dtype(group["indices"].dtype)
    return None


def _adaptive_sparse_chunk_size(
    matrix,
    obs_idx: np.ndarray,
    var_idx: np.ndarray | None,
    requested_chunk_size: int,
    *,
    target_block_mb: int = 192,
    overhead_factor: float = 8.0,
    sample_rows: int = 256,
    min_chunk_size: int = 64,
) -> int:
    """Estimate a safer chunk size for backed sparse row operations."""
    req = int(max(1, requested_chunk_size))
    if obs_idx.size == 0:
        return req

    sample_n = int(min(sample_rows, obs_idx.size))
    rows = obs_idx[:sample_n]
    block = matrix[rows, :]

    if var_idx is not None and not _is_identity_index(var_idx, block.shape[1]):
        block = block[:, var_idx]

    block = sp.csr_matrix(block)
    if block.shape[0] == 0 or block.nnz == 0:
        return req

    nnz_per_row = float(block.nnz) / float(block.shape[0])
    bytes_per_nnz = float(block.data.dtype.itemsize + block.indices.dtype.itemsize)
    est_bytes_per_row = max(1.0, nnz_per_row * bytes_per_nnz * float(max(overhead_factor, 1.0)))
    target_bytes = float(max(1, target_block_mb)) * 1024.0 * 1024.0

    safe = int(target_bytes / est_bytes_per_row)
    safe = max(int(max(1, min_chunk_size)), safe)
    return min(req, safe)


def _estimate_total_nnz(matrix, obs_idx: np.ndarray, var_idx: np.ndarray | None) -> int | None:
    """Return exact selected-row nnz from a CSR ``indptr`` without reading data.

    The result depends only on ``obs_idx``; the ``var_idx`` argument is
    retained in the signature for call-site symmetry but is intentionally
    unused, since a CSR ``indptr`` describes row nnz regardless of column
    subsetting. The single caller (``_write_sparse_subsetted``) trusts the
    value as an exact fixed-size allocation only when ``var_idx is None``.
    Returns ``None`` for CSC and other sources that do not expose cheap row
    counts.
    """
    # var_idx is intentionally unused; see docstring.
    _ = var_idx
    import h5py

    if _sparse_storage_format(matrix) != "csr":
        return None

    indptr = None

    group = getattr(matrix, "group", None)
    if group is not None and "indptr" in group:
        indptr_ds = group["indptr"]
        indptr = indptr_ds[:]
    elif isinstance(matrix, h5py.Group) and "indptr" in matrix:
        indptr = matrix["indptr"][:]
    elif sp.issparse(matrix) and hasattr(matrix, "indptr"):
        indptr = np.asarray(matrix.indptr)

    if indptr is None:
        return None

    if obs_idx.size == 0:
        return 0

    row_nnz = np.diff(indptr).astype(np.int64, copy=False)
    total = int(row_nnz[obs_idx].sum())
    return total


def _write_sparse_subsetted(
    f,
    h5_key: str,
    matrix,
    obs_idx: np.ndarray,
    var_idx: np.ndarray | None,
    chunk_size: int,
    encoding: str = "csr_matrix",
    compression_policy: CompressionPolicy | dict | None = None,
    profile_callback: _WriteProfileCallback | None = None,
):
    """Write a row/col-subsetted sparse matrix to *f[h5_key]* in chunks."""
    component_started = perf_counter()
    policy = _as_compression_policy(compression_policy)

    normalize_started = perf_counter()
    source_mat = _normalize_scipy_sparse_for_row_slicing(matrix)
    normalize_s = perf_counter() - normalize_started

    if _is_identity_index(var_idx, source_mat.shape[1]):
        var_idx = None

    n_out = obs_idx.size
    n_vars_out = var_idx.size if var_idx is not None else source_mat.shape[1]

    adaptive_started = perf_counter()
    chunk_size = _adaptive_sparse_chunk_size(
        source_mat,
        obs_idx,
        var_idx,
        chunk_size,
        target_block_mb=128,
        overhead_factor=8.0,
    )
    adaptive_s = perf_counter() - adaptive_started

    estimate_started = perf_counter()
    estimated_nnz = _estimate_total_nnz(source_mat, obs_idx, var_idx)
    estimate_s = perf_counter() - estimate_started

    if profile_callback is not None:
        totals = {
            "source_read_s": 0.0,
            "selection_s": 0.0,
            "conversion_s": 0.0,
            "destination_write_s": 0.0,
            "indptr_update_s": 0.0,
            "resize_s": 0.0,
        }
    else:
        totals = None

    def _read_block(pos: int, end: int):
        rows = obs_idx[pos:end]

        started = perf_counter()
        block = source_mat[rows, :]
        source_read_s = perf_counter() - started

        selection_s = 0.0
        if var_idx is not None:
            started = perf_counter()
            block = block[:, var_idx]
            selection_s = perf_counter() - started

        started = perf_counter()
        block = sp.csr_matrix(block)
        conversion_s = perf_counter() - started
        return block, source_read_s, selection_s, conversion_s

    def _iter_blocks():
        for pos in range(0, n_out, chunk_size):
            end = min(pos + chunk_size, n_out)
            yield pos, end, *_read_block(pos, end)

    blocks = _iter_blocks()
    first_entry = next(blocks, None)
    first_block = first_entry[2] if first_entry is not None else None
    data_dtype = source_mat.dtype if hasattr(source_mat, "dtype") else np.float64
    indices_dtype = _source_sparse_indices_dtype(source_mat) or np.dtype(np.int32)
    if first_block is not None and first_block.nnz > 0:
        data_dtype = first_block.data.dtype
        indices_dtype = np.promote_types(indices_dtype, first_block.indices.dtype)

    # An output dataset is extendable when its source is, and when it grows while it is written.
    use_fixed = estimated_nnz is not None and var_idx is None
    extendable = _extendable_datasets(source_mat)
    extendable.update(data=extendable["data"] or not use_fixed, indices=extendable["indices"] or not use_fixed)

    if estimated_nnz is not None:
        alloc_size = estimated_nnz
    elif first_block is not None and first_block.nnz > 0:
        avg_nnz_per_row = first_block.nnz / max(1, first_block.shape[0])
        alloc_size = max(1024, int(avg_nnz_per_row * n_out * 1.1))
    else:
        alloc_size = 1024

    dataset_setup_started = perf_counter()
    grp = f.create_group(h5_key)
    data_ds = grp.create_dataset(
        "data",
        shape=(alloc_size,),
        maxshape=(None,) if extendable["data"] else None,
        dtype=data_dtype,
        **policy.sparse_kwargs("data"),
    )
    indices_ds = grp.create_dataset(
        "indices",
        shape=(alloc_size,),
        maxshape=(None,) if extendable["indices"] else None,
        dtype=indices_dtype,
        **policy.sparse_kwargs("indices"),
    )
    dataset_setup_s = perf_counter() - dataset_setup_started

    indptr = np.zeros(n_out + 1, dtype=np.int64)
    row_pos = 0
    nnz_pos = 0

    def _ensure_capacity(required: int) -> None:
        if required <= data_ds.shape[0]:
            return
        new_size = max(data_ds.shape[0] * 2, required)
        data_ds.resize((new_size,))
        indices_ds.resize((new_size,))

    def _write_block(
        pos: int,
        end: int,
        block: sp.csr_matrix,
        source_read_s: float,
        selection_s: float,
        conversion_s: float,
    ) -> None:
        nonlocal row_pos, nnz_pos
        n_rows = block.shape[0]
        block_nnz = int(block.nnz)

        started = perf_counter()
        if block_nnz > 0:
            if not use_fixed:
                _ensure_capacity(nnz_pos + block_nnz)
            data_ds[nnz_pos : nnz_pos + block_nnz] = block.data
            indices_ds[nnz_pos : nnz_pos + block_nnz] = block.indices
        destination_write_s = perf_counter() - started

        started = perf_counter()
        row_nnz = np.diff(block.indptr).astype(np.int64, copy=False)
        if n_rows > 0:
            indptr[row_pos + 1 : row_pos + 1 + n_rows] = nnz_pos + np.cumsum(
                row_nnz, dtype=np.int64
            )
        indptr_update_s = perf_counter() - started

        row_pos += n_rows
        nnz_pos += block_nnz

        if profile_callback is not None:
            totals["source_read_s"] += source_read_s
            totals["selection_s"] += selection_s
            totals["conversion_s"] += conversion_s
            totals["destination_write_s"] += destination_write_s
            totals["indptr_update_s"] += indptr_update_s
            _emit_write_profile(
                profile_callback,
                "sparse_chunk",
                component=h5_key,
                row_start=pos,
                row_end=end,
                rows=n_rows,
                nnz=block_nnz,
                source_read_s=source_read_s,
                selection_s=selection_s,
                conversion_s=conversion_s,
                destination_write_s=destination_write_s,
                indptr_update_s=indptr_update_s,
                output_bytes=_h5_file_size(f),
            )

    if first_entry is not None:
        _write_block(*first_entry)
    for entry in blocks:
        _write_block(*entry)

    resize_started = perf_counter()
    if not use_fixed:
        data_ds.resize((nnz_pos,))
        indices_ds.resize((nnz_pos,))
    elif nnz_pos != alloc_size:
        raise RuntimeError(f"{h5_key}: {nnz_pos} stored entries were written, {alloc_size} were expected")
    if totals is not None:
        totals["resize_s"] = perf_counter() - resize_started

    # Keep small outputs coherent on disk so AnnData will not recreate the
    # mixed int32/int64 CSR layout that triggered the repeated SciPy upcast.
    indices_dtype = np.dtype(indices_ds.dtype)
    if (
        indices_dtype == np.dtype(np.int32)
        and max(int(n_out), int(n_vars_out), int(nnz_pos)) <= _INT32_MAX
    ):
        stored_indptr = indptr.astype(np.int32, copy=False)
    else:
        stored_indptr = indptr

    finalize_started = perf_counter()
    grp.create_dataset(
        "indptr",
        data=stored_indptr,
        maxshape=(None,) if extendable["indptr"] else None,
        **policy.sparse_kwargs("indptr"),
    )
    write_sparse_csr_group_attrs(grp, shape=(n_out, n_vars_out), encoding=encoding)
    finalize_s = perf_counter() - finalize_started

    if profile_callback is not None:
        _emit_write_profile(
            profile_callback,
            "sparse_component",
            component=h5_key,
            rows=n_out,
            columns=n_vars_out,
            nnz=nnz_pos,
            chunk_size=chunk_size,
            fixed_allocation=use_fixed,
            normalization_s=normalize_s,
            adaptive_chunk_s=adaptive_s,
            nnz_estimation_s=estimate_s,
            dataset_setup_s=dataset_setup_s,
            finalize_s=finalize_s,
            total_s=perf_counter() - component_started,
            output_bytes=_h5_file_size(f),
            **totals,
        )


def _write_dense_subsetted(
    f,
    h5_key: str,
    matrix,
    obs_idx: np.ndarray,
    var_idx: np.ndarray | None,
    chunk_size: int,
    compression_policy: CompressionPolicy | dict | None = None,
    profile_callback: _WriteProfileCallback | None = None,
):
    """Write a row/col-subsetted dense matrix to *f[h5_key]* in chunks."""
    import h5py

    component_started = perf_counter()
    policy = _as_compression_policy(compression_policy)
    if hasattr(matrix, "to_numpy"):
        matrix = matrix.to_numpy()
    n_out = obs_idx.size
    n_vars_out = var_idx.size if var_idx is not None else matrix.shape[1]
    out_dtype = np.dtype(getattr(matrix, "dtype", np.float64))
    # Extendable when the source is a dataset of a file that is; a matrix in memory gives a fixed one, like AnnData.
    extendable = isinstance(matrix, h5py.Dataset) and matrix.maxshape is not None and matrix.maxshape[0] is None

    ds = f.create_dataset(
        h5_key,
        shape=(n_out, n_vars_out),
        maxshape=(None, n_vars_out) if extendable else None,
        dtype=out_dtype,
        **policy.dense_kwargs(),
    )
    ds.attrs["encoding-type"] = "array"
    ds.attrs["encoding-version"] = "0.2.0"

    totals = {
        "source_read_s": 0.0,
        "selection_s": 0.0,
        "conversion_s": 0.0,
        "destination_write_s": 0.0,
    }

    for pos in range(0, n_out, chunk_size):
        end = min(pos + chunk_size, n_out)
        rows = obs_idx[pos:end]

        started = perf_counter()
        # h5py takes rows in ascending order only, each once.
        unique, inverse = np.unique(rows, return_inverse=True)
        block = matrix[unique, :]
        if unique.size != rows.size or not np.array_equal(unique, rows):
            block = block[inverse]
        source_read_s = perf_counter() - started

        selection_s = 0.0
        if var_idx is not None:
            started = perf_counter()
            block = block[:, var_idx]
            selection_s = perf_counter() - started

        started = perf_counter()
        if sp.issparse(block):
            block = block.toarray()
        block = np.asarray(block, dtype=out_dtype)
        conversion_s = perf_counter() - started

        started = perf_counter()
        ds[pos:end, :] = block
        destination_write_s = perf_counter() - started
        if profile_callback is not None:
            totals["source_read_s"] += source_read_s
            totals["selection_s"] += selection_s
            totals["conversion_s"] += conversion_s
            totals["destination_write_s"] += destination_write_s
            _emit_write_profile(
                profile_callback,
                "dense_chunk",
                component=h5_key,
                row_start=pos,
                row_end=end,
                rows=end - pos,
                source_read_s=source_read_s,
                selection_s=selection_s,
                conversion_s=conversion_s,
                destination_write_s=destination_write_s,
                output_bytes=_h5_file_size(f),
            )

    if profile_callback is not None:
        _emit_write_profile(
            profile_callback,
            "dense_component",
            component=h5_key,
            rows=n_out,
            columns=n_vars_out,
            chunk_size=chunk_size,
            total_s=perf_counter() - component_started,
            output_bytes=_h5_file_size(f),
            **totals,
        )


def _write_subsetted_matrix(
    f,
    h5_key: str,
    matrix,
    obs_idx: np.ndarray,
    var_idx: np.ndarray | None,
    chunk_size: int,
    compression_policy: CompressionPolicy | dict | None = None,
    profile_callback: _WriteProfileCallback | None = None,
):
    """Dispatch to the legacy Python sparse or dense chunked writer.

    Emits (via ``profile_callback``) exactly one ``sparse_component`` or
    ``dense_component`` event per call, followed by one ``component_flush``
    event that measures the HDF5 flush after the chunked writer completes.

    The native engine treats ``chunk_size`` as a row-count ceiling and also
    enforces its byte-buffer limit. This fallback retains the historical
    coupled read/write stride for rollback compatibility.
    """
    from .matrix_source import _is_sparse_matrix_like

    if _is_identity_index(var_idx, matrix.shape[1]):
        var_idx = None

    if compression_policy is None:
        policy = CompressionPolicy.from_matrix(matrix)
    else:
        policy = _as_compression_policy(compression_policy)

    writer = _write_sparse_subsetted if _is_sparse_matrix_like(matrix) else _write_dense_subsetted

    if profile_callback is None:
        writer(f, h5_key, matrix, obs_idx, var_idx, chunk_size, compression_policy=policy)
        return

    output_bytes_before = _h5_file_size(f)
    write_started = perf_counter()
    writer(
        f,
        h5_key,
        matrix,
        obs_idx,
        var_idx,
        chunk_size,
        compression_policy=policy,
        profile_callback=profile_callback,
    )
    write_s = perf_counter() - write_started

    flush_started = perf_counter()
    f.flush()
    flush_s = perf_counter() - flush_started
    _emit_write_profile(
        profile_callback,
        "component_flush",
        component=h5_key,
        kind="matrix",
        write_s=write_s,
        hdf5_flush_s=flush_s,
        total_s=perf_counter() - write_started,
        output_bytes_before=output_bytes_before,
        output_bytes=_h5_file_size(f),
    )
