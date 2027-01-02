"""Total-count normalization for AnnData (in-memory and backed)."""


import h5py
import numpy as np
from anndata import AnnData
from scipy.sparse import issparse

from .._warnings import warn
from ..io.anndata_io import copy_h5_attrs
from ..io.backed_adapter import BackedAnnDataAdapter
from ..io.chunking import (
    DEFAULT_BACKED_READ_CHUNK_SIZE,
    resolve_backed_write_chunk_size,
)
from ..io.matrix_source import MatrixSource
from ..io.native_h5ad import (
    NativeCapabilityError,
    backed_io_engine,
    native_matrix_info,
    native_transform_matrix,
    read_natively,
)
from ..io.rewrite import run_rewrite

#: Stored entries that the Python engine normalizes at a time.
_ENTRIES_PER_PIECE = 1 << 24


def _safe_row_scale(target_sum: float, row_sums: np.ndarray) -> np.ndarray:
    """Return ``target_sum / row_sums``, with a scale of 0 for rows whose sum is <= 0.

    Every normalize path in this module uses it. A row with a scale of 0 becomes zero: unchanged
    if its values are zero, as they are for counts.
    """
    return np.divide(
        target_sum,
        row_sums,
        out=np.zeros_like(row_sums, dtype=np.float64),
        where=row_sums > 0,
    )


def normalize_anndata(
    adata: AnnData,
    target_sum: float = 1e4,
    log_transform: bool = True,
    log_base: float | None = None,
    pseudocount: float = 1.0,
    layer: str | None = None,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    dtype_out: str = "float32",
    inplace: bool = True,
    layer_added: str | None = None,
    backed_write_chunk_size: int | None = None,
) -> AnnData | None:
    """Scale every cell to the same total count, then log-transform the values.

    Each value is divided by the total of its cell and multiplied by `target_sum`; a cell whose
    total is zero stays zero. With `log_transform`, each nonzero value `x` then becomes
    `log(x + pseudocount) / ln(log_base)`. The result replaces the matrix it is computed from,
    `X` or `layer`, unless `layer_added` is given.

    For a backed `adata` with `inplace=True`, the file is rewritten with the result, also if
    [`set_auto_persist`][actionet.set_auto_persist] is off, and with the edits made to the object
    since it was last written
    ([what a rewrite stores][what-a-backed-file-contains-after-a-rewrite]).
    A backed `X` is normalized from its file, without loading it into memory; a result in a layer
    is then loaded, as AnnData holds layers in memory.

    Parameters
    ----------
    adata : AnnData
        Cells x genes, in memory or backed.
    target_sum : float
        Total of every cell after scaling.
    log_transform : bool
        Log-transform the scaled values. If `False`, only scale them.
    log_base : float or None
        Base of the logarithm, not `1`. `None` uses the natural logarithm.
    pseudocount : float
        Value added to nonzero values before the logarithm; `1` gives `log1p`. Must be positive
        with `log_transform` (see Notes).
    layer : str or None
        Layer to use. `None` uses `X`. A layer of a backed object is used as it is in memory
        ([layers of a backed object][layers-of-a-backed-object]).
    backed_chunk_size : int
        Largest number of rows read at a time to sum the cells of a backed `adata`. A sparse
        `X` is summed in one pass over its stored values. Not used with `inplace=False`. `8192`
        by default.
    dtype_out : str
        Data type of the result for a backed `adata` with `inplace=True`: `"float32"` or
        `"float64"`. Otherwise the result is `float64`.
    inplace : bool
        Change `adata` itself. If `False`, return the result as a new object, in memory also for
        a backed `adata`, and leave `adata` unchanged.
    layer_added : str or None
        Layer to write the result to, replacing a layer of that name. `None` replaces the
        matrix of `layer`.
    backed_write_chunk_size : int or None
        Largest number of rows (columns of a CSC file) that a rewrite of a backed file copies
        at a time. `None` uses `16384`.

    Returns
    -------
    AnnData or None
        The normalized copy if `inplace=False`, otherwise `None`. The result is in `adata.X`,
        `adata.layers[layer]` or `adata.layers[layer_added]`. In memory a sparse result is CSR;
        a backed `X` keeps its format.

    Raises
    ------
    ValueError
        If `target_sum` or `log_base` is not positive, `log_base` is `1`, `dtype_out` is not
        `"float32"` or `"float64"`, `pseudocount` is not positive with `log_transform`, or
        `layer_added` equals `layer`; if `inplace=True` and `adata` is a view of a backed
        object, or a backed `adata` was opened read-only; if `layer` is not in `adata.layers`.
    actionet.io.BackedFileLockError
        If another process holds the backed file.

    Warns
    -----
    UserWarning
        If `log_transform=True` and an in-memory sparse matrix has negative values, whose
        logarithm can be NaN.

    See Also
    --------
    - [`create_lazy_transform`][actionet.create_lazy_transform]: Normalize a backed `X` as it
      is read, without rewriting the file.

    Notes
    -----
    Zeros stay zero, in sparse and dense matrices alike. With `pseudocount=1` this is what the
    formula gives; with another `pseudocount` the formula would give `log(pseudocount)`. With
    `pseudocount` below 1, small nonzero values become negative, and so smaller than the zeros.

    A backed file normalized with `dtype_out="float64"` and the same data in memory agree up to
    rounding.

    Examples
    --------
    >>> import actionet as an
    >>> an.normalize_anndata(adata, layer_added="logcounts")  # the counts stay in X
    """
    backed_chunk_size, backed_write_chunk_size = resolve_backed_write_chunk_size(
        backed_chunk_size,
        backed_write_chunk_size,
    )

    if target_sum <= 0:
        raise ValueError("target_sum must be positive.")
    if log_base is not None and (log_base <= 0 or np.isclose(log_base, 1.0)):
        raise ValueError("log_base must be positive and not 1.")
    if log_transform and pseudocount <= 0:
        raise ValueError("`pseudocount` must be > 0 when `log_transform=True`.")
    if layer_added is not None and layer is not None and layer_added == layer:
        raise ValueError("`layer_added` must differ from `layer`.")

    message = f"dtype_out must be 'float32' or 'float64', got {dtype_out!r}."
    try:
        out_dtype = np.dtype(dtype_out)
    except TypeError:  # not a dtype at all, such as "foo"
        raise ValueError(message) from None
    if out_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(message)

    if not inplace:
        if getattr(adata, "isbacked", False):
            adata = adata.to_memory()
        else:
            adata = adata.copy()

    source = MatrixSource(adata, layer=layer)
    parameters = dict(target_sum=target_sum, log_transform=log_transform, log_base=log_base, pseudocount=pseudocount)
    if source.is_backed:
        _normalize_backed(
            source,
            layer_added=layer_added,
            read_chunk_size=backed_chunk_size,
            write_chunk_size=backed_write_chunk_size,
            dtype_out=out_dtype,
            **parameters,
        )
    else:
        normalized = _normalize_matrix_in_memory(source.matrix, **parameters)
        target = layer if layer_added is None else layer_added
        if target is None:
            adata.X = normalized
        else:
            adata.layers[target] = normalized

    if inplace:
        return None
    return adata


def _apply_log_transform(arr, pseudocount: float, log_scale: float | None) -> None:
    """In-place log transform: ``log(arr + pseudocount) / log(base)``.

    With a *pseudocount* of 1.0 (the default) it is ``np.log1p``, exact for small values. Zeros stay
    zero for every pseudocount, so that sparse and dense storage give the same matrix.
    """
    if np.isclose(pseudocount, 1.0):
        np.log1p(arr, out=arr)
    else:
        nonzero = arr != 0
        np.add(arr, pseudocount, out=arr, where=nonzero)
        np.log(arr, out=arr, where=nonzero)
    if log_scale is not None and not np.isclose(log_scale, 1.0):
        arr *= log_scale


def _normalize_matrix_in_memory(
    matrix,
    target_sum: float,
    log_transform: bool,
    log_base: float | None,
    pseudocount: float = 1.0,
):
    """Return a normalized in-memory copy of ``matrix``.

    The input is never modified. Sparse inputs are returned as CSR.
    """
    if issparse(matrix):
        X = matrix.tocsr(copy=True).astype(np.float64, copy=False)

        row_sums = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
        scaling = _safe_row_scale(target_sum, row_sums)

        if X.nnz > 0:
            row_nnz = np.diff(X.indptr)
            X.data *= np.repeat(scaling, row_nnz)

            if log_transform:
                if X.data.min() < 0:
                    warn(
                        f"Matrix contains negative values (min={X.data.min():.4g}). "
                        "log transform is only meaningful for non-negative data; "
                        "results may contain NaN.",
                    )
                log_scale = 1.0 if log_base is None else 1.0 / np.log(log_base)
                _apply_log_transform(X.data, pseudocount, log_scale)
        return X

    arr = np.array(matrix, dtype=np.float64, copy=True)
    row_sums = arr.sum(axis=1)
    scaling = _safe_row_scale(target_sum, row_sums)

    arr *= scaling[:, np.newaxis]

    if log_transform:
        log_scale = 1.0 if log_base is None else 1.0 / np.log(log_base)
        _apply_log_transform(arr, pseudocount, log_scale)
    return arr


def _normalize_values(
    values: np.ndarray,
    scale: np.ndarray,
    *,
    log_transform: bool,
    log_scale: float,
    pseudocount: float,
    dtype_out: np.dtype,
) -> np.ndarray:
    """A scaled and log-transformed copy of ``values``; ``scale`` broadcasts to it.

    Computed in double and rounded once, at the end, like the native engine.
    """
    values = np.array(values, dtype=np.float64)
    values *= scale
    if log_transform:
        _apply_log_transform(values, pseudocount, log_scale)
    return values.astype(dtype_out, copy=False)


def _entry_scales(scaling: np.ndarray, indptr: np.ndarray, start: int, stop: int) -> np.ndarray:
    """The scale of the row of each stored entry of a CSR matrix in ``[start, stop)``."""
    return np.repeat(scaling, np.diff(np.clip(indptr, start, stop)))


def _normalize_in_memory_layer(matrix, scaling: np.ndarray, chunk_size: int, **value_parameters):
    """A normalized copy of a layer that AnnData holds in memory: CSR if it is sparse. In pieces, for the memory."""
    dtype_out = value_parameters["dtype_out"]
    if issparse(matrix):
        normalized = matrix.tocsr(copy=True)
        values, count = normalized.data, normalized.data.size
        out = np.empty(count, dtype=dtype_out)
        for start in range(0, count, _ENTRIES_PER_PIECE):
            stop = min(start + _ENTRIES_PER_PIECE, count)
            scale = _entry_scales(scaling, normalized.indptr, start, stop)
            out[start:stop] = _normalize_values(values[start:stop], scale, **value_parameters)
        normalized.data = out
        return normalized
    out = np.empty(matrix.shape, dtype=dtype_out)
    for start in range(0, matrix.shape[0], chunk_size):
        rows = slice(start, start + chunk_size)
        out[rows] = _normalize_values(matrix[rows], scaling[rows, np.newaxis], **value_parameters)
    return out


# ---------------------------------------------------------------------------
# Backed objects
# ---------------------------------------------------------------------------


def _normalize_backed(
    source: MatrixSource,
    *,
    target_sum: float,
    log_transform: bool,
    log_base: float | None,
    pseudocount: float,
    layer_added: str | None,
    read_chunk_size: int,
    write_chunk_size: int,
    dtype_out: np.dtype,
) -> None:
    """Normalize ``X`` or a layer of a backed object, and write the object with the result."""
    adata = source.adata
    adapter = BackedAnnDataAdapter(adata)
    if adata.is_view or not adapter.writable:
        raise ValueError(
            "Normalizing a backed AnnData rewrites its file, so it needs a writable object that is not a view. "
            'Re-open with `ad.read_h5ad(path, backed="r+")`, or load it with `adata.to_memory()`.'
        )
    target = layer_added or source.layer
    scaling = _safe_row_scale(target_sum, source.row_sums(chunk_size=read_chunk_size))
    value_parameters = dict(
        log_transform=log_transform,
        log_scale=1.0 if log_base is None else 1.0 / np.log(log_base),
        pseudocount=pseudocount,
        dtype_out=dtype_out,
    )

    if not source.reads_file:  # AnnData keeps layers in memory
        previous = adata.layers.get(target)
        adata.layers[target] = _normalize_in_memory_layer(source.matrix, scaling, write_chunk_size, **value_parameters)
        try:
            run_rewrite(adata, chunk_size=write_chunk_size)
        except BaseException:  # a second try must not normalize twice
            if previous is None:
                del adata.layers[target]
            else:
                adata.layers[target] = previous
            raise
        return

    source_path = "X" if source.layer is None else f"layers/{source.layer}"
    target_path = "X" if target is None else f"layers/{target}"
    # The matrix whose indices the new layer can share.
    structure_path = source_path if source.is_sparse and target_path != source_path else None

    def fill(destination_path: str) -> None:
        if native:
            native_transform_matrix(
                adapter.filename,
                f"/{source_path}",
                destination_path,
                f"/{target_path}",
                row_scale=scaling,
                apply_log=log_transform,
                pseudocount=pseudocount,
                log_scale=value_parameters["log_scale"],
                output_dtype=dtype_out,
                max_rows_per_batch=write_chunk_size,
                destination_structure_path=structure_path and f"/{structure_path}",
            )
        else:
            _write_normalized(
                source, destination_path, target_path, scaling, structure_path, write_chunk_size, **value_parameters
            )

    native = _native_normalization(adapter, source, source_path, dtype_out)
    run_rewrite(
        adata,
        fill={target_path: fill},
        load=() if target is None else (target_path,),
        chunk_size=write_chunk_size,
    )


def _native_normalization(adapter: BackedAnnDataAdapter, source: MatrixSource, path: str, dtype_out: np.dtype) -> bool:
    """Whether the native engine normalizes this matrix."""
    if dtype_out not in (np.dtype(np.float32), np.dtype(np.float64)):
        if backed_io_engine() == "native":
            raise NativeCapabilityError("The native backed normalization engine supports float32 or float64 output")
        return False
    location = adapter.matrix_location(source.matrix, path)
    return read_natively(adapter, lambda: native_matrix_info(location, preserve_layout=True)) is not None


def _dataset_create_kwargs_like(
    src_ds,
    *,
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> dict:
    """``create_dataset`` arguments for a dataset like ``src_ds``, as the native engine writes it.

    It keeps the filters (compression, shuffle, checksum) and the chunks, and its first dimension is
    unlimited when that of ``src_ds`` is.
    """
    kwargs = {
        "shape": shape,
        "dtype": dtype,
    }
    if getattr(src_ds, "compression", None) is not None:
        kwargs["compression"] = src_ds.compression
        if src_ds.compression_opts is not None:
            kwargs["compression_opts"] = src_ds.compression_opts
    if getattr(src_ds, "shuffle", False):
        kwargs["shuffle"] = True
    if getattr(src_ds, "fletcher32", False):
        kwargs["fletcher32"] = True
    if getattr(src_ds, "maxshape", None) and src_ds.maxshape[0] is None:
        kwargs["maxshape"] = (None, *shape[1:])
    if getattr(src_ds, "chunks", None) is not None and all(dim > 0 for dim in shape):
        chunks = tuple(
            min(int(src_chunk), int(dim)) for src_chunk, dim in zip(src_ds.chunks, shape)
        )
        if all(chunk > 0 for chunk in chunks):
            kwargs["chunks"] = chunks
    return kwargs


def _write_normalized(
    source: MatrixSource,
    destination_path: str,
    path: str,
    scaling: np.ndarray,
    structure_path: str | None,
    chunk_size: int,
    **value_parameters,
) -> None:
    """Stream a normalized matrix into the new file with h5py, for the Python engine."""
    stored = BackedAnnDataAdapter(source.adata).file_handle["X" if source.layer is None else f"layers/{source.layer}"]
    dtype_out = value_parameters["dtype_out"]
    with h5py.File(destination_path, "r+") as file:
        if not source.is_sparse:
            data = file.create_dataset(path, **_dataset_create_kwargs_like(stored, shape=source.shape, dtype=dtype_out))
            copy_h5_attrs(stored, data)
            for start in range(0, source.n_obs, chunk_size):
                rows = slice(start, start + chunk_size)
                data[rows] = _normalize_values(stored[rows], scaling[rows, np.newaxis], **value_parameters)
            return

        group = file.create_group(path)
        copy_h5_attrs(stored, group)
        stored.copy("indptr", group, name="indptr")
        if structure_path is None:
            stored.copy("indices", group, name="indices")
        else:
            group["indices"] = file[structure_path]["indices"]
        count = stored["data"].shape[0]
        data = group.create_dataset("data", **_dataset_create_kwargs_like(stored["data"], shape=(count,), dtype=dtype_out))
        by_row = source.backed_sparse_format() == "csr"
        indptr = stored["indptr"][...]
        for start in range(0, count, _ENTRIES_PER_PIECE):
            stop = min(start + _ENTRIES_PER_PIECE, count)
            if by_row:
                scale = _entry_scales(scaling, indptr, start, stop)
            else:
                scale = scaling[stored["indices"][start:stop]]
            data[start:stop] = _normalize_values(stored["data"][start:stop], scale, **value_parameters)
