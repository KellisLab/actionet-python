"""Total-count normalization for AnnData (in-memory and backed)."""

import warnings
from typing import Optional

import h5py
import numpy as np
from anndata import AnnData
from scipy.sparse import issparse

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
)
from ..io.rewrite import run_rewrite


def _safe_row_scale(target_sum: float, row_sums: np.ndarray) -> np.ndarray:
    """Return ``target_sum / row_sums`` with zero rows mapped to zero scale.

    All five normalize paths in this module share the same divide-with-guard
    pattern: rows whose sum is <= 0 get a scale of 0 (so their data survives
    unchanged, effectively skipping normalization for those rows). Factoring
    the idiom out keeps the arithmetic in one place.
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
    log_base: Optional[float] = None,
    pseudocount: float = 1.0,
    layer: str | None = None,
    backed_chunk_size: int = DEFAULT_BACKED_READ_CHUNK_SIZE,
    dtype_out: str = "float32",
    inplace: bool = True,
    layer_added: str | None = None,
    backed_write_chunk_size: int | None = None,
) -> Optional[AnnData]:
    """Total-count normalization with optional log transform.

    Mimics the R ``normalize.ace`` function: each cell's counts are scaled
    to *target_sum*, then (by default) a ``log(x + pseudocount)`` transform
    is applied.  Works for both in-memory and HDF5-backed AnnData objects.

    A backed object is written to its file again with the normalized matrix,
    atomically and as it is in memory: edits made since the last write are
    saved too, also with :func:`actionet.set_auto_persist` off.  ``X`` is
    streamed from the file.  With ``layer_added``, the new layer shares the
    ``indices`` of ``X`` in the file.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    target_sum : float, optional (default: 1e4)
        Target total count per cell after scaling.
    log_transform : bool, optional (default: True)
        If ``True``, apply ``log(x + pseudocount)`` (optionally with a custom
        base) after scaling.  Set to ``False`` for scaling only.
    log_base : float or None, optional (default: None)
        Logarithm base for the log step.  ``None`` uses the natural logarithm.
        Ignored when *log_transform* is ``False``.
    pseudocount : float, optional (default: 1.0)
        Value added to each scaled count before taking the log.  Must be
        positive when *log_transform* is ``True``.  The default of ``1.0``
        is identical to the classic ``log1p`` transform.  Ignored when
        *log_transform* is ``False``.
    layer : str or None, optional (default: None)
        Layer to normalize.  ``None`` uses ``adata.X``.
    backed_chunk_size : int, optional (default: 8192)
        Number of rows per chunk for backed row-stat computation
        (read/compute path). Ignored for in-memory objects.
    dtype_out : str, optional (default: "float32")
        Output dtype for backed normalization blocks.
    inplace : bool, optional (default: True)
        If ``True``, normalize in place and return ``None``; otherwise
        return a modified copy.
    layer_added : str or None, optional (default: None)
        If provided, write normalized values to ``adata.layers[layer_added]``
        instead of overwriting the input matrix. In backed mode this requires
        a writable handle (``backed='r+'``), and any existing
        ``layers[layer_added]`` is overwritten.
    backed_write_chunk_size : int or None, optional (default: None)
        Number of rows per transform/write chunk in backed mode. ``None``
        uses the shared write default of ``16384``. Atlas-scale HDF5 writes
        may benefit from starting with ``32768``; larger values use
        proportionally more temporary memory.

    Returns
    -------
    AnnData or None
        Modified copy if ``inplace=False``, otherwise ``None``.

    Raises
    ------
    ValueError
        If ``target_sum`` or ``log_base`` is not positive, if ``pseudocount``
        is not positive when *log_transform* is ``True``, if ``layer_added``
        equals ``layer``, or if a backed AnnData object is read-only.
    """
    backed_chunk_size, backed_write_chunk_size = resolve_backed_write_chunk_size(
        backed_chunk_size,
        backed_write_chunk_size,
    )

    if target_sum <= 0:
        raise ValueError("target_sum must be positive.")
    if log_base is not None and log_base <= 0:
        raise ValueError("log_base must be positive.")
    if log_transform and pseudocount <= 0:
        raise ValueError("`pseudocount` must be > 0 when `log_transform=True`.")
    if layer_added is not None and layer is not None and layer_added == layer:
        raise ValueError("`layer_added` must differ from `layer`.")

    out_dtype = np.dtype(dtype_out)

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


def _apply_log_transform(arr, pseudocount: float, log_scale: Optional[float]) -> None:
    """In-place log transform: ``log(arr + pseudocount) / log(base)``.

    When *pseudocount* is 1.0 (the default), the faster ``np.log1p`` kernel
    is used so existing behaviour is bit-for-bit identical.
    """
    if np.isclose(pseudocount, 1.0):
        np.log1p(arr, out=arr)
    else:
        arr += pseudocount
        np.log(arr, out=arr)
    if log_scale is not None and not np.isclose(log_scale, 1.0):
        arr *= log_scale


def _normalize_matrix_in_memory(
    matrix,
    target_sum: float,
    log_transform: bool,
    log_base: Optional[float],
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
                    warnings.warn(
                        f"Matrix contains negative values (min={X.data.min():.4g}). "
                        "log transform is only meaningful for non-negative data; "
                        "results may contain NaN.",
                        stacklevel=2,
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


def _normalize_block(
    block,
    scale: np.ndarray,
    *,
    log_transform: bool,
    log_scale: float,
    pseudocount: float,
    dtype_out: np.dtype,
):
    """A normalized copy of a block of rows: CSR for sparse input, else dense."""
    if issparse(block):
        block = block.tocsr(copy=True).astype(dtype_out, copy=False)
        if block.nnz > 0:
            block.data *= np.repeat(scale, np.diff(block.indptr))
            if log_transform:
                _apply_log_transform(block.data, pseudocount, log_scale)
        return block
    block = np.array(block, dtype=dtype_out)
    block *= scale[:, np.newaxis]
    if log_transform:
        _apply_log_transform(block, pseudocount, log_scale)
    return block


# ---------------------------------------------------------------------------
# Backed objects
# ---------------------------------------------------------------------------


def _normalize_backed(
    source: MatrixSource,
    *,
    target_sum: float,
    log_transform: bool,
    log_base: Optional[float],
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
    block_parameters = dict(
        log_transform=log_transform,
        log_scale=1.0 if log_base is None else 1.0 / np.log(log_base),
        pseudocount=pseudocount,
        dtype_out=dtype_out,
    )

    if not source.reads_file:  # AnnData keeps layers in memory
        adata.layers[target] = _normalize_block(source.matrix, scaling, **block_parameters)
        run_rewrite(adata, chunk_size=write_chunk_size)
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
                log_scale=block_parameters["log_scale"],
                output_dtype=dtype_out,
                max_rows_per_batch=write_chunk_size,
                destination_structure_path=structure_path and f"/{structure_path}",
            )
        else:
            _write_normalized(
                source, destination_path, target_path, scaling, structure_path, write_chunk_size, **block_parameters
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
    return native_matrix_info(adapter.matrix_location(source.matrix, path), preserve_layout=True) is not None


def _dataset_create_kwargs_like(
    src_ds,
    *,
    shape: tuple[int, ...],
    dtype: np.dtype,
) -> dict:
    """Build create_dataset kwargs that preserve codec settings best-effort."""
    kwargs = {
        "shape": shape,
        "dtype": dtype,
    }
    if getattr(src_ds, "compression", None) is not None:
        kwargs["compression"] = src_ds.compression
        if src_ds.compression_opts is not None:
            kwargs["compression_opts"] = src_ds.compression_opts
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
    *,
    dtype_out: np.dtype,
    **block_parameters,
) -> None:
    """Stream a normalized matrix into the new file with h5py, for the Python engine.

    A CSC source is stored as CSR: rows are what can be read and scaled in blocks.
    """
    stored = BackedAnnDataAdapter(source.adata).file_handle["X" if source.layer is None else f"layers/{source.layer}"]
    with h5py.File(destination_path, "r+") as file:
        if not source.is_sparse:
            data = file.create_dataset(path, **_dataset_create_kwargs_like(stored, shape=source.shape, dtype=dtype_out))
            copy_h5_attrs(stored, data)
        else:
            group = file.create_group(path)
            copy_h5_attrs(stored, group)
            group.attrs["encoding-type"] = "csr_matrix"
            same_structure = source.backed_sparse_format() == "csr"
            if same_structure:
                indptr = stored["indptr"][...]
                stored.copy("indptr", group, name="indptr")
                if structure_path is not None:
                    group["indices"] = file[structure_path]["indices"]
                else:
                    stored.copy("indices", group, name="indices")
            else:
                counts = source.nnz_row_counts(chunk_size=chunk_size)
                indptr = np.concatenate([[0], np.cumsum(counts)]).astype(stored["indptr"].dtype)
                group.create_dataset(
                    "indptr", data=indptr,
                    **_dataset_create_kwargs_like(stored["indptr"], shape=indptr.shape, dtype=indptr.dtype),
                )
                group.create_dataset("indices", **_dataset_create_kwargs_like(
                    stored["indices"], shape=stored["indices"].shape, dtype=stored["indices"].dtype))
            data = group.create_dataset("data", **_dataset_create_kwargs_like(
                stored["data"], shape=stored["data"].shape, dtype=dtype_out))

        for chunk in source.iter_row_chunks(chunk_size=chunk_size):
            block = _normalize_block(chunk.block, scaling[chunk.start : chunk.end], dtype_out=dtype_out, **block_parameters)
            if not source.is_sparse:
                data[chunk.start : chunk.end] = block
                continue
            entries = slice(int(indptr[chunk.start]), int(indptr[chunk.end]))
            if block.nnz != entries.stop - entries.start:
                raise ValueError(f"Rows [{chunk.start}, {chunk.end}) store {entries.stop - entries.start} entries but "
                                 f"{block.nnz} values: the matrix has duplicate indices, which only the native engine "
                                 "can normalize.")
            data[entries] = block.data
            if not same_structure:
                group["indices"][entries] = block.indices
