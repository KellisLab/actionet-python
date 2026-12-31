"""Chunked matrix access for AnnData ``.X`` and ``.layers``.

This module provides :class:`MatrixSource`, a unified abstraction that
transparently handles both in-memory (dense / sparse) and backed (on-disk
HDF5) AnnData matrices.  All public ACTIONet functions that need to read
or transform the expression matrix use ``MatrixSource`` under the hood so
that backed AnnData objects are streamed in constant-memory row chunks
rather than materialised wholesale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator, Optional, Sequence

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from .compression import sparse_group_format

if TYPE_CHECKING:
    from .lazy_transform import LazyTransform


# Bytes of ``data`` (and ``indices``) that a sum over a whole backed sparse matrix reads at a time.
_ROW_SUM_BUFFER_BYTES = 16 * 1024 * 1024


def _is_sparse_matrix_like(X: object) -> bool:
    """Return ``True`` if *X* looks like a sparse matrix.

    Checks ``scipy.sparse.issparse``, a ``format`` attribute (backed sparse
    datasets expose this), and the HDF5 ``encoding-type`` group attribute.
    """
    if sp.issparse(X):
        return True

    fmt = getattr(X, "format", None)
    if isinstance(fmt, str) and fmt.lower() in {"csr", "csc", "coo", "bsr", "dia", "dok", "lil"}:
        return True

    group = getattr(X, "group", None)
    if group is not None and hasattr(group, "attrs"):
        enc = group.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode("utf-8", errors="ignore")
        if isinstance(enc, str) and ("csr" in enc or "csc" in enc):
            return True

    return False


@dataclass(frozen=True)
class MatrixChunk:
    """A contiguous row slice ``[start, end)`` of a matrix.

    Attributes
    ----------
    start : int
        First row index (inclusive).
    end : int
        Last row index (exclusive).
    block : array-like
        The ``(end - start, n_vars)`` sub-matrix.
    """
    start: int
    end: int
    block: object


def read_columns(
    source: MatrixSource,
    indices: Sequence[int] | np.ndarray,
    *,
    context: str,
    chunk_size: int = 8192,
    lazy_transform: Optional[LazyTransform] = None,
    n_threads: Optional[int] = None,
    prefer_sparse: bool = False,
    row_indices: Optional[Sequence[int]] = None,
):
    """Columns of a matrix, in memory or backed, in the order of *indices*.

    In-memory data (including in-memory layers on backed AnnData objects) keep
    their storage and dtype. A backed matrix is read through one operator, with
    *lazy_transform* applied, into a dense float64 array, or a sparse matrix if
    *prefer_sparse*. Backed AnnData views are resolved against their parent
    matrix (without *lazy_transform*).
    """
    if not source.is_backed:
        if row_indices is None:
            return source.matrix[:, indices]
        row_arr = np.asarray(row_indices, dtype=np.int64)
        return source.matrix[row_arr, :][:, indices]

    from .. import _core
    from .backed_adapter import BackedAnnDataAdapter, backed_view_selection
    from .operator import _backed_group_path, open_backed_operator_for

    col_arr = np.asarray(indices, dtype=np.int64)
    if col_arr.ndim != 1:
        raise ValueError(f"{context}: indices must be a 1D sequence")

    row_arr: Optional[np.ndarray] = None
    if row_indices is not None:
        row_arr = np.asarray(row_indices, dtype=np.int64)
        if row_arr.ndim != 1:
            raise ValueError(f"{context}: row_indices must be a 1D sequence")

    if getattr(source.adata, "is_view", False):
        if lazy_transform is not None:
            raise ValueError(
                f"{context}: lazy_transform is not supported on backed AnnData views."
            )
        parent, row_idx, col_idx = backed_view_selection(source.adata)
        parent_cols = col_idx[col_arr]
        parent_rows = row_idx if row_arr is None else row_idx[row_arr]

        parent_matrix = parent.X if source.layer is None else parent.layers[source.layer]
        if BackedAnnDataAdapter(parent).matrix_location(
            parent_matrix, _backed_group_path(source.layer)
        ) is None:
            return parent_matrix[parent_rows, :][:, parent_cols]

        if parent_rows.size == 0:
            if prefer_sparse:
                return sp.csc_matrix((0, parent_cols.size), dtype=np.float64)
            return np.empty((0, parent_cols.size), dtype=np.float64)

        is_all_rows = (
            parent_rows.size == parent.n_obs
            and np.array_equal(parent_rows, np.arange(parent.n_obs, dtype=np.int64))
        )
        with open_backed_operator_for(
            parent,
            layer=source.layer,
            context=context,
            chunk_size=chunk_size,
            n_threads=n_threads,
        ) as op:
            return _core.backed_take_columns(
                op,
                parent_cols,
                row_indices=None if is_all_rows else parent_rows,
                prefer_sparse=prefer_sparse,
            )

    if (
        source.layer is not None
        and lazy_transform is None
        and BackedAnnDataAdapter(source.adata).matrix_location(
            source.matrix, _backed_group_path(source.layer)
        ) is None
    ):
        if row_arr is None:
            return source.matrix[:, indices]
        return source.matrix[row_arr, :][:, indices]

    if row_arr is not None and row_arr.size == 0:
        if prefer_sparse:
            return sp.csc_matrix((0, col_arr.size), dtype=np.float64)
        return np.empty((0, col_arr.size), dtype=np.float64)

    with open_backed_operator_for(
        source.adata,
        layer=source.layer,
        context=context,
        chunk_size=chunk_size,
        lazy_transform=lazy_transform,
        source=source,
        n_threads=n_threads,
    ) as op:
        return _core.backed_take_columns(
            op,
            col_arr,
            row_indices=row_arr,
            prefer_sparse=prefer_sparse,
        )


class MatrixSource:
    """Unified matrix accessor for in-memory and backed AnnData matrices.

    Wraps either ``adata.X`` or ``adata.layers[layer]`` and exposes chunked
    iteration, aggregation, and matrix--vector product helpers that work
    identically on in-memory and HDF5-backed sparse data.

    Parameters
    ----------
    adata : AnnData
        The annotated data object.
    layer : str or None
        Which layer to access.  ``None`` (default) uses ``adata.X``.

    Attributes
    ----------
    shape : tuple[int, int]
        ``(n_obs, n_vars)``
    n_obs : int
        Number of observations (rows / cells).
    n_vars : int
        Number of variables (columns / genes).
    is_backed : bool
        Whether the underlying AnnData is in backed mode.
    is_sparse : bool
        Whether the underlying matrix is sparse (or sparse-on-disk).
    """

    def __init__(self, adata: AnnData, layer: Optional[str] = None):
        self.adata = adata
        self.layer = layer
        self.is_backed = bool(getattr(adata, "isbacked", False))

        if self.is_backed and getattr(adata, "is_view", False):
            if layer is not None and layer not in adata.layers:
                raise KeyError(f"Layer '{layer}' not found in adata.layers")
            from .backed_adapter import backed_view_selection

            parent, _, _ = backed_view_selection(adata)
            parent_matrix = parent.X if layer is None else parent.layers[layer]
            self.shape = tuple(int(v) for v in adata.shape)
            self.n_obs, self.n_vars = self.shape
            self.is_sparse = _is_sparse_matrix_like(parent_matrix)
            return

        matrix = self.matrix
        self.shape = tuple(int(v) for v in matrix.shape)
        self.n_obs, self.n_vars = self.shape
        self.is_sparse = _is_sparse_matrix_like(matrix)

    @property
    def matrix(self):
        """Return the raw underlying matrix (may be backed / lazy)."""
        if self.layer is None:
            return self.adata.X
        if self.layer not in self.adata.layers:
            raise KeyError(f"Layer '{self.layer}' not found in adata.layers")
        return self.adata.layers[self.layer]

    def to_memory(self):
        """Materialise the full matrix into RAM.

        Returns a copy so that mutations do not affect the source.
        """
        X = self.matrix
        if hasattr(X, "to_memory"):
            return X.to_memory()
        if sp.issparse(X):
            return X.copy()
        return np.asarray(X).copy()

    # ------------------------------------------------------------------
    # Row access
    # ------------------------------------------------------------------

    def get_rows(
        self,
        start: int,
        end: int,
        col_indices: Optional[Sequence[int]] = None,
    ):
        """Return rows ``[start, end)`` and optionally subset columns.

        Parameters
        ----------
        start, end : int
            Row range (0-indexed, half-open).
        col_indices : array-like of int, optional
            If given, only these columns are returned.
        """
        if not (0 <= start <= end <= self.n_obs):
            raise IndexError(f"Invalid row bounds [{start}, {end}) for n_obs={self.n_obs}")

        block = self.matrix[start:end, :]
        if col_indices is not None:
            block = block[:, np.asarray(col_indices, dtype=np.int64)]
        return block

    def iter_row_chunks(
        self,
        chunk_size: int = 8192,
        col_indices: Optional[Sequence[int]] = None,
    ) -> Iterator[MatrixChunk]:
        """Iterate over contiguous row chunks of the matrix.

        Parameters
        ----------
        chunk_size : int
            Maximum rows per chunk.
        col_indices : array-like of int, optional
            Column subset applied to every chunk.

        Yields
        ------
        MatrixChunk
        """
        chunk_size = int(max(1, chunk_size))
        for start in range(0, self.n_obs, chunk_size):
            end = min(start + chunk_size, self.n_obs)
            yield MatrixChunk(start=start, end=end, block=self.get_rows(start, end, col_indices=col_indices))

    def iter_selected_row_chunks(
        self,
        row_indices: Sequence[int],
        chunk_size: int = 8192,
        col_indices: Optional[Sequence[int]] = None,
    ) -> Iterator[tuple[np.ndarray, object]]:
        """Iterate over chunks of explicitly selected rows.

        Parameters
        ----------
        row_indices : array-like of int
            Row indices to include.
        chunk_size : int
            Maximum indices per chunk.
        col_indices : array-like of int, optional
            Column subset applied to every chunk.

        Yields
        ------
        (row_idx_chunk, block)
            A pair of the index array and the corresponding sub-matrix.
        """
        row_indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
        chunk_size = int(max(1, chunk_size))
        for pos in range(0, row_indices.size, chunk_size):
            rows = row_indices[pos:pos + chunk_size]
            block = self.matrix[rows, :]
            if col_indices is not None:
                block = block[:, np.asarray(col_indices, dtype=np.int64)]
            yield rows, block

    # ------------------------------------------------------------------
    # Row write
    # ------------------------------------------------------------------

    def set_rows(self, start: int, end: int, values) -> None:
        """Write a contiguous row block back to the source matrix.

        For backed sparse matrices this writes directly to the underlying
        h5py ``data`` array, bypassing anndata's deprecated ``__setitem__``
        entirely.  If the on-disk dtype differs from *values* (e.g. int64
        counts vs. float64 after normalisation), the ``data`` dataset is
        re-cast in constant-memory chunks before writing.

        For in-memory sparse matrices, the matrix is promoted to float64
        when the incoming values have a wider dtype (e.g. int64 -> float64)
        to avoid silent truncation by scipy's ``__setitem__``.
        """
        if not (0 <= start <= end <= self.n_obs):
            raise IndexError(f"Invalid row bounds [{start}, {end}) for n_obs={self.n_obs}")

        if self.is_backed and self.is_sparse:
            self._h5py_set_sparse_rows(start, end, values)
            return

        target = self.matrix

        # Promote in-memory sparse matrix dtype if needed to avoid
        # silent truncation (e.g. float64 values -> int64 matrix).
        new_dtype = values.dtype if hasattr(values, "dtype") else None
        if (
            not self.is_backed
            and sp.issparse(target)
            and new_dtype is not None
            and not np.can_cast(new_dtype, target.dtype, casting="same_kind")
        ):
            promoted = target.astype(new_dtype, copy=False)
            if self.layer is None:
                self.adata.X = promoted
            else:
                self.adata.layers[self.layer] = promoted
            target = promoted

        target[start:end, :] = values

    # ------------------------------------------------------------------
    # Direct h5py write helpers (backed sparse)
    # ------------------------------------------------------------------

    def _resolve_h5_group(self):
        """Return the raw h5py ``Group`` that stores the sparse matrix on disk.

        For ``.X`` this is ``file["X"]``; for a layer it is
        ``file["layers/<name>"]``.  Accesses the underlying ``h5py.File``
        directly, bypassing anndata's dataset wrappers.
        """
        from .backed_adapter import BackedAnnDataAdapter

        h5file = BackedAnnDataAdapter(self.adata).file_handle
        if self.layer is None:
            return h5file["X"]
        return h5file["layers"][self.layer]

    def backed_sparse_format(self) -> Optional[str]:
        """Return ``'csr'`` or ``'csc'`` for backed sparse storage when known."""
        if not (self.is_backed and self.is_sparse):
            return None

        fmt = getattr(self.matrix, "format", None)
        if isinstance(fmt, str):
            fmt = fmt.lower()
            if fmt in {"csr", "csc"}:
                return fmt

        return sparse_group_format(self._resolve_h5_group())

    @staticmethod
    def _h5py_cast_data_dataset(
        grp,
        target_dtype: np.dtype,
        copy_chunk: int = 10_000_000,
    ) -> None:
        """Re-cast the ``data`` dataset inside *grp* to *target_dtype*.

        Operates in constant memory by copying in chunks of *copy_chunk*
        elements to a temporary dataset, then swapping.  Peak RAM is
        ``copy_chunk * itemsize`` (80 MB at the default 10 M elements for
        float64).
        """
        old_ds = grp["data"]
        total = old_ds.shape[0]
        compression = old_ds.compression
        compression_opts = old_ds.compression_opts

        tmp_name = "__data_cast_tmp"
        if tmp_name in grp:
            del grp[tmp_name]
        new_ds = grp.create_dataset(
            tmp_name,
            shape=(total,),
            dtype=target_dtype,
            compression=compression,
            compression_opts=compression_opts,
        )

        for pos in range(0, total, copy_chunk):
            end = min(pos + copy_chunk, total)
            new_ds[pos:end] = old_ds[pos:end].astype(target_dtype)

        del grp["data"]
        grp.move(tmp_name, "data")

    def _h5py_set_sparse_rows(self, start: int, end: int, values) -> None:
        """Write rows ``[start, end)`` directly to the h5py sparse group.

        Validates that the incoming block preserves the sparsity structure
        (same nnz per row) and handles dtype promotion when needed.
        """
        sparse_format = self.backed_sparse_format()
        if sparse_format == "csc":
            raise ValueError(
                "Direct row-wise writes to CSC-backed sparse matrices are not "
                "supported. Rewrite the destination through CSR-backed storage."
            )

        values_csr = sp.csr_matrix(values) if not sp.issparse(values) else values.tocsr()

        grp = self._resolve_h5_group()
        indptr_ds = grp["indptr"]
        data_ds = grp["data"]

        ip_start = int(indptr_ds[start])
        ip_end = int(indptr_ds[end])
        expected_nnz = ip_end - ip_start

        actual_nnz = values_csr.nnz
        if actual_nnz != expected_nnz:
            raise ValueError(
                f"Sparsity structure changed: on-disk rows [{start}, {end}) "
                f"have {expected_nnz} stored elements but the new block has "
                f"{actual_nnz}.  In-place backed writes require identical "
                f"sparsity patterns."
            )

        on_disk_dtype = data_ds.dtype
        new_dtype = values_csr.data.dtype
        if on_disk_dtype != new_dtype:
            self._h5py_cast_data_dataset(grp, new_dtype)

        grp["data"][ip_start:ip_end] = values_csr.data

    # ------------------------------------------------------------------
    # Aggregations
    # ------------------------------------------------------------------

    def _backed_sparse_row_sums(self) -> Optional[np.ndarray]:
        """Row sums of a whole backed sparse matrix, or ``None`` if not possible here.

        Reads each stored value once, in pieces of ``_ROW_SUM_BUFFER_BYTES``:
        a CSR matrix without its ``indices``, a CSC matrix in stored order. The
        general path reads the ``indices`` of a CSR matrix too, and loads a
        whole CSC matrix for every chunk of rows.

        The result has the bits of ``block.sum(axis=1)``, because
        normalization stores values that depend on it. For CSR, scipy sums each
        row with ``np.add.reduceat`` (pairwise); for CSC it adds the values in
        stored order. Both use scipy's result dtype.

        ``None`` for views, for layers in memory, for dtypes scipy would
        convert first, and for a structure that is not valid. The general path
        then gives its own result or error.
        """
        if not (self.is_backed and self.is_sparse) or getattr(self.adata, "is_view", False):
            return None
        matrix = self.matrix
        group = getattr(matrix, "group", None)
        fmt = getattr(matrix, "format", None)
        if group is None or fmt not in ("csr", "csc"):
            return None

        data, indices = group["data"], group["indices"]
        value_dtype = data.dtype
        if not value_dtype.isnative or not (
            value_dtype.kind in "iub" or value_dtype in (np.float32, np.float64)
        ):
            return None
        indptr = np.asarray(group["indptr"][...]).astype(np.int64)
        n_major = self.n_obs if fmt == "csr" else self.n_vars
        nnz = int(data.shape[0])
        if (
            indptr.size != n_major + 1
            or indptr[0] != 0
            or indptr[-1] != nnz
            or indices.shape[0] != nnz
            or np.any(np.diff(indptr) < 0)
        ):
            return None

        # The dtype in which scipy adds: int64 for signed integers, float32 for float32.
        sum_dtype = sp.csr_matrix((1, 1), dtype=value_dtype).sum(axis=1).dtype
        if fmt == "csr":
            return self._csr_row_sums(data, indptr, sum_dtype)
        return self._csc_row_sums(data, indices, sum_dtype)

    def _csr_row_sums(self, data, indptr: np.ndarray, sum_dtype: np.dtype) -> np.ndarray:
        """Sum whole rows at a time; a row longer than the buffer is read in one piece."""
        out = np.zeros(self.n_obs, dtype=np.float64)
        capacity = max(1, _ROW_SUM_BUFFER_BYTES // data.dtype.itemsize)
        buffer = np.empty(0, dtype=data.dtype)
        start = 0
        while start < self.n_obs:
            first = int(indptr[start])
            end = int(np.searchsorted(indptr, first + capacity, side="right")) - 1
            end = min(max(end, start + 1), self.n_obs)
            count = int(indptr[end]) - first
            if count:
                if buffer.size < count:
                    buffer = np.empty(max(count, min(capacity, int(indptr[-1]))), dtype=data.dtype)
                data.read_direct(buffer, np.s_[first:first + count], np.s_[:count])
                values = buffer[:count].astype(sum_dtype, copy=False)
                offsets = indptr[start:end] - first
                filled = np.flatnonzero(np.diff(indptr[start:end + 1]))
                out[start + filled] = np.add.reduceat(values, offsets[filled])
            start = end
        return out

    def _csc_row_sums(self, data, indices, sum_dtype: np.dtype) -> np.ndarray:
        """Add every value to its row, in stored order.

        Entries with a row outside the matrix are left out, as scipy's row
        slices leave them out; the consumers of the matrix report them.
        """
        sums = np.zeros(self.n_obs, dtype=sum_dtype)
        nnz = int(data.shape[0])
        capacity = max(1, _ROW_SUM_BUFFER_BYTES // (data.dtype.itemsize + indices.dtype.itemsize))
        value_buffer = np.empty(min(capacity, nnz), dtype=data.dtype)
        row_buffer = np.empty(min(capacity, nnz), dtype=indices.dtype)
        for start in range(0, nnz, capacity):
            count = min(capacity, nnz - start)
            data.read_direct(value_buffer, np.s_[start:start + count], np.s_[:count])
            indices.read_direct(row_buffer, np.s_[start:start + count], np.s_[:count])
            values = value_buffer[:count].astype(sum_dtype, copy=False)
            rows = row_buffer[:count]
            if rows.min() < 0 or rows.max() >= self.n_obs:
                inside = (rows >= 0) & (rows < self.n_obs)
                rows, values = rows[inside], values[inside]
            np.add.at(sums, rows, values)
        return sums.astype(np.float64)

    def row_sums(
        self,
        chunk_size: int = 8192,
        col_indices: Optional[Sequence[int]] = None,
        row_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Return per-row sums as a 1-D float64 array.

        Parameters
        ----------
        chunk_size : int
            Rows per streaming chunk. Not used for a whole backed sparse
            matrix, which is summed in one pass over its stored arrays.
        col_indices : array-like of int, optional
            Restrict summation to these columns.
        row_indices : array-like of int, optional
            If given, only these rows are computed (returned array has the
            same length as *row_indices*).
        """
        if row_indices is None:
            if col_indices is None:
                whole = self._backed_sparse_row_sums()
                if whole is not None:
                    return whole
            out = np.zeros(self.n_obs, dtype=np.float64)
            for chunk in self.iter_row_chunks(chunk_size=chunk_size, col_indices=col_indices):
                block = chunk.block
                if sp.issparse(block):
                    out[chunk.start:chunk.end] = np.asarray(block.sum(axis=1)).ravel()
                else:
                    out[chunk.start:chunk.end] = np.asarray(block, dtype=np.float64).sum(axis=1)
            return out

        row_indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
        out = np.zeros(row_indices.size, dtype=np.float64)
        pos = 0
        for rows, block in self.iter_selected_row_chunks(
            row_indices,
            chunk_size=chunk_size,
            col_indices=col_indices,
        ):
            size = rows.size
            if sp.issparse(block):
                out[pos:pos + size] = np.asarray(block.sum(axis=1)).ravel()
            else:
                out[pos:pos + size] = np.asarray(block, dtype=np.float64).sum(axis=1)
            pos += size
        return out

    def col_sums(
        self,
        chunk_size: int = 8192,
        col_indices: Optional[Sequence[int]] = None,
        row_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Return per-column sums as a 1-D float64 array.

        Parameters
        ----------
        chunk_size : int
            Rows per streaming chunk.
        col_indices : array-like of int, optional
            Restrict to these columns (output length matches).
        row_indices : array-like of int, optional
            Restrict to these rows.
        """
        if col_indices is None:
            n_cols = self.n_vars
        else:
            n_cols = len(col_indices)

        out = np.zeros(n_cols, dtype=np.float64)
        if row_indices is None:
            iterator = ((None, c.block) for c in self.iter_row_chunks(chunk_size=chunk_size, col_indices=col_indices))
        else:
            iterator = self.iter_selected_row_chunks(
                row_indices,
                chunk_size=chunk_size,
                col_indices=col_indices,
            )

        for _, block in iterator:
            if sp.issparse(block):
                out += np.asarray(block.sum(axis=0)).ravel()
            else:
                out += np.asarray(block, dtype=np.float64).sum(axis=0)
        return out

    def nnz_row_counts(
        self,
        chunk_size: int = 8192,
        col_indices: Optional[Sequence[int]] = None,
        row_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Count non-zero entries per row (int64)."""
        if row_indices is None:
            out = np.zeros(self.n_obs, dtype=np.int64)
            for chunk in self.iter_row_chunks(chunk_size=chunk_size, col_indices=col_indices):
                block = chunk.block
                if sp.issparse(block):
                    out[chunk.start:chunk.end] = np.asarray(block.getnnz(axis=1)).ravel()
                else:
                    out[chunk.start:chunk.end] = np.count_nonzero(np.asarray(block), axis=1)
            return out

        row_indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
        out = np.zeros(row_indices.size, dtype=np.int64)
        pos = 0
        for rows, block in self.iter_selected_row_chunks(
            row_indices,
            chunk_size=chunk_size,
            col_indices=col_indices,
        ):
            size = rows.size
            if sp.issparse(block):
                out[pos:pos + size] = np.asarray(block.getnnz(axis=1)).ravel()
            else:
                out[pos:pos + size] = np.count_nonzero(np.asarray(block), axis=1)
            pos += size
        return out

    def row_sum_of_squares(
        self,
        chunk_size: int = 8192,
        col_indices: Optional[Sequence[int]] = None,
        row_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Return per-row sum of squared elements as a 1-D float64 array."""
        if row_indices is None:
            out = np.zeros(self.n_obs, dtype=np.float64)
            for chunk in self.iter_row_chunks(chunk_size=chunk_size, col_indices=col_indices):
                block = chunk.block
                if sp.issparse(block):
                    out[chunk.start:chunk.end] = np.asarray(block.power(2).sum(axis=1)).ravel()
                else:
                    arr = np.asarray(block, dtype=np.float64)
                    out[chunk.start:chunk.end] = np.sum(arr * arr, axis=1)
            return out

        row_indices = np.asarray(row_indices, dtype=np.int64).reshape(-1)
        out = np.zeros(row_indices.size, dtype=np.float64)
        pos = 0
        for rows, block in self.iter_selected_row_chunks(
            row_indices,
            chunk_size=chunk_size,
            col_indices=col_indices,
        ):
            size = rows.size
            if sp.issparse(block):
                out[pos:pos + size] = np.asarray(block.power(2).sum(axis=1)).ravel()
            else:
                arr = np.asarray(block, dtype=np.float64)
                out[pos:pos + size] = np.sum(arr * arr, axis=1)
            pos += size
        return out

    def nnz_col_counts(
        self,
        chunk_size: int = 8192,
        col_indices: Optional[Sequence[int]] = None,
        row_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Count non-zero entries per column (int64)."""
        if col_indices is None:
            n_cols = self.n_vars
        else:
            n_cols = len(col_indices)

        out = np.zeros(n_cols, dtype=np.int64)
        if row_indices is None:
            iterator = ((None, c.block) for c in self.iter_row_chunks(chunk_size=chunk_size, col_indices=col_indices))
        else:
            iterator = self.iter_selected_row_chunks(
                row_indices,
                chunk_size=chunk_size,
                col_indices=col_indices,
            )

        for _, block in iterator:
            if sp.issparse(block):
                out += np.asarray(block.getnnz(axis=0)).ravel().astype(np.int64, copy=False)
            else:
                out += np.count_nonzero(np.asarray(block), axis=0)
        return out

    # ------------------------------------------------------------------
    # Feature / column extraction
    # ------------------------------------------------------------------

    def feature_subset(
        self,
        feature_indices: Sequence[int],
        *,
        chunk_size: int = 8192,
        prefer_sparse: bool | None = None,
        row_indices: Optional[Sequence[int]] = None,
    ):
        """Extract a subset of columns (features), returning a full matrix.

        Backed-only fast path via the C++ operator. In-memory callers
        should slice ``self.matrix`` directly instead.

        Parameters
        ----------
        feature_indices : array-like of int
            Column indices to extract.
        chunk_size : int
            Rows per streaming chunk.
        prefer_sparse : bool or None
            Force sparse (True) or dense (False) output.  ``None`` infers
            from the source data.
        row_indices : array-like of int, optional
            If given, only these rows are extracted.
        """
        if not self.is_backed:
            raise NotImplementedError(
                "MatrixSource.feature_subset is only implemented for backed sources; "
                "for in-memory data, slice `source.matrix[:, indices]` directly."
            )

        feature_indices = np.asarray(feature_indices, dtype=np.int64)
        if feature_indices.ndim != 1:
            raise ValueError("feature_indices must be a 1D sequence")

        return read_columns(
            self,
            feature_indices,
            context="MatrixSource.feature_subset",
            chunk_size=chunk_size,
            prefer_sparse=prefer_sparse if prefer_sparse is not None else self.is_sparse,
            row_indices=row_indices,
        )

    # ------------------------------------------------------------------
    # Row-wise in-place transform
    # ------------------------------------------------------------------

    def apply_rowwise(
        self,
        fn: Callable[[object, int, int], object],
        chunk_size: int = 8192,
    ) -> None:
        """Apply *fn* to each row chunk and write the result back in-place.

        Parameters
        ----------
        fn : callable ``(block, start, end) -> block``
            Receives the sub-matrix and its row range, returns a
            replacement of the same shape.
        chunk_size : int
            Rows per chunk.
        """
        for chunk in self.iter_row_chunks(chunk_size=chunk_size):
            updated = fn(chunk.block, chunk.start, chunk.end)
            self.set_rows(chunk.start, chunk.end, updated)
        if self.is_backed and self.layer is not None:
            self._sync_layer_copies()

    def _sync_layer_copies(self) -> None:
        """Make the file and in-memory copies of a rewritten layer agree.

        A backed AnnData normally holds its layers in memory, and
        :meth:`set_rows` writes only one copy: the file for sparse layers, the
        array for dense ones. Left different, functions that stream the file
        and functions that use ``adata.layers`` would see different data, and
        the next ``persist_updates`` would write the in-memory copy over the
        file.
        """
        from anndata.io import read_elem

        from .anndata_io import is_live_backed_wrapper
        from .backed_adapter import BackedAnnDataAdapter

        layer = self.adata.layers[self.layer]
        if is_live_backed_wrapper(layer):
            return
        h5file = BackedAnnDataAdapter(self.adata).file_handle
        node = h5file["layers"][self.layer]
        if self.is_sparse:
            self.adata.layers[self.layer] = read_elem(node)
        else:
            node[...] = np.asarray(layer)
            h5file.flush()
