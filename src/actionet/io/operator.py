"""Backed IO/operator helper functions shared across Python front-end modules."""

from __future__ import annotations

import contextlib
import time
from typing import Any, Generator, Optional

import numpy as np
from anndata import AnnData

from .._warnings import warn
from .._core import BackedFileLockError
from ._hdf5_runtime import check_hdf5_runtime
from ._resident import check_resident_arguments, resolve_resident_budget

from .chunking import validate_chunk_size


def _backed_group_path(layer: Optional[str]) -> str:
    return "/X" if layer is None else f"/layers/{layer}"


def _flush_backed_handle(adata: AnnData, *, context: str) -> None:
    """Reopen (if needed) and flush backed AnnData before opening a second HDF5 handle.

    anndata 0.12+ may silently close the backing file (e.g. when
    ``.to_memory()`` is called on a view). This function reopens the
    handle when that happens, then flushes to ensure any pending writes
    are visible to a subsequent independent h5py reader.
    """
    if not bool(getattr(adata, "isbacked", False)):
        return

    from .backed_adapter import BackedAnnDataAdapter
    BackedAnnDataAdapter(adata).flush(context=context)


def _release_backed_handle(adata: Optional[AnnData], *, context: str) -> Optional[str]:
    """Flush and close AnnData's h5py file manager, returning the prior file mode.

    On network filesystems (NFS/GPFS/Lustre) HDF5's in-process reconciliation
    of the h5py handle against a second ``H5Fopen`` request can reject the
    second open even when both handles are read-only and the C++ side retries
    with locking disabled after its default-locking open fails. Releasing
    h5py's handle for the duration of the C++ read removes that in-process
    entry and lets the second open succeed directly.

    Returns the saved ``_filemode`` for a later :func:`_restore_backed_handle`
    call, or ``None`` when no restore is required (adata absent / not backed /
    already closed).
    """
    if adata is None or not bool(getattr(adata, "isbacked", False)):
        return None

    from .backed_adapter import BackedAnnDataAdapter

    _flush_backed_handle(adata, context=context)
    return BackedAnnDataAdapter(adata).release_file_handle()


def _restore_backed_handle(
    adata: Optional[AnnData], saved_mode: Optional[str], *, context: str
) -> None:
    """Re-open AnnData's h5py handle in the mode captured by :func:`_release_backed_handle`.

    Any failure is surfaced as a ``UserWarning`` rather than raised so that a
    successful caller result is not masked by a restore-time error.
    """
    if adata is None or saved_mode is None:
        return

    from .backed_adapter import BackedAnnDataAdapter

    try:
        BackedAnnDataAdapter(adata).restore_file_handle(saved_mode)
    except Exception as exc:
        warn(
            f"{context}: failed to reopen backed AnnData handle in mode "
            f"'{saved_mode}' ({type(exc).__name__}: {exc})",
            UserWarning,
        )


def _create_backed_operator(
    *,
    file_path: str,
    group_path: str,
    chunk_size: int,
    row_scale_factors: Optional[np.ndarray] = None,
    apply_log1p: bool = False,
    log_scale: float = 1.0,
    io_target_chunk_bytes: Optional[int] = None,
    n_threads: Optional[int] = None,
    resident_budget_bytes: Optional[int] = None,
    fuse_normal: Optional[bool] = None,
    prefetch: Optional[bool] = None,
):
    from .. import _core

    check_hdf5_runtime()
    kwargs = {
        "file_path": file_path,
        "group_path": group_path,
        "chunk_size": int(chunk_size),
        "apply_log1p": bool(apply_log1p),
        "log_scale": float(log_scale),
    }
    if row_scale_factors is not None:
        kwargs["row_scale_factors"] = row_scale_factors
    if io_target_chunk_bytes is not None:
        kwargs["io_target_chunk_bytes"] = int(io_target_chunk_bytes)
    if n_threads is not None:
        kwargs["n_threads"] = int(n_threads)
    if resident_budget_bytes:
        # Bytes of decoded blocks a sparse operator may keep; 0 (the default) keeps none.
        kwargs["resident_budget_bytes"] = int(resident_budget_bytes)
    if fuse_normal is not None:
        # None leaves the default of the core (``_core.BACKED_FUSE_NORMAL_DEFAULT``).
        kwargs["fuse_normal"] = bool(fuse_normal)
    if prefetch is not None:
        # None leaves the default of the core (``_core.BACKED_PREFETCH_DEFAULT``).
        kwargs["prefetch"] = bool(prefetch)

    return _core.create_backed_operator(**kwargs)


def _close_backed_operator(op: Any) -> None:
    """Release native operator resources even if its Python wrapper survives."""
    close = getattr(op, "close", None)
    if callable(close):
        # Test doubles and any future directly-exposed concrete operators.
        close()
        return

    from .. import _core

    _core.close_backed_operator(op)


@contextlib.contextmanager
def _open_backed_operator(
    *,
    adata: Optional[AnnData],
    file_path: str,
    group_path: str,
    context: str,
    chunk_size: int,
    row_scale_factors: Optional[np.ndarray] = None,
    apply_log1p: bool = False,
    log_scale: float = 1.0,
    io_target_chunk_bytes: Optional[int] = None,
    n_threads: Optional[int] = None,
    retry_attempts: int = 3,
    retry_backoff_seconds: float = 0.25,
    resident_budget_bytes: int = 0,
    fuse_normal: Optional[bool] = None,
    prefetch: Optional[bool] = None,
) -> Generator[Any, None, None]:
    """Open a read-only backed operator for the given HDF5 path.

    Use as a context manager::

        with _open_backed_operator(...) as op:
            result = _core.some_call(op, ...)

    The backing AnnData's h5py file manager (when present) is flushed and
    closed for the duration of the yield, then reopened in its original mode
    on exit. This avoids the in-process HDF5 lock/handle reconciliation that
    can reject a second ``H5Fopen`` on network filesystems (NFS/GPFS/Lustre)
    even though the C++ side opens read-only, first with HDF5's default
    locking and then once with locking disabled.

    Callers must not touch ``adata.X``, ``adata.layers``, or any lazy backed
    ``obsm``/``obsp`` datasets inside the ``with`` block; all backed reads
    must go through the yielded C++ operator. In-memory attributes
    (``adata.obs``, ``adata.uns``, dense ``obsm``/``obsp`` values) remain
    accessible because AnnData does not evict them when the file manager is
    closed. The yielded operator is explicitly closed when the block exits
    and must not be reused afterward, even if the caller retains a reference.

    ``resident_budget_bytes`` is the number of bytes of decoded blocks a sparse
    operator may keep in memory (0: none); see :func:`open_backed_operator_for`.
    Closing the operator frees them. ``fuse_normal`` and ``prefetch`` are
    the options of the same names there.

    The open is retried, with backoff, only when it fails because another
    handle holds the file (:class:`BackedFileLockError`). Every other failure (missing
    file, missing layer, not an HDF5 file, wrong matrix type) is raised at
    once, unchanged. After ``retry_attempts`` lock failures a
    :class:`BackedFileLockError` (a ``RuntimeError``) with the last error is
    raised. No file copy or shadow-file fallback is performed: the
    release-and-reopen protocol above is the primary and only remedy for the
    observed failure mode.
    """
    if retry_attempts < 1:
        raise ValueError("retry_attempts must be >= 1")

    saved_mode = _release_backed_handle(adata, context=context)

    op = None
    lock_errors: list[BaseException] = []
    try:
        for attempt in range(retry_attempts):
            try:
                op = _create_backed_operator(
                    file_path=file_path,
                    group_path=group_path,
                    chunk_size=chunk_size,
                    row_scale_factors=row_scale_factors,
                    apply_log1p=apply_log1p,
                    log_scale=log_scale,
                    io_target_chunk_bytes=io_target_chunk_bytes,
                    n_threads=n_threads,
                    resident_budget_bytes=resident_budget_bytes,
                    fuse_normal=fuse_normal,
                    prefetch=prefetch,
                )
                break
            except BackedFileLockError as exc:
                lock_errors.append(exc)
                if attempt + 1 < retry_attempts:
                    time.sleep(
                        max(0.0, float(retry_backoff_seconds)) * (attempt + 1)
                    )

        if op is None:
            primary_err = (
                str(lock_errors[-1]) if lock_errors else "unknown open error"
            )
            raise BackedFileLockError(
                f"{context}: failed to open backed operator for '{file_path}' "
                f"after {retry_attempts} lock-open retries. Last error: "
                f"{primary_err}"
            ) from (lock_errors[-1] if lock_errors else None)

        try:
            yield op
        finally:
            _close_backed_operator(op)
            op = None
    finally:
        _restore_backed_handle(adata, saved_mode, context=context)


def reject_backed_view(adata: AnnData, *, context: str) -> None:
    """Raise for an AnnData view: an operator reads the matrix of the file, not a selection.

    Call it before anything reads the matrix; ``X`` of a view of a backed
    object is loaded on every access.
    """
    if bool(getattr(adata, "is_view", False)):
        raise ValueError(
            f"{context}: backed AnnData views are not supported. The operator reads the "
            f"whole matrix of the file, not the {adata.shape[0]} x {adata.shape[1]} "
            "selection of the view. Materialize the selection first: "
            "`actionet.subset_anndata(parent, obs_idx, var_idx, inplace=False, "
            "output_file=...)` writes a backed subset, and `adata.to_memory()` loads "
            "the view into memory."
        )


@contextlib.contextmanager
def open_backed_operator_for(
    adata: AnnData,
    *,
    layer: Optional[str],
    context: str,
    backed_chunk_size: int,
    lazy_transform: Optional[Any] = None,
    source: Optional[Any] = None,
    row_scale_factors: Optional[np.ndarray] = None,
    apply_log1p: bool = False,
    log_scale: float = 1.0,
    file_path: Optional[str] = None,
    io_target_chunk_bytes: Optional[int] = None,
    n_threads: Optional[int] = None,
    retry_attempts: int = 3,
    retry_backoff_seconds: float = 0.25,
    resident: Any = False,
    resident_budget_bytes: Optional[int] = None,
    fuse_normal: Optional[bool] = None,
    prefetch: Optional[bool] = None,
) -> Generator[Any, None, None]:
    """Open a native operator on the backed `X`, or a layer, of `adata`, for a `with` block.

    The operator reads the matrix from the file, block by block; it is what the functions of
    actionet that stream a backed matrix use. AnnData's handle on the file is closed while the
    operator is open: inside the block, do not read `adata.X` or other values of `adata` that
    are handles into the file. At the end of the block the operator is closed and the handle
    opened again. See [backed operators][backed-operators-views-shapes-and-open-errors].

    Parameters
    ----------
    adata : AnnData
        A backed object, not a view.
    layer : str or None
        Layer of the file to read. `None` reads `X`. The layer in the file can differ from
        `adata.layers` ([layers of a backed object][layers-of-a-backed-object]).
    context : str
        Name of the caller, for error messages.
    backed_chunk_size : int
        Largest number of rows (columns of a CSC file) in a block read from the file.
    lazy_transform : LazyTransform or None
        Normalization of `X` as it is read, from
        [`create_lazy_transform`][actionet.create_lazy_transform]. It replaces
        `row_scale_factors`, `apply_log1p` and `log_scale`.
    source : MatrixSource or None
        For internal use with `lazy_transform`. `None` is right for other callers.
    row_scale_factors : numpy.ndarray or None
        Factor of each row, by which its values are multiplied as they are read. `None` scales
        nothing.
    apply_log1p : bool
        Transform every value to `log1p(row_scale * x) * log_scale` as it is read.
    log_scale : float
        Factor applied after `log1p`, such as `1 / ln(2)` for a base-2 logarithm. Used only with
        `apply_log1p`.
    file_path : str or None
        File to read instead of that of `adata`, such as a decompressed copy of it. `None` uses
        `adata.filename`.
    io_target_chunk_bytes : int or None
        Target size in bytes of a block in memory. `None` or `0` chooses it from `chunk_size`
        and the matrix.
    n_threads : int or None
        Number of threads of the operator. `None` or `0` uses all OpenMP threads.
    retry_attempts : int
        Number of opens tried while another handle holds the file.
    retry_backoff_seconds : float
        Wait in seconds after the first failed open; every further wait is longer by as much.
    resident : bool or str
        Keep a sparse matrix in memory once a pass has read it, so that later passes read
        nothing; results do not change. `"auto"` does so within the budget
        ([resident mode][keeping-the-matrix-in-memory-during-a-solve]). No effect on a dense
        matrix.
    resident_budget_bytes : int or None
        Memory budget in bytes for `resident="auto"`, taken as given. `None` uses the smaller of
        a quarter of the memory limit and half of the available memory.
    fuse_normal : bool or None
        Compute the two products of a Halko power iteration in one pass over a CSR file with at
        least as many cells as genes; results agree up to rounding
        ([the fused pass][passes-over-the-file-and-the-fused-pass]). `False` makes results
        bitwise those of in-memory input. `None` uses `True`.
    prefetch : bool or None
        Read the next block of a sparse matrix on a thread of its own while the current one is
        used ([reading ahead][reading-ahead]); results do not change. `None` uses `True`.

    Yields
    ------
    BackedSparseMatrixOperator or BackedDenseMatrixOperator
        The operator, open until the `with` block ends. Its attributes describe it: `shape`,
        `normal_matmat_is_fused`, and for a sparse matrix `is_csr` and `resident_bytes`.

    Raises
    ------
    ValueError
        If `adata` is a view of a backed object, or the matrix in the file does not have the
        shape of `adata`; if `lazy_transform` was created for another matrix; for a `resident`
        other than `True`, `False` and `"auto"`.
    actionet.io.BackedFileLockError
        If another handle still holds the file after `retry_attempts` opens.
    RuntimeError
        If the file or the layer does not exist, or the file cannot be read as HDF5.

    Examples
    --------
    >>> from actionet.io import open_backed_operator_for
    >>> with open_backed_operator_for(adata, layer=None, context="example", backed_chunk_size=8192) as op:
    ...     print(op.shape, op.normal_matmat_is_fused)
    """
    # The preamble of every backed-operator call site: reject views, resolve the HDF5 group of
    # `layer` and the parameters of `lazy_transform` (which override the explicit ones), open the
    # operator through _open_backed_operator (which releases AnnData's handle and retries lock
    # errors), and check its shape against `adata`. Internal callers open a layer only when
    # `MatrixSource(adata, layer).reads_file` is true; otherwise the layer in memory is current.
    reject_backed_view(adata, context=context)
    backed_chunk_size = validate_chunk_size(backed_chunk_size, name="backed_chunk_size")
    check_resident_arguments(resident, resident_budget_bytes)

    if lazy_transform is not None:
        from .matrix_source import MatrixSource
        from .lazy_transform import _resolve_lazy_backed_transform

        if source is None:
            source = MatrixSource(adata, layer=layer)
        row_scale_factors, apply_log1p, log_scale = _resolve_lazy_backed_transform(
            source,
            lazy_transform=lazy_transform,
        )

    resolved_file_path = file_path if file_path is not None else str(adata.filename)
    group_path = _backed_group_path(layer)
    expected_shape = tuple(int(v) for v in adata.shape)
    # The default budget follows the memory that is available now, so it is computed last.
    budget = resolve_resident_budget(resident, resident_budget_bytes)

    with _open_backed_operator(
        adata=adata,
        file_path=resolved_file_path,
        group_path=group_path,
        context=context,
        chunk_size=backed_chunk_size,
        row_scale_factors=row_scale_factors,
        apply_log1p=apply_log1p,
        log_scale=log_scale,
        io_target_chunk_bytes=io_target_chunk_bytes,
        n_threads=n_threads,
        retry_attempts=retry_attempts,
        retry_backoff_seconds=retry_backoff_seconds,
        resident_budget_bytes=budget,
        fuse_normal=fuse_normal,
        prefetch=prefetch,
    ) as op:
        # Raising here leaves the ``with`` block, which closes the operator.
        operator_shape = tuple(int(v) for v in op.shape)
        if operator_shape != expected_shape:
            raise ValueError(
                f"{context}: the matrix at '{group_path}' of '{resolved_file_path}' has "
                f"shape {operator_shape}, but the AnnData object has shape "
                f"{expected_shape}. The file and the object are out of step; write the "
                "object to disk or reopen the file."
            )
        yield op
