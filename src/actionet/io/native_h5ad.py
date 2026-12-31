"""Private Python control plane for libactionet's H5AD matrix data plane."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

import numpy as np

from .. import _core
from .._core import BackedFileLockError

from ._hdf5_runtime import check_hdf5_runtime
from ._resident import memory_state
from .backed_adapter import BackedAnnDataAdapter, BackedMatrixLocation


_T = TypeVar("_T")
NativeEngine = Literal["auto", "native", "python"]
_ENGINE_ENV = "ACTIONET_BACKED_IO_ENGINE"
_MAX_BUFFER_BYTES = 128 * 1024 * 1024
_GAP_MERGE_BYTES = 64 * 1024
_READ_AHEAD_MIN_BYTES = 8 * 1024 * 1024

_logger = logging.getLogger("actionet.io.native_h5ad")
_reported_fallbacks: set[tuple[str, str, str]] = set()


class NativeCapabilityError(RuntimeError):
    """A selector or encoding is unsupported before transfer starts."""


def native_layout_capability(
    info: dict[str, object],
    *,
    preserve_layout: bool,
) -> tuple[bool, str]:
    """Check filter decoder/encoder availability from native inspection."""
    for dataset in info.get("datasets", []):
        for filter_info in dataset.get("filters", []):
            name = filter_info.get("name") or filter_info.get("id")
            if not filter_info.get("decode_available", False):
                return False, f"HDF5 filter {name!r} has no decoder"
            if preserve_layout and not filter_info.get(
                "encode_available", False
            ):
                return False, f"HDF5 filter {name!r} has no encoder"
    return True, ""


def backed_io_engine() -> NativeEngine:
    value = os.environ.get(_ENGINE_ENV, "auto").strip().lower()
    if value not in {"auto", "native", "python"}:
        raise ValueError(
            f"{_ENGINE_ENV} must be one of auto, native, or python; got {value!r}"
        )
    return value  # type: ignore[return-value]


def report_fallback(source: BackedMatrixLocation, reason: str) -> None:
    """Warn, once per matrix and reason, that the Python engine takes over in ``auto`` mode."""
    key = (source.filename, source.h5_path, reason)
    if key not in _reported_fallbacks:
        _reported_fallbacks.add(key)
        _logger.warning(
            "%s of %s is processed by the Python engine, which is slower: %s",
            source.h5_path,
            source.filename,
            reason,
        )


def native_matrix_info(
    source: BackedMatrixLocation | None,
    *,
    preserve_layout: bool,
) -> dict[str, object] | None:
    """Inspect a matrix for a native transfer, without touching a destination file.

    ``None`` leaves it to the Python engine. Under ``ACTIONET_BACKED_IO_ENGINE=native``
    a matrix that the native engine does not support raises :class:`NativeCapabilityError`.
    """
    engine = backed_io_engine()
    if engine == "python" or source is None:
        return None

    check_hdf5_runtime()
    try:
        info = dict(_core.h5ad_inspect_matrix(source.filename, source.h5_path))
        supported, reason = native_layout_capability(info, preserve_layout=preserve_layout)
    except BackedFileLockError:
        raise  # says nothing about the matrix; see read_natively()
    except Exception as exc:
        if engine == "native":
            raise NativeCapabilityError(
                f"native H5AD inspection rejected {source.h5_path}: {exc}"
            ) from exc
        report_fallback(source, str(exc))
        return None
    if not supported:
        if engine == "native":
            raise NativeCapabilityError(
                f"native H5AD transfer rejected {source.h5_path}: {reason}"
            )
        report_fallback(source, reason)
        return None
    return info


@contextlib.contextmanager
def matrix_read_ahead(source: BackedMatrixLocation, stored_bytes: int) -> Iterator[None]:
    """Let the disk read a matrix ahead while AnnData loads all of it, inside this context.

    h5py waits for one chunk after the other, which is slow if the file is not in the page cache, and
    a file that was just written is not. No value depends on this, so it is left out without a message
    if it cannot be done, if the matrix is small, or if the memory has no room for the matrix and once
    more for its bytes in the page cache.
    """
    reader = None
    if stored_bytes >= _READ_AHEAD_MIN_BYTES and backed_io_engine() != "python":
        available = memory_state().available
        if available is not None and 2 * stored_bytes <= available:
            with contextlib.suppress(Exception):
                check_hdf5_runtime()
                reader = _core.MatrixReadAhead(source.filename, source.h5_path)
    try:
        yield
    finally:
        # Joins the thread and closes the file without the GIL; `del` alone would hold it.
        if reader is not None:
            with contextlib.suppress(Exception):
                reader.close()
        del reader


def read_natively(
    adapter: BackedAnnDataAdapter,
    call: Callable[[], _T],
    *,
    transaction: Any = None,
    attempts: int = 3,
    backoff_seconds: float = 0.25,
) -> _T:
    """Run a native read of the backing file, and again without AnnData's handle if the file is locked.

    Network file systems can refuse a second handle to a file that the same process has open. The
    operators release AnnData's handle for that reason (``open_backed_operator_for``); a rewrite needs it
    between its native reads, so it is released only after :class:`BackedFileLockError`. ``transaction``
    checks that nobody else changes the file in the meantime.
    """
    try:
        return call()
    except BackedFileLockError as error:
        last = error
    for attempt in range(attempts):
        if transaction is not None:
            transaction.assert_source_unchanged()
        mode = adapter.release_file_handle()
        try:
            return call()
        except BackedFileLockError as error:
            last = error
            time.sleep(backoff_seconds * (attempt + 1))
        finally:
            if mode is not None:
                adapter.restore_file_handle(mode)
            if transaction is not None:
                transaction.accept_source()
    raise last


@dataclass(frozen=True)
class NativeSubsetPlan:
    source: BackedMatrixLocation
    source_info: dict[str, object]
    rows: np.ndarray
    columns: np.ndarray


def plan_native_subset(
    source: BackedMatrixLocation | None,
    rows: np.ndarray,
    columns: np.ndarray,
) -> NativeSubsetPlan | None:
    """Preflight native support without touching a destination file."""
    info = native_matrix_info(source, preserve_layout=True)
    if info is None:
        return None
    return NativeSubsetPlan(
        source=source,
        source_info=info,
        rows=np.asarray(rows, dtype=np.int64),
        columns=np.asarray(columns, dtype=np.int64),
    )


def execute_native_subset(
    plan: NativeSubsetPlan,
    destination_file: str,
    destination_h5_path: str,
    *,
    max_rows_per_batch: int,
    collect_span_stats: bool,
) -> dict[str, object]:
    """Execute a preflighted transfer.

    Any exception here is a transaction failure. It must never trigger a
    silent Python retry because native writing may already have started.
    """
    check_hdf5_runtime()
    return dict(
        _core.h5ad_subset_matrix(
            plan.source.filename,
            plan.source.h5_path,
            os.fspath(destination_file),
            destination_h5_path,
            plan.rows,
            plan.columns,
            max_buffer_bytes=_MAX_BUFFER_BYTES,
            gap_merge_bytes=_GAP_MERGE_BYTES,
            max_rows_per_batch=max_rows_per_batch,
            preserve_layout=True,
            collect_span_stats=collect_span_stats,
        )
    )


def native_copy_matrix(
    source_file: str,
    source_h5_path: str,
    destination_file: str,
    destination_h5_path: str,
    *,
    max_rows_per_batch: int,
    preserve_layout: bool,
    collect_span_stats: bool = False,
    destination_structure_path: str | None = None,
    destination_structure_is_exact_copy: bool = False,
) -> dict[str, object]:
    """Copy one matrix; without decompression where its dtype, chunks and filters stay.

    ``destination_structure_path`` names a sparse matrix that is already in the destination
    file. The copy shares its ``indices`` through a hard link. That it has the same structure
    is checked by reading both, unless ``destination_structure_is_exact_copy``.
    """
    check_hdf5_runtime()
    return dict(
        _core.h5ad_copy_matrix(
            source_file,
            source_h5_path,
            destination_file,
            destination_h5_path,
            max_buffer_bytes=_MAX_BUFFER_BYTES,
            max_rows_per_batch=max_rows_per_batch,
            preserve_layout=preserve_layout,
            collect_span_stats=collect_span_stats,
            destination_structure_path=destination_structure_path,
            destination_structure_is_exact_copy=destination_structure_is_exact_copy,
        )
    )


def native_transform_matrix(
    source_file: str,
    source_h5_path: str,
    destination_file: str,
    destination_h5_path: str,
    *,
    row_scale: np.ndarray,
    apply_log: bool,
    pseudocount: float,
    log_scale: float,
    output_dtype: np.dtype,
    max_rows_per_batch: int,
    destination_structure_path: str | None = None,
) -> dict[str, object]:
    dtype = np.dtype(output_dtype)
    if dtype not in {np.dtype(np.float32), np.dtype(np.float64)}:
        raise ValueError("Native H5AD transforms support float32 or float64 output")
    check_hdf5_runtime()
    return dict(
        _core.h5ad_transform_matrix(
            source_file,
            source_h5_path,
            destination_file,
            destination_h5_path,
            np.asarray(row_scale, dtype=np.float64),
            apply_log=apply_log,
            pseudocount=float(pseudocount),
            log_scale=float(log_scale),
            output_dtype=dtype.name,
            max_buffer_bytes=_MAX_BUFFER_BYTES,
            max_rows_per_batch=max_rows_per_batch,
            preserve_layout=True,
            destination_structure_path=destination_structure_path,
            destination_structure_is_exact_copy=(
                destination_structure_path is not None
            ),
        )
    )
