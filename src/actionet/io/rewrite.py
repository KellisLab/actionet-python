"""The rewrite that all backed operations share: a complete new file, then an atomic replacement."""

from __future__ import annotations

import ctypes
import logging
import os
import stat
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal

import h5py
import numpy as np
from anndata import AnnData

from ._h5ad_validate import validate_h5ad_structure
from .backed_adapter import BackedAnnDataAdapter, attach_values, reattach
from .chunking import DEFAULT_BACKED_WRITE_CHUNK_SIZE
from .native_h5ad import read_natively
from .object_writer import (
    AUTO_PERSIST_UNS_KEY,
    Element,
    FillCallback,
    ProfileCallback,
    _emit,
    object_elements,
    stale_fraction,
    update_clone,
    write_object,
)

_logger = logging.getLogger("actionet.io.rewrite")

_SCRATCH_ENV = "ACTIONET_SCRATCH_DIR"
#: ``ioctl`` request of Linux that makes one file a clone of another (``linux/fs.h``).
_FICLONE = 0x40049409
#: A rewrite changes a clone of the file only while less than this share of the file is unused afterwards.
#: Otherwise it writes a complete new file, which has no unused space.
_MAX_STALE_FRACTION = 0.1


@dataclass(frozen=True)
class FileFingerprint:
    inode: int
    size: int
    mtime_ns: int

    @classmethod
    def capture(cls, path: str) -> "FileFingerprint":
        stat = os.stat(path)
        return cls(
            inode=int(stat.st_ino),
            size=int(stat.st_size),
            mtime_ns=int(stat.st_mtime_ns),
        )


@dataclass(frozen=True)
class CommitStats:
    """Timing breakdown for durable publication of one rewrite."""

    temp_fsync_seconds: float
    fingerprint_seconds: float
    source_close_seconds: float
    replace_seconds: float
    parent_fsync_seconds: float
    total_seconds: float


class RewriteTransaction:
    """Own a unique same-directory temp file and one atomic commit."""

    def __init__(self, source_path: str, destination_path: str):
        self.source_path = os.path.realpath(os.fspath(source_path))
        self.destination_path = os.path.realpath(os.fspath(destination_path))
        self.in_place = self.source_path == self.destination_path
        self.source_fingerprint = FileFingerprint.capture(self.source_path)

        destination_dir = os.path.dirname(self.destination_path) or "."
        fd, self.temp_path = tempfile.mkstemp(
            prefix=".actionet-rewrite-",
            suffix=".h5ad",
            dir=destination_dir,
        )
        os.close(fd)
        self._committed = False

    def __enter__(self) -> "RewriteTransaction":
        return self

    def clone_source(self) -> bool:
        """Make the temp file a clone of the source, which shares its blocks until they are changed.

        ``False``, with an empty temp file, where the file system has no clones: they exist on APFS,
        Btrfs and XFS (with reflinks), not on ext4 or most network file systems.
        """
        try:
            if sys.platform == "darwin":
                os.unlink(self.temp_path)  # clonefile() creates its target
                libc = ctypes.CDLL(None, use_errno=True)
                if libc.clonefile(os.fsencode(self.source_path), os.fsencode(self.temp_path), 0) == 0:
                    return True
            elif sys.platform == "linux":
                import fcntl

                with open(self.source_path, "rb") as source, open(self.temp_path, "wb") as clone:
                    fcntl.ioctl(clone, _FICLONE, source.fileno())
                return True
        except (OSError, AttributeError):
            pass
        self.empty_temp()
        return False

    def empty_temp(self) -> None:
        """Start again with an empty temp file."""
        if os.path.exists(self.temp_path):
            os.truncate(self.temp_path, 0)
        else:
            os.close(os.open(self.temp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))

    def _fsync_temp(self) -> None:
        descriptor = os.open(self.temp_path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _fsync_parent_best_effort(self) -> None:
        directory = os.path.dirname(self.destination_path) or "."
        try:
            descriptor = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            try:
                os.fsync(descriptor)
            except OSError:
                pass
        finally:
            os.close(descriptor)

    def _copy_source_metadata_best_effort(self) -> None:
        """Preserve file mode (and, when possible, ownership) across replace.

        For in-place rewrites the intent is that the published H5AD retains
        the original file's access permissions. For cross-file rewrites we
        still prefer to mirror the source rather than the ``0600`` temp mode
        that ``mkstemp`` produced. Failures here are non-fatal: a permission
        or filesystem restriction must not abort a successful rewrite.
        """
        try:
            source_stat = os.stat(self.source_path)
        except OSError:
            return
        try:
            os.chmod(self.temp_path, stat.S_IMODE(source_stat.st_mode))
        except OSError:
            pass
        # ``os.chown`` typically requires elevated privileges when changing
        # the owning uid, so we only attempt it when the uid or gid differs
        # and swallow the resulting ``PermissionError`` if we lack them.
        try:
            temp_stat = os.stat(self.temp_path)
            if (
                temp_stat.st_uid != source_stat.st_uid
                or temp_stat.st_gid != source_stat.st_gid
            ):
                os.chown(
                    self.temp_path, source_stat.st_uid, source_stat.st_gid
                )
        except (OSError, AttributeError):
            pass

    def assert_source_unchanged(self) -> None:
        current = FileFingerprint.capture(self.source_path)
        if current != self.source_fingerprint:
            raise RuntimeError(
                "Backing file changed during rewrite; refusing atomic replacement"
            )

    def accept_source(self) -> None:
        """Take the source as it is now for unchanged, after this process closed and opened its handle.

        Opening a file in the newest HDF5 format for writing marks it, which changes its modification time.
        """
        self.source_fingerprint = FileFingerprint.capture(self.source_path)

    def commit(
        self,
        *,
        close_source=None,
        restore_source=None,
    ) -> CommitStats:
        """Durably publish the temp file.

        For in-place operations, the original handle is closed only after the
        completed temp file is fsynced and its source fingerprint is verified.
        """
        commit_started = perf_counter()
        started = perf_counter()
        self._fsync_temp()
        temp_fsync_seconds = perf_counter() - started

        fingerprint_seconds = 0.0
        source_close_seconds = 0.0
        if self.in_place:
            started = perf_counter()
            self.assert_source_unchanged()
            fingerprint_seconds = perf_counter() - started
            if close_source is not None:
                started = perf_counter()
                try:
                    close_source()
                except Exception as close_error:
                    if restore_source is not None:
                        try:
                            restore_source()
                        except Exception as restore_error:
                            close_error.add_note(
                                "Additionally failed to restore the source "
                                f"handle: {restore_error}"
                            )
                    raise
                source_close_seconds = perf_counter() - started

        # ``mkstemp`` creates the file with mode 0600, so a straight
        # ``os.replace`` would strip any group/other read bits from the
        # published H5AD. Mirror the source's mode (and, when we have the
        # privilege, its ownership) before publication so shared HPC
        # directories keep their existing access permissions.
        self._copy_source_metadata_best_effort()

        started = perf_counter()
        try:
            os.replace(self.temp_path, self.destination_path)
        except Exception as replace_error:
            if self.in_place and restore_source is not None:
                try:
                    restore_source()
                except Exception as restore_error:
                    replace_error.add_note(
                        "Additionally failed to restore the source handle: "
                        f"{restore_error}"
                    )
            raise
        replace_seconds = perf_counter() - started
        # The rename is durable at this point; setting the flag before the
        # parent ``fsync`` prevents ``cleanup`` from unlinking a temp path
        # that a rare filesystem might still surface if the process is
        # interrupted between ``os.replace`` and directory ``fsync``.
        self._committed = True

        started = perf_counter()
        self._fsync_parent_best_effort()
        parent_fsync_seconds = perf_counter() - started
        return CommitStats(
            temp_fsync_seconds=temp_fsync_seconds,
            fingerprint_seconds=fingerprint_seconds,
            source_close_seconds=source_close_seconds,
            replace_seconds=replace_seconds,
            parent_fsync_seconds=parent_fsync_seconds,
            total_seconds=perf_counter() - commit_started,
        )

    def cleanup(self) -> None:
        if not self._committed and os.path.exists(self.temp_path):
            os.unlink(self.temp_path)

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.cleanup()
        return False


def scratch_file(near: str | os.PathLike, *, prefix: str) -> str:
    """Path of a new empty file for data that is not published, such as a decompressed copy for a solve.

    In the directory of the environment variable ``ACTIONET_SCRATCH_DIR``, or next to ``near`` without it.
    Files that replace another one are never here: they have to be on its file system.
    """
    directory = os.environ.get(_SCRATCH_ENV) or os.path.dirname(os.path.realpath(near))
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"{_SCRATCH_ENV} is not a directory: {directory}")
    descriptor, path = tempfile.mkstemp(prefix=prefix, suffix=".h5ad", dir=directory)
    os.close(descriptor)
    return path


def _selection(indices: np.ndarray | None, size: int) -> np.ndarray | None:
    """``None`` for a selector that keeps a whole axis in its order."""
    if indices is None or (indices.size == size and np.array_equal(indices, np.arange(size))):
        return None
    return indices


def _update_clone(
    adata: AnnData,
    transaction: RewriteTransaction,
    elements: list[Element],
    fill: Mapping[str, FillCallback] | None,
    profile_callback: ProfileCallback | None,
) -> bool:
    """Write the changed elements into a clone of the file, or return ``False`` with an empty temp file."""
    if stale_fraction(adata, elements) > _MAX_STALE_FRACTION or not transaction.clone_source():
        return False
    try:
        with h5py.File(transaction.temp_path, "r+"):
            pass
    except OSError:
        # Files with the newest HDF5 format are marked while they are open for writing, and so is their clone.
        transaction.empty_temp()
        return False
    adapter = BackedAnnDataAdapter(adata)
    update_clone(transaction.temp_path, elements, fill=fill, profile_callback=profile_callback,
                 native=lambda call: read_natively(adapter, call, transaction=transaction))
    return True


def run_rewrite(
    adata: AnnData,
    destination: str | os.PathLike | None = None,
    *,
    rows: np.ndarray | None = None,
    cols: np.ndarray | None = None,
    fill: Mapping[str, FillCallback] | None = None,
    load: tuple[str, ...] = (),
    plain: Callable[[str], bool] | None = None,
    chunk_size: int = DEFAULT_BACKED_WRITE_CHUNK_SIZE,
    keep: Literal["share", "copy"] | None = None,
    compact: bool = False,
    profile_callback: ProfileCallback | None = None,
) -> dict[str, Any]:
    """Write a backed object, as it is in memory, over its own file or to another one.

    The new file replaces the old one only when it is complete, valid and on disk. If anything fails
    before that, the file and the object are unchanged.

    Where the file system can clone files, a rewrite that keeps the shape starts from a clone and writes
    only what changed. The space of what it replaces stays in the file, so ``compact=True``, or more than
    a tenth of the file without content, makes it write a complete new file.

    In place, the object keeps its content and gets a handle into the new file; ``rows`` and ``cols``
    select its content too. See :func:`actionet.io.object_writer.write_object` for the other
    arguments and the returned values, and :func:`actionet.io.backed_adapter.reattach` for ``load``.
    """
    if adata.is_view:
        raise ValueError("The file of a backed view belongs to its parent. Use `actionet.materialize_backed` first.")
    adapter = BackedAnnDataAdapter(adata)
    source_path = adapter.filename
    destination_path = source_path if destination is None else os.path.realpath(os.fspath(destination))
    in_place = destination_path == source_path
    mode = adapter.mode
    if in_place and not adapter.writable:
        raise ValueError(
            "Backed AnnData was opened read-only (mode='r'). Re-open with backed='r+' to change its file."
        )
    rows, cols = _selection(rows, adata.n_obs), _selection(cols, adata.n_vars)
    shape = (adata.n_obs if rows is None else rows.size, adata.n_vars if cols is None else cols.size)
    reshaped = rows is not None or cols is not None
    if in_place and reshaped and keep is None:
        keep = "share"

    adapter.flush(context="rewrite")
    with RewriteTransaction(source_path, destination_path) as transaction:
        elements: list[Element] | None = None
        values: dict[str, Any] = {}
        method = "copy"
        if in_place and not reshaped:
            elements = list(object_elements(adata, plain=plain, skip=frozenset(fill or ())))
            if plain is None and not compact and _update_clone(adata, transaction, elements, fill, profile_callback):
                method = "clone"
                values = {element.path: element.value for element in elements if element.group is None}
        if method == "copy":
            values = write_object(
                adata,
                transaction.temp_path,
                rows=rows,
                cols=cols,
                fill=fill,
                plain=plain,
                chunk_size=chunk_size,
                elements=elements,
                keep=keep,
                transaction=transaction,
                profile_callback=profile_callback,
            )
        validate_h5ad_structure(transaction.temp_path, shape)
        stats = transaction.commit(
            close_source=adapter.close if in_place else None,
            restore_source=(lambda: adapter.restore_file_handle(mode)) if in_place else None,
        )
    _emit(
        profile_callback,
        "transaction_commit",
        component=destination_path,
        method=method,
        temp_fsync_s=stats.temp_fsync_seconds,
        fingerprint_s=stats.fingerprint_seconds,
        source_close_s=stats.source_close_seconds,
        replace_s=stats.replace_seconds,
        parent_fsync_s=stats.parent_fsync_seconds,
        total_s=stats.total_seconds,
    )
    # The fsync of the temporary file is most of the wait after the last write of a large file.
    _logger.debug(
        "backed rewrite commit (%s): temp_fsync=%.3fs replace=%.3fs parent_fsync=%.3fs total=%.3fs (%s)",
        method,
        stats.temp_fsync_seconds,
        stats.replace_seconds,
        stats.parent_fsync_seconds,
        stats.total_seconds,
        destination_path,
    )
    if in_place:
        if reshaped:
            attach_values(adata, os.fspath(adata.filename), values, mode=mode)
        else:
            reattach(adata, mode, load=load)
        adata.uns.pop(AUTO_PERSIST_UNS_KEY, None)
    return values
