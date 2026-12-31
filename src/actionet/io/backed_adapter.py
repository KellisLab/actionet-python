"""Version-isolated access to AnnData's backed HDF5 lifecycle.

Only this module should know about AnnData's private file-manager details.
The data plane receives ordinary filenames and logical H5AD paths instead
of AnnData or h5py handles.
"""

from __future__ import annotations

import os
import weakref
from dataclasses import dataclass
from typing import Any

import anndata as ad
import h5py
import numpy as np
from anndata import AnnData


def _normalized_h5_path(path: str) -> str:
    return "/" + str(path).strip("/")


@dataclass(frozen=True)
class BackedMatrixLocation:
    """The stable path identity of one genuinely file-backed matrix."""

    filename: str
    h5_path: str


#: The file that each backed object describes, by id of the object: (path, (device, inode)).
_described_files: dict[int, tuple[str, tuple[int, int]]] = {}

#: Values that were handles into the file of an object when this module closed it, by id of the object:
#: (the object, {(slot, key): path of the handle}). Closing the file makes the handles invalid.
_closed_handles: dict[int, tuple[weakref.ref, dict[tuple[str, str], str]]] = {}


def _identity(target: str | int) -> tuple[int, int]:
    """Device and inode of a path or of an open file."""
    status = os.stat(target)
    return status.st_dev, status.st_ino


class BackedAnnDataAdapter:
    """Small compatibility boundary for backed objects of AnnData 0.12.10 to 0.14."""

    def __init__(self, adata: AnnData):
        if not bool(getattr(adata, "isbacked", False)):
            raise ValueError("AnnData object is not file-backed")
        self.adata = adata

    @property
    def filename(self) -> str:
        if not getattr(self.adata, "filename", None):
            raise RuntimeError("Backed AnnData does not expose a filename")
        return os.path.realpath(os.fspath(self.adata.filename))

    @property
    def file_handle(self):
        """Return the open h5py file, reopening through AnnData if necessary."""
        manager = getattr(self.adata, "file", None)
        if manager is None:
            raise RuntimeError("AnnData does not expose a backed file manager")
        if not getattr(manager, "is_open", False):
            self.restore_file_handle(getattr(manager, "_filemode", None) or "r+")
        handle = getattr(manager, "_file", None)
        if handle is None:
            raise RuntimeError("AnnData did not provide an open HDF5 file handle")
        return handle

    def remember_file(self, identity: tuple[int, int] | None = None) -> None:
        """Note that the object describes the file that is at its path now (or the given one)."""
        key = id(self.adata)
        if key not in _described_files:
            weakref.finalize(self.adata, _described_files.pop, key, None)
        _described_files[key] = (self.filename, identity or _identity(self.filename))

    def check_file(self) -> None:
        """Raise if the file at the object's path is not the one that the object describes.

        A rewrite replaces the file. Another object on the same path then still has the old one, and
        what it holds in memory belongs to that: with the ``X`` of the new file it would make a file whose
        rows do not belong together.
        """
        manager = self.adata.file
        if manager.is_open and os.path.realpath(manager._file.filename) != self.filename:
            # adata.write_h5ad(other) of AnnData 0.12 changes the path and leaves the old file open.
            self.restore_file_handle(self.release_file_handle())
        opened = _identity(manager._file.id.get_vfd_handle()) if manager.is_open else None
        path, described = _described_files.get(id(self.adata), (None, None))
        if path != self.filename:  # seen for the first time, or written to another file by AnnData
            described = opened or _identity(self.filename)
            self.remember_file(described)
        if described != _identity(self.filename) or opened not in (None, described):
            raise RuntimeError(
                f"The file of this AnnData object was replaced after the object was opened, for example by "
                f"another object on the same file: {self.filename}. The object no longer matches the file, so it is "
                "not used with it. Open the file again with `ad.read_h5ad(path, backed=...)`; `adata.to_memory()` "
                "still gives the content of this object."
            )

    def flush(self, *, context: str = "backed I/O") -> None:
        """Hand pending writes to the system, for a second reader; the object must match its file."""
        self.check_file()
        try:
            self.file_handle.flush()
        except Exception as exc:
            raise RuntimeError(
                f"{context}: failed to flush backed AnnData handle "
                f"({type(exc).__name__}: {exc})"
            ) from exc

    def release_file_handle(self) -> str | None:
        """Close the backing file, returning its mode for restoration."""
        manager = getattr(self.adata, "file", None)
        if manager is None or not bool(getattr(manager, "is_open", False)):
            return None

        mode = str(getattr(manager, "_filemode", None) or "r+")
        self.close()
        return mode

    def restore_file_handle(self, mode: str) -> None:
        """Reopen a handle previously released by :meth:`release_file_handle`.

        Values of ``layers``, ``obsm`` and the others that were handles into the file get new handles at
        their own paths. Handles into other files stay as they are.
        """
        manager = getattr(self.adata, "file", None)
        if manager is None:
            raise RuntimeError("AnnData does not expose a backed file manager")
        manager.open(filemode=mode)
        _reopen_handles(self.adata, _take_closed_handles(self.adata))

    @property
    def mode(self) -> str:
        handle = self.file_handle
        mode = getattr(handle, "mode", None)
        if mode:
            return str(mode)
        manager = getattr(self.adata, "file", None)
        return str(getattr(manager, "_filemode", "r"))

    @property
    def writable(self) -> bool:
        return "+" in self.mode or self.mode in {"a", "w", "w-", "x"}

    def close(self) -> None:
        """Close the backing file; :meth:`restore_file_handle` gives the handles into it new ones."""
        manager = getattr(self.adata, "file", None)
        if manager is not None:
            _note_handles(self.adata)
            manager.close()

    def real_layer_keys(self) -> list[str]:
        """Hide AnnData 0.13's ``layers[None]`` alias for ``X``."""
        return [key for key in self.adata.layers.keys() if key is not None]

    def matrix_location(
        self,
        matrix: Any,
        expected_h5_path: str,
    ) -> BackedMatrixLocation | None:
        """Return a location only when *matrix* is truly backed at that path.

        In-memory NumPy/SciPy replacements deliberately return ``None`` even
        when an object with the same logical path remains in the source file;
        the in-memory value is authoritative and must use AnnData's codec.
        """
        expected = _normalized_h5_path(expected_h5_path)

        if isinstance(matrix, h5py.Dataset):
            try:
                filename = os.path.realpath(os.fspath(matrix.file.filename))
                actual = _normalized_h5_path(matrix.name)
            except Exception:
                return None
            if filename == self.filename and actual == expected:
                return BackedMatrixLocation(filename, expected)
            return None

        csr_type = getattr(getattr(ad, "abc", None), "CSRDataset", ())
        csc_type = getattr(getattr(ad, "abc", None), "CSCDataset", ())
        backed_sparse_types = tuple(
            cls for cls in (csr_type, csc_type) if isinstance(cls, type)
        )
        if backed_sparse_types and isinstance(matrix, backed_sparse_types):
            group = getattr(matrix, "group", None)
            try:
                filename = os.path.realpath(os.fspath(group.file.filename))
                actual = _normalized_h5_path(group.name)
            except Exception:
                return None
            if filename == self.filename and actual == expected:
                return BackedMatrixLocation(filename, expected)
            return None

        # Some AnnData releases expose experimental backed wrappers without a
        # stable public base class. Accept them only when their HDF5 group
        # proves both file and path identity.
        group = getattr(matrix, "group", None)
        if group is not None:
            try:
                filename = os.path.realpath(os.fspath(group.file.filename))
                actual = _normalized_h5_path(group.name)
            except Exception:
                return None
            if filename == self.filename and actual == expected:
                return BackedMatrixLocation(filename, expected)
        return None


def backed_view_selection(
    adata: AnnData,
) -> tuple[AnnData, np.ndarray, np.ndarray]:
    """Resolve a backed view to its parent and concrete axis selectors."""
    if not bool(getattr(adata, "is_view", False)):
        raise ValueError("AnnData object is not a view")
    parent = getattr(adata, "_adata_ref", None)
    if parent is None:
        raise RuntimeError("AnnData backed view does not expose its parent")

    def _indices(selector, size: int) -> np.ndarray:
        if isinstance(selector, slice):
            return np.arange(*selector.indices(size), dtype=np.int64)
        values = np.asarray(selector)
        if values.dtype == bool:
            return np.flatnonzero(values).astype(np.int64, copy=False)
        return values.astype(np.int64, copy=False).ravel()

    return (
        parent,
        _indices(getattr(adata, "_oidx"), parent.n_obs),
        _indices(getattr(adata, "_vidx"), parent.n_vars),
    )


def init_from_inmemory(adata: AnnData, source: AnnData) -> None:
    """Replace an AnnData object's in-memory contents while keeping identity."""
    adata._init_as_actual(source)


#: Containers whose values AnnData aligns with the axes.
_ALIGNED = ("layers", "obsm", "varm", "obsp", "varp")


def is_file_handle(value: Any) -> bool:
    """Whether a value is a handle into an HDF5 file (a dataset, or AnnData's sparse wrapper), not an array."""
    return isinstance(value, (h5py.Dataset, h5py.Group)) or isinstance(getattr(value, "group", None), h5py.Group)


def open_element(node) -> Any:
    """The handle AnnData uses for a matrix that stays in the file."""
    return ad.io.sparse_dataset(node) if hasattr(node, "keys") else node


def _owner(adata: AnnData) -> AnnData:
    """The object that holds the values: the file of a view, and its handles, belong to its parent."""
    return adata._adata_ref if getattr(adata, "is_view", False) else adata


def _note_handles(adata: AnnData) -> None:
    """Note the values that are handles into the open file of an object, before the file is closed."""
    manager = adata.file
    if not manager.is_open or getattr(manager, "_file", None) is None:
        return
    adata, filename = _owner(adata), os.path.realpath(manager._file.filename)
    paths = {}
    for slot in _ALIGNED:
        # The plain dict behind adata.layers and the others: those check every value when they are
        # accessed (AnnData 0.12), which fails for a handle into a file that was closed.
        for key, value in (getattr(adata, f"_{slot}", None) or {}).items():
            if key is None or not is_file_handle(value):
                continue
            node = value if isinstance(value, (h5py.Dataset, h5py.Group)) else value.group
            if node.id.valid and os.path.realpath(node.file.filename) == filename:
                paths[slot, key] = node.name
    for key in [key for key, (ref, _) in _closed_handles.items() if ref() is None]:
        del _closed_handles[key]
    _closed_handles[id(adata)] = (weakref.ref(adata), paths)


def _take_closed_handles(adata: AnnData) -> dict[tuple[str, str], str]:
    """The paths that :func:`_note_handles` noted for an object, once."""
    adata = _owner(adata)
    ref, paths = _closed_handles.pop(id(adata), (None, {}))
    return paths if ref is not None and ref() is adata else {}


def _reopen_handles(adata: AnnData, paths: dict[tuple[str, str], str]) -> None:
    """Give values that were handles into the closed file new handles into the open one, at these paths."""
    if not paths:
        return
    adata, file = _owner(adata), adata.file._file
    for (slot, key), path in paths.items():
        store = getattr(adata, f"_{slot}")
        if is_file_handle(store.get(key)) and path in file:
            store[key] = open_element(file[path])


def reattach(adata: AnnData, mode: str, *, load: tuple[str, ...] = ()) -> None:
    """Point a backed object at its file after a rewrite that kept the shape.

    The object keeps its content. Only values that were handles into the file get new handles, at their
    own keys: the rewrite stored them there. The elements in ``load`` (``"layers/<name>"``), which the
    rewrite computed, are read into it.
    """
    BackedAnnDataAdapter(adata).close()
    adata.file.open(filemode=mode)
    _reopen_handles(adata, {(slot, key): f"{slot}/{key}" for slot, key in _take_closed_handles(adata)})
    file = adata.file._file
    from .native_h5ad import matrix_read_ahead  # imports this module

    for path in load:
        slot, _, key = path.partition("/")
        stored = file[path]
        nodes = stored.values() if hasattr(stored, "keys") else [stored]
        stored_bytes = sum(node.nbytes for node in nodes if isinstance(node, h5py.Dataset))
        location = BackedMatrixLocation(os.path.realpath(os.fspath(file.filename)), _normalized_h5_path(path))
        with matrix_read_ahead(location, stored_bytes):
            getattr(adata, slot)[key] = ad.io.read_elem(stored)
    BackedAnnDataAdapter(adata).remember_file()


def _init_arguments(values: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Arguments of ``AnnData`` for the content of an object by path, and the elements that stay in the file."""
    slots: dict[str, Any] = {slot: {} for slot in (*_ALIGNED, "uns")}
    in_file = []
    for path, value in values.items():
        slot, _, key = path.partition("/")
        if slot in _ALIGNED and value is None:
            in_file.append((slot, key))
        elif slot in slots:
            slots[slot][key] = value
    if "raw/var" in values:
        varm = {path.removeprefix("raw/varm/"): value for path, value in values.items() if path.startswith("raw/varm/")}
        slots["raw"] = {"var": values["raw/var"], "varm": varm or None}
    return {**slots, "obs": values["obs"], "var": values["var"]}, in_file


def attach_values(adata: AnnData | None, path: str, values: dict[str, Any], *, mode: str = "r+") -> AnnData:
    """Make an object, or a new one if it is ``None``, the backed object of a file that was just written.

    ``values`` is the in-memory content by path, as ``write_object`` returns it. Nothing of it is read
    from the file again.
    """
    arguments, in_file = _init_arguments(values)
    if adata is None:
        adata = AnnData(None, filename=path, filemode=mode, **arguments)
    else:
        if not adata.is_view:  # the file manager of a view is that of its parent
            adata.file.close()
            _take_closed_handles(adata)  # the object gets new values, and handles at their keys
        adata._init_as_actual(None, filename=path, filemode=mode, **arguments)
    for slot, key in in_file:
        getattr(adata, slot)[key] = open_element(adata.file._file[slot][key])
    BackedAnnDataAdapter(adata).remember_file()
    return adata
