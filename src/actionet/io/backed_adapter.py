"""Version-isolated access to AnnData's backed HDF5 lifecycle.

Only this module should know about AnnData's private file-manager details.
The data plane receives ordinary filenames and logical H5AD paths instead
of AnnData or h5py handles.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
from anndata import AnnData


def _normalized_h5_path(path: str) -> str:
    return "/" + str(path).strip("/")


@dataclass(frozen=True)
class BackedMatrixLocation:
    """The stable path identity of one genuinely file-backed matrix."""

    filename: str
    h5_path: str


class BackedAnnDataAdapter:
    """Small compatibility boundary for AnnData 0.12/0.13 backed objects."""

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
            mode = getattr(manager, "_filemode", None) or "r+"
            manager.open(filemode=mode)
        handle = getattr(manager, "_file", None)
        if handle is None:
            raise RuntimeError("AnnData did not provide an open HDF5 file handle")
        return handle

    def flush(self, *, context: str = "backed I/O") -> None:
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
        manager.close()
        return mode

    def restore_file_handle(self, mode: str) -> None:
        """Reopen a handle previously released by :meth:`release_file_handle`."""
        manager = getattr(self.adata, "file", None)
        if manager is None:
            raise RuntimeError("AnnData does not expose a backed file manager")
        manager.open(filemode=mode)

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
        manager = getattr(self.adata, "file", None)
        if manager is not None:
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
        import h5py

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
    import h5py

    return isinstance(value, (h5py.Dataset, h5py.Group)) or isinstance(getattr(value, "group", None), h5py.Group)


def open_element(node) -> Any:
    """The handle AnnData uses for a matrix that stays in the file."""
    return ad.io.sparse_dataset(node) if hasattr(node, "keys") else node


def reattach(adata: AnnData, mode: str, *, load: tuple[str, ...] = ()) -> None:
    """Point a backed object at its file after a rewrite that kept the shape.

    The object keeps its content. Only values that are handles into the file get new handles, and the
    elements in ``load`` (``"layers/<name>"``), which the rewrite computed, are read into it.
    """
    adata.file.close()
    adata.file.open(filemode=mode)
    file = adata.file._file
    for slot in _ALIGNED:
        # The plain dict behind adata.layers and the others: those check every value when they are
        # accessed (AnnData 0.12), which fails for a handle into the file that was closed.
        store = getattr(adata, f"_{slot}")
        for key, value in store.items():
            if key is not None and is_file_handle(value):
                store[key] = open_element(file[slot][key])
    for path in load:
        slot, _, key = path.partition("/")
        getattr(adata, slot)[key] = ad.io.read_elem(file[path])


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
        adata._init_as_actual(None, filename=path, filemode=mode, **arguments)
    for slot, key in in_file:
        getattr(adata, slot)[key] = open_element(adata.file._file[slot][key])
    return adata
