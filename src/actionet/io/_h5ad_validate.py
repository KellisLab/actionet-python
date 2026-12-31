"""Check the structure of an H5AD file without loading its content.

A rewrite calls this on its temporary file before it replaces the original. It reads
attributes, shapes, and the offsets (``indptr``) of sparse matrices. ``ad.read_h5ad(path,
backed="r")``, which it replaces, loads everything except ``X``.
"""

from __future__ import annotations

import os

import h5py
import numpy as np

_DEEP_ENV = "ACTIONET_H5AD_DEEP_VALIDATE"


def _text(value) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _encoding(node) -> str:
    return _text(node.attrs.get("encoding-type", ""))


def _is_group(node) -> bool:
    return hasattr(node, "keys")


def _length(node) -> int | None:
    """Entries along the first axis of a stored array, column or data frame; None if this encoding is unknown."""
    if not _is_group(node):
        return int(node.shape[0]) if node.shape else None
    encoding = _encoding(node)
    if encoding == "dataframe":
        return _length(node[_text(node.attrs["_index"])])
    if encoding in ("csr_matrix", "csc_matrix"):
        return int(node.attrs["shape"][0])
    for name in ("codes", "values"):  # categorical, nullable
        if name in node:
            return _length(node[name])
    return int(node.attrs["length"]) if "length" in node.attrs else None  # awkward array


class _Checker:
    def __init__(self, handle):
        self.file = handle

    def fail(self, path: str, problem: str) -> None:
        raise ValueError(f"The rewritten H5AD file is not valid: {path} {problem}")

    def length(self, path: str, expected: int) -> None:
        found = _length(self.file[path])
        if found is not None and found != expected:
            self.fail(path, f"has {found} entries, expected {expected}")

    def frame(self, path: str, expected: int | None = None) -> int:
        """Check a data frame and return its number of rows."""
        if path not in self.file:
            self.fail(path, "is missing")
        node = self.file[path]
        if not _is_group(node) or _encoding(node) != "dataframe":
            self.fail(path, "is not stored as a data frame")
        index = _text(node.attrs.get("_index", ""))
        if index not in node:
            self.fail(path, f"has no index {index!r}")
        rows = _length(node[index])
        if expected is not None and rows != expected:
            self.fail(f"{path}/{index}", f"has {rows} entries, expected {expected}")
        for column in node.attrs.get("column-order", ()):
            column = _text(column)
            if column not in node:
                self.fail(f"{path}/{column}", "is missing")
            self.length(f"{path}/{column}", rows)
        return rows

    def matrix(self, path: str, shape: tuple[int, int]) -> None:
        """Check the shape of a matrix, and the arrays of a sparse one."""
        node = self.file[path]
        encoding = _encoding(node)
        if not _is_group(node):
            found = tuple(node.shape)
        elif encoding in ("csr_matrix", "csc_matrix"):
            found = tuple(int(size) for size in node.attrs.get("shape", ()))
            self.sparse(path, found, found[0 if encoding == "csr_matrix" else 1] if len(found) == 2 else 0)
        else:
            return
        if found[:2] != tuple(shape):
            self.fail(path, f"has shape {found}, expected {tuple(shape)}")

    def sparse(self, path: str, shape: tuple[int, ...], major: int) -> None:
        node = self.file[path]
        missing = [name for name in ("data", "indices", "indptr") if name not in node]
        if missing:
            self.fail(path, f"has no {', '.join(missing)}")
        count = int(node["data"].shape[0])
        if node["indices"].shape[0] != count:
            self.fail(path, f"has {count} values and {node['indices'].shape[0]} indices")
        indptr = node["indptr"][...]
        if indptr.size != major + 1:
            self.fail(f"{path}/indptr", f"has {indptr.size} entries, expected {major + 1} for shape {shape}")
        if indptr[0] != 0 or indptr[-1] != count or np.any(indptr[1:] < indptr[:-1]):
            self.fail(f"{path}/indptr", f"does not run from 0 to {count} without decreasing")

    def encoded(self, path: str) -> None:
        """Check that a value of ``uns`` and everything in it says how it is stored."""
        node = self.file[path]
        encoding = _encoding(node)
        if not encoding and not _is_group(node):  # AnnData 0.12 stores "a/b" in a group "a" without attributes
            self.fail(path, "has no encoding-type")
        if encoding in ("", "dict"):
            for name in node:
                self.encoded(f"{path}/{name}")
        elif encoding == "dataframe":
            self.frame(path)

    def members(self, path: str):
        return [f"{path}/{name}" for name in self.file[path]] if path in self.file else []


def validate_h5ad_structure(path: str, shape: tuple[int, int], *, deep: bool | None = None) -> None:
    """Raise ``ValueError`` if the file is not a consistent AnnData file with this shape.

    ``deep=True``, or the environment variable ``ACTIONET_H5AD_DEEP_VALIDATE=1``, also opens the file
    with AnnData, which loads everything except ``X``.
    """
    n_obs, n_vars = (int(size) for size in shape)
    with h5py.File(path, "r") as handle:
        check = _Checker(handle)
        if _encoding(handle) not in ("", "anndata"):
            check.fail("/", f"has encoding-type {_encoding(handle)!r}")
        check.frame("obs", n_obs)
        check.frame("var", n_vars)
        for name in (["X"] if "X" in handle else []) + check.members("layers"):
            check.matrix(name, (n_obs, n_vars))
        for container in ("layers", "obsm", "varm", "obsp", "varp"):
            for name in check.members(container):
                if _is_group(handle[name]) and not _encoding(handle[name]):
                    check.fail(name, "is a group without encoding-type")
        for container, size in (("obsm", n_obs), ("varm", n_vars), ("obsp", n_obs), ("varp", n_vars)):
            for name in check.members(container):
                if container in ("obsp", "varp"):
                    check.matrix(name, (size, size))
                elif _encoding(handle[name]) in ("csr_matrix", "csc_matrix"):
                    columns = int(handle[name].attrs["shape"][1])
                    check.matrix(name, (size, columns))
                elif _encoding(handle[name]) == "dataframe":
                    check.frame(name, size)
                else:
                    check.length(name, size)
        if "raw" in handle:
            columns = check.frame("raw/var")
            if "raw/X" in handle:
                check.matrix("raw/X", (n_obs, columns))
            for name in check.members("raw/varm"):
                check.length(name, columns)
        for name in check.members("uns"):
            check.encoded(name)

    if deep if deep is not None else os.environ.get(_DEEP_ENV, "") not in ("", "0"):
        import anndata as ad

        ad.read_h5ad(path, backed="r").file.close()
