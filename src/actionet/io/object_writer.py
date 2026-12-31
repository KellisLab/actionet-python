"""Write a backed AnnData object to an H5AD file, as the object is in memory.

Every rewrite of a backed file uses :func:`write_object`: persist, checkpoint,
normalization, decompression, subsets and the materialization of views. The rule is
the same for all of them:

- ``X``, ``raw.X`` and other values that are handles into the backing file are taken from
  the file.
- Everything else is taken from the object. What the object does not have is not in the
  new file, except top-level objects that AnnData does not know.
- An array that equals its stored copy keeps its stored form (compression, chunks, datasets
  shared by hard links). Another value is written with AnnData's codec, with the
  compression of the element it replaces.

:func:`actionet.io.rewrite.run_rewrite` adds what a rewrite needs around it: the
temporary file, the validation, the atomic replacement and the object's new handle.
"""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from .anndata_io import copy_h5_attrs
from .backed_adapter import BackedAnnDataAdapter, BackedMatrixLocation, is_file_handle, open_element
from .compression import get_matrix_compression_policy, sparse_group_format
from .native_h5ad import (
    execute_native_subset,
    native_copy_matrix,
    native_matrix_info,
    plan_native_subset,
    read_natively,
)
from .python_writers import _write_subsetted_matrix

#: Key of ``uns`` in which earlier versions kept the auto-persist setting. It is not written any more.
AUTO_PERSIST_UNS_KEY = "_actionet_auto_persist"

#: Containers of the object: (name, axis of the rows, axis of the columns if that is an axis of the object).
_CONTAINERS = (
    ("layers", "obs", "var"),
    ("obsm", "obs", None),
    ("varm", "var", None),
    ("obsp", "obs", "obs"),
    ("varp", "var", "var"),
)
_KNOWN_TOP_LEVEL = {"X", "obs", "var", "uns", "raw", *(name for name, _, _ in _CONTAINERS)}
#: ``raw`` in files of old AnnData versions; written as ``raw/...``.
_LEGACY_RAW = {"raw.X", "raw.var", "raw.varm", "raw.cat"}

#: Bytes per piece when an array is compared with, or copied from, the file.
_PIECE_BYTES = 1 << 26
#: Unchanged arrays of at least this size are copied by the native engine, which paces its writes.
_NATIVE_COPY_BYTES = 1 << 26

ProfileCallback = Callable[[dict[str, object]], None]
#: Writes one matrix into the finished file at the given path. ``write_object`` calls it last.
FillCallback = Callable[[str], None]


@dataclass
class Element:
    """One object of the new file.

    Exactly one source is set: ``group`` (an empty container), ``stored`` (that object of the source
    file, or the selected part of that matrix), ``matrix`` (a handle into another file or to another
    path) or ``value``. ``value`` next to ``stored`` is the equal copy that the object keeps in memory.
    """

    path: str
    value: Any = None
    stored: str | None = None
    matrix: Any = None
    group: str | None = None
    rows: np.ndarray | None = None
    cols: np.ndarray | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def selected(self) -> bool:
        return self.rows is not None or self.cols is not None


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def _is_nullable_string_dtype(dtype: Any) -> bool:
    """Return True for pandas ``StringDtype`` (python or pyarrow storage), not for ``object``."""
    return isinstance(dtype, pd.StringDtype)


def _coerce_categorical_object_categories(series: pd.Series) -> pd.Series:
    """Rebuild a categorical whose ``.categories`` are StringDtype as object.

    AnnData writes the categories array like a column, so it meets the same
    ``allow_write_nullable_strings`` guard.
    """
    cats = series.cat.categories
    if not _is_nullable_string_dtype(cats.dtype):
        return series
    return series.cat.rename_categories(cats.astype(object))


def coerce_nullable_strings_for_write(df: pd.DataFrame) -> pd.DataFrame:
    """Return a shallow copy of ``df`` whose strings AnnData can store.

    StringDtype columns and index (what AnnData >= 0.12 returns on read) become ``object``, which
    every AnnData version can write and read. With missing values, only the nullable string
    encoding can hold a column: it keeps, or gets, StringDtype, and the caller has to allow it with
    ``anndata.settings.allow_write_nullable_strings``. Categoricals with StringDtype categories get
    object categories. Other columns are left alone.
    """
    result = df.copy(deep=False)
    if _is_nullable_string_dtype(result.index.dtype):
        result.index = result.index.astype(object)
    for col in result.columns:
        series = result[col]
        if _is_nullable_string_dtype(series.dtype):
            if not series.isna().any():
                result[col] = series.astype(object)
        elif isinstance(series.dtype, pd.CategoricalDtype):
            result[col] = _coerce_categorical_object_categories(series)
        elif series.dtype == object and series.isna().any() and pd.api.types.infer_dtype(series, skipna=True) == "string":
            result[col] = series.astype("string")
    return result


def _writable(value: Any) -> Any:
    """``value`` in a form that AnnData's codec accepts, also inside mappings: tuples are stored like lists."""
    if isinstance(value, pd.DataFrame):
        return coerce_nullable_strings_for_write(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, Mapping):
        return {key: _writable(item) for key, item in value.items()}
    return value


def _take(value: Any, rows: np.ndarray | None, cols: np.ndarray | None) -> Any:
    """The selected part of an in-memory value; ``None`` keeps an axis."""
    if sp.issparse(value) and value.format in ("csr", "csc"):
        indptr = value.indptr
        if indptr.dtype != value.indices.dtype and max(*value.shape, value.nnz) <= np.iinfo(np.int32).max:
            # SciPy would convert the larger array, the indices, for every selection.
            value = type(value)((value.data, value.indices.astype(np.int32, copy=False), indptr.astype(np.int32)),
                                shape=value.shape, copy=False)
        if value.format == "csc" and cols is not None:
            value, cols = value[:, cols], None
    if rows is not None:
        value = value.iloc[rows] if isinstance(value, pd.DataFrame) else value[rows]
    if cols is not None:
        value = value[:, cols]
    return value


def copy_value(value: Any) -> Any:
    return value.copy() if isinstance(value, (np.ndarray, pd.DataFrame)) or sp.issparse(value) else copy.deepcopy(value)


def _bits(array: np.ndarray) -> np.ndarray:
    """The array as unsigned integers: NaN equals itself, and 0.0 differs from -0.0."""
    array = np.ascontiguousarray(array)
    unit = {1: np.uint8, 2: np.uint16, 4: np.uint32}.get(array.dtype.itemsize, np.uint64)
    return array.reshape(-1).view(unit)


def _dataset_equals(dataset, array: np.ndarray, *, exact: bool = True) -> bool:
    """Whether a dataset stores this array: the same bits, or with ``exact=False`` the same numbers."""
    array = np.asarray(array)
    if dataset.shape != array.shape or array.dtype.kind not in "biufc" or dataset.dtype.kind != array.dtype.kind:
        return False
    if exact and (dataset.dtype != array.dtype or array.dtype.itemsize not in (1, 2, 4, 8, 16)):
        return False
    if array.ndim == 0:
        return bool(np.array_equal(dataset[()], array[()]))
    step = max(1, _PIECE_BYTES // max(1, array.dtype.itemsize * int(np.prod(array.shape[1:]))))
    for start in range(0, array.shape[0], step):
        stored, held = dataset[start : start + step], array[start : start + step]
        if not (np.array_equal(_bits(stored), _bits(held)) if exact else np.array_equal(stored, held)):
            return False
    return True


def stored_equals(node, value: Any) -> bool:
    """Whether an object of a file, in the current encoding, stores exactly this array or sparse matrix."""
    encoding = node.attrs.get("encoding-type", "")
    encoding = encoding.decode() if isinstance(encoding, bytes) else encoding
    if sp.issparse(value):
        return bool(
            value.format in ("csr", "csc")
            and encoding == f"{value.format}_matrix"
            and sparse_group_format(node) == value.format
            and tuple(node.attrs.get("shape", ())) == tuple(value.shape)
            and _dataset_equals(node["indptr"], value.indptr, exact=False)
            and _dataset_equals(node["indices"], value.indices, exact=False)
            and _dataset_equals(node["data"], value.data)
        )
    return bool(type(value) is np.ndarray and encoding == "array" and not hasattr(node, "keys")
                and _dataset_equals(node, value))


def _datasets(node) -> Iterator[h5py.Dataset]:
    if isinstance(node, h5py.Group):
        for name in node:
            yield from _datasets(node[name])
    elif isinstance(node, h5py.Dataset):  # not a stored type
        yield node


def _is_array(value: Any) -> bool:
    """Whether AnnData stores the value only in datasets with at least one dimension."""
    return isinstance(value, np.ndarray) and value.ndim > 0 or sp.issparse(value) or isinstance(value, pd.DataFrame)


def stored_compression(node, value: Any = None) -> dict[str, Any]:
    """``dataset_kwargs`` for a value that replaces ``node``: the filters of its first compressed dataset.

    The shuffle filter is kept only for arrays, sparse matrices and data frames. A mapping can hold a
    string, and AnnData passes ``shuffle`` on to the scalar dataset of a string, which HDF5 refuses.
    """
    for dataset in _datasets(node):
        if dataset.compression is not None:
            kwargs = {"compression": dataset.compression, "compression_opts": dataset.compression_opts}
            if dataset.shuffle and _is_array(value):
                kwargs["shuffle"] = True
            return {key: option for key, option in kwargs.items() if option is not None}
    return {}


def _storage_key(node) -> tuple[int, int]:
    """Identity of a stored object: the same for all hard links to it."""
    info = h5py.h5o.get_info(node.id)
    return info.fileno, info.addr


def is_filtered(node) -> bool:
    """Whether any dataset of a stored object is compressed or has another HDF5 filter."""
    return any(dataset.id.get_create_plist().get_nfilters() > 0 for dataset in _datasets(node))


def _stored_bytes(node) -> int:
    return sum(int(dataset.id.get_storage_size()) for dataset in _datasets(node))


# ---------------------------------------------------------------------------
# What to write
# ---------------------------------------------------------------------------


def _path_in_file(adapter: BackedAnnDataAdapter, value: Any) -> str | None:
    """The path of a matrix that is a handle into the backing file, or ``None``."""
    node = value if isinstance(value, (h5py.Dataset, h5py.Group)) else getattr(value, "group", None)
    try:
        name = node.name.strip("/")
    except Exception:  # not a handle, or one into a closed file
        return None
    return name if name and adapter.matrix_location(value, name) is not None else None


def _check_aligned(container: str, key: Any, value: Any, names: pd.Index) -> None:
    """Raise for an element of an aligned container that AnnData could not read back from a file."""
    if "/" in str(key):
        raise ValueError(f"adata.{container}[{key!r}] cannot be stored: HDF5 uses '/' to separate groups. Rename the key.")
    if isinstance(value, pd.DataFrame) and not np.array_equal(
        np.asarray(value.index, dtype=object), np.asarray(names, dtype=object)
    ):
        axis = "obs" if container.startswith("obs") else "var"
        raise ValueError(
            f"adata.{container}[{key!r}] is a data frame with another index than adata.{axis}, and AnnData cannot read a "
            f"file with it. Set its index to adata.{axis}_names. (`adata.{axis}_names = ...` renames both at once.)"
        )


def object_elements(
    adata: AnnData,
    *,
    rows: np.ndarray | None = None,
    cols: np.ndarray | None = None,
    plain: Callable[[str], bool] | None = None,
    skip: frozenset[str] = frozenset(),
) -> Iterator[Element]:
    """Yield the elements of the new file, in file order; values are selected when they are asked for.

    ``rows`` and ``cols`` are ``None`` for a whole axis in its order. ``plain(path)`` tells whether an
    element will be stored without filters. The paths in ``skip`` are written by the caller.
    """
    adapter = BackedAnnDataAdapter(adata)
    axes = {"obs": rows, "var": cols, None: None}

    def in_file(path: str, value: Any, row_sel, col_sel, stored: str | None = None) -> Element:
        stored = stored or path
        if adapter.matrix_location(value, stored) is None:
            # A handle into this file at another path is read by its path, like the others: a handle
            # would be stale after the file was closed for a native read (a locked file).
            stored = _path_in_file(adapter, value)
        if stored is not None:
            return Element(path, stored=stored, rows=row_sel, cols=col_sel)
        return Element(path, matrix=value, rows=row_sel, cols=col_sel)

    def element(path: str, value: Any, row_sel=None, col_sel=None, *, compare: bool = True) -> Element:
        if is_file_handle(value):
            return in_file(path, value, row_sel, col_sel)
        value = _take(value, row_sel, col_sel)
        node = adapter.file_handle.get(path)
        if node is None:
            return Element(path, value=value, rows=row_sel, cols=col_sel)
        make_plain = plain is not None and plain(path)
        if (
            compare
            and row_sel is None
            and col_sel is None
            and not (make_plain and is_filtered(node))
            and stored_equals(node, value)
        ):
            return Element(path, value=value, stored=path)
        return Element(path, value=value, rows=row_sel, cols=col_sel,
                       kwargs={} if make_plain else stored_compression(node, value))

    if "X" not in skip and "X" in adapter.file_handle:  # AnnData without X stores none
        yield in_file("X", adata.X, rows, cols)
    yield element("obs", adata.obs, rows, compare=False)
    yield element("var", adata.var, cols, compare=False)

    for name, row_axis, col_axis in _CONTAINERS:
        container = getattr(adata, name)
        keys = [key for key in container.keys() if key is not None]  # AnnData 0.13 lists X as layers[None]
        prefix = f"{name}/"
        if not keys and name not in adapter.file_handle and not any(path.startswith(prefix) for path in skip):
            continue
        yield Element(name, group="dict")
        names = adata.obs_names if row_axis == "obs" else adata.var_names
        for key in keys:
            _check_aligned(name, key, container[key], names)
            if f"{prefix}{key}" not in skip and container[key] is not None:
                yield element(f"{prefix}{key}", container[key], axes[row_axis], axes[col_axis])

    yield Element("uns", group="dict")
    for key, value in adata.uns.items():
        if key != AUTO_PERSIST_UNS_KEY:
            yield element(f"uns/{key}", value, compare=False)

    raw = adata.raw
    if raw is not None:
        yield Element("raw", group="raw")
        yield in_file("raw/X", raw.X, rows, None, "raw/X" if "raw/X" in adapter.file_handle else "raw.X")
        yield element("raw/var", raw.var, compare=False)
        if raw.varm is not None and len(raw.varm) or "raw/varm" in adapter.file_handle:
            yield Element("raw/varm", group="dict")
            for key, value in raw.varm.items():
                yield element(f"raw/varm/{key}", value)

    for name in list(adapter.file_handle):
        if name not in _KNOWN_TOP_LEVEL | _LEGACY_RAW:
            yield Element(name, stored=name)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _emit(callback: ProfileCallback | None, event: str, **details: object) -> None:
    """Report one private profiling event when requested."""
    if callback is not None:
        callback({"event": event, **details})


def _file_size(handle) -> int:
    """HDF5's current view of the file size, or ``-1`` if unavailable."""
    try:
        return int(handle.id.get_filesize())
    except Exception:
        return -1


def _parent(root, path: str):
    """The group that holds an element, and the name in it."""
    for container in ("raw/varm", "raw", "uns", *(name for name, _, _ in _CONTAINERS)):
        if path.startswith(container + "/"):
            return root[container], path[len(container) + 1 :]
    return root, path


def copy_plain(node, parent, name: str) -> None:
    """Copy an object of the file without its filters, a piece at a time."""
    if hasattr(node, "keys"):
        group = parent.create_group(name)
        copy_h5_attrs(node, group)
        for child in node:
            copy_plain(node[child], group, child)
        return
    kwargs = {"shape": node.shape, "dtype": node.dtype}
    if node.chunks is not None:
        kwargs.update(chunks=node.chunks, maxshape=node.maxshape)
    dataset = parent.create_dataset(name, **kwargs)
    if node.shape == ():
        dataset[()] = node[()]
    elif node.shape is not None:
        step = max(1, _PIECE_BYTES // max(1, node.dtype.itemsize * int(np.prod(node.shape[1:]))))
        if node.chunks is not None:
            step = -(-step // node.chunks[0]) * node.chunks[0]
        for start in range(0, node.shape[0], step):
            dataset[start : start + step] = node[start : start + step]
    copy_h5_attrs(node, dataset)


class _SharedDatasets:
    """Datasets of the source that several elements share through hard links.

    ``layers/<normalized>`` shares ``indices`` with ``X``. A copy of both keeps that.
    """

    def __init__(self):
        self._copies: dict[tuple, str] = {}

    def register(self, path: str, node, plain: bool) -> dict[str, str]:
        """Note the datasets of an element that is copied; return those that are copied already, by name."""
        shared = {}
        for name in node if hasattr(node, "keys") else ():
            first = self._copies.setdefault((*_storage_key(node[name]), plain), f"{path}/{name}")
            if first != f"{path}/{name}":
                shared[name] = first
        return shared


def write_object(
    adata: AnnData,
    destination_path: str,
    *,
    rows: np.ndarray | None = None,
    cols: np.ndarray | None = None,
    fill: Mapping[str, FillCallback] | None = None,
    plain: Callable[[str], bool] | None = None,
    chunk_size: int,
    elements: Iterable[Element] | None = None,
    keep: Literal["share", "copy"] | None = None,
    transaction: Any = None,
    profile_callback: ProfileCallback | None = None,
) -> dict[str, Any]:
    """Write the object, or the selected cells and genes of it, to a new file.

    Parameters
    ----------
    adata
        A backed object that is not a view.
    rows, cols
        Selected cells and genes in their order, or ``None`` for a whole axis.
    fill
        ``{"X": write}`` or ``{"layers/<name>": write}`` for matrices that the caller computes.
        ``write(destination_path)`` runs after everything else is in the file.
    plain
        ``plain(path)`` tells whether an element is stored without filters. Default: as it is stored now.
    chunk_size
        Rows per batch of the matrix transfers.
    elements
        What :func:`object_elements` gave for the same arguments, if the caller has it already.
    keep
        Return the in-memory content of the new object by path, for
        :func:`~actionet.io.backed_adapter.attach_values`. Elements that stay in the file get ``None``.
        With ``"copy"``, nothing in it is shared with ``adata``.
    transaction
        The :class:`~actionet.io.rewrite.RewriteTransaction` around this call, if there is one.
    """
    started = perf_counter()
    adapter = BackedAnnDataAdapter(adata)
    adapter.flush(context="rewrite")
    fill = dict(fill or {})
    kept: dict[str, Any] = {}
    shared_datasets = _SharedDatasets()
    native_copies: list[tuple[str, str, bool, str | None]] = []
    native_subsets: list[tuple[str, object]] = []
    linked: list[tuple[str, str, dict[str, str]]] = []

    def native(call):
        return read_natively(adapter, call, transaction=transaction)

    def copy_stored(destination, element: Element) -> str:
        """Copy an object of the file now, or leave it to the native engine or to the end."""
        source = adapter.file_handle
        node = source[element.stored]
        parent, name = _parent(destination, element.path)
        if element.path.partition("/")[0] not in _KNOWN_TOP_LEVEL:
            source.copy(node, parent, name=name)
            return "h5copy"
        make_plain = plain is not None and plain(element.path) and is_filtered(node)
        shared = shared_datasets.register(element.path, node, make_plain)
        if set(shared) <= {"indices"} and (element.value is None or _stored_bytes(node) >= _NATIVE_COPY_BYTES):
            location = BackedMatrixLocation(adapter.filename, f"/{element.stored}")
            if native(lambda: native_matrix_info(location, preserve_layout=not make_plain)) is not None:
                structure = shared["indices"].removesuffix("/indices") if shared else None
                native_copies.append((element.path, element.stored, not make_plain, structure))
                return "deferred"
            source = adapter.file_handle
            node = source[element.stored]
        if shared and not make_plain:
            linked.append((element.path, element.stored, shared))
            return "deferred"
        if make_plain:
            copy_plain(node, parent, name)
        else:
            source.copy(node, parent, name=name)
        return "h5copy"

    def transfer(destination, element: Element) -> str:
        matrix = element.matrix if element.stored is None else open_element(adapter.file_handle[element.stored])
        rows = np.arange(matrix.shape[0], dtype=np.int64) if element.rows is None else element.rows
        cols = np.arange(matrix.shape[1], dtype=np.int64) if element.cols is None else element.cols
        if element.stored is not None:
            location = BackedMatrixLocation(adapter.filename, f"/{element.stored}")
            plan = native(lambda: plan_native_subset(location, rows, cols))
            if plan is not None:
                native_subsets.append((element.path, plan))
                return "deferred"
            matrix = open_element(adapter.file_handle[element.stored])
        _write_subsetted_matrix(destination, element.path, matrix, rows, element.cols, chunk_size,
                                compression_policy=get_matrix_compression_policy(matrix),
                                profile_callback=profile_callback)
        return "matrix"

    def write(destination, element: Element) -> str:
        if element.group is not None:
            _make_group(destination, element)
            return "group"
        if keep is not None:
            kept[element.path] = copy_value(element.value) if keep == "copy" and not element.selected else element.value
        if element.matrix is not None or element.stored is not None and element.selected:
            return transfer(destination, element)
        if element.stored is not None:
            return copy_stored(destination, element)
        return _write_value(destination, element)

    with ad.settings.override(allow_write_nullable_strings=True), h5py.File(destination_path, "w") as destination:
        copy_h5_attrs(adapter.file_handle, destination)
        if elements is None:
            elements = object_elements(adata, rows=rows, cols=cols, plain=plain, skip=frozenset(fill))
        for element in elements:
            if profile_callback is None:
                write(destination, element)
                continue
            before, begin = _file_size(destination), perf_counter()
            kind = write(destination, element)
            write_s, begin_flush = perf_counter() - begin, perf_counter()
            if kind in ("group", "deferred", "matrix"):
                continue
            destination.flush()
            _emit(profile_callback, "component", component=element.path, kind=kind, write_s=write_s,
                  hdf5_flush_s=perf_counter() - begin_flush, total_s=perf_counter() - begin,
                  output_bytes_before=before, output_bytes=_file_size(destination))
        closing = perf_counter()
    close_s = perf_counter() - closing

    for path, stored, preserve, structure in native_copies:
        _run_native(profile_callback, destination_path, path, chunk_size, lambda collect: native(
            lambda: native_copy_matrix(adapter.filename, f"/{stored}", destination_path, f"/{path}",
                                       max_rows_per_batch=chunk_size, preserve_layout=preserve,
                                       collect_span_stats=collect,
                                       destination_structure_path=structure and f"/{structure}",
                                       destination_structure_is_exact_copy=structure is not None)))
    for path, plan in native_subsets:
        _run_native(profile_callback, destination_path, path, chunk_size, lambda collect: native(
            lambda: execute_native_subset(plan, destination_path, path, max_rows_per_batch=chunk_size,
                                          collect_span_stats=collect)))

    if linked:
        source = adapter.file_handle
        with h5py.File(destination_path, "r+") as destination:
            for path, stored, shared in linked:
                parent, name = _parent(destination, path)
                group = parent.create_group(name)
                copy_h5_attrs(source[stored], group)
                for child in source[stored]:
                    if child in shared:
                        group[child] = destination[shared[child]]
                    else:
                        source.copy(source[stored][child], group, name=child)
    for write_matrix in fill.values():
        native(lambda: write_matrix(destination_path))

    _emit(profile_callback, "close", component=destination_path, close_s=close_s,
          output_bytes=os.path.getsize(destination_path))
    _emit(profile_callback, "filtered_write", component=destination_path, total_s=perf_counter() - started,
          output_bytes=os.path.getsize(destination_path))
    return kept


def write_plain_matrix(adata: AnnData, layer: str | None, destination_path: str, *, chunk_size: int) -> None:
    """Write one matrix of the backing file to an existing empty file, at the same path and without filters."""
    adapter = BackedAnnDataAdapter(adata)
    path = "X" if layer is None else f"layers/{layer}"
    location = BackedMatrixLocation(adapter.filename, f"/{path}")

    def copy_natively() -> bool:
        if native_matrix_info(location, preserve_layout=False) is None:
            return False
        native_copy_matrix(adapter.filename, f"/{path}", destination_path, f"/{path}", max_rows_per_batch=chunk_size,
                           preserve_layout=False)
        return True

    with h5py.File(destination_path, "w"):
        pass
    if not read_natively(adapter, copy_natively):
        with h5py.File(destination_path, "w") as destination:
            parent, _, name = path.rpartition("/")
            copy_plain(adapter.file_handle[path], destination.create_group(parent) if parent else destination, name)


def _write_value(destination, element: Element) -> str:
    """Write an in-memory value with AnnData's codec, and return its kind for the profile."""
    parent, name = _parent(destination, element.path)
    value = _writable(element.value)
    if not isinstance(value, pd.DataFrame):
        ad.io.write_elem(parent, name, value, dataset_kwargs=element.kwargs)
        return "value"
    # A column "B/T ratio" is read back as it was. AnnData 0.13 refuses it because of the keys of mappings.
    with ad.settings.override(disallow_forward_slash_in_h5ad=False):
        ad.io.write_elem(parent, name, value, dataset_kwargs=element.kwargs)
    return "dataframe"


def _make_group(destination, element: Element) -> None:
    group = destination.create_group(element.path)
    group.attrs["encoding-type"] = element.group
    group.attrs["encoding-version"] = "0.1.0"


def stale_fraction(adata: AnnData, elements: list[Element]) -> float:
    """Share of the file that would hold nothing if ``elements`` were written into a clone of it.

    That is what the file does not use now, plus what the elements replace. Infinite if a clone cannot be
    used because an element has to come from another place of this file or from another one.
    """
    source = BackedAnnDataAdapter(adata).file_handle
    if any(element.matrix is not None or element.stored not in (None, element.path) for element in elements):
        return math.inf
    kept = {
        _storage_key(dataset): int(dataset.id.get_storage_size())
        for element in elements
        if element.stored is not None
        for dataset in _datasets(source[element.path])
    }
    size = int(source.id.get_filesize())
    return 1.0 - sum(kept.values()) / size


def update_clone(
    clone_path: str,
    elements: list[Element],
    *,
    fill: Mapping[str, FillCallback] | None = None,
    native: Callable[[Callable[[], Any]], Any] = lambda call: call(),
    profile_callback: ProfileCallback | None = None,
) -> None:
    """Make a clone of the backing file what :func:`write_object` would write, by changing only what differs."""
    fill = dict(fill or {})
    started = perf_counter()
    unchanged = {element.path for element in elements if element.stored is not None}
    groups = {element.path for element in elements if element.group is not None}
    with ad.settings.override(allow_write_nullable_strings=True), h5py.File(clone_path, "r+") as clone:
        # First everything that goes, so that HDF5 can use its space for what comes.
        for name in list(clone):
            if name in _KNOWN_TOP_LEVEL | _LEGACY_RAW and name not in unchanged and name not in groups:
                del clone[name]
        for container in groups:
            for name in list(clone.get(container, ())):
                if f"{container}/{name}" not in unchanged | groups:
                    del clone[container][name]
        for element in elements:
            if element.group is not None:
                if element.path not in clone:
                    _make_group(clone, element)
            elif element.stored is None:
                begin = perf_counter()
                kind = _write_value(clone, element)
                _emit(profile_callback, "component", component=element.path, kind=kind, write_s=perf_counter() - begin,
                      hdf5_flush_s=0.0, total_s=perf_counter() - begin)
    for write_matrix in fill.values():
        native(lambda: write_matrix(clone_path))
    _emit(profile_callback, "clone_update", component=clone_path, total_s=perf_counter() - started,
          output_bytes=os.path.getsize(clone_path))


def _run_native(callback: ProfileCallback | None, destination_path: str, path: str, chunk_size: int,
                transfer: Callable[[bool], dict[str, Any]]) -> None:
    """Run one native transfer into the finished HDF5 file, with its profile events when requested."""
    if callback is None:
        transfer(False)
        return
    before, started = os.path.getsize(destination_path), perf_counter()
    stats = transfer(True)
    total_s, after = perf_counter() - started, os.path.getsize(destination_path)
    out = stats["destination"]
    _emit(callback, "dense_component" if stats["source"]["encoding"] == "dense" else "sparse_component",
          component=path, native=True, rows=out["shape"][0], columns=out["shape"][1], nnz=out["nnz"],
          chunk_size=chunk_size, source_read_s=stats["source_read_seconds"], selection_s=stats["planning_seconds"],
          conversion_s=stats["packing_seconds"], destination_write_s=stats["destination_write_seconds"],
          finalize_s=stats["flush_seconds"], total_s=total_s, output_bytes=after)
    _emit(callback, "component_flush", component=path, kind="native_matrix",
          write_s=stats["destination_write_seconds"], hdf5_flush_s=stats["flush_seconds"], total_s=total_s,
          output_bytes_before=before, output_bytes=after)
    _emit(callback, "native_matrix_component", component=path, total_s=total_s, output_bytes_before=before,
          output_bytes=after, **stats)
