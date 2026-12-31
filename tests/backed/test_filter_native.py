"""Filter statistics of backed sparse matrices from one native pass per iteration (core-cleanup P9, slice D).

``compute_filter_masks`` reads a backed sparse matrix through one operator that stays open
over the iterations (``_core.backed_filter_stats``). The path in Python row chunks
(``ACTIONET_BACKED_IO_ENGINE=python``) is the reference here:

- the same masks, and the same sums and counts of every selection, for CSR and CSC, every
  stored dtype, explicit zeros, empty rows and columns, unsorted indices, and views;
- the same bits for every block size, thread count and resident mode;
- one read of the file per iteration, or one in total with a resident store;
- the chunked path where masks or merged duplicates would give other counts, and where the
  native library cannot read the matrix;
- the operator is closed, and the AnnData object usable, however the function ends.

Sums of values that are not integers may differ from scipy's in the last digits: scipy adds
in another order, and float32 values in float32.
"""

from __future__ import annotations

import importlib

import anndata as ad
import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
import actionet._core as _core
from actionet.io import _resident, native_h5ad
from actionet.io.matrix_source import MatrixSource
from actionet.io.native_h5ad import NativeCapabilityError

from .helpers import KEEP, as_format, backed, count_matrix, make_noncanonical, real_matrix, write_anndata, write_sparse

filter_module = importlib.import_module("actionet.preprocessing.filter")

SHAPE = (420, 260)
ALL_THRESHOLDS = dict(min_cells_per_feat=0.06, min_feats_per_cell=14, min_umis_per_cell=80, max_umis_per_cell=190)
THRESHOLDS = {
    "min_cells": dict(min_cells_per_feat=30),
    "min_cells_fraction": dict(min_cells_per_feat=0.07),
    "min_feats": dict(min_feats_per_cell=20),
    "min_umis": dict(min_umis_per_cell=100),
    "max_umis": dict(max_umis_per_cell=130),
    "all": ALL_THRESHOLDS,
    "no_cells": dict(min_cells_per_feat=0.05, min_umis_per_cell=10**6),
    "no_cells_by_counts": dict(min_cells_per_feat=3, min_feats_per_cell=10**4),
    "none": {},
}


def matrix(values="float64", *, unsorted=False):
    """Counts (plus fractions for a float dtype) with explicit zeros, and empty rows and columns."""
    X = count_matrix(shape=SHAPE, density=0.09, seed=3)
    if np.dtype(values).kind == "f":
        X.data = X.data + np.random.default_rng(4).random(X.nnz)
    X.data[::11] = 0.0
    assert (np.diff(X.indptr) == 0).any() and (np.diff(X.tocsc().indptr) == 0).any()
    return make_noncanonical(X, "unsorted", seed=5) if unsorted else X


def write(path, X, **dtypes):
    """An AnnData file whose ``/X`` holds the arrays of ``X`` as they are, with the given dtypes."""
    write_anndata(path, sp.csr_matrix(X.shape))
    source = write_sparse(path.with_suffix(".X"), X, **dtypes)
    with h5py.File(source, "r") as src, h5py.File(path, "r+") as dst:
        del dst["X"]
        src.copy("X", dst)
    return path


def convert(X, fmt):
    """``as_format`` that keeps unsorted indices unsorted."""
    if fmt == "csr":
        return X
    if X.has_sorted_indices:
        return as_format(X, "csc")
    return make_noncanonical(as_format(X.sorted_indices(), "csc"), "unsorted", seed=6)


@pytest.fixture
def calls(monkeypatch):
    """The block profile of the operator after each native pass."""
    profiles = []
    native = _core.backed_filter_stats

    def recording(op, *args, **kwargs):
        result = native(op, *args, **kwargs)
        profiles.append(_core._debug.backed_block_profile(op))
        return result

    monkeypatch.setattr(_core, "backed_filter_stats", recording)
    return profiles


@pytest.fixture
def masks(monkeypatch):
    """``compute_filter_masks`` under a given engine."""

    def run(engine, adata, **kwargs):
        monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
        return an.compute_filter_masks(adata, **kwargs)

    return run


def assert_masks(got, expected):
    for g, e in zip(got, expected, strict=True):
        assert g.dtype == bool
        np.testing.assert_array_equal(g, e)


def assert_same_masks(masks, calls, adata, *, native=True, **thresholds):
    """The masks of the three engines agree; ``native``: whether the native statistics gave them."""
    expected = masks("python", adata, **thresholds)
    assert not calls
    for engine in ("auto", "native"):
        assert_masks(masks(engine, adata, **thresholds), expected)
        assert bool(calls) is native
        calls.clear()
    return expected


# ---------------------------------------------------------------------------
# The same numbers and masks as the chunked path
# ---------------------------------------------------------------------------

DTYPES = [
    ("float64", "int32"), ("float64", "int64"), ("float32", "int32"), ("float32", "int64"), ("int32", "int32"), ("int64", "int64"),
]


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("values,indices", DTYPES)
@pytest.mark.parametrize("unsorted", [False, True], ids=["sorted", "unsorted"])
def test_statistics_and_masks(tmp_path, monkeypatch, masks, calls, fmt, values, indices, unsorted):
    X = convert(matrix(values, unsorted=unsorted), fmt)
    path = write(tmp_path / "x.h5ad", X, data=values, indices=indices)
    with h5py.File(path, "r") as f:
        assert (f["X/data"].dtype, f["X/indices"].dtype) == (np.dtype(values), np.dtype(indices))
        assert (f["X/data"][:] == 0).any()
        np.testing.assert_array_equal(f["X/indices"][:], X.indices)

    adata = ad.read_h5ad(path, backed="r")
    source = MatrixSource(adata)
    n_obs, n_vars = SHAPE
    selections = [
        (np.arange(n_obs), np.arange(n_vars)),
        (np.arange(1, n_obs, 3), np.arange(n_vars)),
        (np.arange(n_obs), np.flatnonzero(np.arange(n_vars) % 5 != 0)),
        (np.flatnonzero(np.arange(n_obs) % 4 != 1), np.arange(0, n_vars, 2)),
        (np.arange(0), np.arange(n_vars)),
        (np.arange(n_obs), np.arange(0)),
    ]
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "native")
    for with_sums in (True, False):
        native = filter_module._iterate_filter_native(
            source, lambda stats: [stats(*s) for s in selections], chunk_size=64, with_sums=with_sums)
        for selection, (row_sums, row_nnz, col_nnz) in zip(selections, native, strict=True):
            expected = filter_module._compute_filter_stats(source, *selection, 64)
            np.testing.assert_array_equal(row_nnz, expected[1])
            np.testing.assert_array_equal(col_nnz, expected[2])
            if not with_sums:
                assert row_sums is None
            elif np.dtype(values).kind == "i":
                np.testing.assert_array_equal(row_sums, expected[0])
            else:
                np.testing.assert_allclose(row_sums, expected[0], rtol=1e-6 if values == "float32" else 1e-13)
    calls.clear()

    obs_mask, var_mask = assert_same_masks(masks, calls, adata, **ALL_THRESHOLDS)
    assert 0 < obs_mask.sum() < n_obs and 0 < var_mask.sum() < n_vars


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("name", THRESHOLDS)
def test_every_threshold(tmp_path, masks, calls, fmt, name):
    X = matrix("int64")
    adata = ad.read_h5ad(write(tmp_path / "x.h5ad", convert(X, fmt)), backed="r")
    obs_mask, var_mask = assert_same_masks(masks, calls, adata, **THRESHOLDS[name])
    in_memory = an.compute_filter_masks(ad.AnnData(X), **THRESHOLDS[name])
    assert_masks((obs_mask, var_mask), in_memory)
    assert not calls
    if name.startswith("no_cells"):
        assert obs_mask.sum() == 0
    elif name == "none":
        assert obs_mask.all() and var_mask.all()
    else:
        assert not (obs_mask.all() and var_mask.all()) and obs_mask.any() and var_mask.any()


def test_an_infinite_value_of_a_dropped_gene_does_not_matter(tmp_path, masks, calls):
    X = matrix().tolil()
    X[:, 7] = 0.0
    X[5, 7] = np.inf
    for fmt in ("csr", "csc"):
        adata = ad.read_h5ad(write(tmp_path / f"{fmt}.h5ad", as_format(sp.csr_matrix(X), fmt)), backed="r")
        obs_mask, var_mask = assert_same_masks(
            masks, calls, adata, min_cells_per_feat=5, min_feats_per_cell=5, min_umis_per_cell=20)
        assert obs_mask[5] and not var_mask[7]


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_compressed_files(tmp_path, masks, calls, fmt):
    X = as_format(matrix("int64"), fmt)
    adata = ad.read_h5ad(write_anndata(tmp_path / "gzip.h5ad", X, compression="gzip"), backed="r")
    expected = assert_same_masks(masks, calls, adata, **ALL_THRESHOLDS)
    # The native library reads LZF only if it is h5py's own; otherwise the chunked path does.
    adata = ad.read_h5ad(write_anndata(tmp_path / "lzf.h5ad", X, compression="lzf"), backed="r")
    assert_masks(masks("auto", adata, **ALL_THRESHOLDS), expected)


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

VIEWS = {
    "slices": lambda a: a[20:400, 5:250:2],
    "masks": lambda a: a[np.arange(a.n_obs) % 3 != 0, np.arange(a.n_vars) % 4 != 0],
    "indices": lambda a: a[np.arange(10, a.n_obs, 2), np.arange(3, a.n_vars)],
    "view of a view": lambda a: a[10:, np.arange(a.n_vars) % 4 != 0][np.arange(a.n_obs - 10) % 3 != 0, 7:],
}
# Selections that a mask cannot express.
OTHER_VIEWS = {
    "reversed rows": lambda a: a[np.arange(a.n_obs)[::-1], 5:],
    "shuffled columns": lambda a: a[:, np.random.default_rng(0).permutation(a.n_vars)],
    "duplicate rows": lambda a: a[np.repeat(np.arange(a.n_obs), 1 + np.arange(a.n_obs) % 2)],
    "duplicate columns": lambda a: a[:, np.repeat(np.arange(a.n_vars), 1 + np.arange(a.n_vars) % 2)],
}


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("name", [*VIEWS, *OTHER_VIEWS])
def test_views(tmp_path, masks, calls, fmt, name):
    parent = ad.read_h5ad(write(tmp_path / "x.h5ad", as_format(matrix("int64"), fmt)), backed="r")
    if name == "view of a view" and not hasattr(ad, "acc"):
        pytest.skip("AnnData before 0.13 has no views of views of backed objects")
    view = {**VIEWS, **OTHER_VIEWS}[name](parent)
    assert view.is_view and view.isbacked
    thresholds = dict(min_cells_per_feat=0.06, min_feats_per_cell=8, min_umis_per_cell=40, max_umis_per_cell=150)
    obs_mask, var_mask = assert_same_masks(masks, calls, view, native=name in VIEWS, **thresholds)
    assert (obs_mask.size, var_mask.size) == view.shape
    assert 0 < obs_mask.sum() < view.n_obs and 0 < var_mask.sum() < view.n_vars


def test_negative_view_indices_stay_out_of_the_masks(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", "native")
    view = ad.read_h5ad(write(tmp_path / "x.h5ad", matrix("int64")), backed="r")[[-3, -1]]
    assert filter_module._iterate_filter_native(MatrixSource(view), pytest.fail, chunk_size=64, with_sums=True) is None


def test_layers(tmp_path, masks, calls):
    """AnnData holds the layers of a backed object in memory, and an edit there counts."""
    a = ad.AnnData(sp.csr_matrix(SHAPE), layers={"counts": matrix("int64")})
    a.write_h5ad(tmp_path / "x.h5ad")
    adata = ad.read_h5ad(tmp_path / "x.h5ad", backed="r")
    adata.layers["counts"] = sp.csr_matrix(adata.layers["counts"].multiply(np.arange(SHAPE[0])[:, None] % 2))
    expected = an.compute_filter_masks(ad.AnnData(adata.layers["counts"].copy()), **ALL_THRESHOLDS)
    for engine in ("auto", "native", "python"):
        assert_masks(masks(engine, adata, layer_name="counts", **ALL_THRESHOLDS), expected)
        view_masks = masks(engine, adata[:, 5:], layer_name="counts", min_umis_per_cell=80)
        np.testing.assert_array_equal(view_masks[0], np.asarray(adata.layers["counts"][:, 5:].sum(axis=1)).ravel() >= 80)
    assert not calls


# ---------------------------------------------------------------------------
# Where the chunked path is kept
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_duplicate_indices_use_the_chunked_path(tmp_path, masks, calls, fmt):
    X = make_noncanonical(as_format(matrix("int64"), fmt), "duplicates", seed=7)
    adata = ad.read_h5ad(write(tmp_path / "x.h5ad", X), backed="r")
    expected = masks("python", adata, **ALL_THRESHOLDS)
    for engine in ("auto", "native"):
        assert_masks(masks(engine, adata, **ALL_THRESHOLDS), expected)
        assert len(calls) == 1  # the first pass finds them
        calls.clear()
    with backed(tmp_path / "x.h5ad", chunk_size=16) as op:
        assert _core.backed_filter_stats(op, np.ones(SHAPE[0], bool), np.ones(SHAPE[1], bool)) is None


def test_dense_and_in_memory_matrices_use_the_chunked_path(tmp_path, masks, calls):
    X = matrix("int64")
    dense = ad.read_h5ad(write_anndata(tmp_path / "dense.h5ad", X.toarray()), backed="r")
    expected = masks("python", dense, **THRESHOLDS["min_umis"])
    for adata in (dense, ad.AnnData(X), ad.AnnData(X.toarray())):
        for engine in ("auto", "native"):
            assert_masks(masks(engine, adata, **THRESHOLDS["min_umis"]), expected)
    assert not calls


def test_a_matrix_that_cannot_be_opened(tmp_path, monkeypatch, masks, calls):
    adata = ad.read_h5ad(write(tmp_path / "x.h5ad", matrix("int64")), backed="r")
    expected = masks("python", adata, **ALL_THRESHOLDS)

    def no_open(*args, **kwargs):
        raise RuntimeError("cannot open")

    for module, name, replacement, error in (
        (native_h5ad, "native_layout_capability", lambda info, preserve_layout: (False, "HDF5 filter 'x' has no decoder"), NativeCapabilityError),
        (filter_module, "open_backed_operator_for", no_open, RuntimeError),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, replacement)
            assert_masks(masks("auto", adata, **ALL_THRESHOLDS), expected)
            with pytest.raises(error, match="has no decoder|cannot open"):
                masks("native", adata, **ALL_THRESHOLDS)
        assert not calls
    assert_masks(masks("native", adata, **ALL_THRESHOLDS), expected)


# ---------------------------------------------------------------------------
# Bits, reads and handles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_bits_do_not_depend_on_blocks_threads_or_the_store(tmp_path, fmt):
    X = real_matrix(shape=(1500, 900), density=0.12, seed=9)
    X.data *= np.exp(np.random.default_rng(2).normal(0.0, 6.0, X.nnz))
    path = write_sparse(tmp_path / "x.h5ad", as_format(X, fmt))
    rng = np.random.default_rng(3)
    rows, cols = rng.random(1500) < 0.8, rng.random(900) < 0.7

    # From left to right in double.
    expected = np.zeros(1500)
    for r in np.flatnonzero(rows):
        for c, v in zip(X.indices[X.indptr[r]:X.indptr[r + 1]], X.data[X.indptr[r]:X.indptr[r + 1]]):
            if cols[c]:
                expected[r] += v
    part = X[rows][:, cols]
    row_nnz, col_nnz = np.zeros(1500), np.zeros(900)
    row_nnz[rows], col_nnz[cols] = part.getnnz(axis=1), part.getnnz(axis=0)

    for chunk, target in ((1, 0), (13, 0), (200, 0), (10**6, 1 << 30)):
        for threads in (1, 3, 0):
            for budget in (0, KEEP):
                with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads,
                            resident_budget_bytes=budget) as op:
                    for _ in range(2):
                        got = _core.backed_filter_stats(op, rows, cols)
                        for g, e in zip(got, (expected, row_nnz, col_nnz), strict=True):
                            np.testing.assert_array_equal(g, e, err_msg=f"{chunk}, {threads}, {budget}")


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("compression, budget", [(None, None), ("gzip", None), ("gzip", 0)])
def test_one_read_of_the_file_per_pass_or_in_total(tmp_path, monkeypatch, masks, calls, fmt, compression, budget):
    """Only a compressed matrix is kept between the passes, and only if it fits the budget."""
    X = as_format(matrix("int64"), fmt)
    adata = ad.read_h5ad(write(tmp_path / "x.h5ad", X, compression=compression), backed="r")
    resident = compression is not None and budget is None
    if budget is not None:
        monkeypatch.setattr(_resident, "default_resident_budget_bytes", lambda *args: budget)
    for thresholds, with_sums in ((ALL_THRESHOLDS, True), (THRESHOLDS["min_cells"], False)):
        masks("auto", adata, backed_chunk_size=50, **thresholds)
        n_passes = len(calls)
        profile = calls[-1]
        assert n_passes >= 2 and profile["n_blocks"] > 3
        reads = 1 if resident else n_passes
        assert profile["blocks_loaded"] == n_passes * profile["n_blocks"]
        assert profile["blocks_read"] == reads * profile["n_blocks"]
        assert profile["nnz_read"] == reads * X.nnz
        assert profile["value_reads"] == (profile["blocks_read"] if with_sums else 0)
        assert profile["resident_capable"] is resident
        calls.clear()


@pytest.mark.parametrize("engine", ["auto", "native"])
def test_the_operator_is_closed_after_an_exception(tmp_path, monkeypatch, masks, engine):
    adata = ad.read_h5ad(write(tmp_path / "x.h5ad", matrix("int64")), backed="r+")
    native = _core.backed_filter_stats
    seen = []

    def failing(op, *args, **kwargs):
        if seen:
            raise MemoryError("second pass")
        seen.append(op)
        return native(op, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_core, "backed_filter_stats", failing)
        with pytest.raises(MemoryError, match="second pass"):  # not a reason to try the chunked path
            masks(engine, adata, **ALL_THRESHOLDS)
    with pytest.raises(ValueError, match="operator is closed"):
        native(seen[0], np.ones(SHAPE[0], bool), np.ones(SHAPE[1], bool))
    assert adata.file.is_open and adata.file._filemode == "r+"
    assert_masks(masks(engine, adata, **ALL_THRESHOLDS), masks("python", adata, **ALL_THRESHOLDS))


def test_binding_checks_its_masks(tmp_path):
    rows, cols = np.ones(SHAPE[0], bool), np.ones(SHAPE[1], bool)
    with backed(write_sparse(tmp_path / "x.h5ad", matrix())) as op:
        for bad in ((rows[1:], cols), (rows, cols[1:]), (cols, rows)):
            with pytest.raises(ValueError, match="masks have"):
                _core.backed_filter_stats(op, *bad)
        with pytest.raises(ValueError, match="1D"):
            _core.backed_filter_stats(op, rows[:, None], cols)
        with pytest.raises(TypeError):
            _core.backed_filter_stats(op, np.flatnonzero(rows), cols)
