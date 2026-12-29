"""The lazy transform of the backed operators is the exact ``log1p`` (P8.1).

A lazy-transform operator returns ``log1p(row_scale * x) * log_scale`` in
double. Its products, row statistics and column takes are compared with the
in-memory float64 matrix, and with a persisted float64 ``normalize_anndata``
written by either backed I/O engine.

The comparisons with numpy use ``rtol=1e-12``, not equality: numpy's ``log1p``
and the C library's can differ in the last bit. The native engine calls the
operators' own function, so its persisted values are compared bit for bit.
"""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
import actionet._core as _core
from actionet.io.operator import open_backed_operator_for

RTOL = 1e-12
N_OBS, N_VARS = 300, 120
FORMATS = ("csr", "csc", "dense")
# (row scale or None, log scale): natural log, log2 with row scaling, log10.
TRANSFORMS = {
    "log1p": (False, 1.0),
    "scale+log2": (True, 1.0 / np.log(2.0)),
    "scale+log10": (True, 1.0 / np.log(10.0)),
}


def _counts(seed: int = 5) -> np.ndarray:
    """Count-like matrix with empty rows and columns, small and large values."""
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.6, size=(N_OBS, N_VARS)).astype(np.float64)
    X[rng.random(X.shape) < 0.05] *= 1e4     # large counts
    X[rng.random(X.shape) < 0.05] *= 1e-7    # tiny values, where log1p(x) ~ x
    X[7, :] = 0.0
    X[:, 11] = 0.0
    return X


def _stored(X: np.ndarray, fmt: str):
    if fmt == "csr":
        return sp.csr_matrix(X)
    if fmt == "csc":
        return sp.csc_matrix(X)
    return X


def _write(path, X, fmt: str) -> str:
    obs = pd.DataFrame(index=[f"c{i}" for i in range(X.shape[0])])
    var = pd.DataFrame(index=[f"g{i}" for i in range(X.shape[1])])
    ad.AnnData(X=_stored(X, fmt), obs=obs, var=var).write_h5ad(path)
    return str(path)


def _row_scale(seed: int = 9) -> np.ndarray:
    return 0.25 + 4.0 * np.random.default_rng(seed).random(N_OBS)


def _reference(X: np.ndarray, scale, log_scale: float) -> np.ndarray:
    scaled = X if scale is None else X * scale[:, None]
    return np.log1p(scaled) * log_scale


def _operator(path: str, scale, log_scale: float, *, chunk_size: int = 64, n_threads: int = 1):
    kwargs = {}
    if scale is not None:
        kwargs["row_scale_factors"] = scale
    return _core.create_backed_operator(
        file_path=path, group_path="/X", chunk_size=chunk_size, n_threads=n_threads,
        apply_log1p=True, log_scale=float(log_scale), **kwargs,
    )


def _blocks():
    # Non-negative blocks: the sums have no cancellation, so a relative tolerance applies.
    rng = np.random.default_rng(3)
    return np.asfortranarray(rng.random((N_VARS, 5))), np.asfortranarray(rng.random((N_OBS, 5)))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("lazy_exact")
    X = _counts()
    return X, {fmt: _write(root / f"{fmt}.h5ad", X, fmt) for fmt in FORMATS}


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("transform", list(TRANSFORMS))
def test_products_match_float64_reference(files, fmt, transform):
    X, paths = files
    with_scale, log_scale = TRANSFORMS[transform]
    scale = _row_scale() if with_scale else None
    ref = _reference(X, scale, log_scale)
    forward, transpose = _blocks()

    op = _operator(paths[fmt], scale, log_scale)
    try:
        np.testing.assert_allclose(_core.operator_product(op, forward, "forward"), ref @ forward, rtol=RTOL)
        np.testing.assert_allclose(_core.operator_product(op, transpose, "transpose"), ref.T @ transpose, rtol=RTOL)
    finally:
        _core.close_backed_operator(op)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("transform", list(TRANSFORMS))
def test_row_stats_match_float64_reference(files, fmt, transform):
    X, paths = files
    with_scale, log_scale = TRANSFORMS[transform]
    scale = _row_scale() if with_scale else None
    ref = _reference(X, scale, log_scale)

    op = _operator(paths[fmt], scale, log_scale)
    try:
        row_sum, row_sum_sq, nnz = _core.backed_row_stats(op)
    finally:
        _core.close_backed_operator(op)

    np.testing.assert_allclose(row_sum, ref.sum(axis=1), rtol=RTOL)
    np.testing.assert_allclose(row_sum_sq, (ref * ref).sum(axis=1), rtol=RTOL)
    # Stored entries for sparse files, nonzero entries for dense ones: the same rows here.
    np.testing.assert_array_equal(nnz, np.count_nonzero(X, axis=1))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("transform", list(TRANSFORMS))
@pytest.mark.parametrize("prefer_sparse", [False, True], ids=["dense_out", "sparse_out"])
def test_column_takes_match_float64_reference(files, fmt, transform, prefer_sparse):
    X, paths = files
    with_scale, log_scale = TRANSFORMS[transform]
    scale = _row_scale() if with_scale else None
    ref = _reference(X, scale, log_scale)
    cols = np.array([5, 0, N_VARS - 1, 5, 11, 64], dtype=np.int64)   # a duplicate and an empty column
    rows = np.array([N_OBS - 1, 0, 7, 150, 0], dtype=np.int64)       # a duplicate and an empty row

    op = _operator(paths[fmt], scale, log_scale)
    try:
        full = _core.backed_take_columns(op, cols, prefer_sparse=prefer_sparse)
        part = _core.backed_take_columns(op, cols, row_indices=rows, prefer_sparse=prefer_sparse)
    finally:
        _core.close_backed_operator(op)
    if prefer_sparse:
        assert sp.issparse(full) and sp.issparse(part)
        full, part = full.toarray(), part.toarray()

    np.testing.assert_allclose(full, ref[:, cols], rtol=RTOL)
    np.testing.assert_allclose(part, ref[np.ix_(rows, cols)], rtol=RTOL)
    # Relative tolerance only: a zero of the matrix must come back as exactly zero.
    assert not np.any(full[X[:, cols] == 0.0])


def test_values_are_exact_for_tiny_and_large_counts(tmp_path):
    """Where the former float approximation was worst: ``x`` near 0 and beyond float32 integers."""
    values = np.array([1e-12, 1e-7, 1e-3, 0.5, 1.0, 3.0, 1e4, 2.0**24 + 1.0, 1e9, 1e15])
    X = np.tile(values, (4, 1))
    for fmt in FORMATS:
        path = _write(tmp_path / f"values_{fmt}.h5ad", X, fmt)
        op = _operator(path, None, 1.0)
        try:
            out = _core.backed_take_columns(op, np.arange(values.size, dtype=np.int64))
        finally:
            _core.close_backed_operator(op)
        np.testing.assert_allclose(out, np.log1p(X), rtol=RTOL, atol=0.0)


def test_dense_zeros_stay_exactly_zero(files):
    X, paths = files
    scale = _row_scale()
    for log_scale in (1.0, 1.0 / np.log(2.0)):
        op = _operator(paths["dense"], scale, log_scale)
        try:
            out = _core.backed_take_columns(op, np.arange(N_VARS, dtype=np.int64))
            _, _, nnz = _core.backed_row_stats(op)
        finally:
            _core.close_backed_operator(op)
        zeros = X == 0.0
        assert zeros.sum() > 1000
        assert np.array_equal(out[zeros], np.zeros(int(zeros.sum())))
        assert np.all(out[~zeros] > 0.0)
        # rowStats counts nonzero entries: a transformed zero must not count.
        np.testing.assert_array_equal(nnz, np.count_nonzero(X, axis=1))


@pytest.mark.parametrize("fmt", FORMATS)
def test_values_do_not_depend_on_chunks(files, fmt):
    X, paths = files
    scale = _row_scale()
    log_scale = 1.0 / np.log(2.0)
    cols = np.arange(0, N_VARS, 3, dtype=np.int64)

    def results(chunk_size):
        op = _operator(paths[fmt], scale, log_scale, chunk_size=chunk_size, n_threads=2)
        try:
            return (_core.backed_take_columns(op, cols), *_core.backed_row_stats(op))
        finally:
            _core.close_backed_operator(op)

    base = results(N_OBS)
    for chunk_size in (1, 17):
        for got, want in zip(results(chunk_size), base):
            np.testing.assert_array_equal(got, want)


# The transform runs on the thread team only for chunks of 2^20 values or more
# (lazy_transform.hpp), so the thread test needs a matrix of that size in one chunk.
TEAM_OBS, TEAM_VARS = 2400, 900
TEAM_MIN_VALUES = 1 << 20


def _team_counts() -> np.ndarray:
    """Half-dense counts with runs of empty rows, so blocks of values start inside, at and between rows."""
    rng = np.random.default_rng(17)
    X = rng.poisson(0.7, size=(TEAM_OBS, TEAM_VARS)).astype(np.float64)
    X[:3, :] = 0.0                 # the first rows are empty
    X[-2:, :] = 0.0                # and the last ones
    X[700:760, :] = 0.0            # a run of empty rows
    X[1200:1210, :] = 3.0          # full rows
    X[:, 5] = 0.0
    return X


@pytest.fixture(scope="module")
def team_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("lazy_exact_team")
    X = _team_counts()
    assert np.count_nonzero(X) >= TEAM_MIN_VALUES
    return X, {fmt: _write(root / f"{fmt}.h5ad", X, fmt) for fmt in FORMATS}


@pytest.mark.parametrize("fmt", FORMATS)
def test_results_do_not_depend_on_threads(team_files, fmt):
    """Each value is transformed on its own, whatever thread and block it falls into."""
    X, paths = team_files
    scale = 0.25 + 4.0 * np.random.default_rng(9).random(TEAM_OBS)
    log_scale = 1.0 / np.log(2.0)
    rng = np.random.default_rng(3)
    forward = np.asfortranarray(rng.random((TEAM_VARS, 3)))
    transpose = np.asfortranarray(rng.random((TEAM_OBS, 3)))
    cols = np.arange(TEAM_VARS, dtype=np.int64)

    def results(n_threads):
        # One chunk (or slab) holds the whole matrix.
        op = _core.create_backed_operator(
            file_path=paths[fmt], group_path="/X", chunk_size=TEAM_OBS * TEAM_VARS, n_threads=n_threads,
            io_target_chunk_bytes=64 * TEAM_OBS * TEAM_VARS,
            row_scale_factors=scale, apply_log1p=True, log_scale=log_scale,
        )
        try:
            return (
                _core.backed_take_columns(op, cols),
                *_core.backed_row_stats(op),
                _core.operator_product(op, forward, "forward"),
                _core.operator_product(op, transpose, "transpose"),
            )
        finally:
            _core.close_backed_operator(op)

    serial = results(1)
    np.testing.assert_allclose(serial[0], _reference(X, scale, log_scale), rtol=RTOL)
    np.testing.assert_array_equal(serial[3], np.count_nonzero(X, axis=1))
    for n_threads in (2, 5, 16):
        for got, want in zip(results(n_threads), serial):
            np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------------------
# Lazy against persisted, through the public API, with both I/O engines.
# ---------------------------------------------------------------------------

def _lazy_and_persisted(tmp_path, monkeypatch, fmt, engine, log_base):
    """Matrix of a lazy-transform operator, and of ``normalize_anndata`` written as float64."""
    monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
    X = _counts()
    cols = np.arange(N_VARS, dtype=np.int64)

    lazy_path = _write(tmp_path / f"lazy_{fmt}.h5ad", X, fmt)
    backed = ad.read_h5ad(lazy_path, backed="r")
    try:
        transform = an.create_lazy_transform(backed, target_sum=1e4, log_base=log_base)
        with open_backed_operator_for(
            backed, layer=None, context="test_lazy_exact", chunk_size=64, lazy_transform=transform,
        ) as op:
            lazy = _core.backed_take_columns(op, cols)
            lazy_stats = _core.backed_row_stats(op)
    finally:
        backed.file.close()

    persisted_path = _write(tmp_path / f"persisted_{fmt}.h5ad", X, fmt)
    backed = ad.read_h5ad(persisted_path, backed="r+")
    try:
        an.normalize_anndata(backed, target_sum=1e4, log_base=log_base, dtype_out="float64", inplace=True)
    finally:
        backed.file.close()
    op = _core.create_backed_operator(file_path=persisted_path, group_path="/X", chunk_size=64)
    try:
        persisted = _core.backed_take_columns(op, cols)
        persisted_stats = _core.backed_row_stats(op)
    finally:
        _core.close_backed_operator(op)
    return X, lazy, lazy_stats, persisted, persisted_stats


@pytest.mark.parametrize("engine", ["native", "python"])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("log_base", [None, 2.0], ids=["ln", "log2"])
def test_lazy_equals_persisted_float64_normalize(tmp_path, monkeypatch, fmt, engine, log_base):
    X, lazy, lazy_stats, persisted, persisted_stats = _lazy_and_persisted(
        tmp_path, monkeypatch, fmt, engine, log_base)

    row_sums = X.sum(axis=1)
    scale = np.divide(1e4, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    ref = _reference(X, scale, 1.0 if log_base is None else 1.0 / np.log(log_base))

    np.testing.assert_allclose(lazy, ref, rtol=RTOL)
    np.testing.assert_allclose(persisted, ref, rtol=RTOL)
    np.testing.assert_allclose(lazy, persisted, rtol=RTOL)
    for got, want in zip(lazy_stats[:2], persisted_stats[:2]):
        np.testing.assert_allclose(got, want, rtol=RTOL)
    if engine == "native":
        # The native engine and the operators call one function (decision 2).
        np.testing.assert_array_equal(lazy, persisted)


def test_native_transform_keeps_log_of_other_pseudocounts(tmp_path, monkeypatch):
    """Only pseudocount 1 is a log1p; others stay ``log(x + pseudocount)`` in both engines."""
    X = _counts()
    row_sums = X.sum(axis=1)
    scale = np.divide(1e4, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    expected = np.log(X * scale[:, None] + 0.5)
    for engine in ("native", "python"):
        monkeypatch.setenv("ACTIONET_BACKED_IO_ENGINE", engine)
        path = _write(tmp_path / f"pseudo_{engine}.h5ad", X, "dense")
        backed = ad.read_h5ad(path, backed="r+")
        try:
            an.normalize_anndata(backed, target_sum=1e4, pseudocount=0.5, dtype_out="float64", inplace=True)
        finally:
            backed.file.close()
        with h5py.File(path, "r") as f:
            np.testing.assert_allclose(f["X"][...], expected, rtol=RTOL)
