"""Backed sparse operators on decoded blocks (core-cleanup P8, slice C).

The operator reads a matrix in blocks, decodes each block in one pass and runs
the shared sparse kernels on it. These tests are the permanent form of the
slice's gate:

- products (``matmat``, ``rmatmat``, ``rmatmat_indicator``) are bitwise equal to
  the in-memory kernels on the same matrix, for every block size and thread
  count, also for blocks large enough to run on the thread team;
- row statistics and column takes do not depend on the block size or the
  thread count;
- every stored index and value type gives the results of the float64/int32
  file;
- files with invalid indices raise, as before;
- files that are not canonical (unsorted or duplicate indices) give the
  results of the canonical matrix, with duplicates summed before the lazy
  transform;
- passes that need only the pattern do not read ``data``.
"""

from __future__ import annotations

import contextlib

import h5py
import numpy as np
import pytest
import scipy.sparse as sp

import actionet._core as _core

WIDTHS = (1, 8, 40)
# (chunk_size, io_target_chunk_bytes): one slice per block, a few slices, blocks of
# about 150,000 entries (above the kernels' threshold of 32,768, so they run on the
# team), and the whole file in one block of about 300,000 entries (above the decode's
# threshold of 262,144 for index checks alone).
BLOCKINGS = ((1, 0), (7, 0), (1500, 1 << 30), (10**6, 1 << 30))
# One thread, several, and all the runtime offers.
THREADS = (1, 3, 0)
SHAPE = (3000, 1200)
DENSITY = 0.09


def write_sparse(path, X, *, indices=None, data=None, indptr=None):
    """Write ``X`` (CSR or CSC, taken as it is) as the ``/X`` of an h5ad file, with the given dtypes.

    ``indptr`` gets the dtype of the indices when that has 32 bits or more, else int64.
    """
    fmt = "csr" if sp.isspmatrix_csr(X) else "csc"
    index_dtype = np.dtype(indices or X.indices.dtype)
    indptr_dtype = index_dtype if index_dtype.itemsize >= 4 else np.dtype(np.int64)
    with h5py.File(path, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = f"{fmt}_matrix"
        g.attrs["encoding-version"] = "0.1.0"
        g.attrs["shape"] = np.asarray(X.shape, dtype=np.int64)
        g.create_dataset("data", data=X.data.astype(data or X.data.dtype))
        g.create_dataset("indices", data=X.indices.astype(index_dtype))
        g.create_dataset("indptr", data=(X.indptr if indptr is None else indptr).astype(indptr_dtype))
    return str(path)


@contextlib.contextmanager
def backed(path, **kwargs):
    op = _core.create_backed_operator(file_path=str(path), group_path="/X", **kwargs)
    try:
        yield op
    finally:
        _core.close_backed_operator(op)


def as_format(X, fmt):
    return sp.csr_matrix(X) if fmt == "csr" else sp.csc_matrix(X)


def count_matrix(shape=SHAPE, density=DENSITY, seed=0):
    """Canonical CSR of small positive integers, with some empty rows and columns."""
    rng = np.random.default_rng(seed)
    X = sp.random(*shape, density=density, random_state=rng, format="csr", dtype=np.float64)
    X.data = np.ceil(X.data * 9.0)
    X = sp.csr_matrix(X.multiply(rng.random((shape[0], 1)) > 0.03))
    X = sp.csr_matrix(X.multiply(rng.random((1, shape[1])) > 0.03))
    X.eliminate_zeros()
    X.sort_indices()
    return X


def real_matrix(**kwargs):
    X = count_matrix(**kwargs)
    X.data = X.data + np.random.default_rng(1).random(X.nnz)
    return X


def lazy_transforms(n_obs):
    scale = 0.5 + np.random.default_rng(11).random(n_obs)
    return {
        "raw": {},
        "scaled": {"row_scale_factors": scale},
        "lognorm": {"row_scale_factors": scale, "apply_log1p": True, "log_scale": 1.0 / np.log(2.0)},
    }


def transformed(X, targs):
    """The matrix a lazy transform stands for, in float64, in the format of ``X``."""
    if not targs:
        return X.astype(np.float64)
    coo = X.tocoo()
    values = coo.data.astype(np.float64) * np.asarray(targs["row_scale_factors"])[coo.row]
    if targs.get("apply_log1p"):
        values = np.log1p(values) * targs["log_scale"]
    out = sp.coo_matrix((values, (coo.row, coo.col)), shape=X.shape)
    return as_format(out, "csr" if sp.isspmatrix_csr(X) else "csc")


def inputs(shape, seed=7):
    n_obs, n_var = shape
    rng = np.random.default_rng(seed)
    return {
        "fwd": {q: np.asfortranarray(rng.standard_normal((n_var, q))) for q in WIDTHS},
        "tr": {q: np.asfortranarray(rng.standard_normal((n_obs, q))) for q in WIDTHS},
        "labels": np.stack([rng.integers(-1, 5, n_obs), rng.integers(0, 3, n_obs)], axis=1).astype(np.int64),
        "levels": [5, 3],
        "cols": np.array([5, 0, n_var - 1, 5, 17, 3], dtype=np.int64),
        "cols_many": rng.choice(n_var, size=min(150, n_var), replace=False).astype(np.int64),
        "rows": rng.choice(n_obs, size=n_obs // 3, replace=True).astype(np.int64),
        # More than 4,096 selected rows: the dense take of a CSR file then scans every block.
        "rows_many": rng.choice(n_obs, size=4500, replace=True).astype(np.int64),
        "spec_labels": (rng.integers(0, 4, n_obs) + 1).astype(np.int32),
        "H": rng.random((n_obs, 4)),
    }


def all_results(op, inp, widths=WIDTHS):
    """Every product, the row statistics and the takes of an operator, by name."""
    out = {}
    for q in widths:
        out[f"forward_{q}"] = _core.operator_product(op, inp["fwd"][q], "forward")
        out[f"transpose_{q}"] = _core.operator_product(op, inp["tr"][q], "transpose")
    out["indicator"] = _core.design_product(op, labels=inp["labels"], n_levels=inp["levels"])
    out["row_sum"], out["row_sum_sq"], out["row_nnz"] = _core.backed_row_stats(op)
    out["take_dense"] = _core.backed_take_columns(op, inp["cols"])
    out["take_dense_rows"] = _core.backed_take_columns(op, inp["cols_many"], row_indices=inp["rows"])
    out["take_dense_rows_many"] = _core.backed_take_columns(op, inp["cols"], row_indices=inp["rows_many"])
    take = _core.backed_take_columns(op, inp["cols_many"], prefer_sparse=True)
    out["take_sparse"] = take.toarray()
    take = _core.backed_take_columns(op, inp["cols"], row_indices=inp["rows"], prefer_sparse=True)
    out["take_sparse_rows"] = take.toarray()
    return out


def assert_same(got, expected, context):
    assert got.keys() == expected.keys()
    for name in expected:
        assert np.array_equal(got[name], expected[name]), f"{context}: {name} differs"


def reference_results(M, inp, widths=WIDTHS):
    """``all_results`` of the in-memory matrix ``M``: products through the kernels, the rest through numpy."""
    out = {}
    for q in widths:
        out[f"forward_{q}"] = _core.operator_product(M, inp["fwd"][q], "forward")
        out[f"transpose_{q}"] = _core.operator_product(M, inp["tr"][q], "transpose")
    out["indicator"] = _core.design_product(M, labels=inp["labels"], n_levels=inp["levels"])
    csr = sp.csr_matrix(M)
    out["row_sum"] = np.asarray(csr.sum(axis=1)).ravel()
    out["row_sum_sq"] = np.asarray(csr.multiply(csr).sum(axis=1)).ravel()
    out["row_nnz"] = np.diff(csr.indptr).astype(np.float64)
    out["take_dense"] = csr[:, inp["cols"]].toarray()
    out["take_dense_rows"] = csr[inp["rows"]][:, inp["cols_many"]].toarray()
    out["take_dense_rows_many"] = csr[inp["rows_many"]][:, inp["cols"]].toarray()
    out["take_sparse"] = csr[:, inp["cols_many"]].toarray()
    out["take_sparse_rows"] = csr[inp["rows"]][:, inp["cols"]].toarray()
    return out


PRODUCTS = tuple(f"{kind}_{q}" for q in WIDTHS for kind in ("forward", "transpose")) + ("indicator",)


# ---------------------------------------------------------------------------
# The gate: every block size and thread count gives the bits of the in-memory kernels
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gate_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("block_gate")
    X = real_matrix()
    return {fmt: (write_sparse(root / f"{fmt}.h5ad", as_format(X, fmt)), as_format(X, fmt)) for fmt in ("csr", "csc")}


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_products_equal_the_in_memory_kernels_for_every_blocking(gate_files, fmt):
    path, M = gate_files[fmt]
    assert M.nnz > 262_144  # the block of the whole file is decoded on the team
    inp = inputs(M.shape)
    expected = reference_results(M, inp)
    first = None
    for chunk, target in BLOCKINGS:
        for threads in THREADS:
            context = f"{fmt}, chunk_size={chunk}, target_bytes={target}, n_threads={threads}"
            with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads) as op:
                got = all_results(op, inp)
                n_blocks = _core.backed_block_profile(op)["n_blocks"]
            if chunk == 1:
                assert n_blocks == M.shape[0 if fmt == "csr" else 1]
            if chunk == 10**6:
                assert n_blocks == 1
            # Products: the bits of the in-memory kernels.
            for name in PRODUCTS:
                assert np.array_equal(got[name], expected[name]), f"{context}: {name} differs from the kernel"
            # Takes of an untransformed matrix are the stored values; counts are exact.
            for name in ("take_dense", "take_dense_rows", "take_dense_rows_many", "take_sparse", "take_sparse_rows",
                         "row_nnz"):
                assert np.array_equal(got[name], expected[name]), f"{context}: {name}"
            np.testing.assert_allclose(got["row_sum"], expected["row_sum"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(got["row_sum_sq"], expected["row_sum_sq"], rtol=1e-12, atol=1e-12)
            # Everything: the bits of the first blocking.
            if first is None:
                first = got
            assert_same(got, first, context)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("tname", ["scaled", "lognorm"])
def test_transformed_results_do_not_depend_on_the_blocking(gate_files, fmt, tname):
    path, M = gate_files[fmt]
    inp = inputs(M.shape)
    targs = lazy_transforms(M.shape[0])[tname]
    expected = reference_results(transformed(M, targs), inp)
    first = None
    for chunk, target in BLOCKINGS:
        for threads in THREADS:
            context = f"{fmt}, {tname}, chunk_size={chunk}, target_bytes={target}, n_threads={threads}"
            with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads, **targs) as op:
                got = all_results(op, inp)
            if first is None:
                first = got
                for name in expected:
                    if tname == "scaled" and name in PRODUCTS:
                        # Row scaling is one multiplication per value: the same doubles as in numpy.
                        assert np.array_equal(got[name], expected[name]), f"{context}: {name}"
                    else:
                        scale = max(1.0, np.abs(expected[name]).max())
                        np.testing.assert_allclose(got[name], expected[name], rtol=1e-12, atol=1e-12 * scale,
                                                   err_msg=f"{context}: {name}")
            assert_same(got, first, context)


def test_a_matrix_of_one_block_is_read_once(gate_files):
    path, M = gate_files["csr"]
    inp = inputs(M.shape)
    with backed(path, chunk_size=10**6, io_target_chunk_bytes=1 << 30, n_threads=2) as op:
        sections = _core.hdf5_guard_counters()["guarded_sections"]
        for q in (1, 8):
            _core.operator_product(op, inp["fwd"][q], "forward")
            _core.operator_product(op, inp["tr"][q], "transpose")
        _core.design_product(op, labels=inp["labels"], n_levels=inp["levels"])
        _core.backed_row_stats(op)
        _core.backed_take_columns(op, inp["cols_many"], prefer_sparse=True)
        _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], 2)
        profile = _core.backed_block_profile(op)
        sections = _core.hdf5_guard_counters()["guarded_sections"] - sections
    assert profile["n_blocks"] == 1
    assert profile["blocks_loaded"] == 8
    # One read, in one guarded HDF5 section, of 12 bytes per nonzero (float64 and int32).
    assert profile["blocks_read"] == 1 and profile["value_reads"] == 1 and sections == 1
    assert profile["nnz_read"] == M.nnz and profile["bytes_read"] == 12 * M.nnz


# ---------------------------------------------------------------------------
# Stored dtypes
# ---------------------------------------------------------------------------

INDEX_DTYPES = ("int32", "int64", "uint32", "uint64", "int16", "uint16")
VALUE_DTYPES = ("float64", "float32", "int32", "int64", "uint8", "int16", "uint64", "float16")


@pytest.fixture(scope="module")
def dtype_reference(tmp_path_factory):
    """Results of the float64/int32 files of a count matrix, per format and transform."""
    root = tmp_path_factory.mktemp("block_dtypes")
    X = count_matrix(shape=(700, 450), density=0.06, seed=3)
    inp = inputs(X.shape)
    reference = {}
    for fmt in ("csr", "csc"):
        path = write_sparse(root / f"ref_{fmt}.h5ad", as_format(X, fmt))
        for tname, targs in lazy_transforms(X.shape[0]).items():
            with backed(path, chunk_size=64, n_threads=2, **targs) as op:
                reference[fmt, tname] = all_results(op, inp, widths=(1, 8))
    return root, X, inp, reference


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_index_dtypes_give_the_same_results(dtype_reference, fmt, index_dtype):
    root, X, inp, reference = dtype_reference
    path = write_sparse(root / f"{fmt}_{index_dtype}.h5ad", as_format(X, fmt), indices=index_dtype)
    with h5py.File(path, "r") as f:
        assert f["X/indices"].dtype == np.dtype(index_dtype)
    for tname, targs in lazy_transforms(X.shape[0]).items():
        for chunk, threads in ((64, 2), (10**6, 1)):
            with backed(path, chunk_size=chunk, n_threads=threads, **targs) as op:
                assert_same(all_results(op, inp, widths=(1, 8)), reference[fmt, tname],
                            f"{fmt}, indices {index_dtype}, {tname}, chunk_size={chunk}")


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("value_dtype", VALUE_DTYPES)
def test_value_dtypes_give_the_same_results(dtype_reference, fmt, value_dtype):
    root, X, inp, reference = dtype_reference
    path = write_sparse(root / f"{fmt}_{value_dtype}.h5ad", as_format(X, fmt), data=value_dtype)
    with h5py.File(path, "r") as f:
        assert f["X/data"].dtype == np.dtype(value_dtype)
    for tname, targs in lazy_transforms(X.shape[0]).items():
        for chunk, threads in ((64, 2), (10**6, 1)):
            with backed(path, chunk_size=chunk, n_threads=threads, **targs) as op:
                assert_same(all_results(op, inp, widths=(1, 8)), reference[fmt, tname],
                            f"{fmt}, values {value_dtype}, {tname}, chunk_size={chunk}")


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_float32_values_are_widened_exactly(tmp_path, fmt):
    """A float32 file gives the results of the float64 file of the same (rounded) values."""
    X = real_matrix(shape=(700, 450), density=0.06, seed=4)
    rounded = X.copy()
    rounded.data = rounded.data.astype(np.float32).astype(np.float64)
    assert not np.array_equal(rounded.data, X.data)
    inp = inputs(X.shape)
    as32 = write_sparse(tmp_path / "f32.h5ad", as_format(X, fmt), data="float32")
    as64 = write_sparse(tmp_path / "f64.h5ad", as_format(rounded, fmt))
    memory = reference_results(as_format(rounded, fmt), inp)
    for tname, targs in lazy_transforms(X.shape[0]).items():
        with backed(as64, chunk_size=64, n_threads=2, **targs) as op:
            expected = all_results(op, inp)
        for chunk, threads in ((1, 1), (64, 2), (10**6, 0)):
            with backed(as32, chunk_size=chunk, n_threads=threads, **targs) as op:
                got = all_results(op, inp)
            assert_same(got, expected, f"{fmt}, float32, {tname}, chunk_size={chunk}")
            if tname == "raw":
                for name in PRODUCTS:
                    assert np.array_equal(got[name], memory[name]), f"{fmt}, float32: {name} differs from the kernel"


# ---------------------------------------------------------------------------
# Invalid files
# ---------------------------------------------------------------------------


def corrupt_files(root, fmt, index_dtype):
    X = as_format(count_matrix(shape=(120, 80), density=0.15, seed=5), fmt)
    n_minor = X.shape[1 if fmt == "csr" else 0]
    middle = X.nnz // 2
    negative = X.copy()
    negative.indices = negative.indices.astype(np.int64)
    negative.indices[middle] = -1
    large = X.copy()
    large.indices = large.indices.astype(np.int64)
    large.indices[middle] = n_minor
    return (
        X,
        write_sparse(root / f"negative_{fmt}.h5ad", negative, indices=index_dtype),
        write_sparse(root / f"large_{fmt}.h5ad", large, indices=index_dtype),
    )


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("chunk", [1, 16, 10**6])
def test_invalid_indices_raise(tmp_path, fmt, index_dtype, chunk):
    X, negative, large = corrupt_files(tmp_path, fmt, index_dtype)
    inp = inputs(X.shape)
    cases = ((negative, "Sparse indices contain a negative value"), (large, "Sparse index exceeds minor-axis bounds"))
    for path, message in cases:
        for threads in (1, 3):
            with backed(path, chunk_size=chunk, n_threads=threads) as op:
                calls = {
                    "matmat": lambda: _core.operator_product(op, inp["fwd"][8], "forward"),
                    "rmatmat": lambda: _core.operator_product(op, inp["tr"][1], "transpose"),
                    "indicator": lambda: _core.design_product(op, labels=inp["labels"], n_levels=inp["levels"]),
                    "rowStats": lambda: _core.backed_row_stats(op),
                    "specificity": lambda: _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], 1),
                    "svd": lambda: _core.run_svd(op, k=3, seed=0, algorithm=1, verbose=False),
                    "sparse take": lambda: _core.backed_take_columns(
                        op, np.arange(X.shape[1], dtype=np.int64), prefer_sparse=True),
                }
                for name, call in calls.items():
                    with pytest.raises(RuntimeError, match=message):
                        call()
                # The dense take of a CSR file scans the indices itself and has its own message.
                take_message = "Sparse column index is negative or exceeds matrix shape" if fmt == "csr" else message
                with pytest.raises(RuntimeError, match=take_message):
                    _core.backed_take_columns(op, np.arange(X.shape[1], dtype=np.int64))
                # The operator is still usable: the same error again, not a stale block.
                with pytest.raises(RuntimeError, match=message):
                    _core.backed_row_stats(op)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_unsigned_index_out_of_range_raises(tmp_path, fmt):
    X = as_format(count_matrix(shape=(120, 80), density=0.15, seed=5), fmt)
    bad = X.copy()
    bad.indices = bad.indices.astype(np.int64)
    bad.indices[3] = 4_000_000_000
    path = write_sparse(tmp_path / "bad.h5ad", bad, indices="uint32")
    with backed(path, chunk_size=16, n_threads=2) as op:
        with pytest.raises(RuntimeError, match="Sparse index exceeds minor-axis bounds"):
            _core.backed_row_stats(op)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_decreasing_indptr_is_rejected_at_open(tmp_path, fmt):
    X = as_format(count_matrix(shape=(120, 80), density=0.15, seed=5), fmt)
    indptr = X.indptr.astype(np.int64)
    indptr[10], indptr[11] = indptr[11] + 3, indptr[10]  # a pointer above its successor
    assert indptr[10] > indptr[11]
    path = write_sparse(tmp_path / "bad_indptr.h5ad", X, indptr=indptr)
    with pytest.raises(RuntimeError, match="H5AD sparse indptr is not monotonic"):
        _core.create_backed_operator(file_path=path, group_path="/X")


# ---------------------------------------------------------------------------
# Files that are not canonical
# ---------------------------------------------------------------------------


def make_noncanonical(X, kind, seed=0):
    """``X`` (canonical CSR or CSC) with entries split in parts and/or its slices shuffled.

    Returns a matrix of the same format whose arrays are used as they are. With
    integer values the parts are integers, so their sum is exact in any order.
    """
    rng = np.random.default_rng(seed)
    indptr = [0]
    indices, data = [], []
    for o in range(X.indptr.size - 1):
        idx = X.indices[X.indptr[o]:X.indptr[o + 1]].astype(np.int64)
        val = X.data[X.indptr[o]:X.indptr[o + 1]].astype(np.float64)
        if kind in ("duplicates", "both") and idx.size:
            # Four entries in ten become three: the rest, half of the value, and 1 or an explicit 0.
            split = rng.random(idx.size) < 0.4
            half = np.floor(val[split] / 2.0)
            third = np.where(val[split] > 4.0, 1.0, 0.0)
            rest = val.copy()
            rest[split] -= half + third
            idx = np.concatenate([idx, idx[split], idx[split]])
            val = np.concatenate([rest, half, third])
            order = np.argsort(idx, kind="stable")  # sorted: the parts of an entry follow each other
            idx, val = idx[order], val[order]
        if kind in ("unsorted", "both") and idx.size > 1 and o % 5 != 4:  # every fifth slice stays as it is
            order = rng.permutation(idx.size)
            idx, val = idx[order], val[order]
        indices.append(idx)
        data.append(val)
        indptr.append(indptr[-1] + idx.size)
    ctor = sp.csr_matrix if sp.isspmatrix_csr(X) else sp.csc_matrix
    # From the three arrays: scipy neither sorts them nor sums duplicates.
    return ctor((np.concatenate(data), np.concatenate(indices), np.asarray(indptr, dtype=np.int64)), shape=X.shape)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("kind", ["unsorted", "duplicates", "both"])
@pytest.mark.parametrize("tname", ["raw", "scaled", "lognorm"])
def test_noncanonical_files_give_the_results_of_the_canonical_matrix(tmp_path, fmt, kind, tname):
    X = as_format(count_matrix(shape=(500, 320), density=0.08, seed=6), fmt)
    messy = make_noncanonical(X, kind, seed=8)
    assert not messy.has_canonical_format
    canonical = messy.copy()
    canonical.sum_duplicates()
    # The fixture is X in disguise, except for explicit zeros left by a split.
    assert abs(canonical - X).max() == 0
    if kind != "unsorted":
        assert messy.nnz > canonical.nnz

    inp = inputs(X.shape)
    targs = lazy_transforms(X.shape[0])[tname]
    # The in-memory path: the transform of the canonical matrix (duplicates summed first).
    expected = reference_results(transformed(canonical, targs), inp)
    path = write_sparse(tmp_path / "messy.h5ad", messy, indices="int32")
    n_outer = X.shape[0 if fmt == "csr" else 1]
    for chunk, target, threads in ((1, 0, 1), (37, 0, 3), (10**6, 1 << 30, 0)):
        context = f"{fmt}, {kind}, {tname}, chunk_size={chunk}, n_threads={threads}"
        with backed(path, chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads, **targs) as op:
            got = all_results(op, inp)
            profile = _core.backed_block_profile(op)
            spec = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], max(threads, 1))
            arch = _core.archetype_feature_specificity_backed_operator(op, inp["H"], max(threads, 1))
            svd = _core.run_svd(op, k=6, seed=0, algorithm=0, verbose=False)
        assert profile["blocks_canonicalized"] > 0
        if chunk == 1 and kind != "duplicates":
            # Slices that were left sorted are not counted.
            assert profile["blocks_canonicalized"] < profile["blocks_read"]
        for name in expected:
            if name in PRODUCTS and tname != "lognorm":
                assert np.array_equal(got[name], expected[name]), f"{context}: {name} differs from the kernel"
            elif name == "row_nnz":
                # A duplicated entry counts once.
                assert np.array_equal(got[name], expected[name]), f"{context}: {name}"
            else:
                scale = max(1.0, np.abs(expected[name]).max())
                np.testing.assert_allclose(got[name], expected[name], rtol=1e-12, atol=1e-12 * scale,
                                           err_msg=f"{context}: {name}")

        memory = sp.csr_matrix(transformed(canonical, targs))
        spec_memory = _core.compute_feature_specificity_sparse(memory, inp["spec_labels"], 1)
        arch_memory = _core.archetype_feature_specificity_sparse(memory, inp["H"], 1)
        for key in spec_memory:
            np.testing.assert_allclose(spec[key], spec_memory[key], rtol=1e-9, atol=1e-9, err_msg=f"{context}: {key}")
        for key in arch_memory:
            np.testing.assert_allclose(arch[key], arch_memory[key], rtol=1e-9, atol=1e-9, err_msg=f"{context}: {key}")
        svd_memory = _core.run_svd(memory, k=6, seed=0, algorithm=0, verbose=False)
        np.testing.assert_allclose(svd["d"], svd_memory["d"], rtol=1e-9, err_msg=f"{context}: singular values")
    assert n_outer > 37


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_noncanonical_input_equals_the_in_memory_path_on_the_same_arrays(tmp_path, fmt):
    """The binding canonicalizes in-memory input by the same rule, so both paths agree bit for bit."""
    X = as_format(count_matrix(shape=(500, 320), density=0.08, seed=9), fmt)
    messy = make_noncanonical(X, "both", seed=10)
    # Real values: the order in which duplicates are summed now matters.
    messy.data = messy.data + np.random.default_rng(12).random(messy.nnz)
    assert not messy.has_canonical_format
    inp = inputs(X.shape)
    path = write_sparse(tmp_path / "messy.h5ad", messy, indices="int64")
    for chunk, threads in ((1, 1), (37, 3), (10**6, 0)):
        with backed(path, chunk_size=chunk, n_threads=threads) as op:
            for q in WIDTHS:
                for kind, key in (("forward", "fwd"), ("transpose", "tr")):
                    got = _core.operator_product(op, inp[key][q], kind)
                    expected = _core.operator_product(messy, inp[key][q], kind)
                    assert np.array_equal(got, expected), f"{fmt}, chunk_size={chunk}: {kind}, {q} columns"
            got = _core.design_product(op, labels=inp["labels"], n_levels=inp["levels"])
            assert np.array_equal(got, _core.design_product(messy, labels=inp["labels"], n_levels=inp["levels"]))


def test_duplicates_are_summed_before_the_transform(tmp_path):
    """``log1p(a + b)``, not ``log1p(a) + log1p(b)``; float32 duplicates are summed in float32."""
    shape = (3, 4)
    indptr = np.array([0, 3, 3, 5])
    indices = np.array([2, 0, 2, 1, 1])
    data = np.array([3.0, 5.0, 4.0, 1.5, 2.5])
    messy = sp.csr_matrix(shape, dtype=np.float64)
    messy.indptr, messy.indices, messy.data = indptr, indices, data
    path = write_sparse(tmp_path / "dup.h5ad", messy, indices="int32")
    scale = np.array([2.0, 1.0, 0.5])
    with backed(path, chunk_size=1, row_scale_factors=scale, apply_log1p=True) as op:
        dense = _core.backed_take_columns(op, np.arange(4, dtype=np.int64))
        row_sum, _, row_nnz = _core.backed_row_stats(op)
    expected = np.zeros(shape)
    expected[0, 0] = np.log1p(2.0 * 5.0)
    expected[0, 2] = np.log1p(2.0 * (3.0 + 4.0))
    expected[2, 1] = np.log1p(0.5 * (1.5 + 2.5))
    np.testing.assert_allclose(dense, expected, rtol=1e-14)
    np.testing.assert_allclose(row_sum, expected.sum(axis=1), rtol=1e-14)
    assert row_nnz.tolist() == [2.0, 0.0, 1.0]

    big = sp.csr_matrix((1, 2), dtype=np.float64)
    big.indptr, big.indices, big.data = np.array([0, 3]), np.array([1, 1, 1]), np.array([2.0**24, 1.0, 1.0])
    for dtype, total in (("float32", 2.0**24), ("float64", 2.0**24 + 2.0)):
        path = write_sparse(tmp_path / f"big_{dtype}.h5ad", big, indices="int32", data=dtype)
        with backed(path) as op:
            assert _core.backed_take_columns(op, np.array([1], dtype=np.int64))[0, 0] == total


# ---------------------------------------------------------------------------
# Pattern-only passes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_specificity_support_passes_do_not_read_data(tmp_path, fmt):
    X = real_matrix(shape=(600, 300), density=0.1, seed=13)
    X.data = X.data - 3.0  # a negative minimum: the support pass runs
    X = as_format(X, fmt)
    path = write_sparse(tmp_path / "negative.h5ad", X)
    inp = inputs(X.shape)
    # The whole file in one block, on one thread. (The in-memory path treats a negative
    # minimum differently, so it is not the reference here.)
    with backed(path, chunk_size=10**6, io_target_chunk_bytes=1 << 30, n_threads=1) as op:
        reference = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], 1)
        profile = _core.backed_block_profile(op)
    # One block: the support pass finds it in the buffers.
    assert profile["blocks_loaded"] == 2 and profile["blocks_read"] == 1
    for threads in (1, 3):
        with backed(path, chunk_size=64, n_threads=threads) as op:
            n_blocks = _core.backed_block_profile(op)["n_blocks"]
            assert n_blocks > 4
            sections = _core.hdf5_guard_counters()["guarded_sections"]
            got = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], threads)
            read_sections = _core.hdf5_guard_counters()["guarded_sections"] - sections
            profile = _core.backed_block_profile(op)
        # Two passes over the blocks; only the first one reads `data`.
        assert profile["blocks_read"] == 2 * n_blocks
        assert profile["value_reads"] == n_blocks
        assert profile["nnz_read"] == 2 * X.nnz
        assert profile["bytes_read"] == X.nnz * (12 + 4)
        assert read_sections == 2 * n_blocks
        for key in reference:
            if fmt == "csr" or threads == 1:
                # Every sum is formed in the same order for every blocking and thread count.
                assert np.array_equal(got[key], reference[key]), f"{fmt}, {threads} threads: {key}"
            else:
                # A CSC file sums the memberships of a gene before it scales them when
                # more than one thread is used: the last digits differ.
                np.testing.assert_allclose(got[key], reference[key], rtol=1e-9, atol=1e-9,
                                           err_msg=f"{fmt}, {threads} threads: {key}")

    # Without negative values there is one pass.
    positive = as_format(abs(X), fmt)
    path = write_sparse(tmp_path / "positive.h5ad", positive)
    with backed(path, chunk_size=64, n_threads=2) as op:
        _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], 2)
        profile = _core.backed_block_profile(op)
    assert profile["blocks_read"] == profile["value_reads"] == profile["n_blocks"]


def test_block_profile_rejects_dense_operators(tmp_path):
    path = tmp_path / "dense.h5ad"
    with h5py.File(path, "w") as f:
        d = f.create_dataset("X", data=np.arange(12.0).reshape(3, 4))
        d.attrs["encoding-type"] = "array"
        d.attrs["encoding-version"] = "0.2.0"
    with backed(path) as op:
        with pytest.raises(RuntimeError, match="not a backed sparse operator"):
            _core.backed_block_profile(op)
