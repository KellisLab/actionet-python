"""Files, operators, inputs and comparisons shared by the tests of the backed operators.

``conftest.py`` has the synthetic AnnData objects that most backed tests use
(``make_test_adata``, ``open_backed``). This module has what the tests on
``_core`` operators share:

- writers of ``.h5ad`` files whose ``/X`` is given array by array, with chosen
  dtypes and storage, and whole AnnData files around a matrix;
- operators as context managers (``backed``, ``ahead``);
- matrices, transforms and inputs, every result of an operator by name, and
  the bitwise comparison of two such results;
- passes that are long enough to be interrupted, and the interrupt.
"""

from __future__ import annotations

import _thread
import contextlib
import threading
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
import actionet._core as _core

# Resident budget larger than any matrix: a sparse operator keeps its blocks.
KEEP = 2**64 - 1
# Columns of the product inputs.
WIDTHS = (1, 8, 40)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def write_arrays(path, fmt, shape, data, indices, indptr, **storage):
    """Write a compressed matrix as the ``/X`` of an h5ad file, its arrays as they are. Returns the path.

    ``storage`` (chunks, compression, ...) applies to ``data`` and ``indices``.
    """
    with h5py.File(path, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = f"{fmt}_matrix"
        g.attrs["encoding-version"] = "0.1.0"
        g.attrs["shape"] = np.asarray(shape, dtype=np.int64)
        g.create_dataset("data", data=data, **storage)
        g.create_dataset("indices", data=indices, **storage)
        g.create_dataset("indptr", data=indptr)
    return str(path)


def write_sparse(path, X, *, indices=None, data=None, indptr=None, **storage):
    """Write ``X`` (CSR or CSC, taken as it is) as the ``/X`` of an h5ad file, with the given dtypes.

    ``indptr`` replaces the offsets of ``X``. They get the dtype of the indices when
    that has 32 bits or more, else int64.
    """
    fmt = "csr" if sp.isspmatrix_csr(X) else "csc"
    index_dtype = np.dtype(indices or X.indices.dtype)
    indptr_dtype = index_dtype if index_dtype.itemsize >= 4 else np.dtype(np.int64)
    return write_arrays(path, fmt, X.shape, X.data.astype(data or X.data.dtype), X.indices.astype(index_dtype),
                        (X.indptr if indptr is None else indptr).astype(indptr_dtype), **storage)


def write_dense(path, values, **storage):
    """Write an array as the ``/X`` of an h5ad file. Returns the path."""
    with h5py.File(path, "w") as f:
        d = f.create_dataset("X", data=values, **storage)
        d.attrs["encoding-type"] = "array"
        d.attrs["encoding-version"] = "0.2.0"
    return str(path)


def write_anndata(path, X, **write_kwargs):
    """Write an AnnData object with this ``X``, cells ``c0, c1, ...`` and genes ``g0, g1, ...``. Returns the path."""
    n_obs, n_var = X.shape
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_var)])
    ad.AnnData(X=X, obs=obs, var=var).write_h5ad(path, **write_kwargs)
    return str(path)


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


def open_operator(path, **kwargs):
    """An operator on the ``/X`` of a file; the caller closes it."""
    return _core.create_backed_operator(file_path=str(path), group_path="/X", **kwargs)


@contextlib.contextmanager
def backed(path, **kwargs):
    op = open_operator(path, **kwargs)
    try:
        yield op
    finally:
        _core.close_backed_operator(op)


@contextlib.contextmanager
def ahead(path, **kwargs):
    """An operator that reads every block ahead, however small."""
    with backed(path, prefetch=True, **kwargs) as op:
        _core._debug.set_backed_prefetch_min_bytes(op, 0)
        yield op


# ---------------------------------------------------------------------------
# Matrices and transforms
# ---------------------------------------------------------------------------


def as_format(X, fmt):
    if fmt == "dense":
        return X.toarray() if sp.issparse(X) else np.asarray(X)
    return sp.csr_matrix(X) if fmt == "csr" else sp.csc_matrix(X)


def count_matrix(shape=(3000, 1200), density=0.09, seed=0):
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


def lazy_transforms(n_obs):
    scale = 0.5 + np.random.default_rng(11).random(n_obs)
    return {
        "raw": {},
        "scaled": {"row_scale_factors": scale},
        "lognorm": {"row_scale_factors": scale, "apply_log1p": True, "log_scale": 1.0 / np.log(2.0)},
    }


# ---------------------------------------------------------------------------
# Every result of an operator, and the comparison of results
# ---------------------------------------------------------------------------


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
        out[f"forward_{q}"] = _core._debug.operator_product(op, inp["fwd"][q], "forward")
        out[f"transpose_{q}"] = _core._debug.operator_product(op, inp["tr"][q], "transpose")
    out["indicator"] = _core.design_product(op, labels=inp["labels"], n_levels=inp["levels"])
    out["row_sum"], out["row_sum_sq"], out["row_nnz"] = _core._debug.backed_row_stats(op)
    out["take_dense"] = _core.backed_take_columns(op, inp["cols"])
    out["take_dense_rows"] = _core.backed_take_columns(op, inp["cols_many"], row_indices=inp["rows"])
    out["take_dense_rows_many"] = _core.backed_take_columns(op, inp["cols"], row_indices=inp["rows_many"])
    take = _core.backed_take_columns(op, inp["cols_many"], prefer_sparse=True)
    out["take_sparse"] = take.toarray()
    take = _core.backed_take_columns(op, inp["cols"], row_indices=inp["rows"], prefer_sparse=True)
    out["take_sparse_rows"] = take.toarray()
    return out


def everything(op, inp, threads, *, solves=True):
    """Every result an operator gives, by name."""
    out = all_results(op, inp)
    spec = _core.compute_feature_specificity_backed_operator(op, inp["spec_labels"], max(threads, 1))
    arch = _core.archetype_feature_specificity_backed_operator(op, inp["H"], max(threads, 1))
    for key in spec:
        out[f"specificity_labels_{key}"] = spec[key]
    for key in arch:
        out[f"specificity_archetypes_{key}"] = arch[key]
    if solves:
        for algorithm, name in ((0, "lanczos"), (1, "halko")):
            svd = _core.run_svd(op, k=6, seed=0, algorithm=algorithm, verbose=False)
            for key in ("u", "d", "v"):
                out[f"svd_{name}_{key}"] = svd[key]
    return out


def assert_same(got, expected, context):
    """The same names, and arrays that are equal bit for bit."""
    assert got.keys() == expected.keys(), f"{context}: {sorted(got.keys() ^ expected.keys())} on one side only"
    for name in expected:
        assert np.array_equal(got[name], expected[name]), f"{context}: {name} differs"


# ---------------------------------------------------------------------------
# The public solves on a backed AnnData object
# ---------------------------------------------------------------------------


def program_adata(fmt="csr", seed=0, n_cells=240, n_genes=90, n_batches=6):
    """Counts of cells that mix a few gene programs, with batch effects."""
    rng = np.random.default_rng(seed)
    programs = rng.gamma(0.4, 2.0, size=(6, n_genes))
    usage = rng.dirichlet(np.full(6, 0.3), size=n_cells)
    batch = rng.integers(0, n_batches, n_cells)
    shift = np.exp(rng.normal(0.0, 0.5, size=(n_batches, n_genes)))
    X = rng.poisson((usage @ programs + 0.2) * shift[batch]).astype(np.float64)
    X[:, 0] += 1.0
    return ad.AnnData(
        X=as_format(X, fmt),
        obs=pd.DataFrame({"batch": pd.Categorical([f"b{i}" for i in batch])}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )


def backed_adata(tmp_path, fmt="csr", *, normalize=True, name="x.h5ad", **write_kwargs):
    """``program_adata``, normalized unless told otherwise, written to a file and opened in backed mode."""
    a = program_adata(fmt)
    if normalize:
        an.normalize_anndata(a, target_sum=1e3)
    path = tmp_path / name
    a.write_h5ad(path, **write_kwargs)
    return ad.read_h5ad(path, backed="r+")


def solves(a, n_components=8):
    """The entry points that open a solver operator, by name."""
    basal = [f"g{i}" for i in range(10, 22)]
    return {
        "run_svd": lambda **kw: an.run_svd(a, n_components=n_components, verbose=False, **kw),
        "reduce_kernel": lambda **kw: an.reduce_kernel(a, n_components=n_components, verbose=False, **kw),
        "correct_batch_effect": lambda **kw: an.correct_batch_effect(a, batch_key="batch", **kw),
        "correct_basal_expression": lambda **kw: an.correct_basal_expression(a, basal, **kw),
    }


# ---------------------------------------------------------------------------
# Interrupts
# ---------------------------------------------------------------------------

INTERRUPT_AFTER = 0.1
# The poll interval (0.2 s) plus one block, with headroom for a busy machine.
MAX_LATENCY = 0.6


def write_short_slices(path, fmt, n_major, *, per_slice=3, n_minor=64):
    """``n_major`` rows (CSR) or columns (CSC) of ``per_slice`` entries each, written directly.

    Returns the path and the shape. The indices increase within each slice: the file is canonical.
    """
    rng = np.random.default_rng(0)
    nnz = n_major * per_slice
    step = n_minor // per_slice
    indices = np.tile(np.arange(per_slice) * step, n_major) + np.repeat(rng.integers(0, step, n_major), per_slice)
    shape = (n_major, n_minor) if fmt == "csr" else (n_minor, n_major)
    write_arrays(path, fmt, shape, 1.0 + rng.random(nnz), indices.astype(np.int32),
                 np.arange(0, nnz + 1, per_slice, dtype=np.int64))
    return str(path), shape


def write_slow_file(root, kind, *, seconds, probe, limits, write=write_short_slices, opened=backed, **options):
    """A file whose product takes about ``seconds`` with one slice per block, on one thread.

    The number of slices follows the time per block measured on a file of ``probe`` slices,
    so a test keeps its margin on faster machines and after the blocks get cheaper; it stays
    within ``limits``. ``opened`` and ``options`` make the operator of the measurement.
    Returns the path and the shape.
    """
    path, shape = write(root / f"probe_{kind}.h5ad", kind, probe)
    x = np.ones((shape[1], 1))
    for _ in range(2):  # the first pass warms the page cache
        with opened(path, chunk_size=1, n_threads=1, **options) as op:
            start = time.perf_counter()
            _core._debug.operator_product(op, x, "forward")
            per_block = (time.perf_counter() - start) / probe
    return write(root / f"slow_{kind}.h5ad", kind, int(np.clip(seconds / per_block, *limits)))


def interrupted(call, op):
    """Seconds from the simulated Ctrl-C to ``KeyboardInterrupt``; fails if the call returns.

    ``_thread.interrupt_main`` stands in for Ctrl-C. Tests that use this need the fixture
    ``sigint_handler``.
    """
    timer = threading.Timer(INTERRUPT_AFTER, _thread.interrupt_main)
    start = time.perf_counter()
    timer.start()
    try:
        call(op)
    except KeyboardInterrupt:
        return time.perf_counter() - start - INTERRUPT_AFTER
    finally:
        timer.cancel()
        timer.join()
    pytest.fail(f"the call returned after {time.perf_counter() - start:.2f} s without an interrupt")
