"""Boundary marshalling: views, canonicalization, copy budgets and result layouts.

``_core._debug.echo_dense`` and ``echo_sparse`` return their input as the C++
side sees it, without copying on the way out, so ``marshal_stats`` counts only
the ingest.  The layout tests pin key names, dtypes, shapes and C/F order of the
dicts the bindings return.
"""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet
from actionet import _core

debug = _core._debug

SPARSE_CLASSES = {
    ("csr", False): sp.csr_matrix,
    ("csc", False): sp.csc_matrix,
    ("csr", True): sp.csr_array,
    ("csc", True): sp.csc_array,
}


@pytest.fixture(autouse=True)
def _reset_marshal_stats():
    debug.marshal_stats(reset=True)


def _stats():
    return debug.marshal_stats(reset=True)


def _with_index_dtype(m, dtype):
    """``m`` with indices and indptr of ``dtype`` (assigned after construction,
    which would narrow int64 to int32)."""
    m = m.copy()
    m.indices = m.indices.astype(dtype)
    m.indptr = m.indptr.astype(dtype)
    return m


def _random_sparse(fmt, array=False, value_dtype=np.float64, index_dtype=np.int32, shape=(30, 20), seed=0):
    """Canonical matrix with small-integer values and one explicit zero."""
    rng = np.random.default_rng(seed)
    dense = rng.integers(1, 9, size=shape) * (rng.random(shape) < 0.25)
    m = SPARSE_CLASSES[fmt, array](dense.astype(value_dtype))
    m.data[0] = 0
    m = _with_index_dtype(m, index_dtype)
    assert m.has_canonical_format and m.nnz > 0
    return m


def _noncanonical(fmt, index_dtype=np.int32):
    """Unsorted slices, a duplicate pair, a triple and stored zeros (one a zero sum)."""
    indptr = np.array([0, 6, 6, 10], dtype=index_dtype)
    indices = np.array([3, 0, 3, 1, 2, 0, 2, 0, 2, 2], dtype=index_dtype)
    data = np.array([1.0, 2.0, 4.0, 0.0, 8.0, -2.0, 1.0, -3.0, 2.0, 4.0])
    shape = (3, 4) if fmt == "csr" else (4, 3)
    m = SPARSE_CLASSES[fmt, False](shape)
    m.data, m.indices, m.indptr = data, indices, indptr
    assert not m.has_canonical_format
    return m


def _canonical_reference(m):
    """scipy's sum_duplicates on a copy that keeps m's index dtype."""
    ref = SPARSE_CLASSES[m.format, False](m.shape)
    ref.data, ref.indices, ref.indptr = m.data.copy(), m.indices.copy(), m.indptr.copy()
    ref.sum_duplicates()
    return ref


def _assert_same_arrays(got, expected, *, dtypes=True):
    assert got.format == expected.format and got.shape == expected.shape
    for name in ("indptr", "indices", "data"):
        g, e = getattr(got, name), getattr(expected, name)
        if dtypes:
            assert g.dtype == e.dtype, name
        np.testing.assert_array_equal(g, e, err_msg=name)


def _shares_all(got, m):
    return all(np.shares_memory(getattr(got, n), getattr(m, n)) for n in ("data", "indices", "indptr"))


# ---------------------------------------------------------------------------
# Dense views
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ["F", "C"])
def test_dense_float64_contiguous_is_aliased(order):
    a = np.asarray(np.arange(24.0).reshape(4, 6), order=order)
    out, aliased = debug.echo_dense(a)
    assert aliased and np.shares_memory(out, a)
    assert out.flags.f_contiguous == (order == "F") and out.flags.c_contiguous == (order == "C")
    np.testing.assert_array_equal(out, a)
    assert _stats() == {"bytes_copied": 0, "passes": 0}


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.int64, np.uint32, np.uint64])
@pytest.mark.parametrize("order", ["F", "C"])
def test_dense_other_view_dtypes_materialize_once(dtype, order):
    a = np.asarray(np.arange(24).reshape(4, 6), dtype=dtype, order=order)
    out, aliased = debug.echo_dense(a)
    assert not aliased and out.dtype == np.float64 and out.flags.f_contiguous
    np.testing.assert_array_equal(out, a.astype(np.float64))
    assert _stats() == {"bytes_copied": a.size * 8, "passes": 1}


@pytest.mark.parametrize("kind", ["reversed", "step2", "transposed_step"])
def test_dense_strided_materializes_once(kind):
    base = np.arange(60.0).reshape(6, 10)
    a = {"reversed": base[::-1], "step2": base[:, ::2], "transposed_step": base.T[::2]}[kind]
    out, aliased = debug.echo_dense(a)
    assert not aliased and out.flags.f_contiguous
    np.testing.assert_array_equal(out, a)
    assert _stats() == {"bytes_copied": a.size * 8, "passes": 1}


@pytest.mark.parametrize("dtype", [np.bool_, np.float16, np.int16])
def test_dense_unsupported_dtype_converts_once(dtype):
    a = (np.arange(12).reshape(3, 4) % 3).astype(dtype)
    out, aliased = debug.echo_dense(a)
    assert not aliased and out.dtype == np.float64
    np.testing.assert_array_equal(out, a.astype(np.float64))
    assert _stats() == {"bytes_copied": a.size * 8, "passes": 1}


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize("order", ["F", "C"])
def test_dense_empty(shape, order):
    a = np.zeros(shape, order=order)
    out, aliased = debug.echo_dense(a)
    assert aliased and out.shape == shape
    out, aliased = debug.echo_dense(a, owned=True)
    assert not aliased and out.shape == shape and out.flags.f_contiguous


def test_dense_rejects_non_2d():
    with pytest.raises(RuntimeError, match="expected a 2D array"):
        debug.echo_dense(np.arange(3.0))


@pytest.mark.parametrize("order", ["F", "C"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_numpy_to_arma_mat_one_pass(order, dtype):
    a = np.asarray(np.arange(35).reshape(5, 7), dtype=dtype, order=order)
    out, aliased = debug.echo_dense(a, owned=True)
    assert not aliased and out.dtype == np.float64 and out.flags.f_contiguous and out.flags.writeable
    np.testing.assert_array_equal(out, a)
    assert _stats() == {"bytes_copied": a.size * 8, "passes": 1}


# ---------------------------------------------------------------------------
# Sparse views
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("value_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("array", [False, True], ids=["spmatrix", "sparray"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_sparse_canonical_is_aliased(fmt, array, value_dtype, index_dtype):
    m = _random_sparse(fmt, array, value_dtype, index_dtype)
    _stats()
    got = debug.echo_sparse(m)
    assert _shares_all(got, m)
    _assert_same_arrays(got, m)
    assert _stats() == {"bytes_copied": 0, "passes": 0}


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("value_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_sparse_to_sp_mat_round_trip(fmt, value_dtype, index_dtype):
    m = _random_sparse(fmt, False, value_dtype, index_dtype)
    got = debug.echo_sparse(m, to_sp_mat=True)
    expected = m.astype(np.float64).tocsc()
    assert got.nnz == m.nnz
    _assert_same_arrays(got, expected, dtypes=False)
    assert got.data.dtype == np.float64


@pytest.mark.parametrize("shape", [(0, 0), (0, 4), (4, 0), (3, 5)])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_sparse_empty_and_nnz_zero(fmt, shape):
    m = SPARSE_CLASSES[fmt, False](shape)
    for to_sp_mat in (False, True):
        got = debug.echo_sparse(m, to_sp_mat=to_sp_mat)
        assert got.shape == shape and got.nnz == 0
        np.testing.assert_array_equal(got.indptr, np.zeros(shape[0 if got.format == "csr" else 1] + 1))


def test_sparse_mixed_index_widths_widen_the_narrower():
    m = _random_sparse("csr")
    m.indptr = m.indptr.astype(np.int64)
    got = debug.echo_sparse(m)
    assert got.indices.dtype == np.int64 and got.indptr.dtype == np.int64
    assert np.shares_memory(got.indptr, m.indptr) and np.shares_memory(got.data, m.data)
    _assert_same_arrays(got, _with_index_dtype(m, np.int64))
    assert _stats() == {"bytes_copied": m.nnz * 8, "passes": 1}


def test_sparse_other_value_dtype_converts_once():
    m = _random_sparse("csc")
    m.data = m.data.astype(np.int64)
    got = debug.echo_sparse(m)
    assert got.data.dtype == np.float64 and np.shares_memory(got.indices, m.indices)
    np.testing.assert_array_equal(got.toarray(), m.toarray())
    assert _stats() == {"bytes_copied": m.nnz * 8, "passes": 1}


def test_sparse_strided_data_converts_once():
    m = _random_sparse("csr")
    base = np.zeros(2 * m.nnz)
    base[::2] = m.data
    m.data = base[::2]
    got = debug.echo_sparse(m)
    assert got.data.flags.c_contiguous
    np.testing.assert_array_equal(got.toarray(), m.toarray())
    assert _stats() == {"bytes_copied": m.nnz * 8, "passes": 1}


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_sparse_noncanonical_is_canonicalized(fmt, index_dtype):
    m = _noncanonical(fmt, index_dtype)
    expected = _canonical_reference(m)
    got = debug.echo_sparse(m)
    _assert_same_arrays(got, expected)
    assert 0.0 in got.data and got.nnz == 6
    assert not np.shares_memory(got.data, m.data)
    expected_bytes = got.indptr.nbytes + got.indices.nbytes + got.data.nbytes
    assert _stats() == {"bytes_copied": expected_bytes, "passes": 1}

    via_arma = debug.echo_sparse(m, to_sp_mat=True)
    _assert_same_arrays(via_arma, expected.tocsc(), dtypes=False)
    assert via_arma.nnz == 6


def test_sparse_unknown_canonical_flag_is_canonicalized():
    m = _random_sparse("csr")
    m.has_canonical_format = False
    got = debug.echo_sparse(m)
    assert not np.shares_memory(got.data, m.data)
    _assert_same_arrays(got, m)
    assert _stats()["passes"] == 1


def test_sparse_coo_converts_once():
    row = np.array([0, 2, 0, 1, 2, 2, 2])
    col = np.array([1, 2, 1, 0, 0, 2, 2])
    data = np.array([1.0, 2.0, 2.0, 0.0, 5.0, 1.0, 4.0])
    m = sp.coo_matrix((data, (row, col)), shape=(3, 3))
    expected = m.tocsc()
    _stats()
    got = debug.echo_sparse(m)
    _assert_same_arrays(got, expected)
    assert got.nnz == 4 and 0.0 in got.data
    stats = _stats()
    assert stats["passes"] == 1
    assert stats["bytes_copied"] == expected.data.nbytes + expected.indices.nbytes + expected.indptr.nbytes


def test_sparse_rejects_out_of_range_indices():
    m = _noncanonical("csr")
    m.indices[0] = 9
    with pytest.raises(ValueError, match="out of range"):
        debug.echo_sparse(m)


# ---------------------------------------------------------------------------
# Copy budget of production bindings
# ---------------------------------------------------------------------------


def test_canonical_csr_into_to_sp_mat_one_pass():
    m = _random_sparse("csr", shape=(200, 80), seed=3)
    _stats()
    debug.echo_sparse(m, to_sp_mat=True)
    assert _stats() == {"bytes_copied": m.nnz * 16 + (m.shape[1] + 1) * 8, "passes": 1}


def test_grouped_sums_copy_budget():
    S = _random_sparse("csr", shape=(50, 12), seed=4)
    groups = (np.arange(12) % 3 + 1).astype(np.float64)
    _stats()
    out = _core.compute_grouped_sums_sparse(S, groups, 0)
    # sparse ingest + assignments vector; the result is moved out.
    expected = S.nnz * 16 + (S.shape[1] + 1) * 8 + groups.nbytes
    assert _stats() == {"bytes_copied": expected, "passes": 2}
    assert out.flags.f_contiguous and out.flags.writeable


def _assert_only_results_copied(results):
    """The input is read in place; each result matrix is copied once, to C order."""
    assert _stats() == {"bytes_copied": sum(r.nbytes for r in results), "passes": len(results)}


@pytest.mark.parametrize("algorithm", ["irlb", "halko"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_run_svd_does_not_copy_sparse_input(fmt, dtype, algorithm):
    m = _random_sparse(fmt, value_dtype=dtype, shape=(120, 60), seed=5)
    _stats()
    out = actionet.run_svd(m, n_components=5, algorithm=algorithm, verbose=False)
    _assert_only_results_copied([out["u"], out["v"]])


@pytest.mark.parametrize("algorithm", ["irlb", "halko"])
@pytest.mark.parametrize("order", ["F", "C"])
def test_run_svd_does_not_copy_dense_input(order, algorithm):
    m = np.asarray(np.random.default_rng(6).normal(size=(120, 60)), order=order)
    _stats()
    out = actionet.run_svd(m, n_components=5, algorithm=algorithm, verbose=False)
    _assert_only_results_copied([out["u"], out["v"]])


@pytest.mark.parametrize("algorithm", [0, 1], ids=["irlb", "halko"])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_reduce_kernel_does_not_copy_sparse_input(fmt, algorithm):
    m = _random_sparse(fmt, shape=(120, 60), seed=7)
    _stats()
    out = _core.reduce_kernel_sparse(m, 5, algorithm, 0, 0, False)
    _assert_only_results_copied([out["S_r"], out["U"], out["A"], out["B"]])


# ---------------------------------------------------------------------------
# Result dict layouts
# ---------------------------------------------------------------------------

C2, F2, V1 = "C", "F", "1d"
BOOL, INT = "bool", "int"


def _assert_layout(arr, layout):
    if layout in (BOOL, INT):
        assert type(arr) is (bool if layout == BOOL else int)
        return
    arr = np.asarray(arr)
    assert arr.dtype == np.float64
    if layout == V1:
        assert arr.ndim == 1
        return
    assert arr.ndim == 2 and min(arr.shape) > 1, arr.shape
    assert arr.flags.c_contiguous == (layout == C2) and arr.flags.f_contiguous == (layout == F2)


def _assert_dict_layout(out, layouts):
    assert list(out.keys()) == list(layouts)
    for key, layout in layouts.items():
        _assert_layout(out[key], layout)


REDUCTION = {"S_r": C2, "sigma": V1, "U": C2, "A": C2, "B": C2}
DIAGNOSTICS = {"svd_converged": BOOL, "svd_n_restarts": INT, "svd_n_matvec": INT}
REDUCTION_WITH_SVD = {**REDUCTION, **DIAGNOSTICS}
SVD = {"u": C2, "d": V1, "v": C2, **DIAGNOSTICS}


@pytest.fixture(scope="module")
def counts():
    rng = np.random.default_rng(7)
    dense = rng.poisson(1.5, size=(40, 30)).astype(np.float64)
    return sp.csr_matrix(dense), dense


def test_reduction_layouts(counts):
    S, dense = counts
    sparse_out = _core.reduce_kernel_sparse(S, 6, 0, 0, 0, False)
    _assert_dict_layout(sparse_out, REDUCTION_WITH_SVD)
    _assert_dict_layout(_core.reduce_kernel_dense(dense, 6, 0, 0, 0, False), REDUCTION_WITH_SVD)

    svd = _core.run_svd_sparse(S, 6, 0, 0, 0, False)
    _assert_dict_layout(svd, SVD)
    _assert_dict_layout(_core.run_svd_dense(dense, 6, 0, 0, 0, False), SVD)
    _assert_dict_layout(_core.reduce_kernel_from_svd_sparse(S, svd["u"], svd["d"], svd["v"], False), REDUCTION)
    _assert_dict_layout(_core.reduce_kernel_from_svd_dense(dense, svd["u"], svd["d"], svd["v"], False), REDUCTION)

    rng = np.random.default_rng(1)
    A, B = rng.random((40, 2)), rng.random((30, 2))
    _assert_dict_layout(_core.perturbed_svd(svd["u"], svd["d"], svd["v"], A, B),
                        {"u": C2, "d": V1, "v": C2, "A": C2, "B": C2})

    old = [sparse_out[k] for k in ("S_r", "U", "A", "B", "sigma")]
    design = np.column_stack([np.ones(40), np.arange(40) % 2]).astype(np.float64)
    for matrix in (S, dense):
        Z = _core.design_product(matrix, dense=design)
        assert Z.shape == (30, 2) and Z.flags.f_contiguous
        for algorithm in (0, 1):
            _assert_dict_layout(_core.orthogonalize(matrix, *old, Z, algorithm), REDUCTION_WITH_SVD)


def test_backed_operator_layouts(counts, tmp_path):
    S, _ = counts
    path = tmp_path / "x.h5ad"
    ad.AnnData(X=S).write_h5ad(path)
    op = _core.create_backed_operator(file_path=str(path), group_path="/X")
    try:
        svd = _core.run_svd_backed_operator(op, 6, 0, 0, 1, False)
        _assert_dict_layout(svd, SVD)
        _assert_dict_layout(_core.reduce_kernel_backed_operator(op, 6, 1, 0, 0, False), REDUCTION_WITH_SVD)
        reduction = _core.reduce_kernel_from_svd_backed_operator(op, svd["u"], svd["d"], svd["v"], False)
        _assert_dict_layout(reduction, REDUCTION)
        old = [reduction[k] for k in ("S_r", "U", "A", "B", "sigma")]
        design = np.column_stack([np.ones(40), np.arange(40) % 2]).astype(np.float64)
        Z = _core.design_product(op, dense=design)
        _assert_dict_layout(_core.orthogonalize(op, *old, Z, 1), REDUCTION_WITH_SVD)
    finally:
        _core.close_backed_operator(op)


@pytest.mark.parametrize("storage", ["csr", "csc", "dense", "backed_csr", "backed_csc", "backed_dense"])
def test_design_product(counts, tmp_path, storage):
    """Labels and dense columns together equal the product with the explicit design."""
    S, dense = counts
    rng = np.random.default_rng(2)
    n_levels = [4, 7]
    labels = np.column_stack([rng.integers(0, 4, 40), rng.integers(-1, 6, 40)])  # -1: none; level 6 is empty
    extra = rng.normal(size=(40, 3))
    design = np.zeros((40, 11))
    for first, codes in zip((0, 4), labels.T):
        rows = np.flatnonzero(codes >= 0)
        design[rows, first + codes[rows]] = 1.0
    expected = S.toarray().T @ np.hstack([design, extra])

    matrix = {"csr": S.tocsr(), "csc": S.tocsc()}.get(storage.removeprefix("backed_"), np.asarray(dense))
    op = None
    if storage.startswith("backed"):
        path = tmp_path / "x.h5ad"
        ad.AnnData(X=matrix).write_h5ad(path)
        op = matrix = _core.create_backed_operator(file_path=str(path), group_path="/X", chunk_size=7)
    try:
        both = _core.design_product(matrix, labels, n_levels, extra)
        np.testing.assert_allclose(both, expected, rtol=1e-12, atol=1e-12)
        only_labels = _core.design_product(matrix, labels, n_levels)
        np.testing.assert_array_equal(only_labels, both[:, :11])
        if storage != "dense" and storage != "backed_dense":
            # Adding the entries up directly gives the bits of the one-hot product.
            np.testing.assert_array_equal(only_labels, _core.design_product(matrix, dense=design))
        with pytest.raises(ValueError, match="not below its 3 levels"):
            _core.design_product(matrix, labels, [3, 7])
        with pytest.raises(ValueError, match="39 design rows for 40 cells"):
            _core.design_product(matrix, dense=extra[:39])
        with pytest.raises(ValueError, match="labels, dense columns, or both"):
            _core.design_product(matrix)
    finally:
        if op is not None:
            _core.close_backed_operator(op)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_design_product_backed_lazy_transform(counts, tmp_path, fmt):
    """Backed `design_product` applies `lazy_transform` identically for CSR and CSC."""
    from actionet.io.operator import open_backed_operator_for

    S, _ = counts
    rng = np.random.default_rng(3)
    n_levels = [4, 7]
    labels = np.column_stack([rng.integers(0, 4, 40), rng.integers(-1, 6, 40)])
    extra = rng.normal(size=(40, 3))
    design = np.zeros((40, 11))
    for first, codes in zip((0, 4), labels.T):
        rows = np.flatnonzero(codes >= 0)
        design[rows, first + codes[rows]] = 1.0

    dense = S.toarray()
    row_sums = dense.sum(axis=1)
    scale = np.divide(1e4, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    log_base = 2.0
    transformed = np.log1p(dense * scale[:, None]) / np.log(log_base)
    expected = transformed.T @ np.hstack([design, extra])

    matrix = S.tocsr() if fmt == "csr" else S.tocsc()
    path = tmp_path / f"lazy_{fmt}.h5ad"
    ad.AnnData(X=matrix).write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r")
    try:
        lt = actionet.create_lazy_transform(backed, target_sum=1e4, log_base=log_base, backed_chunk_size=7)
        with open_backed_operator_for(
            backed,
            layer=None,
            context="test_design_product_lazy",
            chunk_size=7,
            lazy_transform=lt,
        ) as op:
            both = _core.design_product(op, labels, n_levels, extra)
            # Backed operators use fastlog (~0.3% peak relative error until P8.1); exact match
            # against dense op.rmatmat verifies identical transform application across paths.
            via_dense = _core.design_product(op, dense=np.hstack([design, extra]))
            np.testing.assert_allclose(both, via_dense, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(both, expected, rtol=2e-2, atol=1e-2)
            only_labels = _core.design_product(op, labels, n_levels)
            np.testing.assert_array_equal(only_labels, both[:, :11])
            np.testing.assert_array_equal(only_labels, _core.design_product(op, dense=design))
    finally:
        backed.file.close()


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("use_lazy", [False, True], ids=["raw", "lazy"])
def test_design_product_backed_thread_determinism(tmp_path, fmt, use_lazy):
    """Backed `design_product` is bitwise identical across `n_threads=1` and `n_threads=4`."""
    rng = np.random.default_rng(11)
    n_obs, n_vars = 240, 80
    dense = rng.poisson(0.8, size=(n_obs, n_vars)).astype(np.float64)
    matrix = sp.csr_matrix(dense) if fmt == "csr" else sp.csc_matrix(dense)
    path = tmp_path / f"threads_{fmt}_{use_lazy}.h5ad"
    ad.AnnData(X=matrix).write_h5ad(path)

    n_levels = [6, 9]
    labels = np.column_stack([rng.integers(0, 6, n_obs), rng.integers(-1, 8, n_obs)])
    extra = rng.normal(size=(n_obs, 4))

    op_kwargs = {"file_path": str(path), "group_path": "/X", "chunk_size": 32}
    if use_lazy:
        row_sums = dense.sum(axis=1)
        scale = np.divide(1e4, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
        op_kwargs.update(
            row_scale_factors=scale,
            apply_log1p=True,
            log_scale=float(1.0 / np.log(2.0)),
        )

    op1 = _core.create_backed_operator(**op_kwargs, n_threads=1)
    try:
        res1_labels = _core.design_product(op1, labels, n_levels)
        res1_both = _core.design_product(op1, labels, n_levels, extra)
    finally:
        _core.close_backed_operator(op1)

    op4 = _core.create_backed_operator(**op_kwargs, n_threads=4)
    try:
        res4_labels = _core.design_product(op4, labels, n_levels)
        res4_both = _core.design_product(op4, labels, n_levels, extra)
    finally:
        _core.close_backed_operator(op4)

    np.testing.assert_array_equal(res4_labels, res1_labels)
    np.testing.assert_array_equal(res4_both, res1_both)


def _misaligned(a):
    """Copy of ``a`` whose data starts one byte off its alignment."""
    buffer = np.zeros(a.nbytes + 1, dtype=np.uint8)
    out = buffer[1:].view(a.dtype).reshape(a.shape)
    out[...] = a
    assert not out.flags.aligned
    return out


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_misaligned_input_is_copied(dtype):
    # numpy used to return such arrays unconverted, and the bindings then saw a 0 x 0 matrix.
    dense = np.arange(1, 13, dtype=dtype).reshape(4, 3)
    for owned in (False, True):
        out, aliased = debug.echo_dense(_misaligned(dense), owned=owned)
        np.testing.assert_array_equal(out, dense)
        assert out.flags.aligned and not aliased

    m = sp.csr_matrix(dense)
    m.data, m.indices, m.indptr = (_misaligned(x) for x in (m.data, m.indices, m.indptr))
    out = debug.echo_sparse(m)
    np.testing.assert_array_equal(out.toarray(), dense)
    assert all(x.flags.aligned for x in (out.data, out.indices, out.indptr))


def test_action_trace_layout(counts):
    S, _ = counts
    S_r = _core.reduce_kernel_sparse(S, 6, 0, 0, 0, False)["S_r"]
    trace = _core.decomp_action(S_r, 2, 4, 50, 1e-16, 1)
    assert list(trace.keys()) == ["k_min", "k_max", "selected_cols", "C", "H", "C_stacked", "H_stacked"]
    assert (trace["k_min"], trace["k_max"]) == (2, 4)
    assert [s.shape for s in trace["selected_cols"]] == [(2,), (3,), (4,)]
    assert {s.dtype for s in trace["selected_cols"]} == {np.dtype(np.intc)}
    for k, C, H in zip(range(2, 5), trace["C"], trace["H"]):
        assert C.shape == (40, k) and H.shape == (k, 40)
        _assert_layout(C, F2)
        _assert_layout(H, F2)
    assert trace["C_stacked"].shape == (40, 9) and trace["H_stacked"].shape == (9, 40)
    _assert_layout(trace["C_stacked"], F2)
    _assert_layout(trace["H_stacked"], F2)


def test_specificity_and_grouped_layouts(counts):
    S, dense = counts
    labels = (np.arange(40) % 3).astype(np.intc)
    label_keys = {"average_profile": F2, "upper_significance": F2, "lower_significance": F2}
    _assert_dict_layout(_core.compute_feature_specificity_sparse(S, labels, 1), label_keys)
    _assert_dict_layout(_core.compute_feature_specificity_dense(dense, labels, 1), label_keys)

    H = np.random.default_rng(2).random((40, 4))
    arch_keys = {"archetypes": F2, "upper_significance": F2, "lower_significance": F2}
    _assert_dict_layout(_core.archetype_feature_specificity_sparse(S, H, 1), arch_keys)
    _assert_dict_layout(_core.archetype_feature_specificity_dense(dense, H, 1), arch_keys)

    groups = (np.arange(30) % 3 + 1).astype(np.float64)
    for name in ("sums", "means", "vars"):
        _assert_layout(getattr(_core, f"compute_grouped_{name}_sparse")(S, groups, 0), F2)
        _assert_layout(getattr(_core, f"compute_grouped_{name}_dense")(dense, groups, 0), F2)
        out = getattr(_core, f"compute_grouped_{name}_sparse2")(S, groups, 0)
        assert out.format == "csc" and out.data.dtype == np.float64 and out.indices.dtype == np.int32


# ---------------------------------------------------------------------------
# Index arrays
# ---------------------------------------------------------------------------


def test_index_array_messages_unchanged(counts, tmp_path):
    S, _ = counts
    with pytest.raises(RuntimeError, match="labels values must be non-negative; got -1"):
        _core.compute_feature_specificity_sparse(S, np.array([-1] + [0] * 39, dtype=np.intc), 1)
    with pytest.raises(RuntimeError, match="Expected a 1D array for labels"):
        _core.compute_feature_specificity_sparse(S, np.zeros((40, 1), dtype=np.intc), 1)

    path = tmp_path / "x.h5ad"
    ad.AnnData(X=S).write_h5ad(path)
    out = str(tmp_path / "y.h5ad")
    with pytest.raises(RuntimeError, match="^row_indices cannot contain negative indices$"):
        _core.h5ad_subset_matrix(str(path), "/X", out, "/X", row_indices=np.array([0, -2]))
    with pytest.raises(RuntimeError, match="^column_indices must be a 1D integer array or None$"):
        _core.h5ad_subset_matrix(str(path), "/X", out, "/X", column_indices=np.zeros((2, 2), dtype=np.int64))


def test_index_array_keeps_order_and_reads_strided_views(counts, tmp_path):
    S, dense = counts
    path = tmp_path / "x.h5ad"
    ad.AnnData(X=S).write_h5ad(path)
    rows = np.array([9, 0, 0, 3, 39, 1, 7, 2], dtype=np.int64)
    op = _core.create_backed_operator(file_path=str(path), group_path="/X")
    try:
        cols = np.arange(30, dtype=np.int64)
        got = _core.backed_take_columns(op, cols[::-1][::-1], rows[::-1].copy()[::-1])
        np.testing.assert_array_equal(got, dense[np.ix_(rows, cols)])
        stepped = np.zeros(2 * rows.size, dtype=np.int64)
        stepped[::2] = rows
        got = _core.backed_take_columns(op, cols, stepped[::2])
        np.testing.assert_array_equal(got, dense[np.ix_(rows, cols)])
    finally:
        _core.close_backed_operator(op)


def test_singleton_axis_and_empty_misaligned_views_preserve_data():
    dt = np.dtype([("tag", "u1"), ("vals", "<f8", (5,))], align=False)
    rec = np.zeros(3, dtype=dt)
    rec["vals"] = np.arange(15.0).reshape(3, 5)
    row = rec["vals"][0:1]
    assert row.shape == (1, 5) and row.strides[0] % 8 != 0
    for owned in (False, True):
        out, _ = debug.echo_dense(row, owned=owned)
        assert out.shape == (1, 5)
        np.testing.assert_array_equal(out, row)

    empty_mis = _misaligned(np.zeros((2, 5), dtype=np.float64))[:0]
    assert empty_mis.shape == (0, 5)
    for owned in (False, True):
        out, _ = debug.echo_dense(empty_mis, owned=owned)
        assert out.shape == (0, 5)


def test_debug_echo_preserves_readonly_and_spin_rejects_nonfinite():
    ro = np.arange(12.0).reshape(3, 4)
    ro.flags.writeable = False
    out, aliased = debug.echo_dense(ro)
    assert aliased and not out.flags.writeable

    m = _random_sparse("csr")
    m.data.flags.writeable = False
    m.indices.flags.writeable = False
    m.indptr.flags.writeable = False
    sm = debug.echo_sparse(m)
    assert not sm.data.flags.writeable and not sm.indices.flags.writeable and not sm.indptr.flags.writeable

    for bad in (float("inf"), float("-inf"), float("nan"), -0.1):
        with pytest.raises(ValueError):
            debug.spin_parallel(bad, 1)


def test_sparse_validates_corrupt_canonical_and_unpruned_buffers():
    m = _random_sparse("csr")
    m.sum_duplicates()

    bad = m.copy()
    bad.sum_duplicates()
    bad.indices[0] = 999999
    assert bad.has_canonical_format
    with pytest.raises(ValueError, match="out of range"):
        debug.echo_sparse(bad)

    neg = m.copy()
    neg.sum_duplicates()
    neg.indices[0] = -1
    assert neg.has_canonical_format
    with pytest.raises(ValueError, match="out of range"):
        debug.echo_sparse(neg)

    # Lying has_canonical_format=True with unsorted row indices falls back cleanly to canonicalize.
    unsorted = m.copy()
    unsorted.sum_duplicates()
    for row in range(unsorted.shape[0]):
        s, e = unsorted.indptr[row], unsorted.indptr[row + 1]
        if e - s >= 2:
            expected_unsorted = unsorted.toarray()
            unsorted.indices[s], unsorted.indices[s + 1] = unsorted.indices[s + 1], unsorted.indices[s]
            unsorted.data[s], unsorted.data[s + 1] = unsorted.data[s + 1], unsorted.data[s]
            assert unsorted.has_canonical_format
            np.testing.assert_array_equal(debug.echo_sparse(unsorted).toarray(), expected_unsorted)
            break

    bad_start = _noncanonical("csr")
    bad_start.indptr = bad_start.indptr + 1
    bad_start.data = np.append(bad_start.data, 1.0)
    bad_start.indices = np.append(bad_start.indices, 0)
    with pytest.raises(ValueError, match=r"indptr\[0\] must be 0"):
        debug.echo_sparse(bad_start)

    # Valid unpruned SciPy CSR (extra tail capacity beyond indptr[-1]) is accepted zero-copy.
    unpruned = m.copy()
    expected = unpruned.toarray()
    unpruned.data = np.concatenate([unpruned.data, [42.0, 99.0]])
    unpruned.indices = np.concatenate([unpruned.indices, [0, 0]])
    got = debug.echo_sparse(unpruned)
    np.testing.assert_array_equal(got.toarray(), expected)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_large_matrices_are_checked_in_every_part(fmt, index_dtype):
    """The check of a matrix marked canonical runs in tasks of 2^18 entries; errors in any of them count."""
    outer, inner, per_slice = 3000, 5000, 400  # 1.2M entries
    rng = np.random.default_rng(0)
    indices = (np.arange(per_slice) * 12 + rng.integers(0, 12, size=(outer, per_slice))).ravel()
    indptr = np.arange(0, outer * per_slice + 1, per_slice)
    shape = (outer, inner) if fmt == "csr" else (inner, outer)

    def matrix(edit=lambda indices, indptr: None):
        i, p = indices.astype(index_dtype), indptr.astype(index_dtype)
        edit(i, p)
        m = SPARSE_CLASSES[fmt, False](shape)
        m.data, m.indices, m.indptr = np.ones(i.size), i, p
        m.has_canonical_format = True
        return m

    good = matrix()
    assert _shares_all(debug.echo_sparse(good), good)
    for q in (0, outer // 2, outer - 1):
        at = q * per_slice

        def out_of_range(i, p):
            i[at + per_slice - 1] = inner

        def swapped(i, p):
            i[at], i[at + 1] = i[at + 1], i[at]

        def decreasing(i, p):
            p[max(q, 1)] = p[max(q, 1) + 1] + 1 if q < outer - 1 else p[q - 1] - 1

        with pytest.raises(ValueError, match="out of range"):
            debug.echo_sparse(matrix(out_of_range))
        with pytest.raises(ValueError, match="non-decreasing"):
            debug.echo_sparse(matrix(decreasing))
        got = debug.echo_sparse(matrix(swapped))
        assert not np.shares_memory(got.indices, good.indices)
        _assert_same_arrays(got, good)
