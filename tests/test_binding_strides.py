"""Non-contiguous NumPy views passed to ``_core`` give the contiguous-copy result.

Each input is passed as a reversed (negative-stride) view and as a step-2 view
over interleaved filler values. Inputs keep the dtype the binding expects, so
pybind11 does not convert (and silently copy) them on the way in.
"""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from actionet import _core

VIEWS = ("reversed", "step2")


def _view(values, kind, filler):
    """A non-contiguous view whose logical contents equal ``values``.

    ``reversed`` flips the first axis; ``step2`` takes every other entry of the
    last axis, with ``filler`` in the skipped slots.
    """
    values = np.asarray(values)
    if kind == "reversed":
        view = np.ascontiguousarray(values[::-1])[::-1]
    else:
        base = np.full(values.shape[:-1] + (2 * values.shape[-1],), filler, dtype=values.dtype)
        base[..., ::2] = values
        view = base[..., ::2]
    assert not view.flags.c_contiguous
    assert view.dtype == values.dtype and np.array_equal(view, values)
    return view


def _assert_dicts_equal(got, expected):
    assert got.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(np.asarray(got[key]), np.asarray(expected[key]), err_msg=key)


def _clustered_graph(n=18, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.arange(n) * 3 // n
    same = labels[:, None] == labels[None, :]
    upper = np.triu(rng.random((n, n)) < np.where(same, 0.8, 0.08), k=1)
    weights = np.triu(rng.uniform(0.5, 1.5, (n, n)), k=1) * upper
    return sp.csr_matrix(weights + weights.T), labels


# ---------------------------------------------------------------------------
# Backed operators: row_scale_factors and backed_take_columns indices
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=["csr", "csc", "dense"])
def backed_file(request, tmp_path_factory):
    rng = np.random.default_rng(3)
    X = rng.random((40, 12)) * 4.0
    X[X < 2.5] = 0.0
    stored = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": np.asarray}[request.param](X)
    path = tmp_path_factory.mktemp("strides") / f"x_{request.param}.h5ad"
    ad.AnnData(X=stored).write_h5ad(path)
    return str(path), X


def _take_columns(path, cols, row_indices=None, prefer_sparse=False, **op_kwargs):
    op = _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=7, **op_kwargs)
    try:
        out = _core.backed_take_columns(op, cols, row_indices=row_indices, prefer_sparse=prefer_sparse)
    finally:
        _core.close_backed_operator(op)
    return out.toarray() if sp.issparse(out) else np.asarray(out)


@pytest.mark.parametrize("kind", VIEWS)
def test_row_scale_factors_view(backed_file, kind):
    path, X = backed_file
    scale = 1.0 + np.arange(X.shape[0]) / X.shape[0]
    cols = np.arange(X.shape[1], dtype=np.int64)
    expected = _take_columns(path, cols, row_scale_factors=scale.copy())
    np.testing.assert_allclose(expected, X * scale[:, None], rtol=1e-12)
    got = _take_columns(path, cols, row_scale_factors=_view(scale, kind, 1e3))
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("prefer_sparse", [False, True], ids=["dense_out", "sparse_out"])
@pytest.mark.parametrize("kind", VIEWS)
def test_backed_take_columns_index_views(backed_file, kind, prefer_sparse):
    path, X = backed_file
    cols = np.array([3, 0, 7, 7, 11, 5], dtype=np.int64)
    rows = np.array([39, 2, 2, 17, 0], dtype=np.int64)
    expected = _take_columns(path, cols, rows, prefer_sparse)
    np.testing.assert_array_equal(expected, X[np.ix_(rows, cols)])
    got = _take_columns(path, _view(cols, kind, 1), rows, prefer_sparse)
    np.testing.assert_array_equal(got, expected)
    got = _take_columns(path, cols, _view(rows, kind, 1), prefer_sparse)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------------
# Layout: per-vertex ai/aj weights and initial coordinates
# ---------------------------------------------------------------------------


def _ring_graph(n):
    rows = np.arange(n)
    cols = (rows + 1) % n
    upper = sp.csr_matrix((np.ones(n), (rows, cols)), shape=(n, n))
    return (upper + upper.T).tocsr()


@pytest.mark.requires_uwot
@pytest.mark.parametrize("kind", VIEWS)
def test_layout_vertex_weight_and_init_views(kind):
    n = 12
    G = _ring_graph(n)
    init = np.random.default_rng(11).normal(size=(n, 3))
    ai = np.linspace(0.1, 1.0, n)
    aj = np.linspace(0.2, 1.1, n)
    kwargs = dict(method="leopold2", n_components=2, n_epochs=20, seed=1, thread_no=1,
                  verbose=False, rng_type="deterministic")

    expected = np.asarray(_core.layout_network(G, init, ai=ai, aj=aj, **kwargs))
    got = _core.layout_network(G, init, ai=_view(ai, kind, 5.0), aj=_view(aj, kind, 5.0), **kwargs)
    np.testing.assert_array_equal(got, expected)
    got = _core.layout_network(G, _view(init, kind, 5.0), ai=ai, aj=aj, **kwargs)
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------------
# Singular values: perturbed_svd and reduce_kernel_from_svd (1-D, Nx1, 1xN)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def svd_inputs():
    rng = np.random.default_rng(5)
    S = rng.random((40, 25))
    svd = _core.run_svd(S, 5, 0, 0, 1, False)
    A = rng.random((40, 2))
    B = rng.random((25, 2))
    return S, svd["u"], np.asarray(svd["d"]).copy(), svd["v"], A, B


def _sigma_forms(d, kind):
    """1-D, Nx1 and 1xN non-contiguous views of ``d``."""
    flat = _view(d, kind, 1e3)
    if kind == "reversed":
        col = _view(d.reshape(-1, 1), kind, 1e3)
        row = np.ascontiguousarray(d[::-1]).reshape(1, -1)[:, ::-1]
    else:
        base = np.full((d.size, 2), 1e3)
        base[:, 0] = d
        col = base[:, :1]
        row = _view(d.reshape(1, -1), kind, 1e3)
    for arr in (col, row):
        assert not arr.flags.c_contiguous and np.array_equal(arr.ravel(), d)
    return {"1d": flat, "Nx1": col, "1xN": row}


@pytest.mark.parametrize("kind", VIEWS)
def test_perturbed_svd_views(svd_inputs, kind):
    _, u, d, v, A, B = svd_inputs
    expected = _core.perturbed_svd(u, d, v, A, B)
    _assert_dicts_equal(_core.perturbed_svd(u, _view(d, kind, 1e3), v, A, B), expected)
    _assert_dicts_equal(_core.perturbed_svd(_view(u, kind, 1e3), d, v, A, B), expected)


@pytest.mark.parametrize("form", ["1d", "Nx1", "1xN"])
@pytest.mark.parametrize("kind", VIEWS)
def test_reduce_kernel_from_svd_sigma_views(svd_inputs, kind, form):
    S, u, d, v, _, _ = svd_inputs
    expected = _core.reduce_kernel_from_svd(S, u, d, v, False)
    got = _core.reduce_kernel_from_svd(S, u, _sigma_forms(d, kind)[form], v, False)
    _assert_dicts_equal(got, expected)


# ---------------------------------------------------------------------------
# Integer label/index readers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", VIEWS)
def test_guide_threshold_status_view(kind):
    n = 6
    weights = np.tile([0.7, 0.3], (n, 1))
    means = np.column_stack([np.zeros(n), np.linspace(1.0, 3.0, n)])
    sigma = np.full(n, 0.4)
    status = np.array([0, 1, 0, 2, 0, 3], dtype=np.int32)
    for derive in (_core.derive_guide_thresholds_quantile, _core.derive_guide_thresholds_equal_density):
        expected = derive(weights, means, sigma, status)
        assert np.isnan(expected["background"][1]) and not np.isnan(expected["background"][0])
        _assert_dicts_equal(derive(weights, means, sigma, _view(status, kind, 0)), expected)


@pytest.mark.parametrize("kind", VIEWS)
def test_lpa_fixed_labels_view(kind):
    G, labels = _clustered_graph()
    fixed = np.array([1, 2, 8], dtype=np.intc)
    initial = labels.astype(np.float64)
    initial[fixed] = 2.0
    expected = _core.run_lpa(G, initial, 1.0, 3, 0.0, fixed, 1)
    unfixed = _core.run_lpa(G, initial, 1.0, 3, 0.0, None, 1)
    assert not np.array_equal(expected, unfixed)
    got = _core.run_lpa(G, initial, 1.0, 3, 0.0, _view(fixed, kind, 0), 1)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("kind", VIEWS)
def test_feature_specificity_labels_view(kind):
    rng = np.random.default_rng(9)
    S = sp.random(30, 15, density=0.4, random_state=rng, format="csr") * 5.0
    labels = (np.arange(30) % 3).astype(np.intc)
    expected = _core.compute_feature_specificity_sparse(S, labels, 1)
    _assert_dicts_equal(_core.compute_feature_specificity_sparse(S, _view(labels, kind, 0), 1), expected)


@pytest.mark.parametrize("kind", VIEWS)
def test_archetype_centrality_assignments_view(kind):
    G, labels = _clustered_graph()
    assignments = labels.astype(np.intc)
    expected = _core.compute_archetype_centrality(G, assignments)
    got = _core.compute_archetype_centrality(G, _view(assignments, kind, 0))
    np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------------
# SciPy sparse inputs whose data array is a view
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", VIEWS)
def test_sparse_input_with_strided_data(kind):
    rng = np.random.default_rng(4)
    M = sp.random(20, 10, density=0.3, random_state=rng, format="csc")
    strided = sp.csc_matrix((_view(M.data, kind, 1e3), M.indices, M.indptr), shape=M.shape)
    assert not strided.data.flags.c_contiguous
    expected = _core.normalize_matrix_sparse(M, 1, 0)
    got = _core.normalize_matrix_sparse(strided, 1, 0)
    np.testing.assert_array_equal(got.toarray(), expected.toarray())
