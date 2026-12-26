"""Core entry points leave the caller's arrays untouched (P3.7).

The C++ functions behind these bindings take their array inputs by const
reference, so a binding may alias numpy memory into them instead of copying.
Whether a binding aliases or copies, every numpy/scipy input must be bitwise
unchanged after the call, and no result may share memory with an input.

``normalizeGraph``, ``normalizeMatrix`` and ``scaleMatrix`` modify their
argument in place by design; their bindings must keep passing an owned copy,
which the last tests check.
"""

import hashlib

import numpy as np
import pytest
import scipy.sparse as sp

from actionet import _core

N_CELLS, N_GENES = 40, 25
DIFFUSION_KW = dict(norm_method=2, alpha=0.85, max_it=3, approx=False, thread_no=1)


@pytest.fixture(params=["csr", "csc"])
def fmt(request):
    return request.param


@pytest.fixture(params=["C", "F"])
def order(request):
    return request.param


def _dense(a, order):
    return np.array(a, dtype=np.float64, order=order)


def _graph(fmt, seed=0):
    """Symmetric non-negative graph with an empty diagonal."""
    rng = np.random.default_rng(seed)
    upper = sp.triu(sp.random(N_CELLS, N_CELLS, density=0.15, random_state=rng), k=1)
    return (upper + upper.T).asformat(fmt)


def _expression(fmt, seed=1):
    """Cells x genes counts."""
    rng = np.random.default_rng(seed)
    return sp.csr_matrix(rng.poisson(0.8, size=(N_CELLS, N_GENES)).astype(np.float64)).asformat(fmt)


def _markers(fmt, seed=2):
    """Genes x labels weights, five markers per label."""
    rng = np.random.default_rng(seed)
    X = np.zeros((N_GENES, 3))
    for label in range(3):
        X[5 * label : 5 * label + 5, label] = rng.uniform(0.5, 1.5, size=5)
    return sp.csr_matrix(X).asformat(fmt)


def _buffers(x):
    """numpy buffers of an array, a sparse matrix, or a dict/list/tuple of them."""
    if sp.issparse(x):
        return [x.data, x.indices, x.indptr]
    if isinstance(x, np.ndarray):
        return [x]
    if isinstance(x, dict):
        x = list(x.values())
    if isinstance(x, (list, tuple)):
        return [b for item in x for b in _buffers(item)]
    return []


def _checksums(buffers):
    return [
        (b.dtype.str, b.shape, hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest())
        for b in buffers
    ]


def _call_and_check(fn, *args, **kwargs):
    """Call ``fn`` and assert that its array inputs are unchanged and not aliased by the result."""
    inputs = [a for a in (*args, *kwargs.values()) if sp.issparse(a) or isinstance(a, np.ndarray)]
    buffers = _buffers(inputs)
    saved = [b.copy() for b in buffers]
    assert not any(np.shares_memory(b, s) for b, s in zip(buffers, saved))
    before = _checksums(buffers)

    out = fn(*args, **kwargs)

    # Re-read the buffers so a rebound .data/.indices/.indptr is caught too.
    after_buffers = _buffers(inputs)
    assert _checksums(after_buffers) == before, f"{fn.__name__} modified an input"
    for b, s in zip(after_buffers, saved):
        np.testing.assert_array_equal(b, s)
    for o in _buffers(out):
        for b in after_buffers:
            assert not np.shares_memory(o, b), f"{fn.__name__} returned a view of an input"
    return out


def _reduction_prior(S, order):
    """(old_S_r, old_U, old_A, old_B, old_sigma) from a sparse kernel reduction."""
    red = _core.reduce_kernel_sparse(S, k=5, svd_alg=0, seed=0, verbose=False)
    mats = [_dense(red[key], order) for key in ("S_r", "U", "A", "B")]
    return (*mats, np.array(red["sigma"], dtype=np.float64))


def test_layout_network(fmt, order):
    G = _graph(fmt)
    init = _dense(np.random.default_rng(3).standard_normal((N_CELLS, 3)), order)
    coords = _call_and_check(
        _core.layout_network, G, init, n_components=2, n_epochs=10, seed=0, thread_no=1, verbose=False
    )
    assert coords.shape == (N_CELLS, 2)


def test_coreness_and_archetype_centrality(fmt):
    G = _graph(fmt)
    _call_and_check(_core.compute_coreness, G)
    assignments = (np.arange(N_CELLS) % 4).astype(np.int32)
    _call_and_check(_core.compute_archetype_centrality, G, assignments)


def test_coreness_noncanonical_input():
    G = _graph("csr")
    data, indices, indptr = G.data.copy(), G.indices.copy(), G.indptr.copy()
    for row in range(N_CELLS):
        lo, hi = indptr[row], indptr[row + 1]
        data[lo:hi] = data[lo:hi][::-1]
        indices[lo:hi] = indices[lo:hi][::-1]
    unsorted = sp.csr_matrix((data, indices, indptr), shape=G.shape)
    assert not unsorted.has_sorted_indices
    core = _call_and_check(_core.compute_coreness, unsorted)
    np.testing.assert_array_equal(core, _core.compute_coreness(G))


def test_feature_stats(fmt):
    G, S, X = _graph(fmt), _expression(fmt), _markers(fmt)
    _call_and_check(_core.compute_feature_stats, G, S, X, **DIFFUSION_KW)
    _call_and_check(_core.compute_feature_stats_vision, G, S, X, **DIFFUSION_KW)
    _call_and_check(_core.annotate_cells_actionet_fused, G, S, X, enrichment_norm_method=1, **DIFFUSION_KW)


def test_feature_stats_vision_from_stats(fmt, order):
    G, S, X = _graph(fmt), _expression(fmt), _markers(fmt)
    S_dense = S.toarray()
    stats = _dense((S @ X).toarray(), order)
    mu = S_dense.mean(axis=1)
    sigma_sq = S_dense.var(axis=1, ddof=1)
    _call_and_check(_core.compute_feature_stats_vision_from_stats, G, stats, mu, sigma_sq, X, **DIFFUSION_KW)
    _call_and_check(
        _core.annotate_cells_vision_fused, G, stats, mu, sigma_sq, X, enrichment_norm_method=1, **DIFFUSION_KW
    )


def test_reduce_kernel(fmt, order):
    S = _expression(fmt)
    kw = dict(k=5, svd_alg=0, max_it=0, seed=0, verbose=False)
    _call_and_check(_core.reduce_kernel_sparse, S, **kw)
    _call_and_check(_core.reduce_kernel_dense, _dense(S.toarray(), order), **kw)


def test_orthogonalization(fmt, order):
    S = _expression(fmt)
    S_dense = _dense(S.toarray(), order)
    prior = _reduction_prior(S, order)
    labels = (np.arange(N_CELLS) % 2).astype(np.int64)
    design = _dense(np.eye(2)[labels], order)
    basal = _dense(np.random.default_rng(4).random((N_GENES, 1)), order)

    _call_and_check(_core.orthogonalize_batch_effect_sparse, S, *prior, design)
    _call_and_check(_core.orthogonalize_batch_effect_dense, S_dense, *prior, design)
    _call_and_check(_core.orthogonalize_basal_sparse, S, *prior, basal)
    _call_and_check(_core.orthogonalize_basal_dense, S_dense, *prior, basal)
    _call_and_check(_core.orthogonalize_batch_effect_sparse_labels, S, *prior, labels, 2)


def test_action(order):
    rng = np.random.default_rng(6)
    S_r = _dense(rng.dirichlet(np.ones(5), size=N_CELLS), order)
    A = _dense(rng.standard_normal((6, 9)), order)
    B = _dense(rng.standard_normal((6, 4)), order)

    _call_and_check(_core.run_spa, A, 3)
    _call_and_check(_core.run_simplex_regression, A, B)
    _call_and_check(_core.run_aa, A, _dense(A[:, :3], order), 5)
    trace = _call_and_check(_core.decomp_action, S_r, 2, 4, 10, 1e-16, 2)
    C, H = _dense(trace["C_stacked"], order), _dense(trace["H_stacked"], order)
    _call_and_check(_core.collect_archetypes, C, H, -3.0, 1)
    _call_and_check(_core.merge_archetypes, S_r, C, H, 2)
    _call_and_check(_core.run_action, S_r, 2, 4, 10, 1e-16, -3.0, 1, 2)


def test_mwm_hungarian(order):
    rng = np.random.default_rng(5)
    W = _dense(rng.random((6, 5)) * (rng.random((6, 5)) < 0.7), order)
    matched = _call_and_check(_core.mwm_hungarian, W)
    assert matched.shape == W.shape


def test_in_place_graph_normalization_gets_owned_copy(fmt):
    G = _graph(fmt)
    Gn = _call_and_check(_core.normalize_graph, G, norm_method=0)
    Gn2, col_sums = _call_and_check(_core.normalize_graph_with_col_sums, G, norm_method=2)
    assert not np.array_equal(Gn.toarray(), G.toarray())
    assert not np.array_equal(Gn2.toarray(), G.toarray())
    np.testing.assert_allclose(col_sums, np.asarray(G.sum(axis=0)).ravel())


def test_in_place_matrix_transforms_get_owned_copy(fmt, order):
    S = _expression(fmt)
    S_dense = _dense(S.toarray() + 1.0, order)
    v = np.linspace(0.5, 2.0, N_GENES)
    _call_and_check(_core.normalize_matrix_dense, S_dense, p=1, dim=0)
    _call_and_check(_core.normalize_matrix_sparse, S, p=1, dim=0)
    _call_and_check(_core.scale_matrix_dense, S_dense, v, dim=0)
    _call_and_check(_core.scale_matrix_sparse, S, v, dim=0)
