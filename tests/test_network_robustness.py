"""Network entry points: backed input, zero-copy graph access, Ctrl-C and thread-count independence."""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an


def _adata(n=60, seed=0):
    rng = np.random.default_rng(seed)
    G = sp.random(n, n, density=0.2, format="csr", random_state=seed)
    G = (G + G.T).tocsr()
    G.setdiag(0)
    G.eliminate_zeros()
    adata = ad.AnnData(np.zeros((n, 3), dtype=np.float32))
    adata.obsm["H_stacked"] = rng.random((n, 6))
    adata.obsm["H_merged"] = rng.random((n, 4))
    adata.obsm["action"] = rng.random((n, 5))
    adata.obsp["actionet"] = G
    adata.obs["label"] = np.arange(n) % 3
    return adata


ENTRY_POINTS = {
    "build_network": lambda a: an.build_network(a, inplace=False),
    "compute_network_diffusion": lambda a: an.compute_network_diffusion(a, "H_merged", inplace=False),
    "compute_network_centrality": lambda a: an.compute_network_centrality(a, inplace=False),
    "run_label_propagation": lambda a: an.run_label_propagation(a, "label", inplace=False),
    "cluster_network": lambda a: an.cluster_network(a, inplace=False),
    "layout_network": lambda a: an.layout_network(a, initial_coords="H_merged", inplace=False),
    "run_actionet": lambda a: an.run_actionet(a, inplace=False),
}


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_backed_inplace_false_raises_before_computing(name, tmp_path, monkeypatch):
    path = tmp_path / "a.h5ad"
    _adata().write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")

    from actionet import _core

    def fail(*args, **kwargs):
        raise AssertionError("the computation started")

    for fn in ("build_network", "compute_network_diffusion", "compute_coreness", "run_lpa", "layout_network",
               "run_action"):
        monkeypatch.setattr(_core, fn, fail)
    with pytest.raises(ValueError, match=rf"{name}\(inplace=False\) does not support backed AnnData"):
        ENTRY_POINTS[name](backed)


def test_backed_return_raw_ignores_inplace(tmp_path):
    path = tmp_path / "a.h5ad"
    _adata().write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")
    out = an.compute_network_diffusion(backed, "H_merged", return_raw=True, inplace=False)
    assert out.shape == (60, 4)


# Centrality ------------------------------------------------------------------------------------


def _induced_coreness(G, mask):
    """Coreness within the subgraph of ``mask``, by repeated removal (symmetric graphs)."""
    A = (G.toarray() != 0) & mask[:, None] & mask[None, :]
    core = np.zeros(len(mask), dtype=int)
    alive, k = mask.copy(), 0
    while alive.any():
        low = alive & (A[:, alive].sum(axis=1) <= k)
        if low.any():
            core[low] = k
            alive &= ~low
        else:
            k += 1
    return core


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_centrality_against_a_direct_computation(fmt, dtype):
    from actionet import _core

    G = _adata(n=90, seed=3).obsp["actionet"].asformat(fmt).astype(dtype)
    np.testing.assert_array_equal(_core.compute_coreness(G), _induced_coreness(G, np.ones(90, dtype=bool)))

    labels = np.random.default_rng(1).integers(0, 5, 90).astype(np.int32)
    expected = np.zeros(90)
    for label in range(5):
        mask = labels == label
        core = _induced_coreness(G, mask)[mask]
        sd = core.std(ddof=1)
        expected[mask] = core / (sd if sd > 0 else 1.0)
    for threads in (1, 4, 8):
        out = _core.compute_archetype_centrality(G, labels, thread_no=threads)
        np.testing.assert_allclose(out, expected, rtol=1e-14)
        np.testing.assert_array_equal(out, _core.compute_archetype_centrality(G, labels, thread_no=1))


def test_centrality_does_not_copy_the_graph():
    from actionet import _core

    G = _adata(n=200).obsp["actionet"]
    _core._debug.marshal_stats(reset=True)
    _core.compute_coreness(G)
    _core.compute_archetype_centrality(G, np.zeros(200, dtype=np.int32))
    assert _core._debug.marshal_stats()["bytes_copied"] <= 200 * 8


def test_centrality_rejects_a_rectangular_graph():
    from actionet import _core

    with pytest.raises(ValueError, match="must be square"):
        _core.compute_coreness(sp.csr_matrix((5, 4)))


# Diffusion -------------------------------------------------------------------------------------


def _with_isolated_nodes(G):
    G = G.tolil()
    G[[4, 17], :] = 0
    G[:, [4, 17]] = 0
    G = G.tocsr()
    G.eliminate_zeros()
    G.sort_indices()
    return G


def _reference_diffusion(G, X0, alpha, n_iter, norm_method):
    """Power iteration on the dense transition matrix."""
    A = G.toarray()
    n = len(A)
    cols, rows = A.sum(axis=0), A.sum(axis=1)
    inv = lambda s: np.divide(1.0, s, out=np.ones_like(s), where=s != 0)  # noqa: E731
    if norm_method == 0:
        P = A * inv(cols)[None, :] + np.diag((cols == 0).astype(float))
    elif norm_method == 1:
        P = A * inv(rows)[:, None] + np.diag((rows == 0).astype(float))
    else:
        P = A * np.sqrt(inv(rows))[:, None] * np.sqrt(inv(cols))[None, :]
    start = X0 / X0.sum(axis=0)
    teleport = np.where(cols > 0, 1 - alpha, 1.0) / n
    X = start.copy()
    for _ in range(n_iter):
        X = alpha * P @ X + start * n * (teleport @ X)
    return X


@pytest.mark.parametrize("norm_method", [0, 1, 2])
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_diffusion_against_a_dense_reference(norm_method, fmt):
    from actionet import _core

    G = _with_isolated_nodes(_adata(n=80, seed=5).obsp["actionet"])
    X0 = np.random.default_rng(2).random((80, 6))
    expected = _reference_diffusion(G, X0, 0.85, 5, norm_method)
    for graph in (G.asformat(fmt), G.asformat(fmt).astype(np.float32)):
        out = _core.compute_network_diffusion(graph, X0, 0.85, 5, 2, False, norm_method, 1e-8)
        assert out.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(out, expected, rtol=1e-12 if graph.dtype == np.float64 else 1e-6)


@pytest.mark.parametrize("approx", [True, False])
def test_diffusion_does_not_depend_on_threads_or_layout(approx):
    from actionet import _core

    rng = np.random.default_rng(3)
    n = 9001  # more than two blocks of cells
    G = sp.random(n, n, density=0.002, format="csr", random_state=1)
    G = (G + G.T).tocsr()
    X0 = rng.random((n, 5))
    run = lambda x, threads: _core.compute_network_diffusion(G, x, 0.85, 5, threads, approx, 0, 1e-8)  # noqa: E731
    expected = run(X0, 1)
    for threads in (2, 4, 8):
        np.testing.assert_array_equal(run(X0, threads), expected)
    padded = np.zeros((n, 10))
    padded[:, ::2] = X0
    for same in (np.asfortranarray(X0), padded[:, ::2]):
        np.testing.assert_array_equal(run(same, 4), expected)


def test_diffusion_stops_at_the_same_iteration_for_every_thread_count():
    from actionet import _core

    G = _adata(n=5000, seed=7).obsp["actionet"][:, :]
    X0 = np.random.default_rng(3).random((5000, 3))
    runs = [_core.compute_network_diffusion(G, X0, 0.5, 200, t, True, 0, 1e-6) for t in (1, 3, 8)]
    np.testing.assert_array_equal(runs[0], runs[1])
    np.testing.assert_array_equal(runs[0], runs[2])


def test_diffusion_copies_neither_graph_nor_scores():
    from actionet import _core

    adata = _adata(n=300)
    _core._debug.marshal_stats(reset=True)
    an.compute_network_diffusion(adata, "H_merged", return_raw=True)
    assert _core._debug.marshal_stats()["bytes_copied"] == 0


def test_diffusion_rejects_bad_input():
    from actionet import _core

    G = _adata().obsp["actionet"]
    with pytest.raises(ValueError, match="59 rows, but the graph has 60 nodes"):
        _core.compute_network_diffusion(G, np.ones((59, 2)))
    with pytest.raises(ValueError, match="must be square"):
        _core.compute_network_diffusion(G[:50], np.ones((50, 2)))
    with pytest.raises(ValueError, match="norm_method"):
        _core.compute_network_diffusion(G, np.ones((60, 2)), norm_method=3)
    with pytest.raises(ValueError, match="alpha"):
        _core.compute_network_diffusion(G, np.ones((60, 2)), alpha=1.5)


# build_network input and output ----------------------------------------------------------------


@pytest.mark.parametrize("metric", ["jsd", "l2", "ip"])
@pytest.mark.parametrize("algorithm", ["knn", "k*nn"])
def test_graph_does_not_depend_on_input_dtype_or_layout(metric, algorithm):
    from actionet import _core

    H = np.random.default_rng(0).random((400, 9)).astype(np.float32)
    build = lambda X: _core.build_network(X, algorithm, metric, thread_no=1)  # noqa: E731
    expected = build(H)
    padded = np.zeros((400, 18), dtype=np.float32)
    padded[:, ::2] = H
    for X in (H.astype(np.float64), np.asfortranarray(H), padded[:, ::2], H.astype(">f4")):
        G = build(X)
        for part in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(G, part), getattr(expected, part))
    integers = np.random.default_rng(1).integers(0, 9, (50, 4))
    np.testing.assert_array_equal(build(integers).toarray(), build(integers.astype(np.float32)).toarray())


def test_graph_is_float32_and_handed_over_without_a_copy():
    from actionet import _core

    H = np.random.default_rng(0).random((500, 8))
    _core._debug.marshal_stats(reset=True)
    G = _core.build_network(H, thread_no=2)
    assert _core._debug.marshal_stats()["bytes_copied"] == 501 * 4  # the row pointers
    assert isinstance(G, sp.csr_matrix)
    assert (G.data.dtype, G.indices.dtype, G.indptr.dtype) == (np.float32, np.int32, np.int32)
    assert G.data.flags.writeable and G.indices.flags.writeable
    # The flags are set, not computed: check them.
    fresh = sp.csr_matrix((G.data.copy(), G.indices.copy(), G.indptr.copy()), shape=G.shape)
    assert G.has_canonical_format and fresh.has_canonical_format
    assert abs(G - G.T).max() == 0
    del H
    G.data *= 2  # the buffers belong to the matrix
    assert np.isfinite(G.sum())


def test_empty_and_tiny_graphs():
    from actionet import _core

    for n in (0, 1, 2, 3):
        for algorithm in ("knn", "k*nn"):
            G = _core.build_network(np.random.default_rng(n).random((n, 4)), algorithm, k=2)
            assert G.shape == (n, n) and G.dtype == np.float32


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e300])
def test_values_that_are_not_finite_as_float32_raise(bad):
    adata = _adata()
    adata.obsm["H_stacked"][7, 2] = bad
    with pytest.raises(ValueError, match=r"obsm\['H_stacked'\] contains NaN or Inf values"):
        an.build_network(adata)


def test_consumers_give_the_same_results_for_float32_and_float64_weights():
    from actionet import _core

    G = _core.build_network(np.random.default_rng(3).random((300, 8)), thread_no=1)
    wide = G.astype(np.float64)
    X0 = np.random.default_rng(4).random((300, 3))
    labels = (np.arange(300) % 4).astype(np.int32)
    for f in (
        lambda g: _core.compute_network_diffusion(g, X0, approx=True),
        lambda g: _core.compute_archetype_centrality(g, labels),
        lambda g: _core.run_lpa(g, labels.astype(float)),
        lambda g: _core.normalize_graph(g, 1).toarray(),
    ):
        np.testing.assert_array_equal(f(G), f(wide))


# Determinism and messages -----------------------------------------------------------------------


@pytest.mark.parametrize("algorithm", ["knn", "k*nn"])
def test_deterministic_network_is_the_same_for_every_thread_count(algorithm):
    H = np.random.default_rng(5).random((3000, 8))
    adata = ad.AnnData(np.zeros((3000, 1), dtype=np.float32), obsm={"H_stacked": H})
    an.build_network(adata, algorithm=algorithm, n_threads=1, key_added="one")
    expected = adata.obsp["one"]
    for threads in (2, 8, 8):
        an.build_network(adata, algorithm=algorithm, n_threads=threads, deterministic=True)
        G = adata.obsp["actionet"]
        for part in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(G, part), getattr(expected, part))


@pytest.fixture
def pipeline_input():
    rng = np.random.default_rng(6)
    adata = ad.AnnData(np.zeros((200, 1), dtype=np.float32))
    adata.obsm["action"] = rng.normal(size=(200, 6)) + 3 * (np.arange(200) % 3 == 0)[:, None]
    return adata


def test_run_actionet_is_silent_without_verbose(pipeline_input, capfd):
    an.run_actionet(pipeline_input, k_max=4, layout_epochs=5, n_threads=2, verbose=False)
    captured = capfd.readouterr()
    assert captured.out == ""
    # The layout core prints this line whatever `verbose` is. PL replaces that code.
    assert set(captured.err.splitlines()) <= {"Optimization finished"}


def test_run_actionet_messages(pipeline_input, capfd, monkeypatch):
    import logging

    # pytest's own handlers count as configured logging.
    monkeypatch.setattr(logging.getLogger(), "handlers", [])
    an.run_actionet(pipeline_input, k_max=4, layout_epochs=5, n_threads=2)
    out = capfd.readouterr().out
    for message in ("Running ACTION decomposition...", "Pruning ", "Building network...", "Building adaptive network",
                    "Computing network centrality...", "Computing archetype footprints via diffusion...",
                    "Computing 2D UMAP layout...", "Computing 3D UMAP layout...", "Computing node colors..."):
        assert message in out, message


def test_messages_go_to_configured_logging_instead_of_stdout(capsys, caplog):
    import logging

    from actionet._progress import report_progress

    with caplog.at_level(logging.INFO):
        report_progress("a message")
        report_progress("not this one", verbose=False)
    assert [r.message for r in caplog.records if r.name == "actionet.progress"] == ["a message"]
    assert capsys.readouterr().out == ""


def test_run_actionet_deterministic_network(pipeline_input):
    networks = []
    for threads in (1, 4):
        adata = pipeline_input.copy()
        an.run_actionet(adata, k_max=4, layout_epochs=5, n_threads=threads, network_deterministic=True, verbose=False)
        networks.append(adata.obsp["actionet"])
    np.testing.assert_array_equal(networks[0].indices, networks[1].indices)
    np.testing.assert_array_equal(networks[0].data, networks[1].data)
