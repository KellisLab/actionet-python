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
    "run_action": lambda a: an.run_action(a, inplace=False),
    "run_actionet": lambda a: an.run_actionet(a, inplace=False),
    "compute_feature_specificity": lambda a: an.compute_feature_specificity(a, "label", inplace=False),
    "compute_archetype_feature_specificity": lambda a: an.compute_archetype_feature_specificity(
        a, "H_merged", inplace=False
    ),
}


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_backed_inplace_false_raises_before_computing(name, tmp_path, monkeypatch):
    path = tmp_path / "a.h5ad"
    _adata().write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")
    try:
        from actionet import _core

        def fail(*args, **kwargs):
            raise AssertionError("the computation started")

        for fn in (
            "build_network",
            "compute_network_diffusion",
            "compute_coreness",
            "run_lpa",
            "layout_network",
            "layout_umap",
            "run_action",
            "compute_feature_specificity_backed_dense_operator",
            "archetype_feature_specificity_backed_dense_operator",
        ):
            # A build has the bindings of its layout engines only.
            if hasattr(_core, fn):
                monkeypatch.setattr(_core, fn, fail)
        from actionet.visualization import _layout_actionet

        monkeypatch.setattr(_layout_actionet, "compute_layout", fail)
        with pytest.raises(ValueError, match=rf"{name}\(inplace=False\) does not support backed AnnData"):
            ENTRY_POINTS[name](backed)
    finally:
        backed.file.close()


def test_backed_return_raw_ignores_inplace(tmp_path):
    path = tmp_path / "a.h5ad"
    base = _adata()
    base.X = np.random.default_rng(11).random((60, 3), dtype=np.float32) + np.float32(0.1)
    base.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")
    try:
        out = an.compute_network_diffusion(backed, "H_merged", return_raw=True, inplace=False)
        assert out.shape == (60, 4)

        cent = an.compute_network_centrality(backed, return_raw=True, inplace=False)
        assert cent.shape == (60,)

        prop = an.run_label_propagation(backed, "label", return_raw=True, inplace=False, verbose=False)
        assert prop.shape == (60,)

        spec = an.compute_feature_specificity(backed, "label", return_raw=True, inplace=False)
        assert spec["average_profile"].shape == (3, 3)

        arch_spec = an.compute_archetype_feature_specificity(backed, "H_merged", return_raw=True, inplace=False)
        assert arch_spec["archetypes"].shape == (3, 4)

        pytest.importorskip("igraph")
        clusters = an.cluster_network(backed, return_raw=True, inplace=False)
        assert clusters.shape == (60,)
    finally:
        backed.file.close()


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

    rect = sp.csr_matrix((5, 4))
    with pytest.raises(ValueError, match="must be square"):
        _core.compute_coreness(rect)
    with pytest.raises(ValueError, match="must be square"):
        _core.compute_archetype_centrality(rect, np.zeros(4, dtype=np.int32))
    with pytest.raises(ValueError, match="must be square"):
        an.compute_network_centrality(rect, algorithm="local_coreness", labels=np.zeros(4, dtype=np.int32))


def test_compute_archetype_centrality_accepts_n_threads():
    adata = _adata(n=90, seed=4)
    labels = np.random.default_rng(2).integers(0, 4, 90)
    an.compute_archetype_centrality(adata, labels, key_added="c1", n_threads=1)
    an.compute_archetype_centrality(adata, labels, key_added="c2", n_threads=2)
    np.testing.assert_array_equal(adata.obs["c1"].to_numpy(), adata.obs["c2"].to_numpy())


def test_run_lpa_rejects_invalid_inputs():
    from actionet import _core

    G = _adata(n=20, seed=9).obsp["actionet"]
    labels = (np.arange(20) % 3).astype(float)
    with pytest.raises(ValueError, match="must be square"):
        _core.run_lpa(G[:15], labels[:15], verbose=False)
    with pytest.raises(ValueError, match="labels length"):
        _core.run_lpa(G, labels[:-1], verbose=False)
    with pytest.raises(RuntimeError, match="out of bounds"):
        _core.run_lpa(G, labels, fixed_labels=np.array([0, 20], dtype=np.int64), verbose=False)
    with pytest.raises(RuntimeError, match="non-negative"):
        _core.run_lpa(G, labels, fixed_labels=np.array([-1], dtype=np.int64), verbose=False)


def test_run_label_propagation_is_silent_without_verbose(capfd):
    adata = _adata(n=60, seed=8)
    capfd.readouterr()
    out = an.run_label_propagation(adata, "label", return_raw=True, verbose=False)
    captured = capfd.readouterr()
    assert out.shape == (60,)
    assert captured.out == ""
    assert captured.err == ""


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
    # The uwot layout prints this line whatever `verbose` is. The new engine prints nothing.
    from actionet.visualization.layout import resolve_layout_engine

    allowed = {"Optimization finished"} if resolve_layout_engine() == "uwot" else set()
    assert set(captured.err.splitlines()) <= allowed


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


def test_progress_honors_basicconfig_warning_and_preimport_levels():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent("""
        import io, logging

        stream = io.StringIO()
        logging.basicConfig(level=logging.WARNING, stream=stream)
        from actionet._progress import report_progress

        report_progress("should not appear")
        assert stream.getvalue() == "", f"unexpected log: {stream.getvalue()!r}"

        logging.getLogger().setLevel(logging.INFO)
        report_progress("visible via root")
        assert "visible via root" in stream.getvalue()
    """)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""

    preimport_code = textwrap.dedent("""
        import logging

        logging.getLogger("actionet.progress").setLevel(logging.WARNING)
        from actionet._progress import report_progress

        assert logging.getLogger("actionet.progress").level == logging.WARNING
        report_progress("muted before import")
    """)
    proc2 = subprocess.run([sys.executable, "-c", preimport_code], capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr
    assert proc2.stdout == ""


def test_progress_honors_explicit_level_without_handlers(capsys, monkeypatch):
    import logging

    from actionet._progress import report_progress

    root = logging.getLogger()
    parent = logging.getLogger("actionet")
    progress = logging.getLogger("actionet.progress")

    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(parent, "handlers", [])
    monkeypatch.setattr(progress, "handlers", [])

    old_parent_level = parent.level
    old_progress_level = progress.level
    try:
        parent.setLevel(logging.NOTSET)
        progress.setLevel(logging.NOTSET)
        report_progress("unconfigured prints")
        assert capsys.readouterr().out.strip() == "unconfigured prints"

        parent.setLevel(logging.WARNING)
        report_progress("muted by parent")
        assert capsys.readouterr().out == ""

        progress.setLevel(logging.INFO)
        report_progress("enabled on child")
        assert capsys.readouterr().out.strip() == "enabled on child"

        parent.setLevel(logging.NOTSET)
        progress.setLevel(logging.WARNING)
        report_progress("muted by child")
        assert capsys.readouterr().out == ""
    finally:
        parent.setLevel(old_parent_level)
        progress.setLevel(old_progress_level)


def test_direct_handler_on_progress_logger_does_not_duplicate_to_stdout(capsys, monkeypatch):
    import io
    import logging

    from actionet._progress import report_progress

    root = logging.getLogger()
    parent = logging.getLogger("actionet")
    progress = logging.getLogger("actionet.progress")

    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(parent, "handlers", [])

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    old_level = progress.level
    progress.addHandler(handler)
    progress.setLevel(logging.INFO)
    try:
        report_progress("direct handler only")
    finally:
        progress.removeHandler(handler)
        progress.setLevel(old_level)

    assert stream.getvalue().strip() == "direct handler only"
    assert capsys.readouterr().out == ""


def test_run_actionet_rejects_missing_layout_init_key(pipeline_input, monkeypatch):
    from actionet import _core

    def fail(*args, **kwargs):
        raise AssertionError("the computation started")

    monkeypatch.setattr(_core, "run_action", fail)
    with pytest.raises(ValueError, match="not found in adata.obsm"):
        an.run_actionet(pipeline_input, layout_init_key="missing_init", verbose=False)


def test_run_actionet_deterministic_network(pipeline_input):
    networks = []
    for threads in (1, 4):
        adata = pipeline_input.copy()
        an.run_actionet(adata, k_max=4, layout_epochs=5, n_threads=threads, network_deterministic=True, verbose=False)
        networks.append(adata.obsp["actionet"])
    np.testing.assert_array_equal(networks[0].indices, networks[1].indices)
    np.testing.assert_array_equal(networks[0].data, networks[1].data)
