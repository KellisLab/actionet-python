"""Label-aware network centrality: missing labels, label validation, golden parity."""

import subprocess
import sys
import textwrap
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core

GOLDEN_DIR = Path(__file__).parent / "core_cleanup" / "goldens" / "synthetic_small"


def _clustered_graph(sizes=(6, 5, 7), p_in=0.8, p_out=0.08, seed=0):
    """Symmetric weighted graph without self-loops, plus its block labels."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(len(sizes)), sizes)
    n = labels.size
    rows, cols = [], []
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if labels[i] == labels[j] else p_out
            if rng.random() < p:
                rows.append(i)
                cols.append(j)
    weights = rng.uniform(0.5, 1.5, len(rows))
    upper = sp.coo_matrix((weights, (rows, cols)), shape=(n, n))
    return (upper + upper.T).tocsr(), labels


def _labels_with_missing(labels, missing_idx):
    out = labels.astype(object)
    out[missing_idx] = None
    return out


@pytest.mark.parametrize("missing_kind", ["none_object", "nan_float", "nan_categorical"])
def test_local_coreness_missing_labels_get_zero_and_warn(missing_kind):
    G, labels = _clustered_graph()
    missing_idx = np.array([1, 8, 15])
    if missing_kind == "none_object":
        raw = _labels_with_missing(labels, missing_idx)
    elif missing_kind == "nan_float":
        raw = labels.astype(float)
        raw[missing_idx] = np.nan
    else:
        raw = pd.Categorical(_labels_with_missing(labels, missing_idx))

    with pytest.warns(UserWarning, match=r"3 of 18 cells have a missing label"):
        result = an.compute_network_centrality(G, algorithm="local_coreness", labels=raw)

    valid = np.ones(labels.size, dtype=bool)
    valid[missing_idx] = False
    assert np.all(result[missing_idx] == 0.0)
    # Missing cells belong to no induced subgraph, so the labelled cells score
    # exactly as on the graph with the missing cells removed.
    expected = an.compute_network_centrality(
        G[valid][:, valid], algorithm="local_coreness", labels=labels[valid]
    )
    np.testing.assert_array_equal(result[valid], expected)


def test_local_coreness_all_labels_missing():
    G, labels = _clustered_graph()
    raw = np.full(labels.size, np.nan)
    with pytest.warns(UserWarning, match="missing label"):
        result = an.compute_network_centrality(G, algorithm="local_coreness", labels=raw)
    np.testing.assert_array_equal(result, np.zeros(labels.size))


def test_local_pagerank_missing_labels_get_zero_and_warn():
    G, labels = _clustered_graph()
    missing_idx = np.array([0, 9])
    with pytest.warns(UserWarning, match=r"2 of 18 cells have a missing label"):
        result = an.compute_network_centrality(
            G, algorithm="local_pagerank", labels=_labels_with_missing(labels, missing_idx)
        )
    assert np.all(result[missing_idx] == 0.0)
    assert np.all(np.isfinite(result))
    assert np.all(np.delete(result, missing_idx) > 0.0)


def test_unused_categories_do_not_change_local_coreness():
    G, labels = _clustered_graph()
    # More categories than nodes, most unused: codes far above n_nodes.
    categories = [f"c{i}" for i in range(100)]
    raw = pd.Categorical([f"c{97 + lab}" for lab in labels], categories=categories)
    result = an.compute_network_centrality(G, algorithm="local_coreness", labels=raw)
    expected = an.compute_network_centrality(G, algorithm="local_coreness", labels=labels)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("algorithm", ["local_coreness", "local_pagerank"])
@pytest.mark.parametrize("delta", [-1, 1])
def test_wrong_label_length_raises(algorithm, delta):
    G, labels = _clustered_graph()
    bad = labels[:-1] if delta < 0 else np.append(labels, 0)
    with pytest.raises(ValueError, match="entries but the network has 18 nodes"):
        an.compute_network_centrality(G, algorithm=algorithm, labels=bad)


def _run_isolated(code: str, timeout: float = 120.0) -> subprocess.CompletedProcess:
    """Run ``code`` in a child interpreter so a regression to the old
    uninterruptible C++ loop fails on the timeout instead of hanging the suite."""
    try:
        return subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"_core.compute_archetype_centrality did not return within {timeout}s")


def test_binding_rejects_invalid_assignments():
    proc = _run_isolated(
        """
        import numpy as np
        import scipy.sparse as sp
        from actionet import _core

        n = 6
        G = sp.csr_matrix(np.ones((n, n)) - np.eye(n))
        cases = {
            "negative": (np.array([0, 0, -1, 1, 1, 1], dtype=np.int32), RuntimeError, "non-negative"),
            "short": (np.zeros(n - 1, dtype=np.int32), RuntimeError, "must equal the number of graph nodes"),
            "long": (np.zeros(n + 1, dtype=np.int32), RuntimeError, "must equal the number of graph nodes"),
            "label_too_large": (np.full(n, n, dtype=np.int32), ValueError, "smaller than the number of nodes"),
        }
        for name, (assignments, exc_type, fragment) in cases.items():
            try:
                _core.compute_archetype_centrality(G, assignments)
            except exc_type as exc:
                assert fragment in str(exc), (name, str(exc))
            else:
                raise AssertionError(f"{name}: no {exc_type.__name__} raised")
        print("ok")
        """
    )
    assert proc.returncode == 0 and proc.stdout.strip().endswith("ok"), proc.stdout + proc.stderr


def _import_harness():
    harness_dir = str(GOLDEN_DIR.parents[1])
    if harness_dir not in sys.path:
        sys.path.insert(0, harness_dir)
    import harness

    return harness


def test_assigned_archetype_centrality_matches_golden():
    harness = _import_harness()
    if not (GOLDEN_DIR / "centrality.npz").exists():
        pytest.skip("no committed centrality golden")
    G = harness.load_step(GOLDEN_DIR, "build_network").items["kstar/graph"].value
    assigned = harness.load_step(GOLDEN_DIR, "run_action").items["assigned_archetype"].value
    golden = harness.load_step(GOLDEN_DIR, "centrality")

    assert not pd.isna(assigned).any()
    result = an.compute_network_centrality(G, algorithm="local_coreness", labels=assigned)

    # Platform-independent T0: the pre-change call path (factorized codes
    # straight into the binding) gives the same bits.
    legacy_codes = pd.Categorical(assigned).codes.astype(np.int32)
    legacy = np.asarray(_core.compute_archetype_centrality(G, legacy_codes))
    assert result.dtype == legacy.dtype
    assert result.tobytes() == legacy.tobytes()

    manifest = harness.load_manifest(GOLDEN_DIR)
    threads = (manifest.get("steps", {}).get("centrality", {}) or {}).get("threads", 1)
    tolerances = harness.load_tolerances(GOLDEN_DIR)
    plan = harness.resolve_expectation("centrality", manifest, threads, tolerances)
    new = {"node_centrality": harness.Item("float", result)}
    gold = {"node_centrality": golden.items["node_centrality"]}
    cmp = harness.compare("centrality", new, gold, tier=plan.policy, tolerances=tolerances, mode=plan.mode)
    assert cmp.ok, f"{plan.mode}: {plan.reason}\n{cmp.format()}"


def test_compute_archetype_centrality_routes_through_network_centrality():
    G, labels = _clustered_graph()
    adata = ad.AnnData(X=np.zeros((labels.size, 2)))
    adata.obsp["actionet"] = G

    out = an.compute_archetype_centrality(adata, labels)
    assert out is adata
    expected = an.compute_network_centrality(G, algorithm="local_coreness", labels=labels)
    np.testing.assert_array_equal(adata.obs["centrality"].to_numpy(), expected)

    raw = labels.astype(float)
    raw[[2, 3]] = np.nan
    with pytest.warns(UserWarning, match=r"2 of 18 cells have a missing label"):
        an.compute_archetype_centrality(adata, raw, key_added="centrality_nan")
    assert np.all(adata.obs["centrality_nan"].to_numpy()[[2, 3]] == 0.0)
