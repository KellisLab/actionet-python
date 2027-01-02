"""Cells without a label, groups, markers and integer labels mean the same in every function."""

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
from actionet.visualization.umap import _classify_color_values


def _blocks(sizes=(20, 20), within=1.0, between=0.0):
    """A network of complete groups."""
    groups = np.repeat(np.arange(len(sizes)), sizes)
    G = np.where(groups[:, None] == groups[None, :], within, between)
    np.fill_diagonal(G, 0)
    return sp.csr_matrix(G), groups


def _expression(n=60, m=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.3, (n, m)).astype(np.float32)
    group = np.arange(n) % 3
    for g in range(3):
        X[np.ix_(group == g, range(4 * g, 4 * g + 4))] += 5
    adata = ad.AnnData(sp.csr_matrix(X))
    adata.var_names = [f"G{i}" for i in range(m)]
    adata.obs_names = [f"c{i}" for i in range(n)]
    adata.obs["group"] = [f"g{g}" for g in group]
    adata.obs["number"] = group * 2  # 0, 2, 4
    adata.obsp["actionet"] = sp.csr_matrix((group[:, None] == group[None, :]).astype(float) - np.eye(n))
    return adata


# Label propagation -----------------------------------------------------------------------------

UNLABELED = {
    "nan": np.array(["a"] * 20 + ["b"] * 20, dtype=object),
    "float": np.array([1.0] * 20 + [2.0] * 20),
    "negative": np.array([0] * 20 + [7] * 20),
}


@pytest.mark.parametrize("name, missing", [("nan", np.nan), ("nan", None), ("nan", pd.NA), ("float", np.nan), ("negative", -1)])
def test_unlabeled_cells_receive_labels_and_spread_none(name, missing):
    G, _ = _blocks()
    full = UNLABELED[name]
    labels = full.copy()
    labels[5:20] = missing  # most of the first group: as a label it would win there
    out = an.run_label_propagation(G, labels, sig_threshold=0.5, verbose=False)
    np.testing.assert_array_equal(out, full)


@pytest.mark.parametrize("kind", ["categorical", "integer categorical", "nullable"])
def test_unlabeled_values_of_pandas_columns(kind, tmp_path):
    G, _ = _blocks()
    adata = ad.AnnData(np.ones((40, 2), dtype=np.float32))
    adata.obsp["actionet"] = G
    adata.obs["labels"] = {
        "categorical": pd.Categorical([None] * 15 + ["a"] * 5 + ["b"] * 20),
        "integer categorical": pd.Categorical([-1] * 15 + [0] * 5 + [1] * 20),
        "nullable": pd.array([pd.NA] * 15 + [0] * 5 + [1] * 20, dtype="Int64"),
    }[kind]
    an.run_label_propagation(adata, "labels", sig_threshold=0.5, verbose=False)
    first, second = adata.obs["propagated_labels"].iloc[0], adata.obs["propagated_labels"].iloc[-1]
    assert (adata.obs["propagated_labels"].iloc[:20] == first).all() and first in ("a", 0)
    assert (adata.obs["propagated_labels"].iloc[20:] == second).all() and second in ("b", 1)
    adata.write_h5ad(tmp_path / "a.h5ad")


def test_cells_out_of_reach_stay_unlabeled():
    G, _ = _blocks()
    labels = np.array(["a"] * 20 + [None] * 20, dtype=object)
    out = an.run_label_propagation(G, labels, verbose=False)
    assert (out[:20] == "a").all() and all(v is None for v in out[20:])


@pytest.mark.parametrize("labels", [np.full(40, np.nan), np.full(40, -1), np.array([None] * 40, dtype=object)])
def test_propagation_needs_a_label(labels):
    with pytest.raises(ValueError, match="No cell has a label"):
        an.run_label_propagation(_blocks()[0], labels, verbose=False)


def test_core_propagation_needs_a_label():
    with pytest.raises(ValueError, match="no cell has a label"):
        an._core.run_lpa(_blocks()[0].tocsc(), np.full(40, -1.0), verbose=False)


# Centrality ------------------------------------------------------------------------------------


def test_local_pagerank_is_the_score_within_the_own_group():
    G, groups = _blocks((20, 20), between=0.05)
    groups[0] = 1  # labeled as the group it is hardly linked to
    own = an.compute_network_centrality(G, "local_pagerank", labels=groups)
    design = np.stack([(groups == g) / (groups == g).sum() for g in (0, 1)], axis=1)
    scores = an.compute_network_diffusion(G, design, alpha=0.9)
    scores = scores / scores.max(axis=0)
    np.testing.assert_allclose(own, scores[np.arange(40), groups])
    assert own[0] < scores[0].max()


# Colors ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, kind",
    [
        (np.arange(300, dtype=np.int32) % 24, "categorical"),
        (np.arange(300) % 100, "categorical"),
        (np.arange(300) % 101, "continuous"),
        (np.arange(300) % 2 == 0, "categorical"),
        (pd.array([1, 2, None], dtype="Int64"), "categorical"),
        (np.linspace(0, 1, 5), "continuous"),
        (["a", "b"], "categorical"),
    ],
)
def test_color_type_auto(values, kind):
    assert _classify_color_values(values)[1] == kind


def test_color_type_can_be_set_for_integers():
    assert _classify_color_values(np.arange(5), force="continuous")[1] == "continuous"
    assert _classify_color_values(np.arange(500), force="categorical")[1] == "categorical"


# Markers ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("labels", ["group", "number"])
def test_find_markers_reads_stored_specificity(labels, monkeypatch):
    adata = _expression()
    expected = an.find_markers(adata, labels, result="scores", verbose=False)
    an.compute_feature_specificity(adata, labels, key_added="mine", verbose=False)
    monkeypatch.setattr("actionet.annotation.annotation.compute_feature_specificity", None)
    pd.testing.assert_frame_equal(an.find_markers(adata, labels, result="scores", specificity_key="mine"), expected)


def test_find_markers_refuses_specificity_of_other_labels():
    adata = _expression()
    an.compute_feature_specificity(adata, "group", verbose=False)
    adata.obs["two"] = np.arange(adata.n_obs) % 2
    with pytest.raises(ValueError, match="2 clusters, but the specificity results have 3 columns"):
        an.find_markers(adata, "two", specificity_key="specificity")
    with pytest.raises(ValueError, match="Pre-computed specificity not found"):
        an.find_markers(adata, "group", specificity_key="nope")
    # labels_use selects columns of the stored specificity: each group's scores are its own.
    full = an.find_markers(adata, "group", specificity_key="specificity", result="scores")
    some = an.find_markers(
        adata, "group", labels_use=["g0"], specificity_key="specificity", result="scores"
    )
    assert list(some.columns) == ["g0"]
    np.testing.assert_array_equal(some["g0"].to_numpy(), full["g0"].to_numpy())


def test_signed_markers():
    adata = _expression()
    plain = {"A": ["G0", "G1"], "B": ["G4", "G5"]}
    signed = {"A": ["G0+", "G1+", "G1", "G4-"], "B": ["G4", "G5+"]}
    expected = an.annotate_clusters(adata, plain, cluster_key="group", verbose=False)
    with pytest.warns(UserWarning, match="Negative markers are not scored and were left out: G4-$"):
        out = an.annotate_clusters(adata, signed, cluster_key="group", verbose=False)
    np.testing.assert_array_equal(out["enrichment"], expected["enrichment"])


def test_exact_gene_names_win_over_signs():
    adata = _expression()
    adata.var_names = ["G0", "G0+", "G0-", *adata.var_names[3:]]
    from actionet.annotation.annotation import _encode_markers

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X, _ = _encode_markers({"A": ["G0+", "G0-"]}, np.asarray(adata.var_names))
    assert X.indices.size and set(X.tocoo().row) == {1, 2}


def test_one_marker_is_enough_and_no_evidence_is_no_label():
    adata = _expression()
    one = an.annotate_clusters(adata, {"A": ["G0"], "B": ["G4"]}, cluster_key="group", verbose=False)
    assert list(one["labels"]) == ["A", "B", None]
    assert one["confidence"][2] == 0 and (one["confidence"][:2] > 0).all()


@pytest.mark.parametrize("use_enrichment", [True, False])
def test_annotate_cells_without_evidence(use_enrichment):
    adata = _expression()
    X = adata.X.toarray()
    X[np.arange(60) % 3 == 2] = 0
    adata.X = sp.csr_matrix(X)
    out = an.annotate_cells(
        adata, {"A": ["G0", "G1"], "B": ["G4", "G5"]}, method="actionet",
        use_enrichment=use_enrichment, use_lpa=True, verbose=False,
    )
    group = np.arange(60) % 3
    assert set(out["labels"][group == 0]) == {"A"} and set(out["labels"][group == 1]) == {"B"}
    assert set(out["labels"][group == 2]) == {None}
    assert set(out["labels_corrected"][group == 0]) == {"A"}


def test_annotate_archetypes_reads_archetype_slot():
    adata = _expression()
    H = np.eye(3)[np.arange(60) % 3]
    adata.obsm["H_merged"] = H
    adata.obsm["archetype_footprint"] = H[:, ::-1].copy()
    markers = {"A": ["G0", "G1"], "B": ["G4", "G5"], "C": ["G8", "G9"]}
    labels = lambda **k: list(an.annotate_archetypes(adata, **k)["labels"])  # noqa: E731
    assert labels(markers=markers, verbose=False) == ["C", "B", "A"]  # the footprint
    assert labels(markers=markers, archetype_slot="H_merged", verbose=False) == ["A", "B", "C"]
    assert labels(labels="group") == ["g0", "g1", "g2"]  # H_merged
    assert labels(labels="group", archetype_slot="archetype_footprint") == ["g2", "g1", "g0"]


@pytest.mark.parametrize("kind", ["None", "nan", "list", "categorical", "negative", "nullable"])
def test_annotate_archetypes_ignores_cells_without_a_label(kind):
    adata = _expression()
    rng = np.random.default_rng(3)
    group = np.arange(60) % 3
    adata.obsm["H_merged"] = np.eye(3)[group] + 0.3 * rng.random((60, 3))
    gone = group == 2  # the third group has no label
    numbers = np.where(gone, -1, group)
    labels = {
        "None": np.where(gone, None, adata.obs["group"].to_numpy(dtype=object)),
        "nan": np.where(gone, np.nan, group),
        "list": [np.nan if g else v for g, v in zip(gone, adata.obs["group"])],
        "categorical": pd.Categorical(np.where(gone, None, adata.obs["group"].to_numpy(dtype=object))),
        "negative": numbers,
        "nullable": pd.array(numbers, dtype="Int64"),
    }[kind]
    out = an.annotate_archetypes(adata, labels=labels)
    full = an.annotate_archetypes(adata, labels="group")
    np.testing.assert_allclose(out["enrichment"], full["enrichment"][:, :2])  # the same two columns
    assert [str(v).lstrip("g")[:1] for v in out["labels"][:2]] == ["0", "1"]
    if kind in ("None", "categorical", "negative"):
        adata.obs["partly"] = labels
        np.testing.assert_array_equal(an.annotate_archetypes(adata, labels="partly")["enrichment"], out["enrichment"])


def test_annotate_archetypes_needs_a_label():
    adata = _expression()
    adata.obsm["H_merged"] = np.random.default_rng(0).random((60, 3))
    with pytest.raises(ValueError, match="No cell has a label"):
        an.annotate_archetypes(adata, labels=np.full(60, np.nan))


# Network ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("as_dense", [False, True])
def test_asymmetric_network_keeps_its_edges(as_dense):
    G, groups = _blocks((15, 10))
    adata = ad.AnnData(np.ones((25, 2), dtype=np.float32))
    adata.obsp["actionet"] = G.toarray() if as_dense else G
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = an.cluster_network(adata, return_raw=True)
    lower = sp.tril(G).tocsr()  # every edge is below the diagonal
    adata.obsp["actionet"] = lower.toarray() if as_dense else lower
    with pytest.warns(UserWarning, match="Network 'actionet' is not symmetric"):
        clusters = an.cluster_network(adata, return_raw=True)
    np.testing.assert_array_equal(clusters, expected)
    assert len(set(clusters)) == 2


@pytest.mark.parametrize("approx", [False, True])
def test_diffusion_stops_at_tol(approx):
    G, _ = _blocks((20, 20), between=0.1)
    scores = np.random.default_rng(0).random((40, 2))
    run = lambda **k: an.compute_network_diffusion(G, scores, approx=approx, **k)  # noqa: E731
    np.testing.assert_array_equal(run(max_iter=500, tol=1e9), run(max_iter=1, tol=0.0))
    np.testing.assert_allclose(run(max_iter=500, tol=1e-10), run(max_iter=500, tol=0.0), atol=1e-8)


def test_annotate_cells_with_stored_zeros():
    adata = _expression()
    X = adata.X.tocsr()
    X.data[::7] = 0
    adata.X = X
    markers = {"A": ["G0", "G1"], "B": ["G4", "G5"]}
    stored = an.annotate_cells(adata, markers, method="actionet", verbose=False)
    adata.X = sp.csr_matrix(X.toarray())
    dropped = an.annotate_cells(adata, markers, method="actionet", verbose=False)
    np.testing.assert_array_equal(stored["enrichment"], dropped["enrichment"])
