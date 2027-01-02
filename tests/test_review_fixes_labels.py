"""Fixes of the docs review in the functions that take labels, and what their docstrings now say.

Missing values and negative integers are no label in the specificity path (`find_markers`,
`compute_feature_specificity`, `annotate_clusters`) also for a nullable integer column and a
categorical with integer categories, and the groups keep their integer names. In the local
centralities a negative integer is no label too. `find_markers` selects `labels_use` from stored
specificity and checks `return_type`.
"""

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an

N_OBS = 60
MARKERS = {"A": ["G0", "G1", "G2"], "B": ["G4", "G5"], "C": ["G8", "G9"]}


def _adata(n=N_OBS, m=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.poisson(0.3, (n, m)).astype(np.float32)
    group = np.arange(n) % 3
    for g in range(3):
        X[np.ix_(group == g, range(4 * g, 4 * g + 4))] += 5
    adata = ad.AnnData(sp.csr_matrix(X))
    adata.var_names = [f"G{i}" for i in range(m)]
    adata.obs_names = [f"c{i}" for i in range(n)]
    plain = group.copy()
    plain[:6] = -1  # no label
    adata.obs["plain"] = plain
    with_missing = pd.array(plain, dtype="Int64")
    with_missing[:3] = pd.NA
    adata.obs["nullable"] = with_missing
    adata.obs["integer categorical"] = pd.Categorical(with_missing)
    adata.obsp["actionet"] = sp.csr_matrix(
        (group[:, None] == group[None, :]).astype(float) - np.eye(n)
    )
    rng_h = np.random.default_rng(seed + 1)
    adata.obsm["archetype_footprint"] = rng_h.random((n, 3))
    adata.obsm["H_merged"] = adata.obsm["archetype_footprint"]
    return adata


LABEL_KINDS = ["nullable", "integer categorical"]


@pytest.fixture
def open_backed(tmp_path):
    path, opened = tmp_path / "a.h5ad", []
    _adata().write_h5ad(path)

    def _open(mode="r"):
        opened.append(ad.read_h5ad(path, backed=mode))
        return opened[-1]

    yield _open
    for adata in opened:
        adata.file.close()


# Specificity: no label, integer names ------------------------------------------------------------


@pytest.mark.parametrize("kind", LABEL_KINDS)
@pytest.mark.parametrize("as_series", [False, True], ids=["key", "series"])
def test_specificity_leaves_out_unlabeled_integers(kind, as_series):
    adata = _adata()
    labels = adata.obs[kind] if as_series else kind
    expected = an.compute_feature_specificity(adata, "plain", return_raw=True, verbose=False)
    raw = an.compute_feature_specificity(adata, labels, return_raw=True, verbose=False)
    assert raw["upper_significance"].shape[1] == 3
    for key in ("average_profile", "upper_significance", "lower_significance"):
        np.testing.assert_array_equal(raw[key], expected[key])


@pytest.mark.parametrize("kind", LABEL_KINDS)
@pytest.mark.parametrize("as_series", [False, True], ids=["key", "series"])
def test_find_markers_names_groups_by_their_integers(kind, as_series):
    adata = _adata()
    labels = adata.obs[kind] if as_series else kind
    expected = an.find_markers(adata, "plain", result="scores", verbose=False)
    scores = an.find_markers(adata, labels, result="scores", verbose=False)
    assert list(scores.columns) == [0, 1, 2]
    assert scores.columns.dtype.kind == "i"
    pd.testing.assert_frame_equal(scores, expected)


@pytest.mark.parametrize("kind", LABEL_KINDS)
@pytest.mark.parametrize("stored", [False, True], ids=["computed", "stored"])
def test_annotate_clusters_leaves_out_unlabeled_integers(kind, stored):
    adata = _adata()
    specificity_key = None
    if stored:
        an.compute_feature_specificity(adata, kind, key_added="mine", verbose=False)
        specificity_key = "mine"
    expected = an.annotate_clusters(adata, MARKERS, cluster_key="plain", verbose=False)
    out = an.annotate_clusters(
        adata, MARKERS, cluster_key=kind, specificity_key=specificity_key, verbose=False
    )
    assert out["cluster_names"].tolist() == [0, 1, 2]
    assert out["cluster_names"].dtype.kind == "i"
    np.testing.assert_array_equal(out["enrichment"], expected["enrichment"])
    assert dict(zip(out["cluster_names"], out["labels"])) == {0: "A", 1: "B", 2: "C"}


@pytest.mark.parametrize("kind", LABEL_KINDS)
def test_annotate_archetypes_labels_keep_their_integers(kind):
    adata = _adata()
    expected = an.annotate_archetypes(adata, labels="plain")
    out = an.annotate_archetypes(adata, labels=kind)
    np.testing.assert_array_equal(out["enrichment"], expected["enrichment"])
    assert out["enrichment"].shape[1] == 3
    assert {type(label) for label in out["labels"] if label is not None} <= {int, np.int64}


# find_markers: labels_use and return_type --------------------------------------------------------


@pytest.mark.parametrize("labels", ["plain", "nullable"])
@pytest.mark.parametrize("result", ["scores", "ranks", "table"])
def test_labels_use_selects_the_columns_of_the_full_result(labels, result):
    adata = _adata()
    an.compute_feature_specificity(adata, labels, key_added="mine", verbose=False)
    full = an.find_markers(adata, labels, result=result, verbose=False)
    for specificity_key in (None, "mine"):
        out = an.find_markers(
            adata, labels, labels_use=[2, 0], result=result, specificity_key=specificity_key,
            verbose=False,
        )
        assert list(out.columns) == [0, 2]  # in the order of the labels
        pd.testing.assert_frame_equal(out, full[[0, 2]])


def test_labels_use_with_stored_specificity_reads_it():
    adata = _adata()
    adata.obs["group"] = [f"g{g}" for g in np.arange(N_OBS) % 3]
    an.compute_feature_specificity(adata, "group", key_added="mine", verbose=False)
    full = an.find_markers(adata, "group", result="scores", specificity_key="mine")
    adata.varm["mine_upper"] = adata.varm["mine_upper"] * 2  # not what a computation gives
    out = an.find_markers(
        adata, "group", labels_use=["g1"], result="scores", specificity_key="mine"
    )
    assert list(out.columns) == ["g1"]
    assert not np.allclose(out["g1"], full["g1"])


@pytest.mark.parametrize("option", [{"return_type": "list"}, {"result": "nope"}])
def test_find_markers_refuses_unknown_options(option, monkeypatch):
    adata = _adata()
    monkeypatch.setattr("actionet.annotation.annotation.compute_feature_specificity", None)
    with pytest.raises(ValueError, match="return_type|result type"):
        an.find_markers(adata, "plain", verbose=False, **option)


@pytest.mark.parametrize("return_type, kind", [("dataframe", pd.DataFrame), ("dict", dict)])
def test_find_markers_return_types(return_type, kind):
    assert isinstance(an.find_markers(_adata(), "plain", return_type=return_type, verbose=False), kind)


def test_find_markers_warns_of_lazy_transform_with_stored_specificity():
    adata = _adata()
    an.compute_feature_specificity(adata, "plain", key_added="mine", verbose=False)
    with pytest.warns(UserWarning, match="lazy_transform"):
        an.find_markers(adata, "plain", specificity_key="mine", lazy_transform=object())


# Local centralities: no label --------------------------------------------------------------------


@pytest.mark.parametrize("algorithm", ["local_coreness", "local_pagerank"])
@pytest.mark.parametrize("kind", ["negative", "nullable", "nullable series", "integer categorical"])
def test_negative_integers_have_no_centrality(algorithm, kind):
    adata = _adata()
    G = adata.obsp["actionet"]
    plain = adata.obs["plain"].to_numpy()
    as_none = plain.astype(object)
    as_none[plain < 0] = None
    with pytest.warns(UserWarning, match="6 of 60 cells have a missing label"):
        expected = an.compute_network_centrality(G, algorithm, labels=as_none)
    labels = {
        "negative": plain,
        "nullable": "nullable",
        "nullable series": adata.obs["nullable"],
        "integer categorical": "integer categorical",
    }[kind]
    with pytest.warns(UserWarning, match="6 of 60 cells have a missing label or a negative"):
        out = an.compute_network_centrality(adata, algorithm, labels=labels, return_raw=True)
    assert np.all(out[:6] == 0.0)
    np.testing.assert_array_equal(out, expected)


def test_archetype_centrality_of_negative_assignments_is_zero():
    adata = _adata()
    adata.obs["assigned"] = adata.obs["plain"].to_numpy().astype(np.int32)
    with pytest.warns(UserWarning, match="6 of 60 cells"):
        an.compute_archetype_centrality(adata, "assigned")
    centrality = adata.obs["centrality"].to_numpy()
    assert np.all(centrality[:6] == 0.0) and np.all(centrality[6:] > 0.0)


# Backed views: messages and return_raw -----------------------------------------------------------


@pytest.mark.parametrize(
    "call, name",
    [
        (lambda v: an.find_markers(v, "plain", verbose=False), "compute_feature_specificity"),
        (
            lambda v: an.annotate_clusters(v, MARKERS, cluster_key="plain", verbose=False),
            "compute_feature_specificity",
        ),
        (
            lambda v: an.annotate_archetypes(v, markers=MARKERS, verbose=False),
            "compute_archetype_feature_specificity",
        ),
        (
            lambda v: an.compute_feature_specificity(v, "plain", return_raw=True, verbose=False),
            "compute_feature_specificity",
        ),
    ],
)
def test_backed_view_error_names_a_public_function(open_backed, call, name):
    view = open_backed()[:30]
    with pytest.raises(ValueError, match=rf"^{name}: backed AnnData views are not supported"):
        call(view)


def test_network_functions_take_a_backed_view_with_return_raw(open_backed):
    view = open_backed()[:30]
    G = view.obsp["actionet"]
    labels = view.obs["plain"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        expected = an.compute_network_centrality(G, "local_coreness", labels=labels)
        out = an.compute_network_centrality(
            view, "local_coreness", labels="plain", return_raw=True
        )
    np.testing.assert_array_equal(out, expected)
    propagated = an.run_label_propagation(view, "plain", return_raw=True, verbose=False)
    np.testing.assert_array_equal(
        propagated, an.run_label_propagation(G, labels, verbose=False)
    )
