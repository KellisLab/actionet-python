"""annotate_clusters with precomputed specificity: the clusters must match its columns.

Regression: an integer clustering with another number of clusters than the columns of the
specificity results was silently given the names 0..n-1, so clusters were mislabeled; the string
case raised.
"""

import warnings

import anndata as ad
import numpy as np
import pytest

import actionet as an

N_CELLS = 120
N_TYPES = 4


def _adata():
    rng = np.random.default_rng(0)
    labels = np.arange(N_CELLS) % N_TYPES
    x = rng.poisson(0.3, size=(N_CELLS, 5 * N_TYPES)).astype(float)
    for c in range(N_TYPES):
        x[labels == c, 5 * c:5 * (c + 1)] += rng.poisson(4.0, size=((labels == c).sum(), 5))
    adata = ad.AnnData(X=x)
    adata.var_names = [f"G{i}" for i in range(x.shape[1])]
    adata.obs["clu4"] = labels
    return adata


MARKERS = {f"T{c}": [f"G{5 * c + i}" for i in range(5)] for c in range(N_TYPES)}


def _annotate(adata, cluster_key, specificity_key="spec4"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return an.annotate_clusters(
            adata, MARKERS, cluster_key=cluster_key, specificity_key=specificity_key
        )


@pytest.fixture
def adata():
    adata = _adata()
    an.compute_feature_specificity(adata, adata.obs["clu4"].to_numpy(), key_added="spec4")
    return adata


def test_matching_clustering_names_clusters_by_label(adata):
    result = _annotate(adata, "clu4")
    assert dict(zip(result["cluster_names"].tolist(), result["labels"].tolist())) == {
        0: "T0", 1: "T1", 2: "T2", 3: "T3"
    }


@pytest.mark.parametrize("n_clusters", [3, 5])
def test_integer_clustering_of_another_size_raises(adata, n_clusters):
    adata.obs["other"] = np.arange(N_CELLS) % n_clusters
    message = f"has {n_clusters} clusters, but the specificity results have 4"
    with pytest.raises(ValueError, match=message):
        _annotate(adata, "other")


def test_string_clustering_of_another_size_raises(adata):
    adata.obs["other"] = (np.arange(N_CELLS) % 3).astype(str)
    with pytest.raises(ValueError, match="has 3 clusters, but the specificity results have 4"):
        _annotate(adata, "other")


def test_integer_labels_with_a_column_per_integer_up_to_the_largest_are_accepted(adata):
    # Labels 0, 1 and 3 with a column for each of 0..3: the layout of uncompacted labels.
    labels = adata.obs["clu4"].to_numpy().copy()
    labels[labels == 2] = 3
    adata.obs["gapped"] = labels
    result = _annotate(adata, "gapped")
    assert result["cluster_names"].tolist() == [0, 1, 2, 3]
