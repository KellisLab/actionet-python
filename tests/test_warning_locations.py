"""Warnings name the line that called actionet, however deep in the package they are raised."""

import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an


def _adata(n=40, m=12):
    rng = np.random.default_rng(0)
    adata = ad.AnnData(sp.csr_matrix(rng.poisson(1.5, (n, m)).astype(np.float32)))
    adata.var_names = [f"G{i}" for i in range(m)]
    adata.obs["group"] = np.arange(n) % 3
    G = sp.random(n, n, density=0.3, random_state=0, format="csr")
    adata.obsp["actionet"] = (G + G.T).tocsr()
    return adata


def _negative(adata):
    adata.X.data[0] = -1  # the sum of the row stays positive
    return adata


CALLS = {
    "reduce_kernel_from_svd": lambda a: an.reduce_kernel_from_svd(
        a, an.run_svd(a, n_components=3, verbose=False), verbose=False
    ),
    "_encode_markers": lambda a: an.annotate_clusters(
        a, {"A": ["G0", "G1"], "B": ["absent"]}, cluster_key="group", verbose=False
    ),
    "normalize_anndata": lambda a: an.normalize_anndata(_negative(a)),
    "subset_anndata": lambda a: an.subset_anndata(a, np.array([0, 0, 1]), inplace=False),
    "label-aware centrality": lambda a: an.compute_archetype_centrality(
        a, np.where(np.arange(a.n_obs) < 3, np.nan, 1.0)
    ),
}


@pytest.mark.parametrize("name", CALLS)
def test_warning_points_here(name):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CALLS[name](_adata())
    ours = [w for w in caught if w.category is UserWarning and "not unique" not in str(w.message)]
    assert ours, "no warning"
    assert {w.filename for w in ours} == {__file__}
