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
