"""impute_features: feature batches, arguments and messages; the raw reader of the plots (P7.7)."""

from __future__ import annotations

import logging
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an
import actionet.network.imputation as imputation
from actionet.visualization.feature_expression import _extract_expression


@pytest.fixture(scope="module")
def base():
    rng = np.random.default_rng(0)
    n, g = 300, 150
    kind = rng.integers(0, 3, n)
    X = np.log1p(rng.poisson(rng.gamma(0.7, 1.2, size=(3, g))[kind] + 0.05).astype(np.float32))
    a = ad.AnnData(X=sp.csr_matrix(X), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]),
                   var=pd.DataFrame(index=[f"g{i}" for i in range(g)]))
    an.reduce_kernel(a, n_components=8, verbose=False)
    G = sp.random(n, n, 0.05, format="csr", random_state=0)
    a.obsp["actionet"] = sp.csr_matrix(G + G.T + sp.identity(n))
    return a


@pytest.fixture
def adata(base):
    return base.copy()


@pytest.mark.parametrize("storage", ["csr", "csc", "dense", "backed_csr", "backed_csc", "backed_dense"])
@pytest.mark.parametrize("method", ["diffusion", "pca"])
def test_batches_equal_one_call(adata, tmp_path, monkeypatch, storage, method):
    X = {"csr": adata.X.tocsr, "csc": adata.X.tocsc, "dense": adata.X.toarray}[storage.removeprefix("backed_")]()
    adata.X = X
    genes = [str(v) for v in adata.var_names[::-1]]
    monkeypatch.setattr(imputation, "_FEATURE_BATCH", len(genes))
    whole = an.impute_features(adata, genes, method=method)
    if storage.startswith("backed"):
        adata.write_h5ad(tmp_path / "x.h5ad")
        adata = ad.read_h5ad(tmp_path / "x.h5ad", backed="r")

    calls = []
    diffuse = imputation._core.compute_network_diffusion
    monkeypatch.setattr(imputation._core, "compute_network_diffusion",
                        lambda G, X0, *args: calls.append(X0.shape[1]) or diffuse(G, X0, *args))
    monkeypatch.setattr(imputation, "_FEATURE_BATCH", 64)
    batched = an.impute_features(adata, genes, method=method)
    if method == "diffusion":
        assert calls == [64, 64, 22]
    pd.testing.assert_frame_equal(batched, whole, rtol=1e-12, atol=1e-12)
    if storage.startswith("backed"):
        adata.file.close()

    # Each feature keeps its maximum.
    dense = X.toarray() if sp.issparse(X) else X
    np.testing.assert_allclose(batched.to_numpy().max(axis=0), dense[:, ::-1].max(axis=0), rtol=1e-12)


def test_a_feature_that_is_zero_everywhere(adata):
    X = adata.X.toarray()
    X[:, 3] = 0.0
    adata.X = sp.csr_matrix(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = an.impute_features(adata, ["g2", "g3"])
    assert (out["g3"] == 0).all() and out["g2"].max() > 0


def test_one_feature_as_a_string(adata):
    pd.testing.assert_frame_equal(an.impute_features(adata, "g12"), an.impute_features(adata, ["g12"]))


def test_invalid_arguments(adata):
    with pytest.raises(ValueError, match="Invalid method 'magic'"):
        an.impute_features(adata, ["g1"], method="magic")
    for alpha in (-0.1, 1.5, np.nan):
        with pytest.raises(ValueError, match=r"'alpha' must be in \[0, 1\]"):
            an.impute_features(adata, ["g1"], alpha=alpha)
    for call in (an.impute_features, lambda a, _, **kw: an.smooth_kernel(a, **kw)):
        with pytest.raises(ValueError, match="Invalid norm_method 'pagerank_symmetric'"):
            call(adata, ["g1"], norm_method="pagerank_symmetric")
    pd.testing.assert_frame_equal(an.impute_features(adata, ["g1"], norm_method=2),
                                  an.impute_features(adata, ["g1"], norm_method="pagerank_sym"))


def test_messages_use_the_progress_logger(adata, capsys, caplog):
    an.impute_features(adata, ["g1"])
    with caplog.at_level(logging.INFO, logger="actionet.progress"):
        an.impute_features(adata, ["g1"])
        assert "impute_features: method=diffusion" in caplog.text
        caplog.clear()
        capsys.readouterr()
        an.impute_features(adata, ["g1"], verbose=False)
    assert caplog.text == "" and capsys.readouterr().out == ""


def test_approximate_diffusion_keeps_the_scale(adata):
    """The difference documented in compute_network_diffusion."""
    scores = np.abs(np.random.default_rng(0).normal(size=(adata.n_obs, 2))) * [1.0, 50.0]
    approx, exact = (an.compute_network_diffusion(adata.obsp["actionet"], scores, approx=a, max_iter=60)
                     for a in (True, False))
    np.testing.assert_allclose(exact.sum(axis=0), 1.0, rtol=1e-6)
    np.testing.assert_allclose(approx.sum(axis=0), scores.sum(axis=0), rtol=1e-3)


@pytest.mark.parametrize("storage", ["csr", "csc", "dense"])
def test_plots_read_raw_expression_without_a_transpose(adata, storage):
    X = adata.X.toarray()
    adata.X = {"csr": adata.X.tocsr, "csc": adata.X.tocsc, "dense": adata.X.toarray}[storage]()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        out = _extract_expression(adata, ["g7", "g3"], None, None)
    np.testing.assert_array_equal(out.to_numpy(), X[:, [7, 3]])
    assert out.to_numpy().dtype == np.float32 and list(out.columns) == ["g7", "g3"]
