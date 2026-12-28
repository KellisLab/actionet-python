"""Smoothing and PCA imputation keep a correction: only the centering is undone (P7.6)."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an

GENES = [f"g{i}" for i in range(50, 58)]
CORRECTIONS = {
    "batch": lambda a: an.correct_batch_effect(a, batch_key="batch", corrected_suffix="fixed"),
    "groups": lambda a: an.correct_batch_effect(a, batch_key="batch", groups="kind", corrected_suffix="fixed"),
    "basal": lambda a: an.correct_basal_expression(a, GENES, corrected_key="action_fixed"),
}


@pytest.fixture
def adata():
    rng = np.random.default_rng(1)
    n, g = 400, 120
    kind, batch = rng.integers(0, 4, n), rng.integers(0, 3, n)
    rate = rng.gamma(0.8, 1.5, size=(4, g))[kind] * np.exp(rng.normal(0, 0.6, size=(3, g)))[batch] + 0.2
    a = ad.AnnData(
        X=sp.csr_matrix(np.log1p(rng.poisson(rate).astype(float))),
        obs=pd.DataFrame({"batch": pd.Categorical([f"b{i}" for i in batch]),
                          "kind": pd.Categorical([f"k{i}" for i in kind])}, index=[f"c{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(g)]),
    )
    an.reduce_kernel(a, n_components=10, verbose=False)
    G = sp.random(n, n, 0.05, format="csr", random_state=0)
    a.obsp["actionet"] = sp.csr_matrix(G + G.T + sp.identity(n))
    return a


@pytest.mark.parametrize("name", CORRECTIONS)
def test_smoothing_keeps_the_correction(adata, name):
    CORRECTIONS[name](adata)
    A = adata.varm["action_fixed_A"]
    Z = A[:, 2:]
    assert Z.shape[1] == adata.uns["action_fixed_reduction_params"]["correction_rank"] > 0

    raw = an.smooth_kernel(adata, reduction_key="action_fixed", return_raw=True)
    assert np.linalg.norm(Z.T @ raw["SVD_out"]["u"], axis=0).max() < 5e-5

    # The smoothed components describe the corrected matrix without the centering.
    S = adata.X.toarray()
    d = np.linalg.svd(S - (S @ Z) @ Z.T, compute_uv=False)
    np.testing.assert_allclose(np.ravel(raw["SVD_out"]["d"])[:3], d[:3], rtol=1e-2)

    # Imputed features are combinations of u, so the removed directions are gone there too.
    everything = [str(v) for v in adata.var_names]
    H, u = raw["H"], raw["SVD_out"]["u"]
    assert np.abs((H @ u.T) @ Z).max() < 1e-3
    imputed = an.impute_features(adata, everything, method="pca", reduction_key="action_fixed", norm_method="pagerank")
    smooth = np.maximum(H @ u.T, 0)
    shown = smooth.max(axis=0) > 1e-9
    np.testing.assert_allclose((imputed.to_numpy() / imputed.to_numpy().max(axis=0))[:, shown],
                               (smooth / smooth.max(axis=0))[:, shown], atol=1e-8)


def test_reductions_without_a_correction_do_not_warn(adata):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        an.smooth_kernel(adata)


def test_unknown_history_warns_and_reverses_everything(adata):
    adata.varm["action_A"] = adata.varm["action_A"][:, ::-1].copy()
    adata.obsm["action_B"] = adata.obsm["action_B"][:, ::-1].copy()
    with pytest.warns(UserWarning, match="does not start with the centering columns"):
        swapped = an.smooth_kernel(adata, return_raw=True)
    adata.varm["action_A"] = adata.varm["action_A"][:, ::-1].copy()
    adata.obsm["action_B"] = adata.obsm["action_B"][:, ::-1].copy()
    np.testing.assert_allclose(np.ravel(swapped["SVD_out"]["d"]),
                               np.ravel(an.smooth_kernel(adata, return_raw=True)["SVD_out"]["d"]), rtol=1e-10)


def test_zero_column_and_one_column_history(adata):
    sigma = np.asarray(adata.uns["action_reduction_params"]["sigma"], dtype=float).ravel()

    # 0-column history: no perturbation to reverse and no warning.
    empty_hist = adata.copy()
    empty_hist.varm["action_A"] = np.zeros((adata.n_vars, 0), dtype=float)
    empty_hist.obsm["action_B"] = np.zeros((adata.n_obs, 0), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        raw0 = an.smooth_kernel(empty_hist, return_raw=True)
    np.testing.assert_allclose(np.ravel(raw0["SVD_out"]["d"]), sigma, rtol=1e-10)
    assert raw0["H"].shape == (adata.n_obs, sigma.size) and np.isfinite(raw0["H"]).all()

    # 1-column history: unknown history warns and reverses that single column.
    one_hist = adata.copy()
    A1 = adata.varm["action_A"][:, :1].copy()
    B1 = adata.obsm["action_B"][:, :1].copy()
    one_hist.varm["action_A"] = A1
    one_hist.obsm["action_B"] = B1
    with pytest.warns(UserWarning, match="does not start with the centering columns"):
        raw1 = an.smooth_kernel(one_hist, return_raw=True)
    S_r = np.asarray(one_hist.obsm["action"], dtype=float)
    U_left = np.asarray(one_hist.varm["action_U"], dtype=float)
    V_right = S_r / sigma
    ref = an._core.perturbed_svd(U_left, sigma, V_right, -A1, B1)
    np.testing.assert_allclose(np.ravel(raw1["SVD_out"]["d"]), np.ravel(ref["d"]), rtol=1e-12)
    assert raw1["H"].shape == (adata.n_obs, sigma.size) and np.isfinite(raw1["H"]).all()


@pytest.mark.parametrize("bad_alpha", [-0.1, 1.5, np.nan])
def test_invalid_alpha_rejected_before_perturbed_svd(adata, monkeypatch, bad_alpha):
    import actionet.decomposition.kernel as kernel_mod

    def fail(*args, **kwargs):
        raise AssertionError("perturbed_svd must not be called for invalid alpha")

    monkeypatch.setattr(kernel_mod._core, "perturbed_svd", fail)
    with pytest.raises(ValueError, match=r"'alpha' must be in \[0, 1\]"):
        an.smooth_kernel(adata, alpha=bad_alpha)
