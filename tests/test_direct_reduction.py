"""``reduce_kernel`` and the corrections return the SVD of the matrix they describe (P4.9).

The matrix is ``S + B A'`` with the stored history ``A``/``B``; a dense SVD of it is the
reference throughout.
"""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet as an

K = 8
BASAL = [f"g{i}" for i in range(10, 22)]


def _counts(seed=0, n_cells=240, n_genes=90, n_batches=6):
    rng = np.random.default_rng(seed)
    programs = rng.gamma(0.4, 2.0, size=(6, n_genes))
    usage = rng.dirichlet(np.full(6, 0.3), size=n_cells)
    batch = rng.integers(0, n_batches, n_cells)
    shift = np.exp(rng.normal(0.0, 0.5, size=(n_batches, n_genes)))
    X = rng.poisson((usage @ programs + 0.2) * shift[batch]).astype(np.float64)
    X[:, 0] += 1.0
    return ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"batch": pd.Categorical([f"b{i}" for i in batch])},
                         index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )


@pytest.fixture
def adata():
    a = _counts()
    a.layers["counts"] = a.X.copy()
    an.normalize_anndata(a, target_sum=1e3)
    return a


def _sigma(a, key):
    return np.asarray(a.uns[f"{key}_reduction_params"]["sigma"], dtype=float).ravel()


def _dense_x(a):
    X = a.to_memory().X if a.isbacked else a.X
    return np.asarray(X.toarray() if sp.issparse(X) else X, dtype=float)


def _exact_error(a, key, X=None):
    """Worst relative sigma error against the dense SVD of ``S + B A'``."""
    X = _dense_x(a) if X is None else X
    T = X + np.asarray(a.obsm[f"{key}_B"]) @ np.asarray(a.varm[f"{key}_A"]).T
    exact = np.linalg.svd(T, compute_uv=False)
    sigma = _sigma(a, key)
    return float(np.abs(sigma / exact[: sigma.size] - 1.0).max())


def _store(a, storage, tmp_path):
    if storage == "sparse":
        return a
    if storage == "dense":
        a.X = a.X.toarray()
        return a
    path = tmp_path / "x.h5ad"
    a.write_h5ad(path)
    return ad.read_h5ad(path, backed="r+")


@pytest.mark.parametrize("storage", ["sparse", "dense", "backed"])
def test_kernel_and_corrections_match_dense_svd(adata, storage, tmp_path):
    a = _store(adata, storage, tmp_path)
    an.reduce_kernel(a, n_components=K, svd_algorithm="lanczos", verbose=False)
    an.correct_batch_effect(a, batch_key="batch", svd_algorithm="lanczos")
    an.correct_basal_expression(a, BASAL, corrected_key="basal", svd_algorithm="lanczos")
    an.correct_basal_expression(a, BASAL, reduction_key="action_corrected", corrected_key="both",
                                svd_algorithm="lanczos")
    X = _dense_x(a)
    for key in ("action", "action_corrected", "basal", "both"):
        assert _exact_error(a, key, X) < 1e-6, key
        removed = np.asarray(a.varm[f"{key}_A"])[:, 2:]
        assert np.abs(removed.T @ np.asarray(a.varm[f"{key}_U"])).max(initial=0.0) < 5e-5, key
        assert a.obsm[key].shape == (a.n_obs, K)
    if storage == "backed":
        a.file.close()


def test_corrections_commute(adata):
    an.reduce_kernel(adata, n_components=K, verbose=False)
    an.correct_batch_effect(adata, batch_key="batch")
    an.correct_basal_expression(adata, BASAL, reduction_key="action_corrected", corrected_key="batch_basal")
    an.correct_basal_expression(adata, BASAL, corrected_key="basal")
    an.correct_batch_effect(adata, batch_key="batch", reduction_key="basal", corrected_suffix="batch")
    np.testing.assert_allclose(_sigma(adata, "batch_basal"), _sigma(adata, "basal_batch"), rtol=1e-6)


def test_batch_means_vanish_from_every_component(adata):
    """The truncated update used to put removed batch directions back into the last components."""
    an.reduce_kernel(adata, n_components=K, verbose=False)
    an.correct_batch_effect(adata, batch_key="batch")
    batch = adata.obs["batch"].to_numpy()

    def r2(X):
        X = X - X.mean(0)
        means = pd.DataFrame(X).groupby(batch).transform("mean").to_numpy()
        return (means**2).sum(0) / (X**2).sum(0)

    assert r2(adata.obsm["action"]).max() > 0.2
    assert r2(adata.obsm["action_corrected"]).max() < 0.05


@pytest.mark.parametrize("storage", ["sparse", "dense", "backed"])
def test_solver_defaults_and_provenance(adata, storage, tmp_path):
    a = _store(adata, storage, tmp_path)
    an.reduce_kernel(a, n_components=K, verbose=False)
    an.correct_batch_effect(a, batch_key="batch", seed=3)
    an.correct_basal_expression(a, BASAL, corrected_key="basal", seed=3)
    name = "lanczos" if storage == "sparse" else "halko"
    for key in ("action_corrected", "basal"):
        params = a.uns[f"{key}_reduction_params"]
        assert params["svd_algorithm_name"] == name == a.uns["action_reduction_params"]["svd_algorithm_name"]
        assert params["seed"] == 3 and params["layer"] is None
        assert params["n_components_resolved"] == K
        assert params["operator_mode"] is (storage == "backed")
        assert params["svd_converged"] is True and params["svd_n_matvec"] > 0
    assert a.uns["basal_reduction_params"]["correction_rank"] == 1
    if storage == "backed":
        a.file.close()


def test_corrections_reject_an_unknown_algorithm(adata):
    an.reduce_kernel(adata, n_components=K, verbose=False)
    with pytest.raises(ValueError, match="Invalid algorithm"):
        an.correct_batch_effect(adata, batch_key="batch", svd_algorithm="arpack")


def test_corrections_warn_without_convergence(adata):
    an.reduce_kernel(adata, n_components=K, verbose=False)
    with pytest.warns(RuntimeWarning, match="correct_batch_effect: Lanczos did not converge") as caught:
        an.correct_batch_effect(adata, batch_key="batch", max_iter=1)
    assert any(w.filename == __file__ for w in caught)
    with pytest.warns(RuntimeWarning, match="correct_basal_expression: Lanczos did not converge"):
        an.correct_basal_expression(adata, BASAL, max_iter=1)
    assert adata.uns["action_corrected_reduction_params"]["svd_converged"] is False


def test_correcting_another_matrix_is_an_error(adata):
    an.reduce_kernel(adata, n_components=K, verbose=False)
    for correct in (
        lambda: an.correct_batch_effect(adata, batch_key="batch", layer="counts"),
        lambda: an.correct_basal_expression(adata, BASAL, layer="counts"),
    ):
        with pytest.raises(ValueError, match="does not match this matrix"):
            correct()
    assert "action_corrected" not in adata.obsm

    adata.varm["action_A"] = adata.varm["action_A"][:, ::-1].copy()
    with pytest.raises(ValueError, match="column of ones"):
        an.correct_batch_effect(adata, batch_key="batch")


def test_float32_and_lazy_data_pass_the_history_check(adata, tmp_path):
    raw = _counts()
    path = tmp_path / "raw.h5ad"
    raw.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")
    lazy = an.create_lazy_transform(backed, target_sum=1e3)
    an.reduce_kernel(backed, n_components=K, lazy_transform=lazy, verbose=False)
    keys = {"obsm": ("action", "action_B"), "varm": ("action_U", "action_A")}
    for slot, names in keys.items():
        for name in names:
            getattr(adata, slot)[name] = np.asarray(getattr(backed, slot)[name])
    adata.uns["action_reduction_params"] = dict(backed.uns["action_reduction_params"])

    # Lazy reduction, then eager data (float64, then float32).
    an.correct_batch_effect(adata, batch_key="batch")
    adata.X = adata.X.astype(np.float32)
    an.correct_batch_effect(adata, batch_key="batch")

    # Eager reduction, then lazy data.
    an.reduce_kernel(adata, n_components=K, verbose=False)
    for slot, names in keys.items():
        for name in names:
            getattr(backed, slot)[name] = getattr(adata, slot)[name]
    backed.uns["action_reduction_params"] = dict(adata.uns["action_reduction_params"])
    an.correct_batch_effect(backed, batch_key="batch", lazy_transform=lazy)
    assert backed.uns["action_corrected_reduction_params"]["lazy_logcounts"] is True
    backed.file.close()


@pytest.mark.parametrize("allow_compressed", [False, True])
def test_compressed_backed_data(adata, tmp_path, monkeypatch, allow_compressed):
    path = tmp_path / "x.h5ad"
    adata.write_h5ad(path, compression="gzip")
    backed = ad.read_h5ad(path, backed="r+")
    an.reduce_kernel(backed, n_components=K, svd_algorithm="lanczos", verbose=False)

    from actionet.decomposition import svd as module

    temporary = []
    original = module._maybe_decompress_backed_path
    monkeypatch.setattr(module, "_maybe_decompress_backed_path",
                        lambda *args, **kw: temporary.append(original(*args, **kw)) or temporary[-1])
    an.correct_batch_effect(backed, batch_key="batch", svd_algorithm="lanczos", allow_compressed=allow_compressed)
    assert _exact_error(backed, "action_corrected") < 1e-6
    assert len(temporary) == 1 and (temporary[0] is None) is allow_compressed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.h5ad"]
    backed.file.close()


@pytest.mark.parametrize("allow_compressed", [False, True])
def test_backed_threads_reach_the_operator(adata, tmp_path, monkeypatch, allow_compressed):
    from actionet.decomposition import svd as module

    a = _store(adata, "backed", tmp_path)
    an.reduce_kernel(a, n_components=K, verbose=False)
    threads = []
    original = module.open_backed_operator_for
    monkeypatch.setattr(module, "open_backed_operator_for",
                        lambda *args, **kw: threads.append(kw["n_threads"]) or original(*args, **kw))
    for n in (0, 1, 3):
        kwargs = dict(backed_n_threads=n, allow_compressed=allow_compressed)
        an.correct_batch_effect(a, batch_key="batch", corrected_suffix=f"b{n}", **kwargs)
        an.correct_basal_expression(a, BASAL, corrected_key=f"basal{n}", **kwargs)
    assert threads == [0, 0, 1, 1, 3, 3]
    np.testing.assert_allclose(_sigma(a, "action_b1"), _sigma(a, "action_b3"), rtol=1e-10)
    np.testing.assert_allclose(_sigma(a, "basal1"), _sigma(a, "basal3"), rtol=1e-10)
    for correct in (lambda: an.correct_batch_effect(a, batch_key="batch", backed_n_threads=-1),
                    lambda: an.correct_basal_expression(a, BASAL, backed_n_threads=-1)):
        with pytest.raises(ValueError, match="backed_n_threads"):
            correct()
    a.file.close()


def test_smoothing_a_correction_with_zero_singular_values():
    """Fewer genes than components plus removed directions: the trailing singular values are 0."""
    a = _counts(n_cells=60, n_genes=20, n_batches=14)
    an.normalize_anndata(a, target_sum=1e3)
    an.reduce_kernel(a, n_components=15, verbose=False)
    an.correct_batch_effect(a, batch_key="batch")
    sigma = _sigma(a, "action_corrected")
    zero_mask = sigma < 1e-12 * sigma[0]
    assert zero_mask.any()

    G = sp.random(a.n_obs, a.n_obs, 0.2, format="csr", random_state=0)
    a.obsp["actionet"] = sp.csr_matrix(G + G.T + sp.identity(a.n_obs))
    an.smooth_kernel(a, reduction_key="action_corrected")
    assert np.isfinite(a.obsm["action_smoothed"]).all()

    # Exact-zero trailing singular values must also divide safely without NaN.
    sigma_exact = sigma.copy()
    sigma_exact[zero_mask] = 0.0
    a.uns["action_corrected_reduction_params"]["sigma"] = sigma_exact
    a.obsm["action_corrected"][:, zero_mask] = 0.0
    an.smooth_kernel(a, reduction_key="action_corrected", key_added="action_smoothed_zero")
    assert np.isfinite(a.obsm["action_smoothed_zero"]).all()


def test_precomputed_svd_warns_and_keeps_its_width(adata):
    svd = an.run_svd(adata.X, n_components=K, verbose=False)
    with pytest.warns(UserWarning, match="last component is unreliable"):
        an.reduce_kernel(adata, precomputed_svd=svd, key_added="pre", verbose=False)
    assert adata.obsm["pre"].shape == (adata.n_obs, K)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        an.reduce_kernel(adata, n_components=K, verbose=False)
        # The update left the last component wrong; correcting it solves for it again.
        an.correct_batch_effect(adata, batch_key="batch", reduction_key="pre")
    assert _exact_error(adata, "pre") > 1e-4
    assert _exact_error(adata, "pre_corrected") < 1e-6
