"""Robustness tests for the SVD solvers: input scale, rank deficiency, seeding, iteration limits
and diagnostics."""

import warnings

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core


def _matrix_with_spectrum(n_rows: int, n_cols: int, sigma, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((n_rows, len(sigma))))
    V, _ = np.linalg.qr(rng.standard_normal((n_cols, len(sigma))))
    return (U * np.asarray(sigma, dtype=float)) @ V.T


def _sparse_test_matrix(n_rows: int, n_cols: int, seed: int) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    X = sp.random(n_rows, n_cols, density=0.2, format="csr", random_state=rng, dtype=np.float64)
    X.data = np.log1p(100.0 * X.data)
    return X


def _as_format(X, fmt: str):
    if fmt == "sparse":
        return sp.csr_matrix(X)
    return X.toarray() if sp.issparse(X) else np.asarray(X)


def _halko(X, k: int, seed: int = 0) -> dict:
    return an.run_svd(X, n_components=k, algorithm="halko", seed=seed, verbose=False)


def _lanczos(X, k: int, max_iter: int = 0) -> dict:
    return an.run_svd(X, n_components=k, algorithm="lanczos", max_iter=max_iter, verbose=False,
                      return_operator_compatible=False)


def _assert_valid_partial_svd(X, res: dict, k: int) -> None:
    U, d, V = np.asarray(res["u"]), np.asarray(res["d"]).ravel(), np.asarray(res["v"])
    assert U.shape[1] == V.shape[1] == d.size == k
    for M in (U, d, V):
        assert np.all(np.isfinite(M))
    np.testing.assert_allclose(U.T @ U, np.eye(k), atol=1e-10)
    np.testing.assert_allclose(V.T @ V, np.eye(k), atol=1e-10)
    A = X.toarray() if sp.issparse(X) else np.asarray(X)
    np.testing.assert_allclose(U.T @ A @ V, np.diag(d), atol=1e-10 * d[0])


@pytest.mark.parametrize("fmt", ["dense", "sparse"])
@pytest.mark.parametrize("shape", [(300, 120), (120, 300)])
@pytest.mark.parametrize("scale", [1e-8, 1e6])
def test_halko_is_scale_equivariant(fmt, shape, scale):
    base = _sparse_test_matrix(*shape, seed=11)
    X = _as_format(base, fmt)
    X_scaled = _as_format(base * scale, fmt)

    ref = _halko(X, k=10)
    res = _halko(X_scaled, k=10)

    d_ref = np.asarray(ref["d"]).ravel()
    d = np.asarray(res["d"]).ravel()
    assert np.all(d > 0)
    np.testing.assert_allclose(d / scale, d_ref, rtol=1e-6)
    np.testing.assert_allclose(res["u"], ref["u"], atol=1e-8)
    np.testing.assert_allclose(res["v"], ref["v"], atol=1e-8)


@pytest.mark.parametrize("fmt", ["dense", "sparse"])
@pytest.mark.parametrize("shape", [(200, 80), (80, 200)])
def test_halko_rank_deficient_input(fmt, shape):
    sigma_true = np.array([10.0, 5.0, 2.0])
    X = _as_format(_matrix_with_spectrum(*shape, sigma_true, seed=3), fmt)

    res = _halko(X, k=10)

    d = np.asarray(res["d"]).ravel()
    assert d.shape == (10,)
    assert np.all(np.isfinite(d))
    np.testing.assert_allclose(d[:3], sigma_true, rtol=1e-10)
    assert np.all(np.abs(d[3:]) < 1e-10 * d[0])
    for M in (res["u"], res["v"]):
        assert np.all(np.isfinite(M))
        np.testing.assert_allclose(M.T @ M, np.eye(10), atol=1e-10)


@pytest.mark.parametrize("fmt", ["dense", "sparse"])
@pytest.mark.parametrize("shape", [(60, 40), (40, 60)])
@pytest.mark.parametrize("k, expected", [(35, 35), (38, 38), (100, 38)])
def test_halko_small_input_keeps_the_requested_components(fmt, shape, k, expected):
    """Near min(shape) the sketch is narrower than k + 10; the result is not."""
    A = np.random.default_rng(8).standard_normal(shape)

    res = _halko(_as_format(A, fmt), k=k)

    # The sketch spans the whole smaller side, so the result is exact.
    np.testing.assert_allclose(np.asarray(res["d"]).ravel(), np.linalg.svd(A, compute_uv=False)[:expected],
                               rtol=1e-10)


def test_halko_seed_changes_sketch():
    X = _sparse_test_matrix(200, 150, seed=5)
    r0 = _halko(X, k=10, seed=0)
    r1 = _halko(X, k=10, seed=1)
    r0_again = _halko(X, k=10, seed=0)

    assert not np.array_equal(r0["u"], r1["u"])
    np.testing.assert_array_equal(r0["u"], r0_again["u"])
    np.testing.assert_array_equal(r0["d"], r0_again["d"])


@pytest.mark.parametrize("fmt", ["dense", "sparse"])
@pytest.mark.parametrize("max_iter", [1, 3])
def test_lanczos_iteration_limit_gives_valid_partial_svd(fmt, max_iter):
    X = _as_format(_sparse_test_matrix(300, 200, seed=2), fmt)

    with pytest.warns(RuntimeWarning, match="Lanczos did not converge"):
        res = _lanczos(X, k=10, max_iter=max_iter)

    assert res["svd_converged"] is False
    assert res["svd_n_restarts"] == max_iter
    _assert_valid_partial_svd(X, res, k=10)


@pytest.mark.parametrize("fmt", ["dense", "sparse"])
@pytest.mark.parametrize("shape", [(10, 8), (8, 10)])
def test_lanczos_basis_wider_than_input(fmt, shape):
    rng = np.random.default_rng(4)
    A = rng.standard_normal(shape)
    X = _as_format(A, fmt)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = _lanczos(X, k=5)

    assert res["svd_converged"] is True
    # Lanczos's 1e-5 relative residual tolerance leaves Ritz values accurate to about its square.
    np.testing.assert_allclose(np.asarray(res["d"]).ravel(), np.linalg.svd(A, compute_uv=False)[:5],
                               rtol=1e-8)
    _assert_valid_partial_svd(X, res, k=5)


@pytest.mark.parametrize("fmt", ["dense", "sparse"])
def test_lanczos_rank_deficient_input(fmt):
    sigma_true = np.array([10.0, 5.0, 2.0])
    X = _as_format(_matrix_with_spectrum(200, 80, sigma_true, seed=3), fmt)

    res = _lanczos(X, k=10)

    d = np.asarray(res["d"]).ravel()
    np.testing.assert_allclose(d[:3], sigma_true, rtol=1e-10)
    assert np.all(np.abs(d[3:]) < 1e-10 * d[0])
    for M in (res["u"], res["v"]):
        assert np.all(np.isfinite(M))
        np.testing.assert_allclose(M.T @ M, np.eye(10), atol=1e-10)


def test_svd_diagnostics_in_results_and_uns():
    X = _sparse_test_matrix(300, 200, seed=6)

    lanczos = _lanczos(X, k=8)
    assert lanczos["svd_converged"] is True
    assert lanczos["svd_n_restarts"] >= 0 and lanczos["svd_n_matvec"] > 0

    halko = an.run_svd(X, n_components=8, algorithm="halko", verbose=False,
                       return_operator_compatible=False)
    assert halko["svd_converged"] is True and halko["svd_n_restarts"] == 0
    assert halko["svd_n_matvec"] == (2 * 5 + 2) * (8 + 10)

    adata = ad.AnnData(X=X)
    an.reduce_kernel(adata, n_components=8, svd_algorithm="lanczos", verbose=False)
    params = adata.uns["action_reduction_params"]
    assert params["svd_converged"] is True
    kernel = _core.reduce_kernel(X, 8, 0, 0, 0, False)  # solves the centered matrix, not X
    assert params["svd_n_restarts"] == kernel["svd_n_restarts"]
    assert params["svd_n_matvec"] == kernel["svd_n_matvec"] > 0

    with pytest.warns(RuntimeWarning, match="reduce_kernel: Lanczos did not converge in 1 restarts"):
        an.reduce_kernel(adata, n_components=8, svd_algorithm="lanczos", max_iter=1, verbose=False)
    assert adata.uns["action_reduction_params"]["svd_converged"] is False
    assert adata.uns["action_reduction_params"]["svd_n_restarts"] == 1

    an.reduce_kernel(adata, n_components=8, verbose=False,
                     precomputed_svd={"u": lanczos["u"], "d": lanczos["d"], "v": lanczos["v"]})
    assert "svd_converged" not in adata.uns["action_reduction_params"]


def test_irlb_algorithm_is_rejected():
    X = _sparse_test_matrix(60, 40, seed=7)
    with pytest.raises(ValueError, match="Invalid algorithm"):
        an.run_svd(X, n_components=4, algorithm="irlb", verbose=False)
    with pytest.raises(ValueError, match="Invalid algorithm"):
        an.reduce_kernel(ad.AnnData(X), n_components=4, svd_algorithm="irlb", verbose=False)


@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
@pytest.mark.parametrize("fmt", ["dense", "sparse"])
def test_requests_without_a_result_are_rejected(algorithm, fmt):
    X = _as_format(_sparse_test_matrix(60, 40, seed=7), fmt)
    for k in (0, -1):
        with pytest.raises(ValueError, match="at least 1"):
            an.run_svd(X, n_components=k, algorithm=algorithm, verbose=False)
        with pytest.raises(ValueError, match="at least 1"):
            an.reduce_kernel(ad.AnnData(X), n_components=k, svd_algorithm=algorithm, verbose=False)
    for shape in ((1, 20), (20, 1)):
        with pytest.raises(ValueError, match="at least 2"):
            an.run_svd(_as_format(np.ones(shape), fmt), n_components=1, algorithm=algorithm, verbose=False)


@pytest.mark.parametrize("fmt", ["dense", "sparse"])
@pytest.mark.parametrize("scale", [1e-12, 1e-14, 1e-20, 1e6])
def test_lanczos_does_not_depend_on_scale(fmt, scale):
    """Lanczos breakdown threshold scales with matrix norm down to 1e-20."""
    A = _sparse_test_matrix(300, 200, seed=2).toarray()

    res = _lanczos(_as_format(A * scale, fmt), k=8)

    assert res["svd_converged"] is True
    np.testing.assert_allclose(np.asarray(res["d"]).ravel() / scale, np.linalg.svd(A, compute_uv=False)[:8],
                               rtol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1e-14])
def test_lanczos_small_scale_rank_deficient_input(scale):
    sigma = np.array([10.0, 5.0, 2.0])
    res = _lanczos(_matrix_with_spectrum(200, 80, sigma, seed=3) * scale, k=10)
    d = np.asarray(res["d"]).ravel() / scale
    np.testing.assert_allclose(d[:3], sigma, rtol=1e-10)
    assert np.all(np.abs(d[3:]) < 1e-10 * d[0])


def test_perturbed_svd_reports_a_failed_solve():
    rng = np.random.default_rng(0)
    U, V = (np.linalg.qr(rng.random((n, 4)))[0] for n in (30, 20))
    A = rng.random((30, 2))
    A[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="perturbedSVD: SVD of the update matrix failed"):
        _core.perturbed_svd(U, np.array([4.0, 3.0, 2.0, 1.0]), V, A, rng.random((20, 2)))


def test_halko_reports_qr_fallbacks_when_verbose(capfd):
    X = _matrix_with_spectrum(200, 80, np.array([10.0, 5.0, 2.0]), seed=3)
    an.run_svd(X, n_components=10, algorithm="halko", verbose=True)
    out = capfd.readouterr()
    text = out.out + out.err
    assert "Householder QR fallbacks:" in text and "fallbacks: 0" not in text


@pytest.mark.parametrize("shape,k", [((6, 100), 5), ((31, 160), 29), ((31, 160), 30)])
def test_lanczos_converges_on_wide_matrices_near_rank_cap(shape, k):
    rng = np.random.default_rng(19)
    X = rng.standard_normal(shape)
    res = _lanczos(X, k=k)
    assert res["svd_converged"] is True
    assert res["svd_n_restarts"] <= 3
    np.testing.assert_allclose(np.asarray(res["d"]).ravel(), np.linalg.svd(X, compute_uv=False)[:k], rtol=1e-7)


@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
@pytest.mark.parametrize("fmt", ["dense", "sparse"])
def test_all_zero_matrix_returns_zero_singular_values(algorithm, fmt):
    X = _as_format(np.zeros((20, 10), dtype=np.float64), fmt)
    res = an.run_svd(X, n_components=3, algorithm=algorithm, verbose=False, return_operator_compatible=False)
    assert res["svd_converged"] is True
    np.testing.assert_array_equal(np.asarray(res["d"]).ravel(), np.zeros(3))
    np.testing.assert_allclose(res["u"].T @ res["u"], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(res["v"].T @ res["v"], np.eye(3), atol=1e-12)


def test_row_centered_matrix_batch_correction_passes_history_check():
    import pandas as pd

    rng = np.random.default_rng(23)
    X = rng.standard_normal((120, 50))
    X -= X.mean(axis=1, keepdims=True)
    adata = ad.AnnData(X=X, obs=pd.DataFrame({"batch": [f"b{i % 3}" for i in range(120)]}))
    an.reduce_kernel(adata, n_components=8, svd_algorithm="lanczos", verbose=False)
    an.correct_batch_effect(adata, batch_key="batch", svd_algorithm="lanczos")
    assert adata.obsm["action_corrected"].shape == (120, 8)

