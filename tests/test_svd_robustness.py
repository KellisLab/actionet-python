"""Robustness tests for the SVD solvers: input scale, rank deficiency and seeding."""

import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an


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


def test_halko_seed_changes_sketch():
    X = _sparse_test_matrix(200, 150, seed=5)
    r0 = _halko(X, k=10, seed=0)
    r1 = _halko(X, k=10, seed=1)
    r0_again = _halko(X, k=10, seed=0)

    assert not np.array_equal(r0["u"], r1["u"])
    np.testing.assert_array_equal(r0["u"], r0_again["u"])
    np.testing.assert_array_equal(r0["d"], r0_again["d"])
