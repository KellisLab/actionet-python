#!/usr/bin/env python3
"""test_lanczos_svd_parity.py - Parity tests for Block Lanczos SVD implementations.

Tests all SVD algorithm variants (sparse, dense, in-memory, disk-backed) to verify
that outputs are consistent across implementations. Validates that:
  - Singular values and subspaces match ``scipy.sparse.linalg.svds`` (ARPACK)
  - Singular values are numerically similar across algorithms and storage modes
  - Reconstruction error is consistent
  - U, D, V decomposition is valid

Covers:
  - In-memory sparse (CSR, CSC)
  - In-memory dense (numpy array)
  - Disk-backed sparse (HDF5)
  - Disk-backed dense (HDF5)
  - All supported algorithms: Lanczos, Halko
  - Thread-count bitwise determinism (OMP_NUM_THREADS=1 vs 4 vs 8) on sparse input
  - Rejection of retired algorithms (IRLB, Feng, PRIMME) at every API surface
  - SVD backend / algorithm provenance metadata attached to ``run_svd``
    results and persisted by ``reduce_kernel``
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Dict, Tuple

import anndata as ad
import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import actionet as an
from actionet import _core


# Tolerance settings for comparing DIFFERENT algorithms (Lanczos vs Halko)
# These are intentionally relaxed because different algorithms produce slightly different results
SIGMA_RTOL = 0.05      # 5% relative tolerance for singular values (cross-algorithm)
SIGMA_ATOL = 1e-3      # Absolute tolerance for singular values
RECON_RTOL = 0.95      # Relative reconstruction error tolerance (relaxed for full-rank test matrices)
SIGMA_CORR_THRESHOLD = 0.999  # Pearson correlation threshold for sigma vectors (cross-algorithm)

# Halko's in-memory C++ default (``default_max_it=5``) is tuned for real
# single-cell matrices where spectra decay quickly. On the small full-rank
# synthetic matrices used here the tail singular values have not converged
# after 5 iterations, so the cross-algorithm parity checks below pass
# ``max_iter=HALKO_SYNTHETIC_MAX_IT`` to give Halko room to match Lanczos.
# The single-algorithm smoke tests keep the default max_iter=0 so the
# public default is still exercised.
HALKO_SYNTHETIC_MAX_IT = 20


def _create_test_matrix(
    n_obs: int = 200,
    n_vars: int = 100,
    density: float = 0.3,
    rank: int = 20,
    random_state: int = 42,
    as_sparse: bool = True,
) -> np.ndarray:
    """Create a synthetic test matrix.

    For sparse matrices, generates a random sparse matrix directly.
    For dense matrices, creates a low-rank matrix.
    """
    rng = np.random.RandomState(random_state)

    if as_sparse:
        # Generate sparse matrix directly using random sparse structure
        X = sp.random(n_obs, n_vars, density=density, random_state=random_state, format='csr')
        # Scale values to have reasonable magnitudes
        X.data = X.data * 100
        return X
    else:
        # Create low-rank dense matrix
        U = rng.randn(n_obs, rank)
        V = rng.randn(n_vars, rank)
        sigma = np.linspace(100, 10, rank)
        X = U @ np.diag(sigma) @ V.T
        return X


def _create_backed_anndata(
    X: np.ndarray,
    tmp_dir: Path,
    prefix: str = "test",
) -> Tuple[ad.AnnData, Path]:
    """Create a backed AnnData from a matrix and return (adata, path)."""
    if sp.issparse(X):
        adata = ad.AnnData(X=X.tocsr())
    else:
        adata = ad.AnnData(X=X)

    h5ad_path = tmp_dir / f"{prefix}.h5ad"
    adata.write_h5ad(h5ad_path)

    # Reopen in backed mode
    adata_backed = ad.read_h5ad(h5ad_path, backed="r+")
    return adata_backed, h5ad_path


def _validate_svd_result(
    result: Dict[str, np.ndarray],
    X: np.ndarray,
    n_components: int,
    rtol: float = RECON_RTOL,
) -> None:
    """Validate that SVD result is well-formed and reconstructs X."""
    u = np.asarray(result["u"])
    d = np.asarray(result["d"]).ravel()
    v = np.asarray(result["v"])

    n_obs, n_vars = X.shape

    assert u.shape == (n_obs, n_components), f"U shape mismatch: {u.shape}"
    assert d.shape == (n_components,), f"D shape mismatch: {d.shape}"
    # V is returned as (n_vars, n_components) in this implementation
    assert v.shape == (n_vars, n_components), f"V shape mismatch: {v.shape}"

    # Check that singular values are non-negative and sorted
    assert np.all(d >= 0), "Singular values must be non-negative"
    assert np.all(d[:-1] >= d[1:]), "Singular values must be sorted descending"

    # Reconstruction check (sample rows to avoid OOM on large matrices)
    probe_size = min(50, n_obs)
    idx = np.random.RandomState(99).choice(n_obs, probe_size, replace=False)

    if sp.issparse(X):
        X_probe = X[idx].toarray()
    else:
        X_probe = X[idx]

    u_probe = u[idx]
    # V is (n_vars, n_components), so we need V.T for reconstruction
    X_recon = (u_probe * d) @ v.T

    diff_norm = np.linalg.norm(X_probe - X_recon, "fro")
    orig_norm = np.linalg.norm(X_probe, "fro")
    rel_err = diff_norm / (orig_norm + 1e-12)

    assert rel_err < rtol, f"Reconstruction error {rel_err:.6f} exceeds tolerance {rtol}"


def _compare_svd_results(
    result_a: Dict[str, np.ndarray],
    result_b: Dict[str, np.ndarray],
    label_a: str = "A",
    label_b: str = "B",
) -> None:
    """Compare two SVD results for parity."""
    d_a = np.asarray(result_a["d"]).ravel()
    d_b = np.asarray(result_b["d"]).ravel()

    # Compare singular values
    assert d_a.shape == d_b.shape, f"Sigma shape mismatch: {d_a.shape} vs {d_b.shape}"

    # Relative/absolute tolerance
    np.testing.assert_allclose(
        d_a, d_b,
        rtol=SIGMA_RTOL,
        atol=SIGMA_ATOL,
        err_msg=f"Singular values differ between {label_a} and {label_b}",
    )

    # Correlation check
    if len(d_a) >= 2:
        corr = np.corrcoef(d_a, d_b)[0, 1]
        assert corr > SIGMA_CORR_THRESHOLD, (
            f"Singular value correlation {corr:.6f} below threshold "
            f"{SIGMA_CORR_THRESHOLD} ({label_a} vs {label_b})"
        )


def _assert_matches_arpack(result: Dict[str, np.ndarray], X, n_components: int) -> None:
    """Verify Lanczos singular values and subspaces match ARPACK (scipy.sparse.linalg.svds)."""
    u_ref, s_ref, vt_ref = spla.svds(X, k=n_components, tol=1e-13, random_state=0)
    order = np.argsort(s_ref)[::-1]
    u_ref = u_ref[:, order]
    s_ref = s_ref[order]
    v_ref = vt_ref[order].T

    u = np.asarray(result["u"])
    d = np.asarray(result["d"]).ravel()
    v = np.asarray(result["v"])

    np.testing.assert_allclose(d, s_ref, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(u.T @ u, np.eye(n_components), atol=1e-10)
    np.testing.assert_allclose(v.T @ v, np.eye(n_components), atol=1e-10)
    assert float(np.sin(scipy.linalg.subspace_angles(u, u_ref)).max()) < 1e-4
    assert float(np.sin(scipy.linalg.subspace_angles(v, v_ref)).max()) < 1e-4


# ============================================================================
# Test Cases: Parity vs scipy.sparse.linalg.svds (ARPACK)
# ============================================================================

@pytest.mark.parametrize("storage", ["sparse_csr", "sparse_csc", "dense", "backed_sparse", "backed_dense"])
def test_lanczos_parity_vs_arpack(storage, tmp_path):
    """Block Lanczos matches ARPACK (scipy.sparse.linalg.svds) across all storage modes."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
    n_components = 10
    rng = np.random.default_rng(101)
    # Well-separated spectrum so the top-k subspace is uniquely defined.
    U0, _ = np.linalg.qr(rng.standard_normal((240, 20)))
    V0, _ = np.linalg.qr(rng.standard_normal((120, 20)))
    sigma0 = np.geomspace(100.0, 2.0, 20)
    X_dense = (U0 * sigma0) @ V0.T
    X_sparse = sp.csr_matrix(
        np.where(np.abs(X_dense) > np.quantile(np.abs(X_dense), 0.6), X_dense, 0.0)
    )

    if storage == "sparse_csr":
        res = an.run_svd(X_sparse, n_components=n_components, algorithm="lanczos", seed=0, verbose=False)
        _assert_matches_arpack(res, X_sparse, n_components)
    elif storage == "sparse_csc":
        X_csc = X_sparse.tocsc()
        res = an.run_svd(X_csc, n_components=n_components, algorithm="lanczos", seed=0, verbose=False)
        _assert_matches_arpack(res, X_csc, n_components)
    elif storage == "dense":
        res = an.run_svd(X_dense, n_components=n_components, algorithm="lanczos", seed=0, verbose=False)
        _assert_matches_arpack(res, X_dense, n_components)
    else:
        X_src = X_sparse if storage == "backed_sparse" else X_dense
        adata_backed, h5ad_path = _create_backed_anndata(X_src, tmp_path, f"arpack_{storage}")
        try:
            res = an.run_svd(
                adata_backed,
                n_components=n_components,
                algorithm="lanczos",
                seed=0,
                verbose=False,
                backed_chunk_size=64,
            )
            _assert_matches_arpack(res, X_src, n_components)
        finally:
            if hasattr(adata_backed, "file") and adata_backed.file is not None:
                adata_backed.file.close()
            if h5ad_path.exists():
                h5ad_path.unlink()


# ============================================================================
# Test Cases: In-Memory
# ============================================================================

@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_inmemory_sparse_svd_algorithms(algorithm):
    """Test in-memory sparse SVD for all algorithms."""
    n_components = 10
    X_sparse = _create_test_matrix(
        n_obs=200, n_vars=100, density=0.1, rank=20, as_sparse=True, random_state=42
    )

    result = an.run_svd(
        X_sparse,
        n_components=n_components,
        algorithm=algorithm,
        seed=42,
        verbose=False,
    )

    _validate_svd_result(result, X_sparse, n_components)


@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_inmemory_dense_svd_algorithms(algorithm):
    """Test in-memory dense SVD for all algorithms."""
    n_components = 10
    X_dense = _create_test_matrix(
        n_obs=200, n_vars=100, density=1.0, rank=20, as_sparse=False, random_state=42
    )

    result = an.run_svd(
        X_dense,
        n_components=n_components,
        algorithm=algorithm,
        seed=42,
        verbose=False,
    )

    _validate_svd_result(result, X_dense, n_components)


def test_inmemory_sparse_parity_lanczos_vs_halko():
    """Verify Lanczos and Halko produce consistent results for in-memory sparse."""
    n_components = 15
    X_sparse = _create_test_matrix(
        n_obs=300, n_vars=150, density=0.1, rank=30, as_sparse=True, random_state=123
    )

    result_lanczos = an.run_svd(
        X_sparse, n_components=n_components, algorithm="lanczos", seed=42, verbose=False
    )
    result_halko = an.run_svd(
        X_sparse,
        n_components=n_components,
        algorithm="halko",
        seed=42,
        verbose=False,
        max_iter=HALKO_SYNTHETIC_MAX_IT,
    )

    _validate_svd_result(result_lanczos, X_sparse, n_components)
    _validate_svd_result(result_halko, X_sparse, n_components)
    _compare_svd_results(result_lanczos, result_halko, "Lanczos", "Halko")


def test_inmemory_dense_parity_lanczos_vs_halko():
    """Verify Lanczos and Halko produce consistent results for in-memory dense."""
    n_components = 15
    X_dense = _create_test_matrix(
        n_obs=300, n_vars=150, density=1.0, rank=30, as_sparse=False, random_state=123
    )

    result_lanczos = an.run_svd(
        X_dense, n_components=n_components, algorithm="lanczos", seed=42, verbose=False
    )
    result_halko = an.run_svd(
        X_dense,
        n_components=n_components,
        algorithm="halko",
        seed=42,
        verbose=False,
        max_iter=HALKO_SYNTHETIC_MAX_IT,
    )

    _validate_svd_result(result_lanczos, X_dense, n_components)
    _validate_svd_result(result_halko, X_dense, n_components)
    _compare_svd_results(result_lanczos, result_halko, "Lanczos", "Halko")


# ============================================================================
# Test Cases: Disk-Backed
# ============================================================================

@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_backed_sparse_svd_algorithms(algorithm, tmp_path):
    """Test backed sparse SVD for all algorithms."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 10
    X_sparse = _create_test_matrix(
        n_obs=200, n_vars=100, density=0.1, rank=20, as_sparse=True, random_state=42
    )

    adata_backed, h5ad_path = _create_backed_anndata(X_sparse, tmp_path, f"backed_sparse_{algorithm}")

    try:
        result = an.run_svd(
            adata_backed,
            n_components=n_components,
            algorithm=algorithm,
            seed=42,
            verbose=False,
            backed_chunk_size=4096,
        )

        _validate_svd_result(result, X_sparse, n_components)
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()


@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_backed_dense_svd_algorithms(algorithm, tmp_path):
    """Test backed dense SVD for all algorithms."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 10
    X_dense = _create_test_matrix(
        n_obs=200, n_vars=100, density=1.0, rank=20, as_sparse=False, random_state=42
    )

    adata_backed, h5ad_path = _create_backed_anndata(X_dense, tmp_path, f"backed_dense_{algorithm}")

    try:
        result = an.run_svd(
            adata_backed,
            n_components=n_components,
            algorithm=algorithm,
            seed=42,
            verbose=False,
            backed_chunk_size=4096,
        )

        _validate_svd_result(result, X_dense, n_components)
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()


def test_backed_sparse_parity_lanczos_vs_halko(tmp_path):
    """Verify Lanczos and Halko produce consistent results for backed sparse."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 15
    X_sparse = _create_test_matrix(
        n_obs=300, n_vars=150, density=0.1, rank=30, as_sparse=True, random_state=456
    )

    # Create two separate backed files (avoid file locking issues)
    adata_lanczos, h5ad_lanczos = _create_backed_anndata(X_sparse, tmp_path, "backed_sparse_lanczos")
    adata_halko, h5ad_halko = _create_backed_anndata(X_sparse, tmp_path, "backed_sparse_halko")

    try:
        result_lanczos = an.run_svd(
            adata_lanczos, n_components=n_components, algorithm="lanczos", seed=42, verbose=False
        )
        result_halko = an.run_svd(
            adata_halko,
            n_components=n_components,
            algorithm="halko",
            seed=42,
            verbose=False,
            max_iter=HALKO_SYNTHETIC_MAX_IT,
        )

        _validate_svd_result(result_lanczos, X_sparse, n_components)
        _validate_svd_result(result_halko, X_sparse, n_components)
        _compare_svd_results(result_lanczos, result_halko, "Lanczos-backed", "Halko-backed")
    finally:
        for adata, path in [(adata_lanczos, h5ad_lanczos), (adata_halko, h5ad_halko)]:
            if hasattr(adata, "file") and adata.file is not None:
                adata.file.close()
            if path.exists():
                path.unlink()


def test_backed_dense_parity_lanczos_vs_halko(tmp_path):
    """Verify Lanczos and Halko produce consistent results for backed dense."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 15
    X_dense = _create_test_matrix(
        n_obs=300, n_vars=150, density=1.0, rank=30, as_sparse=False, random_state=456
    )

    # Create two separate backed files
    adata_lanczos, h5ad_lanczos = _create_backed_anndata(X_dense, tmp_path, "backed_dense_lanczos")
    adata_halko, h5ad_halko = _create_backed_anndata(X_dense, tmp_path, "backed_dense_halko")

    try:
        result_lanczos = an.run_svd(
            adata_lanczos, n_components=n_components, algorithm="lanczos", seed=42, verbose=False
        )
        result_halko = an.run_svd(
            adata_halko,
            n_components=n_components,
            algorithm="halko",
            seed=42,
            verbose=False,
            max_iter=HALKO_SYNTHETIC_MAX_IT,
        )

        _validate_svd_result(result_lanczos, X_dense, n_components)
        _validate_svd_result(result_halko, X_dense, n_components)
        _compare_svd_results(result_lanczos, result_halko, "Lanczos-backed", "Halko-backed")
    finally:
        for adata, path in [(adata_lanczos, h5ad_lanczos), (adata_halko, h5ad_halko)]:
            if hasattr(adata, "file") and adata.file is not None:
                adata.file.close()
            if path.exists():
                path.unlink()


# ============================================================================
# Cross-Implementation Parity: In-Memory vs Backed
# ============================================================================

def test_parity_inmemory_vs_backed_sparse_lanczos(tmp_path):
    """Verify in-memory and backed sparse produce consistent Lanczos results."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 12
    X_sparse = _create_test_matrix(
        n_obs=250, n_vars=120, density=0.1, rank=25, as_sparse=True, random_state=789
    )

    # In-memory
    result_mem = an.run_svd(
        X_sparse, n_components=n_components, algorithm="lanczos", seed=42, verbose=False
    )

    # Backed
    adata_backed, h5ad_path = _create_backed_anndata(X_sparse, tmp_path, "parity_backed_sparse")
    try:
        result_backed = an.run_svd(
            adata_backed, n_components=n_components, algorithm="lanczos", seed=42, verbose=False
        )

        _validate_svd_result(result_mem, X_sparse, n_components)
        _validate_svd_result(result_backed, X_sparse, n_components)
        _compare_svd_results(result_mem, result_backed, "In-Memory-Lanczos", "Backed-Lanczos")
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()


def test_parity_inmemory_vs_backed_dense_halko(tmp_path):
    """Verify in-memory and backed dense produce consistent Halko results."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 12
    X_dense = _create_test_matrix(
        n_obs=250, n_vars=120, density=1.0, rank=25, as_sparse=False, random_state=789
    )

    # In-memory
    result_mem = an.run_svd(
        X_dense, n_components=n_components, algorithm="halko", seed=42, verbose=False
    )

    # Backed
    adata_backed, h5ad_path = _create_backed_anndata(X_dense, tmp_path, "parity_backed_dense")
    try:
        result_backed = an.run_svd(
            adata_backed, n_components=n_components, algorithm="halko", seed=42, verbose=False
        )

        _validate_svd_result(result_mem, X_dense, n_components)
        _validate_svd_result(result_backed, X_dense, n_components)
        _compare_svd_results(result_mem, result_backed, "In-Memory-Halko", "Backed-Halko")
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()


def test_parity_inmemory_vs_backed_dense_lanczos(tmp_path):
    """Backed dense Lanczos matches in-memory dense Lanczos cleanly (`products_use_blas() == true`)."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 12
    X_dense = _create_test_matrix(
        n_obs=250, n_vars=120, density=1.0, rank=25, as_sparse=False, random_state=790
    )

    result_mem = an.run_svd(
        X_dense, n_components=n_components, algorithm="lanczos", seed=42, verbose=False
    )
    adata_mem = ad.AnnData(X=X_dense.copy())
    an.reduce_kernel(adata_mem, n_components=10, svd_algorithm="lanczos", seed=42, verbose=False)

    adata_backed, h5ad_path = _create_backed_anndata(X_dense, tmp_path, "parity_backed_dense_lanczos")
    try:
        for n_threads in (1, 2):
            result_backed = an.run_svd(
                adata_backed,
                n_components=n_components,
                algorithm="lanczos",
                seed=42,
                verbose=False,
                backed_chunk_size=64,
                backed_n_threads=n_threads,
            )
            _validate_svd_result(result_backed, X_dense, n_components)
            np.testing.assert_allclose(result_backed["d"], result_mem["d"], rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(
                result_backed["u"].T @ result_backed["u"], np.eye(n_components), atol=1e-10
            )
            np.testing.assert_allclose(
                result_backed["v"].T @ result_backed["v"], np.eye(n_components), atol=1e-10
            )

        an.reduce_kernel(
            adata_backed,
            n_components=10,
            svd_algorithm="lanczos",
            seed=42,
            verbose=False,
            backed_chunk_size=64,
        )
        np.testing.assert_allclose(
            adata_backed.uns["action_reduction_params"]["sigma"],
            adata_mem.uns["action_reduction_params"]["sigma"],
            rtol=1e-8,
            atol=1e-10,
        )
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()


# ============================================================================
# Stress Test: All Combinations
# ============================================================================

def test_all_combinations_consistency(tmp_path):
    """Comprehensive test: all algorithms on all data types."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    n_components = 8
    algorithms = ["lanczos", "halko"]

    # Generate test data
    X_sparse = _create_test_matrix(
        n_obs=150, n_vars=80, density=0.15, rank=20, as_sparse=True, random_state=111
    )
    X_dense = _create_test_matrix(
        n_obs=150, n_vars=80, density=1.0, rank=20, as_sparse=False, random_state=111
    )

    results = {}

    # In-memory sparse
    for alg in algorithms:
        key = f"sparse_mem_{alg}"
        results[key] = an.run_svd(
            X_sparse, n_components=n_components, algorithm=alg, seed=42, verbose=False
        )
        _validate_svd_result(results[key], X_sparse, n_components)

    # In-memory dense
    for alg in algorithms:
        key = f"dense_mem_{alg}"
        results[key] = an.run_svd(
            X_dense, n_components=n_components, algorithm=alg, seed=42, verbose=False
        )
        _validate_svd_result(results[key], X_dense, n_components)

    # Backed sparse
    adata_backed_sparse, h5ad_sparse = _create_backed_anndata(
        X_sparse, tmp_path, "all_comb_sparse"
    )
    try:
        for alg in algorithms:
            key = f"sparse_backed_{alg}"
            results[key] = an.run_svd(
                adata_backed_sparse, n_components=n_components, algorithm=alg, seed=42, verbose=False
            )
            _validate_svd_result(results[key], X_sparse, n_components)
    finally:
        if hasattr(adata_backed_sparse, "file") and adata_backed_sparse.file is not None:
            adata_backed_sparse.file.close()
        if h5ad_sparse.exists():
            h5ad_sparse.unlink()

    # Backed dense
    adata_backed_dense, h5ad_dense = _create_backed_anndata(
        X_dense, tmp_path, "all_comb_dense"
    )
    try:
        for alg in algorithms:
            key = f"dense_backed_{alg}"
            results[key] = an.run_svd(
                adata_backed_dense, n_components=n_components, algorithm=alg, seed=42, verbose=False
            )
            _validate_svd_result(results[key], X_dense, n_components)
    finally:
        if hasattr(adata_backed_dense, "file") and adata_backed_dense.file is not None:
            adata_backed_dense.file.close()
        if h5ad_dense.exists():
            h5ad_dense.unlink()

    # Cross-validate all sparse results
    sparse_keys = [k for k in results if "sparse" in k]
    for i, key_a in enumerate(sparse_keys):
        for key_b in sparse_keys[i + 1:]:
            _compare_svd_results(results[key_a], results[key_b], key_a, key_b)

    # Cross-validate all dense results
    dense_keys = [k for k in results if "dense" in k]
    for i, key_a in enumerate(dense_keys):
        for key_b in dense_keys[i + 1:]:
            _compare_svd_results(results[key_a], results[key_b], key_a, key_b)


# ============================================================================
# Regression tests: Retired algorithms and 64-bit sparse support
# ============================================================================


@pytest.mark.parametrize("algorithm", ["irlb", "IRLB", "Irlb", "primme", "PRIMME", "Primme", "feng", "FENG", "Feng"])
def test_retired_algorithms_rejected(algorithm):
    """Requesting a removed algorithm (`irlb`, `primme`, `feng`) must raise ValueError."""
    X = _create_test_matrix(n_obs=32, n_vars=24, density=0.3, as_sparse=True, random_state=0)
    with pytest.raises(ValueError, match=r"Invalid algorithm") as excinfo:
        an.run_svd(X, n_components=4, algorithm=algorithm, verbose=False)
    message = str(excinfo.value)
    for name in ("auto", "halko", "lanczos"):
        assert name in message, f"Expected {name!r} in allowed set of error message: {message}"


@pytest.mark.parametrize("algorithm", ["irlb", "primme", "feng"])
def test_reduce_kernel_rejects_retired_algorithms(algorithm):
    """`reduce_kernel` must also refuse retired algorithm names."""
    X = _create_test_matrix(n_obs=32, n_vars=24, density=0.3, as_sparse=True, random_state=1)
    adata = ad.AnnData(X=X)
    with pytest.raises(ValueError, match=r"Invalid algorithm") as excinfo:
        an.reduce_kernel(adata, n_components=4, svd_algorithm=algorithm, verbose=False)

    message = str(excinfo.value)
    for name in ("auto", "halko", "lanczos"):
        assert name in message, f"Expected {name!r} in allowed set of error message: {message}"


@pytest.mark.parametrize("algorithm_id", [2, 3])
def test_core_run_svd_rejects_retired_algorithm_ids(algorithm_id):
    """Private `_core.run_svd` calls must not bypass Python SVD policy."""
    X_sparse = _create_test_matrix(
        n_obs=32, n_vars=24, density=0.3, as_sparse=True, random_state=2
    ).tocsr()
    X_dense = X_sparse.toarray()

    with pytest.raises(RuntimeError, match=r"unsupported SVD algorithm id"):
        _core.run_svd(X_sparse, 4, 0, 0, algorithm_id, False)

    with pytest.raises(RuntimeError, match=r"unsupported SVD algorithm id"):
        _core.run_svd(X_dense, 4, 0, 0, algorithm_id, False)


@pytest.mark.parametrize("algorithm_id", [2, 3])
def test_core_reduce_kernel_rejects_retired_algorithm_ids(algorithm_id):
    """Private `_core.reduce_kernel` calls must also reject retired SVD IDs."""
    X_sparse = _create_test_matrix(
        n_obs=32, n_vars=24, density=0.3, as_sparse=True, random_state=3
    ).tocsr()
    X_dense = X_sparse.toarray()

    with pytest.raises(RuntimeError, match=r"unsupported SVD algorithm id"):
        _core.reduce_kernel(X_sparse, 4, algorithm_id, 0, 0, False)

    with pytest.raises(RuntimeError, match=r"unsupported SVD algorithm id"):
        _core.reduce_kernel(X_dense, 4, algorithm_id, 0, 0, False)


@pytest.mark.parametrize("algorithm_id", [2, 3])
def test_core_backed_operator_rejects_retired_algorithm_ids(tmp_path, algorithm_id):
    """Backed `_core` SVD entry points expose only Lanczos/Halko to Python."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    X_sparse = _create_test_matrix(
        n_obs=32, n_vars=24, density=0.3, as_sparse=True, random_state=4
    ).tocsr()
    adata_backed, h5ad_path = _create_backed_anndata(
        X_sparse, tmp_path, prefix=f"core_retired_{algorithm_id}"
    )

    if hasattr(adata_backed, "file") and adata_backed.file is not None:
        adata_backed.file.close()

    try:
        op = _core.create_backed_operator(str(h5ad_path), "/X", 16)

        with pytest.raises(RuntimeError, match=r"unsupported SVD algorithm id"):
            _core.run_svd(op, 4, 0, 0, algorithm_id, False)

        with pytest.raises(RuntimeError, match=r"unsupported SVD algorithm id"):
            _core.reduce_kernel(op, 4, algorithm_id, 0, 0, False)
    finally:
        if h5ad_path.exists():
            h5ad_path.unlink()


def test_lanczos_sparse_accepts_int64_indices():
    """Lanczos on scipy CSR with int64 `indices`/`indptr` completes correctly."""
    X32 = _create_test_matrix(
        n_obs=200, n_vars=120, density=0.15, as_sparse=True, random_state=7
    )
    X32 = sp.csr_matrix(X32).astype(np.float64)
    assert X32.indices.dtype == np.int32
    assert X32.indptr.dtype == np.int32

    X64 = sp.csr_matrix(X32, copy=True)
    X64.indices = X32.indices.astype(np.int64, copy=True)
    X64.indptr = X32.indptr.astype(np.int64, copy=True)
    assert X64.indices.dtype == np.int64
    assert X64.indptr.dtype == np.int64

    n_components = 10
    result32 = an.run_svd(X32, n_components=n_components, algorithm="lanczos", seed=42, verbose=False)
    result64 = an.run_svd(X64, n_components=n_components, algorithm="lanczos", seed=42, verbose=False)

    np.testing.assert_allclose(result32["d"], result64["d"], rtol=1e-10, atol=1e-12)
    _validate_svd_result(result64, X64, n_components)


# ============================================================================
# Thread counts
# ============================================================================

def test_sparse_lanczos_does_not_depend_on_the_thread_count(tmp_path):
    """Lanczos on sparse input, and what is computed from it, has the same bits on every team.

    The team size is fixed when the process starts, hence the subprocesses. The matrix is large
    enough for all kernels to use the team.
    """
    code = textwrap.dedent(
        f"""
        import hashlib, sys
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        import anndata as ad
        import numpy as np
        import actionet as an
        from test_batch_correction_parity import _make_synthetic_adata

        def show(name, x):
            print("bits", name, hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest())

        a = _make_synthetic_adata(4000, 900, 6, seed=1)
        path = sys.argv[1]
        a.write_h5ad(path)
        backed = ad.read_h5ad(path, backed="r")
        for source, X in (("memory", a.X), ("backed", backed)):
            svd = an.run_svd(X, n_components=20, algorithm="lanczos", seed=0, verbose=False)
            for name in "udv":
                show(f"{{source}} {{name}}", svd[name])
        backed.file.close()
        an.reduce_kernel(a, n_components=20, svd_algorithm="lanczos", seed=0, verbose=False)
        an.correct_batch_effect(a, batch_key="batch")
        for slot in ("obsm", "varm"):
            for name in sorted(getattr(a, slot).keys()):
                show(f"{{slot}} {{name}}", getattr(a, slot)[name])
        """
    )
    results = {}
    for threads in (1, 4, 8):
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "HDF5_USE_FILE_LOCKING": "FALSE"}
        proc = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / f"{threads}.h5ad")],
            capture_output=True, text=True, timeout=300, env=env,
        )
        assert proc.returncode == 0, proc.stderr
        results[threads] = [line for line in proc.stdout.splitlines() if line.startswith("bits ")]
    assert len(results[1]) >= 14
    assert results[4] == results[1]
    assert results[8] == results[1]


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_backed_sparse_lanczos_explicit_n_threads_bitwise(tmp_path, fmt):
    """Backed sparse Lanczos with explicit `backed_n_threads=4` matches `backed_n_threads=1` bitwise."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    X_sparse = _create_test_matrix(
        n_obs=300, n_vars=120, density=0.12, rank=25, as_sparse=True, random_state=901
    )
    X_sparse = X_sparse.tocsr() if fmt == "csr" else X_sparse.tocsc()
    path = tmp_path / f"lanczos_threads_{fmt}.h5ad"
    ad.AnnData(X=X_sparse).write_h5ad(path)
    adata_backed = ad.read_h5ad(path, backed="r")
    try:
        res1 = an.run_svd(
            adata_backed,
            n_components=10,
            algorithm="lanczos",
            seed=0,
            verbose=False,
            backed_chunk_size=64,
            backed_n_threads=1,
        )
        res4 = an.run_svd(
            adata_backed,
            n_components=10,
            algorithm="lanczos",
            seed=0,
            verbose=False,
            backed_chunk_size=64,
            backed_n_threads=4,
        )
    finally:
        adata_backed.file.close()

    for key in ("u", "d", "v"):
        np.testing.assert_array_equal(res4[key], res1[key])


def test_sparse_operator_lanczos_n_threads_1_vs_4_bitwise():
    """In-memory `SparseMatrixOperator` Lanczos (CSR and CSC) matches bitwise at 1 vs 4 threads."""
    code = textwrap.dedent(
        """
        import hashlib
        import numpy as np
        import scipy.sparse as sp
        import actionet as an

        rng = np.random.default_rng(7)
        X = sp.random(600, 200, density=0.1, format="csr", random_state=7)
        X.data = rng.uniform(0.5, 5.0, size=X.nnz)
        for fmt, mat in (("csr", X.tocsr()), ("csc", X.tocsc())):
            res = an.run_svd(mat, n_components=12, algorithm="lanczos", seed=0, verbose=False)
            for key in ("u", "d", "v"):
                digest = hashlib.sha1(np.ascontiguousarray(res[key]).tobytes()).hexdigest()
                print("bits", fmt, key, digest)
        """
    )
    outputs = {}
    for threads in (1, 4):
        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=180, env=env,
        )
        assert proc.returncode == 0, proc.stderr
        outputs[threads] = [line for line in proc.stdout.splitlines() if line.startswith("bits ")]
    assert len(outputs[1]) == 6
    assert outputs[4] == outputs[1]


# ============================================================================
# Regression tests: SVD backend / algorithm provenance metadata
# ============================================================================


_SVD_METADATA_KEYS = (
    "svd_algorithm",
    "svd_algorithm_name",
    "svd_backend_requested",
    "svd_backend_resolved",
)


@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_run_svd_emits_backend_metadata_inmemory_sparse(algorithm):
    """`run_svd` must attach backend/algorithm provenance on the non-operator path."""
    X = _create_test_matrix(
        n_obs=64, n_vars=32, density=0.25, as_sparse=True, random_state=17
    )
    result = an.run_svd(
        X,
        n_components=6,
        algorithm=algorithm,
        seed=42,
        verbose=False,
        return_operator_compatible=False,
    )

    for key in _SVD_METADATA_KEYS:
        assert key in result, f"expected {key!r} in run_svd result, got {sorted(result)}"

    assert result["svd_algorithm"] == (0 if algorithm == "lanczos" else 1)
    assert result["svd_algorithm_name"] == algorithm
    assert result["svd_backend_requested"] == "cpu"
    assert result["svd_backend_resolved"] == "cpu"


@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_run_svd_emits_backend_metadata_inmemory_dense(algorithm):
    """Dense in-memory path must also emit backend/algorithm provenance."""
    X = _create_test_matrix(
        n_obs=64, n_vars=32, density=1.0, as_sparse=False, random_state=19
    )
    result = an.run_svd(
        X,
        n_components=6,
        algorithm=algorithm,
        seed=42,
        verbose=False,
        return_operator_compatible=False,
    )

    for key in _SVD_METADATA_KEYS:
        assert key in result
    assert result["svd_algorithm_name"] == algorithm


@pytest.mark.parametrize("algorithm", ["lanczos", "halko"])
def test_run_svd_emits_backend_metadata_backed(algorithm, tmp_path):
    """Backed streaming path must emit the same provenance keys as in-memory."""
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    X = _create_test_matrix(
        n_obs=80, n_vars=48, density=0.2, as_sparse=True, random_state=21
    )
    adata_backed, h5ad_path = _create_backed_anndata(
        X, tmp_path, prefix=f"backend_meta_{algorithm}"
    )
    try:
        result = an.run_svd(
            adata_backed,
            n_components=6,
            algorithm=algorithm,
            seed=42,
            verbose=False,
            return_operator_compatible=False,
            backed_chunk_size=4096,
        )
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()

    for key in _SVD_METADATA_KEYS:
        assert key in result
    assert result["svd_algorithm_name"] == algorithm
    assert result["svd_backend_resolved"] == "cpu"


def test_run_svd_operator_compatible_omits_backend_metadata():
    """`return_operator_compatible=True` returns only the u/d/v triple."""
    X = _create_test_matrix(
        n_obs=48, n_vars=24, density=0.3, as_sparse=True, random_state=23
    )
    result = an.run_svd(
        X,
        n_components=5,
        algorithm="lanczos",
        seed=42,
        verbose=False,
        return_operator_compatible=True,
    )
    assert set(result) == {"u", "d", "v"}


def test_reduce_kernel_persists_backend_metadata_inmemory():
    """`reduce_kernel` writes backend/algorithm provenance into ``uns[<key>_reduction_params]``."""
    X = _create_test_matrix(
        n_obs=64, n_vars=32, density=0.25, as_sparse=True, random_state=25
    )
    adata = ad.AnnData(X=X)
    an.reduce_kernel(adata, n_components=6, svd_algorithm="halko", seed=42, verbose=False)

    params = adata.uns["action_reduction_params"]
    for key in _SVD_METADATA_KEYS:
        assert key in params, f"expected {key!r} in reduce_kernel params, got {sorted(params)}"

    assert params["svd_algorithm"] == 1
    assert params["svd_algorithm_name"] == "halko"
    assert params["svd_backend_requested"] == "cpu"
    assert params["svd_backend_resolved"] == "cpu"
    assert params["used_precomputed_svd"] is False
    assert params["operator_mode"] is False


def test_reduce_kernel_precomputed_svd_marks_algorithm_none():
    """When a precomputed SVD is supplied, no in-house algorithm was run.

    The persisted metadata must therefore report ``svd_algorithm=None`` /
    ``svd_algorithm_name="none"`` instead of the resolved-but-unused id;
    ``used_precomputed_svd`` should be True.
    """
    X = _create_test_matrix(
        n_obs=64, n_vars=32, density=0.25, as_sparse=True, random_state=27
    )
    svd = an.run_svd(X, n_components=6, algorithm="lanczos", seed=42, verbose=False)

    adata = ad.AnnData(X=X)
    an.reduce_kernel(
        adata,
        n_components=6,
        svd_algorithm="halko",
        precomputed_svd=svd,
        verbose=False,
    )

    params = adata.uns["action_reduction_params"]
    assert params["svd_algorithm"] is None
    assert params["svd_algorithm_name"] == "none"
    assert params["used_precomputed_svd"] is True
    assert params["svd_backend_requested"] == "cpu"
    assert params["svd_backend_resolved"] == "cpu"


def test_reduce_kernel_persists_backend_metadata_backed(tmp_path):
    """Backed `reduce_kernel` writes the same provenance keys as in-memory,
    and reports ``operator_mode=True``.
    """
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    X = _create_test_matrix(
        n_obs=80, n_vars=48, density=0.2, as_sparse=True, random_state=29
    )
    adata_backed, h5ad_path = _create_backed_anndata(
        X, tmp_path, prefix="reduce_kernel_backed_meta"
    )
    try:
        an.reduce_kernel(
            adata_backed,
            n_components=6,
            svd_algorithm="halko",
            seed=42,
            verbose=False,
        )
        params = dict(adata_backed.uns["action_reduction_params"])
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()

    for key in _SVD_METADATA_KEYS:
        assert key in params, f"expected {key!r} in backed reduce_kernel params, got {sorted(params)}"

    assert params["svd_algorithm"] == 1
    assert params["svd_algorithm_name"] == "halko"
    assert params["svd_backend_requested"] == "cpu"
    assert params["svd_backend_resolved"] == "cpu"
    assert params["used_precomputed_svd"] is False
    assert params["operator_mode"] is True


def test_reduce_kernel_precomputed_svd_marks_algorithm_none_backed(tmp_path):
    """Backed ``reduce_kernel(precomputed_svd=...)`` also records
    ``svd_algorithm=None`` / ``svd_algorithm_name="none"``.

    The backed precomputed-SVD short-circuit dispatches ``_core.reduce_kernel_from_svd``
    over a backed operator; this test guards its provenance contract explicitly.
    """
    os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

    X = _create_test_matrix(
        n_obs=80, n_vars=48, density=0.2, as_sparse=True, random_state=31
    )
    svd = an.run_svd(X, n_components=6, algorithm="lanczos", seed=42, verbose=False)

    adata_backed, h5ad_path = _create_backed_anndata(
        X, tmp_path, prefix="reduce_kernel_backed_precomputed"
    )
    try:
        an.reduce_kernel(
            adata_backed,
            n_components=6,
            svd_algorithm="halko",
            precomputed_svd=svd,
            verbose=False,
        )
        params = dict(adata_backed.uns["action_reduction_params"])
    finally:
        if hasattr(adata_backed, "file") and adata_backed.file is not None:
            adata_backed.file.close()
        if h5ad_path.exists():
            h5ad_path.unlink()

    assert params["svd_algorithm_name"] == "none"
    assert params["used_precomputed_svd"] is True
    assert params["operator_mode"] is True
    assert params["svd_backend_requested"] == "cpu"
    assert params["svd_backend_resolved"] == "cpu"
    assert params.get("svd_algorithm") is None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
