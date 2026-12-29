"""Parity checks and RSS micro-benchmark for the three backed-mode stages
affected by the orientation-unification memory regressions:
  - reduce_kernel
  - build_network
  - compute_network_diffusion

Part A tests assert structural equivalence and contiguity.
Part B prints peak RSS deltas per stage (informational, always passes).
Part C bounds the backed sparse operator's automatic NNZ chunk target.
Part D checks that closing a backed sparse operator frees its block buffers.
"""

import gc
import math
import os
import sys
import threading
import time

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from .conftest import make_test_adata, open_backed

try:
    import actionet as an

    _has_ext = hasattr(an, "_core")
except Exception:
    _has_ext = False

requires_ext = pytest.mark.skipif(not _has_ext, reason="C extension not built")

_N_CELLS = 96
_N_GENES = 72
_SEED = 42
_N_COMPONENTS = 12
_K_MIN = 2
_K_MAX = 6
_CHUNK = 32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _prepare_pair(tmp_path):
    """Return (adata_mem, adata_backed) both normalised."""
    adata_mem = make_test_adata(n_cells=_N_CELLS, n_genes=_N_GENES, sparse_fmt="csr", seed=_SEED)
    an.normalize_anndata(adata_mem, target_sum=1e4, inplace=True)
    adata_backed = open_backed(tmp_path, adata_mem)
    return adata_mem, adata_backed


def _run_through_build_network(adata, *, backed_chunk_size=None, return_c_matrices=True):
    """Run reduce_kernel -> run_action -> build_network on *adata*."""
    kw = {"backed_chunk_size": backed_chunk_size} if backed_chunk_size else {}
    an.reduce_kernel(adata, n_components=_N_COMPONENTS, seed=1, inplace=True, **kw)
    an.run_action(
        adata,
        reduction_key="action",
        k_min=_K_MIN,
        k_max=_K_MAX,
        n_threads=1,
        return_c_matrices=return_c_matrices,
        inplace=True,
    )
    an.build_network(adata, obsm_key="H_stacked", key_added="actionet", n_threads=1, inplace=True)


def _subspace_overlap(A, B):
    """Compute mean principal angle cosine between column spaces of A and B.

    Returns a value in [0, 1]; 1.0 means identical subspaces.
    """
    Q_a, _ = np.linalg.qr(A)
    Q_b, _ = np.linalg.qr(B)
    svs = np.linalg.svd(Q_a.T @ Q_b, compute_uv=False)
    return float(np.mean(np.minimum(svs, 1.0)))


# ===================================================================
# Part A: Parity checks
# ===================================================================


@requires_ext
class TestReduceKernelParity:
    """Backed vs in-memory reduce_kernel must produce structurally equivalent results."""

    def test_shapes_match(self, tmp_path):
        adata_mem, adata_backed = _prepare_pair(tmp_path)

        an.reduce_kernel(adata_mem, n_components=_N_COMPONENTS, seed=1, inplace=True)
        an.reduce_kernel(
            adata_backed, n_components=_N_COMPONENTS, seed=1,
            backed_chunk_size=_CHUNK, inplace=True,
        )

        assert adata_mem.obsm["action"].shape == adata_backed.obsm["action"].shape
        assert adata_mem.varm["action_U"].shape == adata_backed.varm["action_U"].shape

    def test_subspace_overlap(self, tmp_path):
        """Lanczos vs Halko produce different bases; check subspace overlap >= 0.8."""
        adata_mem, adata_backed = _prepare_pair(tmp_path)

        an.reduce_kernel(adata_mem, n_components=_N_COMPONENTS, seed=1, inplace=True)
        an.reduce_kernel(
            adata_backed, n_components=_N_COMPONENTS, seed=1,
            backed_chunk_size=_CHUNK, inplace=True,
        )

        overlap = _subspace_overlap(adata_mem.obsm["action"], adata_backed.obsm["action"])
        assert overlap >= 0.80, f"Subspace overlap too low: {overlap:.3f}"

    def test_output_contiguity(self, tmp_path):
        adata_mem, adata_backed = _prepare_pair(tmp_path)

        an.reduce_kernel(adata_mem, n_components=_N_COMPONENTS, seed=1, inplace=True)
        an.reduce_kernel(
            adata_backed, n_components=_N_COMPONENTS, seed=1,
            backed_chunk_size=_CHUNK, inplace=True,
        )

        for key in ("action", "action_B"):
            if key in adata_mem.obsm:
                arr = np.asarray(adata_mem.obsm[key])
                assert arr.flags["C_CONTIGUOUS"], f"in-memory obsm['{key}'] not C-contiguous"
            if key in adata_backed.obsm:
                arr = np.asarray(adata_backed.obsm[key])
                assert arr.flags["C_CONTIGUOUS"], f"backed obsm['{key}'] not C-contiguous"


@requires_ext
class TestBuildNetworkParity:
    """Backed vs in-memory build_network must produce structurally similar graphs."""

    def test_parity(self, tmp_path):
        adata_mem, adata_backed = _prepare_pair(tmp_path)

        _run_through_build_network(adata_mem)
        _run_through_build_network(adata_backed, backed_chunk_size=_CHUNK)

        assert "C_stacked" in adata_mem.obsm and "C_merged" in adata_mem.obsm
        assert "C_stacked" in adata_backed.obsm and "C_merged" in adata_backed.obsm

        g_mem = adata_mem.obsp["actionet"]
        g_bak = adata_backed.obsp["actionet"]

        assert g_mem.shape == g_bak.shape, "Graph shape mismatch"
        # NNZ may differ slightly due to different SVD bases; check within 30%.
        ratio = g_bak.nnz / max(g_mem.nnz, 1)
        assert 0.7 <= ratio <= 1.3, f"Graph NNZ ratio out of range: {ratio:.2f}"

    def test_parity_without_c_matrices(self, tmp_path):
        adata_mem, adata_backed = _prepare_pair(tmp_path)

        _run_through_build_network(adata_mem, return_c_matrices=False)
        _run_through_build_network(
            adata_backed, backed_chunk_size=_CHUNK, return_c_matrices=False
        )

        assert "C_stacked" not in adata_mem.obsm and "C_merged" not in adata_mem.obsm
        assert "C_stacked" not in adata_backed.obsm and "C_merged" not in adata_backed.obsm

        g_mem = adata_mem.obsp["actionet"]
        g_bak = adata_backed.obsp["actionet"]
        assert g_mem.shape == g_bak.shape, "Graph shape mismatch (no-C mode)"

    def test_h_outputs_match_with_and_without_c_matrices(self, tmp_path):
        adata_base = make_test_adata(n_cells=_N_CELLS, n_genes=_N_GENES, sparse_fmt="csr", seed=_SEED)
        an.normalize_anndata(adata_base, target_sum=1e4, inplace=True)
        an.reduce_kernel(adata_base, n_components=_N_COMPONENTS, seed=1, inplace=True)

        adata_with_c = adata_base.copy()
        adata_without_c = adata_base.copy()

        an.run_action(
            adata_with_c,
            reduction_key="action",
            k_min=_K_MIN,
            k_max=_K_MAX,
            n_threads=1,
            return_c_matrices=True,
            inplace=True,
        )
        an.run_action(
            adata_without_c,
            reduction_key="action",
            k_min=_K_MIN,
            k_max=_K_MAX,
            n_threads=1,
            return_c_matrices=False,
            inplace=True,
        )

        np.testing.assert_allclose(
            np.asarray(adata_with_c.obsm["H_stacked"]),
            np.asarray(adata_without_c.obsm["H_stacked"]),
            atol=1e-10,
            err_msg="H_stacked changed when C matrices were disabled",
        )
        np.testing.assert_allclose(
            np.asarray(adata_with_c.obsm["H_merged"]),
            np.asarray(adata_without_c.obsm["H_merged"]),
            atol=1e-10,
            err_msg="H_merged changed when C matrices were disabled",
        )
        np.testing.assert_array_equal(
            np.asarray(adata_with_c.obs["assigned_archetype"]),
            np.asarray(adata_without_c.obs["assigned_archetype"]),
            err_msg="Assignments changed when C matrices were disabled",
        )

        assert "C_stacked" in adata_with_c.obsm and "C_merged" in adata_with_c.obsm
        assert "C_stacked" not in adata_without_c.obsm and "C_merged" not in adata_without_c.obsm


@requires_ext
class TestNetworkDiffusionParity:
    """Diffusion from the same graph and scores must give equivalent results."""

    def test_self_consistency(self, tmp_path):
        """Run diffusion twice on the same in-memory data; results must match exactly."""
        adata_mem, _ = _prepare_pair(tmp_path)
        _run_through_build_network(adata_mem)

        an.compute_network_diffusion(
            adata_mem, scores="H_merged", network_key="actionet",
            key_added="archetype_footprint", n_threads=1, inplace=True,
        )
        fp1 = adata_mem.obsm["archetype_footprint"].copy()

        an.compute_network_diffusion(
            adata_mem, scores="H_merged", network_key="actionet",
            key_added="archetype_footprint", n_threads=1, inplace=True,
        )
        fp2 = adata_mem.obsm["archetype_footprint"]

        np.testing.assert_allclose(fp1, fp2, atol=1e-10,
                                   err_msg="Diffusion not deterministic")

    def test_backed_runs_without_error(self, tmp_path):
        """Backed mode pipeline through diffusion completes successfully."""
        _, adata_backed = _prepare_pair(tmp_path)
        _run_through_build_network(adata_backed, backed_chunk_size=_CHUNK)
        an.compute_network_diffusion(
            adata_backed, scores="H_merged", network_key="actionet",
            key_added="archetype_footprint", n_threads=1, inplace=True,
        )
        fp = adata_backed.obsm["archetype_footprint"]
        assert fp.shape[0] == _N_CELLS
        assert fp.shape[1] > 0
        assert np.all(np.isfinite(fp)), "Diffusion output contains non-finite values"


# ===================================================================
# Part C: Backed sparse auto chunk target
# ===================================================================

# Bytes of one nonzero while a block is decoded, for the float64 values and int32 indices
# of the fixtures below: both arrays are decoded in the buffers they were read into. (It was
# 16, for a double and a uint64 index, before the decode kept the widths of the file.)
_BYTES_PER_NNZ = 12
_AUTO_TARGET_BYTE_CAP = 256 * 1024 * 1024
_AUTO_TARGET_FRACTION = 0.5
_DEFAULT_BACKED_CHUNK = 8192


def _write_fixed_row_nnz(path, fmt, *, n_obs, n_var, nnz_per_row, seed=7):
    """Write an h5ad whose rows each hold exactly ``nnz_per_row`` entries.

    Returns ``(path, nnz)``.
    """
    rng = np.random.default_rng(seed)
    rows = np.repeat(np.arange(n_obs), nnz_per_row)
    cols = (rows + np.tile(np.arange(nnz_per_row), n_obs)) % n_var
    vals = rng.integers(1, 10, size=rows.size).astype(np.float64)
    X = sp.coo_matrix((vals, (rows, cols)), shape=(n_obs, n_var)).asformat(fmt)
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(n_var)])
    ad.AnnData(X=X, obs=obs, var=var).write_h5ad(path)
    return str(path), int(X.nnz)


def _resolved_target_chunk_nnz(path, **kwargs):
    op = an._core.create_backed_operator(
        file_path=path, group_path="/X", n_threads=1, **kwargs,
    )
    try:
        return int(op.target_chunk_nnz)
    finally:
        an._core.close_backed_operator(op)


def _row_equivalent_target(chunk_size, nnz, n_obs):
    return max(1, math.ceil(_AUTO_TARGET_FRACTION * (chunk_size * (nnz / n_obs))))


@requires_ext
class TestBackedSparseAutoChunkTarget:
    """The auto NNZ target is sized in observation rows and capped at 256 MiB."""

    def test_csr_target_unchanged_below_cap(self, tmp_path):
        n_obs, chunk_size = 300, 64
        path, nnz = _write_fixed_row_nnz(
            tmp_path / "csr.h5ad", "csr", n_obs=n_obs, n_var=30, nnz_per_row=6,
        )
        expected = _row_equivalent_target(chunk_size, nnz, n_obs)
        assert expected * _BYTES_PER_NNZ < _AUTO_TARGET_BYTE_CAP

        assert _resolved_target_chunk_nnz(path, chunk_size=chunk_size) == expected

    def test_csc_target_matches_csr_target(self, tmp_path):
        n_obs, n_var, chunk_size = 300, 30, 64
        shape_kw = dict(n_obs=n_obs, n_var=n_var, nnz_per_row=6)
        csr_path, nnz = _write_fixed_row_nnz(tmp_path / "csr.h5ad", "csr", **shape_kw)
        csc_path, _ = _write_fixed_row_nnz(tmp_path / "csc.h5ad", "csc", **shape_kw)

        csc_target = _resolved_target_chunk_nnz(csc_path, chunk_size=chunk_size)
        assert csc_target == _resolved_target_chunk_nnz(csr_path, chunk_size=chunk_size)
        assert csc_target == _row_equivalent_target(chunk_size, nnz, n_obs)

    def test_csc_target_within_budget_for_tall_matrix(self, tmp_path):
        """Per-gene NNZ grows with cell count; the CSC target must not."""
        n_obs, n_var = 20_000, 20
        path, nnz = _write_fixed_row_nnz(
            tmp_path / "csc_tall.h5ad", "csc", n_obs=n_obs, n_var=n_var, nnz_per_row=10,
        )
        per_column_target = _row_equivalent_target(_DEFAULT_BACKED_CHUNK, nnz, n_var)
        assert per_column_target * _BYTES_PER_NNZ > _AUTO_TARGET_BYTE_CAP

        target = _resolved_target_chunk_nnz(path, chunk_size=_DEFAULT_BACKED_CHUNK)
        assert target * _BYTES_PER_NNZ <= _AUTO_TARGET_BYTE_CAP
        assert target == _row_equivalent_target(_DEFAULT_BACKED_CHUNK, nnz, n_obs)

    @pytest.mark.parametrize("fmt", ["csr", "csc"])
    def test_auto_target_capped_at_byte_budget(self, tmp_path, fmt):
        n_obs, chunk_size = 300, 2**31 - 1
        path, nnz = _write_fixed_row_nnz(
            tmp_path / f"{fmt}.h5ad", fmt, n_obs=n_obs, n_var=30, nnz_per_row=6,
        )
        uncapped = _row_equivalent_target(chunk_size, nnz, n_obs)
        assert uncapped * _BYTES_PER_NNZ > _AUTO_TARGET_BYTE_CAP

        target = _resolved_target_chunk_nnz(path, chunk_size=chunk_size)
        assert target == _AUTO_TARGET_BYTE_CAP // _BYTES_PER_NNZ

    @pytest.mark.parametrize("fmt", ["csr", "csc"])
    def test_explicit_byte_target_is_not_capped(self, tmp_path, fmt):
        path, _ = _write_fixed_row_nnz(
            tmp_path / f"{fmt}.h5ad", fmt, n_obs=300, n_var=30, nnz_per_row=6,
        )
        explicit_bytes = 4 * _AUTO_TARGET_BYTE_CAP

        target = _resolved_target_chunk_nnz(
            path, chunk_size=64, io_target_chunk_bytes=explicit_bytes,
        )
        assert target == explicit_bytes // _BYTES_PER_NNZ


# ===================================================================
# Part D: close() frees the block buffers
# ===================================================================

# 64 MB of indices and 128 MB of decoded values: above glibc's largest mmap threshold (32 MB),
# so the allocator returns them to the OS when they are freed. (The 16 MB of raw values may
# stay in the heap.)
_CACHE_NNZ = 16_000_000
# The fixture stores uint8 values and int32 indices: a nonzero takes its raw value (1 byte),
# its decoded double (8) and its index (4, decoded in place).
_CACHE_BYTES_PER_NNZ = 13


def _write_compressible_sparse(path, fmt, *, nnz):
    """Write a sparse h5ad with ``nnz`` stored ones directly, small on disk.

    Rows (CSR) or columns (CSC) each hold 200 entries at regular positions.
    """
    import h5py

    per_major, n_minor = 200, 2_000
    n_major = nnz // per_major
    with h5py.File(path, "w") as f:
        group = f.create_group("X")
        group.attrs["encoding-type"] = f"{fmt}_matrix"
        group.attrs["encoding-version"] = "0.1.0"
        shape = (n_major, n_minor) if fmt == "csr" else (n_minor, n_major)
        group.attrs["shape"] = np.asarray(shape, dtype=np.int64)
        opts = dict(compression="gzip", compression_opts=1, shuffle=True, chunks=(1 << 20,))
        group.create_dataset("data", data=np.ones(nnz, dtype=np.uint8), **opts)
        indices = np.tile(np.arange(0, n_minor, n_minor // per_major, dtype=np.int32), n_major)
        group.create_dataset("indices", data=indices, **opts)
        group.create_dataset("indptr", data=np.arange(0, nnz + 1, per_major, dtype=np.int64))
    return str(path), shape


@requires_ext
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_close_frees_chunk_cache(tmp_path, fmt):
    """The block buffers (13 bytes per stored value here) leave the process at ``close()``."""
    psutil = pytest.importorskip("psutil")
    process = psutil.Process(os.getpid())

    def rss_mb():
        return process.memory_info().rss / (1024 * 1024)

    path, shape = _write_compressible_sparse(tmp_path / f"cache_{fmt}.h5ad", fmt, nnz=_CACHE_NNZ)
    cache_mb = _CACHE_NNZ * _CACHE_BYTES_PER_NNZ / (1024 * 1024)

    # One block holds the whole matrix, so it stays in the buffers after the pass.
    op = an._core.create_backed_operator(
        file_path=path, group_path="/X", n_threads=1,
        chunk_size=max(shape), io_target_chunk_bytes=2 * _CACHE_NNZ * _CACHE_BYTES_PER_NNZ,
    )
    try:
        assert tuple(op.shape) == shape
        gc.collect()
        before = rss_mb()
        row_sum, _, _ = an._core.backed_row_stats(op)
        assert row_sum.sum() == _CACHE_NNZ
        del row_sum
        gc.collect()
        cached = rss_mb()
    finally:
        an._core.close_backed_operator(op)
    closed = rss_mb()

    # Tolerant bounds: other allocations move by a few MB between the samples.
    assert cached - before > 0.7 * cache_mb, (
        f"expected the {cache_mb:.0f} MB of block buffers in memory after a pass, RSS grew {cached - before:.0f} MB")
    assert cached - closed > 0.7 * cache_mb, (
        f"close() freed {cached - closed:.0f} MB of the {cache_mb:.0f} MB of block buffers")


# ===================================================================
# Part B: RSS micro-benchmark
# ===================================================================

def _get_rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except ImportError:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024


def _measure_peak_rss(func):
    """Run *func* while sampling RSS; return peak delta in MB."""
    gc.collect()
    baseline = _get_rss_mb()
    peak = baseline
    stop_event = threading.Event()

    def sampler():
        nonlocal peak
        while not stop_event.is_set():
            current = _get_rss_mb()
            if current > peak:
                peak = current
            time.sleep(0.005)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
        func()
    finally:
        stop_event.set()
        t.join(timeout=1.0)
    return peak - baseline


@requires_ext
@pytest.mark.benchmark
class TestRSSBenchmark:
    """Measure peak RSS delta for each stage in both modes.

    Always passes -- informational output only.  Run with ``-s`` to see output.
    """

    def test_rss_stages(self, tmp_path):
        results = {}

        for mode in ("in_memory", "backed"):
            adata_base = make_test_adata(
                n_cells=_N_CELLS, n_genes=_N_GENES, sparse_fmt="csr", seed=_SEED,
            )
            an.normalize_anndata(adata_base, target_sum=1e4, inplace=True)

            if mode == "backed":
                adata = open_backed(tmp_path / mode, adata_base)
                kw = {"backed_chunk_size": _CHUNK}
            else:
                adata = adata_base
                kw = {}

            results[("reduce_kernel", mode)] = _measure_peak_rss(
                lambda: an.reduce_kernel(
                    adata, n_components=_N_COMPONENTS, seed=1, inplace=True, **kw,
                )
            )

            an.run_action(
                adata, reduction_key="action",
                k_min=_K_MIN, k_max=_K_MAX, n_threads=1, inplace=True,
            )

            results[("build_network", mode)] = _measure_peak_rss(
                lambda: an.build_network(
                    adata, obsm_key="H_stacked", key_added="actionet",
                    n_threads=1, inplace=True,
                )
            )

            results[("network_diffusion", mode)] = _measure_peak_rss(
                lambda: an.compute_network_diffusion(
                    adata, scores="H_merged", network_key="actionet",
                    key_added="archetype_footprint", n_threads=1, inplace=True,
                )
            )

        print("\n--- RSS Micro-Benchmark (peak RSS delta in MB) ---")
        for stage in ("reduce_kernel", "build_network", "network_diffusion"):
            bak = results.get((stage, "backed"), 0.0)
            mem = results.get((stage, "in_memory"), 0.0)
            print(f"[RSS] {stage:<24s} backed: {bak:7.1f} MB  in_memory: {mem:7.1f} MB")
        print("---------------------------------------------------")
