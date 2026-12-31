"""Parity checks and RSS micro-benchmark for the three backed-mode stages
affected by the orientation-unification memory regressions:
  - reduce_kernel
  - build_network
  - compute_network_diffusion

Part A tests assert structural equivalence and contiguity.
Part B prints peak RSS deltas per stage (informational, always passes).
Part C bounds the backed sparse operator's automatic NNZ chunk target.
Part D checks that closing a backed sparse operator frees its block buffers.
Part E checks the memory of the resident store: kept within the budget, streamed over it.

Parts D and E bound how much the memory of a process grows. Each of their measurements
runs in a process of its own: an allocator builds buffers from memory that earlier code
freed, without any growth, so in the process of the tests the numbers would depend on
the tests that ran before.
"""

import concurrent.futures
import gc
import math
import multiprocessing
import os
import sys
import threading
import time

import numpy as np
import pytest
import scipy.sparse as sp

from .conftest import make_test_adata, open_backed
from .helpers import open_operator, write_anndata, write_arrays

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
    return write_anndata(path, X), int(X.nnz)


def _resolved_target_chunk_nnz(path, **kwargs):
    op = open_operator(path, n_threads=1, **kwargs)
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
# macOS may count memory that was freed as resident until the system needs it.
_FREED_MEMORY_LEAVES_THE_RSS = sys.platform != "darwin"


def _write_compressible_sparse(path, fmt, *, nnz):
    """Write a sparse h5ad with ``nnz`` stored ones directly, small on disk.

    Rows (CSR) or columns (CSC) each hold 200 entries at regular positions.
    """
    per_major, n_minor = 200, 2_000
    n_major = nnz // per_major
    shape = (n_major, n_minor) if fmt == "csr" else (n_minor, n_major)
    indices = np.tile(np.arange(0, n_minor, n_minor // per_major, dtype=np.int32), n_major)
    write_arrays(path, fmt, shape, np.ones(nnz, dtype=np.uint8), indices, np.arange(0, nnz + 1, per_major, dtype=np.int64),
                 compression="gzip", compression_opts=1, shuffle=True, chunks=(1 << 20,))
    return str(path), shape


def _in_fresh_process(measure, *args, **kwargs):
    """``measure(*args, **kwargs)`` in a new process, which imports the package and nothing else."""
    spawn = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=spawn) as pool:
        return pool.submit(measure, *args, **kwargs).result()


def _settled_rss_mb():
    """The RSS without garbage and, with glibc, without the free pages of the heap (left by the imports)."""
    gc.collect()
    try:
        import ctypes

        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):
        pass
    return _get_rss_mb()


def _one_block_operator_memory(path, shape):
    """RSS in MB before, after a pass and after ``close()``, for two operators in turn."""
    samples = []
    for _ in range(2):
        # One block holds the whole matrix, so it stays in the buffers after the pass.
        op = open_operator(path, n_threads=1, chunk_size=max(shape),
                           io_target_chunk_bytes=2 * _CACHE_NNZ * _CACHE_BYTES_PER_NNZ)
        try:
            assert tuple(op.shape) == shape
            before = _settled_rss_mb()
            row_sum, _, _ = an._core._debug.backed_row_stats(op)
            assert row_sum.sum() == _CACHE_NNZ
            del row_sum
            cached = _settled_rss_mb()
        finally:
            an._core.close_backed_operator(op)
        samples.append((before, cached, _settled_rss_mb()))
    return samples


@requires_ext
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_close_frees_chunk_cache(tmp_path, fmt):
    """The block buffers (13 bytes per stored value here) leave the process at ``close()``."""
    pytest.importorskip("psutil")
    path, shape = _write_compressible_sparse(tmp_path / f"cache_{fmt}.h5ad", fmt, nnz=_CACHE_NNZ)
    cache_mb = _CACHE_NNZ * _CACHE_BYTES_PER_NNZ / (1024 * 1024)

    (before, cached, closed), (_, cached_again, _) = _in_fresh_process(_one_block_operator_memory, path, shape)

    # Tolerant bounds: other allocations move by a few MB between the samples.
    assert cached - before > 0.7 * cache_mb, (
        f"expected the {cache_mb:.0f} MB of block buffers in memory after a pass, RSS grew {cached - before:.0f} MB")
    # Buffers that close() leaked would add to those of the next operator.
    assert cached_again - cached < 0.3 * cache_mb, (
        f"a second operator raised the RSS by {cached_again - cached:.0f} MB: the first did not free its buffers")
    if _FREED_MEMORY_LEAVES_THE_RSS:
        assert cached - closed > 0.7 * cache_mb, (
            f"close() freed {cached - closed:.0f} MB of the {cache_mb:.0f} MB of block buffers")


# ===================================================================
# Part E: the resident store
# ===================================================================

_RESIDENT_NNZ = 24_000_000
# Kept, a nonzero of the fixture takes its decoded double (8 bytes) and its int32 index.
_RESIDENT_BYTES_PER_NNZ = 12


def _resident_operator(path, shape, *, n_blocks, budget, prefetch=False):
    """Operator on the fixture with ``n_blocks`` blocks of equal size, on one thread.

    Without read-ahead: its second raw block has a test of its own below.
    """
    op = open_operator(path, n_threads=1, chunk_size=max(shape),
                       io_target_chunk_bytes=_RESIDENT_NNZ * _CACHE_BYTES_PER_NNZ // n_blocks,
                       resident_budget_bytes=budget, prefetch=prefetch)
    assert an._core._debug.backed_block_profile(op)["n_blocks"] == n_blocks
    return op


def _resident_store_memory(path, shape, budget):
    """RSS in MB before and after the filling pass, after later passes and after ``close()``; the decoded bytes."""
    # Two blocks: 48 MB of indices and 96 MB of values each, above glibc's largest mmap
    # threshold (32 MB), so the allocator returns them to the OS when they are freed.
    op = _resident_operator(path, shape, n_blocks=2, budget=budget)
    try:
        assert op.resident_capable
        before = _settled_rss_mb()
        row_sum, _, _ = an._core._debug.backed_row_stats(op)
        assert row_sum.sum() == _RESIDENT_NNZ
        del row_sum
        kept = _settled_rss_mb()
        assert op.resident_bytes == op.resident_decoded_bytes
        # Later passes read nothing and allocate nothing that stays.
        for _ in range(2):
            an._core._debug.backed_row_stats(op)
        later = _settled_rss_mb()
        assert an._core._debug.backed_block_profile(op)["blocks_read"] == 2
        decoded = op.resident_decoded_bytes
    finally:
        an._core.close_backed_operator(op)
    return before, kept, later, _settled_rss_mb(), decoded


@requires_ext
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_resident_store_is_in_memory_until_close(tmp_path, fmt):
    """Under budget the process grows by about the decoded matrix, once, and ``close()`` gives it back."""
    from actionet.io._resident import resolve_resident_budget

    pytest.importorskip("psutil")
    path, shape = _write_compressible_sparse(tmp_path / f"resident_{fmt}.h5ad", fmt, nnz=_RESIDENT_NNZ)
    before, kept, later, closed, decoded = _in_fresh_process(
        _resident_store_memory, path, shape, resolve_resident_budget(True))
    assert _RESIDENT_NNZ * _RESIDENT_BYTES_PER_NNZ <= decoded <= 1.01 * _RESIDENT_NNZ * _RESIDENT_BYTES_PER_NNZ
    decoded_mb = decoded / (1024 * 1024)

    # Tolerant bounds: other allocations move by a few MB between the samples.
    assert 0.8 * decoded_mb < kept - before < 1.25 * decoded_mb, (
        f"the store holds {decoded_mb:.0f} MB, RSS grew by {kept - before:.0f} MB in the filling pass")
    assert abs(later - kept) < 0.1 * decoded_mb, (
        f"RSS moved by {later - kept:.0f} MB in passes over the store")
    if _FREED_MEMORY_LEAVES_THE_RSS:
        assert kept - closed > 0.8 * decoded_mb, (
            f"close() freed {kept - closed:.0f} MB of the {decoded_mb:.0f} MB of the store")


def _peaks_over_passes(path, shape, n_blocks, budget, passes=(3,), prefetch=False):
    """Peak growth of the RSS in MB over each group of passes, and what the operator then reports."""
    op = _resident_operator(path, shape, n_blocks=n_blocks, budget=budget, prefetch=prefetch)

    def run(count):
        for _ in range(count):
            row_sum, _, _ = an._core._debug.backed_row_stats(op)
            assert row_sum.sum() == _RESIDENT_NNZ

    try:
        _settled_rss_mb()
        peaks = [_measure_peak_rss(lambda: run(count)) for count in passes]
        return {"peaks": peaks, "capable": op.resident_capable, "held": op.resident_bytes,
                "decoded": op.resident_decoded_bytes,
                "blocks_prefetched": an._core._debug.backed_block_profile(op)["blocks_prefetched"]}
    finally:
        an._core.close_backed_operator(op)


@requires_ext
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_over_budget_auto_streams_at_the_streaming_level(tmp_path, fmt):
    """One byte over the budget, ``"auto"`` keeps nothing: peak RSS is that of streaming. ``True`` keeps."""
    from actionet.io._resident import MemoryState, resolve_resident_budget

    pytest.importorskip("psutil")
    path, shape = _write_compressible_sparse(tmp_path / f"budget_{fmt}.h5ad", fmt, nnz=_RESIDENT_NNZ)
    n_blocks = 8
    # While a block is decoded a nonzero takes 13 bytes (Part D): 39 MB per block here.
    streaming_mb = _RESIDENT_NNZ * _CACHE_BYTES_PER_NNZ / n_blocks / (1024 * 1024)

    def peak_of(budget):
        got = _in_fresh_process(_peaks_over_passes, path, shape, n_blocks, budget)
        return got["peaks"][0], got["capable"], got["held"], got["decoded"]

    peak_streaming, capable, held, decoded = peak_of(resolve_resident_budget(False))
    assert not capable and held == 0
    decoded_mb = decoded / (1024 * 1024)

    # A job whose memory limit puts the default budget one byte below the matrix.
    limit = 4 * (decoded - 1)
    tight = MemoryState(physical=1 << 40, limit=limit, available=limit, cgroup_limit=limit)
    budget = resolve_resident_budget("auto", state=tight)
    assert budget == decoded - 1
    peak_auto, capable, held, _ = peak_of(budget)
    assert not capable and held == 0
    # The same with half of the available memory as the bound.
    scarce = MemoryState(physical=1 << 40, limit=1 << 40, available=2 * (decoded - 1), cgroup_limit=None)
    assert resolve_resident_budget("auto", state=scarce) == decoded - 1

    # Streaming holds one block at a time; the matrix is eight blocks.
    for name, peak in (("streaming", peak_streaming), ("auto over budget", peak_auto)):
        assert peak < 2.5 * streaming_mb, f"{name}: peak RSS grew by {peak:.0f} MB, a block takes {streaming_mb:.0f} MB"
        assert peak < 0.4 * decoded_mb, f"{name}: peak RSS grew by {peak:.0f} MB of the {decoded_mb:.0f} MB matrix"
    assert peak_auto < peak_streaming + 0.2 * decoded_mb, (
        f"over budget, peak RSS grew by {peak_auto:.0f} MB against {peak_streaming:.0f} MB when streaming")

    # At the budget the matrix is kept, and `True` keeps it whatever the machine has.
    assert resolve_resident_budget("auto", state=tight._replace(limit=limit + 4, available=limit + 4)) == decoded
    for budget in (decoded, resolve_resident_budget(True, state=tight)):
        peak_kept, capable, held, _ = peak_of(budget)
        assert capable and held == decoded
        assert peak_kept > 0.6 * decoded_mb, (
            f"the matrix of {decoded_mb:.0f} MB is kept, but peak RSS grew by only {peak_kept:.0f} MB")


@requires_ext
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_read_ahead_adds_one_raw_block(tmp_path, fmt):
    """``prefetch`` holds the raw bytes of one more block, and later passes hold nothing more."""
    pytest.importorskip("psutil")
    if len(os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)) < 2:
        pytest.skip("reading ahead needs a second CPU")
    path, shape = _write_compressible_sparse(tmp_path / f"ahead_{fmt}.h5ad", fmt, nnz=_RESIDENT_NNZ)
    n_blocks = 8
    # In the file a nonzero takes a uint8 value and an int32 index.
    raw_block_mb = _RESIDENT_NNZ * 5 / n_blocks / (1024 * 1024)
    # HDF5 decompresses the 1 and 4 MB chunks of this file in buffers of its own. On the I/O
    # thread they come from another arena of the allocator, which keeps a few of them.
    hdf5_mb = 24

    def peaks(prefetch):
        got = _in_fresh_process(_peaks_over_passes, path, shape, n_blocks, 0, passes=(1, 5), prefetch=prefetch)
        assert (got["blocks_prefetched"] > 0) is prefetch
        return got["peaks"]

    without, _ = peaks(False)
    first, later = peaks(True)
    assert first < without + raw_block_mb + hdf5_mb, (
        f"peak RSS grew by {first:.0f} MB with read-ahead and {without:.0f} MB without; "
        f"a raw block takes {raw_block_mb:.0f} MB")
    assert later < hdf5_mb, f"RSS grew by {later:.0f} MB in later passes with read-ahead"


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
