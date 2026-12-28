"""Exceptions and Ctrl-C inside libactionet's OpenMP regions surface as Python exceptions.

An exception that escapes an OpenMP region calls ``std::terminate``, so cases
that would abort the interpreter on a regression run in a subprocess.
``_thread.interrupt_main`` stands in for Ctrl-C: it trips the same SIGINT
handling that the bindings poll with ``PyErr_CheckSignals``.
"""

import _thread
import subprocess
import sys
import textwrap
import threading
import time

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import actionet as an
from actionet import _core

pytestmark = pytest.mark.usefixtures("sigint_handler")

INTERRUPT_AFTER = 0.3
# Poll interval (0.2 s) plus one AA iteration or HNSW insertion, with headroom.
MAX_LATENCY = 1.0


def _run_isolated(code):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300
    )


def _interrupt_latency(fn, *args, **kwargs):
    """Seconds from a simulated Ctrl-C, sent INTERRUPT_AFTER s into ``fn``, to KeyboardInterrupt.

    Inputs must keep ``fn`` busy well past the interrupt. An uninterruptible call
    still raises, once it returns, so the latency check is what catches it.
    """
    timer = threading.Timer(INTERRUPT_AFTER, _thread.interrupt_main)
    start = time.perf_counter()
    timer.start()
    try:
        fn(*args, **kwargs)
    except KeyboardInterrupt:
        return time.perf_counter() - start - INTERRUPT_AFTER
    finally:
        timer.cancel()
    pytest.fail(f"{fn.__name__} returned after {time.perf_counter() - start:.2f} s without an interrupt")


# ---------------------------------------------------------------------------
# _core._debug hooks
# ---------------------------------------------------------------------------


def test_throw_in_parallel_raises_runtime_error():
    proc = _run_isolated(
        """
        from actionet import _core
        try:
            _core._debug.throw_in_parallel(n_threads=8, n=10000, throw_at=37)
        except RuntimeError as exc:
            print("caught:", exc)
        """
    )
    assert proc.returncode == 0, proc.stderr
    assert "caught: throw_in_parallel: body threw at i = 37" in proc.stdout


def test_cancelled_without_python_error_maps_to_keyboard_interrupt():
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        _core._debug.cancel_in_parallel(n_threads=4)


def test_spin_parallel_interrupt():
    assert _core._debug.spin_parallel(seconds=0.1, n_threads=4) >= 0.1

    latency = _interrupt_latency(_core._debug.spin_parallel, seconds=10, n_threads=4)
    assert latency < MAX_LATENCY

    # The interrupted call leaves no cancellation state behind.
    assert _core._debug.spin_parallel(seconds=0.1, n_threads=4) >= 0.1


# ---------------------------------------------------------------------------
# Pilot regions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("d", [5, 8])
def test_decomp_action_rank_exhaustion_is_clamped(d):
    # Cells are positive multiples of 5 basis vectors in d dimensions, so SPA's
    # residual is exactly zero after 5 picks. Levels k > 5 then got fewer than k
    # columns, which used to abort inside the OpenMP k-loop.
    proc = _run_isolated(
        f"d = {d}" + textwrap.dedent(
        """
        import numpy as np
        from actionet import _core
        n = 300
        S_r = np.zeros((n, d))
        S_r[np.arange(n), np.arange(n) % 5] = np.random.default_rng(0).uniform(0.5, 2.0, n)
        res = _core.decomp_action(S_r, k_min=2, k_max=10, thread_no=2)
        print("k_max:", res["k_max"], res["C_stacked"].shape)
        try:
            _core.decomp_action(S_r, k_min=6, k_max=8, thread_no=2)
        except ValueError as exc:
            print("caught:", exc)
        """)
    )
    assert proc.returncode == 0, proc.stderr
    assert "k_max: 5 (300, 14)" in proc.stdout
    assert "caught: ACTION: no k to run" in proc.stdout


@pytest.fixture(scope="module")
def action_input():
    # About 13 s uninterrupted with thread_no=2 (Apple M-series).
    return np.random.default_rng(0).random((1000, 30))


@pytest.mark.parametrize("fn_name", ["decomp_action", "run_action"])
def test_action_interrupt(fn_name, action_input):
    fn = getattr(_core, fn_name)
    latency = _interrupt_latency(fn, action_input, k_min=2, k_max=30, thread_no=2)
    assert latency < MAX_LATENCY

    small = fn(action_input[:40, :5], k_min=2, k_max=4, thread_no=2)
    assert "H_stacked" in small


def test_regression_interrupt():
    # Targets near the center of 3000 columns, so about 80 of them become active: a column
    # takes milliseconds, and the call 2.6 s on 14 threads (Apple M-series).
    rng = np.random.default_rng(0)
    A = rng.standard_normal((100, 3000))
    A /= np.linalg.norm(A, axis=0)
    B = A.mean(axis=1, keepdims=True) + 0.005 * rng.standard_normal((100, 8000))
    assert _interrupt_latency(_core.run_simplex_regression, A, B, False) < MAX_LATENCY


# About 7.5 s (k*nn) and 6 s (knn) uninterrupted with thread_no=2 (Apple M-series).
@pytest.mark.parametrize("algorithm, n", [("k*nn", 20000), ("knn", 40000)])
def test_build_network_interrupt(algorithm, n):
    X = np.random.default_rng(1).random((n, 30), dtype=np.float32)
    latency = _interrupt_latency(_core.build_network, X, algorithm=algorithm, k=10, thread_no=2)
    assert latency < MAX_LATENCY


def test_build_network_deterministic_interrupt():
    X = np.random.default_rng(1).random((20000, 30), dtype=np.float32)
    latency = _interrupt_latency(
        _core.build_network, X, algorithm="k*nn", k=10, thread_no=2, deterministic=True, verbose=False
    )
    assert latency < MAX_LATENCY

    small = _core.build_network(X[:50], algorithm="k*nn", thread_no=2, deterministic=True, verbose=False)
    assert small.shape == (50, 50)


# ---------------------------------------------------------------------------
# SVD, kernel reduction and corrections
# ---------------------------------------------------------------------------

# Uninterrupted, every solve below takes about 4-15 s (Apple M-series), so a call that
# ignores the interrupt fails the latency check instead of hanging.
HALKO_ITERS = 300
BACKED_HALKO_ITERS = 3000


def _solver_args(fn_name, algorithm, max_it):
    """(max_it, seed, algorithm) for run_svd_*, (algorithm, max_it, seed) for reduce_kernel_*."""
    return (max_it, 0, algorithm, False) if fn_name.startswith("run_svd") else (algorithm, max_it, 0, False)


@pytest.fixture(scope="module")
def svd_input():
    return sp.random(20000, 4000, 0.05, format="csr", random_state=0)


@pytest.mark.parametrize("algorithm", [0, 1])
@pytest.mark.parametrize("fn_name", ["run_svd_sparse", "reduce_kernel_sparse"])
def test_sparse_solve_interrupt(fn_name, algorithm, svd_input):
    fn = getattr(_core, fn_name)
    latency = _interrupt_latency(fn, svd_input, 300, *_solver_args(fn_name, algorithm, HALKO_ITERS * algorithm))
    assert latency < MAX_LATENCY

    small = fn(svd_input[:200, :100], 5, *_solver_args(fn_name, algorithm, 0))
    assert small["svd_converged"]


@pytest.mark.parametrize("algorithm", [0, 1])
def test_dense_solve_interrupt(algorithm):
    X = np.random.default_rng(0).standard_normal((3000, 2000))
    k, max_it = (300, 5 * HALKO_ITERS) if algorithm else (600, 0)
    assert _interrupt_latency(_core.run_svd_dense, X, k, max_it, 0, algorithm, False) < MAX_LATENCY


@pytest.mark.parametrize("call", ["run_svd", "reduce_kernel", "correct_batch_effect"])
def test_backed_solve_interrupt(call, svd_input, tmp_path):
    path = tmp_path / "x.h5ad"
    a = ad.AnnData(svd_input[:4000])
    a.obs["batch"] = [f"b{i % 3}" for i in range(a.n_obs)]
    a.write_h5ad(path)
    backed = ad.read_h5ad(path, backed="r+")
    kwargs = {"max_iter": BACKED_HALKO_ITERS}
    if call == "correct_batch_effect":
        an.reduce_kernel(backed, n_components=10, verbose=False)
        kwargs["batch_key"] = "batch"
    else:
        kwargs.update(n_components=10, verbose=False)
    # The solve stops after the pass it is in; a pass here takes a few milliseconds.
    assert _interrupt_latency(getattr(an, call), backed, **kwargs) < MAX_LATENCY
    assert "action_corrected" not in backed.obsm

    an.run_svd(backed, n_components=5, verbose=False)  # the file is still usable
    backed.file.close()


def _big_graph(n=20000):
    G = sp.random(n, n, density=0.002, format="csr", random_state=0)
    return (G + G.T).tocsr()


@pytest.mark.parametrize("approx", [True, False])
def test_network_diffusion_interrupt(approx):
    G = _big_graph()
    X0 = np.random.default_rng(0).random((G.shape[0], 8))
    # tol = 0: the Chebyshev iteration never stops early
    latency = _interrupt_latency(
        _core.compute_network_diffusion, G, X0, max_it=100_000, thread_no=2, approx=approx, tol=0.0
    )
    assert latency < MAX_LATENCY


def test_label_propagation_interrupt():
    G = _big_graph()
    labels = np.random.default_rng(0).integers(0, 10, G.shape[0]).astype(float)
    assert _interrupt_latency(_core.run_lpa, G, labels, iters=100_000, thread_no=2) < MAX_LATENCY


@pytest.fixture(scope="module")
def coreness_graph():
    """Variable-degree canonical CSR graph large enough that peeling exceeds INTERRUPT_AFTER."""
    n = 3_000_000
    max_deg = 48
    rng = np.random.default_rng(0)
    deg = rng.integers(2, max_deg + 1, size=n, dtype=np.int32)
    cols = rng.integers(0, n, size=(n, max_deg), dtype=np.int32)
    rank = np.arange(max_deg, dtype=np.int32)[None, :]
    cols[rank >= deg[:, None]] = n
    cols.sort(axis=1)
    keep = cols < n
    keep[:, 1:] &= cols[:, 1:] != cols[:, :-1]
    indptr = np.empty(n + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(keep.sum(axis=1, dtype=np.int32), out=indptr[1:])
    indices = cols[keep]
    del cols, keep, deg, rank
    data = np.ones(indices.size, dtype=np.float32)
    G = sp.csr_matrix((data, indices, indptr), shape=(n, n))
    G.has_sorted_indices = True
    G.has_canonical_format = True
    return G


def test_compute_coreness_interrupt(coreness_graph):
    latency = _interrupt_latency(_core.compute_coreness, coreness_graph, thread_no=2)
    assert latency < MAX_LATENCY

    small = _core.compute_coreness(_big_graph(40), thread_no=2)
    assert small.shape == (40,)


def test_compute_archetype_centrality_interrupt(coreness_graph):
    n = coreness_graph.shape[0]
    labels = (np.arange(n, dtype=np.int32) >= n // 10).astype(np.int32)
    latency = _interrupt_latency(_core.compute_archetype_centrality, coreness_graph, labels, thread_no=2)
    assert latency < MAX_LATENCY

    small = _core.compute_archetype_centrality(_big_graph(40), np.zeros(40, dtype=np.int32), thread_no=2)
    assert small.shape == (40,)
