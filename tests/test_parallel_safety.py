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

import numpy as np
import pytest

from actionet import _core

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


def test_decomp_action_rank_exhaustion_raises():
    # Cells are positive multiples of the 5 basis vectors, so SPA's residual is
    # exactly zero after 5 picks and levels k > 5 get fewer than k columns. That
    # used to abort inside the OpenMP k-loop; P5.1 will clamp k_max instead.
    proc = _run_isolated(
        """
        import numpy as np
        from actionet import _core
        n, d = 300, 5
        S_r = np.zeros((n, d))
        S_r[np.arange(n), np.arange(n) % d] = np.random.default_rng(0).uniform(0.5, 2.0, n)
        try:
            _core.decomp_action(S_r, k_min=2, k_max=10, thread_no=2)
        except RuntimeError as exc:
            print("caught:", exc)
        """
    )
    assert proc.returncode == 0, proc.stderr
    assert "caught:" in proc.stdout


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


# About 7.5 s (k*nn) and 6 s (knn) uninterrupted with thread_no=2 (Apple M-series).
@pytest.mark.parametrize("algorithm, n", [("k*nn", 20000), ("knn", 40000)])
def test_build_network_interrupt(algorithm, n):
    X = np.random.default_rng(1).random((n, 30), dtype=np.float32)
    latency = _interrupt_latency(_core.build_network, X, algorithm=algorithm, k=10, thread_no=2)
    assert latency < MAX_LATENCY
