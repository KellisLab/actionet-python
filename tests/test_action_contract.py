"""Contracts of the ACTION entry points: failures, validation, k range, inputs and records.

An exception that escapes an OpenMP region ends the process, so those cases run
in a subprocess.
"""

import os
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

from actionet import _core

RTOL, ATOL = 1e-8, 1e-10  # ACTION contract for C and H


def _reduction(n_cells=300, d=8, seed=0):
    """Cells x d mixture of a few archetypes with noise, L1-normalized rows."""
    rng = np.random.default_rng(seed)
    corners = rng.normal(size=(d + 2, d))
    S = rng.dirichlet(np.full(d + 2, 0.2), size=n_cells) @ corners + 0.02 * rng.normal(size=(n_cells, d))
    return S / np.abs(S).sum(axis=1, keepdims=True)


def _run_isolated(code, threads):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=300, env=env
    )


# ---------------------------------------------------------------------------
# Failures inside the parallel loops, and latency (P5.2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(
    "call",
    [
        "_core.run_simplex_regression(1e3 * A, 1e2 * B, False)",
        "_core.run_simplex_regression(1e3 * A, 1e2 * B, True)",
        "_core.decomp_action(1e4 * A.T, 2, 3, 20, 1e-16, 0)",
    ],
    ids=["regression", "regression_gram", "k_loop"],
)
def test_solver_failure_reaches_python(call, threads):
    # Entries this large make the solver ask for more active columns than its
    # buffers hold. That used to write past them.
    proc = _run_isolated(
        f"""
        import numpy as np
        from actionet import _core
        rng = np.random.default_rng(0)
        A, B = rng.standard_normal((3, 60)), rng.standard_normal((3, 50))
        try:
            {call}
        except ValueError as exc:
            print("caught:", exc)
        """,
        threads,
    )
    assert proc.returncode == 0, proc.stderr
    assert "caught: activeSet" in proc.stdout and "active set is full (4 of 4 columns)" in proc.stdout


def test_regression_rejects_mismatched_rows():
    with pytest.raises(ValueError, match="A has 3 rows and B has 4"):
        _core.run_simplex_regression(np.ones((3, 2)), np.ones((4, 2)))


def test_small_run_does_not_wait_for_the_progress_monitor():
    S = _reduction(60)
    start = time.perf_counter()
    _core.run_action(S, 2, 4, 10, 1e-16, -3.0, 1, 2, False)
    assert time.perf_counter() - start < 0.4  # its update interval is 0.5 s
