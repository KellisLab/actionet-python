"""Ctrl-C stops a pass over a backed matrix within about one block.

The backed operators call ``cancellation_point()`` before every block (and every
slab of a dense matrix), and the bindings that reach them run through
``interruptible()``. Before core-cleanup P8 a backed call noticed the interrupt
only between passes over the file, or not at all.

Each case below is a pass of about two seconds, because its blocks are single
rows: a call that ignored the interrupt until the end of its pass fails the
latency check. ``_thread.interrupt_main`` stands in for Ctrl-C, as in
``tests/test_parallel_safety.py``.
"""

from __future__ import annotations

import _thread
import threading
import time

import h5py
import numpy as np
import pytest

import actionet._core as _core

pytestmark = pytest.mark.usefixtures("sigint_handler")

INTERRUPT_AFTER = 0.1
# The poll interval (0.2 s) plus one block, with headroom for a busy machine.
MAX_LATENCY = 0.6
# What a whole pass should take: a call that ignored the interrupt would return after
# about this long, well beyond INTERRUPT_AFTER + MAX_LATENCY.
TARGET_PASS_SECONDS = 2.0
PROBE_ROWS = 50_000
MIN_ROWS, MAX_ROWS = 200_000, 4_000_000
NNZ_PER_ROW = 3
SPARSE_COLS = 64
DENSE_COLS = 4


def _write_sparse(path, fmt, n_major):
    """``n_major`` rows (CSR) or columns (CSC) of three entries each, written directly."""
    rng = np.random.default_rng(0)
    nnz = n_major * NNZ_PER_ROW
    # Increasing within each slice: the file is canonical.
    indices = np.tile(np.array([1, 17, 40]), n_major) + np.repeat(rng.integers(0, 20, n_major), NNZ_PER_ROW)
    shape = (n_major, SPARSE_COLS) if fmt == "csr" else (SPARSE_COLS, n_major)
    with h5py.File(path, "w") as f:
        g = f.create_group("X")
        g.attrs["encoding-type"] = f"{fmt}_matrix"
        g.attrs["encoding-version"] = "0.1.0"
        g.attrs["shape"] = np.asarray(shape, dtype=np.int64)
        g.create_dataset("data", data=1.0 + rng.random(nnz))
        g.create_dataset("indices", data=indices.astype(np.int32))
        g.create_dataset("indptr", data=np.arange(0, nnz + 1, NNZ_PER_ROW, dtype=np.int64))
    return str(path), shape


def _write_dense(path, fmt, n_rows):
    with h5py.File(path, "w") as f:
        d = f.create_dataset("X", data=np.random.default_rng(0).random((n_rows, DENSE_COLS)))
        d.attrs["encoding-type"] = "array"
        d.attrs["encoding-version"] = "0.2.0"
    return str(path), (n_rows, DENSE_COLS)


def _one_block_per_slice(path):
    # One row (or column, or slab row) per block, on one thread.
    return _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=1, n_threads=1)


def _pass_seconds(path, shape):
    x = np.ones((shape[1], 1))
    op = _one_block_per_slice(path)
    try:
        start = time.perf_counter()
        _core.operator_product(op, x, "forward")
        return time.perf_counter() - start
    finally:
        _core.close_backed_operator(op)


@pytest.fixture(scope="module")
def slow_files(tmp_path_factory):
    """Per kind, a file whose pass with one block per slice takes about TARGET_PASS_SECONDS.

    The number of slices follows the time per block measured on a small file, so the
    test keeps its margin on faster machines and after the blocks get cheaper.
    """
    root = tmp_path_factory.mktemp("interrupt")
    files = {}
    for kind, write in (("csr", _write_sparse), ("csc", _write_sparse), ("dense", _write_dense)):
        probe, probe_shape = write(root / f"probe_{kind}.h5ad", kind, PROBE_ROWS)
        _pass_seconds(probe, probe_shape)  # warm the page cache and the buffers
        per_block = _pass_seconds(probe, probe_shape) / PROBE_ROWS
        n = int(np.clip(TARGET_PASS_SECONDS / per_block, MIN_ROWS, MAX_ROWS))
        files[kind] = write(root / f"{kind}.h5ad", kind, n)
    return files


def _calls(kind, shape):
    """One-pass calls on an operator of ``kind``, by name."""
    n_obs, n_var = shape
    rng = np.random.default_rng(1)
    x_var = rng.standard_normal((n_var, 2))
    x_obs = rng.standard_normal((n_obs, 2))
    labels = (np.arange(n_obs) % 3 + 1).astype(np.int32)
    cols = np.arange(min(n_var, 16), dtype=np.int64)
    calls = {
        "matmat": lambda op: _core.operator_product(op, x_var, "forward"),
        "rmatmat": lambda op: _core.operator_product(op, x_obs, "transpose"),
        "row statistics": lambda op: _core.backed_row_stats(op),
        "dense take": lambda op: _core.backed_take_columns(op, cols),
        # A solve is many passes; the interrupt arrives in its first one.
        "run_svd": lambda op: _core.run_svd(op, k=2, max_it=0, seed=0, algorithm=1, verbose=False),
    }
    if kind == "dense":
        calls["specificity"] = lambda op: _core.compute_feature_specificity_backed_dense_operator(op, labels, 1)
    else:
        calls["specificity"] = lambda op: _core.compute_feature_specificity_backed_operator(op, labels, 1)
        calls["indicator product"] = lambda op: _core.design_product(
            op, labels=(labels - 1).astype(np.int64)[:, None], n_levels=[3])
        calls["sparse take"] = lambda op: _core.backed_take_columns(op, cols, prefer_sparse=True)
    return calls


def _interrupted(call, op):
    """Seconds from the simulated Ctrl-C to ``KeyboardInterrupt``; fails if the call returns."""
    timer = threading.Timer(INTERRUPT_AFTER, _thread.interrupt_main)
    start = time.perf_counter()
    timer.start()
    try:
        call(op)
    except KeyboardInterrupt:
        return time.perf_counter() - start - INTERRUPT_AFTER
    finally:
        timer.cancel()
    pytest.fail(f"the call returned after {time.perf_counter() - start:.2f} s without an interrupt")


CASES = [
    ("csr", "matmat"), ("csr", "rmatmat"), ("csr", "indicator product"), ("csr", "row statistics"),
    ("csr", "dense take"), ("csr", "sparse take"), ("csr", "specificity"), ("csr", "run_svd"),
    # The takes of a CSC file read the selected columns only: no pass to interrupt.
    ("csc", "matmat"), ("csc", "rmatmat"), ("csc", "row statistics"), ("csc", "specificity"), ("csc", "run_svd"),
    ("dense", "matmat"), ("dense", "rmatmat"), ("dense", "row statistics"), ("dense", "dense take"),
    ("dense", "specificity"), ("dense", "run_svd"),
]


@pytest.mark.parametrize("kind,name", CASES)
def test_backed_pass_stops_within_a_block(slow_files, kind, name):
    path, shape = slow_files[kind]
    call = _calls(kind, shape)[name]
    op = _one_block_per_slice(path)
    try:
        latency = _interrupted(call, op)
        assert latency < MAX_LATENCY, f"{kind} {name}: interrupted after {latency:.2f} s"
        if kind != "dense" and name != "dense take":
            # The pass ended early: most blocks were never read.
            profile = _core.backed_block_profile(op)
            assert 0 < profile["blocks_read"] < profile["n_blocks"]
    finally:
        _core.close_backed_operator(op)

    # The file is still usable, and the interrupt left no cancellation state behind.
    n_obs, n_var = shape
    op = _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=1_000_000, n_threads=1)
    try:
        assert _core.operator_product(op, np.ones((n_var, 1)), "forward").shape == (n_obs, 1)
    finally:
        _core.close_backed_operator(op)
