"""Ctrl-C stops a pass over a backed matrix, or a native transfer of one, within about one block.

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

import h5py
import numpy as np
import pytest

import actionet._core as _core

from .helpers import MAX_LATENCY, backed, interrupted, write_dense, write_short_slices, write_slow_file

pytestmark = pytest.mark.usefixtures("sigint_handler")

DENSE_COLS = 4


def _write_dense(path, kind, n_rows):
    return write_dense(path, np.random.default_rng(0).random((n_rows, DENSE_COLS))), (n_rows, DENSE_COLS)


@pytest.fixture(scope="module")
def slow_files(tmp_path_factory):
    """Per kind, a file whose pass with one block per slice takes about two seconds.

    A call that ignored the interrupt would return after about this long, well beyond
    INTERRUPT_AFTER + MAX_LATENCY.
    """
    root = tmp_path_factory.mktemp("interrupt")
    return {
        kind: write_slow_file(root, kind, seconds=2.0, probe=50_000, limits=(200_000, 4_000_000), write=write)
        for kind, write in (("csr", write_short_slices), ("csc", write_short_slices), ("dense", _write_dense))
    }


def _calls(kind, shape):
    """One-pass calls on an operator of ``kind``, by name."""
    n_obs, n_var = shape
    rng = np.random.default_rng(1)
    x_var = rng.standard_normal((n_var, 2))
    x_obs = rng.standard_normal((n_obs, 2))
    labels = (np.arange(n_obs) % 3 + 1).astype(np.int32)
    cols = np.arange(min(n_var, 16), dtype=np.int64)
    calls = {
        "matmat": lambda op: _core._debug.operator_product(op, x_var, "forward"),
        "rmatmat": lambda op: _core._debug.operator_product(op, x_obs, "transpose"),
        "row statistics": lambda op: _core._debug.backed_row_stats(op),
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
        calls["filter statistics"] = lambda op: _core.backed_filter_stats(op, np.ones(n_obs, bool), np.ones(n_var, bool))
        calls["sparse take"] = lambda op: _core.backed_take_columns(op, cols, prefer_sparse=True)
    return calls


CASES = [
    ("csr", "matmat"), ("csr", "rmatmat"), ("csr", "indicator product"), ("csr", "row statistics"),
    ("csr", "dense take"), ("csr", "sparse take"), ("csr", "specificity"), ("csr", "run_svd"),
    ("csr", "filter statistics"),
    # The takes of a CSC file read the selected columns only: no pass to interrupt.
    ("csc", "matmat"), ("csc", "rmatmat"), ("csc", "row statistics"), ("csc", "specificity"), ("csc", "run_svd"),
    ("csc", "filter statistics"),
    ("dense", "matmat"), ("dense", "rmatmat"), ("dense", "row statistics"), ("dense", "dense take"),
    ("dense", "specificity"), ("dense", "run_svd"),
]


@pytest.mark.parametrize("kind,name", CASES)
def test_backed_pass_stops_within_a_block(slow_files, kind, name):
    path, shape = slow_files[kind]
    call = _calls(kind, shape)[name]
    # One row (or column, or slab row) per block, on one thread.
    with backed(path, chunk_size=1, n_threads=1) as op:
        latency = interrupted(call, op)
        assert latency < MAX_LATENCY, f"{kind} {name}: interrupted after {latency:.2f} s"
        if kind != "dense" and name != "dense take":
            # The pass ended early: most blocks were never read.
            profile = _core._debug.backed_block_profile(op)
            assert 0 < profile["blocks_read"] < profile["n_blocks"]

    # The file is still usable, and the interrupt left no cancellation state behind.
    n_obs, n_var = shape
    with backed(path, chunk_size=1_000_000, n_threads=1) as op:
        assert _core._debug.operator_product(op, np.ones((n_var, 1)), "forward").shape == (n_obs, 1)


@pytest.mark.parametrize("kind", ["csr", "csc", "dense"])
@pytest.mark.parametrize("operation", ["subset", "copy", "transform"])
def test_native_transfer_stops_within_a_batch(slow_files, kind, operation, tmp_path):
    path, (n_obs, n_var) = slow_files[kind]
    target = str(tmp_path / "target.h5")
    h5py.File(target, "w").close()

    # A few values per batch: seconds, if the interrupt were ignored.
    calls = {
        "subset": lambda _: _core.h5ad_subset_matrix(path, "/X", target, "/X", max_rows_per_batch=1),
        "copy": lambda _: _core.h5ad_copy_matrix(path, "/X", target, "/X", max_buffer_bytes=64),
        "transform": lambda _: _core.h5ad_transform_matrix(path, "/X", target, "/X", np.ones(n_obs), max_buffer_bytes=64),
    }
    latency = interrupted(calls[operation], None)
    assert latency < MAX_LATENCY, f"{kind}: interrupted after {latency:.2f} s"

    # The transfer closed its files: another one can write the same destination.
    stats = _core.h5ad_subset_matrix(path, "/X", target, "/X", np.arange(3))
    assert stats["destination"]["shape"] == (3, n_var)
    with h5py.File(target, "r") as f:
        assert f["X"].attrs["encoding-type"] == ("array" if kind == "dense" else f"{kind}_matrix")
