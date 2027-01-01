"""Read-ahead of backed sparse operators (core-cleanup P8, slice D3).

With ``prefetch``, a pass over a backed sparse matrix reads the next block on a
thread of its own while the calling thread decodes and uses the current one.
Only the moment of a read changes, so these tests check that nothing else does:

- every result has the bits of the operator without read-ahead: products,
  indicator products, row statistics, column takes, specificity and solves, for
  CSR and CSC files, several block sizes and thread counts, lazy transforms,
  other stored types, a file that is not canonical, streamed and resident;
- a read that fails is reported when its block is due, with the same error and
  the same blocks before it; an interrupted pass stops as before; afterwards
  the operator is correct and can be closed at once;
- a pass that needs no read, or only small ones, starts no thread, and no
  thread outlives its pass;
- a Python thread that keeps the GIL busy cannot deadlock a pass, also when the
  reads take h5py's lock (one shared libhdf5).

The hand-over itself is tested in C++ (``test_read_ahead.cpp``), and visitors
that throw and allocations that fail in ``test_backed_resident.cpp``.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time

import h5py
import numpy as np
import pytest

import actionet as an
import actionet._core as _core
from actionet.decomposition import svd as svd_module
from actionet.io._hdf5_runtime import check_hdf5_runtime

from .helpers import (
    KEEP,
    MAX_LATENCY,
    ahead,
    as_format,
    assert_same,
    backed,
    backed_adata,
    everything,
    inputs,
    interrupted,
    lazy_transforms,
    make_noncanonical,
    real_matrix,
    solves,
    write_arrays,
    write_slow_file,
    write_sparse,
)

SHAPE = (900, 500)
DENSITY = 0.08
# (chunk_size, io_target_chunk_bytes): one slice per block, a few slices, and the whole
# file in one block.
BLOCKINGS = ((1, 0), (7, 0), (64, 0), (10**6, 1 << 30))
THREADS = (1, 3, 0)
CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
# On one CPU an operator does not read ahead: there is nothing to run the reads on.
needs_two_cpus = pytest.mark.skipif(CPUS < 2, reason="reading ahead needs a second CPU")


def _thread_count():
    return len(os.listdir("/proc/self/task"))


def _no_thread_left(before):
    """Whether the process has at most ``before`` threads again.

    A joined thread stays in ``/proc`` until the kernel has removed it, about 0.1 ms later.
    """
    end = time.monotonic() + 2.0
    while _thread_count() > before:
        if time.monotonic() > end:
            return False
    return True


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("prefetch")
    X = real_matrix(shape=SHAPE, density=DENSITY, seed=21)
    return {fmt: (write_sparse(root / f"{fmt}.h5ad", as_format(X, fmt)), as_format(X, fmt)) for fmt in ("csr", "csc")}


# ---------------------------------------------------------------------------
# The bits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("tname", ["raw", "scaled", "lognorm"])
def test_results_are_the_bits_without_read_ahead(files, fmt, tname):
    path, M = files[fmt]
    inp = inputs(M.shape)
    targs = lazy_transforms(M.shape[0])[tname]
    for chunk, target in BLOCKINGS:
        for threads in THREADS:
            context = f"{fmt}, {tname}, chunk_size={chunk}, n_threads={threads}"
            solves = chunk > 1
            kwargs = dict(chunk_size=chunk, io_target_chunk_bytes=target, n_threads=threads, **targs)
            with backed(path, prefetch=False, **kwargs) as op:
                expected = everything(op, inp, threads, solves=solves)
                profile = _core._debug.backed_block_profile(op)
                assert not op.prefetch and profile["blocks_prefetched"] == 0
            for budget in (0, KEEP):
                with ahead(path, resident_budget_bytes=budget, **kwargs) as op:
                    assert op.prefetch
                    assert_same(everything(op, inp, threads, solves=solves), expected, f"{context}, budget={budget}")
                    got = _core._debug.backed_block_profile(op)
                    if budget:
                        assert op.resident_bytes == op.resident_decoded_bytes
                        assert got["resident_value_blocks"] == got["n_blocks"]
                    else:
                        # The same blocks were handed out and read.
                        for key in ("blocks_loaded", "blocks_read", "value_reads", "nnz_read", "bytes_read"):
                            assert got[key] == profile[key], f"{context}: {key}"
                    if threads == 1 and CPUS > 1:
                        assert (got["blocks_prefetched"] > 0) == (got["n_blocks"] > 1), context
                    # The time of the reads ahead is part of the read time.
                    assert 0.0 <= got["prefetch_read_seconds"] <= got["read_seconds"]
                    assert got["prefetch_wait_seconds"] >= 0.0


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("value_dtype, index_dtype", [("float32", "int32"), ("float32", "int64"), ("int16", "uint16")])
def test_other_stored_types(tmp_path, fmt, value_dtype, index_dtype):
    X = as_format(real_matrix(shape=SHAPE, density=DENSITY, seed=5), fmt)
    path = write_sparse(tmp_path / "x.h5ad", X, data=value_dtype, indices=index_dtype)
    inp = inputs(X.shape)
    for targs in ({}, lazy_transforms(X.shape[0])["lognorm"]):
        with backed(path, chunk_size=16, n_threads=1, prefetch=False, **targs) as op:
            expected = everything(op, inp, 1)
        for budget in (0, KEEP):
            with ahead(path, chunk_size=16, n_threads=1, resident_budget_bytes=budget, **targs) as op:
                assert_same(everything(op, inp, 1), expected, f"{fmt}, {value_dtype}/{index_dtype}, budget={budget}")


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_noncanonical_file(tmp_path, fmt):
    X = as_format(real_matrix(shape=(300, 200), density=0.1, seed=3), fmt)
    path = str(tmp_path / "messy.h5ad")
    write_sparse(path, make_noncanonical(X, "both"))
    inp = inputs(X.shape)
    for targs in ({}, lazy_transforms(X.shape[0])["lognorm"]):
        with backed(path, chunk_size=7, n_threads=1, prefetch=False, **targs) as op:
            expected = everything(op, inp, 1)
            assert _core._debug.backed_block_profile(op)["blocks_canonicalized"] > 0
        for budget in (0, KEEP):
            with ahead(path, chunk_size=7, n_threads=1, resident_budget_bytes=budget, **targs) as op:
                assert_same(everything(op, inp, 1), expected, f"{fmt}, not canonical, budget={budget}")


def test_solves_do_not_depend_on_read_ahead(tmp_path, monkeypatch):
    """The option reaches the operator of every solve, and changes no stored result."""
    original = svd_module.open_backed_operator_for
    seen = []

    def run(prefetch, resident):
        @contextlib.contextmanager
        def opener(*args, **kwargs):
            assert kwargs.pop("prefetch") is None  # the solves leave the default of the core
            with original(*args, prefetch=prefetch, **kwargs) as op:
                _core._debug.set_backed_prefetch_min_bytes(op, 0)
                yield op
                seen.append((op.prefetch, _core._debug.backed_block_profile(op)["blocks_prefetched"]))

        monkeypatch.setattr(svd_module, "open_backed_operator_for", opener)
        a = backed_adata(tmp_path, name=f"x_{prefetch}_{resident}.h5ad")
        out = {}
        for name, solve in solves(a).items():
            result = solve(backed_resident=resident, backed_chunk_size=16, backed_n_threads=1)
            if isinstance(result, dict):
                out.update({f"{name}_{k}": v for k, v in result.items() if isinstance(v, np.ndarray)})
            out.update({f"{name}_obsm_{k}": np.asarray(a.obsm[k]) for k in a.obsm.keys()})
            out.update({f"{name}_varm_{k}": np.asarray(a.varm[k]) for k in a.varm.keys()})
        a.file.close()
        return out

    expected = run(False, False)
    assert seen and not any(on or n for on, n in seen)
    for resident in (False, "auto"):
        seen.clear()
        assert_same(run(True, resident), expected, f"backed_resident={resident}")
        assert seen and all(on for on, _ in seen)
        if CPUS > 1:
            assert all(n > 0 for _, n in seen)


# ---------------------------------------------------------------------------
# Failures and interrupts
# ---------------------------------------------------------------------------


def _with_a_broken_chunk(path, X, position):
    """``X`` with gzip chunks of 50 values, of which the chunk of ``data`` that holds ``position`` is garbage."""
    write_sparse(path, X)
    with h5py.File(path, "r+") as f:
        for name in ("data", "indices"):
            values = f["X"][name][...]
            del f["X"][name]
            f["X"].create_dataset(name, data=values, chunks=(50,), compression="gzip")
        chunk = f["X/data"].id.get_chunk_info_by_coord((position // 50 * 50,))
    with open(path, "r+b") as f:
        f.seek(chunk.byte_offset)
        f.write(b"\xff" * chunk.size)
    return position // 50 * 50


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("budget", [0, KEEP])
@pytest.mark.parametrize("chunk", [1, 16])
def test_a_failed_read_is_reported_when_its_block_is_due(tmp_path, fmt, budget, chunk):
    X = as_format(real_matrix(shape=(200, 120), density=0.1, seed=4), fmt)
    path = str(tmp_path / "broken.h5ad")
    first_bad = _with_a_broken_chunk(path, X, X.nnz // 2)
    x = np.random.default_rng(0).standard_normal((X.shape[1], 3))
    # Nonzeros before the block that holds the first broken value, and what a pattern pass gives.
    want_counts = np.asarray((X != 0).sum(axis=0)).ravel()

    outcome = {}
    for prefetch in (False, True):
        with (ahead if prefetch else backed)(path, chunk_size=chunk, n_threads=1, resident_budget_bytes=budget) as op:
            for attempt in range(2):
                _core._debug.backed_block_profile(op, reset=True)
                with pytest.raises(RuntimeError, match="Failed to read sparse data slice") as error:
                    _core._debug.operator_product(op, x, "forward")
                profile = _core._debug.backed_block_profile(op)
                outcome.setdefault(prefetch, []).append(
                    (str(error.value), *(profile[k] for k in ("blocks_loaded", "blocks_read", "nnz_read",
                                                              "blocks_from_store", "resident_blocks", "resident_bytes"))))
            # A pass that does not read ``data`` still works on the same operator.
            assert np.array_equal(_core._debug.backed_pattern_counts(op), want_counts)
    assert outcome[True] == outcome[False]
    assert 0 < outcome[True][0][3] <= first_bad


@pytest.mark.usefixtures("sigint_handler")
@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("budget", [0, KEEP])
def test_an_interrupted_pass_leaves_a_correct_operator(tmp_path, fmt, budget):
    # About 2 s per pass: one slice per block, each of them handed over.
    path, shape = write_slow_file(tmp_path, fmt, seconds=2.0, probe=20_000, limits=(50_000, 1_000_000), opened=ahead,
                                  resident_budget_bytes=budget)
    x = np.random.default_rng(1).standard_normal((shape[1], 2))
    with backed(path, chunk_size=4096, n_threads=1, prefetch=False) as op:
        expected = _core._debug.operator_product(op, x, "forward")
    threads_before = _thread_count() if sys.platform == "linux" else None
    with ahead(path, chunk_size=1, n_threads=1, resident_budget_bytes=budget) as op:
        latency = interrupted(lambda op: _core._debug.operator_product(op, x, "forward"), op)
        assert latency < MAX_LATENCY, f"interrupted after {latency:.2f} s"
        profile = _core._debug.backed_block_profile(op)
        assert 0 < profile["blocks_read"] < profile["n_blocks"]
        if threads_before is not None:
            assert _no_thread_left(threads_before)
        if budget:
            assert profile["resident_blocks"] == profile["blocks_read"]
            assert np.array_equal(_core._debug.operator_product(op, x, "forward"), expected)
            assert op.resident_bytes == op.resident_decoded_bytes
            assert _core._debug.backed_block_profile(op)["blocks_read"] == profile["n_blocks"]
    # Closed right after the interrupt (streamed); a new operator reads the file.
    with ahead(path, chunk_size=4096, n_threads=1) as op:
        assert np.array_equal(_core._debug.operator_product(op, x, "forward"), expected)


# ---------------------------------------------------------------------------
# When it runs
# ---------------------------------------------------------------------------


@needs_two_cpus
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_which_blocks_are_read_ahead(files, fmt):
    path, M = files[fmt]
    x = np.ones((M.shape[1], 1))

    def prefetched(op, call=lambda op: _core._debug.operator_product(op, x, "forward")):
        _core._debug.backed_block_profile(op, reset=True)
        before = _core._debug.hdf5_guard_counters()["guarded_sections"]
        call(op)
        profile = _core._debug.backed_block_profile(op)
        # One guarded section per block that is read, wherever it is read.
        assert _core._debug.hdf5_guard_counters()["guarded_sections"] - before == profile["blocks_read"]
        return profile["blocks_prefetched"], profile["blocks_read"], profile["n_blocks"]

    with ahead(path, chunk_size=64, n_threads=1) as op:
        for _ in range(2):
            ahead_, read, n = prefetched(op)
            assert n > 2 and read == n and ahead_ == n - 1
        ahead_, read, n = prefetched(op, _core._debug.backed_pattern_counts)
        assert read == n and ahead_ == n - 1 and _core._debug.backed_block_profile(op)["value_reads"] == 0
        # Small blocks are read on the calling thread.
        _core._debug.set_backed_prefetch_min_bytes(op, _core._debug.BACKED_PREFETCH_MIN_BYTES)
        assert prefetched(op) == (0, n, n)
    # The store: one filling pass, also when it starts from patterns; then nothing is read.
    with ahead(path, chunk_size=64, n_threads=1, resident_budget_bytes=KEEP) as op:
        assert prefetched(op, _core._debug.backed_pattern_counts) == (n - 1, n, n)
        assert prefetched(op) == (n - 1, n, n)
        assert prefetched(op) == (0, 0, n)
        assert prefetched(op, _core._debug.backed_pattern_counts) == (0, 0, n)
    # A file of one block: no second block, and later passes use the buffers.
    with ahead(path, chunk_size=10**6, io_target_chunk_bytes=1 << 30, n_threads=1) as op:
        assert prefetched(op) == (0, 1, 1)
        assert prefetched(op) == (0, 0, 1)
    with backed(path) as op:
        assert op.prefetch is _core.BACKED_PREFETCH_DEFAULT


def test_the_default_is_on():
    assert _core.BACKED_PREFETCH_DEFAULT is True


@needs_two_cpus
@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_the_size_limit_holds_for_each_block(tmp_path, fmt):
    """Of one matrix, the blocks from 1 MiB of raw bytes are read ahead, and the smaller ones are not."""
    # One slice per block. An entry takes 12 bytes in the file, and 4 when only the pattern is read.
    limit = _core._debug.BACKED_PREFETCH_MIN_BYTES
    assert limit == 1 << 20
    small, large, huge = 1000, limit // 12 + 1, limit // 4 + 1
    sizes = [large, small, large, small, small, huge, large, small]
    indptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    shape = (len(sizes), huge) if fmt == "csr" else (huge, len(sizes))
    values = np.random.default_rng(6).random(indptr[-1])
    path = write_arrays(tmp_path / "mixed.h5ad", fmt, shape, values,
                        np.concatenate([np.arange(n, dtype=np.int32) for n in sizes]), indptr)
    x = np.ones((shape[1], 1))

    def prefetched(op, call):
        _core._debug.backed_block_profile(op, reset=True)
        result = call(op)
        profile = _core._debug.backed_block_profile(op)
        assert profile["blocks_read"] == profile["n_blocks"] == len(sizes)
        return profile["blocks_prefetched"], result

    def product(op):
        return _core._debug.operator_product(op, x, "forward")

    with backed(path, chunk_size=1, n_threads=1, prefetch=False) as op:
        assert prefetched(op, product)[0] == 0
        expected = product(op)
    with backed(path, chunk_size=1, n_threads=1, prefetch=True) as op:
        # The first block is never read ahead: nothing runs before it.
        count, result = prefetched(op, product)
        assert count == sum(n >= large for n in sizes[1:]) == 3
        assert np.array_equal(result, expected)
        # The limit counts the bytes that the pass reads: without values, one block is large enough.
        assert prefetched(op, _core._debug.backed_pattern_counts)[0] == 1
        # It is the limit that kept the others back.
        _core._debug.set_backed_prefetch_min_bytes(op, 0)
        assert prefetched(op, product)[0] == len(sizes) - 1


@pytest.mark.skipif(sys.platform != "linux", reason="counts the threads in /proc")
def test_many_short_passes_leave_no_thread(files):
    path, M = files["csr"]
    x = np.random.default_rng(2).standard_normal((M.shape[1], 1))
    with backed(path, chunk_size=300, n_threads=1, prefetch=False) as op:
        expected = _core._debug.operator_product(op, x, "forward")
    before = _thread_count()
    for round_ in range(20):
        with ahead(path, chunk_size=300, n_threads=1) as op:
            for _ in range(25):
                assert np.array_equal(_core._debug.operator_product(op, x, "forward"), expected)
            assert _no_thread_left(before)


def test_open_backed_operator_for_passes_the_option(tmp_path):
    a = backed_adata(tmp_path)
    for value, want in ((None, _core.BACKED_PREFETCH_DEFAULT), (True, True), (False, False)):
        with an.io.operator.open_backed_operator_for(a, layer=None, context="test", backed_chunk_size=16, prefetch=value) as op:
            assert op.prefetch is want
    a.file.close()


# ---------------------------------------------------------------------------
# The GIL
# ---------------------------------------------------------------------------


def test_a_busy_python_thread_does_not_deadlock_a_pass(files):
    """With one shared libhdf5 every read takes h5py's lock, and so the GIL for a moment, on the I/O thread."""
    check_hdf5_runtime()
    path, M = files["csr"]
    x = np.random.default_rng(3).standard_normal((M.shape[1], 2))
    with backed(path, chunk_size=64, n_threads=1, prefetch=False) as op:
        expected = _core._debug.operator_product(op, x, "forward")

    stop = threading.Event()
    done = threading.Event()
    results = []

    def spin():
        n = 0
        while not stop.is_set():
            n += 1

    def passes():
        with ahead(path, chunk_size=64, n_threads=1) as op:
            for _ in range(5):
                results.append(np.array_equal(_core._debug.operator_product(op, x, "forward"), expected))
        done.set()

    threads = [threading.Thread(target=spin, daemon=True), threading.Thread(target=passes, daemon=True)]
    for thread in threads:
        thread.start()
    try:
        assert done.wait(60.0), "a pass did not finish next to a busy Python thread (deadlock?)"
    finally:
        stop.set()
    for thread in threads:
        thread.join(10.0)
    assert results == [True] * 5
