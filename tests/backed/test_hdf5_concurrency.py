"""Native HDF5 calls are serialized (P8.4).

Python threads, each with its own backed operators on the same files, run
products, row statistics and column takes at the same time, while other threads
read the same files through h5py and create and destroy operators (closed,
dropped, and collected by the garbage collector). Every result equals the
single-threaded one, and nothing deadlocks.

The tests run in both HDF5 setups: two libhdf5 copies (pip's h5py: the core's
mutex only) and one shared libhdf5 (conda-forge: h5py's lock is the outer lock
of the core's HDF5 sections).

The stress test of the plan (4 threads, 2 operators on one file plus h5py
reads, 30 s) is opt-in::

    ACTIONET_RUN_HDF5_STRESS=1 python -m pytest tests/backed/test_hdf5_concurrency.py -m stress -q

``ACTIONET_HDF5_STRESS_SECONDS`` changes its duration.
"""

from __future__ import annotations

import faulthandler
import gc
import os
import sys
import threading
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet._core as _core
from actionet.io._hdf5_runtime import check_hdf5_runtime

N_OBS, N_VARS = 480, 64
FORMATS = ("csr", "csc", "dense", "csr_gzip")
# Generous: a deadlock is the only way to reach it.
JOIN_TIMEOUT = 90.0


def _matrix() -> np.ndarray:
    rng = np.random.default_rng(404)
    X = rng.poisson(0.6, size=(N_OBS, N_VARS)).astype(np.float64)
    X[rng.random((N_OBS, N_VARS)) < 0.5] = 0.0
    return X


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("hdf5_concurrency")
    X = _matrix()
    out = {}
    for fmt in FORMATS:
        stored = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": np.asarray, "csr_gzip": sp.csr_matrix}[fmt](X)
        obs = pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)])
        var = pd.DataFrame(index=[f"g{i}" for i in range(N_VARS)])
        out[fmt] = str(root / f"{fmt}.h5ad")
        ad.AnnData(X=stored, obs=obs, var=var).write_h5ad(
            out[fmt], compression="gzip" if fmt.endswith("gzip") else None
        )
    return out


def _open(path: str, *, n_threads: int = 2, prefetch: bool = False, **kwargs):
    # Many chunks per pass, so that the threads meet inside HDF5. With ``prefetch`` a sparse
    # operator reads every block but the first of a pass on a thread of its own.
    op = _core.create_backed_operator(
        file_path=path, group_path="/X", chunk_size=48, n_threads=n_threads, prefetch=prefetch, **kwargs
    )
    if prefetch and isinstance(op, _core.BackedSparseMatrixOperator):
        _core.set_backed_prefetch_min_bytes(op, 0)
    return op


class _Inputs:
    """Inputs shared by every thread (read-only)."""

    def __init__(self) -> None:
        rng = np.random.default_rng(7)
        self.forward = np.asfortranarray(rng.standard_normal((N_VARS, 3)))
        self.transpose = np.asfortranarray(rng.standard_normal((N_OBS, 3)))
        self.cols = np.array([5, 0, 63, 5, 31], dtype=np.int64)
        self.rows = np.array([470, 3, 3, 200], dtype=np.int64)
        self.scale = np.linspace(0.5, 2.0, N_OBS)


def _operations(inputs: _Inputs):
    """``name -> callable(op)``: every kind of read an operator has."""
    return {
        "forward": lambda op: _core.operator_product(op, inputs.forward, "forward"),
        "transpose": lambda op: _core.operator_product(op, inputs.transpose, "transpose"),
        "row_stats": lambda op: np.column_stack(_core.backed_row_stats(op)),
        "take_dense": lambda op: _core.backed_take_columns(op, inputs.cols),
        "take_rows": lambda op: _core.backed_take_columns(op, inputs.cols, row_indices=inputs.rows),
        "take_sparse": lambda op: _core.backed_take_columns(op, inputs.cols, prefer_sparse=True).toarray(),
    }


_TRANSFORMS = {
    "raw": {},
    "lognorm": {"apply_log1p": True, "log_scale": 1.0},
}


def _transform_kwargs(name: str, inputs: _Inputs) -> dict:
    kwargs = dict(_TRANSFORMS[name])
    if name == "lognorm":
        kwargs["row_scale_factors"] = inputs.scale
    return kwargs


def _expected(paths, inputs: _Inputs) -> dict:
    """Single-threaded results of every operation, format and transform."""
    operations = _operations(inputs)
    out = {}
    for fmt, path in paths.items():
        for transform in _TRANSFORMS:
            op = _open(path, **_transform_kwargs(transform, inputs))
            try:
                for name, call in operations.items():
                    out[fmt, transform, name] = call(op)
            finally:
                _core.close_backed_operator(op)
    return out


def _same(fmt: str, name: str, got: np.ndarray, want: np.ndarray) -> bool:
    if fmt == "dense" and name in ("forward", "transpose"):
        # Dense products run in BLAS, whose summation order depends on how it splits the work.
        return bool(np.allclose(got, want, rtol=1e-11, atol=1e-11))
    return bool(np.array_equal(got, want))


class _Run:
    """Threads, the first error of each, and a deadline."""

    def __init__(self, seconds: float) -> None:
        self.deadline = time.monotonic() + seconds
        self.errors: list[str] = []
        self.counts: dict[str, int] = {}
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def running(self) -> bool:
        return time.monotonic() < self.deadline and not self.errors

    def count(self, what: str, n: int = 1) -> None:
        with self._lock:
            self.counts[what] = self.counts.get(what, 0) + n

    def start(self, name: str, target, *args) -> None:
        def body() -> None:
            try:
                target(self, *args)
            except BaseException as exc:  # noqa: BLE001 - reported by the main thread
                with self._lock:
                    self.errors.append(f"{name}: {type(exc).__name__}: {exc}")

        thread = threading.Thread(target=body, name=name, daemon=True)
        self._threads.append(thread)
        thread.start()

    def join(self) -> None:
        """Wait for the threads: until the deadline, then at most ``JOIN_TIMEOUT`` more."""
        end = self.deadline + JOIN_TIMEOUT
        # A deadlock must not hang the whole suite: print every stack and end the process.
        faulthandler.dump_traceback_later(max(1.0, end - time.monotonic()) + 30.0, exit=True, file=sys.stderr)
        try:
            for thread in self._threads:
                thread.join(max(0.0, end - time.monotonic()))
            stuck = [thread.name for thread in self._threads if thread.is_alive()]
            if stuck:
                faulthandler.dump_traceback(file=sys.stderr)
                pytest.fail(f"threads did not finish {JOIN_TIMEOUT:.0f} s after the deadline (deadlock?): {stuck}")
        finally:
            faulthandler.cancel_dump_traceback_later()
        assert not self.errors, "\n".join(self.errors)


def _operator_thread(run: _Run, paths, inputs: _Inputs, expected, seed: int, formats=FORMATS) -> None:
    """Own operators, one after the other: open, read, and close, drop or leave to the collector."""
    rng = np.random.default_rng(seed)
    operations = _operations(inputs)
    names = list(operations)
    while run.running():
        fmt = formats[int(rng.integers(len(formats)))]
        transform = "lognorm" if rng.random() < 0.3 else "raw"
        op = _open(paths[fmt], n_threads=int(rng.integers(1, 3)), prefetch=bool(rng.integers(2)),
                   **_transform_kwargs(transform, inputs))
        for _ in range(int(rng.integers(1, 4))):
            name = names[int(rng.integers(len(names)))]
            got = operations[name](op)
            if not _same(fmt, name, got, expected[fmt, transform, name]):
                raise AssertionError(f"{fmt}/{transform}/{name} differs from the single-threaded result")
            run.count("operator reads")
        ending = int(rng.integers(3))
        if ending == 0:
            _core.close_backed_operator(op)
        elif ending == 1:
            del op  # destroyed here, with the GIL held
        else:
            cycle = [op]
            cycle.append(cycle)  # left to the garbage collector
            del op, cycle
        run.count("operators")


def _h5py_thread(run: _Run, paths, seed: int) -> None:
    """Reads of the same files through h5py, with files kept open and reopened."""
    rng = np.random.default_rng(seed)
    X = _matrix()
    csr = sp.csr_matrix(X)
    csc = sp.csc_matrix(X)
    held = None
    while run.running():
        fmt = FORMATS[int(rng.integers(len(FORMATS)))]
        if held is None or rng.random() < 0.5:
            if held is not None:
                held.close()
            held = h5py.File(paths[fmt], "r")
            held_fmt = fmt
        node = held["X"]
        a = int(rng.integers(0, N_OBS - 40))
        if held_fmt == "dense":
            if not np.array_equal(node[a : a + 40], X[a : a + 40]):
                raise AssertionError("h5py read of the dense matrix differs")
        else:
            reference = csc if held_fmt == "csc" else csr
            if not (
                np.array_equal(node["data"][...], reference.data)
                and np.array_equal(node["indices"][...], reference.indices)
                and np.array_equal(node["indptr"][...], reference.indptr)
            ):
                raise AssertionError(f"h5py read of {held_fmt} differs")
        run.count("h5py reads")
    if held is not None:
        held.close()


def _collector_thread(run: _Run, paths) -> None:
    """Operators in reference cycles, destroyed by explicit collections."""
    while run.running():
        for fmt in FORMATS:
            cycle = [_open(paths[fmt], n_threads=1)]
            cycle.append(cycle)
        del cycle
        gc.collect()
        run.count("collections")
        time.sleep(0.002)


def test_operators_h5py_and_the_collector_run_concurrently(paths):
    check_hdf5_runtime()  # as every Python entry point does before its first native HDF5 call
    inputs = _Inputs()
    expected = _expected(paths, inputs)
    opens_before = _core.hdf5_guard_counters()["readonly_opens"]

    run = _Run(seconds=2.5)
    for i in range(4):
        run.start(f"operators-{i}", _operator_thread, paths, inputs, expected, 100 + i)
    for i in range(2):
        run.start(f"h5py-{i}", _h5py_thread, paths, 200 + i)
    run.start("collector", _collector_thread, paths)
    run.join()

    # Every kind of thread did real work.
    assert run.counts.get("operator reads", 0) >= 8, run.counts
    assert run.counts.get("h5py reads", 0) >= 4, run.counts
    assert run.counts.get("collections", 0) >= 2, run.counts

    # One file open per operator, also under concurrency.
    gc.collect()
    opened = _core.hdf5_guard_counters()["readonly_opens"] - opens_before
    created = run.counts["operators"] + len(FORMATS) * run.counts["collections"]
    assert opened == created, (opened, created, run.counts)

    # The single-threaded results still hold afterwards.
    again = _expected(paths, inputs)
    for key, want in expected.items():
        assert _same(key[0], key[2], again[key], want), key


def test_native_transfers_run_next_to_operators(paths, tmp_path):
    """The transfer engine (inspect, validate, copy) and operators on the same file."""
    check_hdf5_runtime()
    inputs = _Inputs()
    expected = _expected({"csr": paths["csr"]}, inputs)
    X = _matrix()

    def transfers(run: _Run, index: int) -> None:
        destination = str(tmp_path / f"copy_{index}.h5")
        round_ = 0
        while run.running():
            info = _core.h5ad_inspect_matrix(paths["csr"], "/X")
            if tuple(info["shape"]) != (N_OBS, N_VARS):
                raise AssertionError("inspect_matrix returned another shape")
            if not _core.h5ad_validate_matrix(paths["csc"], "/X", full=True)["valid"]:
                raise AssertionError("validate_matrix rejected a valid matrix")
            with h5py.File(destination, "w"):
                pass
            rows = np.arange(round_ % 7, N_OBS, 3, dtype=np.int64)
            _core.h5ad_subset_matrix(paths["csr_gzip"], "/X", destination, "/X", rows, None, max_rows_per_batch=32)
            with h5py.File(destination, "r") as f:
                g = f["X"]
                got = sp.csr_matrix((g["data"][...], g["indices"][...], g["indptr"][...]), shape=(len(rows), N_VARS))
            if not np.array_equal(got.toarray(), X[rows]):
                raise AssertionError("a native subset differs from the matrix")
            round_ += 1
            run.count("transfers")

    run = _Run(seconds=1.5)
    for i in range(2):
        run.start(f"transfers-{i}", transfers, i)
    for i in range(2):
        run.start(f"operators-{i}", _operator_thread, paths, inputs, expected, 300 + i, ("csr",))
    run.join()
    assert run.counts.get("transfers", 0) >= 2, run.counts
    assert run.counts.get("operator reads", 0) >= 2, run.counts


@pytest.mark.stress
@pytest.mark.parametrize("prefetch", [False, True])
def test_hdf5_stress_two_operators_four_threads_and_h5py(paths, prefetch):
    """4 threads share 2 operators on one file (one thread at a time each) and read it through h5py."""
    if os.environ.get("ACTIONET_RUN_HDF5_STRESS") != "1":
        pytest.skip("set ACTIONET_RUN_HDF5_STRESS=1 to run the 30 s HDF5 stress test")
    seconds = float(os.environ.get("ACTIONET_HDF5_STRESS_SECONDS", "30"))

    check_hdf5_runtime()
    inputs = _Inputs()
    path = paths["csr_gzip"]
    expected = _expected({"csr_gzip": path}, inputs)
    operations = _operations(inputs)
    names = list(operations)
    reference = sp.csr_matrix(_matrix())

    # An operator object is used by one thread at a time: each has its own Python lock.
    operators = [
        ("raw", _open(path, n_threads=2, prefetch=prefetch), threading.Lock()),
        ("lognorm", _open(path, n_threads=4, prefetch=prefetch, **_transform_kwargs("lognorm", inputs)), threading.Lock()),
    ]

    def worker(run: _Run, seed: int) -> None:
        rng = np.random.default_rng(seed)
        with h5py.File(path, "r") as f:
            node = f["X"]
            while run.running():
                transform, op, lock = operators[int(rng.integers(2))]
                if lock.acquire(blocking=False):
                    try:
                        name = names[int(rng.integers(len(names)))]
                        got = operations[name](op)
                    finally:
                        lock.release()
                    if not _same("csr_gzip", name, got, expected["csr_gzip", transform, name]):
                        raise AssertionError(f"{transform}/{name} differs from the single-threaded result")
                    run.count("operator reads")
                # The other operator is busy, or in any case: a read through h5py.
                a = int(rng.integers(0, reference.nnz - 500))
                if not (
                    np.array_equal(node["data"][a : a + 500], reference.data[a : a + 500])
                    and np.array_equal(node["indices"][a : a + 500], reference.indices[a : a + 500])
                ):
                    raise AssertionError("h5py read differs")
                run.count("h5py reads")

    run = _Run(seconds=seconds)
    try:
        for i in range(4):
            run.start(f"stress-{i}", worker, 500 + i)
        run.join()
    finally:
        for _, op, _lock in operators:
            _core.close_backed_operator(op)
    print(f"\nHDF5 stress, {seconds:.0f} s, prefetch={prefetch}: {run.counts}; counters {_core.hdf5_guard_counters()}")
    assert run.counts.get("operator reads", 0) > 50 and run.counts.get("h5py reads", 0) > 50, run.counts
