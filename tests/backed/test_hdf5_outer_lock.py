"""The outer lock of the core's HDF5 sections (P8.4, decision 4).

- ``check_hdf5_runtime`` installs ``h5py._objects.phil`` exactly when h5py and
  ``_core`` share one libhdf5. The tests run in both setups and assert the
  branch of the environment they run in.
- With a lock object installed through the binding, every native HDF5 section
  acquires and releases it, on the thread of the call, and an exception in a
  native read leaves it released.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import actionet._core as _core
from actionet.io import _hdf5_runtime

N_OBS, N_VARS = 90, 30


def _matrix() -> np.ndarray:
    rng = np.random.default_rng(17)
    return rng.poisson(1.0, size=(N_OBS, N_VARS)).astype(np.float64)


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    root = tmp_path_factory.mktemp("outer_lock")
    X = _matrix()
    obs = pd.DataFrame(index=[f"c{i}" for i in range(N_OBS)])
    var = pd.DataFrame(index=[f"g{i}" for i in range(N_VARS)])
    out = {}
    for fmt, stored, compression in (
        ("csr", sp.csr_matrix(X), None),
        ("csc", sp.csc_matrix(X), None),
        ("dense", X, None),
        ("csr_gzip", sp.csr_matrix(X), "gzip"),
    ):
        out[fmt] = str(root / f"{fmt}.h5ad")
        ad.AnnData(X=stored, obs=obs, var=var).write_h5ad(out[fmt], compression=compression)
    return out


def _shares_one_libhdf5() -> bool:
    """What this environment is, from the loaded libraries and versions (not from the code under test)."""
    libraries = _core.loaded_hdf5_libraries()
    return len(libraries) <= 1 and _core.hdf5_version() == h5py.version.hdf5_version


# ---- the real lock: installed exactly when one libhdf5 is shared ----------------------------------

_CHILD = r"""
import json, sys
import h5py
import numpy as np
import actionet._core as _core
from actionet.io import operator

path = sys.argv[1]
report = {"at_import": _core.hdf5_outer_lock() is None}
import warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    op = operator._create_backed_operator(file_path=path, group_path="/X", chunk_size=16)
lock = _core.hdf5_outer_lock()
before = _core.hdf5_guard_counters()
stats = _core.backed_row_stats(op)
after = _core.hdf5_guard_counters()
_core.close_backed_operator(op)
report.update(
    is_phil=lock is h5py._objects.phil,
    is_none=lock is None,
    warned=[w.category.__name__ for w in caught],
    sections=after["guarded_sections"] - before["guarded_sections"],
    outer_sections=after["outer_lock_sections"] - before["outer_lock_sections"],
    libraries=len(_core.loaded_hdf5_libraries()),
    same_version=_core.hdf5_version() == h5py.version.hdf5_version,
    row_sum=float(np.sum(stats[0])),
)
print(json.dumps(report))
"""


def test_fresh_process_installs_h5py_lock_exactly_when_libhdf5_is_shared(paths):
    """In a new interpreter: nothing at import; the first backed operation decides."""
    env = dict(os.environ)
    env.pop("PYTHONWARNINGS", None)
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, paths["csr"]], capture_output=True, text=True, env=env, timeout=300
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])

    assert report["at_import"], "an outer lock was installed at import"
    shared = report["libraries"] <= 1 and report["same_version"]
    assert shared == _shares_one_libhdf5()
    assert report["sections"] > 0
    assert report["row_sum"] == float(_matrix().sum())
    if shared:
        assert report["is_phil"], "one shared libhdf5, but h5py's lock is not the outer lock"
        assert report["outer_sections"] == report["sections"], "a section ran without h5py's lock"
        assert "HDF5RuntimeWarning" not in report["warned"]
    else:
        assert report["is_none"], "two libhdf5 copies, but an outer lock is installed"
        assert report["outer_sections"] == 0
        assert "HDF5RuntimeWarning" in report["warned"]


def test_this_process_has_h5py_lock_exactly_when_libhdf5_is_shared():
    _hdf5_runtime.check_hdf5_runtime()
    lock = _core.hdf5_outer_lock()
    if _shares_one_libhdf5():
        assert lock is h5py._objects.phil
    else:
        assert lock is None


# ---- a recording lock installed through the binding ------------------------------------------------


class RecordingLock:
    """Reentrant lock that counts its calls and the threads that make them."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.acquired = 0
        self.released = 0
        self.held = 0
        self.threads: set[int] = set()

    def acquire(self) -> bool:
        self._lock.acquire()
        self.acquired += 1
        self.held += 1
        self.threads.add(threading.get_ident())
        return True

    def release(self) -> None:
        self.held -= 1
        self.released += 1
        self._lock.release()

    def balanced(self) -> bool:
        return self.held == 0 and self.acquired == self.released


@pytest.fixture
def installed():
    """Install a lock object for one test and put back what was installed before."""
    previous = _core.hdf5_outer_lock()

    def install(lock):
        _core.set_hdf5_outer_lock(lock)
        return lock

    try:
        yield install
    finally:
        if previous is None:
            _core.clear_hdf5_outer_lock()
        else:
            _core.set_hdf5_outer_lock(previous)
        assert _core.hdf5_outer_lock() is previous


def _open(path: str, **kwargs):
    return _core.create_backed_operator(file_path=path, group_path="/X", chunk_size=16, **kwargs)


@pytest.mark.parametrize("fmt", ["csr", "csc", "dense"])
def test_native_reads_acquire_and_release_the_installed_lock(paths, installed, fmt):
    lock = installed(RecordingLock())
    assert _core.hdf5_outer_lock() is lock
    counters = _core.hdf5_guard_counters()

    op = _open(paths[fmt], n_threads=4)
    assert lock.acquired > 0 and lock.balanced(), "opening an operator"

    forward = np.ones((N_VARS, 2))
    cols = np.array([3, 0, 7], dtype=np.int64)
    reads = {
        "product": lambda: _core.operator_product(op, forward, "forward"),
        "transposed product": lambda: _core.operator_product(op, np.ones((N_OBS, 2)), "transpose"),
        "row statistics": lambda: _core.backed_row_stats(op),
        "column take": lambda: _core.backed_take_columns(op, cols),
        "sparse column take": lambda: _core.backed_take_columns(op, cols, prefer_sparse=True),
        "svd": lambda: _core.run_svd(op, k=3, seed=0, algorithm=1, verbose=False),
    }
    for name, read in reads.items():
        before = lock.acquired
        read()
        assert lock.acquired > before, f"{name} took no outer lock"
        assert lock.balanced(), f"{name} left the outer lock held"

    before = lock.acquired
    _core.close_backed_operator(op)
    assert lock.acquired == before + 1 and lock.balanced(), "closing is one section"
    before = lock.acquired
    _core.close_backed_operator(op)
    assert lock.acquired == before, "closing twice takes nothing"

    # The transfer engine takes it too.
    before = lock.acquired
    assert tuple(_core.h5ad_inspect_matrix(paths[fmt], "/X")["shape"]) == (N_OBS, N_VARS)
    assert _core.h5ad_validate_matrix(paths[fmt], "/X", full=True)["valid"]
    assert lock.acquired > before and lock.balanced()

    # Every section took the lock exactly once, on the calling thread: no HDF5 call on an OpenMP thread.
    now = _core.hdf5_guard_counters()
    sections = now["guarded_sections"] - counters["guarded_sections"]
    assert now["outer_lock_sections"] - counters["outer_lock_sections"] == sections == lock.acquired
    assert lock.threads == {threading.get_ident()}

    np.testing.assert_array_equal(
        _core.backed_take_columns(_open(paths[fmt]), np.arange(N_VARS, dtype=np.int64)), _matrix()
    )


def test_operator_destroyed_by_the_collector_takes_the_lock(paths, installed):
    """Destruction runs with the GIL held; it still takes the outer lock first, and releases it."""
    gc.collect()  # operators that earlier tests left in cycles
    lock = installed(RecordingLock())
    cycle = [_open(paths["csr"])]
    cycle.append(cycle)
    before = lock.acquired
    del cycle
    gc.collect()
    assert lock.acquired == before + 1, "destroying an operator is one section"
    assert lock.balanced()

    op = _open(paths["dense"])
    before = lock.acquired
    del op
    assert lock.acquired == before + 1 and lock.balanced()


def test_exception_in_a_native_call_leaves_the_lock_released(paths, installed, tmp_path, capfd):
    lock = installed(RecordingLock())

    # A check that fails inside a guarded section.
    before = lock.acquired
    with pytest.raises(RuntimeError, match="path not found"):
        _core.create_backed_operator(file_path=paths["csr"], group_path="/no_such_matrix")
    assert lock.acquired > before and lock.balanced()

    before = lock.acquired
    with pytest.raises(RuntimeError, match="H5AD matrix path does not exist"):
        _core.h5ad_inspect_matrix(paths["csr"], "/no_such_matrix")
    assert lock.acquired > before and lock.balanced()

    # A constructor that throws after the file and the datasets are open.
    before = lock.acquired
    with pytest.raises(RuntimeError, match="row_scale_factors length must equal n_obs"):
        _open(paths["csr"], row_scale_factors=np.ones(N_OBS - 1))
    with pytest.raises(RuntimeError, match="log_scale must be finite"):
        _open(paths["dense"], apply_log1p=True, log_scale=float("nan"))
    assert lock.acquired > before and lock.balanced()

    # A read that HDF5 itself fails: the compressed chunks are gone from under an open operator.
    broken = str(tmp_path / "truncated.h5ad")
    with open(paths["csr_gzip"], "rb") as source, open(broken, "wb") as destination:
        destination.write(source.read())
    op = _open(broken)
    os.truncate(broken, 2048)
    before = lock.acquired
    with pytest.raises(RuntimeError):
        _core.backed_row_stats(op)
    assert lock.acquired > before, "the failing read took no outer lock"
    assert lock.balanced(), "a failed HDF5 read left the outer lock held"
    _core.close_backed_operator(op)
    assert lock.balanced()
    capfd.readouterr()  # HDF5's error stack of the failed read

    # The lock still works afterwards.
    np.testing.assert_array_equal(
        _core.backed_take_columns(_open(paths["csr"]), np.arange(N_VARS, dtype=np.int64)), _matrix()
    )
    assert lock.balanced()


def test_lock_that_cannot_be_acquired_does_not_break_reads(paths, installed, monkeypatch):
    """``acquire`` raising is reported as unraisable; the section runs under the core's mutex alone."""

    class Broken:
        releases = 0

        def acquire(self):
            raise RuntimeError("cannot acquire")

        def release(self):
            Broken.releases += 1

    reported = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: reported.append(unraisable.exc_value))
    installed(Broken())
    values = _core.backed_take_columns(_open(paths["csr"]), np.arange(N_VARS, dtype=np.int64))
    np.testing.assert_array_equal(values, _matrix())
    assert reported and all(str(exc) == "cannot acquire" for exc in reported)
    assert Broken.releases == 0, "release was called for a lock that was not acquired"


def test_set_hdf5_outer_lock_rejects_objects_that_are_not_locks(installed):
    previous = _core.hdf5_outer_lock()
    with pytest.raises(AttributeError):
        _core.set_hdf5_outer_lock(object())

    class NotCallable:
        acquire = 1
        release = 2

    with pytest.raises(TypeError, match="acquire"):
        _core.set_hdf5_outer_lock(NotCallable())
    assert _core.hdf5_outer_lock() is previous


def test_clear_removes_the_lock(paths, installed):
    lock = installed(RecordingLock())
    _core.clear_hdf5_outer_lock()
    assert _core.hdf5_outer_lock() is None
    before = _core.hdf5_guard_counters()
    _core.backed_row_stats(_open(paths["csc"]))
    after = _core.hdf5_guard_counters()
    assert lock.acquired == 0
    assert after["guarded_sections"] > before["guarded_sections"]
    assert after["outer_lock_sections"] == before["outer_lock_sections"]
