"""HDF5 runtime check, once per process: warn when more than one libhdf5 is in use; otherwise
make h5py's lock the outer lock of the core's HDF5 sections.

The library lists and versions are simulated here, and the binding that installs the lock is
replaced by a recorder, so these tests never change the lock of the test process.
``tests/backed/test_hdf5_outer_lock.py`` covers the real environment and the real binding.
"""

import sys
import warnings

import h5py
import pytest

from actionet import _core
from actionet.io import HDF5RuntimeWarning, _hdf5_runtime, native_h5ad, operator

SINGLE = ["/env/lib/libhdf5.so.310"]
TWO = ["/opt/homebrew/lib/libhdf5.320.dylib", "/site-packages/h5py/.dylibs/libhdf5.320.0.0.dylib"]


@pytest.fixture(autouse=True)
def reset_once_flag(monkeypatch):
    monkeypatch.setattr(_hdf5_runtime, "_checked", False)


@pytest.fixture(autouse=True)
def installed_locks(monkeypatch):
    """The lock objects that the check handed to ``_core.set_hdf5_outer_lock``."""
    installed = []
    monkeypatch.setattr(_core, "set_hdf5_outer_lock", installed.append)
    return installed


def simulate(monkeypatch, libraries, core_version, h5py_version):
    monkeypatch.setattr(_core, "loaded_hdf5_libraries", lambda: list(libraries))
    monkeypatch.setattr(_core, "hdf5_version", lambda: core_version)
    monkeypatch.setattr(h5py.version, "hdf5_version", h5py_version)


def hdf5_warnings(record):
    return [w for w in record if issubclass(w.category, HDF5RuntimeWarning)]


def test_single_library_with_matching_versions_does_not_warn(monkeypatch, installed_locks):
    simulate(monkeypatch, SINGLE, "1.14.6", "1.14.6")
    with warnings.catch_warnings():
        warnings.simplefilter("error", HDF5RuntimeWarning)
        _hdf5_runtime.check_hdf5_runtime()
        _hdf5_runtime.check_hdf5_runtime()
    # One shared libhdf5: h5py's lock becomes the outer lock, once.
    assert len(installed_locks) == 1 and installed_locks[0] is h5py._objects.phil


def test_two_libraries_warn_exactly_once(monkeypatch, installed_locks):
    simulate(monkeypatch, TWO, "2.3.0", "2.0.0")
    with pytest.warns(HDF5RuntimeWarning) as record:
        _hdf5_runtime.check_hdf5_runtime()
    with warnings.catch_warnings():
        warnings.simplefilter("error", HDF5RuntimeWarning)
        _hdf5_runtime.check_hdf5_runtime()
    # Two copies have separate state: no outer lock.
    assert installed_locks == []
    caught = hdf5_warnings(record)
    assert len(caught) == 1
    message = str(caught[0].message)
    for library in TWO:
        assert library in message
    assert "2.3.0" in message and "2.0.0" in message
    assert "no concurrent HDF5 calls" in message
    assert "OS file locks" in message
    assert "filter plugins" in message
    assert "installation/#use-a-single-libhdf5" in message


def test_version_mismatch_warns(monkeypatch, installed_locks):
    simulate(monkeypatch, SINGLE, "1.14.6", "1.14.3")
    with pytest.warns(HDF5RuntimeWarning, match=r"1\.14\.6.*1\.14\.3"):
        _hdf5_runtime.check_hdf5_runtime()
    assert installed_locks == []


def test_unknown_libraries_with_matching_versions_install_the_lock(monkeypatch, installed_locks):
    """No library could be listed and the versions agree: treated as shared, the safe side."""
    simulate(monkeypatch, [], "1.14.6", "1.14.6")
    with warnings.catch_warnings():
        warnings.simplefilter("error", HDF5RuntimeWarning)
        _hdf5_runtime.check_hdf5_runtime()
    assert installed_locks == [h5py._objects.phil]


def test_failures_never_raise(monkeypatch, installed_locks):
    def broken():
        raise RuntimeError("image enumeration failed")

    monkeypatch.setattr(_core, "loaded_hdf5_libraries", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _hdf5_runtime.check_hdf5_runtime()

    monkeypatch.setattr(_hdf5_runtime, "_checked", False)
    monkeypatch.setitem(sys.modules, "h5py", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _hdf5_runtime.check_hdf5_runtime()
    assert installed_locks == []


def test_failing_lock_installation_never_raises(monkeypatch):
    def broken(lock):
        raise RuntimeError("binding failed")

    simulate(monkeypatch, SINGLE, "1.14.6", "1.14.6")
    monkeypatch.setattr(_core, "set_hdf5_outer_lock", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _hdf5_runtime.check_hdf5_runtime()


def test_interrupted_check_runs_again(monkeypatch, installed_locks):
    """Ctrl-C during the first check must not leave h5py's lock uninstalled for good."""
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(_hdf5_runtime, "_mismatch_message", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _hdf5_runtime.check_hdf5_runtime()
    assert not _hdf5_runtime._checked

    monkeypatch.setattr(_hdf5_runtime, "_mismatch_message", lambda: None)
    _hdf5_runtime.check_hdf5_runtime()
    assert _hdf5_runtime._checked and len(installed_locks) == 1


def test_backed_operator_factory_runs_the_check(monkeypatch):
    simulate(monkeypatch, TWO, "2.3.0", "2.3.0")
    monkeypatch.setattr(_core, "create_backed_operator", lambda **kwargs: "op")
    with pytest.warns(HDF5RuntimeWarning):
        op = operator._create_backed_operator(file_path="x.h5ad", group_path="/X", chunk_size=8)
    assert op == "op"


def test_native_transfer_runs_the_check(monkeypatch):
    simulate(monkeypatch, TWO, "2.3.0", "2.3.0")
    monkeypatch.setattr(_core, "h5ad_copy_matrix", lambda *args, **kwargs: {"ok": True})
    with pytest.warns(HDF5RuntimeWarning):
        stats = native_h5ad.native_copy_matrix(
            "src.h5ad", "/X", "dst.h5ad", "/X", max_rows_per_batch=8, preserve_layout=True
        )
    assert stats == {"ok": True}
