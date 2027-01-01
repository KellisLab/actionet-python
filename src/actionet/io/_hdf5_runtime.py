"""One-time check that h5py and ``actionet._core`` share a single libhdf5.

The check also decides how native HDF5 calls are kept apart from h5py's
(``context/DECISIONS.md``, "HDF5 calls are serialized"):

- ``_core`` serializes its own HDF5 calls with a process-wide mutex, always.
- With one shared libhdf5, h5py's calls go to the same library, under h5py's
  own lock, ``h5py._objects.phil``. The check installs that lock as the outer
  lock of ``_core``'s HDF5 sections, so the two exclude each other.
- With two libhdf5 copies there is nothing to share: each copy has its own
  state. No outer lock is installed, and :class:`HDF5RuntimeWarning` is
  emitted.
"""

from __future__ import annotations

import threading
import warnings

_checked = False
# The first callers of several threads wait here until the check has run and the lock is installed.
_check_lock = threading.Lock()


class HDF5RuntimeWarning(UserWarning):
    """More than one HDF5 library is in use in this process.

    Emitted once per process, by the first backed operation, when h5py and the extension of
    actionet load different copies of libhdf5, or different versions of it. This is common
    after `pip install h5py`. Backed operations still work, but the two copies share neither
    locks nor compression filters ([use a single libhdf5][use-a-single-libhdf5]). In-memory
    analyses are not affected.
    """


def check_hdf5_runtime() -> None:
    """Run the HDF5 runtime check once per process, before the first native backed operation.

    Warns with :class:`HDF5RuntimeWarning` when more than one core libhdf5 is
    loaded, or when ``_core``'s HDF5 version differs from h5py's. Otherwise
    h5py and ``_core`` share one libhdf5, and h5py's lock becomes the outer
    lock of ``_core``'s HDF5 sections. Never called at import. Never raises.

    Every Python path that reaches native HDF5 code calls this first. A second
    thread that arrives during the first call waits until it has finished.
    """
    global _checked
    if _checked:
        return
    with _check_lock:
        if _checked:
            return
        message = None
        try:
            message = _mismatch_message()
            if message is None:
                _install_h5py_lock()
        except Exception:  # noqa: BLE001 - a diagnostic must never break a backed operation
            message = None  # _core's own mutex still holds
        # Only now: a thread that sees the flag may go straight to native code. Not
        # in a ``finally``: after Ctrl-C the next call has to try again.
        _checked = True
    if message is not None:
        warnings.warn(message, HDF5RuntimeWarning, stacklevel=2)

def _install_h5py_lock() -> None:
    """Make ``h5py._objects.phil`` the outer lock of ``_core``'s HDF5 sections.

    ``_core`` takes it before its own mutex for each HDF5 section (one open,
    one chunk read, one close) and releases it after, so h5py is blocked for
    one section at a time. The order is always h5py's lock, then the mutex.
    """
    import h5py

    from .. import _core

    _core.set_hdf5_outer_lock(h5py._objects.phil)


def _mismatch_message() -> str | None:
    # Import h5py first so its libhdf5 is loaded before the images are listed.
    import h5py

    from .. import _core

    libraries = [str(path) for path in _core.loaded_hdf5_libraries()]
    core_version = _core.hdf5_version()
    h5py_version = h5py.version.hdf5_version
    versions_differ = bool(core_version and h5py_version and core_version != h5py_version)
    if len(libraries) <= 1 and not versions_differ:
        return None

    core = f"HDF5 {core_version or 'unknown'}"
    core_library = _core_hdf5_library(_core)
    if core_library:
        core += f" ({core_library})"
    loaded = ", ".join(libraries) if libraries else "unknown"
    return (
        f"More than one HDF5 library is in use: actionet._core uses {core}, "
        f"h5py uses HDF5 {h5py_version}; loaded libhdf5 copies: {loaded}. "
        "Separate copies keep separate global state and locks, so actionet's "
        "'no concurrent HDF5 calls' rule cannot be enforced across them; opens "
        "of the same file through different copies interact only through OS "
        "file locks; and HDF5 filter plugins visible to one copy may be missing "
        "in the other. Use a single libhdf5: see "
        "https://kellislab.github.io/actionet-python/installation/#use-a-single-libhdf5"
    )


def _core_hdf5_library(core) -> str | None:
    try:
        return core.build_info()["hdf5"]["resolved_library"]
    except Exception:  # noqa: BLE001 - only used to enrich the message
        return None
