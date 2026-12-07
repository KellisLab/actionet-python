"""One-time check that h5py and ``actionet._core`` share a single libhdf5."""

from __future__ import annotations

import warnings

_checked = False


class HDF5RuntimeWarning(UserWarning):
    """More than one HDF5 library is in use in this process."""


def check_hdf5_runtime() -> None:
    """Warn once per process when h5py and ``actionet._core`` use different libhdf5 copies.

    Warns with :class:`HDF5RuntimeWarning` when more than one core libhdf5 is
    loaded, or when ``_core``'s HDF5 version differs from h5py's. Called before
    the first native backed operation, never at import. Never raises.
    """
    global _checked
    if _checked:
        return
    _checked = True
    try:
        message = _mismatch_message()
    except Exception:  # noqa: BLE001 - a diagnostic must never break a backed operation
        return
    if message is not None:
        warnings.warn(message, HDF5RuntimeWarning, stacklevel=2)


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
        "in the other. Use a single libhdf5: see 'HDF5: use a single libhdf5' "
        "in the actionet README."
    )


def _core_hdf5_library(core) -> str | None:
    try:
        return core.build_info()["hdf5"]["resolved_library"]
    except Exception:  # noqa: BLE001 - only used to enrich the message
        return None
