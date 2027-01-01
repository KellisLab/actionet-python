"""Build and runtime configuration report, for bug reports and support."""

from __future__ import annotations

import platform
import sys
from collections.abc import Mapping
from importlib import metadata
from typing import Any

_PACKAGES = ("numpy", "scipy", "h5py", "anndata")

_SECTION_TITLES = {
    "git": "Git",
    "compiler": "Compiler",
    "blas": "BLAS / LAPACK",
    "openmp": "OpenMP",
    "armadillo": "Armadillo",
    "simd": "SIMD",
    "hdf5": "HDF5",
    "python": "Python",
}


def build_info(print_: bool = False) -> dict:
    """Report how `actionet` was built and which libraries the process loaded.

    Include the printed report, `actionet.build_info(print_=True)`, when you report a problem.
    [Check the installation][check-the-installation] explains what to look for in it.

    Parameters
    ----------
    print_ : bool
        Also print the report, in sections.

    Returns
    -------
    dict
        The report. Each entry is a dict of fields, except `version`, `layout_engines` and `cuda`:

        - `version`: the version of the package.
        - `git`: for `actionet_python` and `libactionet`, the commit that was built (`sha`)
          and whether its checkout had changes (`dirty`).
        - `compiler`: the compiler, build type and flags; `march`, the `-march` or `-mcpu`
          value (`"default"` for a portable build); and whether link-time optimization was on.
        - `blas`: the BLAS and LAPACK libraries that were linked. With MKL's `mkl_rt`,
          `mkl_threading_layer` and `mkl_interface_layer` say whether `actionet` could select
          MKL's layers at import (`status`), and which layers are in effect; both are `None`
          without `mkl_rt`.
        - `openmp`: the OpenMP runtime that was linked, `max_threads`, and `loaded_runtimes`,
          the OpenMP runtimes loaded in the process. One is expected.
        - `armadillo`: the version and settings of the Armadillo library.
        - `simd`: the SIMD instructions of the network distances: `jsd`, chosen for this CPU
          at run time, and `hnswlib`, the level of the `l2` and `ip` distances, fixed at build
          time.
        - `hdf5`: the HDF5 version of the build (`compile_version`) and the loaded one
          (`runtime_version`), and `loaded_libraries`, the libhdf5 copies loaded in the
          process, h5py's included.
        - `layout_engines`: the engines of [`layout_network`][actionet.layout_network] in this
          build, `"uwot"` and `"actionet"`; a build with `LIBACTIONET_WITH_UWOT=OFF` has only
          `"actionet"`.
        - `cuda`: `False`; GPU support is not available yet.
        - `python`: the Python version, platform and executable, the versions of NumPy, SciPy,
          h5py and AnnData, and `h5py_hdf5_version`, the HDF5 version of h5py.

    Notes
    -----
    In the `hdf5` section, `loaded_libraries` should list one library, and `runtime_version`
    should equal `h5py_hdf5_version` of the `python` section. Otherwise h5py and `actionet`
    use two copies of HDF5, which share neither locks nor compression filters; see
    [use a single libhdf5][use-a-single-libhdf5].

    Examples
    --------
    >>> import actionet as an
    >>> info = an.build_info(print_=True)
    >>> info["hdf5"]["loaded_libraries"]
    """
    # _python_info imports h5py first, so that loaded_libraries lists its libhdf5 when it is
    # another copy than the extension's. The lists of loaded libraries hold real paths.
    python = _python_info()
    from . import _core

    info = _core.build_info()
    info["python"] = python
    if print_:
        print(format_build_info(info))
    return info


def format_build_info(info: Mapping[str, Any]) -> str:
    """Format a `build_info` dict as a text report in sections."""
    lines = ["ACTIONet build info", "==================="]
    scalars = {key: value for key, value in info.items() if not isinstance(value, Mapping)}
    lines.extend(_format_mapping(scalars, indent=0))
    for key, value in info.items():
        if not isinstance(value, Mapping):
            continue
        lines.append("")
        lines.append(_SECTION_TITLES.get(key, key))
        if key == "git":
            value = {name: _format_git(entry) for name, entry in value.items()}
        lines.extend(_format_mapping(value, indent=2))
    return "\n".join(lines)


def _python_info() -> dict:
    info: dict[str, Any] = {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": sys.executable,
    }
    for name in _PACKAGES:
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = None
    try:
        import h5py

        info["h5py_hdf5_version"] = h5py.version.hdf5_version
    except Exception:  # noqa: BLE001 - a broken h5py install must not break the report
        info["h5py_hdf5_version"] = None
    return info


def _format_git(entry: Any) -> Any:
    if not isinstance(entry, Mapping):
        return entry
    sha = entry.get("sha")
    dirty = entry.get("dirty")
    if dirty is None:
        return f"{sha}"
    return f"{sha} (dirty)" if dirty else f"{sha} (clean)"


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)


def _format_mapping(mapping: Mapping[str, Any], indent: int) -> list[str]:
    if not mapping:
        return []
    pad = " " * indent
    width = max(len(str(key)) for key in mapping) + 2
    lines = []
    for key, value in mapping.items():
        label = f"{pad}{key!s:<{width}}"
        if isinstance(value, Mapping):
            lines.append(f"{pad}{key}:")
            lines.extend(_format_mapping(value, indent + 2))
        elif isinstance(value, (list, tuple)):
            if not value:
                lines.append(f"{label}-")
            else:
                lines.append(f"{label}{_format_value(value[0])}")
                lines.extend(f"{' ' * len(label)}{_format_value(item)}" for item in value[1:])
        else:
            lines.append(f"{label}{_format_value(value)}")
    return lines
