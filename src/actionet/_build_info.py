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
    """Return how the ``actionet`` extension was built and what it loaded.

    Parameters
    ----------
    print_
        Also print a readable, sectioned report.

    Returns
    -------
    dict
        Nested dict with the keys:

        - ``version``: package version the extension was built as.
        - ``git``: ``actionet_python`` and ``libactionet``, each
          ``{"sha", "dirty"}`` at configure time (``"unknown"`` / ``None``
          without git).
        - ``compiler``: ``id``, ``version``, ``build_type``, ``cxx_flags``,
          ``march`` (``-march=``/``-mcpu=`` value or ``"default"``),
          ``lto_core``, ``lto_library``.
        - ``blas``: ``vendor``, ``bla_vendor``, ``libraries``,
          ``lapack_libraries``, ``cblas_include_dir``, ``mkl_headers``
          (``LIBACTIONET_BLAS_MKL``), ``accelerate``, ``mkl_rt``, and
          ``mkl_threading_layer`` / ``mkl_interface_layer``: ``None`` unless
          linked against ``mkl_rt``, else ``{"status", "requested",
          "effective", "env"}`` where status is ``applied``,
          ``not_applied`` (MKL was initialized earlier, e.g. by an MKL-linked
          numpy), ``skipped_env`` (``MKL_THREADING_LAYER`` /
          ``MKL_INTERFACE_LAYER`` set) or ``symbol_missing``.
        - ``openmp``: ``runtime`` (GNU, INTEL, LLVM), ``library`` (linked at
          build time), ``version`` (``_OPENMP``), ``max_threads``,
          ``resolved_library`` (image providing ``omp_get_max_threads``),
          ``loaded_runtimes``.
        - ``armadillo``: ``version``, ``arma_64bit_word``,
          ``openmp_threads`` (``ARMA_OPENMP_THREADS``), ``no_debug``,
          ``use_openmp``, ``blas_long_long``.
        - ``simd``: ``jsd``, the version of the ``jsd`` network distance chosen
          for this CPU at runtime (``avx512``, ``avx2``, ``sse2``, ``neon`` or
          ``generic``); ``hnswlib``, the compile-time level of the ``l2`` and
          ``ip`` distances (``avx512``, ``avx``, ``sse`` or ``none``); and the
          compile-time ``macros``.
        - ``hdf5``: ``compile_version``, ``runtime_version``,
          ``resolved_library`` (image providing ``H5get_libversion``),
          ``loaded_libraries`` (core libhdf5 copies in the process).
        - ``layout_engines``: the ``layout_network`` engines compiled in
          (``"uwot"`` unless built with ``LIBACTIONET_WITH_UWOT=OFF``).
        - ``cuda``: ``False``.
        - ``python``: ``version``, ``implementation``, ``platform``,
          ``executable``, versions of numpy, scipy, h5py and anndata, and
          ``h5py_hdf5_version``.

        Loaded-library lists hold real paths. h5py is imported first, so
        its libhdf5 is listed when it differs from the extension's.
    """
    python = _python_info()
    from . import _core

    info = _core.build_info()
    info["python"] = python
    if print_:
        print(format_build_info(info))
    return info


def format_build_info(info: Mapping[str, Any]) -> str:
    """Format a :func:`build_info` dict as a sectioned text report."""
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
