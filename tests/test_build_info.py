"""actionet.build_info() and the loaded-library helpers in _core."""

import os
import platform
import re

import pytest

import actionet
from actionet import _core

REQUIRED_KEYS = {
    "git": {"actionet_python", "libactionet"},
    "compiler": {"id", "version", "build_type", "cxx_flags", "march", "lto_core", "lto_library"},
    "blas": {
        "vendor",
        "libraries",
        "lapack_libraries",
        "cblas_include_dir",
        "mkl_headers",
        "accelerate",
        "mkl_rt",
        "mkl_threading_layer",
    },
    "openmp": {"runtime", "library", "version", "max_threads", "loaded_runtimes"},
    "armadillo": {"version", "arma_64bit_word", "openmp_threads", "no_debug", "use_openmp"},
    "simd": {"hnswlib", "jsd", "macros"},
    "hdf5": {"compile_version", "runtime_version", "loaded_libraries"},
}


@pytest.fixture(scope="module")
def info():
    return _core.build_info()


def test_required_keys(info):
    assert isinstance(info["version"], str)
    assert "cuda" in info
    for section, keys in REQUIRED_KEYS.items():
        assert keys <= set(info[section]), f"{section} is missing {keys - set(info[section])}"


def test_openmp(info):
    openmp = info["openmp"]
    assert openmp["runtime"] in {"GNU", "INTEL", "LLVM"}
    assert openmp["max_threads"] >= 1
    assert openmp["version"] >= 200805


def test_armadillo(info):
    armadillo = info["armadillo"]
    assert armadillo["openmp_threads"] == 256
    assert armadillo["arma_64bit_word"] is True
    assert armadillo["use_openmp"] is True


def test_simd_levels(info):
    assert info["simd"]["jsd"] in {"avx512", "avx2", "sse2", "neon", "generic"}
    assert info["simd"]["hnswlib"] in {"avx512", "avx", "sse", "none"}


def test_cuda_disabled(info):
    assert info["cuda"] is False


def test_mkl_layer_status_matches_link(info):
    blas = info["blas"]
    if not blas["mkl_rt"]:
        assert blas["mkl_threading_layer"] is None
        return
    statuses = {"applied", "not_applied", "skipped_env", "symbol_missing"}
    assert blas["mkl_threading_layer"]["status"] in statuses
    assert blas["mkl_interface_layer"]["status"] in statuses


def test_hdf5_runtime_version(info):
    version = _core.hdf5_version()
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert info["hdf5"]["runtime_version"] == version


def test_loaded_hdf5_libraries(info):
    libraries = _core.loaded_hdf5_libraries()
    assert isinstance(libraries, list) and libraries
    assert len(libraries) == len(set(libraries))
    assert all(os.path.exists(path) for path in libraries)
    assert info["hdf5"]["resolved_library"] in libraries
    assert not any(os.path.basename(path).startswith("libhdf5_hl") for path in libraries)


def test_loaded_openmp_runtimes(info):
    runtimes = _core.loaded_openmp_runtimes()
    assert isinstance(runtimes, list) and runtimes
    assert len(runtimes) == len(set(runtimes))
    assert all(os.path.exists(path) for path in runtimes)
    assert info["openmp"]["resolved_library"] in runtimes


def test_build_info_print(capsys):
    result = actionet.build_info(print_=True)
    out = capsys.readouterr().out
    assert "OpenMP" in out
    assert "HDF5" in out
    assert "SIMD" in out
    assert "jsd" in out
    assert isinstance(result, dict)
    assert result["python"]["version"] == platform.python_version()
    assert "build_info" in actionet.__all__
