// Build and runtime diagnostics for actionet._core: build_info(), the HDF5 and
// OpenMP libraries loaded in the process, and MKL threading/interface layer
// selection at import.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1 // dladdr, RTLD_DEFAULT (glibc)
#endif

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "libactionet_config.hpp"
#include "network/build_network_core.hpp"
#include "wp_build_info_config.h"

#include <omp.h>
#if !defined(LIBACTIONET_NO_HDF5)
#include <H5public.h>
#include "io/h5_guard.hpp"
#endif

#include <dlfcn.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <link.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

#if defined(ACTIONET_OPENMP_RUNTIME_GNU)
#define ACTIONET_OPENMP_RUNTIME_NAME "GNU"
#elif defined(ACTIONET_OPENMP_RUNTIME_INTEL)
#define ACTIONET_OPENMP_RUNTIME_NAME "INTEL"
#elif defined(ACTIONET_OPENMP_RUNTIME_LLVM)
#define ACTIONET_OPENMP_RUNTIME_NAME "LLVM"
#else
#define ACTIONET_OPENMP_RUNTIME_NAME "unknown"
#endif

namespace {

// ---------------------------------------------------------------------------
// Loaded images
// ---------------------------------------------------------------------------

std::string resolve_path(const char* name) {
    if (name == nullptr || name[0] == '\0') {
        return {};
    }
    char* resolved = ::realpath(name, nullptr);
    if (resolved == nullptr) {
        return name;
    }
    std::string path(resolved);
    std::free(resolved);
    return path;
}

#if defined(__linux__)
int collect_image_name(struct dl_phdr_info* info, size_t, void* data) {
    if (info->dlpi_name != nullptr && info->dlpi_name[0] != '\0') {
        static_cast<std::vector<std::string>*>(data)->emplace_back(info->dlpi_name);
    }
    return 0;
}
#endif

/// Real paths of every image loaded in the process, deduplicated, load order.
std::vector<std::string> loaded_images() {
    std::vector<std::string> names;
#if defined(__APPLE__)
    const uint32_t count = _dyld_image_count();
    for (uint32_t i = 0; i < count; ++i) {
        if (const char* name = _dyld_get_image_name(i)) {
            names.emplace_back(name);
        }
    }
#elif defined(__linux__)
    dl_iterate_phdr(collect_image_name, &names);
#endif
    std::vector<std::string> paths;
    std::set<std::string> seen;
    for (const auto& name : names) {
        std::string path = resolve_path(name.c_str());
        if (!path.empty() && seen.insert(path).second) {
            paths.push_back(std::move(path));
        }
    }
    return paths;
}

std::string basename_of(const std::string& path) {
    const auto slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

bool has_prefix(const std::string& s, const char* prefix) {
    return s.compare(0, std::strlen(prefix), prefix) == 0;
}

/// Core HDF5 C library: libhdf5.so.310, libhdf5.320.dylib, libhdf5-<hash>.so.*
/// (auditwheel), libhdf5_serial.so.103 / libhdf5_openmpi.so.103 (Debian). Not
/// the high-level, C++, Fortran or tools libraries (libhdf5_hl,
/// libhdf5_serial_hl, libhdf5_cpp, ...), which h5py and others also load.
bool is_core_hdf5_library(const std::string& base) {
    static const std::string prefix = "libhdf5";
    if (!has_prefix(base, prefix.c_str()) || base.size() == prefix.size()) {
        return false;
    }
    const char next = base[prefix.size()];
    if (next == '.' || next == '-') {
        return true;
    }
    if (next != '_') {
        return false;
    }
    const auto end = base.find_first_of(".-", prefix.size());
    if (end == std::string::npos || end == prefix.size() + 1) {
        return false;
    }
    const std::string variant = base.substr(prefix.size() + 1, end - prefix.size() - 1);
    static const char* const non_core[] = {"hl", "cpp", "fortran", "f90cstub", "tools", "java"};
    std::size_t start = 0;
    while (true) {
        const auto stop = variant.find('_', start);
        const std::string word = variant.substr(start, stop == std::string::npos ? std::string::npos : stop - start);
        for (const char* bad : non_core) {
            if (word == bad) {
                return false;
            }
        }
        if (stop == std::string::npos) {
            return true;
        }
        start = stop + 1;
    }
}

/// libgomp (including auditwheel's libgomp-<hash>.so.1), libiomp5, libomp
/// (not libomptarget).
bool is_openmp_runtime_library(const std::string& base) {
    for (const char* prefix : {"libgomp", "libiomp5", "libomp"}) {
        const std::size_t n = std::strlen(prefix);
        if (base.size() > n && base.compare(0, n, prefix) == 0 && (base[n] == '.' || base[n] == '-')) {
            return true;
        }
    }
    return false;
}

template <typename Predicate>
std::vector<std::string> loaded_images_matching(Predicate predicate) {
    std::vector<std::string> matches;
    for (auto& path : loaded_images()) {
        if (predicate(basename_of(path))) {
            matches.push_back(std::move(path));
        }
    }
    return matches;
}

/// Real path of the image that defines `address`, or "" if unknown.
std::string image_of(const void* address) {
    Dl_info info;
    if (address != nullptr && dladdr(address, &info) != 0 && info.dli_fname != nullptr) {
        return resolve_path(info.dli_fname);
    }
    return {};
}

// ---------------------------------------------------------------------------
// MKL runtime layers
// ---------------------------------------------------------------------------

struct MklLayerStatus {
    std::string status = "not_applicable";
    std::string requested;      // layer name, "" when not requested
    int returned_code = -1;     // MKL_Set_*_Layer result: the layer in effect
    std::string env;            // user's environment value, if any
};

MklLayerStatus g_mkl_threading;
MklLayerStatus g_mkl_interface;

std::string mkl_threading_name(int code) {
    switch (code) {
        case 0: return "INTEL";
        case 1: return "SEQUENTIAL";
        case 2: return "PGI";
        case 3: return "GNU";
        case 4: return "TBB";
        default: return "unknown(" + std::to_string(code) + ")";
    }
}

std::string mkl_interface_name(int code) {
    if (code < 0) {
        return "unknown(" + std::to_string(code) + ")";
    }
    std::string name = (code & 1) ? "ILP64" : "LP64";
    if (code & 2) {
        name += "+GNU";
    }
    return name;
}

#if defined(ACTIONET_BLAS_MKL_RT)
void select_mkl_layer(MklLayerStatus& status, const char* env_name, const char* symbol, int code,
                      const char* name) {
    const char* env = std::getenv(env_name);
    if (env != nullptr && env[0] != '\0') {
        status.status = "skipped_env";
        status.env = env;
        return;
    }
    status.requested = name;
    using SetLayer = int (*)(int);
    auto set_layer = reinterpret_cast<SetLayer>(dlsym(RTLD_DEFAULT, symbol));
    if (set_layer == nullptr) {
        status.status = "symbol_missing";
        return;
    }
    status.returned_code = set_layer(code);
    // MKL ignores the request once it is initialized (e.g. by an MKL-linked
    // numpy imported earlier) and returns the layer already in effect.
    status.status = status.returned_code == code ? "applied" : "not_applied";
}
#endif

py::object str_or_none(const std::string& value) {
    return value.empty() ? py::object(py::none()) : py::object(py::str(value));
}

/// Status of one MKL layer selection, or None when not linked against mkl_rt.
/// status: applied | not_applied (MKL kept another layer) | skipped_env |
/// symbol_missing.
py::object mkl_layer_dict(const MklLayerStatus& status, std::string (*layer_name)(int)) {
#if defined(ACTIONET_BLAS_MKL_RT)
    const bool called = status.status == "applied" || status.status == "not_applied";
    py::dict d;
    d["status"] = status.status;
    d["requested"] = str_or_none(status.requested);
    d["effective"] = called ? py::object(py::str(layer_name(status.returned_code))) : py::object(py::none());
    d["env"] = str_or_none(status.env);
    return d;
#else
    (void)status;
    (void)layer_name;
    return py::none();
#endif
}

// ---------------------------------------------------------------------------
// build_info
// ---------------------------------------------------------------------------

py::list split_cmake_list(const char* value) {
    py::list items;
    const std::string s(value);
    std::size_t start = 0;
    while (start <= s.size()) {
        const auto stop = s.find(';', start);
        const std::string item = s.substr(start, stop == std::string::npos ? std::string::npos : stop - start);
        if (!item.empty()) {
            items.append(item);
        }
        if (stop == std::string::npos) {
            break;
        }
        start = stop + 1;
    }
    return items;
}

py::dict git_entry(const char* sha, int dirty) {
    py::dict d;
    d["sha"] = sha;
    d["dirty"] = dirty < 0 ? py::object(py::none()) : py::object(py::bool_(dirty != 0));
    return d;
}

#if !defined(LIBACTIONET_NO_HDF5)
// The one HDF5 call the bindings make themselves. It is an API call like any other (it enters
// the library and clears its error stack), so it runs in a guarded section. It can also run
// before actionet.io installs h5py's lock as the outer lock, and h5py reads with the GIL
// released: if h5py is imported, hold its lock for the call. Called with the GIL held.
std::string query_hdf5_runtime_version() {
    py::object h5py_lock = py::none();
    try {
        const py::dict modules = py::module_::import("sys").attr("modules");
        if (modules.contains("h5py._objects")) {
            h5py_lock = modules["h5py._objects"].attr("phil");
        }
    } catch (const py::error_already_set&) {
        h5py_lock = py::none();
    }
    if (!h5py_lock.is_none()) {
        h5py_lock.attr("acquire")();
    }
    unsigned major = 0, minor = 0, release = 0;
    herr_t status = -1;
    {
        const actionet::h5::H5Guard guard;
        status = H5get_libversion(&major, &minor, &release);
    }
    if (!h5py_lock.is_none()) {
        h5py_lock.attr("release")();
    }
    if (status < 0) {
        return {};
    }
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(release);
}
#endif

// Queried once and kept (both variables are read and written with the GIL held): later calls
// make no HDF5 call.
std::string hdf5_runtime_version() {
#if defined(LIBACTIONET_NO_HDF5)
    return {};
#else
    static bool known = false;
    static std::string version;
    if (!known) {
        // The query can release the GIL while it waits for h5py's lock; a second thread then
        // queries too and stores the same value.
        std::string queried = query_hdf5_runtime_version();
        version = std::move(queried);
        known = true;
    }
    return version;
#endif
}

/// Level of hnswlib's l2 and ip kernels, selected at compile time; mirrors the
/// USE_SSE / USE_AVX / USE_AVX512 logic in extern/hnswlib/hnswlib.h.
const char* hnswlib_simd_level() {
#if !defined(NO_MANUAL_VECTORIZATION) && \
    (defined(__SSE__) || _M_IX86_FP > 0 || defined(_M_AMD64) || defined(_M_X64))
#if defined(__AVX__) && defined(__AVX512F__)
    return "avx512";
#elif defined(__AVX__)
    return "avx";
#else
    return "sse";
#endif
#else
    return "none";
#endif
}

py::dict build_info() {
    py::dict info;
    info["version"] = ACTIONET_BUILD_VERSION;

    py::dict git;
    git["actionet_python"] = git_entry(ACTIONET_BUILD_GIT_SHA, ACTIONET_BUILD_GIT_DIRTY);
    git["libactionet"] = git_entry(ACTIONET_BUILD_LIBACTIONET_GIT_SHA, ACTIONET_BUILD_LIBACTIONET_GIT_DIRTY);
    info["git"] = git;

    py::dict compiler;
    compiler["id"] = ACTIONET_BUILD_COMPILER_ID;
    compiler["version"] = ACTIONET_BUILD_COMPILER_VERSION;
    compiler["build_type"] = ACTIONET_BUILD_TYPE;
    compiler["cxx_flags"] = ACTIONET_BUILD_CXX_FLAGS;
    compiler["march"] = ACTIONET_BUILD_MARCH;
    compiler["lto_core"] = static_cast<bool>(ACTIONET_BUILD_LTO_CORE);
    compiler["lto_library"] = static_cast<bool>(ACTIONET_BUILD_LTO_LIBRARY);
    info["compiler"] = compiler;

    py::dict blas;
    blas["vendor"] = ACTIONET_BUILD_BLAS_VENDOR;
    blas["bla_vendor"] = ACTIONET_BUILD_BLA_VENDOR;
    blas["libraries"] = split_cmake_list(ACTIONET_BUILD_BLAS_LIBRARIES);
    blas["lapack_libraries"] = split_cmake_list(ACTIONET_BUILD_LAPACK_LIBRARIES);
    blas["cblas_include_dir"] = str_or_none(ACTIONET_BUILD_CBLAS_INCLUDE_DIR);
#if defined(LIBACTIONET_BLAS_MKL)
    blas["mkl_headers"] = true;
#else
    blas["mkl_headers"] = false;
#endif
#if defined(LIBACTIONET_BLAS_ACCELERATE)
    blas["accelerate"] = true;
#else
    blas["accelerate"] = false;
#endif
#if defined(ACTIONET_BLAS_MKL_RT)
    blas["mkl_rt"] = true;
#else
    blas["mkl_rt"] = false;
#endif
    blas["mkl_threading_layer"] = mkl_layer_dict(g_mkl_threading, mkl_threading_name);
    blas["mkl_interface_layer"] = mkl_layer_dict(g_mkl_interface, mkl_interface_name);
    info["blas"] = blas;

    py::dict openmp;
    openmp["runtime"] = ACTIONET_OPENMP_RUNTIME_NAME;
    openmp["library"] = str_or_none(ACTIONET_BUILD_OPENMP_LIBRARY);
    openmp["version"] = _OPENMP;
    openmp["max_threads"] = omp_get_max_threads();
    openmp["resolved_library"] = str_or_none(image_of(reinterpret_cast<const void*>(&omp_get_max_threads)));
    openmp["loaded_runtimes"] = loaded_images_matching(is_openmp_runtime_library);
    info["openmp"] = openmp;

    py::dict armadillo;
    armadillo["version"] = std::to_string(ARMA_VERSION_MAJOR) + "." + std::to_string(ARMA_VERSION_MINOR) + "." +
                           std::to_string(ARMA_VERSION_PATCH);
    armadillo["arma_64bit_word"] = sizeof(arma::uword) == 8;
    armadillo["openmp_threads"] = static_cast<int>(ARMA_OPENMP_THREADS);
#if defined(ARMA_NO_DEBUG)
    armadillo["no_debug"] = true;
#else
    armadillo["no_debug"] = false;
#endif
#if defined(ARMA_USE_OPENMP)
    armadillo["use_openmp"] = true;
#else
    armadillo["use_openmp"] = false;
#endif
#if defined(ARMA_BLAS_LONG_LONG)
    armadillo["blas_long_long"] = true;
#else
    armadillo["blas_long_long"] = false;
#endif
    info["armadillo"] = armadillo;

    py::dict macros;
#if defined(__AVX512F__)
    macros["__AVX512F__"] = true;
#else
    macros["__AVX512F__"] = false;
#endif
#if defined(__AVX2__)
    macros["__AVX2__"] = true;
#else
    macros["__AVX2__"] = false;
#endif
#if defined(__AVX__)
    macros["__AVX__"] = true;
#else
    macros["__AVX__"] = false;
#endif
#if defined(__SSE2__)
    macros["__SSE2__"] = true;
#else
    macros["__SSE2__"] = false;
#endif
#if defined(__ARM_NEON)
    macros["__ARM_NEON"] = true;
#else
    macros["__ARM_NEON"] = false;
#endif
    py::dict simd;
    simd["hnswlib"] = hnswlib_simd_level();
    simd["jsd"] = actionet::jsdSimdLevel();
    simd["macros"] = macros;
    info["simd"] = simd;

    py::dict hdf5;
#if defined(LIBACTIONET_NO_HDF5)
    hdf5["compile_version"] = py::none();
    hdf5["runtime_version"] = py::none();
    hdf5["resolved_library"] = py::none();
#else
    hdf5["compile_version"] = std::to_string(H5_VERS_MAJOR) + "." + std::to_string(H5_VERS_MINOR) + "." +
                              std::to_string(H5_VERS_RELEASE);
    hdf5["runtime_version"] = str_or_none(hdf5_runtime_version());
    hdf5["resolved_library"] = str_or_none(image_of(reinterpret_cast<const void*>(&H5get_libversion)));
#endif
    hdf5["loaded_libraries"] = loaded_images_matching(is_core_hdf5_library);
    info["hdf5"] = hdf5;

    // Network layout engines compiled into this extension (layout_network(engine=...)).
    py::list layout_engines;
#if !defined(LIBACTIONET_NO_UWOT)
    layout_engines.append("uwot");
#endif
    layout_engines.append("actionet");
    info["layout_engines"] = layout_engines;

    info["cuda"] = false;
    return info;
}

} // namespace

/// Select MKL's threading layer (matching the OpenMP runtime) and the LP64
/// interface before the first MKL call, unless MKL_THREADING_LAYER /
/// MKL_INTERFACE_LAYER are set. No-op unless linked against mkl_rt. Must not
/// throw: it runs first in module init.
void configure_mkl_layers() noexcept {
#if defined(ACTIONET_BLAS_MKL_RT)
    try {
        // Layer codes from MKL's mkl_service.h, declared here so builds
        // against headerless oneAPI installs still select the layers.
        constexpr int mkl_interface_lp64 = 0;
#if defined(ACTIONET_OPENMP_RUNTIME_GNU)
        constexpr int threading = 3; // MKL_THREADING_GNU
        const char* threading_name = "GNU";
#else
        // libomp implements the Intel (KMP) OpenMP ABI.
        constexpr int threading = 0; // MKL_THREADING_INTEL
        const char* threading_name = "INTEL";
#endif
        select_mkl_layer(g_mkl_interface, "MKL_INTERFACE_LAYER", "MKL_Set_Interface_Layer", mkl_interface_lp64,
                         "LP64");
        select_mkl_layer(g_mkl_threading, "MKL_THREADING_LAYER", "MKL_Set_Threading_Layer", threading,
                         threading_name);
    } catch (...) {
    }
#endif
}

void init_build_info(py::module_& m) {
    m.def("build_info", &build_info,
          "Build configuration (compiler, BLAS, OpenMP, Armadillo, SIMD, HDF5) and the runtime libraries "
          "loaded in this process, as a nested dict. See actionet.build_info().");
    m.def("hdf5_version", []() -> py::object { return str_or_none(hdf5_runtime_version()); },
          "Version (major.minor.release) of the HDF5 library _core calls (H5get_libversion).");
    m.def("loaded_hdf5_libraries", []() { return loaded_images_matching(is_core_hdf5_library); },
          "Real paths of the core HDF5 C libraries loaded in this process (deduplicated; excludes "
          "libhdf5_hl and other non-core HDF5 libraries).");
    m.def("loaded_openmp_runtimes", []() { return loaded_images_matching(is_openmp_runtime_library); },
          "Real paths of the OpenMP runtimes (libgomp, libiomp5, libomp) loaded in this process "
          "(deduplicated).");
}
