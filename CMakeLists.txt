cmake_minimum_required(VERSION 3.19)
project(actionet_python VERSION 0.1.0 LANGUAGES CXX)

# ==============================================================================
# Build Configuration
# ==============================================================================

# C++ standard (must match libactionet)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Export compile commands for IDE integration
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(CheckCXXCompilerFlag)
include(CheckIPOSupported)
include(CheckLinkerFlag)

option(ACTIONET_ENABLE_LTO "Link-time optimization for the _core extension (Release builds)" ON)
option(ACTIONET_ENABLE_LIBRARY_LTO "Also apply LTO to the libactionet static library" OFF)
option(ACTIONET_RPATH_LINK_DIRS
       "Embed RPATH entries for linked libraries outside system directories (source builds)" ON)

# libactionet can drop HDF5 for other front-ends, but backed H5AD I/O is part
# of the Python API.
if(DEFINED LIBACTIONET_ENABLE_HDF5 AND NOT LIBACTIONET_ENABLE_HDF5)
    message(FATAL_ERROR
        "LIBACTIONET_ENABLE_HDF5=OFF is not supported for the Python extension: backed H5AD I/O "
        "is part of the actionet Python API and requires the HDF5 C library (>= 1.10.7, not 1.12.0).\n"
        "Remove -DLIBACTIONET_ENABLE_HDF5=OFF, or build libactionet alone "
        "(cmake -S src/libactionet -DLIBACTIONET_ENABLE_HDF5=OFF).")
endif()

# pybind11_add_module adds its own LTO flags unless this variable is defined.
# LTO is set per target from the ACTIONET_ENABLE_*LTO options below instead.
if(DEFINED CACHE{CMAKE_INTERPROCEDURAL_OPTIMIZATION})
    message(WARNING "CMAKE_INTERPROCEDURAL_OPTIMIZATION is ignored; "
                    "use ACTIONET_ENABLE_LTO and ACTIONET_ENABLE_LIBRARY_LTO.")
endif()
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)

# ==============================================================================
# Platform-Specific Configuration
# ==============================================================================

if(APPLE)
    # macOS: Support macOS >= 11.0 for both x86_64 and arm64
    set(CMAKE_MACOSX_RPATH ON)
    set(CMAKE_INSTALL_RPATH "@loader_path")
    set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
    
    if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
        set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS version")
    endif()

    # Architecture is typically set by scikit-build-core
    if(NOT CMAKE_OSX_ARCHITECTURES)
        execute_process(
            COMMAND uname -m
            OUTPUT_VARIABLE NATIVE_ARCH
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        set(CMAKE_OSX_ARCHITECTURES ${NATIVE_ARCH} CACHE STRING "macOS architectures")
    endif()

    message(STATUS "Building for macOS ${CMAKE_OSX_DEPLOYMENT_TARGET}, arch: ${CMAKE_OSX_ARCHITECTURES}")

elseif(UNIX AND NOT APPLE)
    # Linux: manylinux2014 compatibility (glibc 2.17+)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)

    # GCC emits function-local statics of inline functions as STB_GNU_UNIQUE,
    # which binds them across modules and prevents unloading. Clang lacks the flag.
    # Added before add_subdirectory so it covers both _core and libactionet.
    check_cxx_compiler_flag(-fno-gnu-unique ACTIONET_CXX_HAS_FNO_GNU_UNIQUE)
    if(ACTIONET_CXX_HAS_FNO_GNU_UNIQUE)
        add_compile_options(-fno-gnu-unique)
    endif()

    message(STATUS "Building for Linux (manylinux2014 compatible)")
endif()

# ==============================================================================
# Dependencies
# ==============================================================================

# Python and pybind11
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# Validate libactionet submodule
set(LIBACTIONET_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/libactionet")
if(NOT EXISTS "${LIBACTIONET_DIR}/include/libactionet.hpp")
    message(FATAL_ERROR
        "libactionet submodule not initialized. Run:\n"
        "  git submodule update --init --recursive"
    )
endif()

# Build libactionet static library
# This configures BLAS, LAPACK, OpenMP, and Armadillo
add_subdirectory("${LIBACTIONET_DIR}")

# ==============================================================================
# Python Extension Module
# ==============================================================================

# Define Python wrapper sources
set(WRAPPER_SOURCES
    src/actionet/bindings/_core.cpp
    src/actionet/bindings/wp_utils.cpp
    src/actionet/bindings/wp_action.cpp
    src/actionet/bindings/wp_network.cpp
    src/actionet/bindings/wp_annotation.cpp
    src/actionet/bindings/wp_decomposition.cpp
    src/actionet/bindings/wp_io.cpp
    src/actionet/bindings/wp_tools.cpp
    src/actionet/bindings/wp_visualization.cpp
    src/actionet/bindings/wp_layout_umap.cpp
    src/actionet/bindings/wp_abi_checks.cpp
    src/actionet/bindings/wp_build_info.cpp
    src/actionet/bindings/wp_debug.cpp
)
# The uwot layout (engine="uwot") is bound only when libactionet builds it; see
# LIBACTIONET_WITH_UWOT in src/libactionet/CMakeLists.txt.
if(LIBACTIONET_WITH_UWOT)
    list(APPEND WRAPPER_SOURCES src/actionet/bindings/wp_layout_uwot.cpp)
endif()

# Create pybind11 extension module
pybind11_add_module(_core MODULE ${WRAPPER_SOURCES})

# Set target properties
set_target_properties(_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

# Appends absolute directories after $ORIGIN / @loader_path: turn off for
# redistributable wheels (auditwheel/delocate vendor the libraries instead).
if(ACTIONET_RPATH_LINK_DIRS)
    set_target_properties(_core PROPERTIES INSTALL_RPATH_USE_LINK_PATH ON)

    # GCC and Clang report LIBRARY_PATH entries (oneAPI setvars.sh, environment
    # modules) as implicit link directories, which the link-path RPATH skips
    # although the loader does not search them. CMake reads this variable from
    # _core's directory at generate time; the platform and multiarch system
    # directories stay implicit through CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES.
    if(DEFINED ENV{LIBRARY_PATH})
        string(REPLACE ":" ";" _actionet_library_path "$ENV{LIBRARY_PATH}")
        set(_actionet_library_path_dirs "")
        foreach(_dir IN LISTS _actionet_library_path)
            if(_dir)
                get_filename_component(_dir "${_dir}" ABSOLUTE)
                if(_dir IN_LIST CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
                    list(APPEND _actionet_library_path_dirs "${_dir}")
                endif()
            endif()
        endforeach()
        if(_actionet_library_path_dirs)
            list(REMOVE_ITEM CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES ${_actionet_library_path_dirs})
            message(STATUS "RPATH: LIBRARY_PATH directories eligible for _core: ${_actionet_library_path_dirs}")
        endif()
    endif()
endif()
message(STATUS "RPATH link directories on _core: ${ACTIONET_RPATH_LINK_DIRS}")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Keep symbols from static archives (libactionet, vendored code) out of
    # the extension's dynamic symbol table.
    check_linker_flag(CXX "-Wl,--exclude-libs,ALL" ACTIONET_LINKER_HAS_EXCLUDE_LIBS)
    if(ACTIONET_LINKER_HAS_EXCLUDE_LIBS)
        target_link_options(_core PRIVATE "-Wl,--exclude-libs,ALL")
    endif()
endif()

# Link against libactionet
# This provides access to all libactionet functions and transitively links
# BLAS, LAPACK, and OpenMP (required), plus the include directories, OpenMP
# flags and Armadillo configuration every binding TU must share.
target_link_libraries(_core PRIVATE actionet)

# dlsym/dladdr (MKL layer selection, build_info); libdl on glibc < 2.34.
target_link_libraries(_core PRIVATE ${CMAKE_DL_LIBS})

# ==============================================================================
# Link-Time Optimization
# ==============================================================================

set(ACTIONET_CORE_LTO OFF)
set(ACTIONET_LIBRARY_LTO OFF)
if(ACTIONET_ENABLE_LTO AND CMAKE_BUILD_TYPE STREQUAL "Release")
    check_ipo_supported(RESULT _actionet_ipo_supported OUTPUT _actionet_ipo_output LANGUAGES CXX)
    if(_actionet_ipo_supported)
        set(ACTIONET_CORE_LTO ON)
        if(ACTIONET_ENABLE_LIBRARY_LTO)
            set(ACTIONET_LIBRARY_LTO ON)
        endif()
    else()
        message(STATUS "LTO requested but not supported: ${_actionet_ipo_output}")
    endif()
elseif(ACTIONET_ENABLE_LIBRARY_LTO AND NOT ACTIONET_ENABLE_LTO)
    message(WARNING "ACTIONET_ENABLE_LIBRARY_LTO requires ACTIONET_ENABLE_LTO; library LTO disabled.")
endif()

set_target_properties(_core PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${ACTIONET_CORE_LTO})
set_target_properties(actionet PROPERTIES INTERPROCEDURAL_OPTIMIZATION ${ACTIONET_LIBRARY_LTO})
message(STATUS "LTO: _core=${ACTIONET_CORE_LTO}, libactionet=${ACTIONET_LIBRARY_LTO} "
               "(build type: ${CMAKE_BUILD_TYPE})")

# ==============================================================================
# Build Information (_core.build_info)
# ==============================================================================

find_package(Git QUIET)

# Short HEAD SHA and dirty flag (tracked changes) of the repository rooted at
# source_dir; "unknown" / -1 without git or outside a checkout.
function(actionet_git_state out_sha out_dirty source_dir)
    set(_sha "unknown")
    set(_dirty -1)
    if(GIT_EXECUTABLE)
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel
                        WORKING_DIRECTORY "${source_dir}"
                        OUTPUT_VARIABLE _toplevel RESULT_VARIABLE _rc
                        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        file(REAL_PATH "${source_dir}" _source_real)
        if(_rc EQUAL 0 AND _toplevel)
            file(REAL_PATH "${_toplevel}" _toplevel)
        endif()
        # A source tree without its own .git (e.g. an unpacked sdist) must not
        # report the SHA of an enclosing repository.
        if(_rc EQUAL 0 AND _toplevel STREQUAL _source_real)
            execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD
                            WORKING_DIRECTORY "${source_dir}"
                            OUTPUT_VARIABLE _head RESULT_VARIABLE _rc
                            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(_rc EQUAL 0 AND _head)
                set(_sha "${_head}")
                execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no
                                WORKING_DIRECTORY "${source_dir}"
                                OUTPUT_VARIABLE _status RESULT_VARIABLE _rc
                                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
                if(_rc EQUAL 0)
                    if(_status STREQUAL "")
                        set(_dirty 0)
                    else()
                        set(_dirty 1)
                    endif()
                endif()
            endif()
        endif()
    endif()
    set(${out_sha} "${_sha}" PARENT_SCOPE)
    set(${out_dirty} "${_dirty}" PARENT_SCOPE)
endfunction()

# Escape a value for a C string literal.
function(actionet_c_string out value)
    string(REPLACE "\\" "\\\\" value "${value}")
    string(REPLACE "\"" "\\\"" value "${value}")
    string(REPLACE "\n" "\\n" value "${value}")
    set(${out} "${value}" PARENT_SCOPE)
endfunction()

# String-valued LIBACTIONET_INFO_* property of the actionet target, C-escaped.
function(actionet_info_property out property)
    get_target_property(_value actionet LIBACTIONET_INFO_${property})
    if(NOT _value AND NOT _value STREQUAL "0")
        set(_value "")
    endif()
    actionet_c_string(_value "${_value}")
    set(${out} "${_value}" PARENT_SCOPE)
endfunction()

if(DEFINED SKBUILD_PROJECT_VERSION)
    set(ACTIONET_BI_VERSION "${SKBUILD_PROJECT_VERSION}")
else()
    set(ACTIONET_BI_VERSION "${actionet_python_VERSION}")
endif()

actionet_git_state(ACTIONET_BI_GIT_SHA ACTIONET_BI_GIT_DIRTY "${CMAKE_CURRENT_SOURCE_DIR}")
actionet_git_state(ACTIONET_BI_LIBACTIONET_GIT_SHA ACTIONET_BI_LIBACTIONET_GIT_DIRTY "${LIBACTIONET_DIR}")

set(ACTIONET_BI_COMPILER_ID "${CMAKE_CXX_COMPILER_ID}")
set(ACTIONET_BI_COMPILER_VERSION "${CMAKE_CXX_COMPILER_VERSION}")
set(ACTIONET_BI_BUILD_TYPE "${CMAKE_BUILD_TYPE}")

string(TOUPPER "${CMAKE_BUILD_TYPE}" _actionet_build_type_upper)
set(_actionet_cxx_flags "${CMAKE_CXX_FLAGS}")
if(_actionet_build_type_upper)
    string(APPEND _actionet_cxx_flags " ${CMAKE_CXX_FLAGS_${_actionet_build_type_upper}}")
endif()
string(STRIP "${_actionet_cxx_flags}" _actionet_cxx_flags)

# Last -march= wins; -mcpu= (arm64, install_optimized.sh --native) otherwise.
set(_actionet_march "")
set(_actionet_mcpu "")
separate_arguments(_actionet_cxx_flag_list NATIVE_COMMAND "${_actionet_cxx_flags}")
foreach(_flag IN LISTS _actionet_cxx_flag_list)
    if(_flag MATCHES "^-march=(.+)$")
        set(_actionet_march "${CMAKE_MATCH_1}")
    elseif(_flag MATCHES "^-mcpu=(.+)$")
        set(_actionet_mcpu "${CMAKE_MATCH_1}")
    endif()
endforeach()
if(_actionet_march)
    set(ACTIONET_BI_MARCH "${_actionet_march}")
elseif(_actionet_mcpu)
    set(ACTIONET_BI_MARCH "${_actionet_mcpu}")
else()
    set(ACTIONET_BI_MARCH "default")
endif()

actionet_c_string(ACTIONET_BI_CXX_FLAGS "${_actionet_cxx_flags}")
actionet_c_string(ACTIONET_BI_MARCH "${ACTIONET_BI_MARCH}")
actionet_c_string(ACTIONET_BI_COMPILER_VERSION "${ACTIONET_BI_COMPILER_VERSION}")
foreach(_lto CORE LIBRARY)
    if(ACTIONET_${_lto}_LTO)
        set(ACTIONET_BI_LTO_${_lto} 1)
    else()
        set(ACTIONET_BI_LTO_${_lto} 0)
    endif()
endforeach()

actionet_info_property(ACTIONET_BI_BLA_VENDOR BLA_VENDOR)
actionet_info_property(ACTIONET_BI_BLAS_VENDOR BLAS_VENDOR)
actionet_info_property(ACTIONET_BI_BLAS_LIBRARIES BLAS_LIBRARIES)
actionet_info_property(ACTIONET_BI_LAPACK_LIBRARIES LAPACK_LIBRARIES)
actionet_info_property(ACTIONET_BI_CBLAS_INCLUDE_DIR CBLAS_INCLUDE_DIR)
actionet_info_property(ACTIONET_BI_OPENMP_LIBRARY OPENMP_LIBRARY)

set(ACTIONET_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/src/actionet/bindings/wp_build_info_config.h.in"
    "${ACTIONET_GENERATED_INCLUDE_DIR}/wp_build_info_config.h"
    @ONLY
)
target_include_directories(_core PRIVATE "${ACTIONET_GENERATED_INCLUDE_DIR}")

# ==============================================================================
# Installation
# ==============================================================================

install(TARGETS _core
    LIBRARY DESTINATION actionet
    COMPONENT python_module
)
