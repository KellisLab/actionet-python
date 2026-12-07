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
    src/actionet/bindings/wp_abi_checks.cpp
)

# Create pybind11 extension module
pybind11_add_module(_core MODULE ${WRAPPER_SOURCES})

# Set target properties
set_target_properties(_core PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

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
# Installation
# ==============================================================================

install(TARGETS _core
    LIBRARY DESTINATION actionet
    COMPONENT python_module
)
