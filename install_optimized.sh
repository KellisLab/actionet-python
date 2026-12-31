#!/usr/bin/env bash
set -euo pipefail

# Build and install actionet from source with optional CPU-specific tuning.
#
# Usage:
#   ./install_optimized.sh [--native] [--fp-contract-fast] [--library-lto] [pip args...]
#
# Without options this is a portable -O3 build. All other arguments (e.g.
# --verbose/-v) are forwarded to `python -m pip install .`; with -e/--editable
# the install is editable (`pip install -e .`).
#
# Options:
#   --native            Tune for this machine's CPU: -march=native -mtune=native
#                       on x86_64, -mcpu=native on arm64/aarch64. Same as
#                       ACTIONET_NATIVE=1. The binary is machine-specific: one
#                       built on a newer node can crash with SIGILL (illegal
#                       instruction) on older nodes that share the filesystem.
#                       On x86_64 it also adds -ffp-contract=off, so that the
#                       compiled loops round as in a portable build. (The l2 and ip
#                       distances of build_network differ anyway: hnswlib picks other
#                       SIMD kernels.)
#   --fp-contract-fast  Add -ffp-contract=fast. Results then differ between builds.
#   --library-lto       Also apply link-time optimization (LTO) to the static
#                       libactionet library (-DACTIONET_ENABLE_LIBRARY_LTO=ON).
#                       LTO of the _core extension is on by default in CMake
#                       (ACTIONET_ENABLE_LTO).
#   --native-macos      Deprecated alias of --native, as is ACTIONET_MACOS_NATIVE=1.
#
# Environment:
#   ACTIONET_OPENMP_RUNTIME  AUTO (default), GNU, INTEL or LLVM. OpenMP is required.
#   CXXFLAGS                 Kept; the flags above are appended after it.
#   CMAKE_ARGS               Kept; this script's CMake arguments are appended after
#                            it. A CMAKE_CXX_FLAGS value in it is merged as well.

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"

is_on() {
    case "${1:-}" in
        1 | ON | on | TRUE | true | YES | yes) return 0 ;;
        *) return 1 ;;
    esac
}

native=0
fp_contract_fast=0
library_lto=0
target=(.)
if is_on "${ACTIONET_NATIVE:-}"; then
    native=1
fi
if is_on "${ACTIONET_MACOS_NATIVE:-}"; then
    echo "[WARN] ACTIONET_MACOS_NATIVE is deprecated; use ACTIONET_NATIVE=1 or --native."
    native=1
fi

pip_args=()
for arg in "$@"; do
    case "$arg" in
        --native) native=1 ;;
        --native-macos)
            echo "[WARN] --native-macos is deprecated; use --native."
            native=1
            ;;
        --fp-contract-fast) fp_contract_fast=1 ;;
        --library-lto) library_lto=1 ;;
        -e | --editable) target=(-e .) ;;
        *) pip_args+=("$arg") ;;
    esac
done

runtime="$(printf '%s' "${ACTIONET_OPENMP_RUNTIME:-AUTO}" | tr '[:lower:]' '[:upper:]')"
case "$runtime" in
    AUTO | GNU | INTEL | LLVM) ;;
    *)
        echo "[ERROR] ACTIONET_OPENMP_RUNTIME must be AUTO, GNU, INTEL or LLVM (got '${ACTIONET_OPENMP_RUNTIME}')." >&2
        exit 1
        ;;
esac

cxx_flags="${CXXFLAGS:-}"
if [[ "${CMAKE_ARGS:-}" == *CMAKE_CXX_FLAGS* ]]; then
    # The -DCMAKE_CXX_FLAGS appended below wins, so it must carry the user's value too.
    cmake_words="$(xargs -n 1 printf '%s\n' <<<"$CMAKE_ARGS")"
    while IFS= read -r word; do
        case "$word" in
            -DCMAKE_CXX_FLAGS=* | -DCMAKE_CXX_FLAGS:*=*) cxx_flags="${cxx_flags:+$cxx_flags }${word#*=}" ;;
        esac
    done <<<"$cmake_words"
fi

cxx_flags="${cxx_flags:+$cxx_flags }-O3"
if [[ "$native" == 1 ]]; then
    arch="$(uname -m)"
    case "$arch" in
        x86_64 | amd64)
            # A CPU flag that brings FMA lets GCC (by default) and Clang fuse a*b+c into one
            # rounding, in some loops and not in others. Portable x86_64 builds have no FMA.
            # An -ffp-contract that is already in the flags is kept.
            if [[ "$fp_contract_fast" == 0 && "$cxx_flags" != *-ffp-contract=* ]]; then
                cxx_flags+=" -ffp-contract=off"
            fi
            cxx_flags+=" -march=native -mtune=native"
            ;;
        # Apple clang rejects -march=native on arm64. Portable arm64 builds have FMA and
        # fuse as well, so nothing is turned off here.
        arm64 | aarch64) cxx_flags+=" -mcpu=native" ;;
        *) echo "[WARN] No native tuning flags known for $arch; building without them." ;;
    esac
fi
if [[ "$fp_contract_fast" == 1 ]]; then
    cxx_flags+=" -ffp-contract=fast"
fi

cmake_args="-DCMAKE_CXX_FLAGS='${cxx_flags}'"

# pip reuses build/<wheel tag>, whose CMake cache keeps values from earlier builds,
# so script-owned settings are always passed unless CMAKE_ARGS already sets them.
add_default_define() {
    if [[ "${CMAKE_ARGS:-}" != *"$1"* ]]; then
        cmake_args+=" -D$1=$2"
    fi
}

if [[ -n "${ACTIONET_OPENMP_RUNTIME:-}" ]]; then
    cmake_args+=" -DLIBACTIONET_OPENMP_RUNTIME=${runtime}"
else
    add_default_define LIBACTIONET_OPENMP_RUNTIME AUTO
fi

if [[ "$library_lto" == 1 ]]; then
    cmake_args+=" -DACTIONET_ENABLE_LIBRARY_LTO=ON"
else
    add_default_define ACTIONET_ENABLE_LIBRARY_LTO OFF
fi

export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }${cmake_args}"

if [[ "$native" == 1 ]]; then
    echo "[WARN] Native build: it can crash with SIGILL on CPUs older than this one."
fi
echo "[INFO] C++ flags: ${cxx_flags}"
echo "[INFO] CMAKE_ARGS=${CMAKE_ARGS}"
echo "[INFO] Running: python -m pip install ${target[*]}${pip_args[*]:+ ${pip_args[*]}}"
python -m pip install "${target[@]}" ${pip_args[@]+"${pip_args[@]}"}
