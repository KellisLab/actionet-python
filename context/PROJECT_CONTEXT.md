# Project Context

## Overview

This work aims to develop a multi-language computational biology data analysis toolkit:

### ACTIONet software toolchain

- C++ core library: `KellisLab/libactionet`
- R front-end: `KellisLab/actionet-r` (Rcpp)
- Python front-end: `KellisLab/actionet-python` (pybind11)

## Dependency Graph

- `libactionet` is a core dependency for both `actionet-r` and `actionet-python`
- Both front-end packages are typically used for interactive and iterative data processing and analysis
- `actionet-python` is often used in non-permissive and headless HPC environments (e.g. conda, SGE, slurm) for data processing pipelines

## Current Status

- All branches are usable but still in active development.
- Backed H5AD numeric matrix I/O is implemented as a native, version-checked
  `libactionet` data plane. AnnData remains the Python container and metadata
  codec; Python owns crash-safe rewrite transactions and handle refresh.
- Remaining work:
  - libactionet: Optimize and add critical features. Add GPU support.
  - actionet-python: Optimize and port remaining core R functions.
  - actionet-r: Modernize and consolidate codebase. Improve build system. Fix bugs
  - all: Document

## Build/Binding Stack

- C++: CMake (≥ 3.19, C++17)
- R bindings: Rcpp
- Python bindings: pybind11
- Runtime dependencies: BLAS/LAPACK, HDF5 (C library), OpenMP
- No containerization
- `actionet.build_info(print_=True)` reports the build and runtime configuration (compiler, BLAS, OpenMP, HDF5, loaded libraries); ask for it in bug reports

## Architecture

- `libactionet` modules (`action/`, `annotation/`, `decomposition/`, `io/`, `network/`, `tools/`, `visualization/`) sit on two shared layers:
  - `include/core/`: `ExecutionPolicy` (threads, backend, determinism, seed, memory budget, cancellation), exception-safe and cancellable OpenMP loops (`parallel_for_safe`, `ParallelGuard`), and non-owning `DenseView` / `SparseView` buffers with their Armadillo adapters. The policy and view headers have no Armadillo dependency.
  - `include/kernels/`: deterministic parallel sparse-dense products and reductions over `SparseView`, the CPU product backend behind `SparseMatrixOperator` (in memory) and `BackedSparseMatrixOperator` (blocks of an `.h5ad` file).
- Python bindings (`src/actionet/bindings/`) marshal through `wp_utils.h`: views of numpy/scipy buffers held for the call, one-pass conversions when a copy is needed, the GIL released around compute (`interruptible()` adds Ctrl-C), and named result converters in `wp_to_dict.hpp`. Aliases go only into const-taking core functions.
- Decisions: `context/DECISIONS.md` ("Parallel execution and the Python/C++ boundary").

## Key Principles (for humans + agents)

- Changes must preserve correctness and (where applicable) parity between R and Python front-ends.
- R front-end is more feature complete. Python version is higher performance. Python version will eventually succeed R entirely.
- Prefer spec/contract-driven interfaces across repos (I/O schemas, parameter names, output formats).
- Assume all repos are present and readable on local machine.
