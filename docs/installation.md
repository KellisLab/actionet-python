# Installation

actionet is built from source. The build compiles the C++ core, `libactionet`, together with the
Python extension, so it needs a C++ compiler and a few system libraries. GPU support is not
available yet: every build runs on the CPU.

!!! warning "Do not `pip install actionet` from PyPI"
    The name `actionet` on PyPI belongs to an earlier, separate Python implementation of ACTIONet
    (version 0.4.1, 2023). Install this package from GitHub, as shown below.

## Requirements

| Requirement | Version |
| --- | --- |
| Python | 3.12 or newer |
| C++ compiler | C++17: GCC or Clang on Linux; Apple Clang (Xcode Command Line Tools) on macOS 11 or newer |
| CMake | 3.19 or newer. pip downloads one if none is found or it is too old. |
| BLAS and LAPACK | Any implementation with 32-bit integers (LP64): OpenBLAS, MKL, Apple Accelerate. 64-bit-integer (ILP64) builds are rejected. |
| HDF5 C library | 1.10.7 or newer, except 1.12.0 |
| OpenMP | Required: the build fails without it. |

pip installs the Python dependencies: NumPy 2 or newer, SciPy, pandas, h5py, igraph and AnnData.
Every AnnData release from 0.12.10 to 0.14 is supported. AnnData 0.14 needs Python 3.13; with
AnnData 0.12, use pandas 2.

With HDF5 1.10.10, 1.12.3, 1.14 or newer, backed files that are not cached in memory are read
faster on Linux (see [the first read of a file](guides/backed_mode.md#the-first-read-of-a-file)).

## System packages

=== "macOS (Homebrew)"

    ```bash
    xcode-select --install
    brew install cmake libomp hdf5
    ```

    BLAS and LAPACK come from Apple Accelerate, which needs no package. Apple Clang has no OpenMP
    runtime of its own, so the build links Homebrew's `libomp`, which it finds by itself.

=== "Debian / Ubuntu"

    ```bash
    sudo apt-get install build-essential git cmake python3-dev python3-venv \
        libopenblas-dev libhdf5-dev
    ```

    GCC brings the GNU OpenMP runtime (`libgomp`), and OpenBLAS provides LAPACK too. Ubuntu 24.04
    and Debian 13 ship Python 3.12 or newer. On older releases, use conda (next tab) or another
    Python 3.12+.

=== "conda-forge (HPC, no root)"

    ```bash
    conda create -n actionet -c conda-forge --override-channels \
        "python>=3.12" compilers cmake ninja hdf5 h5py \
        openblas "libblas=*=*openblas" "liblapack=*=*openblas"
    conda activate actionet
    ```

    On macOS, add `llvm-openmp` to the list. Everything comes from conda-forge, including h5py,
    so h5py and actionet share one HDF5 library ([see below](#use-a-single-libhdf5)). When you
    build, pass the environment as the prefix: `CMAKE_PREFIX_PATH="$CONDA_PREFIX" pip install .`

On a cluster with environment modules (`module load gcc cmake hdf5 openblas`), if the build does
not find a library that a module loaded, set `CMAKE_PREFIX_PATH` to the install prefixes of the
libraries, or `HDF5_ROOT` for HDF5 alone.

## Install from source

```bash
git clone --recurse-submodules https://github.com/KellisLab/actionet-python.git
cd actionet-python
pip install .
```

- The C++ core is a git submodule (`src/libactionet`). If you cloned without
  `--recurse-submodules`, run `git submodule update --init --recursive` before installing.
- `pip install -e .` installs in editable mode. Changes to the Python code take effect at once.
  After a change to the C++ code, or after pulling, run it again.
- `pip install -v .` shows the output of the build, including the BLAS, OpenMP and HDF5
  libraries that it found.
- The build keeps its files in `build/` in the checkout. Its CMake cache keeps the settings of
  earlier builds, so delete `build/` to start over with a clean configuration.

To install without a clone, let pip fetch the repository. pip checks out the submodule itself
(it needs `git`):

```bash
pip install "git+https://github.com/KellisLab/actionet-python.git"
```

This installs the default branch. Append `@<branch or tag>` to the URL to install another one.

### Plotting

The `plot_*` functions need the `plotting` extra (lets-plot, matplotlib, Plotly):

```bash
pip install ".[plotting]"
# or, without a clone:
pip install "actionet[plotting] @ git+https://github.com/KellisLab/actionet-python.git"
```

## Use a single libhdf5

The extension links the HDF5 library that it found at build time. The h5py wheels on PyPI bring
their own copy, so after `pip install h5py` a process usually loads two copies. That works, but
the two copies share neither locks nor compression filters: backed operations and h5py
coordinate only through file locks of the operating system, and a filter that one copy can
decode may be missing in the other. actionet emits `actionet.io.HDF5RuntimeWarning` once, at the
first backed operation, when it finds more than one copy or two different versions. In-memory
analyses do not use the extension's HDF5 and are not affected.

Two setups give a single copy:

- **conda-forge (recommended).** Install `hdf5` and `h5py` from conda-forge and build actionet
  in the same environment, with `CMAKE_PREFIX_PATH="$CONDA_PREFIX"` (see
  [System packages](#system-packages)).
- **pip.** Build h5py from source against the HDF5 that actionet links. `HDF5_DIR` is the
  prefix of that HDF5 (see [h5py's build options](https://docs.h5py.org/en/stable/build.html)).
  With Homebrew:

    ```bash
    HDF5_DIR="$(brew --prefix hdf5)" pip install --no-binary=h5py --force-reinstall --no-deps h5py
    ```

To check, run `actionet.build_info(print_=True)` ([below](#check-the-installation)): the HDF5
section should list one library under `loaded_libraries`, and its `runtime_version` should equal
`h5py_hdf5_version` in the Python section.

## Intel MKL

MKL is optional, and available on x86_64 only. On Linux, builds with MKL and with OpenBLAS
performed within a few percent of each other in our tests.

The build uses MKL when it finds it: when `MKLROOT` is set (for example by
`source /opt/intel/oneapi/setvars.sh`), or when the MKL runtime library `mkl_rt` is in the
conda environment or on the library path. To link `mkl_rt` explicitly:

```bash
conda install -c conda-forge mkl mkl-devel mkl-include   # or: source /opt/intel/oneapi/setvars.sh
pip install . -C cmake.define.BLA_VENDOR=Intel10_64_dyn
```

With `mkl_rt`, actionet chooses MKL's threading layer to match its OpenMP runtime when it is
imported, unless `MKL_THREADING_LAYER` is set. `build_info()` reports the layer it chose under
`mkl_threading_layer`.

## Optimized builds

The default build is portable: `-O3`, with no CPU-specific instructions. `install_optimized.sh`
wraps `pip install .` with optional tuning. It prints the compiler flags and `CMAKE_ARGS` that it
uses, passes other arguments (such as `-v`) to pip, and installs in editable mode with `-e`.

```bash
./install_optimized.sh                     # portable -O3 build
./install_optimized.sh --native            # tune for the CPU of this machine
./install_optimized.sh --fp-contract-fast  # let the compiler fuse multiply-adds
./install_optimized.sh --library-lto       # also apply LTO to the static libactionet library
```

- **`--native`** adds `-march=native -mtune=native` on x86_64 and `-mcpu=native` on arm64. It
  mostly speeds up the `l2` and `ip` distances of `build_network`. The default `jsd` distance
  does not need it: every x86_64 build uses AVX2 or AVX-512 for it when the CPU has them. The
  binary is specific to the machine: one built on a newer node can crash with `SIGILL` (illegal
  instruction) on older nodes of a cluster that share the install. Build on the oldest node
  type, or keep one install per node type.
- **`--fp-contract-fast`** makes SVD and batch correction a few percent faster (5-9% at 4
  threads), and makes results differ slightly between builds. Without it, `--native` turns
  fusion off on x86_64 (`-ffp-contract=off`), so that results match a portable build.
- The script reads `ACTIONET_OPENMP_RUNTIME` (`AUTO`, `GNU`, `INTEL` or `LLVM`), and appends its
  settings to any `CXXFLAGS` and `CMAKE_ARGS` already set.

## Build options

Pass a CMake option to pip with `-C cmake.define.<NAME>=<VALUE>`, or in the environment variable
`CMAKE_ARGS="-D<NAME>=<VALUE>"`:

```bash
pip install . -C cmake.define.LIBACTIONET_OPENMP_RUNTIME=GNU
CMAKE_ARGS="-DBLA_VENDOR=OpenBLAS" pip install .
```

| Option | Default | Effect |
| --- | --- | --- |
| `BLA_VENDOR` | found automatically | BLAS and LAPACK to link, by [CMake's vendor name](https://cmake.org/cmake/help/latest/module/FindBLAS.html#blas-lapack-vendors): `OpenBLAS`, `Intel10_64_dyn` (MKL's `mkl_rt`), `Apple`, `FlexiBLAS`, ... |
| `LIBACTIONET_OPENMP_RUNTIME` | `AUTO` | OpenMP runtime on Linux: `GNU` (`libgomp`), `INTEL` (`libiomp5`) or `LLVM` (`libomp`). See below. |
| `ACTIONET_ENABLE_LTO` | `ON` | Link-time optimization of the extension. Turn it off if the linker fails on LTO. |
| `ACTIONET_ENABLE_LIBRARY_LTO` | `OFF` | Also apply LTO to the static `libactionet` library. Needs `ACTIONET_ENABLE_LTO`. |
| `ACTIONET_RPATH_LINK_DIRS` | `ON` | Record the directories of linked libraries outside the system directories (MKL, a conda or module HDF5) in the extension, so that `import actionet` works without the build environment loaded. These are absolute paths: for redistributable wheels, turn it off and repair the wheels with `auditwheel` or `delocate`. |
| `MKL_THREADING` | not set | `GNU`, `INTEL` or `SEQUENTIAL`: link MKL with this threading library instead of `mkl_rt`. |

**OpenMP runtime.** On Linux, `AUTO` selects `libgomp` with GCC, `libomp` with Clang, and
`libiomp5` with the Intel compilers or when MKL and `libiomp5` are found. If the runtime that
you select is not found, the build stops rather than use another one; point
`OPENMP_GOMP_LIBRARY`, `OPENMP_IOMP5_LIBRARY` or `OPENMP_OMP_LIBRARY` at the library. Clang
cannot use `GNU`. On macOS, the runtime is always `libomp`: the conda environment's if it has
one, otherwise Homebrew's.

HDF5 cannot be turned off: backed mode is part of the Python package, and
`LIBACTIONET_ENABLE_HDF5=OFF` is rejected.

## Check the installation

```bash
python -c "import actionet; actionet.build_info(print_=True)"
```

`build_info` prints how the package was built and which libraries the process loaded:

- **BLAS / LAPACK**: the vendor that was linked.
- **OpenMP**: the runtime, and under `loaded_runtimes` every OpenMP runtime in the process. One
  is expected.
- **HDF5**: the libhdf5 copies loaded (see [Use a single libhdf5](#use-a-single-libhdf5)).

Include this output when you report a problem.

## Threads

The C++ core computes on the OpenMP threads of the process, by default one per CPU. Limit them
with `OMP_NUM_THREADS` before Python starts, or for a block of code with `threadpoolctl`:

```python
from threadpoolctl import threadpool_limits

with threadpool_limits(8, user_api="openmp"):
    an.reduce_kernel(adata)
```

## Troubleshooting

**`libactionet submodule not initialized`.** Run `git submodule update --init --recursive`.

**`OpenMP is required but was not found`.** On macOS, run `brew install libomp`, or install
`llvm-openmp` in a conda environment. On Linux, use GCC (`libgomp` comes with it), or install
`libomp-dev` for Clang. In conda, install `compilers` from conda-forge.

**`LIBACTIONET_OPENMP_RUNTIME=GNU is not supported with Clang`.** Use `LLVM` (or `INTEL`) with
Clang, or build with GCC.

**HDF5 not found, or `HDF5 ... is not supported`.** Point `CMAKE_PREFIX_PATH` or `HDF5_ROOT` at an
HDF5 of version 1.10.7 or newer (not 1.12.0).

**`ILP64 BLAS/LAPACK is not supported`.** Select an LP64 BLAS, for example
`-C cmake.define.BLA_VENDOR=OpenBLAS`.

**Warning `More than one OpenMP runtime family ... is linked`.** The BLAS library was built for
another OpenMP runtime than the one selected. Two runtimes in one process can oversubscribe the
CPUs or crash. Use a BLAS built for the same runtime, or change `LIBACTIONET_OPENMP_RUNTIME`.

**Link errors on macOS.** Install or update the Xcode Command Line Tools:
`xcode-select --install`.

**`ImportError` for `libiomp5` or an MKL library at import.** The package was built with
`ACTIONET_RPATH_LINK_DIRS=OFF`. Load the build environment (for example
`source /opt/intel/oneapi/setvars.sh`) before importing, or rebuild with the option on.

**MKL and another package's MKL in one process.** If an MKL-linked NumPy is imported before
actionet with the GNU OpenMP runtime, set `MKL_THREADING_LAYER=GNU` before starting Python.
`build_info()` reports whether actionet could choose the layer.

**A setting from an earlier build sticks.** Delete `build/` in the checkout and install again.

**`HDF5RuntimeWarning`.** h5py and actionet use different HDF5 libraries; see
[Use a single libhdf5](#use-a-single-libhdf5).

**`actionet.io.BackedFileLockError`.** Another handle, for example a writer in another process,
holds the backed file. See
[open errors](guides/backed_mode.md#backed-operators-views-shapes-and-open-errors). actionet
respects `HDF5_USE_FILE_LOCKING`, as h5py does, and never sets it.

**`pip install actionet` installed `ACTIONet 0.4.1`.** That is the other package on PyPI. Remove
it with `pip uninstall actionet` and install from GitHub as above.
