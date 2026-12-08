# P2 on Linux: results (2026-12-07)

Results of [P2_LINUX_CHECK.md](P2_LINUX_CHECK.md) on the P1 check's Linux server, for P2 at `f684536`
(libactionet `9ff1f8f`), cloned from GitHub (`core-cleanup/p2-build-abi`).

## Outcome

- **Builds:** all nine install and import. The nine are:
  - the four required builds;
  - the three optional Clang/libomp builds;
  - one extra GCC + libomp build with a library hint;
  - the conda-forge build.
- **P2.1 and P2.5 hold on Linux.**
  - In every build, all binding TUs (11/11) and all library TUs (37/37) compile with `-fopenmp`.
  - Library LTO gives 0 `-Wodr` warnings, against 15 in P1.
  - Library LTO archives with `gcc-ar`.
- **P2.4:** `_core` exports 7-8 dynamic symbols with GCC and 15 with Clang, against 636 (vanilla) and
  252 (mkl) in P1. There are no GNU unique symbols.
  - This is above the expected 1 to 3. Every symbol beyond `PyInit__core` is a libstdc++ `std::`
    template instantiation or typeinfo. libstdc++ declares `namespace std` with default visibility,
    which `-fvisibility=hidden` doesn't override.
  - Armadillo's `omp critical` lock variables, exported on macOS, aren't exported here.
- **P2.7 with a real `mkl_rt`:** works as designed.
  - At import, the threading layer is INTEL (`mkl_iomp`) or GNU (`mkl_gomp`) and the interface LP64,
    all `applied`.
  - If MKL was initialized first, `build_info()` reports `not_applied`, with effective layer
    SEQUENTIAL and no error.
  - With `MKL_THREADING_LAYER` set, it reports `skipped_env`.
  - `mkl_gomp` loads libgomp and `libmkl_gnu_thread`, and no libiomp5.
- **Configure checks:** all fail or warn as expected:
  - ILP64 is rejected;
  - a mismatched MKL threading library gets a warning;
  - Clang with the GNU runtime is rejected.

  ctest passes 5/5 with HDF5 and 4/4 without it. The Python build with HDF5 off fails early.
- **Tests:** OpenBLAS, MKL (with either OpenMP runtime) and conda-forge give the same counts as
  macOS:
  - default 789 passed, 1 skipped;
  - native 783 passed + 6 `native_gap` xfails;
  - python 786 passed + the 3 known D13 failures;
  - goldens 17 passed, 3 soft xfails.
- **P2 against P1:** T0 on all 11 golden steps (OpenBLAS against P1 vanilla, on this machine).
- **conda-forge:** one libhdf5, whose runtime version (2.2.0) equals h5py's. All legs pass without
  `HDF5_USE_FILE_LOCKING`. This is the setup where native opens failed before P2 (GitHub CI).
- **Library-LTO gate:** neutral, as on macOS.
  - The ratios are 0.95-1.04 on every step of a second or more, and no step is slower or faster by
    the gate rule.
  - Library LTO stays opt-in.
  - P1's Halko and IRLB losses therefore came from the dropped optimized flags, not from LTO.
- **Two P2 bugs, both in the Linux build configuration.**
  1. **The MKL `_core` still needs the oneAPI environment at runtime.**
     - `ACTIONET_RPATH_LINK_DIRS` misses the MKL and Intel OpenMP directories. oneAPI's `setvars.sh`
       puts them on `LIBRARY_PATH`, so CMake treats them as implicit link directories and leaves them
       out of the install RPATH.
     - P1 finding 2 is therefore not fixed for oneAPI.
     - Imports passed in this check only by accident of this machine's setup: `libmkl_rt` resolves
       through oneAPI's `ld.so.conf.d` entry, and `libiomp5.so` resolved to LLVM's libomp through a
       compatibility symlink installed mid-check.
  2. **`LIBACTIONET_OPENMP_RUNTIME=LLVM` with GCC silently builds against libgomp on Ubuntu.**
     `find_library` doesn't search `/usr/lib/llvm-18/lib`, and the fallback picks GCC's libgomp with
     only a warning.

  There is also one error in the check doc: section 8's conda-forge command doesn't build (see
  [What differed](#what-differed-from-the-check-doc)).

  All three are fixed in the working tree (uncommitted) and verified on this machine (see
  [Fixes](#fixes-after-the-check)).

## Machine and builds

| | |
|---|---|
| Machine | GCP VM (KVM), Intel Xeon Platinum 8581C, 24 cores / 48 threads, 1 NUMA node, 188 GB (same as P1) |
| OS and toolchain | Ubuntu 24.04, kernel 7.0.0-1018-gcp, GCC 13.3.0, Clang 18.1.3 (apt, installed during this check), CMake 3.28.3, Python 3.12.3 |
| System libraries | OpenBLAS 0.3.26 (pthreads), libhdf5 1.10.10 (serial), oneAPI MKL 2026.1 without headers, `libiomp5` 2026.1, LLVM libomp 18.1.3 |
| Python packages | numpy 2.5.5, scipy 1.18.1, h5py 3.16.0 (bundles HDF5 2.0.0), anndata 0.13.5; build: scikit-build-core 1.1.2, pybind11 3.1.0 |
| conda-forge environment | Python 3.12.16, GCC 15.3.0, libgomp 16.2.0, OpenBLAS 0.3.34 (pthreads), HDF5 2.2.0, h5py 3.16.0, CMake 4.5.1 |
| Source | `core-cleanup/p2-build-abi` `f684536`; libactionet `9ff1f8f`. `build_info()` reports both as clean |

All builds are Release `-O3 -DNDEBUG`, default `march`, with LTO on `_core`.

| Build | Compiler | CMake arguments | BLAS / LAPACK | OpenMP (loaded) |
|---|---|---|---|---|
| `openblas` | GCC 13 | `-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU` | OpenBLAS | libgomp |
| `openblas_liblto` | GCC 13 | as `openblas`, plus `-DACTIONET_ENABLE_LIBRARY_LTO=ON` | OpenBLAS | libgomp |
| `mkl_iomp` | GCC 13 | `-DBLA_VENDOR=Intel10_64_dyn -DLIBACTIONET_OPENMP_RUNTIME=INTEL`, built inside `setvars.sh` | `mkl_rt` | libiomp5 by design; LLVM libomp without the oneAPI environment (Finding 1) |
| `mkl_gomp` | GCC 13 | `-DBLA_VENDOR=Intel10_64_dyn -DLIBACTIONET_OPENMP_RUNTIME=GNU`, built inside `setvars.sh` | `mkl_rt` | libgomp |
| `clang_openblas` | Clang 18 | `-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=LLVM` | OpenBLAS | libomp |
| `clang_auto` | Clang 18 | `-DBLA_VENDOR=OpenBLAS` (runtime `AUTO`) | OpenBLAS | libomp |
| `gcc_llvm` | GCC 13 | `-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=LLVM` | OpenBLAS | libgomp (Finding 2) |
| `gcc_llvm_hint` (extra) | GCC 13 | as `gcc_llvm`, plus `-DOPENMP_OMP_LIBRARY=/usr/lib/llvm-18/lib/libomp.so` | OpenBLAS | libomp |
| `cf` | conda GCC 15 | `CMAKE_PREFIX_PATH=$CONDA_PREFIX` (environment), `-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU` | conda-forge OpenBLAS | conda libgomp |

## What differed from the check doc

- **Clang and libomp were installed mid-check** (`sudo apt install clang libomp-dev`, user decision), for
  the optional builds.
  - The required builds were built before the install, and every check ran after it.
  - `libomp-18-dev` installs `/usr/lib/x86_64-linux-gnu/libiomp5.so -> ../llvm-18/lib/libomp.so`.
    That symlink changes how `mkl_iomp` resolves `libiomp5.so` without the oneAPI environment
    (Finding 1).
- **Extra build `gcc_llvm_hint`.** `gcc_llvm` fell back to libgomp. This build shows that GCC with
  libomp links only libomp once `find_library` finds it, which confirms the audit follow-up's link fix.
- **Extra `mkl_iomp` runs with the real libiomp5.** Sections 4, 5 and 7 were also run for `mkl_iomp`
  with `LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.1/lib`, and only that. They are the files with
  the suffix `_intelomp`. Without it, `mkl_iomp` runs on LLVM libomp (Finding 1).
- **Section 8 build command.** The doc's `CMAKE_ARGS="-DCMAKE_PREFIX_PATH=$CONDA_PREFIX ..."` fails at
  configure: `pybind11` not found (`build_cf_attempt1_prefix_define.log`).
  - scikit-build-core passes its own `CMAKE_PREFIX_PATH` (the venv and the build-isolation overlay
    with pybind11), and the `-D` in `CMAKE_ARGS` replaces it.
  - The build used the environment variable, as `README.md` and `tests.yml` do:
    `CMAKE_PREFIX_PATH="$CONDA_PREFIX" CMAKE_ARGS="-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU"`.
  - The doc should be corrected.
- **MKL-linked numpy.** None was at hand for the system Python, so section 5 used only the `ctypes`
  pre-initialization.
- **Script changes.**
  - The runtime-library filter matches library basenames only, as in P1. Matching the full path picks
    up venv names containing "mkl" and "blas".
  - Every step ran under `env -i` with a fixed `PATH` and the check's variables. The login shell on
    this machine loads the oneAPI environment, including `LD_LIBRARY_PATH`. The MKL builds sourced
    `setvars.sh` inside the build step only.
- **Paths.** `$WORK=/data/actionet_p2_linux_check/work` and `$OUT=/data/actionet_p2_linux_check/results`,
  instead of `$HOME`. The scripts are in `$OUT/scripts/`.
- **Machine load during the LTO gate.** An unrelated R session was running, at well under one core
  (about 6 CPU-minutes over 2 hours).

## Results against the expected table

| Check | Expected | Result |
|---|---|---|
| Install | Every build succeeds and `import actionet` works without the oneAPI environment | All nine succeed and import without oneAPI, but the MKL imports depend on this machine's setup, not on the RPATH (Finding 1) |
| OpenMP flag (`check_*.txt`) | Binding TUs 11/11 and library TUs 37/37 in every build | 11/11 and 37/37 in all eight venv builds |
| `-Wodr` with library LTO | 0 in `openblas_liblto` (P1: 15) | 0 (also 0 in every other build) |
| `gcc-ar` | In `openblas_liblto`'s build log | Yes: `x86_64-linux-gnu-gcc-ar-13 cr libactionet.a` (none in `openblas`) |
| Exported symbols | About 1 to 3, no GNU unique | GCC 8 (`openblas_liblto` 7), Clang 15, `cf` 7. 0 GNU unique. Above expectation; see [Exported symbols](#exported-symbols) |
| Flag checks | GCC: `-fno-gnu-unique` and `--exclude-libs` succeed. Clang: `-fno-gnu-unique` fails, build succeeds | As expected in every build |
| libgomp detection | No "libgomp not found" warning | None. The GNU builds find `/usr/lib/gcc/x86_64-linux-gnu/13/libgomp.so` |
| `ldd` | One OpenMP runtime, one libhdf5; MKL resolves `libmkl_rt` and `libiomp5` | One runtime and one libhdf5 each, no "not found". Without oneAPI, `mkl_iomp`'s `libiomp5.so` resolves to LLVM's libomp symlink (Finding 1) |
| Loaded libraries | One OpenMP runtime; `mkl_gomp` without libiomp5; two libhdf5 with pip h5py, one in `cf` | As expected in every build |
| MKL layers | INTEL / GNU `applied`, LP64 `applied`; others `None` | As expected, in `mkl_iomp` with either runtime and in `mkl_gomp` |
| MKL already initialized | `not_applied`, effective SEQUENTIAL, no error | As expected in all three MKL runs |
| `MKL_THREADING_LAYER` set | `skipped_env`, env SEQUENTIAL | As expected in all three MKL runs |
| OpenMP selection | `clang_auto` logs the AUTO message; both builds use LLVM; record a "libomp not found" warning | `clang_auto` logs "AUTO OpenMP: Clang compiler detected; selecting LLVM runtime". All three LLVM builds warn "libomp not found". The Clang builds still get libomp through `FindOpenMP`; `gcc_llvm` gets libgomp (Finding 2) |
| Clang with `GNU` | Configure fails | Fails: "LIBACTIONET_OPENMP_RUNTIME=GNU is not supported with Clang" |
| ILP64 | Configure fails naming ILP64 | Fails: "ILP64 BLAS/LAPACK is not supported (BLA_VENDOR=Intel10_64ilp)" |
| Mismatched MKL threading library | Warning | "MKL link line uses mkl_intel_thread (Intel OpenMP) but the OpenMP runtime is GNU ..." (configure succeeds) |
| C++ tests | ctest passes with HDF5 on and off; Python HDF5=OFF fails early | 5/5 (on) and 4/4 (off, without `h5ad_matrix_io`); Python build fails with "LIBACTIONET_ENABLE_HDF5=OFF is not supported for the Python extension" |
| Test legs | 0 unexpected failures; macOS counts | Same counts as macOS in every run (see [Tests](#tests)) |
| Goldens | Pass with a few soft xfails | 17 passed, 3 xfailed in every run |
| P2 vs P1 | T0 on all 11 steps | T0 on all 11 |
| conda-forge | One libhdf5 equal to h5py's; legs pass without `HDF5_USE_FILE_LOCKING` | One libhdf5 (2.2.0 = `h5py_hdf5_version`); legs pass |
| LTO gate | macOS neutral; "slower" plausible on Linux | Neutral: every verdict "same"; ratios 0.95-1.04 on steps of a second or more (see [Library-LTO gate](#library-lto-gate)) |

## Findings

### 1. The MKL `_core` still needs the oneAPI environment (P2.12, `ACTIONET_RPATH_LINK_DIRS`)

Both MKL builds have `RUNPATH [$ORIGIN:/usr/lib/x86_64-linux-gnu/hdf5/serial]`. `libmkl_rt` and
`libiomp5` were linked from `/opt/intel/oneapi/mkl/2026.1/lib` and `/opt/intel/oneapi/compiler/2026.1/lib`,
but those directories are not in the RUNPATH.

- **Cause.** oneAPI's `setvars.sh` puts these directories (and TBB, TCM and UMF) on `LIBRARY_PATH`.
  - GCC reports `LIBRARY_PATH` entries as its own link directories, so CMake lists them in
    `CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES`.
  - `INSTALL_RPATH_USE_LINK_PATH`, which is what `ACTIONET_RPATH_LINK_DIRS` sets, never adds implicit
    directories.
- **The option itself works.** It adds directories that come from elsewhere: `clang_auto` gets
  `/usr/lib/llvm-18/lib`, and `cf` gets `$CONDA_PREFIX/lib`. It only misses directories that come
  through `LIBRARY_PATH`. Environment modules on HPC systems often expose libraries that way too.
- **Why the imports passed here.**
  - `libmkl_rt.so.3`: the oneAPI installer added `/etc/ld.so.conf.d/intel-oneapi-mkl.conf`, so the
    loader cache finds it. That needs a root install.
  - `libiomp5.so`: the cache has no entry for it. `LD_DEBUG` (`ld_debug_mkl_iomp.txt`) shows the search
    falling through to the system directories, where `libomp-18-dev` had just installed a `libiomp5.so`
    symlink to LLVM's libomp.

  So `mkl_iomp` ran on LLVM libomp. MKL's INTEL threading layer worked on it, and every test passed. Before
  `libomp-dev` was installed, nothing else on the default search path provided `libiomp5.so`, so the
  import would have failed as in P1. That is inferred from the loader cache and the package owner of the
  symlink; it was not rerun.
- **`build_info()` shows the mismatch.** `mkl_iomp` reports OpenMP `library`
  `/opt/intel/oneapi/compiler/2026.1/lib/libiomp5.so`, but `resolved_library` and `loaded_runtimes` are
  `/usr/lib/llvm-18/lib/libomp.so.5`. With the compiler directory on `LD_LIBRARY_PATH`, it loads the
  real libiomp5. The threading layer is INTEL `applied`, and the tests and goldens give the same counts.
- **Fixed after the check** (see [Fixes](#fixes-after-the-check)).

### 2. GCC with `LIBACTIONET_OPENMP_RUNTIME=LLVM` falls back to libgomp (P2.1, `ConfigureOpenMP.cmake`)

- **What happens.**
  - `find_library(OPENMP_OMP_LIBRARY NAMES omp HINTS ${_omp_search_paths})` (`ConfigureOpenMP.cmake:360`)
    searches `CONDA_PREFIX`, `MKLROOT` and the default paths.
  - Ubuntu keeps the unversioned `libomp.so` only in `/usr/lib/llvm-18/lib`, so the search misses it.
  - The fallback runs `FindOpenMP`, which with GCC returns GCC's libgomp.
- **Result.** The build log says "LLVM OpenMP runtime requested but libomp not found; falling back to
  default OpenMP detection" and then "OpenMP runtime: GNU". `build_info()` reports runtime GNU, so the
  explicit request is ignored with only a warning.
- **Clang builds.** They hit the same warning but end up correct, because Clang's `FindOpenMP` returns
  `/usr/lib/llvm-18/lib/libomp.so`.
- **With the library found.** `gcc_llvm_hint` (`-DOPENMP_OMP_LIBRARY=...`) links and loads only libomp,
  with no libgomp. The audit follow-up's link fix works.
- **Fixed after the check** (see [Fixes](#fixes-after-the-check)).

### 3. The check doc's conda-forge command

See [What differed](#what-differed-from-the-check-doc). Only the doc is affected. The README and CI use
the environment variable. Section 8 of the check doc now does too.

### Exported symbols

GCC (`openblas`, 8; `openblas_liblto` lacks `vector<unsigned long>::reserve`, 7; `cf` 7):

```text
T PyInit__core
T std::vector<unsigned long>::reserve(unsigned long)
R std::piecewise_construct
D typeinfo for std::_Mutex_base<(__gnu_cxx::_Lock_policy)2>
D typeinfo for std::_Sp_counted_base<(__gnu_cxx::_Lock_policy)2>
R typeinfo name for std::_Mutex_base<(__gnu_cxx::_Lock_policy)2>
R typeinfo name for std::_Sp_counted_base<(__gnu_cxx::_Lock_policy)2>
T std::once_flag::_Prepare_execution::_Prepare_execution<... pybind11::gil_safe_call_once_and_store<npy_api> ...>
```

Clang (`clang_openblas`, `clang_auto`, 15): `PyInit__core`, two `std::to_string`, three `std::_Rb_tree`
members, five `std::operator+` for strings, and the same four typeinfo symbols.

- **Cause.** These are inline and template instantiations from libstdc++. libstdc++ declares
  `namespace std` with default visibility, so they stay exported under `-fvisibility=hidden` and
  `-fvisibility-inlines-hidden`. libc++ marks most of its inline functions hidden
  (`_LIBCPP_HIDE_FROM_ABI`), which is why macOS gets to 3.
- **Impact.** Python loads extensions with `RTLD_LOCAL`, so these cannot interpose on other modules.
  The typeinfo exports match libstdc++'s own and keep exceptions and `dynamic_cast` consistent.
- **Remaining work.** The deferred exported-symbols list (a version script exporting `PyInit__core`)
  would bring the count to 1. The doc's "1 to 3" was the macOS expectation.

## Fixes after the check

These are working-tree changes on top of `f684536` / `9ff1f8f`, not committed yet. They were built
from the workspace (`/home/sebastian/data/git_projects/actionet-python`), and every check ran under
`env -i` without the oneAPI environment. The outputs are in `results/fix/`.

- **RPATH (`CMakeLists.txt`, Finding 1).**
  - When `ACTIONET_RPATH_LINK_DIRS` is on, the `LIBRARY_PATH` entries are removed from
    `CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES` in `_core`'s directory. CMake's link-path RPATH then embeds
    them where a linked library lives there, including imported targets such as HDF5.
  - The platform and multiarch system directories stay implicit, through
    `CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES`.
  - The README names `LIBRARY_PATH` directories in its RPATH paragraph.
- **libomp search and explicit runtimes (`ConfigureOpenMP.cmake`, Finding 2).**
  - The `LLVM` search also looks two levels above `clang -print-resource-dir` and in
    `/usr/lib/llvm-*/lib`, newest first.
  - An explicit `LIBACTIONET_OPENMP_RUNTIME` that the `FindOpenMP` fallback resolves to another
    runtime is now a configure error. `AUTO` is unchanged.
  - The libactionet README and the README's Linux notes say so.
- **Check doc (`P2_LINUX_CHECK.md` section 8, Finding 3).** `CMAKE_PREFIX_PATH` is set as an
  environment variable.

Configure checks (standalone libactionet, OpenBLAS):

| Configuration | Result |
|---|---|
| GCC, `LLVM` | `OpenMP runtime: LLVM (/usr/lib/llvm-18/lib/libomp.so)`, no warning (was GNU) |
| Clang, `LLVM` | LLVM, `/usr/lib/llvm-18/lib/libomp.so`, no "libomp not found" warning |
| Clang, `AUTO` | AUTO message, then LLVM, no warning |
| GCC, `LLVM`, `-DCMAKE_IGNORE_PATH=/usr/lib/llvm-18/lib` (libomp unavailable) | Fails: "LIBACTIONET_OPENMP_RUNTIME=LLVM, but its runtime library was not found and the fallback detection found the GNU runtime (/usr/lib/gcc/x86_64-linux-gnu/13/libgomp.so)" |
| GCC, `GNU` | GNU, unchanged |

Python builds (MKL and `fix_openblas_oneapi` built inside `setvars.sh`):

| Build | RUNPATH | OpenMP loaded | MKL threading layer | Default leg / goldens |
|---|---|---|---|---|
| `fix_mkl_iomp` | `$ORIGIN:/opt/intel/oneapi/mkl/2026.1/lib:/usr/lib/x86_64-linux-gnu/hdf5/serial:/opt/intel/oneapi/compiler/2026.1/lib` | `/opt/intel/oneapi/compiler/2026.1/lib/libiomp5.so` only | INTEL, `applied` | 789 passed, 1 skipped / 17 passed, 3 xfailed |
| `fix_mkl_gomp` | `$ORIGIN:/opt/intel/oneapi/mkl/2026.1/lib:/usr/lib/x86_64-linux-gnu/hdf5/serial` | libgomp only | GNU, `applied` | not run |
| `fix_openblas_oneapi` | `$ORIGIN:/usr/lib/x86_64-linux-gnu/hdf5/serial` (unchanged: no linked library in a oneAPI directory) | libgomp only | `None` | not run |
| `fix_gcc_llvm` | `$ORIGIN:/usr/lib/x86_64-linux-gnu/hdf5/serial:/usr/lib/llvm-18/lib` | libomp only | `None` | 789 passed, 1 skipped / 17 passed, 3 xfailed |
| `fix_clang_auto` | as `fix_gcc_llvm` | libomp only | `None` | 789 passed, 1 skipped / 17 passed, 3 xfailed |

- **Loader trace.** `LD_DEBUG=libs` for `fix_mkl_iomp` (`ld_debug_fix_mkl_iomp.txt`) shows
  `libmkl_rt.so.3` and `libiomp5.so` searched through `_core`'s RUNPATH. Neither depends on the
  loader cache, oneAPI's `ld.so.conf.d` entry or the `libomp-dev` symlink any more.
- **Status message.** The configure log lists the `LIBRARY_PATH` directories that become eligible.
  With oneAPI these are the TCM, UMF, TBB, MKL and compiler directories. Only those holding a linked
  library reach the RUNPATH.
- **Not verified here.** macOS: the OpenMP changes are outside the Apple branch, and the RPATH change
  does nothing when `LIBRARY_PATH` is unset. GitHub CI: the conda-forge jobs don't set
  `LIBRARY_PATH` and select `GNU` explicitly, which is found.

## Tests

| Build | Default engine | Native engine | Python engine | Goldens |
|---|---|---|---|---|
| `openblas` | 789 passed, 1 skipped | 783 passed, 6 xfailed, 1 skipped | 786 passed, 3 failed, 1 skipped | 17 passed, 3 xfailed |
| `mkl_iomp` with Intel libiomp5 | 789 passed, 1 skipped | 783 passed, 6 xfailed, 1 skipped | 786 passed, 3 failed, 1 skipped | 17 passed, 3 xfailed |
| `mkl_iomp` as built (LLVM libomp) | 789 passed, 1 skipped | 783 passed, 6 xfailed, 1 skipped | 786 passed, 3 failed, 1 skipped | 17 passed, 3 xfailed |
| `cf` | 789 passed, 1 skipped | 783 passed, 6 xfailed, 1 skipped | 786 passed, 3 failed, 1 skipped | 17 passed, 3 xfailed |

- **Python-engine failures.** The 3 known D13 failures, in every run:
  - `test_backed_preprocessing_csr_and_csc[csc-None-23]` and
    `test_normalize_layer_added_backed_csc_preserves_destination_orientation[None-26]` (CSC rewritten as
    CSR);
  - `test_native_backed_subset_preserves_duplicates_and_large_integers[dense]`.
- **Native xfails.** The 6 `native_gap` cases (backed layer normalization).
- **Skip.** The opt-in OpenBLAS timing smoke test.
- **Golden xfails.** The soft items, as in P1:
  - `synthetic_small/reduce_kernel` (3 items) and `synthetic_backed/reduce_kernel_backed` (6 items):
    Halko;
  - `synthetic_small/colors` (1 item).
- **Suite duration.** About 60 s per leg (OpenBLAS), 50-54 s (MKL) and 46-49 s (conda-forge).
- **P2 against P1** (`classify_p2_vs_p1_openblas.txt`): T0 on all 11 steps (synthetic captures,
  `openblas` against P1's `goldens_p1_vanilla`).

## Library-LTO gate

`openblas` (LTO on `_core` only) against `openblas_liblto` (also on the library), on `scale_25k`.
The setup:
- 3 rounds with alternating build order, 1 trial per round, between 21:53 and 22:23;
- each run about 4 min 50 s; every row `ok`;
- "all" is 48 threads.

| step | variant | threads | default wall s | libLTO wall s | ratio | verdict | dRSS MB default / libLTO |
|---|---|---|---|---|---|---|---|
| batch_correction | grouped | 4 | 6.534 (6.434-6.776) | 6.369 (6.093-6.526) | 0.975 | same | 1174 / 1241 |
| batch_correction | grouped | all | 6.645 (6.630-6.800) | 6.536 (6.369-6.607) | 0.984 | same | 1143 / 1283 |
| batch_correction | vanilla | 4 | 5.106 (5.065-5.190) | 4.969 (4.841-5.094) | 0.973 | same | 1211 / 1148 |
| batch_correction | vanilla | all | 5.124 (4.964-5.301) | 5.007 (4.967-5.039) | 0.977 | same | 1200 / 1171 |
| imputation | archetypes | 4 | 0.019 (0.019-0.020) | 0.020 (0.019-0.020) | 1.051 | same | 10 / 10 |
| imputation | archetypes | all | 0.018 (0.018-0.019) | 0.019 (0.019-0.019) | 1.076 | same | 10 / 10 |
| imputation | diffusion | 4 | 0.856 (0.817-0.856) | 0.828 (0.828-0.844) | 0.967 | same | 248 / 249 |
| imputation | diffusion | all | 0.671 (0.665-0.677) | 0.651 (0.644-0.679) | 0.970 | same | 255 / 256 |
| imputation | pca | 4 | 1.051 (1.004-1.069) | 1.054 (1.027-1.080) | 1.003 | same | 284 / 285 |
| imputation | pca | all | 0.761 (0.739-0.772) | 0.782 (0.778-0.809) | 1.027 | same | 297 / 298 |
| imputation | specificity | 4 | 5.954 (5.949-6.064) | 5.814 (5.794-5.992) | 0.976 | same | 2092 / 2093 |
| imputation | specificity | all | 5.310 (5.296-5.355) | 5.432 (5.406-5.456) | 1.023 | same | 2096 / 2097 |
| reduce_kernel | halko | 4 | 33.943 (32.564-34.793) | 35.084 (33.654-35.293) | 1.034 | same | 1246 / 1286 |
| reduce_kernel | halko | all | 35.042 (34.013-35.615) | 33.136 (32.267-34.037) | 0.946 | same | 1118 / 1122 |
| reduce_kernel | irlb | 4 | 13.880 (13.693-15.011) | 13.473 (13.192-13.787) | 0.971 | same | 1235 / 1164 |
| reduce_kernel | irlb | all | 16.924 (16.909-17.029) | 17.118 (16.460-17.527) | 1.011 | same | 1191 / 1223 |
| reduce_kernel | normalize | 4 | 0.608 (0.560-0.617) | 0.582 (0.574-0.592) | 0.957 | same | 1300 / 1300 |
| reduce_kernel | normalize | all | 0.576 (0.560-0.624) | 0.602 (0.587-0.629) | 1.046 | same | 1300 / 1300 |
| run_action | default | 4 | 78.917 (77.933-79.463) | 79.955 (77.435-80.429) | 1.013 | same | 398 / 396 |
| run_action | default | all | 19.949 (19.937-19.957) | 19.469 (18.967-19.942) | 0.976 | same | 700 / 704 |

- **Verdict: neutral.** No step is slower or faster by the gate rule, so library LTO stays opt-in and
  the default (`_core`-only LTO) is unchanged.
  - Halko is the only step of a second or more beyond ±3%: 1.034 at 4 threads and 0.946 at 48. Its
    trial ranges overlap in both cases, and the two thread counts move in opposite directions.
  - The other cells beyond ±3% are steps under a second (`archetypes` 0.02 s, `normalize` 0.6 s).
- **P1's losses came from the other flags, not from LTO.** In P1, the old optimized flag set (which
  included library LTO) made Halko 21% slower and IRLB 13% slower. Library LTO alone does neither
  here, so those losses came from the other flags: `-funroll-loops`, `-fno-strict-aliasing`,
  `-fomit-frame-pointer` and `-ffp-contract=fast`. P2.11 has already made these opt-in or dropped them.
- **Same timings as P1's vanilla build.** The default build's 4-thread times are close to P1 vanilla on
  this machine: Halko 33.9 s against 36.6 s, IRLB 13.9 against 14.3, `run_action` 78.9 against 82.5, and
  batch correction 6.5 / 5.1 against 6.7 / 5.1.

## `build_info()` outputs

`openblas` in full, then each other build's lines that differ from it. `executable` and h5py's
`loaded_libraries` path, which differ only by venv name, are left out. The full outputs are
`build_info_*.txt` in the results.

```text
ACTIONet build info
===================
version  0.5.0
cuda     no

Git
  actionet_python  f684536 (clean)
  libactionet      9ff1f8f (clean)

Compiler
  id           GNU
  version      13.3.0
  build_type   Release
  cxx_flags    -O3 -DNDEBUG
  march        default
  lto_core     yes
  lto_library  no

BLAS / LAPACK
  vendor               OpenBLAS
  bla_vendor           OpenBLAS
  libraries            /usr/lib/x86_64-linux-gnu/libopenblas.so
  lapack_libraries     /usr/lib/x86_64-linux-gnu/libopenblas.so
                       /usr/lib/x86_64-linux-gnu/libopenblas.so
  cblas_include_dir    /usr/include/x86_64-linux-gnu
  mkl_headers          no
  accelerate           no
  mkl_rt               no
  mkl_threading_layer  -
  mkl_interface_layer  -

OpenMP
  runtime           GNU
  library           /usr/lib/gcc/x86_64-linux-gnu/13/libgomp.so
  version           201511
  max_threads       48
  resolved_library  /usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0
  loaded_runtimes   /usr/lib/x86_64-linux-gnu/libgomp.so.1.0.0

Armadillo
  version          15.2.3
  arma_64bit_word  yes
  openmp_threads   256
  no_debug         no
  use_openmp       yes
  blas_long_long   no

SIMD
  hnswlib  sse
  macros:
    __AVX512F__  no
    __AVX2__     no
    __AVX__      no
    __SSE2__     yes
    __ARM_NEON   no

HDF5
  compile_version   1.10.10
  runtime_version   1.10.10
  resolved_library  /usr/lib/x86_64-linux-gnu/libhdf5_serial.so.103.4.0
  loaded_libraries  .../venv_openblas/lib/python3.12/site-packages/h5py.libs/libhdf5-9e18f0c6.so.320.0.0
                    /usr/lib/x86_64-linux-gnu/libhdf5_serial.so.103.4.0

Python
  version            3.12.3
  implementation     CPython
  platform           Linux-7.0.0-1018-gcp-x86_64-with-glibc2.39
  executable         /data/actionet_p2_linux_check/work/venv_openblas/bin/python
  numpy              2.5.5
  scipy              1.18.1
  h5py               3.16.0
  anndata            0.13.5
  h5py_hdf5_version  2.0.0
```

`openblas_liblto`:

```text
  lto_library  yes
```

`mkl_iomp`, without the oneAPI environment (with `LD_LIBRARY_PATH` set to the oneAPI compiler
directory, `resolved_library` and `loaded_runtimes` are `/opt/intel/oneapi/compiler/2026.1/lib/libiomp5.so`):

```text
  vendor               MKL
  bla_vendor           Intel10_64_dyn
  libraries            /opt/intel/oneapi/mkl/2026.1/lib/libmkl_rt.so
                       -lm
                       -ldl
  lapack_libraries     /opt/intel/oneapi/mkl/2026.1/lib/libmkl_rt.so
                       -lm
                       -ldl
                       -lm
                       -ldl
  mkl_rt               yes
  mkl_threading_layer:
    status     applied
    requested  INTEL
    effective  INTEL
    env        -
  mkl_interface_layer:
    status     applied
    requested  LP64
    effective  LP64
    env        -
  runtime           INTEL
  library           /opt/intel/oneapi/compiler/2026.1/lib/libiomp5.so
  resolved_library  /usr/lib/llvm-18/lib/libomp.so.5
  loaded_runtimes   /usr/lib/llvm-18/lib/libomp.so.5
```

`mkl_gomp`: the BLAS lines as `mkl_iomp`, OpenMP as `openblas`, and:

```text
  mkl_threading_layer:
    status     applied
    requested  GNU
    effective  GNU
    env        -
  mkl_interface_layer:
    status     applied
    requested  LP64
    effective  LP64
    env        -
```

`clang_openblas` and `clang_auto` (identical):

```text
  id           Clang
  version      18.1.3
  runtime           LLVM
  library           /usr/lib/llvm-18/lib/libomp.so
  version           202011
  resolved_library  /usr/lib/llvm-18/lib/libomp.so.5
  loaded_runtimes   /usr/lib/llvm-18/lib/libomp.so.5
```

`gcc_llvm`: identical to `openblas` (runtime GNU; Finding 2).

`gcc_llvm_hint`:

```text
  runtime           LLVM
  library           /usr/lib/llvm-18/lib/libomp.so
  resolved_library  /usr/lib/llvm-18/lib/libomp.so.5
  loaded_runtimes   /usr/lib/llvm-18/lib/libomp.so.5
```

`cf` (conda-forge):

```text
Compiler
  id           GNU
  version      15.3.0
BLAS / LAPACK
  libraries            $CONDA_PREFIX/lib/libopenblas.so
  lapack_libraries     $CONDA_PREFIX/lib/libopenblas.so
                       $CONDA_PREFIX/lib/libopenblas.so
  cblas_include_dir    $CONDA_PREFIX/include
OpenMP
  library           $CONDA_PREFIX/lib/libgomp.so
  resolved_library  $CONDA_PREFIX/lib/libgomp.so.1.0.0
  loaded_runtimes   $CONDA_PREFIX/lib/libgomp.so.1.0.0
HDF5
  compile_version   2.2.0
  runtime_version   2.2.0
  resolved_library  $CONDA_PREFIX/lib/libhdf5.so.320.2.0
  loaded_libraries  $CONDA_PREFIX/lib/libhdf5.so.320.2.0
Python
  version            3.12.16
  h5py_hdf5_version  2.2.0
```

`$CONDA_PREFIX` is `/data/actionet_p2_linux_check/work/cf_env`.

Every build lists the LAPACK library twice (OpenBLAS, or `mkl_rt` with `-lm -ldl`). The macOS output
shows the same pattern. It is cosmetic.

## Follow-ups

| Item | Where |
|---|---|
| Commit the three fixes (RPATH, libomp search and explicit-runtime error, check doc), then rerun CI | P2 (working tree) |
| Exported symbols with libstdc++: 7-8 (GCC) and 15 (Clang); an exported-symbols list gets to 1 | Deferred item (already listed) |
| The layer check after an MKL-linked numpy was not run (none at hand) | Next Linux check |
| `lapack_libraries` lists the LAPACK library twice in `build_info()` | Cosmetic |

## Raw results

Everything is in `/data/actionet_p2_linux_check/` on the Linux server:

- **`results/`:**
  - build logs, `pip freeze` and the `check_*`, `build_info_*` and `runtime_*` outputs;
  - the MKL layer, configure and ctest logs;
  - test logs, the P2-vs-P1 classification and the LTO gate runs (`lto/`, `lto_gate.md`);
  - `ld_debug_mkl_iomp.txt`;
  - `fix/`: the configure checks, build logs, linkage checks and tests of the fixes;
  - the scripts, in `scripts/` (`s11`-`s14` for the fixes).
- **`work/`:** the source clone, venvs, build trees and the conda-forge environment.
- **`scratch/`:** the perf prerequisite cache and test scratch.
- **Tarball:** `~/actionet_p2_check_results.tgz` (`results/`, including a copy of this report).
