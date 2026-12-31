# P2 - Build and ABI hygiene

**Status (2026-12-28):** complete, checked on Linux, in `dev`. P2.15 (`ARMA_NO_DEBUG`) stays deferred. MKL layer
selection after an MKL-linked numpy was checked on 2026-12-29 and is correct ([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md), Finding 2).

**Repos:** both. The CMake modules and config header are in the submodule; the top-level CMake,
bindings, packaging and docs are in the parent.
**Depends on:** P0.3 CI matrix, so build variants are exercised.
**Unblocks:** P3. P3's kernels rely on OpenMP and Armadillo configuration being consistent across all
translation units (TUs).
**Suggested topic branch:** `core-cleanup/p2-build-abi`, in both repos.

## Goal

Make the compiled extension *consistent*: one OpenMP setting and one Armadillo configuration in every
TU, one BLAS threading layer, one libhdf5. Make it *portable*: no hard-coded build-host values, no
non-portable default flags. Make it *diagnosable*: `build_info()`. Remove dead or misleading build
switches. None of this should change numerical output, except where noted as T2.

## File ownership

| Slice | Files |
|---|---|
| A (CMake/ABI) | `src/libactionet/cmake/ConfigureOpenMP.cmake`, `src/libactionet/CMakeLists.txt`, `CMakeLists.txt` (top level), `src/libactionet/include/libactionet_config.hpp`, `src/actionet/bindings/wp_utils.h` (include block only) |
| B (runtime layers + build_info) | `src/libactionet/cmake/ConfigureBLAS.cmake` (emit compile definitions), new `src/actionet/bindings/wp_build_info.cpp`, `src/actionet/bindings/_core.cpp` (module init), `src/actionet/__init__.py` (export), new `src/actionet/_build_info.py` |
| C (HDF5) | `src/libactionet/CMakeLists.txt` (HDF5 block only, coordinate with A), new `src/actionet/io/_hdf5_runtime.py`, `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp` (fapl helper only), `README.md` install section |
| D (threading helper) | `src/libactionet/include/utils_internal/utils_parallel.hpp` and its call sites (`rg -l get_max_threads src/libactionet`) |
| E (packaging) | `install_optimized.sh`, `pyproject.toml`, `README.md` (lines about `ACTIONET_ENABLE_OPTIMIZED` and GPU scaffolding), `environment-gpu.yml` |

A and C both edit `src/libactionet/CMakeLists.txt`. Land A first, or split the file regions explicitly.

---

## P2.1 OpenMP flags must reach the binding TUs (T0 expected; T2 allowed)

**Evidence (Verified):**
- Every OpenMP compile, link and include setting in `src/libactionet/cmake/ConfigureOpenMP.cmake` is
  `PRIVATE`: lines 50, 60, 84-87, 136-141, 215-217, 247-251, 266-268, 286-289.
- `_core` links `actionet` with `PRIVATE` (`CMakeLists.txt:112`), so `wp_*.cpp` compile *without*
  `-fopenmp`.
- Armadillo's header-only templates check `_OPENMP` (through `ARMA_USE_OPENMP` /
  `arma_config::openmp`), so the same inline template is compiled two different ways in different TUs.
  That is an ODR violation; the linker or LTO keeps one copy arbitrarily.
- Bindings that call `omp_*` directly, or use `#pragma omp` in headers they include, are silently
  serial.
- (Verified on Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`, "Build findings" items 3 and 4)
  - `compile_commands.json` shows the 9 `actionet/bindings/*.cpp` TUs compiled without `-fopenmp`, and
    the 37 library TUs with it.
  - Every build with LTO on both targets emits the same 15 `-Wodr` warnings, with MKL and with OpenBLAS.
    They cover Armadillo's `SpMat` and `state_type`, plus the library functions that take `sp_mat`.
  - `state_type` is `int` under `ARMA_USE_OPENMP` and `std::atomic<int>` otherwise. The layouts agree,
    so the violation is benign in practice, but it is still undefined behavior.
- (Verified on Linux) `ConfigureOpenMP.cmake:206` (`find_library(... NAMES gomp ...)`) misses Ubuntu's
  layout. The multiarch directory has only `libgomp.so.1`; the unversioned `libgomp.so` is under
  `/usr/lib/gcc/x86_64-linux-gnu/13/`. The `FindOpenMP` fallback picks the right library, so only the
  warning is wrong.

**Change:**
- Change every OpenMP `target_compile_options`, `target_link_options`, `target_link_libraries` and
  `target_include_directories` call in `ConfigureOpenMP.cmake` to `PUBLIC`.
- Keep the R branch (lines 37-70) as is. R compiles its own wrappers with `SHLIB_OPENMP_CXXFLAGS`.
- Add a compile-time guard in `wp_utils.h`:
  ```cpp
  #if !defined(_OPENMP)
  #error "actionet bindings must be compiled with OpenMP (see ConfigureOpenMP.cmake)"
  #endif
  ```
- GNU runtime lookup: add the directory from `${CMAKE_CXX_COMPILER} -print-file-name=libgomp.so` to the
  `find_library` hints, so GCC's private library directory is searched.

**Verification:**
- `compile_commands.json` (`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`) shows the OpenMP flag on every
  `wp_*.cpp`.
- An LTO build of both targets (P2.5) emits no `-Wodr` warnings.
- On Ubuntu with GCC, configure finds `libgomp` without the fallback warning.
- The full test suite passes; P0 goldens are T0. If any golden moves, it can only be from Armadillo
  OpenMP paths now enabled in the bindings. Accept T2 and record which step moved.

## P2.2 Armadillo configuration must be identical in every TU (T0)

**Evidence (Verified):**
- `src/actionet/bindings/wp_utils.h:12` includes `"armadillo"` directly, *before* any libactionet
  header.
- The library's Armadillo configuration lives in `src/libactionet/include/libactionet_config.hpp:10-36`:
  `ARMA_DONT_USE_WRAPPER`, `ARMA_BLAS_UNDERSCORE`, `ARMA_USE_LAPACK`, `ARMA_USE_BLAS`, `#undef`
  followed by `#define ARMA_64BIT_WORD`. Armadillo itself is included at line 77.
- As a result, the binding TUs compile Armadillo with its default configuration and the library TUs
  with libactionet's. Only `ARMA_OPENMP_THREADS` is a CMake definition (`CMakeLists.txt:170`).

**Change:**
1. In the non-R case, add the Armadillo macros as `PUBLIC` compile definitions on `actionet`:
   `ARMA_DONT_USE_WRAPPER ARMA_BLAS_UNDERSCORE ARMA_USE_LAPACK ARMA_USE_BLAS ARMA_64BIT_WORD`. Every TU
   then agrees no matter what order it includes headers in.
2. `libactionet_config.hpp`: make each define `#ifndef`-guarded, including `ARMA_64BIT_WORD`, which is
   currently an unconditional undef/define. Keep the R branch unchanged.
3. `wp_utils.h`: include `"libactionet_config.hpp"` instead of `"armadillo"`.
4. Add a guard TU, `wp_utils.cpp` or a new `wp_abi_checks.cpp`, with:
   - `static_assert(sizeof(arma::uword) == 8)`;
   - `#ifndef ARMA_DONT_USE_WRAPPER #error ... #endif`.

**Verification:** builds on macOS (Accelerate) and Linux (OpenBLAS, MKL). Goldens are T0.

## P2.3 `ARMA_OPENMP_THREADS` uses the build machine's core count (T0 expected; T2 allowed)

**Evidence (Verified):**
- `src/libactionet/CMakeLists.txt:43-47` computes `NPROC` = build-host logical cores minus 2.
- `:170` bakes `ARMA_OPENMP_THREADS=${NPROC}` into every TU.
- Armadillo caps its internal OpenMP at `min(omp_get_max_threads(), ARMA_OPENMP_THREADS)`. A wheel built
  on an 8-core login node is therefore capped at 6 threads on a 128-core compute node. A conda-forge or
  CI build bakes in the CI runner's core count.
- (Observed in P0.3) In a restricted environment where CMake can't read the CPU count (the agent
  sandbox here), the build silently compiled `ARMA_OPENMP_THREADS=1`. A normal build on the same machine
  gives 12. This failure is silent and worse than a stale count.

**Change:**
- Use `ARMA_OPENMP_THREADS=256`, a fixed constant so the runtime `omp_get_max_threads()` governs.
- Delete the `NPROC` computation if nothing else uses it (`rg -n NPROC src/libactionet CMakeLists.txt`).
- Report the value in `build_info()` (P2.9).

## P2.4 Symbol visibility (T0)

**Evidence:**
- (Verified) `_core` sets `CXX_VISIBILITY_PRESET hidden` (`CMakeLists.txt:96-99`), but the static
  library `actionet` does not. Its objects keep default visibility, and their symbols are re-exported
  from `_core*.so`.
- (Reported) About 225 exported symbols, including Armadillo, hnswlib and HDF5 wrapper symbols. These
  can interpose with other extensions in the same process.

**Change:**
- `set_target_properties(actionet PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON POSITION_INDEPENDENT_CODE ON)`.
- On Linux: `target_link_options(_core PRIVATE -Wl,--exclude-libs,ALL)`.
- On GCC, add `-fno-gnu-unique` when `check_cxx_compiler_flag` accepts it. Function-local statics in
  inline functions otherwise become `STB_GNU_UNIQUE`, which binds them across modules and prevents
  unloading.

**Verification:**
- Linux: `nm -D --defined-only build/*/_core*.so | wc -l` is about 1 (`PyInit__core`).
- macOS: `nm -gU` shows the same.
- Record the before and after counts in `RESULTS.md`.

## P2.5 Link-time optimization (LTO) configured in one place (T0 expected; T2 allowed)

**Evidence (Verified):**
- `CMakeLists.txt:98` sets `INTERPROCEDURAL_OPTIMIZATION TRUE` on `_core` unconditionally, but never on
  `actionet`.
- `install_optimized.sh:90,120` passes `-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON`, which affects both
  targets.
- Default builds therefore mix LTO and non-LTO objects. Reported: `-flto` is mixed across build paths.
- (Measured on Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`, "Build configurations compared")
  - The `install_optimized.sh` flag set includes LTO on the library. Compared with plain `-O3`, it makes
    Halko 21% slower, IRLB 13% slower, and batch correction and some imputation variants 9-17% slower.
  - This was measured on `scale_25k` with 4 threads, in single trials, and reproduced with MKL and with
    OpenBLAS.
  - The run doesn't separate library LTO from `-funroll-loops`, `-fno-strict-aliasing`,
    `-fomit-frame-pointer` and `-ffp-contract=fast`.

**Change:**
- Top level: `include(CheckIPOSupported)` and `option(ACTIONET_ENABLE_LTO "..." ON)`. When supported
  and `CMAKE_BUILD_TYPE` is Release, set the property on *both* targets. Remove the per-target line.
- **Perf gate before library LTO becomes the default.**
  - Compare LTO on both targets with today's `_core`-only LTO on the P0 perf harness.
  - Use `reduce_kernel`, `run_action`, `batch_correction` and `imputation` on `scale_25k`, with 3
    trials, on Linux and macOS.
  - If library LTO is slower anywhere, the default applies LTO to `_core` only, and library LTO stays
    behind the option. Record the numbers in `RESULTS.md`.
- The install script stops passing the global flag.
- GCC needs `gcc-ar` for LTO static libraries; CMake's IPO support handles this, so check that the
  build log uses it.

## P2.6 Library include directories become `PUBLIC` usage requirements (T0)

**Evidence (Verified):** the top-level `CMakeLists.txt:103-107` re-adds `include`, `include/extern` and
`include/extern/armadillo` by hand for `_core`.

**Change:**
- Declare them `PUBLIC` on `actionet` (`target_include_directories(actionet PUBLIC ...)`). Check the
  current scope in the library CMake first.
- Delete the manual block in the top-level file.

## P2.7 MKL threading and interface layer at runtime (T0)

**Evidence (Verified):**
- `ConfigureOpenMP.cmake:221` does `set(ENV{MKL_THREADING_LAYER} "GNU")`. That only changes the
  *configure* process's environment and has no effect at runtime.
- With `mkl_rt` plus the GNU OpenMP runtime, MKL defaults to Intel threading at runtime. It loads
  `libiomp5` next to `libgomp`, giving two OpenMP runtimes, oversubscription and possible crashes.
- No MKL calls exist in the bindings (`rg mkl_ src/actionet` finds nothing).
- (Verified on Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`, "Build findings" items 1 and 4)
  - A oneAPI 2026.1 install can ship the MKL libraries without headers. `ConfigureBLAS.cmake:72-75`
    then warns and leaves `LIBACTIONET_BLAS_MKL` undefined, and the build compiles against the system
    `cblas.h`, which is OpenBLAS's.
  - That is safe because the CBLAS ABI is standard, but it silently disables any MKL-only code path.
  - The warning "Intel OpenMP runtime selected with non-Intel compiler" was also seen. With GCC 13 and
    `libiomp5`, the full suite passed: GCC's `GOMP_*` calls resolve through `libiomp5`'s compatibility
    layer.

**Change:**
- `ConfigureBLAS.cmake` / `ConfigureOpenMP.cmake` add compile definitions:
  - `ACTIONET_BLAS_MKL_RT=1` when linking `mkl_rt`;
  - `ACTIONET_OPENMP_RUNTIME_GNU|INTEL|LLVM`.
  Remove the `set(ENV...)` line.
- In `_core.cpp` module init, guarded by `ACTIONET_BLAS_MKL_RT`, and only if the user hasn't set the
  environment variable:
  - call `mkl_set_threading_layer(MKL_THREADING_GNU)` (or INTEL to match the runtime);
  - call `mkl_set_interface_layer(MKL_INTERFACE_LP64)`.
  This must run before the first MKL call.
- Gate the layer calls on linking `mkl_rt`, not on `mkl.h`, so headerless installs still get them.
  Declare the two C entry points locally (`MKL_Set_Threading_Layer`, `MKL_Set_Interface_Layer`, with
  MKL's documented constants), or resolve them with `dlsym`.
- Document the limit: if numpy-MKL already initialized MKL earlier in the process, the call has no
  effect. Detect that with `mkl_set_threading_layer`'s return value and report it in `build_info()`.
- Turn the "non-Intel compiler" warning into a status message: GCC with `libiomp5` is supported through
  the GOMP compatibility layer.
- Configure check: fail when the BLAS vendor is ILP64 (`BLA_VENDOR` matching `ilp64` / `_64ilp`, or
  OpenBLAS `INTERFACE64`). Armadillo is built without `ARMA_BLAS_LONG_LONG`, so it passes 32-bit
  integers.
- Configure-time warning when the final link line contains more than one of
  `gomp` / `iomp5` / `omp`. The runtime check is in P2.9.

## P2.8 HDF5: version floor, a single library, file-locking policy

**Evidence:**
- (Verified) `src/libactionet/CMakeLists.txt:17` has `find_package(HDF5 REQUIRED COMPONENTS C)` with
  no version floor.
- (Verified) The comment at `:22-24` already warns about version-mismatch aborts.
- (Reported) Two libhdf5 copies are loaded in one process: Homebrew/system for `_core`, and the copy
  bundled in the h5py wheel. They keep separate global state, separate locks and separate open-file
  tables. The "no concurrent HDF5 calls" safety boundary
  (`plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md` section 6) cannot be enforced across two
  libraries, and same-file opens conflict through OS file locks. That is why `operator.py:14-24` needs
  lock retries.
- (Verified) No code sets or reads `HDF5_USE_FILE_LOCKING` (`rg` in `src/actionet` finds nothing).
- (Verified 2026-12-03) With a single shared libhdf5, native opens currently fail.
  - **Where:** GitHub CI uses conda-forge `h5py` and `hdf5`, which share one library. The Tests
    workflow failed on both pushed branches: P1 run 47044053122 and P0 run 47044068435.
  - **P1 counts:** 27 failures in the default and Python legs; 83 in the native leg, plus 2 native
    golden tests.
  - **Error:** every failure comes from `failed to open h5ad file` on a file that anndata already
    holds open, or from the Python fallback this forces (the D13 tests). The C++ job passes.
  - **Cause:** HDF5 refuses a second open of an already-open file when the file-locking flags
    differ. The native opens pass `H5Pset_file_locking(fapl, 0, 1)`; h5py opens with locking on.
  - **Reproduction:** h5py alone: `File(p, "r")`, then `File(p, "r", locking=False)` gives "file
    locking flag values don't match". `HDF5_USE_FILE_LOCKING=FALSE` makes the flags agree and both
    opens succeed.
  - **Consequence:** the policy in item 4 must match h5py's locking flag before the single-library
    setups in item 3 can be recommended.
  - **Stopgap (2026-12-05):** the `python` job in `.github/workflows/tests.yml` sets
    `HDF5_USE_FILE_LOCKING=FALSE`. Remove it when item 4 lands, and check that CI stays green without
    it.

**Change:**
1. **Floor:** `find_package(HDF5 1.10.7 REQUIRED COMPONENTS C)`, and reject 1.12.0 explicitly. This is
   the first release with `H5Pset_file_locking` (1.10.7 / 1.12.1). It also covers `H5Dread_chunk` /
   `H5Dwrite_chunk` (1.10.3+), which P9 needs.
2. **Runtime detection:**
   - add `_core.loaded_hdf5_libraries()`, which enumerates loaded images containing `libhdf5` via
     `dl_iterate_phdr` on Linux or `_dyld_image_count`/`_dyld_get_image_name` on macOS;
   - add `_core.hdf5_version()` (`H5get_libversion`);
   - `src/actionet/io/_hdf5_runtime.py` compares these with `h5py.version.hdf5_version` and warns once
     (on first backed operation, not at import) when there is more than one library or the versions
     differ;
   - add both to `build_info()`.
3. **Docs** (`README.md` install section): recommended single-libhdf5 setups:
   - conda-forge `h5py` plus a build in the same environment, which shares the one `libhdf5.so`;
   - or building h5py from source against the same HDF5.
4. **File-locking policy.** Recommendation, to be recorded in `DECISIONS.md`:
   - never change `HDF5_USE_FILE_LOCKING` at import;
   - native read-only opens use `H5Pset_file_locking(fapl, true, /*ignore_when_disabled=*/true)` in a
     shared `_h5_utils.hpp` fapl helper, so filesystems without flock (some NFS/Lustre mounts) do not
     fail;
   - writers keep strict locking.

   If the maintainers prefer another policy, record that instead. This is a decision point; do not
   implement until it's confirmed.

   **Decided 2026-12-07 (maintainer), replacing the recommendation above:**
   - native read-only opens use HDF5's default locking flags, the same as h5py and AnnData, so
     `HDF5_USE_FILE_LOCKING` applies; if that open fails, they retry once with locking disabled;
   - native writers use strict default locking with no fallback;
   - actionet never sets `HDF5_USE_FILE_LOCKING`.

   Default flags were chosen over an explicit `H5Pset_file_locking(true, true)` so the native open
   always matches h5py's default open, which within one libhdf5 is required, without hard-coding
   HDF5's defaults. Recorded in `DECISIONS.md` ("HDF5 version floor and file-locking policy").

## P2.9 `_core.build_info()` and `actionet.build_info()` (T0)

**Change:** add `wp_build_info.cpp`, which returns a dict with:
- package version, and the libactionet git SHA (via `configure_file`);
- compiler ID and version, build type, C++ flags;
- BLAS vendor and libraries, LAPACK, the `cblas.h` the build compiled against, and whether
  `LIBACTIONET_BLAS_MKL` is defined. An MKL link compiled against generic headers must be visible
  (P2.7 evidence);
- SIMD level of the hnswlib distance kernels: the compile-time `__AVX__` / `__AVX512F__` choice, or
  the level selected at runtime if P2.11 adds dispatch;
- OpenMP runtime family, `_OPENMP` date, `omp_get_max_threads()`;
- Armadillo version, `ARMA_64BIT_WORD`, `ARMA_OPENMP_THREADS`, `ARMA_NO_DEBUG`;
- HDF5 compile-time and runtime versions, loaded HDF5 libraries, loaded OpenMP runtimes (same
  image-enumeration helper);
- MKL threading layer (when applicable), LTO, `-march`;
- `cuda: False` (the GPU phases will fill this in).

`actionet.build_info(print_=True)` pretty-prints it. Add it to the issue template, if there is one, and
to `docs/troubleshooting.md`, if present.

**Test (new):** `tests/test_build_info.py` checks the required keys exist and that
`omp_max_threads >= 1`.

## P2.10 Thread-count helper: stop caching, use the namespace (T0 for outputs)

**Evidence (Verified):**
- `src/libactionet/include/utils_internal/utils_parallel.hpp:25-61`: the global-namespace
  `get_max_threads()` caches `OMP_NUM_THREADS` and affinity in a function-local static on first call.
- Runtime limits (`omp_set_num_threads`, `threadpoolctl.threadpool_limits`) are ignored after the first
  call.

**Change:**
- `actionet::get_max_threads()` returns `omp_get_max_threads()`. Both libgomp and libomp already honor
  `OMP_NUM_THREADS` and the affinity mask, and the call is cheap.
- Keep a deprecated global inline alias that forwards to it for one release, in case `actionet-r` uses
  it; check with `rg get_max_threads ../actionet-r`, if available.
- P3's `ExecutionPolicy` builds on this.

**Test:** `with threadpoolctl.threadpool_limits(2): assert _core.get_max_threads() == 2`. Add a tiny
binding if none exists.

## P2.11 `install_optimized.sh` flags (T2 across builds)

**Evidence (Verified):**
- `install_optimized.sh:80-90` (macOS) and `:118-120` (Linux) default to
  `-march=native -mtune=native -O3 -ffp-contract=fast` (Linux also adds
  `-funroll-loops -fomit-frame-pointer -fno-strict-aliasing`).
- A binary built on one node can crash with SIGILL on older nodes that share the filesystem.
- With `-ffp-contract=fast`, results also differ between builds. GCC already defaults to `fast` under
  `-std=gnu++17`, so the practical effect is on Clang/macOS.
- (Measured on Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`, "Build configurations compared")
  - **`-march=native` alone gives every gain.** `build_network` is about 1.6x faster, because hnswlib
    (`hnswlib.h:12-17`) picks its AVX / AVX-512 distance kernels at compile time. `run_action` is 12%
    faster.
  - **The other optimized flags only cost time.** They slow Halko by 21%, IRLB by 13% and batch
    correction by 9-15% (see P2.5 for the LTO share).
  - MKL and OpenBLAS were within 4% with the same flags. That was measured on `scale_25k` at 4 threads,
    in single trials, on five steps. It shows MKL is not needed for these steps; it does not show that
    MKL never helps at high thread counts.
  - The run's 200k "MKL against vanilla" rows change compiler flags and BLAS at the same time, so they
    don't isolate MKL.
- (Measured on Linux) **Parity across flags.** With identical golden-fed inputs, `build_network` is T2
  between the `-march=native` and generic builds. Every other step is T1, except `layout`, which is T3
  everywhere off-platform. hnswlib doesn't call BLAS, so the difference comes from the SIMD distance
  kernels, not from MKL.

**Change:**
- Default flags: `-O3`.
- `--native` opts in to `-march=native -mtune=native`, and only those two flags. (Changed on 2026-12-31: on x86_64 also
  `-ffp-contract=off`, because GCC fuses by default; `linux_mkl/P8_LINUX_RESULTS.md`, Finding 3.)
- `--fp-contract-fast` opts in to the contraction flag.
- Drop `-funroll-loops`, `-fomit-frame-pointer` and `-fno-strict-aliasing`, unless a per-flag bisection
  on the P0 harness shows a gain. Keep `-fno-strict-aliasing` if removing it causes a test failure,
  and note the reason in the script.
- Print the final flags.
- Document in README that `--native` builds are machine-specific.
- **Candidate (here or P3): runtime SIMD dispatch for the hnswlib distance kernels.**
  - Use function multiversioning, or `target` attributes with a CPU check. That recovers the 1.6x
    `build_network` gain in portable builds.
  - Parity caveat: the kNN graph then depends on the CPU at runtime, not only on the build flags.
  - Keep `build_network` at `report` in `tolerances.yaml`.
  - Record the selected level in `build_info()` (P2.9) and in the golden manifest fingerprint.

## P2.12 Dead or misleading switches and packaging pins (T0)

**Evidence:**
- (Verified) `LIBACTIONET_ENABLE_NVIDIA_GPU`: `install_optimized.sh:13-20,31,53-58`, and
  `environment-gpu.yml` (header usage line), but no CMake file reads it. `README.md:191` says the flag
  has "no runtime effect".
- (Verified) `README.md:478` advertises `pip install . -C cmake.define.ACTIONET_ENABLE_OPTIMIZED=ON`,
  but nothing consumes `ACTIONET_ENABLE_OPTIMIZED`.
- (Verified) `pyproject.toml:2-6` sets `pybind11>=2.13.0` with no upper bound and lists `numpy>=2.0.0`
  as a build requirement. The bindings use only `pybind11/numpy.h`, which needs no numpy headers.
- (Reported) The build relies on pybind11 3.x behavior.
- (Reported) `environment-gpu.yml` uses `compilers` / `cxx-compiler` unpinned, which resolves to
  GCC 13/14. CUDA 12.2's `nvcc` supports GCC 12 at most.
- (Observed in P0.3) The `dev` extra lacks test dependencies: `psutil`, `pyyaml`, `matplotlib` and
  `lets-plot`. Without the last two, the plotting tests skip silently. PyYAML only arrives
  transitively (anndata, then zarr, then donfig). For now `.github/workflows/tests.yml` installs them
  explicitly.
- (Observed in P0.3) `test_xicor_enrichment` is built but not registered with `add_test`, so `ctest`
  doesn't run it. CI runs the executable directly.
- (Verified on Linux, 2026-12-03) The MKL `_core` has `RUNPATH=$ORIGIN` only (`CMakeLists.txt:45-46`).
  Without the oneAPI environment (`setvars.sh`), `import actionet` fails with
  `ImportError: libiomp5.so`.

**Change:**
- Runtime library paths for non-system BLAS or OpenMP:
  - either append the resolved BLAS and OpenMP library directories to `INSTALL_RPATH` when they are
    outside the implicit system directories (`CMAKE_INSTALL_RPATH_USE_LINK_PATH`) for local builds;
  - or document in README that MKL builds need the oneAPI environment at runtime.
  - Distributed wheels must not embed absolute paths, so the RPATH approach applies only to builds
    from source.
- Remove the GPU flag from `install_optimized.sh` and the README sentence. The CUDA phase re-adds a real
  option.
- Keep `environment-gpu.yml`, but pin `gxx_linux-64=12` / `gcc_linux-64=12` (or `cuda-version` plus a
  compatible compiler), and remove the usage line that mentions the dead flag.
- Replace `README.md:478` with the working `CMAKE_ARGS` / `install_optimized.sh` instructions.
- `pyproject.toml`:
  - pin pybind11 to the major version actually required. Build against 2.13 and 3.x to decide; if
    3.x-only, use `pybind11>=3.0,<4`;
  - remove `numpy` from `[build-system].requires`;
  - add `psutil`, `pyyaml`, `matplotlib` and `lets-plot` to the `dev` extra, then drop the explicit
    installs from `.github/workflows/tests.yml`.
- `src/libactionet/tests/CMakeLists.txt`: register `test_xicor_enrichment` with `add_test`, and
  switch the CI step to `ctest`.

## P2.13 `LIBACTIONET_ENABLE_HDF5=OFF` (T0)

**Evidence:**
- (Verified) The option exists (`src/libactionet/CMakeLists.txt:14`) "so downstream builds may disable
  it", meaning R.
- (Verified) `wp_io.cpp` guards with `LIBACTIONET_NO_HDF5`, but `wp_utils.h:16-17` includes the backed
  operator headers unconditionally.
- (Reported) Building with the option off fails.

**Change:**
- Make the *library* build with OFF; R needs this.
- The Python top-level CMake fails early with a clear message if OFF is requested, since backed
  features are part of the Python API.
- Add a CI job that configures and builds `src/libactionet` alone with OFF (P0.3 workflow).

## P2.14 Point stderr macro at stderr (T0 for data)

**Evidence (Verified):** `src/libactionet/include/libactionet_config.hpp:73-74`: both `stdout_printf`
and `stderr_printf` map to `printf`.

**Change:** `#define stderr_printf(...) fprintf(stderr, __VA_ARGS__)`. This was listed under P6 logging
in the condensed plan, but it lives in the config header that P2 owns. P6 only needs to use it.

## P2.15 (Deferred, do not land in P2) `ARMA_NO_DEBUG` for Release

Today, Armadillo bounds checks are the only thing turning some out-of-bounds reads into exceptions. In
OpenMP regions, those exceptions terminate the process. Do not define `ARMA_NO_DEBUG` until:
- P3 `parallel_for_safe` lands;
- P5 and P6 apply it;
- an audit of `.at()`/`()` hot loops is done.

Track this in `RESULTS.md` as a follow-up with the expected gain, measured on the P0 perf harness.

---

## Validation

```bash
# Build matrix (CI and local)
#   macOS arm64: Accelerate + conda libomp
#   Linux x86_64: GCC + OpenBLAS; GCC + MKL (mkl_rt); Clang + OpenBLAS (optional)
pip install -e ".[dev]" -v -Ccmake.define.CMAKE_EXPORT_COMPILE_COMMANDS=ON
python -c "import actionet; actionet.build_info(print_=True)"
nm -D --defined-only build/*/_core*.so | wc -l          # Linux
nm -gU build/*/_core*.so | wc -l                         # macOS
otool -L build/*/_core*.so || ldd build/*/_core*.so      # one libomp/libgomp, one libhdf5
pytest tests -q -m "not benchmark"
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build-nohdf5 -DLIBACTIONET_ENABLE_HDF5=OFF && cmake --build build-nohdf5 -j)
```

**Tolerance promotions, once CI is green** (with the P2.8 stopgap or item 4):
- The P1 Linux check found that, against the macOS goldens, golden-fed `run_action` is T1 on all four
  Linux builds. `batch_correction` and `imputation` are T1 where the policy is `soft:T2`.
- If the CI xfail list on conda-forge OpenBLAS agrees, promote:
  - `run_action` from `soft:T1` to `T1`;
  - those `batch_correction` and `imputation` items to hard tiers.
- These promotions apply to the golden-fed comparisons only. Unfed, the `batch_correction` A and B
  factors are T3 between builds, because they are not unique when the last components are
  near-degenerate (D14).

## Acceptance

- Every build-matrix entry builds and passes. Goldens hold at T0, or T2 with each moved step recorded.
- One OpenMP runtime and one libhdf5 in the recommended environments, as reported by `build_info()`.
- The exported-symbol count drops to about 1.
- `threadpoolctl` limits are honored.
- `RESULTS.md` records the build-info output for each matrix entry.

## Docs and `DECISIONS.md`

- `DECISIONS.md` "Build / platform" (or a new section):
  - OpenMP and Armadillo configuration propagate to consumers;
  - fixed `ARMA_OPENMP_THREADS`;
  - HDF5 floor and file-locking policy;
  - MKL layer selection at init;
  - `-march=native` is opt-in.
- `README.md`: install section (single libhdf5, the optimized build), GPU sentence, line 478.
- `context/PROJECT_CONTEXT.md`: mention `build_info()` for bug reports.

## Risks

- Making OpenMP `PUBLIC` changes R builds only if R uses the CMake path. Check `ConfigureR.cmake` and
  that R CI still passes.
- `-Wl,--exclude-libs,ALL` hides symbols that a Python-side ctypes user might rely on. None are known.
- MKL layer calls are no-ops if another package initialized MKL first. Detect it and report it; don't
  fail.

## Results

Landed 2026-12-07 on `core-cleanup/p2-build-abi`, tested at parent `680db2b` and libactionet `4e515db`
(followed by the docs-only `ef20cb6` / `208a7fe` and an audit follow-up). Every item
except P2.15 is done; the goldens are T0. Ledger entry, perf tables, symbol counts and the macOS
`build_info()` output: [RESULTS.md](RESULTS.md) ("P2 - Build and ABI hygiene"). The Linux checks are in
[linux_mkl/P2_LINUX_CHECK.md](linux_mkl/P2_LINUX_CHECK.md).

| Item | Status |
|---|---|
| P2.1 OpenMP in binding TUs | Done with deviation (macOS link fix). Checked on Linux 2026-12-07: no `-Wodr`, libgomp found |
| P2.2 Armadillo configuration | Done with deviation (empty-valued defines) |
| P2.3 `ARMA_OPENMP_THREADS` | Done |
| P2.4 Symbol visibility | Done with deviation (3 exported symbols, not 1) |
| P2.5 LTO | Done with deviation (pybind11's LTO flag). Library LTO stays opt-in: neutral on macOS and on Linux (2026-12-07) |
| P2.6 Include directories | Done |
| P2.7 MKL layers | Done with deviation (`LIBACTIONET_INFO_*` properties). Checked with a real `mkl_rt` on Linux 2026-12-07, and after an MKL-linked numpy 2026-12-29 |
| P2.8 HDF5 | Done with deviations (floor check, call sites); item 4 decided 2026-12-07 |
| P2.9 `build_info()` | Done. There is no issue template or `docs/troubleshooting.md`; README asks for the output in bug reports |
| P2.10 Thread-count helper | Done |
| P2.11 `install_optimized.sh` | Done with deviation (no per-flag bisection). Runtime SIMD dispatch for hnswlib moved to P6 (P6.13, decided 2026-12-07) |
| P2.12 Switches and packaging | Done. `test_xicor_enrichment` was already registered with CTest in P1, so only the CI step changed |
| P2.13 `LIBACTIONET_ENABLE_HDF5=OFF` | Done; no library change was needed |
| P2.14 `stderr_printf` | Done |
| P2.15 `ARMA_NO_DEBUG` | Deferred, as planned |

Deviations:
- **pybind11's LTO flag (P2.5).** `pybind11_add_module` adds its own `-flto` unless
  `CMAKE_INTERPROCEDURAL_OPTIMIZATION` is defined, so the top-level CMake defines it as OFF (a user
  value is ignored with a warning) and sets the property per target. On Clang `_core` moved from full
  to thin LTO; goldens unchanged.
- **macOS OpenMP link fix (P2.1).** Not in the plan: when `find_package(OpenMP)` succeeded (for example
  with `-DOpenMP_ROOT`), an inverted condition skipped the link, and the library compiled without
  OpenMP.
- **Empty-valued Armadillo defines (P2.2).** The definitions are `ARMA_BLAS_UNDERSCORE=` and so on,
  because Armadillo's `config.hpp` defines `ARMA_BLAS_UNDERSCORE` without a guard; an empty value makes
  the redefinition identical.
- **3 exported symbols, not 1 (P2.4).** Besides `PyInit__core`, `_core` exports the two lock variables
  of Armadillo's named `omp critical` sections, which visibility flags cannot hide. Reaching 1 needs an
  exported-symbols list, which was not added.
- **`LIBACTIONET_INFO_*` target properties (P2.7, P2.9).** The resolved BLAS and OpenMP values for
  `build_info()` are properties of the `actionet` target instead of cache variables, so they are
  recomputed on every configure.
- **HDF5 floor check (P2.8 item 1).** An explicit version check replaces
  `find_package(HDF5 1.10.7 ...)`, because FindHDF5 module mode and some config packages do not
  enforce a `find_package` version.
- **Extra HDF5 check call sites (P2.8 item 2).** There is no single backed entry point, so the
  once-per-process check is called from the native transfer helpers, backed operator creation, backed
  normalization and checkpointing.
- **No per-flag bisection (P2.11).** `-funroll-loops`, `-fomit-frame-pointer` and
  `-fno-strict-aliasing` were dropped without one. The P1 Linux runs showed the combined flags only
  cost time, and the default build never used them; no test needed `-fno-strict-aliasing`.
- **No `OMP_NUM_THREADS` cap (P2.10).** `get_max_threads()` no longer caps `OMP_NUM_THREADS` at the
  hardware count; the OpenMP runtime's value is used as is.
- **OpenMP driver link flag and Clang `AUTO` (P2.1, audit follow-up).** With `PUBLIC` link options,
  the compiler's `-fopenmp` link flag added its own runtime next to the selected one (GCC with
  `LLVM`, Clang with `AUTO`). The flag is now passed only when the compiler's runtime is the selected
  one, `AUTO` selects LLVM with Clang, and Clang with `GNU` fails at configure. See the RESULTS.md
  entry.

Follow-ups: see "Deferred" and "Pending verification" in the RESULTS.md entry, and the R items in
`src/libactionet/TODO.md`.
