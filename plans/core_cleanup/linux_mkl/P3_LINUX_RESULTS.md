# P3 on Linux: results (2026-12-08)

Results of the P3 Linux check on the P1 and P2 checks' Linux server, for P3 at `3bff51c` (libactionet
`15c871d`), against the P2 tip `ba168ad` (libactionet `e72616c`). The two P3 commits after the gate
(`e930ef7` / `ac56fc5`) change docs only, so the tested code is the gate's.

There is no separate P3 check doc. The check reused the procedure of [P2_LINUX_CHECK.md](P2_LINUX_CHECK.md)
and added P3-specific checks (see [What differed](#what-differed-from-the-p2-procedure)). The R check built
`actionet-r` against P3 in scratch clones.

## Outcome

- **Builds:** all four install and import, in about 60 s each (`cf` 36 s):
  - `openblas`: GCC 13, OpenBLAS, libgomp;
  - `mkl_iomp`: `mkl_rt` with Intel libiomp5, built inside `setvars.sh`;
  - `cf`: conda-forge, GCC 15.3;
  - `p2_openblas`: the P2 tip, as the same-machine baseline and for the perf A/B.
- **Build checks hold.**
  - The OpenMP flag reaches all 12 binding TUs (including the new `wp_debug.cpp`) and all 38 library TUs
    (including `kernels/sparse_kernels.cpp`). The P2 tip has 11/11 and 37/37.
  - Every build log has 0 compiler warnings. A `-Wall -Wextra` syntax-only pass over all 50 TUs finds 0
    warnings in P3 files and 16 elsewhere: in vendored hnswlib, uwot and pcg, and in 7 older library
    sources.
  - The only CMake warning is the known "MKL headers not found" (`mkl_iomp`).
- **The P2 RPATH fix holds end to end (P2 Finding 1).** Without the oneAPI environment, `mkl_iomp` finds
  `libmkl_rt` and `libiomp5` through its RUNPATH. It loads only the real Intel libiomp5, although LLVM's
  `libiomp5.so` symlink is still installed. Threading INTEL and interface LP64 are `applied`.
- **Tests:** `openblas`, `mkl_iomp` and `cf` give identical counts. The failing, xfailed and skipped test
  IDs are exactly P2's.
  - default 905 passed, 1 skipped;
  - native 899 passed + the 6 `native_gap` xfails;
  - python 902 passed + the 3 D13 failures;
  - goldens 17 passed, 3 soft xfails.

  The macOS gate's default count (925) includes the 20 golden tests, which this check runs separately.
- **Parity:** P3 against P2 on this machine is T0 on all 11 golden steps. Forcing T0 against the
  committed goldens fails 9 of 20 tests, with the same output from the P2 tip, so that is drift between the
  macOS capture and Linux, not P3 (Finding 2).
- **C++:** ctest 8/8 with HDF5 and 7/7 without, 0 warnings. `sparse_kernels` and `parallel_safe` also pass
  with `OMP_NUM_THREADS` 48 and 16.
- **Ctrl-C:** `test_parallel_safety.py` passes 8/8 in 5 of 5 runs per build. The uninterrupted calls run
  7.7-17.7x longer than the test needs, so the Mac calibration holds here.
  - The documented latency (0.1-0.2 s) was wrong for ACTION. `build_network` stops about 0.05-0.2 s after
    the signal, and ACTION 0.2-0.7 s, bounded by `ProgressMonitor`'s 500 ms tick. Both are within the
    test's 1 s.
  - The same tick puts a 0.5 s floor under every small ACTION call. Both effects are the same at the P2
    tip (Finding 1; the fix goes to P5).
- **Exported symbols:** 24 in every P3 build, against 8 at the P2 tip. Of the 17 new ones (one of P2's is
  gone), 12 are typeinfo for the function types of three `_debug` bindings, and 5 are libstdc++
  instantiations. Harmless (Finding 3).
- **R:** `actionet-r` (`bfaf1e8`) builds against P3 with its CMake build, and testthat passes (24 tests,
  94 expectations).
  - Smoke outputs are bitwise identical to the pre-P3 tip.
  - `k_max` above the reduction rank gives an R error, where the pre-P3 builds abort R.
  - Both libactionet and the wrappers compile against RcppArmadillo's Armadillo 15.6.2 (see
    [R check](#r-check-actionet-r)).
- **Perf** (see [Performance](#performance)):
  - The 16-thread kernel targets hold for k >= 30 (lowest 52.9x, or 3.3 x threads) and for same-format
    k = 1 (54-63% of the STREAM triad). Cross-format k = 1 reaches 19-32%, as on macOS. All 96 rows are
    bitwise equal to Armadillo.
  - In the P2-versus-P3 A/B no step is slower. Batch correction is 2.1-8.3x faster, and IRLB and Halko up
    to 19% faster. The peaks of the in-memory reductions and batch correction fall to about a third.
  - The harness's own dRSS misses P2's GIL-held copies on Linux, so its Linux figures are not comparable
    with the macOS tables.
- **No P3 bug found.** The doc corrections and follow-ups are in [Follow-ups](#follow-ups).

## Machine and builds

| | |
|---|---|
| Machine | GCP VM (KVM), Intel Xeon Platinum 8581C, 24 cores / 48 threads, 1 NUMA node, 188 GB (same as P1 and P2) |
| OS and toolchain | Ubuntu 24.04, kernel 7.0.0-1018-gcp, GCC 13.3.0, CMake 3.28.3, Python 3.12.3 |
| System libraries | As in P2: OpenBLAS 0.3.26 (pthreads), libhdf5 1.10.10 (serial), oneAPI MKL 2026.1 without headers, `libiomp5` 2026.1. LLVM libomp 18.1.3 and its `/usr/lib/x86_64-linux-gnu/libiomp5.so` symlink are still installed |
| Python packages | numpy 2.5.5, scipy 1.18.1, h5py 3.16.0 (bundles HDF5 2.0.0), anndata 0.13.5; build: scikit-build-core 1.1.2, pybind11 3.1.0 |
| conda-forge environment | A clone of P2's `cf_env`: Python 3.12.16, GCC 15.3.0, OpenBLAS 0.3.34 (pthreads), HDF5 2.2.0, h5py 3.16.0 |
| R | R 4.6.1, RcppArmadillo with Armadillo 15.6.2, oneAPI MKL; `~/.R/Makevars` applies (`-march=native`, `-fopenmp`) |
| Source | P3: `3bff51c`, libactionet `15c871d`. P2 tip: `ba168ad`, libactionet `e72616c`. `build_info()` reports all four as clean |

All Python builds are Release `-O3 -DNDEBUG`, default `march`, with LTO on `_core`.

| Build | Source | Compiler | CMake arguments | BLAS / LAPACK | OpenMP (loaded) |
|---|---|---|---|---|---|
| `openblas` | P3 | GCC 13 | `-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU` | OpenBLAS | libgomp |
| `mkl_iomp` | P3 | GCC 13 | `-DBLA_VENDOR=Intel10_64_dyn -DLIBACTIONET_OPENMP_RUNTIME=INTEL`, built inside `setvars.sh` | `mkl_rt` | Intel libiomp5, without the oneAPI environment |
| `cf` | P3 | conda GCC 15 | `CMAKE_PREFIX_PATH=$CONDA_PREFIX` (environment), `-DBLA_VENDOR=OpenBLAS -DLIBACTIONET_OPENMP_RUNTIME=GNU` | conda-forge OpenBLAS | conda libgomp |
| `p2_openblas` | P2 tip | GCC 13 | as `openblas` | OpenBLAS | libgomp |

The standalone libactionet C++ builds (`cpp_hdf5_ON`, `cpp_hdf5_OFF`) use the P3 source with tests on. The
R builds are described in [R check](#r-check-actionet-r).

## What differed from the P2 procedure

- **No check doc.** The scripts are P2's, adapted, in `results/scripts/` (`s2`-`s9`). Every step ran
  through `run_clean.sh` (`env -i` with a fixed `PATH`), so the oneAPI environment of the login shell never
  applied. The MKL build sourced `setvars.sh` inside the build step only.
- **Fewer builds.** P3 adds sources and tests but no build options, so only `openblas`, `mkl_iomp` and
  `cf` were built from P3. `mkl_gomp`, the Clang and libomp builds, `gcc_llvm` and `openblas_liblto`
  were not rebuilt. `p2_openblas` is new. The three venv builds ran in parallel.
- **Sections not rerun.** P2 section 5's `not_applied` and `skipped_env` runs (only the import-time layer
  check ran), section 6's configure checks (ILP64, mismatched MKL threading, Clang with GNU), and section 9
  (library-LTO gate).
- **Extra checks.**
  - P3 against P2: a fresh synthetic capture classified against the P2 Linux check's capture
    (`f684536` / `9ff1f8f`; the P2 tip adds only CMake changes to it).
  - Forced T0 against the committed goldens, with the P3 builds and the P2 tip.
  - A `-Wall -Wextra` syntax-only pass over all 50 TUs. P3 files: `include/core/`, `include/kernels/`,
    `src/kernels/`, `wp_utils*`, `wp_to_dict.hpp` and `wp_debug.cpp`.
  - ctest's `sparse_kernels` and `parallel_safe` with `OMP_NUM_THREADS` 48 and 16.
  - Ctrl-C calibration: uninterrupted times at the tests' inputs, latency against the interrupt delay,
    and small-call times at P3 and the P2 tip.
  - The R check.
  - Perf: `bench_sparse_kernels` at 1-48 threads, and a P2-versus-P3 `perf_baseline.py` A/B in place of
    P2's library-LTO gate.
- **conda-forge.** P2's `cf_env` was cloned (offline) so that P2's install stays intact. As in P2, the
  legs ran without `HDF5_USE_FILE_LOCKING`.
- **Paths.** `$WORK=/data/actionet_p3_linux_check/work` and `$OUT=/data/actionet_p3_linux_check/results`.
- **Machine load.** The R check ran at the same time as the Python test legs (08:04-08:24), so its timings
  are indicative. The Ctrl-C calibration ran afterwards. The perf runs came after all the functional
  checks, one at a time, from 08:38 to 10:53 (see [Performance](#performance)).

## Results against the expected table

The expectations are P2's, adapted to P3.

| Check | Expected | Result |
|---|---|---|
| Install | Every build succeeds and `import actionet` works without the oneAPI environment | All four, about 60 s each (`cf` 36 s) |
| OpenMP flag (`check_*.txt`) | Binding TUs 12/12 (with `wp_debug.cpp`) and library TUs 38/38 (with `kernels/sparse_kernels.cpp`) | 12/12 and 38/38 in the three P3 builds; the P2 tip 11/11 and 37/37 |
| Compiler warnings | 0 | 0 in every build log. `-Wall -Wextra`: 0 in P3 files, 16 unique elsewhere |
| CMake warnings | Only known ones | Only "MKL headers not found at /opt/intel/oneapi/mkl/2026.1/include" (`mkl_iomp`) |
| Exported symbols | As P2 (7-8 with GCC), no GNU unique | 24 in every P3 build, 8 at the P2 tip; 0 GNU unique. Above P2; see [Finding 3](#3-exported-symbols-24-p2-tip-8) |
| MKL RUNPATH and runtime | The oneAPI MKL and compiler directories in the RUNPATH; the real libiomp5 loads without the oneAPI environment (P2 fix) | `$ORIGIN:/opt/intel/oneapi/mkl/2026.1/lib:/usr/lib/x86_64-linux-gnu/hdf5/serial:/opt/intel/oneapi/compiler/2026.1/lib`. Only `/opt/intel/oneapi/compiler/2026.1/lib/libiomp5.so` loads. `LD_DEBUG` shows `libmkl_rt.so.3` and `libiomp5.so` searched through the RUNPATH |
| Loaded libraries | One OpenMP runtime; two libhdf5 with pip h5py, one in `cf` | As expected. The OpenBLAS builds load only libgomp |
| MKL layers | INTEL and LP64 `applied`; others `None` | As expected |
| C++ tests | ctest passes with HDF5 on and off | 8/8 (on) and 7/7 (off, without `h5ad_matrix_io`), 0 warnings. `sparse_kernels` and `parallel_safe` pass with `OMP_NUM_THREADS` 48 and 16 |
| Test legs | P2's failures, xfails and skips, and nothing else | Same IDs as P2 in every leg and build (see [Tests](#tests)) |
| Goldens | 17 passed, 3 soft xfails (P2 on Linux) | As expected in all three P3 builds |
| P3 vs P2 | T0 on all 11 steps | T0 on all 11 |
| conda-forge | One libhdf5 equal to h5py's; legs pass without `HDF5_USE_FILE_LOCKING` | One libhdf5 (2.2.0 = `h5py_hdf5_version`); legs pass |
| Ctrl-C | `test_parallel_safety.py` passes reliably; uninterrupted calls well above the test's 1.3 s limit | 8/8 in 5/5 runs per build (6.5-6.7 s); margins 7.7-17.7x (see [Finding 1](#1-ctrl-c-latency-progressmonitors-500-ms-tick)) |
| 16-thread kernel target | At least 0.6 x threads for k >= 30; 50% of STREAM at k = 1 | k >= 30: met, lowest 52.9x (3.3 x threads). k = 1: met by the same-format products (CSR `A X` 63%, CSC `A^T X` 54%), not by cross-format (19-21% and 30-32%), as on macOS. All 96 rows T0 (see [Performance](#performance)) |
| R CMake build | `actionet-r` installs against P3 and its tests pass | Installs, 0 compiler warnings; 24 tests and 94 expectations pass (see [R check](#r-check-actionet-r)) |

## Findings

### 1. Ctrl-C latency: `ProgressMonitor`'s 500 ms tick

The P3 docs said Ctrl-C stops the pilot calls 0.1-0.2 s after the signal. On this machine that holds for
`build_network`, but not for ACTION. All the measured latencies are within the test's 1 s.

Uninterrupted times at the tests' inputs, and the latency at the tests' 0.3 s interrupt
(`ctrlc_margin_openblas.txt`). The test interrupts at 0.3 s and allows 1.0 s of latency, so a call that
ignored the signal would still pass if it finished within 1.3 s. The margin is the median over 1.3 s.

| Call (test input, `thread_no=2`) | Uninterrupted s (min / median / max) | Margin | Latency s |
|---|---|---|---|
| `spin_parallel(seconds=10, n_threads=4)` | 10.00 / 10.00 / 10.00 | 7.7x | 0.102 |
| `decomp_action` (1000 x 30, k 2-30) | 21.52 / 23.01 / 23.52 | 17.7x | 0.203 |
| `run_action` (1000 x 30, k 2-30) | 20.54 / 22.04 / 23.04 | 17.0x | 0.210 |
| `build_network` k*nn (n = 20,000, k = 10) | 19.49 / 19.80 / 19.90 | 15.2x | 0.102 |
| `build_network` knn (n = 40,000, k = 10) | 16.64 / 17.02 / 17.65 | 13.1x | 0.102 |

The Mac calibration (`thread_no=2`) holds here: the ACTION calls take 22-23 s on this machine against
about 13 s on the Mac, and `build_network` 17-20 s against 6-7.5 s.

Latency against the interrupt delay (`ctrlc_phase_openblas.txt`):

| Interrupt delay (s) | 0.30 | 0.45 | 0.55 | 0.70 | 0.85 | 1.05 | 2.02 |
|---|---|---|---|---|---|---|---|
| `decomp_action` latency (s) | 0.206 | 0.555 | 0.456 | 0.306 | 0.656 | 0.455 | 0.486 |
| `build_network` knn latency (s) | 0.104 | 0.152 | 0.052 | 0.103 | 0.152 | 0.153 | 0.184 |

- **Cause.** `decompACTION` runs a `ProgressMonitor` (`utils_internal/utils_parallel.hpp`, unchanged in
  P3) during its k-loop. Its thread sleeps in fixed 500 ms slices between progress prints. When the loop
  ends, normally or through `Cancelled`, `stop()` (or the destructor during unwinding) joins that thread,
  which notices only at the end of its current slice. So the call returns at the first 500 ms tick after
  the loop exits.
- **The test always sees the best case.** With the 0.3 s delay the loop exits before the first tick at
  0.5 s, which gives 0.2 s. Other delays give up to 0.66 s.
- **`build_network`** has no progress monitor, so only the cancellation poll (at most every 200 ms)
  sets its latency: 0.05-0.18 s. `spin_parallel`: 0.10 s.
- **The same tick is a 0.5 s floor under every small ACTION call.** `decomp_action` and `run_action` on a
  40 x 5 input (k 2-4) take 0.50 s at `thread_no` 1 and 2, identically at P3 and the P2 tip
  (`small_call_p2_vs_p3.txt`). The R smoke's `runACTION` takes 0.51 s, and 1.00 s at one thread.
- **Corrected docs:** `build_network` about 0.05-0.2 s; ACTION 0.2-0.7 s, bounded by the 500 ms tick; all
  within the 1 s acceptance. The correction is in the RESULTS.md P3 entry, the P3 Results and
  `context/DECISIONS.md`. The libactionet `DECISIONS.md` entry gives no latency, so it needed none.
- **Fix (P5).** Wake the monitor thread on `stop()`, for example with a condition variable and
  `wait_for` instead of `sleep_for`. That removes the 0.5 s floor and brings ACTION's latency to the
  poll's. Routed to P5.2 as evidence.

### 2. Forced T0 against the committed goldens holds only on macOS

The P3 gate says forcing `ACTIONET_GOLDEN_TIER=T0` gives 20/20, which confirms T0 for every step. That holds
on the capture platform (macOS) only.

With forced T0 against the committed goldens, `openblas` and `mkl_iomp` both give 9 failed, 11 passed, at
the same tiers. The P2 tip's `openblas` build gives the same output as P3's, every tier and difference
included; only the progress lines and the timing differ between the logs. `mkl_iomp` differs from
`openblas` only in the size of some T1 differences.

| Step | Tier against the committed goldens | Limiting items |
|---|---|---|
| `reduce_kernel` | T3 | Halko `S_r`, `U` and `sigma` (sigma within 3.3%); IRLB is T1 |
| `reduce_kernel_backed` | T3 | Halko, CSC and CSR |
| `colors` | T3 | `colors_fixed`; `colors_layout` is T1 |
| `build_network` | T2 | Edge sets identical (Jaccard 1), weights within 3.6e-6 |
| `run_action`, `centrality`, `diffusion`, `batch_correction`, `imputation` | T1 | Absolute differences up to 4.1e-12 (`run_action` `C_stacked`) |
| `layout`, `subset_backed` | T0 | |

So this is drift between the macOS capture and Linux, not P3. The portable-mode soft xfails (Halko and
`colors_fixed`) are the T3 items. On Linux, P3-versus-P2 parity comes from the same-machine classification
(`classify_p3_vs_p2_openblas.txt`): T0 on all 11 steps, including `batch_correction`. The golden-harness
follow-up (make exact mode usable) is already listed in the P3 entry.

### 3. Exported symbols: 24 (P2 tip 8)

`openblas` and `mkl_iomp` (`cf` has `std::__cxx11::basic_string::_M_construct<true>` instead of
`std::piecewise_construct`):

```text
T PyInit__core
T std::vector<float>::_M_default_append(unsigned long)
T std::vector<int>::_M_default_append(unsigned long)
R std::piecewise_construct
D typeinfo for double (double, int)
D typeinfo for void (int)
D typeinfo for void (int, long, long)
D typeinfo for double (*)(double, int)
D typeinfo for void (*)(int)
D typeinfo for void (*)(int, long, long)
D typeinfo for std::_Mutex_base<(__gnu_cxx::_Lock_policy)2>
D typeinfo for std::_Sp_counted_base<(__gnu_cxx::_Lock_policy)2>
D typeinfo for std::_Sp_make_shared_tag
R typeinfo name for ... (the 9 typeinfo symbols above)
R std::_Sp_make_shared_tag::_S_ti()::__tag
T std::once_flag::_Prepare_execution::_Prepare_execution<... pybind11::gil_safe_call_once_and_store<npy_api> ...>
```

- **Against the P2 tip (8).** P2's `std::vector<unsigned long>::reserve` is gone, and 17 symbols are new:
  - 12 are typeinfo and typeinfo names for `void(int)`, `void(int, long, long)`, `double(double, int)`
    and the matching pointer types. They come from the three plain function-pointer bindings in
    `wp_debug.cpp` (`cancel_in_parallel`, `throw_in_parallel` and `spin_parallel`). pybind11 records the
    function type, and the typeinfo of a signature with only builtin types keeps default visibility
    under `-fvisibility=hidden`.
  - 5 are libstdc++ `std::` instantiations: the three `_Sp_make_shared_tag` symbols from
    `std::make_shared` (in `wp_utils.cpp` and `wp_debug.cpp`), and two `vector::_M_default_append`.
- **Impact.** None: Python loads extensions with `RTLD_LOCAL`.
- **Remaining work.** The deferred exported-symbols list (a version script exporting only
  `PyInit__core`) would remove them. The data point is added to that item (RESULTS.md, P2 "Deferred").

## Tests

| Build | Default engine | Native engine | Python engine | Goldens |
|---|---|---|---|---|
| `openblas` | 905 passed, 1 skipped | 899 passed, 6 xfailed, 1 skipped | 902 passed, 3 failed, 1 skipped | 17 passed, 3 xfailed |
| `mkl_iomp` | 905 passed, 1 skipped | 899 passed, 6 xfailed, 1 skipped | 902 passed, 3 failed, 1 skipped | 17 passed, 3 xfailed |
| `cf` | 905 passed, 1 skipped | 899 passed, 6 xfailed, 1 skipped | 902 passed, 3 failed, 1 skipped | 17 passed, 3 xfailed |
| `p2_openblas` | 789 passed, 1 skipped (= P2) | not run | not run | forced T0 only (Finding 2) |

- **Same IDs as P2.** `s7c_sets.out` compares each leg's failed, xfailed and skipped tests with the P2
  Linux check's logs; they match in every leg and build.
- **Python-engine failures.** The 3 known D13 failures:
  - `test_backed_preprocessing_csr_and_csc[csc-None-23]` and
    `test_normalize_layer_added_backed_csc_preserves_destination_orientation[None-26]` (CSC rewritten as
    CSR);
  - `test_native_backed_subset_preserves_duplicates_and_large_integers[dense]`.
- **Native xfails.** The 6 `native_gap` cases.
- **Skip.** The opt-in OpenBLAS timing smoke test.
- **Golden xfails.** The soft items, as in P2: `synthetic_small/reduce_kernel` (3 items) and
  `synthetic_backed/reduce_kernel_backed` (6 items), both Halko; `synthetic_small/colors` (1 item).
- **Counts against macOS.** The macOS gate has default 925, native 919 and python 920 + 2 xfails, with
  the 20 golden tests included. Here the legs leave out `tests/core_cleanup`, which runs separately:
  905 + 20, 899 + 20 and 902 + 20.
- **Suite duration.** 70-77 s per leg (`openblas`), 58-62 s (`mkl_iomp`) and 66-68 s (`cf`). The R check
  ran at the same time.
- **Parallel safety.** `test_parallel_safety.py` 8 passed in each of 5 runs per build, 6.46-6.66 s.

## R check (`actionet-r`)

Setup:
- `actionet-r` `dev` at `bfaf1e8`, in three scratch clones under `r_check/`, with different libactionet
  commits. The user's repos were not touched.

  | Clone | libactionet |
  |---|---|
  | `actionet-r` | P3, `15c871d` |
  | `actionet-r-p2` | `e72616c` (the pre-P3 tip) |
  | `actionet-r-base` | `d7a9e91` (what `actionet-r` pins) |

- Each was installed into its own library with
  `env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 R CMD INSTALL --preclean -l <lib>`.
  The package's `configure` builds libactionet with CMake into a static archive: that is the R CMake
  build that P3 left unverified.
- `~/.R/Makevars` applies: libactionet compiles with `-march=native -O3 -ffp-contract=fast -funroll-loops
  ... -fopenmp`, with HDF5 off. BLAS is MKL.

Results:
- **Build.** All three install, with 0 compiler warnings. The `-Wall -Wextra` pass finds nothing in P3
  files. Its warnings are in Rcpp's headers and `RcppExports.cpp` (`-Wcast-function-type`), in vendored
  code, and in the same older library sources as the Python pass.
- **Armadillo 15.6.2.** libactionet and the wrappers both use RcppArmadillo's Armadillo 15.6.2. The bundled
  15.2.3 is never used, although it is first on the wrapper include path.
  - So P3's code compiles with 15.6.2 too, including the sparse kernels and the views in
    `core/views_arma.hpp` that rely on Armadillo's internal sparse storage (`to_sp_mat`'s contract).
  - The kernel-backed batch correction gives the same bits as the pre-P3 tip with it (below).
- **testthat.** 24 tests and 94 expectations pass, in all three builds.
- **Smoke** (`scripts/smoke.R`; 900 cells x 600 genes, 3 batches).
  - It covers reduction (sparse and dense), batch and basal orthogonalization (sparse and dense),
    `runACTION`, `buildNetwork` (k*nn and knn), UMAP layout, coreness, archetype centrality and feature
    stats.
  - Every output is bitwise identical between P3 and `e72616c` (`compare_smoke.txt`).
  - `d7a9e91` differs from batch correction on, identically against both newer builds. That is the
    documented pre-P3 batch-correction change (the `orthogonalizeBatchEffect()` item in
    `src/libactionet/TODO.md`).
- **`k_max` above the reduction rank** (`scripts/kmax.R`: `C_runACTION` with `k_max = 10` on a 5-column
  reduction, `thread_no = 2`).
  - P3: an R error (`std::logic_error`, "copy into submatrix: incompatible matrix dimensions: 300x9 and
    300x5"). The session survives and runs the next call.
  - `d7a9e91` and `e72616c` abort R (exit 134: "terminate called after throwing an instance of
    'std::logic_error'").
  - It needs a constructed input: every cell lies on one axis, with a value that is a multiple of 1/16, so
    SPA's residual is exactly 0 after 5 picks.
- **Threads** (`scripts/threads.R`: sparse batch correction on 60,000 x 4,000 with 5% nonzeros and 30
  components, 3 runs each).
  - `OMP_NUM_THREADS` is respected: 3 live threads at 2, 49 when it is unset.
  - With 40 batches, P3 is 1.7-2.1x faster than `e72616c` at every thread count. Extra threads barely
    change its wall time (CPU/elapsed 1.0-2.1): single-threaded copies and the dense update dominate,
    which is P7's territory.

    | `OMP_NUM_THREADS` | `e72616c` median s | P3 median s | `e72616c` / P3 |
    |---|---|---|---|
    | 1 | 5.17 | 3.05 | 1.70 |
    | 2 | 5.85 | 2.99 | 1.96 |
    | 8 | 5.81 | 2.83 | 2.06 |
    | unset (48) | 5.76 | 3.00 | 1.92 |

  - With 4 batches, P3 takes 0.32-0.33 s at every setting, and `e72616c` 0.31-0.36 s (0.69 s with
    `OMP_NUM_THREADS` unset).
  - Results differ between thread counts, as before P3: singular-vector sign flips from MKL. With
    `MKL_NUM_THREADS=1` they are identical.
- **Suggestions** (none blocks P3):
  - `decompACTION` clamps `k_max` to `S_r.n_cols`. In its internal orientation that is the number of
    cells, not the reduction dimension. P5.1 should clamp to the reduction dimension. Until then,
    `actionet-r`'s `runACTION` could cap `k_max` at `ncol(S_r)`.
  - R's batch correction has no thread-count argument; only `OMP_NUM_THREADS` limits it.
  - The libactionet `TODO.md` item about `actionet-r`'s vendored `uwot_actionet.cpp` calling the global
    `get_max_threads()` is stale. `actionet-r` has no such file or call outside the submodule, and
    libactionet's own `uwot_actionet.cpp` calls `actionet::get_max_threads()`. Removing the deprecated
    alias doesn't affect R.
  - Pre-existing build items:
    - CMake detects MKL as `mkl_intel_lp64` with `mkl_sequential` (R's BLAS list is empty, so it falls
      back to system detection), while the package links `mkl_gf_lp64` with `mkl_gnu_thread`;
    - libactionet compiles with `-march=native`, while the wrappers' compile line ends with
      `-march=x86-64`;
    - tiny inputs are slower with all 48 threads than with 1-2 in every version (P3 smoke
      `reduceKernel_sparse`: 0.85 s, against 0.07 s at 1 thread and 0.03 s at 2).

## Performance

The perf runs came after all the functional checks, one at a time, from 08:38 to 10:53 (`results/perf/`):
the kernel benchmark and its rechecks until 08:57, the `scale_25k` A/B until 09:35, and the `scale_200k`
A/B until 10:53.

**Conditions.**
- Foreign load was about 0.3 of a core throughout: two R language servers, Cursor processes with brief
  spikes, and `otelopscol` (the `*.load` and `load.txt` snapshots). No swap is configured, and 177 of the
  188 GB were available.
- Threads are unpinned (no `OMP_PROC_BIND` or `OMP_PLACES`: libgomp's defaults, as in the Python harness).
  Transparent hugepages are `madvise` only, so every buffer uses 4K pages.

### Sparse kernel benchmark

`bench_sparse_kernels` from `cpp_hdf5_ON` (GCC 13, libgomp), on P3.4's shape: 200k x 30k with 1e8
nonzeros, u64 indices, k = 1, 30, 60 and 128, at 1, 4, 8, 16, 24 and 48 threads, `--reps 3 --arma-reps 1`
(`s10_perf_bench.sh`; `bench_sparse_kernels_linux.txt`, tables in `bench_summary.md`).

- **T0:** all 96 rows are bitwise equal to Armadillo.
- **STREAM triad** (built into the benchmark), median of six processes: 13 / 50 / 101 / 189 / 250 / 264
  GB/s at 1 / 4 / 8 / 16 / 24 / 48 threads (`bench_k1_variability.md`).
  - The main run's 48-thread triad read 130 GB/s, which the five later processes contradict (258-270
    GB/s). The main run's own 48-thread %STREAM column is therefore about 2x too high.
  - All percentages here are of the six-process medians.

Speedups over Armadillo at 16 / 24 / 48 threads, and the k = 1 bandwidth (main run):

| Product | Formats | k = 1 | k = 1 GB/s (% of STREAM) | k = 30 | k = 60 | k = 128 |
|---|---|---|---|---|---|---|
| CSR `A X` | same | 0.9 / 0.9 / 1.1x | 119 (63%) / 172 (69%) / 263 (100%) | 53 / 80 / 91x | 58 / 83 / 100x | 123 / 179 / 182x |
| CSR `A^T X` | cross | 4.5 / 4.9 / 4.4x | 37 (19%) / 40 (16%) / 36 (13%) | 114 / 141 / 129x | 122 / 161 / 163x | 188 / 209 / 291x |
| CSC `A X` | cross | 9.3 / 11.4 / 14.0x | 56 (30%) / 69 (27%) / 85 (32%) | 141 / 194 / 188x | 232 / 330 / 318x | 510 / 717 / 722x |
| CSC `A^T X` | same | 0.9 / 0.9 / 1.1x | 102 (54%) / 147 (59%) / 224 (85%) | 61 / 85 / 91x | 103 / 146 / 161x | 226 / 320 / 329x |

- **Same-format k = 1 is about as fast as Armadillo (0.8-1.1x at every thread count).** Its baseline is
  Armadillo's transposed product, which uses OpenMP at k = 1, so the benchmark times it at every thread
  count. Every other baseline is serial.
- **1-8 threads:** same-format k = 1 runs at 50-62% of the triad. For k >= 30 the speedups are 3.9-37x at
  1 thread and 27-268x at 8.
- **`--index i32`** at 16 threads (`bench_sparse_kernels_linux_i32_t16*.txt`, two runs). It moves fewer
  bytes: it is 7-12% faster than u64 at k = 1 (9-16% in the rerun), with no consistent difference at
  k >= 30. Both runs' own triads were perturbed (110 and 174 GB/s), so their %STREAM columns are too high.

Targets at 16 threads:

| Target | Result |
|---|---|
| At least 0.6 x threads (9.6x) for k >= 30 | Met. The lowest is 52.9x (CSR `A X`, k = 30), or 3.3 x threads. It is met at every other thread count too: the lowest is 1.9 x threads, at 48 |
| At least 50% of the STREAM triad at k = 1, same format | Met: CSR `A X` 63% (59-64% over the six processes), CSC `A^T X` 54% (38-54%; one process measured 37-39% at every thread count) |
| The same, cross format | Not met, as on macOS: CSR `A^T X` 19-21%, CSC `A X` 30-32% |

**Cross-format k = 1 scaling** (main run, GB/s and % of the triad):

| Product | 4 threads | 8 | 16 | 24 | 48 |
|---|---|---|---|---|---|
| CSC `A X` | 26.6 (53%) | 42.0 (42%) | 56.2 (30%) | 68.8 (27%) | 85.0 (32%) |
| CSR `A^T X` | 14.9 (30%) | 23.1 (23%) | 36.5 (19%) | 39.8 (16%) | 35.5 (13%) |

- On macOS, cross-format k = 1 stopped scaling after about 8 threads. Here both products keep gaining
  bandwidth up to 16 threads, and CSC `A X` up to 48. So macOS's stop was partly its efficiency cores.
- But their share of the triad falls as threads are added. CSR `A^T X` gains little from 16 to 24 threads
  (39.2 to 39.9 GB/s in the six-process medians) and drops at 48. The ceiling is the algorithm:
  - at k = 1 each thread gets one chunk of output rows, and every chunk rescans all the outer slices;
  - CSR `A^T X` has about 500 nonzeros per row (its outer slice), so a chunk finds about 31 per row at 16
    threads and 10 at 48, while the per-chunk cursor setup grows with the thread count (48 x 200,000
    cursors, about 77 MB, at 48 threads);
  - CSC `A X` has about 3,300 nonzeros per column, so a chunk still finds about 70 per column at 48
    threads.
- This supports P4.6's choice between a cached transposed copy, which turns these into same-format
  products (54-63% of the triad at 16 threads), and the scatter fallback. Added to P4.6's evidence.

### P2-versus-P3 A/B (`perf_baseline.py`)

`p2_openblas` (the P2 tip) against `openblas` (P3), in one session on the same prepared inputs
(`s11_perf_ab.sh`; tables in `ab_scale25k.md` and `ab_scale200k.md`, from `ab_gate.py`):
- `scale_25k`: 3 rounds in alternating order, 1 trial each, at 4, 16 and 48 threads ("all"), with the
  steps of the macOS P3 table;
- `scale_200k`: 2 rounds at 4 and 48 threads, `reduce_kernel` and `batch_correction` only;
- the gate rule is P2's: "slower" if P3's median is more than 3% above P2's and the ranges don't overlap,
  and "faster" the other way round.

P3/P2 median wall-time ratios:

| Step | `scale_25k`, 4 / 16 / 48 threads | `scale_200k`, 4 / 48 threads | Wall P2 -> P3 s (25k at 16; 200k at 48) |
|---|---|---|---|
| `batch_correction` vanilla | 0.235 / 0.132 / 0.141 | 0.229 / 0.121 | 5.10 -> 0.68; 41.0 -> 4.95 |
| `batch_correction` grouped | 0.460 / 0.382 / 0.387 | 0.477 / 0.415 | 6.73 -> 2.57; 56.7 -> 23.5 |
| `reduce_kernel` IRLB | 0.868 / 0.811 / 0.865 | 0.977 / 0.903 | 13.2 -> 10.7; 103.7 -> 93.7 |
| `reduce_kernel` Halko | 0.953 / 0.973 / 0.971 | 0.958 / 0.900 | 34.2 -> 33.3; 312 -> 281 |
| `reduce_kernel` normalize (numpy and scipy only) | 0.917 / 1.022 / 1.064 | 0.957 / 0.978 | 0.61 -> 0.62; 4.83 -> 4.72 |
| `run_action` | 0.981 / 1.000 / 0.980 | - | 21.9 -> 21.9 |
| `build_network` k*nn | 1.011 / 0.987 / 0.994 | - | 6.38 -> 6.29 |
| `build_network` knn k = 30 | 0.992 / 0.964 / 0.990 | - | 1.98 -> 1.91 |

- **No step is slower anywhere.**
  - Batch correction is faster everywhere, and IRLB everywhere except at 200k and 4 threads.
  - Halko is "same" at 25k and faster at 200k.
  - `run_action` and `build_network` k*nn are the same; knn is faster only at 16 threads.
  - Normalize, which runs only numpy and scipy, is "faster" at 4 threads in both datasets and the same
    elsewhere. That is run-to-run variation.
- **Batch correction:** vanilla is 4.3-8.3x faster, and grouped 2.1-2.6x, through the kernel-backed
  `SparseMatrixOperator`. On macOS, vanilla was 3.7x and 4.7x faster at 25k (4 and 14 threads).
- **Reductions:**
  - IRLB takes 13-19% less time at 25k and 2-10% less at 200k. Halko takes 3-5% less at 25k and 4-10%
    less at 200k.
  - Halko's sparse products are still Armadillo's serial ones (P4.6), so it does not scale: 32-33 s at
    every thread count at 25k.
  - As at P2, IRLB is slower at 48 threads than at 16 (25k: 15.2 s against 10.7 s).

Peak memory above the pre-call RSS, MB, medians, P2 -> P3. "Parent" is the child's peak RSS, polled by
the parent every 100 ms, minus the pre-call RSS. "In-child" is the harness's own `peak_rss_mb` (see the
measurement finding below):

| Step | `scale_25k`, parent | `scale_25k`, in-child | `scale_200k`, parent | `scale_200k`, in-child |
|---|---|---|---|---|
| `batch_correction`; `reduce_kernel` IRLB and Halko | 3241-3365 -> 1084-1140 | 1130-1267 -> 1084-1152 | 26880-27045 -> 8520-8802 (Halko at 48 threads: 10116) | 10200-10390 -> 8537-8820 (Halko at 48 threads: 10124) |
| `run_action`, 4 / 16 / 48 threads | 328 / 541 / 698 -> 400 / 542 / 703 | 383 / 541 / 698 -> 397 / 541 / 703 | - | - |
| `reduce_kernel` normalize | 1300 -> 1163-1300 | 1300 -> 1300 | 10389 -> 10389 | 10389 -> 10389 |

- **P3 cuts the peak of the in-memory reductions and batch correction to about a third**, from about 3.3
  to 1.1 GB at 25k and from 26.9 to 8.7 GB at 200k, by the parent's poll. On macOS it was 3451 -> 1112 MB
  for IRLB at 25k.
- `run_action` and `build_network` are unchanged.

**Measurement finding: the harness's dRSS misses memory allocated under the GIL.**
- `perf_baseline.py`'s dRSS (`peak_rss_mb`) comes from `benchmark_support.StageProfiler`: a Python
  thread in the child samples the RSS every 50 ms. It needs the GIL, so it can't sample while a binding
  holds it.
- P2's sparse conversion makes 4-5 copies of each sparse input while holding the GIL (P3.5's evidence).
  On Linux the sampler misses them: it reads 1.1-1.3 GB for P2 at 25k and 10.2-10.4 GB at 200k, against
  3.2-3.4 GB and 26.9-27.0 GB from the parent's poll. P3 converts once, with the GIL released, so the two
  columns agree for P3.
- The macOS figures come from the same in-child column: `BASELINE.md`, `P2_build_perf.md`, and the
  RESULTS.md P2 and P3 tables (IRLB 3451 -> 1112 MB at 25k).
  - `perf_baseline.py`'s `summary.md` reports `peak_rss_mb`, and `BASELINE.md` describes its dRSS as
    "sampled every 50 ms".
  - On macOS that column did see P2's copies. Why it does there and not on Linux was not investigated.
- So Linux `peak_rss_mb` figures understate the peak of steps that allocate under the GIL, and are not
  comparable with the macOS tables. That includes the P2 Linux check's library-LTO table (1.1-1.3 GB for
  the in-memory reductions and batch correction).
- The parent column has limits too:
  - it covers the child's whole life, so it is an upper bound for the call;
  - its 100 ms poll can miss short peaks (P2 `run_action` at 4 threads: 328 MB parent, 383 MB in-child).
- Follow-up: measure dRSS from the child's `getrusage` `ru_maxrss` or the parent's poll
  (`tests/core_cleanup/README.md`; P3 follow-ups).

## Follow-ups

| Item | Where |
|---|---|
| Correct the Ctrl-C latency claim (0.1-0.2 s) | Done: RESULTS.md P3 entry, P3 Results, `context/DECISIONS.md` (the libactionet entry gives no latency) |
| Wake `ProgressMonitor`'s thread on `stop()`; removes the 0.5 s floor and most of ACTION's Ctrl-C latency | P5.2 (evidence) |
| Clamp `k_max` to the reduction dimension in `decompACTION` (it clamps to the number of cells) | P5.1 (evidence) |
| `actionet-r`: cap `k_max` at `ncol(S_r)` until P5.1; batch correction has no thread-count argument | `src/libactionet/TODO.md` |
| The deprecated global `get_max_threads()` alias has no caller in `actionet-r` | `src/libactionet/TODO.md` (the removal stays for a later phase) |
| 24 exported symbols; a version script exporting only `PyInit__core` | P2 deferred item (RESULTS.md, P2 "Deferred") |
| Forced T0 against the committed goldens holds only on macOS | Noted in the RESULTS.md P3 entry; the golden-harness item is already deferred |
| R build: MKL variant detected differently from the one linked; different `-march` for wrappers and library; tiny inputs slow at 48 threads | Not assigned (pre-existing, `actionet-r` build) |
| Cross-format k = 1 keeps scaling past 8 threads but is capped by the per-chunk rescan; data for the cached-transpose or scatter choice | P4.6 (evidence) |
| The harness's dRSS (`peak_rss_mb`) misses memory allocated under the GIL; measure with `ru_maxrss` or the parent's poll. Linux `peak_rss_mb` figures are not comparable with the macOS tables | `tests/core_cleanup/README.md`; P3 follow-ups (P3 Results, RESULTS.md P3 "Deferred") |

## Raw results

Everything is in `/data/actionet_p3_linux_check/` on the Linux server:

- **`results/`:**
  - `SUMMARY.txt`;
  - build logs, `pip freeze` and the `check_*`, `build_info_*` and `runtime_*` outputs;
    `ld_debug_mkl_iomp.txt`;
  - the `-Wall -Wextra` pass (`wall_wextra_openblas.log`, `s4b_wall.out`);
  - the C++ logs (`cpp_hdf5_ON.log`, `cpp_hdf5_OFF.log`, `ctest_omp48.log`, `ctest_omp16.log`);
  - test logs (`pytest_*`) and the comparison with P2 (`s7c_sets.out`);
  - the golden capture (`goldens_p3_openblas/`), the classification and the forced-T0 logs;
  - the Ctrl-C runs (`parallel_safety/`, `ctrlc_margin_openblas.txt`, `ctrlc_phase_openblas.txt`,
    `small_call_p2_vs_p3.txt`);
  - the perf runs, in `perf/`:
    - the kernel benchmark: `bench_sparse_kernels_linux.txt` and its `.load`, the k = 1 rechecks
      (`bench_stream_k1_recheck*.txt`), the i32 runs (`bench_sparse_kernels_linux_i32_t16*.txt`), and
      `bench_summary.md` and `bench_k1_variability.md` with their scripts;
    - the A/B: `ab25k/` and `ab200k/` (one directory per run, and `load.txt`), `ab_scale25k.md`,
      `ab_scale200k.md` and `ab_gate.py`;
  - the scripts, in `scripts/` (run through `run_clean.sh`; the perf runs through `s10_perf_bench.sh` and
    `s11_perf_ab.sh`).
- **`r_check/`:** the three clones and their libraries (`rlib_*`); `logs/` (installs, `-Wall -Wextra`,
  tests, smoke, `k_max`, threads); `results/` (smoke and thread outputs as `.rds`, `compare_smoke.txt`,
  test CSVs); `scripts/`.
- **`work/`:** the source trees (`src`, `src_p2`), venvs, build trees, `cf_env` and the C++ build trees
  (`cpp_hdf5_ON` keeps `tests/bench_sparse_kernels`).
- **`scratch/`:** test scratch.
