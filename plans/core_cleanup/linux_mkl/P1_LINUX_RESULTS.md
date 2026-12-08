# P1 on Linux: results (2026-12-03)

Results of [P1_LINUX_CHECK.md](P1_LINUX_CHECK.md) on one Linux server, for two build configurations:

- **vanilla:** a plain `pip install` in a clean environment. This finds the system OpenBLAS and GNU OpenMP.
- **mkl:** `install_optimized.sh` with the oneAPI environment loaded. This links MKL with Intel OpenMP and
  adds `-march=native`, the other optimized flags and LTO.

Each configuration was built twice, once from the P0 branch (the baseline) and once from P1.

## Outcome

- **Build and run:** all four builds install from GitHub and import. Each loads one OpenMP runtime and
  the intended BLAS.
- **Tests:** P1 passes the full suite in both configurations (default engine 773 passed; native engine
  767 passed plus the 6 expected `native_gap` xfails), matching macOS. The golden tests give 17 passed
  and 3 xfailed on every build. The xfails are the soft Halko and color items.
- **P1 against P0:** bitwise identical (T0) on all 11 golden steps in both configurations, on synthetic
  data and on the full `scale_25k` chain.
- **Perf:** P1 is faster wherever P1 changed the code, in both configurations, and matches macOS. P1/P0
  at `scale_200k`:
  - `run_action` 0.65-0.69x at 4 threads;
  - `diffusion` 0.53-0.66x, with 0.43x the memory;
  - backed `run_actionet` end to end 0.73-0.81x, with 0.71-0.75x the memory.

  The unchanged control steps stay within single-trial noise.
- **Regressions:** none attributable to P1. The only cost is the known extra memory in `run_action` at 4
  threads, which is smaller here than on macOS (+88 to +153 MB at 200k, against +0.7 GB).
- **Across builds and platforms:**
  - MKL against OpenBLAS: T1 per step when each step gets identical inputs, except `build_network` (T2,
    from HNSW) and `layout` (T3, report-only).
  - Linux against the macOS references: T1 or better, except for the items already known to be
    platform-dependent: the Halko RNG (P4.1), HNSW, UMAP and the color sign.
- **Configurations:** the mkl config is 6-13% faster end to end than vanilla, but not because of MKL.
  - With the same flags, MKL and OpenBLAS are within 4%.
  - `-march=native` alone gives every gain: `build_network` 1.6x faster (hnswlib picks SIMD kernels at
    compile time) and `run_action` 12% faster.
  - The other flags in `install_optimized.sh` cause every loss: Halko 21% slower, IRLB 13% and batch
    correction 9-15%.
- **New build issues for P2:** four, all present in P0 as well (see Build findings).

## Machine and builds

| | |
|---|---|
| Machine | GCP VM (KVM), Intel Xeon Platinum 8581C, 24 cores / 48 threads, 1 NUMA node, 188 GB |
| OS and toolchain | Ubuntu 24.04, kernel 7.0.0-1018-gcp, GCC 13.3.0, CMake 3.28.3, Python 3.12.3 |
| System libraries | OpenBLAS 0.3.26 (pthreads), libhdf5 1.10.10 (serial), oneAPI MKL 2026.1 with `libiomp5` 2026.1 |
| Python packages | numpy 2.5.5, scipy 1.18.1, h5py 3.16.0 (bundles HDF5 2.0.0), anndata 0.13.4 |
| P0 | `core-cleanup/p0-baselines` `b27dc23`; libactionet `bcd3bfd` |
| P1 | `core-cleanup/p1-hotfixes` `ee86b61`; libactionet `c84fde3`. `ee86b61` is `a71371c` plus plan documents and one notebook, so the library code is the same as the commit the check doc names |

| Build | BLAS / LAPACK | OpenMP | Flags |
|---|---|---|---|
| vanilla | `libopenblasp-r0.3.26` | `libgomp` | Release `-O3`; LTO on `_core` only |
| mkl | `mkl_intel_lp64` + `mkl_intel_thread` + `mkl_core` | `libiomp5` | `-march=native -mtune=native -O3 -ffp-contract=fast -funroll-loops -fomit-frame-pointer -fno-strict-aliasing`, LTO on both targets |

Both P0 and P1 build in about one minute per configuration.

## What differed from the check doc

- **Four builds instead of two.** P0 and P1 were each built in both configurations from fresh GitHub
  clones. Each ran under a controlled environment: `env -i` for vanilla, and the same plus oneAPI
  `setvars.sh` for mkl. The plan's plain `pip install` with MKL visible corresponds to a fifth build,
  "MKL with generic flags", in the attribution section below.
- **Extra test leg.** The suite and golden tests were also run with `ACTIONET_BACKED_IO_ENGINE=native`.
- **Extra parity runs.** Beyond the plan's captures:
  - captures fed with the macOS goldens' inputs, so each step is compared on identical inputs;
  - mkl captures fed with the vanilla goldens' inputs;
  - repeat captures, to check determinism;
  - a full `scale_25k` capture chain at 1 thread for all four builds;
  - the opt-in OpenBLAS smoke test (`ACTIONET_RUN_OPENBLAS_SMOKE=1`).
- **Extra perf runs.**
  - A repeated-trial A/B of the `reduce_kernel` steps, in both orders, to separate small deltas from
    drift.
  - Three more P1 builds to attribute the config differences: MKL with `-O3`, OpenBLAS with the
    optimized flags, and OpenBLAS with `-march=native` only.
- **Script fix.** The plan's runtime-library filter matched any path containing "mkl", including this
  check's own directory names. It now matches library basenames only.

## Results against the expected table

| Check | Expected | Result |
|---|---|---|
| Install | Both builds succeed; `_core` imports | All four succeed. The mkl `_core` imports only with the oneAPI environment loaded (see Build findings) |
| Linkage | MKL, one OpenMP runtime | mkl: MKL plus `libiomp5` only. vanilla: OpenBLAS plus `libgomp` only. Two `libhdf5` copies in every build (system and h5py's), as expected |
| P1 suite | 0 failures (macOS 773 passed, 1 skipped) | 773 passed, 1 skipped, in both configs. Native leg: 767 passed plus 6 `native_gap` xfails. P0: 679 passed and 1 failure, the stale test double fixed in P1.13 |
| P1 goldens | Pass, a few xfailed (Linux CI: 16 passed, 4 xfailed) | 17 passed, 3 xfailed, on all builds and both engine legs |
| P1 vs P0 | T0 for all 11 steps | T0 for all 11 steps, in both configs, unfed and fed, synthetic and `scale_25k` |
| P1 vs macOS reference | Usually T1 or T2; `build_network` report-only | See the parity table |
| Perf `scale_200k` | macOS ratios (see the perf section) | Same direction and similar size; Linux gains more in backed `run_actionet` and slightly less in `diffusion` |
| Perf `scale_25k` | macOS rehearsal ratios; others 0.9-1.1 | Matches; every unchanged step of 1 s or more is between 0.93 and 1.07 |

## Build findings

All four are identical in P0 and P1, so none is a P1 regression. They are listed as inputs to P2.

1. **The mkl build compiles against OpenBLAS's `cblas.h`.**
   - This oneAPI install has the MKL libraries but no headers (`/opt/intel/oneapi/mkl/2026.1/include`
     is missing).
   - `ConfigureBLAS.cmake:73` warns, then falls back to the generic `cblas.h` in
     `/usr/include/x86_64-linux-gnu`. So `LIBACTIONET_BLAS_MKL` is never defined.
   - The CBLAS ABI is standard, so this is safe; the results confirm it.
   - It would silently disable any MKL-specific code path. P2.7's planned
     `mkl_set_threading_layer` call needs `mkl.h`, so P2.7 should check for the headers before
     relying on them.
2. **The mkl `_core` has `RUNPATH=$ORIGIN` only.** Without `setvars.sh`, `import actionet` fails with
   `ImportError: libiomp5.so`. Either set the install RPATH to the MKL and compiler library
   directories, or document that the oneAPI environment is required at runtime (P2.12 packaging).
3. **LTO exposes the OpenMP ODR violation that P2.1 predicts.**
   - The mkl build (LTO on both targets) emits 15 `-Wodr` warnings: Armadillo's `SpMat` and
     `state_type`, plus the functions that take `sp_mat` (`computeGroupedMeans`, `normalizeMatrix`,
     `computeNetworkDiffusion` and others). `p1_vanillanative` (OpenBLAS, same flags and LTO scope)
     emits the same 15, so LTO triggers them, not MKL.
   - `compile_commands.json` shows the cause: the 9 binding TUs (`actionet/bindings/*.cpp`) are
     compiled without `-fopenmp`, and the 37 library TUs with it.
   - Armadillo's `state_type` is a plain `int` under `ARMA_USE_OPENMP` and a `std::atomic<int>`
     otherwise. The two have the same size, and `cache_mutex` is present in both, so the layout
     agrees and the violation is benign in practice. It is still undefined behavior.
   - This is confirmed evidence for P2.1. The vanilla build doesn't warn only because its library
     objects aren't LTO-compiled (P2.5).
4. **CMake warnings that are cosmetic but misleading.**
   - vanilla: "GNU OpenMP (libgomp) not found; falling back".
     - `find_library(... NAMES gomp)` (`ConfigureOpenMP.cmake:206`) needs the unversioned
       `libgomp.so`.
     - Ubuntu puts only `libgomp.so.1` in `/usr/lib/x86_64-linux-gnu`. The unversioned link is under
       `/usr/lib/gcc/x86_64-linux-gnu/13/`, which isn't in the hints.
     - The `FindOpenMP` fallback picks the right library.
   - mkl: "Intel OpenMP runtime selected with non-Intel compiler". GCC's `GOMP_*` calls resolve
     through `libiomp5`'s compatibility layer, and the tests pass.

   Both belong with P2.1 and P2.7.

## Tests

| Build | Suite (default engine) | Suite (native engine) | Goldens |
|---|---|---|---|
| P0 vanilla | 679 passed, 1 failed, 1 skipped | not run | 17 passed, 3 xfailed |
| P0 mkl | 679 passed, 1 failed, 1 skipped | not run | 17 passed, 3 xfailed |
| P1 vanilla | 773 passed, 1 skipped | 767 passed, 6 xfailed, 1 skipped | 17 passed, 3 xfailed (both legs) |
| P1 mkl | 773 passed, 1 skipped | 767 passed, 6 xfailed, 1 skipped | 17 passed, 3 xfailed (both legs) |

- **Golden xfails.** All three are soft items in `tolerances.yaml`:
  - Halko in `reduce_kernel` and in `reduce_kernel_backed` (CSR and CSC);
  - `colors_fixed` (a sign flip).

  Linux CI with conda-forge OpenBLAS had one more xfail.
- **Suite duration:** vanilla about 116 s, mkl about 80 s.
- **OpenBLAS smoke test** (`test_action_synthetic_catastrophic_regression_smoke`): passes on both
  vanilla builds, in 1.56 s (P0) and 1.06 s (P1), against a 30 s limit.

## Parity

All captures run at 1 thread. "Fed" means each step reads its inputs from the reference capture, so a
difference belongs to that step alone. "Unfed" recomputes the whole chain.

| Step | P1 vs P0 | mkl vs vanilla, fed | Linux vs macOS reference, fed | Notes |
|---|---|---|---|---|
| `reduce_kernel` | T0 | T1 | T3 | IRLB is T1 everywhere (sigma relative difference about 5e-15). Halko is T3 only against macOS: sigma correlation 0.9999, up to 3.3% relative, one subspace direction rotated |
| `reduce_kernel_backed` | T0 | T1 | T3 | Same Halko cause |
| `run_action` | T0 | T1 | T1 | Discrete outputs identical; C and H within the ACTION tolerance |
| `build_network` | T0 | T2 | T2 | k*nn edge sets are identical everywhere. The MKL 30-NN graph has 28,774 edges against 28,776 (Jaccard 0.9999). The OpenBLAS 30-NN edge set matches macOS |
| `centrality` | T0 | T1 | T1 (vanilla), T0 (mkl) | |
| `diffusion` | T0 | T1 | T1 | |
| `layout` | T0 | T3 | T3 | UMAP; report-only |
| `colors` | T0 | T1 | T3 | `colors_fixed` is a sign flip from the unoriented SVD in `compute_node_colors`; T1 between the Linux builds |
| `batch_correction` | T0 | T1 | T1 | |
| `imputation` | T0 | T1 | T1 | |
| `subset_backed` | T0 | T0 | T0 | |

- **P1 vs P0** is T0 in seven comparisons:
  - unfed synthetic, both configs;
  - synthetic fed from macOS, both configs;
  - synthetic fed from vanilla, mkl;
  - full `scale_25k` chain, both configs.

  The four `grouped_default/*` items from P1.12's new variant are listed as extra items, as the check
  doc expects.
- **Determinism:** repeat captures are bitwise identical in both P1 builds.
- **Unfed mkl vs vanilla.** The 2-edge HNSW difference propagates downstream. On synthetic data:
  `diffusion` and `imputation` T2, `layout` and `colors_layout` T3. On `scale_25k`:
  - `reduce_kernel` and `run_action` are T1;
  - `build_network` is T2: the 30-NN graph has Jaccard 0.9999, and the k*nn graph has 7,056,316 edges
    against 7,056,322;
  - everything that reads the graph is then T3 (centrality, diffusion, layout, colors, imputation).
  - `batch_correction` is T3 on the A and B factors only. The corrected reduction's `S_r`, `U` and
    sigma are T1. The factors are not unique when the last components are near-degenerate (D14 /
    P4.9), so they rotate even though the product is stable.

  P1 is bitwise equal to P0 within each config, so P0 behaves the same way.
- **Against the macOS references**, P0 and P1 give identical tier tables in both configs. Cross-platform
  differences therefore come from BLAS, the C++ standard library and HNSW, not from P1.
  - Unfed, the 30-NN difference propagates as above: `diffusion` and `imputation` T2, `colors_layout`
    T3.
  - Fed, both are T1.
- **The Halko difference is the RNG**, not BLAS: between the two Linux BLAS builds Halko is T1.
  libstdc++'s `std::default_random_engine` is `minstd_rand0`, and libc++'s is `minstd_rand`; the
  `normal_distribution` implementations also differ. This is P4.1.

## Perf: P1 against P0

Single trials on an otherwise idle machine. "all" means `n_threads=0`, which is 48 threads here;
macOS used 14. Every step completed in every build; none failed.

### `scale_200k`

P1/P0 wall-time ratio at 4 threads / all threads:

| Step | mkl | vanilla | macOS reference |
|---|---|---|---|
| `run_action` | 0.69 / 0.99 | 0.65 / 0.98 | 0.72 / 0.93 |
| `diffusion` | 0.66 / 0.53 | 0.65 / 0.53 | 0.50 / 0.40 |
| `run_actionet_backed` total | 0.81 / 0.73 | 0.79 / 0.75 | 0.85 / 0.92 |
| `reduce_kernel` IRLB (control) | 0.89 / 1.02 | 0.98 / 1.01 | about 1.0 |
| `reduce_kernel` Halko (control) | 0.95 / 1.00 | 0.99 / 1.01 | about 1.0 |

Absolute wall time and peak memory above the process baseline (dRSS), P0 -> P1:

| Step | Config | Threads | Wall s | dRSS MB |
|---|---|---|---|---|
| `run_action` | mkl | 4 / all | 1037.6 -> 714.8 / 182.6 -> 181.4 | 3239 -> 3327 / 5613 -> 5626 |
| `run_action` | vanilla | 4 / all | 1208.7 -> 789.0 / 208.2 -> 204.5 | 3312 -> 3465 / 5639 -> 5616 |
| `diffusion` | mkl | 4 / all | 34.5 -> 22.8 / 23.1 -> 12.2 | 12845 -> 5462 / 12833 -> 5458 |
| `diffusion` | vanilla | 4 / all | 29.3 -> 19.0 / 21.6 -> 11.6 | 12835 -> 5474 / 12841 -> 5502 |
| `run_actionet_backed` total | mkl | 4 / all | 2489 -> 2020 / 853 -> 626 | 14841 -> 10501 / 17479 -> 13166 |
| `run_actionet_backed` total | vanilla | 4 / all | 2911 -> 2312 / 892 -> 669 | 14820 -> 10519 / 17266 -> 12815 |

### `scale_25k` (all 13 steps)

P1/P0 wall-time ratio at 4 threads / all threads:

| Step | mkl | vanilla | macOS rehearsal |
|---|---|---|---|
| `run_action` | 0.69 / 0.92 | 0.68 / 0.91 | 0.69 / 1.00 |
| `diffusion` (under 2 s) | 0.56 / 0.53 | 0.54 / 0.43 | 0.46 / 0.38 |
| `run_actionet_backed` total | 0.77 / 0.80 | 0.75 / 0.81 | 0.77 / 0.85 |
| `run_actionet` total | 0.81 / 0.99 | 0.78 / 0.98 | 0.78 / 0.93 |
| Every other step of 1 s or more (27 cells) | 0.95-1.07 | 0.93-1.07 | 0.9-1.1 |

At 25k, `diffusion` dRSS falls to 0.37-0.44x, and backed `run_actionet` dRSS to 0.77-0.88x.

### Reading the numbers

- **`run_action` (P1.10, largest-k-first schedule).**
  - At 4 threads it saves 31-35%, as on macOS.
  - At 48 threads it saves almost nothing. The harness runs k = 2..30, which is 29 levels, fewer than
    the 48 threads. Every level starts at once under either schedule, and the largest level sets the
    finish time. macOS, with 14 threads, still had levels to pack.
- **`diffusion` (P1.9, diagonal fill by sparse add).** Memory drops from 12.8 GB to 5.5 GB at 200k in
  both configs (0.43x), a larger cut than macOS's 0.53x. The wall-time gain at 4 threads is somewhat
  smaller than on macOS (0.65 against 0.50).
- **Backed `run_actionet` (P1.11 deferred persist, plus the two items above).** It gains more here
  than on macOS: 0.73-0.81 against 0.85-0.92, and 4.3-4.5 GB less memory at 200k.
- **Machine speed.** At 4 threads this VM is 2-3.5x slower than the Mac:
  - `run_action` 2.0-2.2x;
  - backed `run_actionet` 2.3-2.7x;
  - `diffusion` 3-3.6x.

  At all threads (48 against 14) it is roughly on par for `run_action`.

## Regression assessment

- **No P1 slowdown beyond noise in either configuration.**
  - The unchanged controls at 200k range from 0.89 to 1.02. These are in-memory IRLB and Halko, and the
    backed reduction inside `run_actionet_backed`.
  - At 25k, every unchanged step of 1 s or more is between 0.93 and 1.07.
- **One flagged cell: in-memory `normalize` at 200k, vanilla, all threads, 1.21 (5.4 s -> 6.6 s).** The
  same cell moves the other way in mkl (0.81 at 4 threads, 7.3 s -> 5.9 s). At 25k, `normalize` is
  0.92-1.04 in both configs. This is single-trial noise on a 6 s step.
- **`run_action` memory at 4 threads: +88 MB (mkl) and +153 MB (vanilla) at 200k, about 3-5%.** This is
  expected: the largest k levels now run together. It is well under macOS's +0.7 GB. At all threads
  memory is unchanged.
- **Small memory deltas in the unchanged steps are noise.**
  - The 25k mkl run showed +65 to +86 MB in all four in-memory `reduce_kernel` cells.
  - At 200k, the same steps were within ±1.5% in both configs, and vanilla's 25k deltas went both ways.
  - The repeated-trial A/B below confirms it.

### Repeated-trial A/B (mkl, `scale_25k`, 4 threads)

`reduce_kernel` and `reduce_kernel_backed` were run with 3 trials per invocation, in both orders: P0
then P1, and later P1 then P0. Each order spans about 11 minutes.

| Variant | P0 wall s (P0 first / P1 first) | P1 wall s (P0 first / P1 first) | P0 dRSS MB (6 trials) | P1 dRSS MB (6 trials) |
|---|---|---|---|---|
| IRLB (in memory) | 15.2-15.3 / 16.2-16.3 | 16.1-16.5 / 16.1-16.6 | 1100-1262 | 1209-1295 |
| Halko (in memory) | 43.5-44.2 / 43.2-43.7 | 43.3-43.7 / 42.7-44.3 | 1146-1285 | 1161-1279 |
| backed normalize | 3.71-3.74 / 3.79-3.80 | 3.77-3.84 / 3.66-3.79 | 657-799 | 709-815 |
| backed Halko (`reduce_auto`) | 31.6-31.9 / 32.6-33.1 | 33.0-33.4 / 31.8-32.0 | 558-565 | 559-565 |

- **Timing.** In both orders, whichever build runs second is about 1 s slower in backed Halko. That is
  drift on the VM, not code.
  - IRLB looked 6% slower in P1 in the first order. In the second order, P0 ran last and matched P1
    (16.2 s against 16.4 s).
  - The single-trial matrix run had both at 16.3 s.
  - The three fast P0 trials (15.2-15.3 s) all came from one invocation.
- **Memory.** IRLB in P1 sits at the top of P0's range at 25k with MKL, but this is not a P1 effect:
  - P1.3 changes only the integer type of IRLB's buffer sizes and offsets. The allocations are the same
    sizes, and the outputs are bitwise identical, so the iteration count is unchanged.
  - Halko reads the same input and shows no shift.
  - At 200k, IRLB memory moves by -37 to +130 MB in mixed directions. Any per-nonzero copy would be 8x
    larger there.

## Build configurations compared (P1, `scale_25k`, 4 threads)

Three more P1 builds separate the effect of the BLAS library from the effect of the compiler flags:

- **MKL, `-O3`:** a plain `pip install` with the oneAPI environment loaded, which is the check doc's
  literal setup.
- **OpenBLAS, optimized flags:** `install_optimized.sh` without the oneAPI environment.
- **OpenBLAS, `-march=native`:** a plain `pip install` with
  `CMAKE_ARGS="-DCMAKE_CXX_FLAGS='-march=native -mtune=native'"`. LTO stays on `_core` only, as in
  vanilla.

Wall seconds, with the ratio to vanilla in parentheses (single trials):

| Step | Variant | OpenBLAS, `-O3` (vanilla) | MKL, `-O3` | OpenBLAS, `-march=native` | OpenBLAS, optimized flags | MKL, optimized flags (mkl) |
|---|---|---|---|---|---|---|
| `reduce_kernel` | Halko | 36.6 | 36.4 (1.00) | 35.6 (0.97) | 44.1 (1.21) | 44.8 (1.22) |
| `reduce_kernel` | IRLB | 14.3 | 14.7 (1.03) | 14.7 (1.03) | 16.2 (1.13) | 16.3 (1.14) |
| `run_action` | default | 82.5 | 83.0 (1.01) | 73.0 (0.88) | 71.6 (0.87) | 72.5 (0.88) |
| `build_network` | k*nn | 24.1 | 24.3 (1.01) | 15.4 (0.64) | 15.8 (0.66) | 15.5 (0.64) |
| `build_network` | 30-NN | 7.3 | 7.4 (1.01) | 4.4 (0.60) | 4.7 (0.64) | 4.6 (0.63) |
| `batch_correction` | grouped | 6.7 | 6.7 (0.99) | 6.8 (1.01) | 7.7 (1.14) | 7.6 (1.13) |
| `batch_correction` | vanilla | 5.1 | 5.2 (1.03) | 5.5 (1.08) | 5.8 (1.15) | 5.5 (1.09) |
| `imputation` | pca | 1.1 | 1.1 (1.04) | 1.1 (1.02) | 1.2 (1.16) | 1.2 (1.17) |
| `imputation` | diffusion | 0.9 | 0.9 (1.03) | 0.9 (1.00) | 1.0 (1.15) | 1.0 (1.13) |
| `imputation` | specificity | 6.3 | 6.3 (0.99) | 6.5 (1.03) | 6.5 (1.02) | 6.2 (0.98) |

- **The BLAS library makes no measurable difference.** MKL and OpenBLAS are within 4% of each other with
  the same flags, so these steps aren't limited by BLAS on this machine. MKL also costs a runtime
  dependency on the oneAPI environment (Build findings item 2).
- **`-march=native` alone gives all the gains.**
  - `build_network` is 1.6x faster. The vendored hnswlib (`hnswlib.h:12-17`) picks its AVX or AVX-512
    distance kernels at compile time from `__AVX__` / `__AVX512F__`, so a generic x86-64 build uses SSE.
  - `run_action` is 12% faster.
- **The other optimized flags cause all the losses.** These are some combination of `-funroll-loops`,
  `-fno-strict-aliasing`, `-fomit-frame-pointer`, `-ffp-contract=fast` and LTO on the library. They make
  Halko 21% slower, IRLB 13% and batch correction and some imputation variants 9-17%, and they add
  nothing over `-march=native`.
- **Net effect of the mkl config over vanilla, end to end.**
  - `scale_25k`: in-memory `run_actionet` 0.89-0.90x, backed 0.91-0.93x.
  - `scale_200k` backed: 0.87x at 4 threads, 0.94x at 48.

  A `-march=native` build would likely do better than either.

These numbers support P2.11 and refine it:

- `--native` should add only `-march=native -mtune=native`;
- drop the other flags unless a per-flag bisection on P0's harness shows a gain;
- portable builds lose the 1.6x HNSW gain. Runtime dispatch of the hnswlib distance kernels (function
  multiversioning, or `target` attributes with a CPU check) would recover it without `-march=native`.
  This is a candidate for P2.11 or P3.

## Follow-ups

| Item | Where |
|---|---|
| MKL found without headers: the build silently uses the generic `cblas.h` and leaves `LIBACTIONET_BLAS_MKL` undefined. Report it in `build_info()`, and gate P2.7's `mkl_set_threading_layer` on the headers | P2.7, P2.9 |
| The MKL `_core` needs the oneAPI environment at runtime (`RUNPATH=$ORIGIN`). Set the install RPATH or document it | P2.12 |
| The 15 `-Wodr` warnings under LTO are the binding TUs compiled without `-fopenmp` (layout-compatible `state_type`, but undefined behavior). Recheck that they are gone after P2.1 with an LTO build | P2.1, P2.5 |
| `libgomp` detection misses Ubuntu's layout (no unversioned `libgomp.so` in the multiarch directory); the fallback works | P2.1 |
| `install_optimized.sh` flags: keep only `-march=native -mtune=native` for `--native` (see the table above) | P2.11 |
| Runtime SIMD dispatch for hnswlib distance kernels in portable builds | P2.11 or P3 (moved to P6.13 on 2026-12-07) |
| Halko is not reproducible across C++ standard libraries (libstdc++ against libc++ RNG) | P4.1 |
| `tolerances.yaml`: `run_action` is `soft:T1` "until verified cross-platform". It is now T1 against macOS on all four Linux builds, and `batch_correction` and `imputation` are T1 where the policy is `soft:T2`. Promote them to hard tiers once the GitHub CI xfail list confirms the same on conda-forge OpenBLAS | P2 or later |

## Raw results

Everything from this check is in `/data/actionet_p1_linux_check/` on the Linux server. Its
`README.md` describes the layout.

- **`export/`:** the package for downstream evaluation. It holds:
  - this report;
  - machine-readable tables (`tables/*.csv`: every perf row, the parity tiers, tests, builds and
    captures);
  - the logs and golden captures;
  - a `MANIFEST.sha256`.

  It also comes as two tarballs: `actionet_p1_linux_check_export.tar.gz`, and
  `actionet_p1_linux_check_goldens25k.tar.gz` with the `scale_25k` captures.
- **`results/`:** the raw outputs as written, plus the scripts used.
- **`scratch/`:** the perf prerequisite cache and test scratch.
- **`builds/`:** the seven build clones.

The logs and JSON files record the paths used during the runs (`/home/sebastian/data/actionet_p1_check*`).
The top-level README maps them to the new locations.
