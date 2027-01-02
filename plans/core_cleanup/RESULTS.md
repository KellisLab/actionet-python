# Core cleanup - results ledger

One section per phase, appended when the phase lands. Each section records:

- the date and both commit SHAs (parent and `src/libactionet`);
- the parity tier outcome per work item (T0/T1/T2/T3), from `tests/core_cleanup/test_goldens.py`;
- perf and RSS deltas against the P0 baseline (`tests/core_cleanup/perf_baseline.py`);
- decisions taken (with links to `DECISIONS.md` entries) and deferred items.

Template:

```markdown
## Pn - <title> (<date>)

- Parent: `<sha>` on `core-cleanup/pn-...`; libactionet: `<sha>`
- Build: <compiler>, <BLAS>, <OpenMP runtime>, <flags>

| Item | Tier | Evidence |
|---|---|---|

| Step | Dataset | Threads | Wall before -> after | Peak RSS before -> after |
|---|---|---|---|---|

Decisions: ...
Deferred: ...
```

---

## P0 - Baselines

- Parent: `873008f` + `b27dc23` on `core-cleanup/p0-baselines` (base `0024f6d`, `dev`); libactionet:
  `bcd3bfd` (`dev-core-cleanup`, unchanged in P0)
- Build: Apple Clang (`/usr/bin/clang++`), Release, no extra flags, `BLA_VENDOR=All` (Accelerate),
  editable scikit-build-core install rebuilt 2026-11-30 at these SHAs. Python 3.14.5, NumPy 2.5.4,
  AnnData 0.13.4.

### P0.1 Golden harness

- `tests/core_cleanup/` contains `harness.py`, `capture_goldens.py`, `test_goldens.py`,
  `test_harness.py`, `tolerances.yaml` and `README.md`. Committed goldens: `synthetic_small` (11
  steps) and `synthetic_backed` (2 steps), 4.4 MB, captured at threads=1.
- `pytest tests/core_cleanup -q`: 20 passed in 12.7 s. Two threads=1 captures are bitwise identical.
- Comparison modes: *exact* (same environment, so T0), *portable* (another platform, BLAS, thread
  count or engine; per-step policies) and *forced* (`ACTIONET_GOLDEN_TIER`). Inputs come from the
  upstream goldens, so a difference is pinned to the step that caused it.
- Thread sensitivity (threads=4 against the threads=1 goldens): every step is T0 except
  `build_network`, which is T2 because HNSW isn't deterministic across threads (Jaccard 0.9999). With
  the full chain recomputed, the steps downstream of the graph are T3.
- Not yet verified: Linux/OpenBLAS (CI), where every step runs in portable mode.

### P0.2 Perf baseline

- `tests/core_cleanup/perf_baseline.py` runs one child process per step, with prerequisites cached in
  `data/_p0_scratch/perf_cache/`.
- Official run complete (180/180 cases): `tests/benchmark_results/core_cleanup/BASELINE.md`, rendered
  from `20261201T001110Z_0024f6df/` (14 cores, 51.5 GB, Accelerate, libomp).
- `scale_200k` highlights (wall s at threads 1 / 4 / 14):
  - in-memory Halko 219 / 219 / 210 (no scaling); IRLB 69 / 48 / 42;
  - `run_action` 1218 / 490 / 213;
  - `build_network` k*nn 988 / 334 / 149 (30x the 25k time for 8x the cells);
  - backed `run_actionet` end to end 2801 / 1007 / 515 with 17-18 GB peak above baseline;
  - diffusion and layout each add about 12 GB; local coreness adds 6 GB;
  - batch correction 23-34 s at every thread count.
- `scale_25k` highlights (wall s at threads 1 / 4 / 14):

  | Step | t=1 | t=4 | t=14 | dRSS | Note |
  |---|---|---|---|---|---|
  | `reduce_kernel` IRLB (in memory) | 7.4 | 5.1 | 4.5 | 3.45 GB | Weak scaling; RSS about 4.4x the matrix (P4.6) |
  | `reduce_kernel` Halko (in memory) | 17.0 | 17.5 | 17.6 | 3.45 GB | **No thread scaling**: serial `sp_mat` products (P3.4, P4.6) |
  | `reduce_kernel_backed` (Halko) | 22.0 | 8.6 | 6.2 | 0.2-0.8 GB | |
  | `run_action` | 137.4 | 52.6 | 21.0 | 0.5-0.7 GB | 6.5x at 14 threads (P1.10, P5) |
  | `build_network` k*nn | 32.8 | 9.8 | 3.9 | 0.6 GB | |
  | `layout` 2D | 15.2 | 5.2 | 2.8 | 0.75 GB | (uwot, out of scope) |
  | `batch_correction` vanilla / grouped | 1.7 / 2.6 | 1.8 / 2.6 | 1.8 / 2.6 | 3.5 GB | **No thread scaling; 3.5 GB of copies** (P7.1) |
  | `imputation` specificity | 2.4 | 1.5 | 1.3 | 3.4 GB | |
  | `subset_backed` obs50 / var50 | 0.67 / 0.97 | | | 0.2-0.3 GB | I/O-bound |
  | `run_actionet` end to end (in memory) | 205.8 | | 34.8 | 3.6-3.9 GB | |
  | `run_actionet_backed` end to end | 227.2 | | 43.6 | 1.7-1.8 GB | |

### P0.3 CI and engine inventory

- `.github/workflows/tests.yml`: Python 3.12/3.14 x engine default/native/python on Linux conda-forge
  with OpenBLAS, plus a C++ test job. actionlint passes. Not yet run on GitHub (branch not pushed).
- Local runs on this machine:

  | Leg | Passed | Failed | Skipped | Xfailed |
  |---|---|---|---|---|
  | default | 679 | 1 | 1 | 0 |
  | native | 693 | 1 | 1 | 6 |
  | python | 676 | 4 | 1 | 0 |

  The native count includes the 20 golden tests.
- The 6 native xfails are all the layer gap from follow-ups Q5. They use the `native_gap` marker from
  `tests/conftest.py`, which applies `xfail(strict=True, raises=NativeCapabilityError)` in the native
  leg only.
- Failures that remain:
  - a stale test double, failing in all legs (now P1.13);
  - three Python-engine divergences: CSC rewritten as CSR (2 tests), and a dense subset rejecting
    unordered selectors (1 test). These are D13 in P9.9.
- Both C++ tests build and pass locally.

### P0.4 Backed-subset profile (local; the atlas ran with P9)

- Report: `tests/benchmark_results/core_cleanup/subset_profile_2026-11-30.md`.
- Locally, on the 200k file, the native X transfer plus its fsync is about 91% of subset time, which
  contradicts P9's opening claim.
- Persist is a full rewrite (3.10 s for one `obs` column), and a pending flush makes a subset 3.0x
  slower.
- Unordered selectors are 2-3.7x slower natively (new P9.11).
- P9's priorities were re-ranked provisionally. The atlas ran on 2026-12-31 ("P9", below).

### Findings that changed the plan

| Finding | Where it went |
|---|---|
| Truncation loss in the low-rank updates. The kernel reduction's last component is degenerate (`scale_25k`: sigma_30 37 against 184). Batch correction with 26 samples leaves 9/30 components more than 5% off. Inherited from the original ACTIONet. The ACTION change from the fix is inside the spread from changing k by one | New P4.9, P7 note; D14 (investigated; deferred until P4/P7 start) |
| Halko has 4-5% sigma error on a flat-tailed spectrum (oversampling 2) | D6 evidence |
| ACTION discrete output is very sensitive to reduction changes (ARI 0.67-0.77 between k=29, 30 and 31) | P4.9; affects how every T3 reduction change is read |
| In-memory `reduce_kernel` peaks about 4.4x the normalized matrix's size in RSS | P4.6 target |
| Grouped correction raises at the default `max_batch_frac` with 3 batches | P1.12 evidence |
| Stale test double; `benchmark_support` creates `/data/...` at import | New P1.13 |
| Sandboxed CMake compiled `ARMA_OPENMP_THREADS=1` | P2.3 evidence |
| `dev` extra missing test dependencies; `test_xicor_enrichment` not in ctest | P2.12 |
| Native path: unordered selectors slow; persist/flush dominate; LZF can't decode natively; two libhdf5 copies | P9 findings, P9.11, P9.4/D4 |
| Python-engine orientation and selector bugs; the engines give different backed normalization | P9.9, D13 |
| Native-forced runs still use the Python writer for in-memory non-X content | D16 |
| CI h5py source | D15 |

---

## P1 - Critical hotfixes (2026-12-01)

- Parent: `a71371c` on `core-cleanup/p1-hotfixes` (from `b27dc23`); libactionet: `c84fde3` on
  `core-cleanup/p1-hotfixes` (from `bcd3bfd`). Local only, not pushed.
- Build: same as P0 (Apple Clang, Release, Accelerate, libomp, `ARMA_OPENMP_THREADS=12`); one editable
  rebuild after all slices landed.

| Item | Tier | Evidence |
|---|---|---|
| P1.1 active-set iteration cap and offsets | T0 | 64-bit `active_set_max_iterations` (3e9 at p = 30M, compile-time check); `ptrdiff_t` column offsets |
| P1.2 inline small-dense kernel offsets | T0 | `small_dense::offset` in `gemv`, `symv_upper`, `rank_one_update` |
| P1.3 IRLB buffer sizes | T0 | 64-bit sizes, offsets and byte counts; `std::length_error` guard for unaddressable workspaces |
| P1.4 centrality with missing labels | T0 valid labels; X.1.3 otherwise | No hang; missing cells get 0 with a `UserWarning`; binding and C++ length/label guards; `compute_archetype_centrality` rerouted through `compute_network_centrality` (now persists) |
| P1.5 `decomp_action` k range | T0 valid range; X.1.3 otherwise | `ResACTION.k_min/k_max/col_offset`; binding slices the clamped range; empty range throws; wrapper validates and accepts `k_max=-1` (all cells) |
| P1.6 stride-safe readers | T0 | `unchecked<1>` / `c_style` readers, including the scipy-to-Armadillo sparse converter; audit of every raw-pointer read in the bindings; 38 stride tests |
| P1.7 CSC auto chunk target | T0 (planned T2 for CSC) | Orientation-independent target with a 256 MiB cap; bitwise equal across partitions; `target_chunk_nnz` property |
| P1.8 specificity walker | T0 | Uses the operator's NNZ-capped block partition |
| P1.9 diagonal fill | T0 for C++ and R; Python X.1.3 | One sparse add; Python `normalize_graph` now gets the documented fill (the converter read stale CSC arrays before; it now calls `sync()`) |
| P1.10 ACTION schedule | T0 | Largest-k-first dynamic schedule; each level bitwise equal to a standalone SPA+AA run at 1 and 4 threads |
| P1.11 deferred persist in `run_actionet` | T0 | 7 full-file rewrites -> 1; backed `inplace=False` fails early |
| P1.12 `max_batch_frac` | T3 (approved) | Effective threshold `max(frac, min(0.95, 1.5 / n_batches))`, recorded; default works for 2-4 batches; 5+ unchanged; reference fixture and existing golden items unchanged. Factor 1.5 provisional (D10) |
| P1.13 test health | tests only | Stale test double fixed; `benchmark_support` creates nothing at import (env -> `/data/actionet_benchmark` if present -> repo-local) |

Gate:
- Full suite: default 773 passed; native 767 passed + 6 expected `native_gap` xfails; python 770 passed +
  the 3 known D13 failures (P9.9).
- Goldens: all 11 steps T0 (golden-fed capture at threads 1). `batch_correction` gained a
  default-`max_batch_frac` variant; its pre-existing items are byte-identical.
- C++: ctest 5/5 (new `index_overflow`, `action_decomp`, `graph_diagonal_fill`); `test_xicor_enrichment`
  11/11. A scratch harness dumped 260 C++ outputs; all were bitwise equal before and after.

| Step | Dataset | Threads | Wall before -> after (s) | Peak dRSS before -> after (MB) |
|---|---|---|---|---|
| run_action | scale_200k | 4 / 14 | 490 -> 351 / 213 -> 197 | 3501 -> 4210 / 4530 -> 4310 |
| diffusion | scale_200k | 4 / 14 | 12.7 -> 6.4 / 10.1 -> 4.0 | 11635 -> 6132 / 11649 -> 6138 |
| run_actionet_backed total | scale_200k | 4 / 14 | 1007 -> 861 / 515 -> 474 | 16859 -> 13416 / 18468 -> 15180 |

Details: `tests/benchmark_results/core_cleanup/P1_hotfixes_perf.md`.

Decisions: D10 shipped provisional; the user kept it provisional on 2026-12-01, and the
share-relative threshold is evaluated in P7.8 (evidence in X.1.4).
P1.9's Python-visible change and the P1.4/P1.5 out-of-range behavior are listed in X.1.3.
Deferred: `decompACTION` with `k_max` above the reduction rank still aborts inside the OpenMP loop
(P5.1); index-only specificity support loads (P8).

After the push (2026-12-03):
- **GitHub CI is red on both branches, for a reason that predates P1.** The Linux conda-forge jobs share
  one libhdf5 between h5py and `_core`, so native opens of files that anndata holds open fail with a
  file-locking flag mismatch. The C++ job passes, and so do the golden tests in the default and Python
  legs (16 passed, 4 xfailed). Evidence and the fix are in P2.8.
- **Fresh pip install validated on macOS.** Both branches were installed from GitHub with only the
  package's declared dependencies (plus `psutil` and `pyyaml`). P1: 773 passed with
  `HDF5_USE_FILE_LOCKING=FALSE`; goldens 20/20; P1 against P0 T0 on all 11 steps.
- **`scale_25k` perf (P1/P0 wall, at 4 threads and at 14):**
  - `run_action`: 0.69 and 1.00;
  - `diffusion`: 0.46 and 0.38;
  - `run_actionet_backed` total: 0.77 and 0.85;
  - other steps: between 0.9 and 1.1.
- **Linux check (2026-12-03):** instructions in `linux_mkl/P1_LINUX_CHECK.md`; results in
  `linux_mkl/P1_LINUX_RESULTS.md`. P0 and P1 were each built in two configurations on a 24-core Xeon
  (GCC 13): OpenBLAS with libgomp, and MKL with libiomp5 and the optimized flags.
  - P1 suite 773 passed in both, and the native leg 767 passed plus 6 xfails. Goldens 17 passed, 3
    soft xfails.
  - P1 against P0: T0 on all 11 steps, including the full `scale_25k` chain.
  - `scale_200k` P1/P0 wall at 4 threads and at 48:
    - `run_action` 0.65-0.69 and 0.98-0.99;
    - `diffusion` 0.65-0.66 and 0.53, with 0.43x the memory;
    - backed `run_actionet` total 0.79-0.81 and 0.73-0.75, with 4.3-4.5 GB less memory.
  - No regressions. A repeated-trial A/B in both orders shows that the small `reduce_kernel` deltas
    are drift.
  - Configs: MKL and OpenBLAS are within 4% with the same flags. `-march=native` alone gives the
    optimized build's gains (`build_network` 1.6x faster from the hnswlib SIMD kernels, `run_action` 12% faster).
    The other `install_optimized.sh` flags make Halko 21% slower, IRLB 13% and batch correction
    9-15% (P2.11).
  - Four pre-existing build issues go to P2:
    - MKL headers missing, so the build uses the generic `cblas.h`;
    - the MKL `_core` RUNPATH needs the oneAPI environment;
    - LTO `-Wodr` warnings, which confirm P2.1;
    - libgomp detection on Ubuntu.

---

## P2 - Build and ABI hygiene (2026-12-07)

- Parent: `core-cleanup/p2-build-abi` (from `0226ea9`, `dev-core-cleanup`), tested at `680db2b`.
  Commits: `053b37f` (pending plan edits and the CI locking stopgap, committed first), `c417df3`,
  `7bf06c3`, `cb5be9c`, `9b7ca93`, `680db2b`, then `ef20cb6` (docs only) and the audit follow-up below.
  libactionet: `core-cleanup/p2-build-abi` (from `c84fde3`), tested at `4e515db`; commits `224de65`,
  `fc24b47`, `4e515db`, then `208a7fe` (docs only) and the audit follow-up. Pushed on 2026-12-07,
  merged into `dev-core-cleanup`, and in `dev` (both repos) since 2026-12-09.
- Build: AppleClang 21.0.0, Release (`-O3 -DNDEBUG`), Accelerate, Homebrew libomp 23.1.7, Homebrew
  HDF5 2.3.0, Armadillo 15.2.3, pybind11 3.1.0, Python 3.14.5. Thin LTO on `_core` only. The h5py
  3.16.0 wheel bundles HDF5 2.0.0, so two libhdf5 copies load in this environment. Editable install
  at the tested SHAs, confirmed by `build_info()["git"]`.

| Item | Tier | Evidence |
|---|---|---|
| P2.1 OpenMP reaches the binding TUs | T0 | Binding TUs compiled with the OpenMP flag (`compile_commands.json`): 0/9 before, 11/11 at the P2 tip, including the new `wp_abi_checks.cpp` and `wp_build_info.cpp` (library 37/37). Bindings `#error` without `_OPENMP`. Fixed a macOS path that skipped linking OpenMP when `find_package(OpenMP)` succeeded. GCC's private libgomp directory is searched. No `-Wodr` check possible on macOS (ld64 does not report ODR violations) |
| P2.2 One Armadillo configuration | T0 | `ARMA_*` macros are `PUBLIC` definitions; config header defines guarded; `wp_utils.h` includes `libactionet_config.hpp`; `wp_abi_checks.cpp` checks 64-bit `uword`, wrapper off and `ARMA_USE_OPENMP` |
| P2.3 `ARMA_OPENMP_THREADS` | T0 | Fixed 256 (was 12 on this machine, 1 in the agent sandbox) |
| P2.4 Symbol visibility | T0 | Exported symbols 225 -> 3 (below) |
| P2.5 LTO in one place | T0 | `ACTIONET_ENABLE_LTO` (ON, `_core`) and `ACTIONET_ENABLE_LIBRARY_LTO` (OFF). `_core` moved from full to thin LTO on Clang; goldens unchanged. macOS gate neutral (below) |
| P2.6 `PUBLIC` include directories | T0 | Manual include block removed from the top-level CMake |
| P2.7 MKL layers at import | T0 (compile checks only) | `ACTIONET_OPENMP_RUNTIME_*` and `ACTIONET_BLAS_MKL_RT` definitions; layer selection at module init via `dlsym`, status in `build_info()`; ILP64 rejected; mixed-runtime warning. Checked with compile checks and a fake `libmkl_rt`; real MKL pending (Linux) |
| P2.8 HDF5 floor and locking | T0 | Floor in CMake and at compile time. Locking policy approved 2026-12-07. New C++ held-file tests fail with the old open code and pass now. conda-forge single-libhdf5 environment (HDF5 2.2.0, Python 3.12) without `HDF5_USE_FILE_LOCKING`: full suite 780 passed, 2 skipped; `tests/backed` 380 passed; native leg 374 passed + 6 xfails; goldens 20/20. CI stopgap removed |
| P2.9 `build_info()` | T0 | `_core.build_info()`, `actionet.build_info(print_=True)`, `hdf5_version()`, `loaded_hdf5_libraries()`, `loaded_openmp_runtimes()`; `tests/test_build_info.py` |
| P2.10 Live thread count | T0 | `actionet::get_max_threads()` calls `omp_get_max_threads()` every time; deprecated global alias for R; `tests/test_thread_limits.py` shows `threadpoolctl` limits are honored |
| P2.11 `install_optimized.sh` | T2 across builds (by nature); default build T0 | Default `-O3`; `--native`, `--fp-contract-fast`, `--library-lto` opt in. Three flags and the global LTO flag dropped without a per-flag bisection |
| P2.12 Switches and packaging | T0 | GPU flag removed; `environment-gpu.yml` pins GCC 12 and `hdf5>=1.12.1`; `pybind11>=2.13.0,<4` (2.13.6 and 3.1.0 each pass 790); numpy dropped from build requirements; `dev` extra completed; CI runs the whole ctest suite; `ACTIONET_RPATH_LINK_DIRS` (default ON) |
| P2.13 `LIBACTIONET_ENABLE_HDF5=OFF` | T0 | Library builds and passes ctest with no library change; the Python build fails early; CI job `libactionet-cpp-nohdf5` |
| P2.14 `stderr_printf` | T0 for data | Writes to stderr in non-R builds |
| P2.15 `ARMA_NO_DEBUG` | Deferred | As planned; gain not measured |

Gate (final local state):
- Full suite: default 789 passed, 1 skipped; native 783 passed + the 6 expected `native_gap` xfails;
  python 786 passed + the same 3 D13 failures as P1 (2 CSC rewritten as CSR, 1 dense subset rejecting
  unordered selectors).
- Goldens: 20/20 against the committed goldens, in portable mode. (Corrected 2026-12-08: this bullet
  said exact mode. The committed P0 manifests have `core_build_info = None`, so exact mode never
  triggers at a later commit. P3 confirmed T0 for every step by forcing `ACTIONET_GOLDEN_TIER=T0` and
  with `capture_goldens.py --classify`; see the P3 gate.) Synthetic captures made with the P1 and P2
  builds are bitwise identical in every array.
- C++: ctest 5/5.

Perf, P1 against P2 (`scale_25k`, medians of 4 trials, rounds 3-6 of the run):

| Step | Dataset | Threads | Wall P1 -> P2 (s) | Peak dRSS P1 -> P2 (MB) |
|---|---|---|---|---|
| `reduce_kernel` IRLB | scale_25k | 4 / 14 | 5.12 -> 5.14 / 4.47 -> 4.47 | 3452 -> 3451 / 3453 -> 3453 |
| `reduce_kernel` Halko | scale_25k | 4 / 14 | 17.63 -> 17.63 / 17.66 -> 17.64 | 3401 -> 3445 / 3447 -> 3445 |
| `reduce_kernel_backed` normalize | scale_25k | 4 / 14 | 1.04 -> 1.06 / 1.03 -> 1.05 | 1360 -> 1344 / 1357 -> 1348 |
| `reduce_kernel_backed` Halko | scale_25k | 4 / 14 | 8.67 -> 8.62 / 6.11 -> 6.28 | 588 -> 783 / 571 -> 802 |
| `run_action` | scale_25k | 4 / 14 | 37.28 -> 37.22 / 17.90 -> 17.89 | 518 -> 517 / 703 -> 697 |
| `build_network` k*nn | scale_25k | 4 / 14 | 9.58 -> 9.55 / 3.82 -> 3.72 | 585 -> 585 / 662 -> 661 |
| `batch_correction` vanilla | scale_25k | 4 / 14 | 1.84 -> 1.84 / 1.82 -> 1.83 | 3527 -> 3527 / 3527 -> 3527 |
| `imputation` specificity | scale_25k | 4 / 14 | 1.49 -> 1.50 / 1.28 -> 1.29 | 3424 -> 3423 / 3426 -> 3426 |

- No step is more than 3% slower. The only consistent delta is about +20 ms on backed normalize, the
  first backed call in each process, from the one-time HDF5 runtime check (about 15 ms on its first
  call).
- Backed Halko dRSS is bimodal in every build (about 350 or 800 MB from trial to trial), so its median
  shift is run-to-run variation.
- Library LTO gate (P2.5): library-LTO/default median ratios 0.98-1.01 on every gate step
  (`reduce_kernel` IRLB and Halko, `run_action`, `batch_correction` vanilla and grouped, the four
  `imputation` variants), at 4 and 14 threads; none is faster or slower by the gate rule. The default
  stays `_core`-only LTO. The Linux gate is also neutral (Linux check below).

Details: `tests/benchmark_results/core_cleanup/P2_build_perf.md`.

Exported symbols of `_core` (`nm -gU`): 225 before, 3 after:

```text
_.gomp_critical_user_arma_SpMat_cache.var
_.gomp_critical_user_arma_SpMat_init.var
_PyInit__core
```

The two lock variables come from Armadillo's named `omp critical` sections, which visibility flags
cannot hide. Getting to 1 needs an exported-symbols list.

Linkage (`otool -L`): Accelerate, Homebrew `libhdf5.320` and `libomp`, `libc++`, `libSystem`. At runtime,
one OpenMP runtime and two libhdf5 copies (Homebrew's and h5py's bundled one), as expected with pip h5py.

`actionet.build_info(print_=True)`, macOS arm64 (Accelerate, libomp, pip h5py):

```text
ACTIONet build info
===================
version  0.5.0
cuda     no

Git
  actionet_python  680db2b (clean)
  libactionet      4e515db (clean)

Compiler
  id           AppleClang
  version      21.0.0.21000401
  build_type   Release
  cxx_flags    -O3 -DNDEBUG
  march        default
  lto_core     yes
  lto_library  no

BLAS / LAPACK
  vendor               Accelerate
  bla_vendor           All
  libraries            /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework
  lapack_libraries     /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework
                       -lm
                       -ldl
  cblas_include_dir    /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework/Versions/Current/Frameworks/vecLib.framework/Headers
  mkl_headers          no
  accelerate           yes
  mkl_rt               no
  mkl_threading_layer  -
  mkl_interface_layer  -

OpenMP
  runtime           LLVM
  library           /opt/homebrew/opt/libomp/lib/libomp.dylib
  version           202011
  max_threads       14
  resolved_library  /opt/homebrew/Cellar/libomp/23.1.7/lib/libomp.dylib
  loaded_runtimes   /opt/homebrew/Cellar/libomp/23.1.7/lib/libomp.dylib

Armadillo
  version          15.2.3
  arma_64bit_word  yes
  openmp_threads   256
  no_debug         no
  use_openmp       yes
  blas_long_long   no

SIMD
  hnswlib  none
  macros:
    __AVX512F__  no
    __AVX2__     no
    __AVX__      no
    __SSE2__     no
    __ARM_NEON   yes

HDF5
  compile_version   2.3.0
  runtime_version   2.3.0
  resolved_library  /opt/homebrew/Cellar/hdf5/2.3.0/lib/libhdf5.320.3.0.dylib
  loaded_libraries  /Users/sebastian/Documents/git_projects/actionet-python/.venv/lib/python3.14/site-packages/h5py/.dylibs/libhdf5.320.0.0.dylib
                    /opt/homebrew/Cellar/hdf5/2.3.0/lib/libhdf5.320.3.0.dylib

Python
  version            3.14.5
  implementation     CPython
  platform           macOS-27.2.1-arm64-arm-64bit-Mach-O
  executable         /Users/sebastian/Documents/git_projects/actionet-python/.venv/bin/python
  numpy              2.5.4
  scipy              1.18.1
  h5py               3.16.0
  anndata            0.13.4
  h5py_hdf5_version  2.0.0
```

The Linux entries of the build matrix are recorded by `linux_mkl/P2_LINUX_CHECK.md`.

Decisions (new `DECISIONS.md` section "Build and platform"):
- OpenMP and Armadillo configuration are usage requirements of libactionet; fixed
  `ARMA_OPENMP_THREADS`; hidden visibility.
- HDF5 floor and file-locking policy. The policy was approved by the maintainer on 2026-12-07 (D2).
  It replaces the plan's recommendation of explicit `H5Pset_file_locking(true, true)`.
- MKL layers selected at import for `mkl_rt` builds; ILP64 rejected.
- Portable build defaults: `-march=native` and `-ffp-contract=fast` opt-in; `_core`-only LTO by
  default, library LTO opt-in.
- The thread count follows the OpenMP runtime on every call.

Deferred:
- P2.15 `ARMA_NO_DEBUG`: needs P3 `parallel_for_safe`, its adoption in P5/P6 and a hot-loop audit;
  the expected gain is not measured yet.
- Runtime SIMD dispatch for the hnswlib distance kernels (P2.11 candidate): moved to P6 (P6.13,
  decided 2026-12-07).
- An exported-symbols list, to get from 3 exported symbols to 1. With libstdc++ on Linux the count is
  higher: 7-8 with GCC and 15 with Clang at P2 (`linux_mkl/P2_LINUX_RESULTS.md`), and 24 at P3
  (`linux_mkl/P3_LINUX_RESULTS.md`, Finding 3). P3's extras are 12 typeinfo symbols for the function types
  of the three plain function-pointer bindings in `wp_debug.cpp`, plus libstdc++ instantiations. A version
  script exporting only `PyInit__core` removes them all.
- Tests and benchmarks that still set `HDF5_USE_FILE_LOCKING` (`tests/test_irlb_svd_parity.py`,
  `tests/test_backed_layers_none.py`, several benchmarks).
- The effect of HDF5 ignoring a later opener's sieve-buffer size when the file is already open in the
  same library (unmeasured).
- Tolerance promotions from the P2 Validation section, until a green CI run.

Pending verification:
- GitHub CI: done 2026-12-07 and 2026-12-08 (Tests on `core-cleanup/p2-build-abi` at `f684536` and
  `ba168ad`), the first runs without the locking stopgap. The C++ jobs (HDF5 on and off), the default
  and native legs on Python 3.12 and 3.14, and the golden harness in all six legs pass. The test-suite
  step fails in both `python`-engine legs, as in the P2 Linux check's conda-forge build: the 3 D13
  failures (P9.9). Same outcome at P3 (below).
- Linux (`linux_mkl/P2_LINUX_CHECK.md`): done 2026-12-07 (Linux check below), except the MKL layer
  check after an MKL-linked numpy (none at hand).
- R CI after the OpenMP and visibility changes (`src/libactionet/TODO.md`).

Audit follow-up (2026-12-07), after the commits above:
- OpenMP linking (Linux, non-R builds). P2.1 made the OpenMP link options `PUBLIC`, so the compiler's
  `-fopenmp` link flag reached `_core` and added the compiler's own runtime next to the selected one:
  GCC with `LIBACTIONET_OPENMP_RUNTIME=LLVM` loaded libgomp and libomp. The flag is now passed only
  when the compiler's runtime is the selected one, as the INTEL branch already did for `-qopenmp`.
  `AUTO` now selects LLVM with Clang: it selected GNU, which since P2 loaded libgomp next to Clang's
  libomp (before P2, Clang's `__kmpc_*` calls were left unresolved). Clang with `GNU` fails at
  configure. macOS is unchanged. The Linux check adds the `clang_auto` and `gcc_llvm` builds and the
  Clang with `GNU` configure check (`linux_mkl/P2_LINUX_CHECK.md`).
- Docs: the libactionet README (OpenMP selection, LTO variables, C++ tests, optimized builds), the
  README's MKL threading-layer examples, and the `operator.py` docstrings on the native open's locking.

- **Linux check (2026-12-07):** instructions in `linux_mkl/P2_LINUX_CHECK.md`; results in
  `linux_mkl/P2_LINUX_RESULTS.md`.
  - **Setup.** `f684536` / libactionet `9ff1f8f` on the P1 server (Xeon 8581C, 48 threads, Ubuntu
    24.04). Nine builds:
    - GCC 13 with OpenBLAS, with and without library LTO;
    - MKL `mkl_rt` with libiomp5 and with libgomp;
    - Clang 18 with libomp, explicit and `AUTO`;
    - GCC with libomp;
    - conda-forge (GCC 15, HDF5 2.2.0).
  - **Build checks.**
    - OpenMP flag on 11/11 binding and 37/37 library TUs in every build.
    - 0 `-Wodr` with library LTO (P1: 15); `gcc-ar` used.
    - Exported symbols 7-8 (GCC) and 15 (Clang), against 636 and 252 in P1, with no GNU unique. All
      the extras are libstdc++ `std::` instantiations, which keep default visibility.
  - **MKL layers with a real `mkl_rt`.** INTEL / GNU and LP64 are `applied`. With MKL initialized
    first: `not_applied`. With `MKL_THREADING_LAYER` set: `skipped_env`. `mkl_gomp` loads no
    libiomp5.
  - **Configure checks.** ILP64, the mismatched MKL threading library and Clang with GNU behave as
    designed. ctest passes 5/5 with HDF5 and 4/4 without. The Python HDF5=OFF build fails early.
  - **Tests.** OpenBLAS, MKL and conda-forge match macOS: 789 / 783 + 6 xfails / 786 + 3 D13, and
    goldens 17 passed + 3 soft xfails.
  - **Parity.** T0 against P1 on all 11 steps.
  - **conda-forge.** One libhdf5, equal to h5py's; the legs pass without `HDF5_USE_FILE_LOCKING`.
  - **Library-LTO gate.** Neutral: ratios 0.95-1.04 on steps of a second or more, none slower or
    faster. The default stays `_core`-only LTO.
  - **Two bugs found.**
    - `ACTIONET_RPATH_LINK_DIRS` misses directories that come from `LIBRARY_PATH`, which oneAPI's
      `setvars.sh` sets. The MKL `_core`'s RUNPATH has no oneAPI directory, so `libiomp5` resolves
      only through the environment (or, on this machine, to LLVM's libomp through `libomp-dev`'s
      `libiomp5.so` symlink).
    - `LIBACTIONET_OPENMP_RUNTIME=LLVM` with GCC falls back to libgomp with only a warning. Ubuntu's
      `libomp.so` is in `/usr/lib/llvm-18/lib`, which isn't searched. With the library given
      explicitly, GCC links libomp alone, which confirms the audit follow-up's link fix.
  - **Check doc error.** Section 8's `-DCMAKE_PREFIX_PATH` in `CMAKE_ARGS` hides pybind11 from
    CMake; the environment variable works.
  - **Fixes** (working tree, not committed yet; details in `P2_LINUX_RESULTS.md`, "Fixes after the
    check"):
    - `CMakeLists.txt` takes `LIBRARY_PATH` entries out of the compiler's implicit link directories.
      The fixed MKL build's RUNPATH then holds the oneAPI MKL and compiler directories, and it loads
      the real libiomp5 without the environment.
    - `ConfigureOpenMP.cmake` searches libomp next to Clang and in `/usr/lib/llvm-*/lib`, and fails
      at configure when an explicit runtime would be replaced by another one. GCC with `LLVM` now
      links libomp without a hint.
    - Check doc section 8 is corrected.
    - Verified with the MKL builds (libiomp5 and libgomp), OpenBLAS built inside `setvars.sh`
      (RUNPATH unchanged), GCC and Clang with libomp, and five configure checks. The default leg
      (789 passed) and goldens pass on the libiomp5, GCC/libomp and Clang builds.

---

## P3 - Shared C++ seams (2026-12-08)

- Parent: `core-cleanup/p3-seams` (from `ba168ad`, `dev-core-cleanup` after P2). Commits: `8794e27`
  (plan refinements; hnswlib SIMD dispatch moved to P6.13), `b93286d` (slice A bindings), `eb84091`
  (P5-P8 and X cross-references), `a7c9ddc` (slices B1 and C, submodule bump), `09bca33` (slice B2),
  `e930ef7` (slice D). libactionet: `core-cleanup/p3-seams` (from `e72616c`); commits `7e8f732` (slice
  A), `fa31598` (slices B1 and C), `b134b6e` (slice B2, `to_sp_mat`), `ac56fc5` (slice D). Fast-forwarded
  into `dev-core-cleanup` and pushed on 2026-12-08; the topic branches are not on `origin`.
- Status: complete and the gate passed (below). In `dev` (both repos) since 2026-12-09, with P2.

| Item | Tier | Evidence |
|---|---|---|
| P3.1 `ExecutionPolicy` | T0 | Dependency-free `core/execution_policy.hpp`; `resolved_threads(cap)` equals `get_num_threads_nested_safe`; `core/threads.hpp`, with forwarders in `utils_parallel.hpp` (deprecated global `get_max_threads` kept for R) |
| P3.2 Safe loops and cancellation | T0 | `core/parallel.hpp`. Pilots: the `decompACTION` k-loop (`parallel_for_safe`, `Dynamic(1)`), four `build_network` HNSW regions (`ParallelGuard`), one `cancellation_point()` in `runAA`; `interruptible()` on `decomp_action`, `run_action` and `build_network`. Exceptions in pilot regions surface in Python. Ctrl-C stops `build_network` about 0.05-0.2 s after the signal and ACTION 0.2-0.7 s, bounded by `ProgressMonitor`'s 500 ms tick; all within the 1 s acceptance (8-13 s uninterrupted). (Corrected 2026-12-08 by the Linux check: this said 0.1-0.2 s for all three.) `decomp_action` with `k_max` above the rank raises `RuntimeError` (exit code 134 before) |
| P3.3 Views | T0 | `core/views.hpp`, `core/views_arma.hpp`; `test_views` (23 checks) |
| P3.4 Sparse kernels | T0 against Armadillo; T2 in the recorded cases | Identical for every thread count (1, 2, 7, 16). T2 only in Armadillo's BLAS `gemv` branch (54 test cases hit it: 42 still bitwise, 12 within 1e-12) and for `col_sums`/`col_sum_sq` against `sum(S, 0)`. `SparseMatrixOperator` runs on the kernels; orthogonalization is the only production consumer; `batch_correction` goldens stayed T0. `test_sparse_kernels` (160 checks) |
| P3.5 Marshalling | T0; T2 for non-canonical sparse input | `held_dense`, `held_sparse`, one-pass `to_sp_mat` and `numpy_to_arma_mat`, move helpers (about 30 results moved instead of copied), `index_array`, `wp_to_dict.hpp` (15 dict builders -> 8 converters), `marshal_stats`. `tests/test_marshalling.py` |
| P3.6 Exception translation | T0 | `Cancelled` -> `KeyboardInterrupt` fallback translator; `throw_if`; `_core._debug` |
| P3.7 Const-correct entry points | T0 | Contracts in the phase file's Results; `normalizeGraph` stays in place (documented); R wrappers compile against the new headers. `tests/test_const_inputs.py` (29 cases) |

Gate (final local state):
- Tested at parent `e930ef7` and libactionet `ac56fc5`: a clean editable rebuild with the same
  toolchain as P2 and pybind11 3.1.0. `build_info()` reports both SHAs, not dirty.
- Full suite:
  - default: 925 passed, 1 skipped;
  - native: 919 passed, 1 skipped, plus the 6 expected `native_gap` xfails;
  - python: 920 passed, 1 skipped, 2 xfailed, plus the same 3 D13 failures as P2 (2 CSC rewritten as
    CSR, 1 dense subset rejecting unordered selectors). The 2 xfails are report-only golden drift
    caused by the Python I/O engine itself (the CSC layout rewrite, and `S_r` drift whose input digest
    already differs), not by P3.
  - `tests/test_parallel_safety.py` passed 8/8 on three extra runs.
- Goldens: 20 passed, in portable mode. Exact mode needs a matching fingerprint, which includes the git
  SHA, and the committed P0 manifests have `core_build_info = None`, so it never triggers at a later
  commit (follow-up under Deferred). Forcing `ACTIONET_GOLDEN_TIER=T0` gives 20/20, and
  `capture_goldens.py --classify` on a fresh capture gives T0 for all 11 steps, including
  `batch_correction`. Every step is T0.
- C++: ctest 8/8 (fresh configure, no warnings). The `bench_sparse_kernels` smoke run passes; its
  3000-column shape at k = 30 hits the recorded Armadillo BLAS `gemv` T2 case, as documented.
- pybind11 2.13.6, built with P2's method (a build venv with pybind11 2.13.6 and scikit-build-core
  1.1.2, wheel built without isolation): `test_parallel_safety`, `test_marshalling` and
  `test_const_inputs` 116 passed; the full default suite 927 passed, 1 skipped (it includes 2 ad-hoc
  checks).
- Not covered by this gate: the 16-thread kernel target (Linux server) and the R CMake build (not run;
  the R wrappers compile against the new headers).

Perf (`perf_baseline.py`, medians of 3 trials). `scale_25k` is compared with P2 (the P2 table above and
`P2_build_perf.md`). `scale_200k` is compared with P0 (one trial; P0's `all` is 14 threads), because P2
has no 200k numbers on this machine.

| Step | Dataset (baseline) | Threads | Wall before -> P3 (s) | Peak dRSS before -> P3 (MB) |
|---|---|---|---|---|
| `reduce_kernel` IRLB | scale_25k (P2) | 4 / 14 | 5.14 -> 4.65 / 4.47 -> 4.00 | 3451 -> 1112 / 3453 -> 1113 |
| `reduce_kernel` Halko | scale_25k (P2) | 4 / 14 | 17.63 -> 17.11 / 17.64 -> 17.11 | 3445 -> 1106 / 3445 -> 1106 |
| `reduce_kernel` normalize | scale_25k (P2) | 4 / 14 | 0.312 -> 0.313 / 0.309 -> 0.326 | 1300 -> 1300 |
| `batch_correction` vanilla | scale_25k (P2) | 4 / 14 | 1.84 -> 0.50 / 1.83 -> 0.39 | 3527 -> 1174 / 3527 -> 1181 |
| `batch_correction` grouped | scale_25k (P2) | 4 / 14 | 2.64 -> 1.54 / 2.65 -> 1.44 | 3533 -> 1177 / 3529 -> 1182 |
| `run_action` | scale_25k (P2) | 4 / 14 | 37.22 -> 37.99 / 17.89 -> 20.80 | 517 -> 513 / 697 -> 705 |
| `build_network` k*nn | scale_25k (P2) | 4 / 14 | 9.55 -> 9.95 / 3.72 -> 4.24 | 585 -> 585 / 661 -> 658 |
| `build_network` knn k=30 | scale_25k (P2) | 4 / 14 | 2.95 -> 3.06 / 1.16 -> 1.36 | 114 -> 114 / 114 -> 108 |
| `reduce_kernel` IRLB | scale_200k (P0) | 4 / 14 | 48.0 -> 39.0 / 41.9 -> 34.9 | 10347 -> 5726 / 10170 -> 5370 |
| `reduce_kernel` Halko | scale_200k (P0) | 4 / 14 | 219.4 -> 206.1 / 210.1 -> 213.8 | 9871 -> 7889 / 11887 -> 7133 |
| `batch_correction` vanilla | scale_200k (P0) | 4 / 14 | 25.1 -> 4.76 / 24.0 -> 6.83 | 7904 -> 4481 / 9748 -> 3167 |
| `batch_correction` grouped | scale_200k (P0) | 4 / 14 | 34.3 -> 17.0 / 32.0 -> 19.1 | 8035 -> 4654 / 10439 -> 3465 |

- The one-pass sparse marshalling (slice B2) cuts the in-memory `reduce_kernel` and `batch_correction`
  peaks to about a third at 25k (IRLB 3451 -> 1112 MB).
- The kernel-backed `SparseMatrixOperator` (slice C) makes vanilla batch correction 3.7x and 4.7x faster
  at 25k (4 and 14 threads). At 200k, a repeat run gave 3.58 / 2.84 s against P2's 26.3 / 25.7 s, about 8x.
- The 14-thread `run_action` and `build_network` deltas against the P2 table are machine drift. An
  interleaved same-session A/B of the P2 tip (`ba168ad` / `e72616c`) and P3, three rounds each, gives
  ratios of 0.99-1.05 with overlapping ranges (`run_action` at 14 threads: P2 20.33 s, P3 20.31 s).
  Background CPU load slowed the full-width teams.
- In-memory Halko still doesn't scale with threads: its sparse products stay on Armadillo until P4.
- The 200k normalize is pure numpy/scipy and is the same on both builds in the A/B (P2 5.20 s, P3
  5.02 s). The 200k session ran under heavy memory pressure (swap grew from 1.4 to 13 GB), so its dRSS
  numbers are indicative only.
- Raw outputs (gitignored), under `tests/benchmark_results/core_cleanup/`: `20261208T054605Z_e930ef72/`,
  `20261208T062408Z_e930ef72/`, `20261208_p3gate_ab_r{1..6}_{p2,p3}/` and
  `20261208T064316Z_e930ef72_repeat/`.

Sparse kernel benchmark (`bench_sparse_kernels`, this Mac, 200k x 30k with 1e8 nnz). The built-in
STREAM triad measured 120 GB/s at 1 thread and about 216 GB/s at 4-14 threads. Speedups over
Armadillo's serial products at 14 threads:

| Product | Formats | k = 1 | k = 1 bandwidth (% of STREAM) | k = 30 | k = 60 | k = 128 |
|---|---|---|---|---|---|---|
| CSR `A X` | same | 1.19x | 189 GB/s (88%) | 83x | 140x | 100x |
| CSR `A^T X` | cross | 3.05x | 58 GB/s (27%) | 33x | 37x | 79x |
| CSC `A X` | cross | 3.18x | 52 GB/s (24%) | 91x | 159x | 193x |
| CSC `A^T X` | same | 1.26x | 186 GB/s (87%) | 56x | 76x | 90x |

- Speedup target (at least 0.6 x threads for k >= 30): met everywhere; the lowest is 2.4 x threads.
- 50%-of-STREAM target: met only by the same-format products at k = 1, from 8 threads up. Cross-format
  k = 1 stops scaling after about 8 threads, because every chunk rescans all outer slices and the 4
  efficiency cores finish last.
- The 16-thread target holds on the Linux server for k >= 30 and for same-format k = 1. Cross-format k = 1
  misses the bandwidth target there too (Linux check below).

Copy budget (`marshal_stats`; 2000 x 500 dense, 20000 x 2000 CSR with 400k nnz):
- `held_dense`, F- or C-order float64: 0 bytes, 0 passes.
- `numpy_to_arma_mat` from C-order: 8,000,000 bytes, 1 pass.
- `held_sparse`, canonical CSR or CSC: 0 bytes, 0 passes.
- `to_sp_mat`, canonical CSR or CSC: 6,416,008 bytes, 1 pass (4-5 copies before). COO: 2 passes.

Python-visible changes (changelog):
- `decomp_action` with `k_max` above the reduction rank raises `RuntimeError` instead of aborting the
  process. P5.1 still adds the clamp.
- Ctrl-C interrupts `decomp_action`, `run_action` and `build_network`, from Python's main thread.
- Bad indices in canonical sparse input raise `ValueError` (was `RuntimeError` "Negative index...").
- Non-canonical sparse input is canonicalized (scipy's form, explicit zeros kept); results for it are
  T2.
- Moved result arrays have `OWNDATA` false, with a capsule as their base.
- uint64 axis indices of 2^63 and above are accepted, and bounds-checked later.
- COO input with duplicates picks the SVD algorithm from the nnz before duplicates are summed.

Decisions (new `DECISIONS.md` section "Parallel execution and the Python/C++ boundary", both repos):
- Execution policy and parallel safety (2026-12-07): one policy object; no exception escapes an OpenMP
  region; hybrid cancellation (explicit `ExecutionPolicy::cancel` first, a thread-local bridge for
  entry points without a policy, removed per entry point); deterministic gather kernels as the CPU
  product backend.
- Boundary views alias only into const consumers (with the GIL rule).
- Non-canonical sparse input is canonicalized (T2).
- Const input contracts of the P3.7 entry points.
- The scatter fallback was not built. P4 chooses between a cached transposed copy (T0, twice the
  memory) and the scatter fallback (T2) for cross-format k = 1 products.
- hnswlib runtime SIMD dispatch moved to P6.13 (decided 2026-12-07).

Deferred:
- P4: the cross-format k = 1 strategy; caching the per-call cursor array in `SparseMatrixOperator` (up
  to about 90 MB transient per call); C-to-F flips of the reduction and SVD returns.
- P5: the `k_max` clamp (P5.1); `collectArchetypes` const inputs; `mergeArchetypes` normalizes
  `H_stacked` in place (undocumented); C-to-F flips of the `run_action` returns.
- P6: `computeNetworkDiffusion` `X0` const; `getCoords` copies and the unused `Ht` (P6.8); `build_network`
  is not interruptible in its sort and symmetrize steps; C-to-F flip of `compute_network_diffusion`.
- P7: C-to-F flip of the orthogonalization returns.
- No phase assigned: `normalizeMatrix`, `scaleMatrix`, `zscore`, `robust_zscore` and `tzscoret` work in
  place without documenting it.
- Module phases: switching production bindings from owned copies to aliases, and removing the
  cancellation bridge per entry point.
- `held_sparse` reads `has_canonical_format`, which makes scipy run an O(nnz) check under the GIL when
  the flag is not cached.
- Golden harness (P0.1): make exact mode usable. Either record `core_build_info` in the committed
  manifests, or compare a fingerprint that leaves out the git SHA. Until then, golden runs at any later
  commit use portable mode, and T0 has to be shown with `ACTIONET_GOLDEN_TIER=T0` or `--classify`.
- Perf harness (P0.2): `perf_baseline.py`'s dRSS (`peak_rss_mb`) comes from a Python sampling thread,
  which needs the GIL, so it misses memory that a binding allocates while holding it.
  - On Linux it reads 1.1-1.3 GB for P2's in-memory reductions and batch correction at 25k, where the
    parent's poll reads 3.2-3.4 GB.
  - The macOS figures (this file's P2 and P3 tables, `BASELINE.md`) come from the same column but did
    show those copies. So don't compare Linux `peak_rss_mb` with them for such steps.
  - Measure dRSS with `ru_maxrss` or the parent's poll (`tests/core_cleanup/README.md`).

Pending verification:
- The 16-thread kernel target on the Linux server: done. It is met for k >= 30 and for same-format k = 1,
  but not for cross-format k = 1 (Linux check below).
- The Ctrl-C tests are calibrated at `thread_no=2` on this Mac: they hold on Linux too, with margins of
  7.7-17.7x (Linux check below).
- The R CMake build: done 2026-12-08, passes (Linux check below). R CI (`src/libactionet/TODO.md`) is
  still pending.
- GitHub CI: done (Tests on `dev-core-cleanup` at `3bff51c` and `3775b3c`, 2026-12-08). Same outcome as
  P2: everything passes except the test-suite step of both `python`-engine legs. Rerun on 2026-12-09 in
  the P3 Linux check's conda-forge environment (Python 3.12, one libhdf5) with
  `ACTIONET_BACKED_IO_ENGINE=python`: 902 passed, 1 skipped, and exactly the 3 D13 failures. The job
  logs need admin rights, so the CI failures were matched by job and step, not by test ID.

- **Linux check (2026-12-08):** results in `linux_mkl/P3_LINUX_RESULTS.md`. There is no separate check
  doc; the check reused `linux_mkl/P2_LINUX_CHECK.md`'s procedure, with P3-specific additions.
  - **Setup.** `3bff51c` / libactionet `15c871d` on the P1 and P2 server. The commits after the gate are
    docs only. Builds: OpenBLAS, MKL `mkl_rt` with Intel libiomp5, conda-forge (GCC 15), and the P2 tip
    with OpenBLAS.
  - **Build checks.**
    - The OpenMP flag is on 12/12 binding and 38/38 library TUs.
    - 0 compiler warnings, and none in P3 files under `-Wall -Wextra`.
    - Without the oneAPI environment, the MKL build finds `libmkl_rt` and `libiomp5` through its RUNPATH
      and loads only Intel's libiomp5, which confirms P2's RPATH fix.
    - 24 exported symbols (P2 tip 8): typeinfo from the `_debug` bindings and libstdc++
      instantiations. Harmless; see the exported-symbols item in P2's Deferred list.
  - **Tests.** Identical in all three P3 builds, with exactly P2's failing, xfailed and skipped tests:
    default 905 passed; native 899 + 6 xfails; python 902 + the 3 D13 failures; goldens 17 passed + 3
    soft xfails. ctest 8/8 with HDF5 and 7/7 without.
  - **Parity.** P3 against P2 on this machine: T0 on all 11 steps.
    - Forcing T0 against the committed goldens fails 9 of 20 tests, with the same output at the P2 tip:
      drift between the macOS capture and Linux (T1 for most steps, T2 `build_network`, T3 Halko and
      colors).
    - So the gate's forced-T0 run confirms T0 only on the capture platform (macOS). On Linux, P3-versus-P2
      parity comes from the same-machine `--classify`.
  - **Ctrl-C.** `test_parallel_safety.py` passes 8/8 in 5 of 5 runs per build. The uninterrupted calls are
    7.7-17.7x longer than the test needs.
    - Latency: `build_network` about 0.05-0.2 s; ACTION 0.2-0.7 s, bounded by `ProgressMonitor`'s 500 ms
      tick. The P3.2 row above is corrected.
    - The same tick puts a 0.5 s floor under every small ACTION call, identically at the P2 tip. The fix
      is in P5.2.
  - **R.** `actionet-r` `bfaf1e8` builds against P3 with its CMake build, with RcppArmadillo's Armadillo
    15.6.2. testthat passes (24 tests, 94 expectations), and smoke outputs are bitwise identical to the
    pre-P3 tip. `k_max` above the rank gives an R error, where the pre-P3 builds abort R.
  - **Perf.**
    - Kernels (200k x 30k, 1e8 nonzeros, 1-48 threads): all 96 rows are bitwise equal to Armadillo. At
      16 threads the speedup target holds (lowest 52.9x, or 3.3 x threads), and same-format k = 1 reaches
      63% (CSR `A X`) and 54% (CSC `A^T X`) of the STREAM triad.
    - Cross-format k = 1 reaches 19-21% and 30-32%. Unlike on macOS it keeps scaling past 8 threads, but
      the per-chunk rescan of every outer slice caps it. That is now P4.6 evidence.
    - P2-versus-P3 A/B (`scale_25k` at 4 / 16 / 48 threads, `scale_200k` at 4 / 48): no step is slower.
      Batch correction is 4.3-8.3x faster (vanilla) and 2.1-2.6x (grouped). IRLB takes 2-19% less time,
      and Halko 3-10%. `run_action` and `build_network` are unchanged.
    - The peaks of the in-memory reductions and batch correction fall to about a third: 3.3 to 1.1 GB at
      25k and 26.9 to 8.7 GB at 200k, by the parent's poll.
    - The harness's own dRSS misses memory allocated under the GIL. On Linux it reads only 1.1-1.3 GB for
      P2 at 25k. The macOS tables use the same column but did show P2's copies, so Linux `peak_rss_mb`
      figures are not comparable with them (Deferred, above).

Details: [P3_shared_cpp_seams.md](P3_shared_cpp_seams.md) ("Results").

---

## P4 - Kernel reduction and SVD (2026-12-25)

- Parent: `core-cleanup/p4-svd` (from `a84c2d0`); libactionet: `core-cleanup/p4-svd` (from `4aab3ee`).
  Slice A: libactionet `1dc47da`. Slice B: `ba12578`. Slice C: `a0480eb`. Slice D: `b47eda8`.
  P4.9: `b751e8f`, `673964a`.
- Build: AppleClang 21, Accelerate, Homebrew libomp, Release `-O3`; pybind11 3.1.0, scikit-build-core
  1.2.0 (editable).

| Item | Tier | Evidence |
|---|---|---|
| P4.1 Portable Halko sketch | T3 Halko; T0 IRLB | `mt19937_64` + aarand, host-generated; reference draws for seeds 0, 1 and 42 in `test_decomp_utils`. Halko singular values move by up to 2.6% with unchanged accuracy against IRLB (mean relative error 1.46% -> 1.47%) |
| P4.3 CholeskyQR2 | T2; small-scale fix | Halko on `1e-8 A` equals the scaled result to about 1e-15 (the old code zeroed that sketch); rank-deficient input stays orthonormal. `tests/test_svd_robustness.py` |
| P4.4 `perturbedSVD` orientation | T3, signs only | `batch_correction`: 17-18 of 30 columns flip, bitwise equal otherwise; `reduce_kernel` IRLB unchanged |
| P4.2 IRLB at the iteration limit | T3 non-converged; T0 converged | Breaks before restarting on the last iteration: `max_iter` 1 and 3 give orthonormal U, V and `U' A V = diag(d)` to 1e-15 (the old restart left 0.5-0.7 orthonormality error) and a `RuntimeWarning` |
| P4.2 Basis width | T3 small inputs | `min(dim + 7, min(m, n))`: 10 x 8 with k = 5 is exact (it was off by about 7e11) |
| P4.2 Diagnostics | T0, new keys | `svd_converged`, `svd_n_restarts`, `svd_n_matvec` in the `_core` dicts, `run_svd(return_operator_compatible=False)` and `uns["action_params"]` |
| P4.5 Unified Halko driver | T0 | One driver for dense, sparse and backed input; `fused_power` available, off by default |
| P4.6-P4.8 In-memory path, metadata | T0/T1 | No input copies; IRLB on 25k cells 3.67 s to 0.95 s. IRLB stays the sparse default for accuracy (D5) |
| P4.9 Direct solves | T3 | Worst sigma error on 25k cells: kernel 72% to 5e-9, corrected 30% to 3e-13 (IRLB). R bitwise unchanged |
| P4.2 `k > dim` clamp | Kept | Without it: 6-15% faster on 25k/50k cells but up to 70x less accurate, and about 20% slower on a flat spectrum |

Goldens re-captured for slice A: T0 on every step except `reduce_kernel` Halko and
`reduce_kernel_backed` (T3) and `batch_correction` (signs). Full suite 938 passed, 1 skipped; goldens
20 passed; ctest 9/9. Slice B: goldens T0 on every step (not re-captured); full suite 949 passed,
1 skipped; ctest 9/9.

Decisions: `DECISIONS.md` "Portable Halko sketch, block orthonormalization and oriented perturbed
SVD" and "IRLB diagnostics and the non-convergence warning" (libactionet: "IRLB iteration limit,
basis width and SVD diagnostics").
P4.9: "Kernel reductions and corrections are direct solves". Goldens re-captured; full suite 972 passed,
1 skipped; ctest 10/10.

Performance after P4.9 (`perf_baseline.py`, 4 / 14 threads, wall s; P0 baseline in parentheses):

| Step | 25k | 200k |
|---|---|---|
| `reduce_kernel` IRLB | 2.5 / 1.0 (5.1 / 4.5) | 20.5 / 8.8 (48 / 42) |
| `reduce_kernel` Halko | 0.8 / 0.4 (17.5 / 17.6) | 11.3 / 6.5 (219 / 210) |
| `reduce_kernel_backed` Halko | 8.7 / 6.1 (8.6 / 6.2) | 67.0 / 46.8 |
| `batch_correction` vanilla | 3.3 / 1.3 (1.8 / 1.8) | 27.3 / 12.4 (23-34) |
| `batch_correction` grouped | 3.1 / 1.3 (2.6 / 2.6) | 27.9 / 12.2 (23-34) |

Backed corrections now take as long as the backed reduction (about 50 s at 200k); P8.10 covers both.

- **Linux check (2026-12-25):** passes on GCC 13 and conda-forge GCC 15; details in the P4 Results.
  - Halko matches the macOS goldens at T1, so `reduce_kernel` and `reduce_kernel_backed` are a hard T2.
  - A C++ test that failed on Linux compared an arbitrary basis; fixed (libactionet `a936fbb`).
  - P3 to P4 at 200k cells and 16 threads: IRLB 88.7 -> 12.6 s, Halko 282 -> 11.9 s, vanilla correction
    4.7 -> 15.8 s, grouped 23.2 -> 16.3 s, backed Halko 211 -> 210 s.
  - In-memory `reduce_kernel` peaks at 1.35-1.38x the normalized matrix.
- **CI** at `7a196e9`: every job passes except the two `python`-engine legs (the 3 D13 failures; matched by a local run
  on the same toolchain, not by the CI log).

- **`run_action` baseline for P5** at the merged tip (`b08aefb` / `8202e04`), Linux, 200k cells: 386.6 / 206.6 /
  190.8 s at 8 / 16 / 48 threads, peak 3.7 / 4.4 / 5.6 GB. Full table: `P5_action.md`, "Baseline".

- **Halko oversampling 10 (D6, 2026-12-25; libactionet `82f3f1e`).** T3 for Halko results only: worst sigma error
  5.5-9.9% -> 1.8-6.6%, about 22% more time in memory and 4-5% backed. The Halko timings above are from before it.
  `DECISIONS.md` "Halko oversampling is 10".

- **Audit follow-ups (2026-12-25, `core-cleanup/p4-audit`):** interruptible solves, input checks, scale-aware IRLB
  breakdown bound, one IRLB path, a smaller transposed copy built for IRLB only (Halko at 200k cells: 9.3 -> 5.2 s;
  float32 IRLB peak: 2.05-2.10x -> 1.05-1.10x the input). T0 on every golden. The macOS run against the re-captured
  Halko goldens passes at T1. Details in the P4 Results.

Deferred: Halko's iteration count (P8.10);
the arbitrary basis in the stored `A` and `B` (P7.1); block widths that are not multiples of 8 (P8.9).

Details: [P4_kernel_reduction_svd.md](P4_kernel_reduction_svd.md) ("Results").

---

## P5 - ACTION (2026-12-25; Linux 2026-12-26)

- Parent and libactionet: `core-cleanup/p5-action`, from `2fff250` / `6361427`
- Build: Apple Clang 21, Accelerate, libomp, `-O3`

| Item | Tier |
|---|---|
| P5.0, P5.2, P5.3, P5.5-P5.9, zero-copy I/O in P5.4 | T0 |
| P5.1 `k_max` clamp | T3 above the number of components, T0 otherwise |
| P5.4 L1 normalization in C++ | T1 (C and H within 3.2e-11; same archetypes and assignments up to 200k cells) |

| Step | Dataset | Threads | Wall before -> after | Peak dRSS before -> after |
|---|---|---|---|---|
| `run_action` | `scale_200k` | 4 | 341 -> 302 s | 3828 -> 2602 MB |
| `run_action` | `scale_200k` | 8 | 225 -> 201 s | 3778 -> 2963 MB |
| `run_action` | `scale_200k` | 14 | 219 -> 195 s | 4241 -> 3122 MB |

The peaks include blocks macOS's allocator keeps after they are freed. Without them, the peak falls 27-29% at every
thread count (8 threads: 3053 -> 2207 MB). At 1M cells, buffer sizes give about 11 GiB up to 8 threads.

Changelog:

- Reduction parameters move from `uns["<key>_params"]` to `uns["<key>_reduction_params"]`. Old files still work.
  `uns["action_params"]` now holds `run_action`'s parameters. **R cannot find `sigma` in new Python files until it
  adopts the new name.**
- `k_max` above the number of components is lowered to it, with a warning.
- `run_action` raises `ValueError` for `k_min < 2`, NaN or infinite reductions, and when every archetype is pruned.
- `run_action(return_c_matrices=False)` removes the `C` matrices of an earlier run (in memory only).
- A constant archetype no longer switches specificity pruning off.
- Misaligned numpy arrays are read correctly instead of as empty matrices.

Decisions: `DECISIONS.md` "Parameter records in `uns`", "`k_max` limit, pruning and input normalization", and the
"BLAS policy for ACTION" update.
- **Linux check (2026-12-26):** passes on GCC 13 with OpenBLAS and with MKL, and on conda-forge GCC 15.
  - `run_action` is bitwise identical to pre-P5 on 25k and 200k cells given the same normalized input, and T1 against
    the macOS goldens (now a hard expectation).
  - 200k cells at 4 / 8 / 16 / 48 threads: 681 / 354 / 183 / 159 s (was 759 / 387 / 207 / 191), peak 2.4 / 2.4 / 2.8 /
    3.8 GB (was 3.4 / 3.7 / 4.4 / 5.6).
  - R rebuilt: testthat 94/94, smoke outputs identical. This covers P4 too.

- **P5.B (2026-12-26, Linux; `core-cleanup/p5b-action`):** B1, B2, B3, B5, a sound stopping rule and sparse C are done, all T1.
  B4 is rejected. `run_action`, 200k cells, before P5 -> now: 759 -> 258 s, 387 -> 134 s, 207 -> 69 s and 191 -> 36 s at 4, 8,
  16 and 48 threads; peak 3.4 -> 1.4, 3.7 -> 1.5, 4.4 -> 1.7 and 5.6 -> 1.8 GB. Changelog: a `tolerance` below machine epsilon
  now always runs `max_iter` iterations.

- **P5.B on macOS (2026-12-26, `c852166` / `9a0d9f6`):** 1093 tests pass, ctest 12/12. T1 against the pre-P5 build on 25k and
  200k cells. `run_action`, 200k cells, before P5 -> now: 341 -> 137 s, 225 -> 82 s and 219 -> 63 s at 4, 8 and 14 threads;
  peak 3.8 -> 1.5, 3.8 -> 1.7 and 4.2 -> 1.9 GB. Goldens re-captured for `run_action`, `diffusion` and `imputation` (all T1).

- **P5 audit (2026-12-26; `core-cleanup/p5-audit`, macOS):** T0 for valid input; 1103 tests pass, ctest 12/12. Time and peak memory
  of `run_action` are within 2% of the previous build. Changelog:
  - `max_iter < 1` and a NaN `tolerance` raise `ValueError` (an R error in `actionet-r`).
  - `decompose_action`, `run_archetypal_analysis`, `collect_archetypes`, `merge_archetypes` and `run_spa` raise `ValueError` for NaN
    or infinite input.
  - `collect_archetypes` takes `n_threads` and stops on Ctrl-C.

Deferred: deleting stale `C` keys on backed objects (P9.5).

Details: [P5_action.md](P5_action.md) ("Results").

---

## P6 - Network and downstream (2026-12-26, macOS; Linux 2026-12-27)

- Parent and libactionet: `core-cleanup/p6-network`, from `fbc3e96` / `111f7db`
- Build: Apple Clang 21, Accelerate, libomp, `-O3`

| Item | Tier |
|---|---|
| P6.1, P6.4, P6.6, P6.9-P6.11 | T0 |
| P6.3 diffusion | T2 (within 6e-15) |
| P6.5, P6.13 JSD kernel | T2 (Jaccard 0.99998 on 25k cells) |
| P6.7 float32 weights | T3, dtype only |

| Step | Dataset | Threads | Wall before -> after | Peak dRSS before -> after |
|---|---|---|---|---|
| `build_network` k\*nn | `scale_200k` | 4 | 422 -> 158 s | 6.3 -> 2.8 GB |
| `build_network` k\*nn | `scale_200k` | 14 | 145 -> 61 s | 9.7 -> 2.8 GB |
| `diffusion` | `scale_200k` | 14 | 3.4 -> 0.8 s | 5.7 -> 0.2 GB |
| `centrality` | `scale_200k` | 14 | 3.4 -> 0.3 s | 2.1 GB -> 3 MB |
| `run_actionet` | `scale_200k` | 14 | 281 -> 217 s | |

Suites: 1163 passed, 1 skipped; `tests/backed` with the native engine 374 passed, 9 xfailed (known layer gap), with the python engine
381 passed, 2 xfailed (D13); ctest 15/15; goldens 21/21. `actionet-r` against the new core: testthat 94/94. ThreadSanitizer: no
reports in the network code.

Changelog:

- Networks built with `jsd`, the default, change slightly, and layouts amplify that. On x86-64 they also depend on the CPU's SIMD level.
- `adata.obsp` networks have float32 weights (were float64). Results computed from them are the same.
- New: `build_network(deterministic=True)`, `run_actionet(network_deterministic=True)`, and `verbose` for `run_actionet`, `run_action`,
  `build_network`, `run_label_propagation` and `compute_node_colors`. Pipeline messages go to the `actionet.progress` logger if
  logging is configured, and to stdout otherwise.
- Ctrl-C stops diffusion, centrality and label propagation.
- `inplace=False` on backed data raises before the computation in every network function.
- `compute_archetype_centrality` takes `n_threads`.
- `build_info()["simd"]["jsd"]` reports the version of the `jsd` distance in use.
- R: NaN input to `buildNetwork` is an error.

Decisions: `DECISIONS.md` "Jensen-Shannon distance of `build_network`", "Graph weights are float32" and "Network determinism".

Deferred: color orientation (PL.6, with D17); SIMD dispatch for l2 and ip.

- **Linux check (2026-12-27):** passes on GCC 13 and conda-forge GCC 15; CI passes in all 8 jobs.
  - 200k cells at 1 / 4 / 16 / 48 threads: `build_network` k\*nn 2916 -> 1144, 595 -> 232, 165 -> 63 and 81 -> 29 s, peak 3.9-5.0 -> 2.4 GB;
    diffusion 2.5-5.6x and centrality 12-15x faster.
  - The portable build is as fast as `-march=native`. AVX-512 and AVX2 are equally fast here.
  - T0 against pre-P6 on 25k cells, except diffusion and imputation (T1) and the graph (T2, Jaccard 0.99998).
  - R rebuilt: testthat 94/94.
  - Found, not from P6: one ACTION test fails in `-march=native` builds (P6 Results).

Details: [P6_network_downstream.md](P6_network_downstream.md) ("Results").

---

## P7 - Batch correction and imputation (2026-12-27, macOS and Linux)

**Linux check (2026-12-27):** results, goldens, tests and R pass with OpenBLAS, MKL and conda-forge. Plain correction was 10% slower than
before P7 at 200k cells; since `1925ffb` it is 6-11% faster. Small and medium corrections at 48 threads with pthreads OpenBLAS stay slow
(thread contention in IRLB, older than P7; D22). Details: [linux_mkl/P7_LINUX_RESULTS.md](linux_mkl/P7_LINUX_RESULTS.md).

- Parent and libactionet: `core-cleanup/p7-batch-impute`, from `cc4000c` / `cceccb6` (P6's branch)
- Build: Apple Clang 21, Accelerate, libomp, `-O3`

| Item | Tier |
|---|---|
| P7.1 core and bindings, P7.5 threads, P7.7 imputation and plotting | T0 |
| P7.2 columns that corrections add to `A` and `B` | T3; everything else T1 |
| P7.3 within-group designs from labels | T1 |
| P7.4 missing batch labels raise | T3 for such input |
| P7.6 smoothing and PCA imputation of corrected reductions | T3 |
| P7.8 dominance threshold (D21) | T3 for within-group correction with few or unequal batches |

| Case | Before -> after |
|---|---|
| Correction, `scale_200k`, 14 threads, plain / grouped | 17.0 / 17.6 -> 16.3 / 15.2 s (within drift) |
| Grouped correction, 1M cells, 129 batches: peak | 2.3 -> 1.2 GB |
| Diffusion imputation, 2,000 features, `scale_200k` | 73.5 -> 56.5 s, 13.2 -> 2.7 GB |
| PCA imputation, same | 5.1 -> 2.9 s, 7.2 -> 3.2 GB |

Suites: 1237 passed, 1 skipped; `tests/backed` native 374 passed, 9 xfailed, python 381 passed, 2 xfailed; ctest 15/15;
`actionet-r` testthat 94/94.

Changelog:

- `correct_batch_effect` raises `ValueError` when a batch label is missing. It used to leave these cells out of the batch
  estimate silently.
- `smooth_kernel` and `impute_features(method="pca")` keep batch and basal corrections. They used to undo them.
- The columns a correction adds to `varm[*_A]` and `obsm[*_B]` change once, and no longer depend on the platform.
- Within-group correction judges whether a batch dominates a group by the batch's share of all cells, not by `1 / n_batches`. Groups
  that mix unequal batches in proportion are no longer merged or warned about.
  `batch_confounding["effective_max_batch_frac"]` is now an array with one threshold per batch.
- `basal_genes` and `features` accept a single name. A string used to be split into characters.
- The basal record lists the genes that were found, and counts the requested and matched ones.
- A plain correction removes `obs[f"{key}_groups"]` of an earlier grouped one (in memory only).
- Correcting another layer than the reduction's names both layers in the error.
- `inplace=False` on backed data raises before the computation in both corrections.
- `estimate_batch_groups(distance_metric="jsd")` raises for a reduction with negative values.
- `impute_features` raises for an unknown `method`, an unknown `norm_method` or `alpha` outside [0, 1], and takes `verbose`. An
  unknown `norm_method` also raises in `smooth_kernel` and `annotate_cells`.
- `_core`: `design_product` and `orthogonalize` replace the seven `orthogonalize_*` functions.

Decisions: `DECISIONS.md` "One correction core, label designs and reproducible history columns", "Corrected-reduction smoothing
semantics" and "Batch correction".

Deferred: deleting stale group labels from backed files (P9.5).

Details: [P7_batch_correction_imputation.md](P7_batch_correction_imputation.md) ("Results").

## D22 - IRLB without thread contention (2026-12-28, Linux and macOS)

- Parent and libactionet: `core-cleanup/d22-irlb-threads`, from `3dd93eb` / `865b7ea`
- Builds: GCC 13 with OpenBLAS (pthreads), GCC 13 with MKL and Intel OpenMP, conda-forge GCC 15; C++ tests also with Clang and LLVM OpenMP
- Machine: Xeon 8581C, 24 cores / 48 threads. Raw results and scripts: `/data/actionet_d22_check/results/`
- macOS: timings only (below). The test suites were not run there.

| Item | Tier |
|---|---|
| IRLB on sparse input, and corrections of it, 25k cells, in all three builds | T1 |
| `correct_batch_effect`, 25k cells, 16 threads against 1 | T0 |
| Dense input; Halko | same code path |

Plain correction / `reduce_kernel` with IRLB, 30 components, ms (synthetic) or s (real cells), P7 -> D22:

| Cells x genes | OpenBLAS, 8 threads | OpenBLAS, 48 threads | MKL, 48 threads |
|---|---|---|---|
| 600 x 300 | 28 / 20 -> 20 / 14 | 637 / 245 -> 33 / 25 | 29 / 23 -> 24 / 17 |
| 1,000 x 500 | 52 / 32 -> 44 / 27 | 4028 / 2263 -> 57 / 31 | 52 / 31 -> 35 / 20 |
| 2,000 x 1,000 | 224 / 390 -> 231 / 409 | 15977 / 28164 -> 137 / 196 | 151 / 263 -> 111 / 181 |
| 5,000 x 2,000 | 1446 / 706 -> 1510 / 665 | 25807 / 11871 -> 597 / 283 | 669 / 308 -> 561 / 268 |
| 10,000 x 3,000 | 7598 / 8629 -> 7701 / 8667 | 26332 / 28052 -> 1571 / 1853 | 1524 / 1615 -> 1463 / 1591 |
| `scale_25k` | | 4.8 / 4.2 -> 1.2 / 0.9 s | |
| `scale_200k` | | 12.2 / 9.4 -> 8.3 / 6.4 s | |

At 16 threads the real data takes 2.15 / 1.61 -> 1.95 / 1.45 s (25k) and 16.7 / 12.9 -> 14.7 / 11.4 s (200k). At 4 threads (25k) nothing
changes. Peak memory is the same.

With 100 components, 8 and 16 threads are 5-25% faster than P7. On one thread, C++ solves are 11% slower for 2,000 x 1,000 at 100 components and
32% slower for 5,000 x 2,000 at 200; at 30 and 50 they are not slower.

**macOS timings (2026-12-28):** M4 Pro (10 performance and 4 efficiency cores), Apple Clang 21, Accelerate, libomp. `1e899a0` / `865b7ea` (P7)
against `f3199e9` / `5b8d87c` (D22), built side by side and run in alternating processes. Median over rounds of the median of 5 calls (3 at 200k
cells). Plain correction / `reduce_kernel` with IRLB, 30 components, ms (synthetic) or s (real cells), P7 -> D22:

| Cells x genes | 4 threads (2 rounds) | 10 threads (2 rounds) | 14 threads |
|---|---|---|---|
| 1,000 x 500 | 50 / 31 -> 49 / 30 | 37 / 24 -> 41 / 26 | 46 / 29 -> 52 / 33 (4 rounds) |
| 5,000 x 2,000 | 2293 / 1114 -> 2172 / 1032 | 1080 / 501 -> 1177 / 556 | 966 / 456 -> 1034 / 486 (4 rounds) |
| 10,000 x 3,000 | 6320 / 7343 -> 6412 / 7232 | 3301 / 3592 -> 3365 / 3669 | 2824 / 3039 -> 2879 / 3126 (4 rounds) |
| `scale_25k` | | | 1.59 / 1.12 -> 1.59 / 1.12 s (3 rounds) |
| `scale_200k` | | | 13.6 / 10.1 -> 13.6 / 10.1 s (2 rounds) |

- Real data is not slower. The 200k rounds drift by about 15%, so they rule out only a large change.
- With 10 and 14 threads, D22 is 6-14% slower at 1,000 and 5,000 cells, in every round, and 2-3% slower at 10,000. With 4 threads it is 3-7%
  faster up to 5,000 cells. The cause was not profiled.
- On the real data, `S_r`, `B` and sigma of the reduction and the correction agree with P7 within 1e-13 of the largest entry.
- Raw results and scripts: `data/_p7_scratch/d22_macos/` (local).

Suites, the same in the three Linux builds: 1220 passed, 1 skipped; native engine 9 xfailed, python engine 3 xfailed; goldens 20 passed, 1 xfailed;
ctest 16/16. The new thread-count test was added after these runs and passes in all three; it fails on P7. `actionet-r` testthat 94/94.

Found on the way: `test_take_columns_dense_unique` failed once, with MKL. Its data came from `hash()`, which differs between processes, and 3 of
65,536 possible seeds miss the tolerance of the approximate logarithm, on P7 too. The seed is now fixed.

Changelog:

- `reduce_kernel`, `run_svd` and the corrections no longer slow down on machines with many threads and OpenBLAS.
- IRLB results on sparse and backed input change in the last digits, and no longer depend on the number of threads.

Decisions: `DECISIONS.md` "IRLB on sparse input does not depend on the thread count".

## P6-7 audit (2026-12-28)

- Parent and libactionet: `59e4271` / `2080449`, on `dev-core-cleanup`. Entry added afterwards, from the commits.
- Changes that matter on x86: hnswlib's `USE_SSE` prefetches stay inside the link lists (now vendor patch 3), the `jsd` kernels use unsigned integer
  arithmetic, and AVX-512 is chosen only if the CPU also has FMA.
- CI passes, and so do the checks on the Linux server (2026-12-29, [linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md)).
- AddressSanitizer on `test_hnsw_insert.cpp` at `2d7cf51`, x86-64 through Rosetta, Apple Clang: clean with SSE and with AVX2; a
  heap-buffer-overflow without patch 3.

## Vendored code (2026-12-28, macOS)

Branch `core-cleanup/vendored` in both repos, from `59e4271` / `2080449`. M4 Pro, Accelerate, libomp.

| Library | Before | After |
|---|---|---|
| Armadillo | 15.2.3 | 15.8.1 |
| hnswlib | 0.8.0, 3 edits | 0.9.0, the same 3 as patch files |
| aarand | commit `f61f6b0` (2022-08) | 1.1.0 |
| colorspace | license text missing | restored |
| StatsLib 3.4.0, gcem 1.18.0 | unused | removed |
| pcg (2014), fastapprox | | unchanged; they go with PL and P8 |

- **Outputs:** T0 after every step, against a capture of the starting point: all 11 golden steps on the synthetic data and on
  `scale_25k`, at 1 thread.
- **Suites:** after each upgrade, pytest 1290 passed, 1 skipped; ctest 16/16. `actionet-r` `bfaf1e8` with the final core (RcppArmadillo
  15.4.0): no warnings, testthat 94/94.
- **Sanitizers** (`test_hnsw_insert.cpp`, hnswlib 0.9.0): ThreadSanitizer reports data races without patch 1 and nothing with all
  patches. AddressSanitizer on x86-64 (Rosetta) reports a heap-buffer-overflow without patch 3 and nothing with it.
- **Time**, Armadillo 15.2.3 against 15.8.1 on `scale_50k`, all threads, mean of 4 alternating runs:
  `reduce_kernel` 2.35 / 2.37 s, `run_action` 14.06 / 13.92 s, `build_network` 5.94 / 5.94 s.

Checked on Linux with MKL on 2026-12-29. The hnswlib race fixes are submitted upstream and wait for a review
([HNSWLIB_UPSTREAM_PR.md](HNSWLIB_UPSTREAM_PR.md)).

---

## PI - Clean-room Block Lanczos SVD & module consolidation (2026-12-28)

- Branch: `dev-core-cleanup` in both repos (building on `78aecec` / `c4ca72a`)
- Build: AppleClang 21, Accelerate, Homebrew libomp, Release `-O3`, Apple M4 Pro (14 threads)

### Clean-room provenance & independence audit

- Deleted GPL-3 `irlba`-derived `src/libactionet/include/decomposition/svd_irbla.hpp` and `src/libactionet/src/decomposition/svd_irbla.cpp`, plus the single-vector broken-arrow helper `svd_lanczos` in `utils_decomp.{hpp,cpp}`.
- Authored [PI_lanczos_spec.md](PI_lanczos_spec.md) exclusively from 6 published academic papers (`[GK65]`, `[GLO81]`, `[DGKS76]`, `[WS00]`, `[BR05]` published mathematical equations, `[HRT08]`) by an isolated agent; audited and signed off by an independent spec reviewer; implemented from the spec alone (`include/decomposition/lanczos_driver.hpp`, `include/decomposition/svd_lanczos.hpp`, `src/decomposition/svd_lanczos.cpp`, `tests/test_svd_lanczos.cpp`) by a fresh agent after `svd_irbla.{hpp,cpp}` had been deleted.
- **Independence audit (`PI_lanczos_spec.md` §10.2) — Passed:**
  - Against original GPL-3 import (`5785927:svd_irbla.cpp`): `lanczos_driver.hpp` shares only 27 5-grams (Jaccard `0.0048`) and 2 8-grams (`i = 0 ; i < n ;`, `std :: min ( m , n )`) — zero algorithmic or non-boilerplate overlap.
  - Against `HEAD` pre-deletion `{svd_irbla.hpp, svd_irbla.cpp}`: pooled 5-gram Jaccard `0.0343` (209 shared), 8-gram Jaccard `0.0107` (81 shared), every single match accounted for by public `libactionet` API signatures, Armadillo/C++ boilerplate, or in-house MIT helpers from commits `5b8d87c`/`2080449`.
  - Zero matches for `irlba`, `irbla`, `bwlewis`, `irlb_`, `ALG_IRLB`, `svdIRLB`, `Len_res`, or `svratio` in active source.

### Work items & parity tiers

| Item | Tier | Evidence |
|---|---|---|
| Clean-room Thick-Restart Block Golub-Kahan-Lanczos (`block_size = 8`, `w = 64` at `k = 30`, full two-sided per-column DGKS, scale-invariant breakdown recovery, cluster-guarded thick restarts) | T3 | Matches ARPACK (`tol = 1e-13`) to `1.45e-7` (`scale_25k` `run_svd`), `1.25e-8` (`reduce_kernel`), `3.11e-9` (`correct_batch_effect`, leakage `7.7e-15`), `2.09e-9` / `1.39e-9` (flat spectrum `k = 30 / 50`) |
| Canonical naming (`ALG_IRLB -> ALG_LANCZOS = 0`, `svdIRLB -> svdLanczos`, `"irlb" -> "lanczos"`) | T3 (API rename) | Allowed Python set `{auto, halko, lanczos}`; auto-selection structure unchanged (sparse in-memory -> `"lanczos"`, dense / backed -> `"halko"`) |
| Shared `CpuOperatorBackend` (`include/decomposition/svd_backend.hpp`) serving both `lanczos_driver.hpp` and `halko_driver.hpp` | T0 dense Halko; T3 Lanczos | Isolates `Engine::Team` (zero BLAS/LAPACK calls, bitwise thread-count determinism) on sparse/backed-sparse operators while preserving `Engine::Blas` (`T0`) on dense operators |
| Block-only `MatrixOperator` + `Engine::Team` block filters in `RightFilteredOperator` | T0 | `matvec` / `rmatvec` are non-virtual 1-column wrappers over `matmat` / `rmatmat` (10 single-vector overrides deleted across 5 operator classes) |
| Deleted `SparseMatrixOperator::cache_transpose()`, `mirror_`, and pybind `caches_transpose()` | T0 | Block Lanczos runs faster without mirroring at `200k` (`3.92-4.10 s` vs `5.14 s`) and cuts overhead from `+1.03-1.10x` to `+0.04-0.08x` (saving 5.9 GB / 22.3x overhead on `200k` `reduce_kernel`) |
| Pybind11 SVD/kernel consolidation | T0 | 9 storage-specific functions (`run_svd_*`, `reduce_kernel_*`, `reduce_kernel_from_svd_*`) consolidated into 3 `with_operator` entry points (`_core.run_svd`, `_core.reduce_kernel`, `_core.reduce_kernel_from_svd`) |
| Removed `k_solve = k + 2` special case in `orthogonalization.cpp` | T3 (with Lanczos) | Guarded thick restarts (`r >= k + max(8, b)`) natively retain guard Ritz vectors across restarts |

### Benchmarks (Apple M4 Pro, 14 threads, `k = 30`, `seed = 0`, `tol = 1e-5`)

*Corrected by the PI audit below: four "Old IRLB" timings were outdated, so the speedups of those rows were too high. The
rows now hold the side-by-side numbers for IRLB; the Lanczos numbers are the original ones.*

| Workload | Dataset | Old IRLB (with mirror) | Halko-5 (oversample 10) | PI Block Lanczos (`b = 8`, no mirror) | Accuracy / Notes |
|---|---|---|---|---|---|
| `run_svd` (sparse CSR/CSC) | `scale_25k` (`780 MB` f64) | `0.94 s`, `+1.05x` RAM | `0.58 s`, `+56 MB` (`1.30%` err) | **0.54 s** CSR / **0.50 s** CSC, `+58-86 MB` (`0.07-0.11x`) | 3 restarts, 272 matvecs, err `1.45e-7`; Halko-10 `1.08 s` |
| `run_svd` (`k = 50`, sparse) | `scale_25k` | `3.30 s` | — | **1.52 s** | **2.4x** faster than old IRLB (was: 10.2x, against `15.5 s`) |
| `reduce_kernel` (sparse) | `scale_25k` | `1.0-1.12 s`, `+837 MB` (`1.07x`) | — | **0.66 s**, `+60 MB` (`0.077x` f64) / `+64 MB` (`0.123x` f32) | Max rel err `1.25e-8` |
| `correct_batch_effect` (sparse) | `scale_25k` | `1.3-1.59 s`, `+913 MB` | — | **0.99 s**, `+142 MB` (`0.18x`) | Max rel err `3.11e-9`, leakage `7.7e-15` |
| `run_svd` (sparse CSR/CSC) | `scale_200k` (`6.23 GB` f64) | `7.98 s`, `+6.5 GB` | `5.09 s`, `+202 MB` (`2.9%` err) | **3.92-4.10 s** CSR / **3.87 s** CSC, `+222 MB` (`0.035x`) | 3 restarts, 256 matvecs; faster than `cache_transpose=true` (`5.14 s`, `+6.54 GB`) |
| `reduce_kernel` (sparse) | `scale_200k` | `8.8-10.1 s`, `+6.2 GB` | — | **3.81 s** (`+277 MB`, `0.044x` f64) / **3.69 s** (`0.067x` f32) | **2.2x** faster, **5.9 GB (22.3x)** less RAM overhead |
| `correct_batch_effect` (sparse) | `scale_200k` | `12.4-16.3 s`, `+5.85 GB` | — | **6.03 s** (`+541 MB`, `0.087x`) | **2.1x** faster, `>5.3 GB` less RAM |
| Synthetic flat spectrum (`k = 30 / 50`) | `20,000 x 5,000` (`s1/s30 = 1.0168`) | `1.25 s` / `1.69 s` | `5.4%` err (`s1` off `3.6%`) | **0.73 s** / **0.90 s** | **1.4x / 1.5x** faster (was: 19x / 18x, against `13.9 s` / `16.4 s`); err `2.09e-9` / `1.39e-9` |
| `run_svd` (in-memory dense) | `scale_25k` filtered (`2.95 GB`) | `2.04 s` | **0.88 s** (`3.7%` err) | `1.22 s` | `1.6x` faster than old IRLB (was: 2.2x, against `2.67 s`), faster than Halko-10 (`1.39 s`); Halko stays dense default |
| `run_svd` (backed HDF5 sparse, `chunk_size = 8192`) | `scale_25k` / `scale_200k` | `32.44 s` / `255.17 s` | **5.39 s** / **42.58 s** | `7.89 s` / `58.83 s` | **4.1x / 4.4x** faster than old IRLB; faster than Halko-10 (`9.73 s` / `78.40 s`); Halko stays backed default (`1.38-1.46x` faster, fixed passes) |

Changelog:

- GPL-3 `irlba`-derived IRLB is removed and replaced by clean-room Thick-Restart Block Lanczos (`algorithm="lanczos"`, `ALG_LANCZOS = 0`, `svdLanczos`). Passing `algorithm="irlb"` raises `ValueError`.
- Sparse in-memory SVD, `reduce_kernel`, and `correct_batch_effect` are 2.0-2.2x faster at `200k` cells (2.4x at 25k with `k = 50`, 1.4-1.5x on flat spectra) and use `+0.04-0.08x` RAM overhead instead of `+1.03-1.10x` (saving 5.9 GB on `200k` `reduce_kernel`).
- `_core`: `run_svd`, `reduce_kernel`, and `reduce_kernel_from_svd` replace the nine `*_sparse` / `*_dense` / `*_backed_operator` bindings, and `caches_transpose()` is removed.

Decisions: `DECISIONS.md` "Public SVD surface: Lanczos, Halko" and "Clean-room Block Lanczos SVD & module consolidation (PI, 2026-12-28)" (both repos). R follow-ups (`ALG_IRLB -> ALG_LANCZOS`, `svdIRLB -> svdLanczos`, `"irlb" -> "lanczos"`) logged in `src/libactionet/TODO.md`. Details: [PI_irlb_cleanroom.md](PI_irlb_cleanroom.md), [PI_lanczos_spec.md](PI_lanczos_spec.md), [docs/svd_algorithm_benchmark.md](../../docs/svd_algorithm_benchmark.md).

---

## PI audit (2026-12-28)

- Branch: `core-cleanup/pi-audit` in both repos, from `ccfa79b` / `df5108d`.
- The audit found no correctness bugs. This phase adds one C++ option, removes and merges code, and corrects the records.
- Every code change is T0 at the default tolerance.

### Work items

| Item | Tier | Evidence |
|---|---|---|
| Lanczos tolerance in the C++ API (`svdLanczos`, `runSVD_InMemory`, `runSVD_Operator`, `reduceKernel_Operator`, `orthogonalize`) | T0 at the default | New tests in `test_svd_lanczos.cpp` and `test_kernel_correction.cpp`. Not in Python or R, decided by the user |
| Removed `gemv_t`, `spmv`, `spmv_t`, `SparseMatrixOperator::policy()`, the unused arguments of `project_out`, and an unreachable check in `svd.py` | T0 | No production caller here or in `actionet-r`. The one-column paths are still tested through `spmm` and `spmm_t` |
| One triangular solve, one scratch-tile loop and one safe division in `dense_kernels`, instead of copies in `utils_decomp.cpp` and the Lanczos driver | T0 | Direct tests in `test_dense_kernels.cpp` |
| `svd_small` moved out of `utils_decomp.cpp` (989 to 510 lines) | T0 | |
| `scale_25k` local goldens recaptured; the harness no longer falls back to IRLB items | - | They dated from 2026-12-01 |

T0 was checked in two ways. Captures before and after agree bit for bit on all 11 synthetic steps and on four `scale_25k` steps
(`reduce_kernel`, `reduce_kernel_backed`, `batch_correction`, `imputation`), at one thread. A scratch program hashed 88 solver
outputs that goldens don't reach (rank-deficient, zero, tiny and huge input, non-converged solves, unusual `work` and block sizes,
1 and 4 threads); all 88 are identical.

Suites: pytest 1301 passed, 1 skipped; backed suite with the native engine 374 passed, 9 xfailed; ctest 17/17. `run_svd` on
`scale_25k` is unchanged: 0.53 s at `k = 30`, 1.32 s at `k = 50`.

### Retired IRLB against Lanczos, side by side

IRLB from `78aecec`, built without opening its source. Same flags, BLAS and dependencies, 14 threads, alternating processes, seed 0.
Median of 3 runs, one for the 200k backed case. Error is the largest relative singular value error against ARPACK (`tol = 1e-13`).

| Workload (`k = 30` unless noted) | IRLB (s) | Lanczos (s) | Speedup | Error, IRLB | Error, Lanczos |
|---|---:|---:|---:|---:|---:|
| 25k sparse | 1.04 | 0.58 | 1.8x | 5.2e-9 | 1.5e-7 |
| 25k sparse, `k = 50` | 3.30 | 1.37 | 2.4x | 6.4e-7 | 4.6e-7 |
| 25k `reduce_kernel` | 1.17 | 0.68 | 1.7x | 1.3e-8 | 1.2e-8 |
| 25k `correct_batch_effect` | 1.59 | 0.99 | 1.6x | 6.6e-13 | 3.1e-9 |
| 25k dense, filtered | 2.04 | 1.29 | 1.6x | - | - |
| 25k backed | 32.44 | 7.92 | 4.1x | 5.2e-9 | 1.5e-7 |
| 200k sparse | 7.50 | 3.76 | 2.0x | - | - |
| 200k `reduce_kernel` | 8.69 | 3.95 | 2.2x | - | - |
| 200k `correct_batch_effect` | 12.31 | 5.94 | 2.1x | - | - |
| 200k backed | 255.17 | 58.55 | 4.4x | - | - |
| Flat spectrum | 1.25 | 0.91 | 1.4x | 5.0e-9 | 2.0e-9 |
| Flat spectrum, `k = 50` | 1.69 | 1.13 | 1.5x | 5.5e-9 | 1.9e-9 |

P4's flat matrix was not kept. This one is `scipy.sparse.random(20000, 5000, density=0.05, random_state=0)` with values from
`numpy.random.default_rng(0).standard_normal`; `sigma_1 / sigma_30 = 1.017`.

### Corrected claims

- "10.2x" and "18-19x" compared against IRLB timings of 2026-12-15, before the sparse products were multithreaded.
- Lanczos does not match or exceed IRLB's accuracy everywhere (table above). Both are within 1e-6.
- "~16 block passes" is 32-34 products of 8 columns.
- `wrappers_r/` was not audited in PI: it was deleted on 2026-07-21.
- The Lanczos driver cannot take a CUDA backend yet; Halko's can.
- `actionet-r` uses only the string `"irlb"`, not `ALG_IRLB` or `svdIRLB`.

### Not done

- **Downstream ARI check** (planned for PI): skipped, decided by the user. ACTION's discrete output is very sensitive to any change in
  the reduction (ARI 0.67-0.77 between k = 29, 30 and 31), so the check cannot separate a good solver from a bad one.
- **Block-size sweep and the backed solver default:** P8.15. **Backed Lanczos beyond 8 threads:** P8.9.
- **Linux server and `actionet-r`:** done on 2026-12-29 ("Linux checks before P8 and PL", below). CI passes at `7881320`: 1279 passed
  on the default engine, ctest 17/17.

---

## SPA rank tolerance (2026-12-28, macOS)

`run_action` and `decompose_action` lower `k_max` to the numerical rank of the reduction. T3 for low-rank reductions, T0 otherwise. Suites: 1304 passed,
1 skipped; ctest 17/17. Details: [P5_action.md](P5_action.md) ("Rank tolerance").

Changelog:

- Low-rank reductions no longer run levels past their rank, which started from rounding noise. An explicit `k_max` above the rank gives the usual
  warning, and a `k_min` above it raises `ValueError`. R's `runACTION` changes in the same way.

---

## Linux checks before P8 and PL (2026-12-29)

`cc3b34e` / `db6f3d7` on the Xeon 8581C, against D22. Details: [linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md).

- **Suites,** OpenBLAS and MKL: 1303 passed, 1 skipped; native engine 9 xfailed; goldens 20 passed, 1 xfailed; ctest 17/17. `actionet-r`: 94/94.
- **hnswlib and `jsd`:** sanitizers clean with GCC, 25k graphs T0 against D22, 200k `build_network` time unchanged; all three `jsd` kernels pass.
- **Lanczos against IRLB, real data:** 1.1-2.3x faster at 4, 16 and 48 threads. `reduce_kernel` at 200k takes 4.7 s at 48 threads (6.8 with IRLB) and 0.2 instead of 6.4 GB.
- **Fixed, small sparse input (T0):** with libgomp at 48 threads, Lanczos was up to about 15x slower than IRLB. A tiled copy with a small team made libgomp end and create threads
  around every product. Now it uses one thread or the whole team: a correction of 600 x 300 takes 50 instead of about 460 ms, and 48 threads are no longer much slower than 8.
- **Backed baseline for P8** recorded: 200k cells at 48 threads, Lanczos 352 s, Halko 159 s.
- **Not run then, done since:** the OpenBLAS ACTION workflow (passed on GitHub on 2026-12-29 and 2026-12-31), and the atlas profile (with P9, 2026-12-31).

Changelog:

- `reduce_kernel`, `run_svd` and the corrections no longer slow down on small sparse input on machines with many threads (GCC builds).

## P8 - Backed compute operators (2026-12-29 to 2026-12-30, Linux)

Spec: [P8_backed_compute_operators.md](P8_backed_compute_operators.md); steps: [P8_IMPLEMENTATION_PLAN.md](P8_IMPLEMENTATION_PLAN.md).
Branch `core-cleanup/p8-backed-ops` in both repos, base `113020e` / `d4a30cf`. Machine: Xeon 8581C, 48 threads; GCC 13.3, OpenBLAS
(pthreads), libgomp. Builds, scripts and raw results: `/data/actionet_p8_check/`. Everything here is Verified on that machine unless
marked Reported. MKL and Clang ran on 2026-12-31 ("Other builds"), and so did
macOS ([P8_MACOS_RESULTS.md](P8_MACOS_RESULTS.md)) and CI ([linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md), "Still open").

### Setup

- **Reference hashes** (`tests/backed/reference_products.py`): SHA-256 of every operator method (products of 1, 8 and 40 columns in both
  directions, indicator products, row statistics, column takes, specificity, `run_svd`) for CSR, CSC and dense files with several
  dtypes, three chunk sizes, 1, 8 and 48 threads, and three transforms; 3,168 cases, plus 216 on `scale_25k`. They reproduce on a
  second run. On the base, every untransformed sparse product is bitwise equal to the in-memory kernels.
- **New test bindings:** `_core.operator_product` (one `S X`, `S' X` or normal product) and `_core.backed_row_stats`.
- **Baseline suite:** 1303 passed, 1 skipped, 1 xfailed; native engine 374 passed, 9 xfailed; python engine 381 passed, 2 xfailed;
  goldens 20 passed, 1 xfailed; ctest 17/17, 16/16 without HDF5.
- **One pass before P8** (`tests/benchmark_backed_pass.py`, `S' D`, 48 threads, warm cache):

  | | 25k (65M nonzeros) | 200k (519M nonzeros) |
  |---|---:|---:|
  | Raw h5py read of `data` and `indices` | 0.37 s | 2.8 s |
  | Pass, 1 / 8 / 40 columns | 1.61 / 1.62 / 1.67 s | 14.3 / 17.1 / 17.1 s |
  | System time and page faults per pass | 1.0 s, 0.5M | 8.5-9 s, 4.1M |
  | Pass with a lazy transform, 8 columns | 2.04 s | 18.6 s |
  | Column take, 1-1000 columns, dense output | 0.28-0.99 s | 5.3-7.9 s |
  | Column take, 1-1000 columns, sparse output | 1.8-2.3 s | 15-20 s |

- A conda-forge environment in which h5py and `_core` share one libhdf5 (2.3.1) builds and passes the backed suite (383 passed). It
  serves the P8.4 tests.

### Slice A - correctness and lifecycle (P8.1, P8.2, P8.3, P8.5, P8.6)

| Item | Result | Tier |
|---|---|---|
| P8.1 exact `log1p` | One function (`lazy_transform.hpp`) for both operators and, at pseudocount 1, the native persisted transform. fastapprox removed; its notice is in `vendor/notices/`. | T3 with a lazy transform; T0 otherwise |
| P8.2 | Parity tests for `annotate_cells` with a lazy transform (`actionet` and `vision`); the `vision` path passes `n_threads`. | T0 |
| P8.3 views and shapes | `open_backed_operator_for` rejects views and shape mismatches with `ValueError`. | T0 for valid input |
| P8.5 lock errors | `BackedFileLockError` from HDF5's error stack; only it is retried; other open errors carry HDF5's reason. | T0 |
| P8.6 lifecycle | `close()` frees the chunk cache; closed operators raise `ValueError`; no Python constructors. | T0 |

- **Suite:** 1474 passed, 1 skipped, 1 xfailed; native engine 545 passed, 9 xfailed; python engine 552 passed, 2 xfailed; goldens 20
  passed, 1 xfailed; ctest 17/17, 16/16 without HDF5; 0 compiler warnings. 171 new tests.
- **Reference hashes:** all 2,256 cases without a transform or with row scaling only are unchanged, `scale_25k` included. All 1,128
  cases with `log1p` changed.
- **Size of the change:** transformed values of `scale_25k` change by at most 5.4e-4 relative (Reported). Native persisted values:
  with float64 output about 2% change by one unit in the last place; with the default float32 output none (Reported). The goldens
  pass; the harness compares by tier on this machine, so a last-digit change would show only on the capture machine.
- **Time of a transformed pass,** 25k, 8 columns: 2.04 -> 1.65 s at 48 threads (the transform now runs on the team), 3.03 -> 3.03 s
  at 1 thread; with 1 column at 1 thread 2.10 -> 2.39 s. Untransformed passes are unchanged.
- **Cost of the exact transform** (moved here from `DECISIONS.md`; one pass `S' D` with 8 columns over `scale_25k`, median of 3 alternating
  rounds of 3 warm passes; before slice C):

  | | `fastlog`, serial transform | `log1p`, transform on the team |
  |---|---:|---:|
  | 1 thread | 2.83 s | 2.99 s |
  | 48 threads | 2.00 s | 1.76 s |
  | untransformed, 1 / 48 threads | 2.40 / 1.68 s | 2.42 / 1.68 s |

  The transform itself takes 0.57 s on one thread (was 0.43 s) and 0.08 s on 48 (was 0.32 s, serial).
- **Deviation:** the transform uses the team only from 2^20 values per chunk. Below that, a whole-team region between products that
  size their own teams made small chunks up to 100x slower with libgomp (Reported): a 3,000 x 2,000 fixture in 22 chunks took 280-820 ms
  per product at 48 threads with a threshold of 4,096 values, against 3-9 ms untransformed. Below 2^20 values (9-13 ms of `log1p`) the
  serial transform is cheaper. Since slice C only the dense operator uses this threshold, and it stays there for another reason (slice C,
  "the dense operator keeps the threshold").
- **Cost found later** (closing checks): backed `normalize_anndata` takes about 10-14% longer, 26.5 -> 30.4 s at 200k. See "Closing checks".
- **Found:** `HDF5_USE_FILE_LOCKING=TRUE` or `BEST_EFFORT` overrides the unlocked retry of a read-only open, so a file held by a
  writer then fails with a lock error. Recorded as a known edge in `DECISIONS.md`.

Changelog:

- Lazy transforms of backed data use the exact `log1p`; results change by up to 0.05%.
- Backed views raise `ValueError` instead of silently using the whole file.
- `actionet.io.BackedFileLockError`; a wrong path or a missing layer fails at once, with HDF5's reason.

### Slice B - HDF5 layer (P8.4, P8.14 in part)

| Item | Result | Tier |
|---|---|---|
| P8.4 guard | `H5Guard` (`io/h5_guard.hpp`): a process-wide recursive mutex around every HDF5 call sequence of libactionet, with an optional outer lock taken before it and released after it. | T0 |
| Decision 4 | With one shared libhdf5, `check_hdf5_runtime` installs `h5py._objects.phil` as the outer lock, per HDF5 section. With two libraries, nothing. | T0 |
| P8.14 reader | `SparseChunkReader` and `DenseSlabReader` (private) own the HDF5 identifiers. No `<hdf5.h>` and no `hid_t` in the public operator headers; defaulted moves; a throwing constructor leaves nothing open. | T0 |
| P8.14 one open | `create_backed_operator` calls `H5Fopen` once (was 3). | T0 |
| Follow-up 4.2 | One set of read helpers in `_h5_utils.hpp`, used by the operators and by `h5ad_matrix_io.cpp`. | T0 |

- **Suite:** 1488 passed, 2 skipped, 1 xfailed; native engine 557 passed, 1 skipped, 9 xfailed; python engine 564
  passed, 1 skipped, 2 xfailed; goldens 20 passed, 1 xfailed; ctest 19/19, 17/17 without HDF5 (`h5_guard` is not
  compiled there); 0 compiler warnings. 14 new Python tests and one new C++ test (`backed_h5_layer`); the new skip
  is the opt-in stress test.
- **Shared libhdf5** (conda-forge, HDF5 2.3.1, one library): `tests/backed` gives 566 passed, 1 skipped, and
  both C++ HDF5 tests pass. The outer lock is `phil` there, and is absent in the pip build (two libraries); a test
  asserts the branch in each environment.
- **Stress test** (opt-in, 4 threads, 2 operators on one file, h5py reads, 30 s): passes in both environments.
  `ACTIONET_RUN_HDF5_STRESS=1 python -m pytest tests/backed/test_hdf5_concurrency.py -m stress -q`.
- **Reference hashes:** all 3,168 cases and the 216 of `scale_25k` are unchanged; no untransformed product differs
  from the in-memory kernels.
- **Guarded sections** (Reported): opening an operator takes 6, a pass over `scale_25k` 14 (two per chunk), closing 1.
- **Cost of the outer lock** (Reported; shared libhdf5, `tests/benchmark_backed_hdf5_guard.py`, `chunk_size=1`, 40,000
  sections): 1.86 us per section with the mutex alone, 2.07 us with `phil`: 0.2 us more.
- **Pass time** (Reported), `scale_25k`, against slice A: the median ratio over the 18 cases is 1.03. Reading and decoding are
  unchanged (1 column at 1 thread: 1.68 and 1.69 s). The case of 40 columns at 1 thread took 5.5 s against 4.4 s in
  the slice A run and 6.5 s before P8. In one C++ program, the libraries of slice A and slice B both take 4.9 to
  5.7 s for it: the difference comes from placement, not from this slice.
- **Found** (Reported): with the outer lock, a Python thread that keeps the GIL busy costs each section two waits of the
  switch interval: 9.8 ms per section, against 0.2 us with a free GIL. Recorded as a known edge in `DECISIONS.md`.
  The reader has `read_chunk_native` (one section per chunk instead of two) for the decode rewrite.
- **Deviation:** dense operators open with the 4 KiB data sieve buffer of the sparse operator, because the file is
  opened before its kind is known. The direct C++ constructors report a failed open as
  `BackedSparseMatrixOperator:` or `BackedDenseMatrixOperator:` instead of `inspect_matrix:`.

Changelog:

- Native HDF5 calls are serialized, and share h5py's lock when h5py and ACTIONet use one libhdf5: backed reads
  from several Python threads no longer run inside HDF5 together.
- Opening a backed operator opens the file once instead of three times.

### Slice C, first part - block products and the block planner (P8.9, P8.14)

Not yet used by the operators.

- **Block API of the sparse kernels** (`spmm_block`, `group_sum_block`, `sums_block`, `pack_rows`): a matrix processed in
  consecutive blocks of its outer slices. A same-format block writes its own output rows; a cross-format block adds to the output,
  in place when the output is stored by row. Blocks in order give the bits of the whole-matrix kernel (T0): 23,976 block sequences
  compared with `memcmp`, for CSR and CSC, float64, float32 and implicit ones, 1 to 48 threads, partitions from one block to one
  block per slice.
- **Existing kernels:** same bits (goldens and suite pass; ctest 18/18, 17/17 without HDF5). Products at 48 threads, 200,000 x
  30,000 with 1e8 nonzeros: new/base between 0.92 and 1.02 (Reported, measured while another build was running).
- **Layout changes in the same commit** (not in the plan): the chunk-bounds sample of the cross-format gather is counted by the team;
  packed rows of `X` and tile buffers start on cache lines; `sparse_kernels.cpp` is compiled with `-falign-loops=64` where the
  compiler has it. Without them the kernels' speed changed by 25-50% with where code and memory happened to land (Reported).
- **Checked on an idle machine:** CSR column sums and `group_sum` over rows at 1 thread looked 9-10% slower than the base. With
  address randomization off, base and new are equal (0.18-0.19 s and 0.41-0.49 s), and the base is then as slow as the slower new
  runs. The difference comes from memory placement, not from the code.
- **Whole against blocks,** CSR `A' X`, 25,000 x 30,000 with 60M nonzeros, row-major output, transpose included (Reported): 8 blocks
  cost 1.00 / 0.98 / 1.03x at 1 thread and 1.01 / 1.18 / 1.17x at 48 threads for 1 / 8 / 40 columns; 64 blocks 1.5-1.9x at 48
  threads. A cross-format block costs 0.15-0.25 ms of fixed overhead at 48 threads.
- **`BlockPlanner`** (`block_planner.hpp`, no HDF5): equals the constructor's rule and `next_block_end_` on 3,995 random matrices;
  adds a limit on the nonzeros of a block (for 32-bit block offsets) and the dense slab rule with chunk alignment.

### Slice C, second part - decode, products on the kernels, block visitor (P8.7, P8.8, P8.9, P8.14)

The sparse operator now uses the block kernels and the planner of the first part. Re-run independently and in agreement
(Verified): the suite, the shared-libhdf5 suite, both reference comparisons, and the pass times at 25k (48 and 1 threads) and
200k (48 threads): 0.22 / 0.23 / 0.27 s and 1.57 / 1.62 / 1.84 s for 1 / 8 / 40 columns at 48 threads. The other measurements
are marked Reported: made by the implementing agent, alone on the machine.

| Item | Result | Tier |
|---|---|---|
| P8.8 decode | One guarded read per block at the widths of the file into buffers that are kept; one pass for index checks, `int32` or `int64` indices with a block-local `indptr`, value conversion and the lazy transform; in place where the widths agree; float32 stays float32 without a transform; pattern-only reads. | T0 |
| P8.7 non-canonical files | A row with unsorted or duplicate indices is canonicalized in the decode: sorted, duplicates summed in stored order before the transform, explicit zeros kept. | T2 for such files; T0 otherwise |
| P8.9 products | `matmat`, `rmatmat`, `rmatmat_indicator` and `rowStats` call `spmm_block`, `group_sum_block` and `sums_block` per block. The four product loops are deleted. | T0 |
| P8.9 teams | Every region of the backed sparse code uses one thread or the whole team (GNU OpenMP). The 8-thread cap of the column scan and the teams of the block width and of the number of archetypes are gone. | T0 |
| P8.9 interrupts | `cancellation_point()` once per block and per dense slab; backed specificity, `vision`, marker statistics, guide calling and column takes run through `interruptible()`. | T0 |
| P8.14 planner | The operator plans its blocks with `plan_blocks`, with the honest byte estimate and the 2^31 - 1 limit. | T0 (block sizes change for explicit byte targets and at the cap) |
| P8.14 visitor | `for_each_block(visitor, content)` with `backed::DecodedBlock`; the specificity scans use it; no `friend` of the operator is left. | T0 |

- **Suite:** 1584 passed, 2 skipped, 1 xfailed; native engine 653 passed, 1 skipped, 9 xfailed; python engine 660
  passed, 1 skipped, 2 xfailed; goldens 20 passed, 1 xfailed; ctest 20/20, 17/17 without HDF5; 0 compiler
  warnings. 96 new Python tests (`test_backed_block_products.py`: 77, `test_backed_interrupt.py`: 19) and one new
  C++ test (`block_decode`; `backed_h5_layer` gained the visitor checks). No new skip or xfail.
- **Shared libhdf5** (conda-forge, HDF5 2.3.1): `tests/backed` gives 662 passed, 1 skipped.
- **Reference hashes (the gate):** all 3,168 cases and the 216 of `scale_25k` are unchanged (`0 differ, 0 missing,
  0 new`), and no untransformed product differs from the in-memory kernels. The script now takes 49 s for the small
  fixtures and 146 s with `scale_25k` (it took 2-3 and 7 minutes).
- **Outside the script** (Reported): 832 hashes of specificity on files with negative values (the support passes;
  CSR and CSC, float64 and float32, 1 and 4 columns, labels with unassigned cells) and of dense takes with more
  than 4,096 rows are equal to the build before this part.
- **One pass `S' D`** (Reported; `tests/benchmark_backed_pass.py`, default `chunk_size=8192`, warm cache, seconds):

  | | 25k, 48 threads | 25k, 8 | 25k, 1 | 200k, 48 | 200k, 8 | 200k, 1 |
  |---|---:|---:|---:|---:|---:|---:|
  | 1 column | 0.220 | 0.235 | 0.365 | 1.57 | 1.72 | 2.39 |
  | 8 columns | 0.215 | 0.249 | 0.518 | 1.65 | 1.84 | 3.58 |
  | 40 columns | 0.255 | 0.372 | 0.923 | 1.84 | 2.72 | 8.43 |
  | lazy transform, 1 column | 0.240 | 0.315 | 0.957 | 1.74 | 2.45 | 8.55 |
  | lazy transform, 8 columns | 0.250 | 0.332 | 1.040 | 1.83 | 2.53 | 9.59 |
  | lazy transform, 40 columns | 0.269 | 0.442 | 1.495 | 1.98 | 3.46 | 12.64 |
  | before P8, 1 / 8 / 40 columns | 1.61 / 1.62 / 1.67 | 1.60 / 1.61 / 2.10 | 1.72 / 2.48 / 6.46 | 14.3 / 17.1 / 17.1 | 14.8 / 18.6 / 24.6 | |
  | raw h5py read of `data` and `indices` | 0.34 | | | 2.56 | | |

  A pass with one column takes 0.65 (25k) and 0.61 (200k) times the raw read; the target was 1.5. System time per
  pass: 0.12-0.22 s at 25k (was 1.0 s) and 0.9-1.1 s at 200k (was 8.5-9 s); the raw read has 0.24-0.27 and 1.9-2.0 s. Page
  faults per pass: 0 to 700 at 25k, 7,300 with 40 columns (was 0.5M), and up to 16,000 at 200k (was 4.1M); the raw read has
  1,800 and 17,000. Over all runs the raw read took 0.34-0.37 s at 25k and 2.56-2.79 s at 200k.
- **Share of a pass** (Reported; `_core.backed_block_profile`, read / decode / products in percent of the pass):

  | | 48 threads | 8 threads | 1 thread |
  |---|---|---|---|
  | 25k, 1 column | 93 / 1 / 6 | 87 / 2 / 11 | 58 / 11 / 28 |
  | 25k, 8 columns | 91 / 1 / 7 | 82 / 2 / 15 | 43 / 8 / 48 |
  | 25k, 40 columns | 82 / 1 / 15 | 56 / 1 / 41 | 24 / 4 / 71 |
  | 200k, 1 column | 92 / 1 / 7 | 85 / 2 / 12 | 60 / 10 / 30 |
  | 200k, 8 columns | 92 / 1 / 7 | 81 / 2 / 16 | 40 / 7 / 52 |
  | 200k, 40 columns | 82 / 1 / 17 | 55 / 2 / 43 | 18 / 3 / 78 |
  | 25k, lazy transform, 1 column | 84 / 10 / 5 | 64 / 28 / 9 | 24 / 64 / 12 |

  The read is 0.20 s at 25k and 1.45 s at 200k for every thread count: a pass is now limited by the serial HDF5
  read. The rest of a pass with 40 columns is the packing of `X` and the transposed output.
- **Peak RSS** (Reported): a process that runs passes over `scale_25k` and nothing else grows by 135-154 MB (was
  501-536 MB). The benchmark's own peak, which includes the column takes, is 664 MB at 25k (was 805) and 2,075 MB
  at 200k (was 2,223).
- **Column takes** (Reported, 1-1000 columns, 48 threads): sparse output 0.30-0.78 s at 25k (was 1.8-2.3) and
  2.2-5.7 s at 200k (was 15-20); dense output of a CSR file, whose scan is unchanged, 0.18-0.73 s and 3.9-5.3 s.
- **`run_svd`,** 30 components, raw counts, one run (Reported; before: "Backed SVD baseline" of
  `linux_mkl/PRE_P8_LINUX_RESULTS.md`), seconds:

  | Threads | 25k, Lanczos | 25k, Halko | 200k, Lanczos | 200k, Halko |
  |---|---|---|---|---|
  | 8 | 44-45 -> 6.6 | 22-25 -> 4.1 | 352-353 -> 46.0 | 179-180 -> 30.6 |
  | 48 | 44-46 -> 6.0 | 20 -> 3.3 | 351-353 -> 41.9 | 159-160 -> 21.4 |

- **Cost of a whole-team region per block** (Reported; idle machine, `tests/benchmark_backed_block_overhead.py` and
  a bare libgomp region after a serial gap). A region on 48 threads costs 8-15 us while the team is still spinning
  (gaps up to 3 ms) and 0.15 ms in the median after a gap of 10-30 ms (0.3-0.4 ms at the 90th percentile; 0.07 ms
  on 8 threads). The 12 ms of slice A were measured next to another job. At the default block size a block is read
  in 26-28 ms, decoded in 0.3 ms and multiplied in 1.7-2.1 ms at 48 threads, so the regions cost below 1% of a
  pass.
  For blocks below about 100,000 nonzeros the team does not pay: per block of 6,800 nonzeros and 8 columns, the
  product took 33-39 us on one thread, 50-53 us on 8 and 66-67 us on 48. Hence the thresholds below.
- **Small fixtures against the build before this part** (Reported; 3,000 x 2,000, 1,530 timed cases): the median
  ratio is 0.59; 0.19 with one row per block, 0.57-0.72 with 137 rows per block. With the whole file in one block,
  which stays in the buffers, the median is 0.77-0.86, and products and row statistics that take 0.2-0.5 ms are
  0.2-0.6 ms slower than the former loops (the kernels check indices and prefetch, and `rowStats` makes one pass
  per sum).
- **Deviation: kernel calls per block use a parallel threshold of 131,072 multiply-adds** instead of the kernels'
  32,768 (`block_execution_policy()`, GNU OpenMP only; results do not depend on it). With the kernels' default,
  cross-format products with 8 columns on blocks of 137 rows (13,600 nonzeros) were up to 2 times slower than
  before this part at 48 threads (4.6-5.2 against 2.2 ms per product of the small fixture).
- **Deviation: the decode has its own thresholds** in the kernels' unit: 262,144 nonzeros for index checks alone,
  65,536 with a conversion or row scaling, 10,923 with `log1p` (about 0.1 ms on one thread). With `log1p` on
  blocks of 6,800 nonzeros the team took as long as one thread.
- **Deviation: the dense operator keeps the threshold of 2^20 values** for its `log1p` pass, and the two loops over
  the archetypes at the end of a specificity computation keep a team of the number of archetypes for the dense and
  the in-memory paths. With the whole team, dense products of a 600 x 400 fixture took 30-60 ms instead of 3 ms
  and a dense specificity 33 ms instead of 3 ms at 48 threads: the regions compete with the BLAS threads. The
  comment of `kLazyTransformMinParallel` now gives this reason.
- **Deviation:** the dense take of a CSR file takes a block through the decode when its scan finds a row that is
  not canonical, so that duplicates are summed there too. Canonical files keep the scan and the point reads.
- **Deviation:** `Obs` of the backed specificity is `spmm_block` per block instead of the loop over the
  archetypes. The hashes are unchanged; with non-finite stored values the result no longer depends on the thread
  count (the loop skipped cells with a zero membership).
- **Found:** the support pass of the specificity of a CSC file has two forms that differ by rounding, chosen by
  whether more than one thread and more than one column are used. Kept as it was (T0); unifying it is T2.
- **Found:** one case is slower than before this part: `S X` with 40 columns on blocks of 4 rows (6,800 nonzeros)
  at 48 threads, 1.5 against 1.1 s per pass over `scale_25k`. All other cases from 4 rows per block on are faster.
- **Found:** a team on all 48 CPUs is sensitive to other load. In one of three timing runs of the small fixtures,
  four products took 6 to 420 ms instead of 0.1 to 2 ms at 48 threads, for a few seconds. And right after an
  operator with 8 threads, the first regions of one with 48 threads took about 4 ms each in some runs (libgomp
  creates the 40 threads again). Neither appears with one operator on an idle machine.
- **Found:** buffers below 32 MB can stay in the allocator's heap after `close()` (glibc's mmap threshold); the
  memory test now uses buffers above it.
- **Tests changed:** `_BYTES_PER_NNZ` is 12 instead of 16 in `test_backed_operator_parity.py` and
  `test_memory_regression.py` (explicit byte targets and the cap: `target_chunk_nnz` is 4/3 of before);
  `test_close_frees_chunk_cache` uses 16M nonzeros and 13 bytes per nonzero.
- **Not verified here:** LLVM and Intel OpenMP (their branches compile; they were not built or run), macOS, MKL.

Changelog:

- One pass over a backed sparse matrix takes about 0.6 times the raw read instead of 4-5 times: `run_svd` on
  backed data is 7 times faster.
- Backed products are bitwise equal to the in-memory ones for every chunk size and thread count.
- Backed files with unsorted or duplicate indices give the results of the canonical matrix.
- Ctrl-C stops backed solves, specificity, annotation, guide calling and column takes within one block.

### Slice D1 - resident mode (P8.11, first part)

Backed solves keep a sparse matrix in memory after their first pass when it fits a budget; prefetch (D3) and the
fused pass (D2) are not part of this slice. Re-run independently and in agreement (Verified): the suite, the shared-libhdf5
suite, the reference comparisons with the store off and on, and `run_svd` at 48 threads (streaming -> resident): 25k Halko
3.2 -> 1.1 s, Lanczos 6.8 -> 0.9 s; 200k Halko 25.4 -> 7.5 s, Lanczos 50.5 -> 5.7 s, with a peak of 6.5 GB instead of 0.5-0.6 GB.
The other measurements were made by the implementing agent, alone on the machine (Reported). GB are 10^9 bytes.

| Item | Result | Tier |
|---|---|---|
| Resident store (C++) | `resident_budget_bytes` at construction; the operator keeps every planned block it decodes when `residentDecodedBytes() <= budget`, each in a `DecodedBlock` of exactly its size. Later requests read and decode nothing. `residentCapable()`, `residentBytes()`, `residentDecodedBytes()`; `BlockProfile` reports them and `blocks_from_store`. | T0 |
| Partial stores | Blocks are kept one by one: a pass that ends early (visitor exception, cancellation, a block that fails its checks) leaves its blocks, and the next pass reads only the others. | T0 |
| Pattern first | A block first requested without values is kept as a pattern; the first request for its values reads it again and replaces it. | T0 |
| Allocation failure | `std::bad_alloc` while a block is kept frees the store, ends resident mode for that operator, and the same block is loaded through the streaming buffers: the pass sees every block once. | T0 |
| Budget policy (Python) | `actionet.io._resident`: `min(0.25 * limit, 0.5 * available)`; limit = physical memory, cgroup v2/v1 limits of the process's group and its parents, `RLIMIT_AS`; `False` / `"auto"` / `True`. | - |
| API | `backed_resident="auto"` and `backed_resident_budget_mb=None` on `run_svd`, `reduce_kernel`, `reduce_kernel_from_svd`, `correct_batch_effect`, `correct_basal_expression`; `open_backed_operator_for(..., resident=False, resident_budget_bytes=None)`; `_core.create_backed_operator(..., resident_budget_bytes=0)`. | T0 |
| Dense files | The option is accepted and ignored: a dense operator reads every pass (slice E). | T0 |

- **Suite:** 1688 passed, 2 skipped, 1 xfailed; native engine 705 passed, 1 skipped, 9 xfailed; python engine 712
  passed, 1 skipped, 2 xfailed; goldens 20 passed, 1 xfailed; ctest 21/21, 17/17 without HDF5; 0 compiler
  warnings. 104 new Python tests (`tests/backed/test_backed_resident.py`: 48, `tests/test_resident_budget.py`: 52,
  `test_memory_regression.py` Part E: 4) and one new C++ test (`backed_resident`). No new skip or xfail. The three
  backed C++ tests also pass under ASan and UBSan.
- **Shared libhdf5** (conda-forge, HDF5 2.3.1): `tests/backed` gives 714 passed, 1 skipped.
- **Reference hashes, streaming and resident:** all 3,168 cases and the 216 of `scale_25k` are unchanged in both
  modes (`0 differ, 0 missing, 0 new`, four runs), and with `--memory` no untransformed product differs from the
  in-memory kernels. `reference_products.py --resident` creates every operator with the largest budget and checks
  that every sparse one is resident. It takes 33 s for the small fixtures and 84 s with `scale_25k`, against 49
  and 143 s streaming.
- **One pass `S' D`** (`tests/benchmark_backed_resident.py passes`, default `chunk_size=8192`, warm cache; median
  of 3 runs of 3 to 5 passes each; seconds). The three backed columns are bitwise equal to the in-memory product in
  every run:

  | | streamed pass | pass that fills the store | later pass | in-memory kernel |
  |---|---:|---:|---:|---:|
  | 25k, 48 threads, 1 / 8 / 40 columns | 0.225 / 0.242 / 0.262 | 0.361 / 0.356 / 0.387 | 0.012 / 0.015 / 0.039 | 0.014 / 0.015 / 0.039 |
  | 25k, 1 thread | 0.336 / 0.485 / 0.949 | 0.469 / 0.593 / 1.197 | 0.115 / 0.240 / 0.770 | 0.194 / 0.310 / 0.841 |
  | 200k, 48 threads | 1.65 / 1.73 / 1.96 | 2.73 / 2.73 / 2.97 | 0.104 / 0.126 / 0.308 | 0.131 / 0.138 / 0.329 |
  | 200k, 1 thread | 2.60 / 3.36 / 8.43 | 3.49 / 4.20 / 9.40 | 0.93 / 1.59 / 5.69 | 1.39 / 2.25 / 5.90 |

  A later pass costs what the in-memory kernel costs (`_core.operator_product` on the scipy matrix) or less:
  0.8-1.0 times at 48 threads and 0.6-1.0 times at 1 thread, where the in-memory call has a fixed cost of about
  0.07 s at 25k and 0.2-0.7 s at 200k that the kept blocks do not have (not investigated). The filling pass costs
  0.11-0.25 s more than a streamed pass at 25k and 0.8-1.1 s more at 200k: the store is new memory, which the
  kernel has to map and zero.
  One of the nine timings of a later pass at 48 threads was 0.09 s instead of 0.012 s (25k, 1 column, first run,
  right after 4 GB had been written to disk); the two repeats gave 0.012 s.
- **`run_svd`,** 30 components, raw counts, seed 0, one run per configuration, each in its own process
  (`tests/benchmark_backed_resident.py solve`; seconds, streaming -> resident):

  | Threads | 25k, Halko | 25k, Lanczos | 200k, Halko | 200k, Lanczos |
  |---|---|---|---|---|
  | 8 | 4.41 -> 2.34 | 6.79 -> 1.45 | 32.5 -> 17.7 | 50.1 -> 10.9 |
  | 48 | 3.08 -> 1.05 | 6.30 -> 0.87 | 22.0 -> 7.61 | 47.3 -> 5.87 |
  | peak RSS of the process, 8 threads (GB) | 0.41 -> 1.06 | 0.42 -> 1.07 | 0.56 -> 6.66 | 0.61 -> 6.72 |
  | peak RSS of the process, 48 threads (GB) | 0.40 -> 1.05 | 0.41 -> 1.06 | 0.55 -> 6.66 | 0.61 -> 6.71 |

  The peak is that of the whole process: Python and its imports take 0.23-0.33 GB before the call.
  The store holds 0.78 GB at 25k and 6.23 GB at 200k (12 bytes per nonzero plus the offsets). Halko makes 12
  passes and Lanczos 28; one of them reads the file (0.33-0.35 s at 25k, 2.4-2.6 s at 200k). With the matrix kept,
  Lanczos is faster than Halko in all four cases; streamed it is slower in all four. The streaming times are
  within 9% of slice C's (3.3 / 4.1 / 6.0 / 6.6 s at 25k, 21.4 / 30.6 / 41.9 / 46.0 s at 200k), except Lanczos at
  200k and 48 threads (47.3 against 41.9 s).
- **`reduce_kernel`,** 30 components, seed 0, on the file that `normalize_anndata` wrote (defaults: float32
  values; the `reduce_kernel_backed` step of `perf_baseline.py`), the file read into the page cache before every
  run (seconds, streaming -> resident):

  | Threads | 25k, Halko | 25k, Lanczos | 200k, Halko | 200k, Lanczos |
  |---|---|---|---|---|
  | 8 | 5.76 -> 4.02 | 9.50 -> 3.42 | 38.8 -> 25.4 | 52.8 -> 19.8 |
  | 48 | 4.66 -> 2.70 | 8.93 -> 2.61 | 28.5 -> 15.8 | 46.7 -> 14.7 |
  | peak RSS of the process, 8 threads (GB) | 0.42 -> 0.82 | 0.41 -> 0.83 | 0.59 -> 4.66 | 0.62 -> 4.70 |
  | peak RSS of the process, 48 threads (GB) | 0.42 -> 0.81 | 0.40 -> 0.82 | 0.58 -> 4.66 | 0.62 -> 4.69 |

  The float32 matrix stays float32 in the store: 8 bytes per nonzero, 0.52 and 4.16 GB. Halko makes 14 passes,
  Lanczos 42 at 25k and 34 at 200k. The time includes `persist_updates`, which rewrites the file: 1.7 s at 25k
  and 9.5 s at 200k, so with the matrix kept most of a backed `reduce_kernel` is writing its result.
- **The same reduction with a lazy transform** on the raw counts instead (48 threads; float64, 12 bytes per
  nonzero kept; the transform then runs once instead of in every pass): Halko 5.92 -> 3.22 s and Lanczos
  11.9 -> 3.12 s at 25k; Halko 43.1 -> 20.4 s and Lanczos 75.0 -> 18.8 s at 200k. `create_lazy_transform` itself
  raises the process to 1.1-1.2 GB before the solve, so the peak of these runs says nothing about streaming.
- **Default budget on this machine:** 50.6 GB (47.2 GiB): a quarter of 202.6 GB of physical memory; no cgroup
  limit, 198-199 GB available.
- **Memory of the store** (`test_memory_regression.py`, Part E; 24M nonzeros, 275 MiB decoded): the process grows
  by 275-286 MiB in the filling pass, by nothing in later passes, and `close()` gives 275-282 MiB back. One byte
  over the budget, `"auto"` keeps nothing and the peak grows by 17-53 MiB, as without a budget (a block takes 37
  MiB while it is decoded).
  A kept block costs about 0.3 kB outside `resident_bytes` (200,000 blocks of 3 entries: 319 bytes of RSS per
  block against 44 counted).
- **Deviation: huge pages for block buffers.** Buffers of 4 MiB or more are marked with
  `madvise(MADV_HUGEPAGE)` on Linux (`reserve_buffer`, `block_decode.hpp`). Without it the filling pass took
  3.9-4.0 s at 200k (1.5 million page faults) and 0.51-0.56 s at 25k, against 2.6-3.2 s and 0.36-0.39 s with it
  (two builds, 3 runs each). This machine gives huge pages on request only (`madvise`).
- **Deviation: the file cache of a cgroup counts as available.** The brief said limit minus usage. A cgroup is
  charged for the cache of the files its processes read and write, so in a job that has done I/O the plain
  difference goes to zero while the memory can still be had. The user slice of this machine was charged 63 GB
  (no limit is set): 60 GB of file cache and 0.9 GB of anonymous memory.
- **Deviation: two more limits.** `memory.high` of cgroup v2 (the kernel throttles above it) and `RLIMIT_AS`
  (`ulimit -v`, the memory limit of some schedulers) count as limits too.
- **Deviation: `backed_resident_budget_mb` on the corrections as well,** although they have no
  `backed_target_chunk_mb`: the two options are one setting. `run_actionet` got neither: it does not read the
  expression matrix and has no `backed_*` option.
- **Deviation:** `_core.backed_pattern_counts` is a new test binding (a pass that asks for the pattern only), so
  that the pattern-first case is tested from Python too. The C++ tests are in a file of their own,
  `tests/test_backed_resident.cpp`, because they replace the aligned `operator new` of their program to make
  allocations fail.
- **Found:** a backed file that has just been rewritten is not in the page cache. After `reduce_kernel` on the
  200k file, 12% of its 4.3 GB were cached, and the first pass of the next run read it from disk: 12 s instead of
  1.7 s. The first `reduce_kernel` numbers of this slice were wrong because of it (27.3 s instead of 15.8 s for
  Halko at 48 threads, resident). It concerns every step that follows a backed rewrite (`normalize_anndata`, a
  persist).
- **Found:** `persist_updates` takes 9.5 of the 15.8 s of a resident `reduce_kernel` at 200k (1.7 of 2.6 s at
  25k).
- **Not verified here:** a real cgroup limit (the policy is tested with fake files; the walk up the hierarchy was
  checked on this machine's unlimited v2 tree), macOS and Windows (the fallbacks are tested with fake readers
  only), LLVM and Intel OpenMP, MKL.

Changelog:

- Backed `run_svd`, `reduce_kernel` and the batch corrections keep a sparse matrix in memory after the first pass
  when it fits a quarter of the memory limit: `run_svd` on 200k cells takes 5.9 s instead of 47 s with Lanczos and
  7.6 s instead of 22 s with Halko, and 6.2 GB more memory. `backed_resident=False` turns it off.

### Slice D2 - side products and the fused Halko pass (P8.10)

Kernel reductions and corrections on a backed sparse file make one pass less, with the same bits, and a CSR file
can fuse the two products of a Halko power iteration into one pass. **As first committed (`770f815` /
`e3465d3`) the fused pass was off by default:** its evidence gate did not pass as written, and the decision was the
user's. **Since the decision of 2026-12-29 it is on by default for CSR files with cells >= genes, and only for
them** ("Decision and new default" at the end of this section; everything before it is the record of the first
commit, in which `fuse_normal=True` fused every CSR file). Re-run independently and in agreement
(Verified): the suite, the shared-libhdf5 suite, the reference comparisons (0 of 3,168 differ at the default, streamed
and resident; with the fused pass on, the 72 `svd_halko` hashes of the CSR fixtures and nothing else), and the accuracy
of the fused pass on `scale_25k` raw counts against ARPACK over seeds 0-4: mean sigma error 1.17e-4 fused against
1.26e-4 unfused; largest sine of the leading 20 directions 1.65 times the unfused one on the cell side and 0.65 times
on the gene side. The other measurements were made by the implementing agent, alone on the machine (Reported). Scripts
and raw results: `/data/actionet_p8_check/scratch/sliceD2/`, `/data/actionet_p8_check/results/sliceD2_*`.

- **Second commit, verified independently:** with the fused pass on by default for CSR files with cells >= genes, the
  suite is 1775 passed, 2 skipped, 1 xfailed (native engine 792, python engine 799, goldens 20 passed and 1 xfailed, ctest
  21/21 and 17/17, shared-libhdf5 `tests/backed` 801 passed); the default differs from the slice A reference in the 72
  `svd_halko` hashes of the tall CSR fixtures only, equals the new reference `ref_sliceD2_small.json` streamed and
  resident, and `fuse_normal=False` gives 0 differences; streamed `run_svd` at 200k and 48 threads takes 13.5-13.8 s
  (25.4 s before the fused pass).
- **The committed golden of `reduce_kernel_backed` predates P8's base:** the build of the base (`113020e` / `d4a30cf`)
  already differs from it at T1 in the CSR and the CSC items (`S_r` 3.7e-14, `U` 5.5e-14, `sigma` 4.3e-13), checked
  with that build. It was captured on 2026-12-25, before D22 and PI. It has not been regenerated in P8; the golden
  test compares by tier on this machine and passes.
- **Test fixed during verification:** `test_over_budget_auto_streams_at_the_streaming_level[csc]` (slice D1) failed in the
  shared-libhdf5 environment once this slice's tests ran before it: its store of 23 and 12 MB buffers was built from heap
  memory that earlier tests had freed, so the RSS did not grow. The test now returns free heap memory to the OS
  (`malloc_trim`) before it measures. The store itself was correct (`resident_bytes` equal to the decoded size).

| Item | Result | Tier |
|---|---|---|
| Side products | `SideProductOperator` (libactionet) appends the setup columns of `reduce_kernel` (`[a1, 1]`) and of a correction (`[Z, C_prior w]`) to the first forward product of the solve. Used where a product is a pass over a file and the kernels compute each column on its own: the backed sparse operator (`reads_storage_per_pass() && !products_use_blas()`), for Halko and Lanczos, CSR and CSC. | T0 |
| History check | For such operators the check of a correction runs when that first product returns, inside the solve: same `ValueError`, same message. The progress line of the solve is ended before the error. | T0 for valid input |
| Fused `normal_matmat` | `BackedSparseMatrixOperator::normal_matmat` of a CSR file with `fuse_normal`: per block of rows, the kernel call of `matmat` (rows written by row) and at once that of `rmatmat`. The bits of the two products. | T0 |
| `normal_matmat_is_fused()` | New virtual of `MatrixOperator` (false by default): `fuse_normal && isCSR()` for the sparse operator, from format and option alone. `svdHalko` sets `HalkoOptions::fused_power` from it. | T0 with the option off |
| `fuse_normal` | Constructor, `createBackedOperator`, `_core.create_backed_operator`, `open_backed_operator_for`, `_open_solver_operator` (`None`: the default of the core, `backed::kFuseNormalDefault` = `false`). | T3 when on: Halko on backed CSR files |
| Unchanged | In-memory input (the same calls as before), dense backed files (no side products, no fused pass: slice E), CSC files (cannot fuse, decision 3), Lanczos (cannot fuse), Halko's iteration count and the solver defaults (slice G). | T0 |

- **Suite:** 1737 passed, 2 skipped, 1 xfailed; native engine 754 passed, 1 skipped, 9 xfailed; python engine 761
  passed, 1 skipped, 2 xfailed; goldens 20 passed, 1 xfailed; ctest 21/21, 17/17 without HDF5; 0 compiler
  warnings. 49 new Python tests (`tests/backed/test_backed_fused_normal.py`); in C++, 36 new checks in
  `decomp_utils`, 28 in `kernel_correction` and a new case in `backed_resident` (the fused product of the real
  operator, also with `Y` or `Z` aliasing `P`). No new skip or xfail. These three C++ tests also pass under ASan
  and UBSan.
- **Shared libhdf5** (conda-forge, HDF5 2.3.1): `tests/backed` gives 763 passed, 1 skipped.
- **A/B against a build of the commits before the slice** (`89a7606` / `04a99b9`, exported and built the same
  way), with the fused pass off: 666 hashes, 0 differ. They cover `run_svd`, `reduce_kernel`, the design product,
  a batch correction, a basal correction on top, the error of a correction with a wrong history and a solve
  after that error, for Lanczos and Halko: 514 on the harness's synthetic data (in-memory CSR, CSC and dense in
  both layouts; backed CSR, CSC, float32 CSR and dense; 1, 3 and all threads; two block sizes; streamed and
  resident; with a lazy transform; and `reduce_kernel`, `correct_batch_effect` and `correct_basal_expression` on
  backed CSR, CSC and dense AnnData), and 152 on `scale_25k` (backed CSR with the lazy log-normalization, streamed
  and resident, at 8 and 48 threads, and raw; backed CSC with the lazy log-normalization, streamed and resident;
  in-memory CSR and CSC; a dense float32 file of the normalized matrix and the dense matrix in memory). The base
  build reproduces its own 514 hashes in a second run.
- **Reference hashes** (`tests/backed/reference_products.py`, now with `--fuse-normal`), 3,168 cases each,
  against the slice A reference, with `--memory`:

  | `--fuse-normal` | streaming | `--resident` |
  |---|---|---|
  | `off` | 0 differ, 0 missing, 0 new | 0 differ, 0 missing, 0 new |
  | `on` | 72 differ, 0 missing, 0 new | 72 differ, 0 missing, 0 new |

  The 72 are the `svd_halko` hashes of the four CSR fixtures (18 each), and nothing else; the two runs with the
  fused pass agree on every hash. Each sparse fixture and transform has one `svd_halko` hash over both block sizes
  and 1, 8 and 48 threads, fused or not.
- **In the test suite,** the same properties hold on small files: the fused product equals `matmat` then
  `rmatmat` bitwise for CSR (one pass) and CSC (two), blocks of one slice, a few and the whole file, 1, 3 and all
  threads, 1, 8 and 40 columns, three transforms, streamed and resident, float32 values and a file that is not
  canonical; `S [X, R]` equals `S X` next to `S R` bitwise for the widths the solves use; and with the fused pass
  off, backed solves, kernel reductions and corrections have the bits of the in-memory ones, which make their
  setup products separately.
- **Passes** (blocks read over blocks; 30 components, defaults; synthetic 1,200 x 1,000, streamed in 37 blocks;
  "before" is the base build):

  | | `run_svd` | `reduce_kernel` | `S' D` + correction |
  |---|---:|---:|---:|
  | Halko, before (CSR and CSC) | 12 | 14 | 1 + 13 |
  | Halko, now (CSR with the option off; CSC) | 12 | 13 | 1 + 12 |
  | Halko, fused (CSR with the option on) | 6 | 7 | 1 + 6 |
  | Lanczos, before | 56 | 72 | 1 + 69 |
  | Lanczos, now (either setting) | 56 | 71 | 1 + 68 |

  On `scale_25k` and `scale_200k`, Halko reads 12 -> 6 passes for `run_svd` and 13 -> 7 for `reduce_kernel`.

**The gate of P8.10** (`tests/benchmark_backed_fused_halko.py`; 30 components; `run_svd` on the raw counts,
`run_svd` with the lazy log-normalization of `create_lazy_transform`, and `_core.reduce_kernel` on the same
log-normalized operator; operators resident; 48 threads):

- **(a) cells >= genes: holds.** Fused against unfused, largest over the 30 components and seeds 0-4
  (criteria: 1e-6 in sigma, 1e-4 in the sines):

  | | sigma, relative | left sine | right sine |
  |---|---:|---:|---:|
  | `scale_200k` (200,000 x 31,728), raw counts | 1.6e-14 | 1.7e-12 | 1.4e-12 |
  | `scale_200k`, log-normalized | 1.2e-14 | 1.3e-12 | 1.3e-12 |
  | `scale_200k`, kernel | 4.1e-15 | 1.5e-15 | 2.5e-13 |
  | synthetic (1,200 x 1,000), raw counts | 6.7e-15 | 3.9e-14 | 3.9e-14 |
  | synthetic, log-normalized | 4.0e-15 | 1.5e-13 | 1.4e-13 |
  | synthetic, kernel | 3.2e-15 | 1.4e-15 | 1.5e-13 |

- **(b) cells < genes: fails as written.** `scale_25k` (25,000 x 31,728). Reference: ARPACK
  (`scipy.sparse.linalg.svds`, `tol=1e-13`, on the matrix in memory; for the kernel on `S (I + C A')`). A Lanczos
  with a tighter tolerance cannot be asked for from Python; the library's Lanczos at its default tolerance is
  within 5.4e-9, 1.5e-7 and 1.2e-8 of ARPACK. Relative sigma error, seed 0 (bold: fused worse); components 1 to
  13 are within 7.0e-9, 2.7e-8 and 1.5e-7 in both variants:

  | Component | raw counts, fused | unfused | log-normalized, fused | unfused | kernel, fused | unfused |
  |---:|---:|---:|---:|---:|---:|---:|
  | 14 | 1.2e-08 | 9.1e-08 | **1.7e-07** | 1.4e-07 | 7.3e-07 | 1.4e-06 |
  | 15 | 1.1e-07 | 1.4e-07 | 7.5e-07 | 2.0e-06 | 2.1e-06 | 2.5e-06 |
  | 16 | 1.6e-07 | 3.1e-07 | 1.9e-06 | 4.9e-06 | **1.4e-05** | 5.0e-06 |
  | 17 | 1.0e-07 | 4.7e-07 | **1.8e-05** | 4.7e-06 | 7.8e-06 | 7.9e-06 |
  | 18 | 3.5e-07 | 6.6e-07 | **8.6e-06** | 8.3e-06 | **3.4e-05** | 1.6e-05 |
  | 19 | 3.2e-06 | 4.2e-06 | **4.1e-05** | 1.9e-05 | 6.1e-05 | 1.2e-04 |
  | 20 | 1.4e-06 | 7.0e-06 | 7.7e-05 | 1.2e-04 | **1.7e-04** | 3.8e-05 |
  | 21 | 3.3e-06 | 4.5e-05 | **1.8e-04** | 4.7e-05 | **3.2e-04** | 2.1e-04 |
  | 22 | 6.4e-06 | 2.6e-05 | **4.6e-04** | 2.0e-04 | 2.5e-04 | 2.7e-04 |
  | 23 | 7.5e-05 | 1.3e-04 | 2.2e-04 | 2.9e-04 | **1.1e-03** | 6.5e-04 |
  | 24 | 2.8e-05 | 6.8e-05 | **9.4e-04** | 7.1e-04 | **1.3e-03** | 1.1e-03 |
  | 25 | 1.5e-04 | 1.7e-04 | **1.4e-03** | 1.1e-03 | **3.3e-03** | 2.9e-03 |
  | 26 | 1.2e-04 | 1.6e-04 | **3.4e-03** | 3.2e-03 | **5.5e-03** | 4.5e-03 |
  | 27 | **6.6e-04** | 6.5e-04 | **6.2e-03** | 4.5e-03 | 6.8e-03 | 1.1e-02 |
  | 28 | 2.7e-04 | 1.1e-03 | 6.2e-03 | 1.2e-02 | **1.5e-02** | 1.5e-02 |
  | 29 | **6.2e-04** | 6.0e-04 | 1.6e-02 | 1.7e-02 | **2.6e-02** | 1.3e-02 |
  | 30 | **2.1e-03** | 2.0e-03 | **2.6e-02** | 1.3e-02 | **4.2e-02** | 2.9e-02 |
  | fused no worse, of 30 | 24 | | 12 | | 10 | |

  Seeds 0-4, fused | unfused:

  | | raw counts | log-normalized | kernel |
  |---|---|---|---|
  | worst error over the seeds | 2.9e-3 \| 2.0e-3 | 4.5e-2 \| 4.5e-2 | 4.3e-2 \| 4.1e-2 |
  | mean error over components and seeds | 1.2e-4 \| 1.3e-4 | 2.8e-3 \| 2.4e-3 | 3.7e-3 \| 3.2e-3 |
  | components where fused is no worse, per seed | 24, 17, 8, 18, 19 | 12, 13, 18, 11, 10 | 10, 12, 18, 12, 14 |

  For the leading components both errors are at the level of the last digits of the reference, so these counts
  change by one or two with the start vector of ARPACK (the script fixes it); no run has 30 of 30.
- **(b), beyond the brief: 30 seeds.** Mean sigma error, fused | unfused, with standard errors: 1.42e-4 (0.11) |
  1.67e-4 (0.18) on raw counts, 2.59e-3 (0.10) | 2.56e-3 (0.08) log-normalized, 3.42e-3 (0.11) | 3.35e-3 (0.08)
  for the kernel; the paired differences are -1.1, +0.3 and +0.6 standard errors. The worst error of a seed,
  averaged over the seeds: 2.07e-3 | 2.48e-3, 3.06e-2 | 2.77e-2, 3.33e-2 | 3.25e-2 (-0.8, +1.5, +0.4 standard
  errors). Fused is no worse in 467, 431 and 443 of 900 component comparisons (51.9%, 47.9%, 49.2%), per seed in
  8 to 25 of 30. No difference in the accuracy of the singular values shows; two standard errors of the paired
  difference are 9% and 8% of the mean error on the log-normalized matrix and the kernel, and 30% on raw counts.
- **Found: the criterion of (b) cannot be met by an equally accurate variant.** The fused variant sketches the
  genes and the unfused one the cells, so each component is better in one or the other by chance. Even on
  `scale_200k`, where the two agree to 14 digits, fused is "no worse" in 6 to 19 of 30 components (against the
  library's Lanczos).
- **Found: the vectors trade sides when cells < genes.** Each variant is more accurate on the side it does not
  sketch. Sine against the subspace of the library's Lanczos, 30 seeds, medians, fused | unfused, and the ratio
  with its 2-standard-error interval:

  | leading 20 components | cell side | ratio | gene side | ratio |
  |---|---|---|---|---|
  | raw counts | 6.2e-3 \| 4.4e-3 | 1.49 [1.24, 1.79] | 3.8e-3 \| 7.2e-3 | 0.56 [0.47, 0.68] |
  | log-normalized | 1.5e-2 \| 9.4e-3 | 1.62 [1.43, 1.84] | 9.3e-3 \| 1.6e-2 | 0.60 [0.53, 0.68] |
  | kernel | 2.1e-2 \| 1.3e-2 | 1.69 [1.52, 1.88] | 1.3e-2 \| 2.0e-2 | 0.67 [0.60, 0.76] |

  For all 30 components the sines are 0.1 (raw counts) and 0.4 to 0.65 in both variants, with ratios of 0.77 to
  1.26. With cells >= genes both variants sketch the genes, and their cell side is the less accurate one (leading
  20 at 200k: 0.4-1.5e-2 against 0.2-1.0e-2).
- **(c) CSR against CSC: recorded.** The unfused CSC results are the bits of the unfused CSR ones, for every
  computation and seed on the synthetic data and on `scale_25k` (and in the base build). Fused CSR against unfused
  CSC is therefore fused against unfused: 6.7e-15 in sigma and 1.5e-13 in the sines on the synthetic data; on
  `scale_25k` 4.6e-4 to 1.8e-3 in sigma with largest sines of 0.10-0.18 (raw counts), and 1.0e-2 to 2.8e-2 with
  0.53-1.00 (log-normalized, kernel). **Two seeds of the unfused variant are as far apart:** 7.8e-4 to 9.4e-4 and
  0.12-0.14; 1.1e-2 to 3.3e-2 and 0.50-1.00. No CSC copy of `scale_200k` was written.
- **(d) `run_action` on the P0 synthetic: holds.** The harness's `reduce_kernel_backed` step with the fused pass
  forced off and on, then `run_action` fed from the two reductions of the CSR file, compared by the harness at T1
  (`benchmark_backed_fused_halko.py downstream`): `assigned_archetype` and both support patterns are T0; `C` and
  `H` are T1 (largest absolute differences 1.4e-13 to 1.1e-11); 464 archetypes, 238 after pruning, 18 merged, in
  both.
- **(e) Wall time,** Halko, seed 0, one run per configuration in its own process, fused pass off -> on
  (`tests/benchmark_backed_resident.py solve --fuse`; `run_svd` on the raw counts, `reduce_kernel` on the file
  that `normalize_anndata` wrote, read into the page cache before every run; seconds):

  | | 25k, 8 threads | 25k, 48 threads | 200k, 8 threads | 200k, 48 threads |
  |---|---:|---:|---:|---:|
  | `run_svd`, streamed | 4.29 -> 3.23 | 3.29 -> 2.01 | 33.4 -> 23.6 | 22.5 -> 13.3 |
  | `reduce_kernel`, streamed | 5.59 -> 4.69 | 4.43 -> 3.49 | 37.2 -> 31.2 | 26.7 -> 21.2 |
  | `run_svd`, resident | 2.50 -> 2.52 | 1.12 -> 1.09 | 17.7 -> 17.7 | 7.64 -> 7.36 |
  | `reduce_kernel`, resident | 3.91 -> 4.00 | 2.52 -> 2.52 | 26.2 -> 26.8 | 16.7 -> 16.6 |
  | seconds in reads, `run_svd`, streamed | 2.38 -> 1.20 | 2.56 -> 1.30 | 17.9 -> 9.0 | 17.6 -> 8.7 |

  Streamed, `run_svd` takes 0.59 to 0.75 of its unfused time and `reduce_kernel` 0.79 to 0.84 (its time includes
  the rewrite of the file). Resident, fusing changes nothing. Peak memory is within 40 MB in every pair. The
  unfused streamed `reduce_kernel` is 3 to 6% faster than slice D1 recorded (5.76, 4.66, 38.8, 28.5 s), which
  fits its 13 instead of 14 passes; the two builds were not timed side by side.
- **Goldens:** not regenerated. At the default nothing changes: `tests/core_cleanup` gives 20 passed, 1 xfailed,
  as before. With the fused pass forced on, the `reduce_kernel_backed` step stays T1 against the committed golden:
  `csr/S_r`, `csr/U` and `csr/sigma` move by 2.8e-14, 9.4e-14 and 3.1e-13 absolute against the unfused run
  (2.5e-15 relative in `S_r` and `sigma`); `csr/A`, `csr/B` and every `csc/*` item are bitwise equal.
- **Decision rule:** default on only if (a), (b) and (d) hold as written. (b) does not, so `fuse_normal` stays
  off and the tables go to the user.
- **Deviation: no parameter on the public functions.** The brief names the operator, the bindings,
  `open_backed_operator_for` and `_open_solver_operator`. `run_svd`, `reduce_kernel` and the corrections open
  their operator with the default. The tests and benchmarks reach the public functions by replacing
  `svd.open_backed_operator_for`.
- **Deviation: ARPACK as the reference of (b),** with the library's Lanczos at its default tolerance as a second
  one, because the tolerance of Lanczos is an option of the C++ API only.
- **Deviation: the progress line of a correction.** A history mismatch now leaves from inside the solve, after
  `Solving for the corrected reduction ...` was printed. `orthogonalize` ends that line before the exception
  leaves; without that the error followed an unfinished line.
- **Deviation:** `_core.BACKED_FUSE_NORMAL_DEFAULT` and the `normal_matmat_is_fused` property of the operator
  classes are new in the bindings, for tests and callers that leave the option at its default.
- **Found: the wrapper widens the whole first fused pass.** `S.normal_matmat([P, R])` also computes `S' (S R)`,
  which is dropped: 42 columns instead of 40 for the kernel, `41 + q` for a correction of `q` directions, in one
  pass of six. Not measured on its own.
- **Found:** two Halko runs that differ only in the seed disagree in the weakest of their 30 directions (largest
  sines of 0.5 to 1.0 on log-normalized data at 25k, at 200k and on the synthetic data), fused or not.
- **Found:** a pass over the dense backed file of `scale_25k` (float32, 3.2 GB) takes about 8 s, so the A/B of
  the dense kinds there takes 31 minutes (Lanczos: 1,330 s for five solves). Slice E.
- **Not verified here:** macOS, MKL, LLVM and Intel OpenMP; a CSC copy of `scale_200k`; the accuracy of
  corrections with the fused pass on real data (the gate measures `run_svd` and `reduce_kernel`; corrections are
  tested for their bits, their passes and, on synthetic data, their results).

**Decision and new default** (2026-12-29, after the first commit). Measurements of this part were made by the
implementing agent, alone on the machine (Reported). Scripts and raw results:
`/data/actionet_p8_check/scratch/sliceD2b/`, `/data/actionet_p8_check/results/sliceD2b_*`.

- **Decided.** The user's reasoning: in practice there are always more cells than genes; a dataset with fewer
  cells than genes would be small and almost certainly in memory; the choice of the rule was left to the review
  of the slice. The rule chosen: **the fused pass is on by default, and an
  operator fuses exactly when its file is CSR and cells >= genes.** With fewer cells than genes it stays unfused,
  so the trade in the cell-side vectors measured in (b) never occurs, and fused results equal unfused ones up to
  rounding ((a): 1.6e-14 in sigma, 1.7e-12 in the sines at 200k).

| Item | Result | Tier |
|---|---|---|
| The rule | `BackedSparseMatrixOperator::normal_matmat_is_fused()` is `fuse_normal && isCSR() && rows() >= cols()`: the option, the storage format and the shape; not the resident store, the budget, the block size or the thread count. `normal_matmat` is one pass exactly where it reports so. | - |
| Default | `backed::kFuseNormalDefault` and `_core.BACKED_FUSE_NORMAL_DEFAULT` are `true`. `fuse_normal=False` forces the unfused path for every file; `True` cannot force a wide CSR file or a CSC file to fuse. | T3 (item 2): Halko on backed CSR files with cells >= genes, T1 in size |
| cells == genes | Fuses: the unfused variant sketches `A * Omega` for rows >= columns (`transposed = !fused_power && m < n`), as the fused one does. Tested on 500 x 500 and, in C++, 37 x 37. | T1 |
| Unchanged | CSR files with fewer cells than genes, CSC files, dense files, Lanczos, in-memory input; everything with `fuse_normal=False`. | T0 |

- **Suite** (`run_suite.sh sliceD2b`): 1775 passed, 2 skipped, 1 xfailed; native engine 792 passed, 1 skipped, 9
  xfailed; python engine 799 passed, 1 skipped, 2 xfailed; goldens 20 passed, 1 xfailed; ctest 21/21, 17/17
  without HDF5; 0 compiler warnings. No new skip or xfail. `tests/backed/test_backed_fused_normal.py` has 87
  tests (was 49); no other Python test depended on the default. In C++, `backed_resident` gained the rule (tall,
  square and wide CSR, tall and wide CSC; three block sizes, three budgets, 1 and 2 threads; the product, its
  passes, and `svdHalko` with 6 or 12 passes); the three C++ tests of this slice pass under ASan and UBSan.
- **Shared libhdf5** (conda-forge, HDF5 2.3.1): `tests/backed` gives 801 passed, 1 skipped, in two runs.
- **Pass counts at the default** (tests, 30 components): `run_svd` / `reduce_kernel` / `S' D` + correction are
  6 / 7 / 1 + 6 for a CSR file of 600 x 400 and of 500 x 500, and 12 / 13 / 1 + 12 for a CSR file of 400 x 600,
  for every CSC file and for every file with `fuse_normal=False`. Lanczos is unchanged. On `scale_200k` Halko
  reads 6 and 7 passes, on `scale_25k` 12 and 13.
- **Fused against unfused on the test files** (the default against `fuse_normal=False`, seeds 0-4, 30
  components; sigma, largest sine): 600 x 400: `run_svd` 5.9e-15, 4.7e-14; `reduce_kernel` 2.9e-15, 1.1e-13; a
  batch correction 3.2e-15, 2.3e-13. 500 x 500: 3.0e-15, 2.5e-13; 4.5e-15, 1.8e-12; 3.7e-15, 1.8e-13. The tests
  bound them by 1e-10 and 1e-8, 6,000 and 5,000 times the largest measured (1.6e-14 and 1.7e-12 at 200k, 1.8e-12
  here). On the 400 x 600 CSR file the default is bitwise `fuse_normal=False`, and bitwise the in-memory result.
- **Reference hashes** (`tests/backed/reference_products.py --memory`; small fixtures against
  `ref_sliceA_small.json`, with `--large scale_subset_25k.h5ad` against `ref_sliceA_large.json`):

  | | streaming | `--resident` |
  |---|---|---|
  | small, default | 3168 cases, 72 differ, 0 missing, 0 new | 3168 cases, 72 differ, 0 missing, 0 new |
  | small, `--fuse-normal off` | 3168 cases, 0 differ, 0 missing, 0 new | 3168 cases, 0 differ, 0 missing, 0 new |
  | large, default | 3384 cases, 72 differ, 0 missing, 0 new | 3384 cases, 72 differ, 0 missing, 0 new |
  | large, `--fuse-normal off` | 3384 cases, 0 differ, 0 missing, 0 new | 3384 cases, 0 differ, 0 missing, 0 new |

  The 72 are the `svd_halko` hashes of the four CSR fixtures (3,000 x 2,000; 18 each) and nothing else; none of
  the 216 hashes of `scale_25k` differs. The default hashes are the same streamed and resident, and equal those
  of the first commit with `fuse_normal=True`. New references for the later slices, at the default:
  `/data/actionet_p8_check/results/ref_sliceD2_small.json` (3,168 cases) and `ref_sliceD2_large.json` (3,384).
- **Found: the 216 hashes of `scale_25k` hold no solve** (products, indicator products, row statistics, takes), so
  they cannot show that Halko on a wide file is unchanged. The A/B hashes of slice D2 do: on `scale_25k` at the
  default, 120 hashes of `run_svd`, `reduce_kernel`, the corrections and their errors, with Halko and Lanczos, on
  the backed CSR and CSC file (streamed and resident) and in memory, equal the build before the slice (`89a7606`
  / `04a99b9`): 0 differ. On the synthetic data (1,200 x 1,000) the default differs from that build in the 83
  Halko hashes of the backed CSR inputs and in nothing else, and equals the first commit with `fuse_normal=True`
  in all 514; with `fuse_normal=False`, 0 of 514 differ.
- **Goldens: not regenerated; the classification is not the expected one.** `reduce_kernel_backed` of
  `synthetic_backed` (1,200 x 1,000), captured at one thread into scratch (two captures byte-identical) and
  classified with `capture_goldens.py --classify`; largest absolute differences:

  | Item | default against the committed golden | `fuse_normal=False` (the first commit) against the committed golden | default against `fuse_normal=False` |
  |---|---|---|---|
  | `csr/S_r` | T1, 4.6e-14 | T1, 3.7e-14 | T1, 2.8e-14 |
  | `csr/U` | T1, 7.1e-14 | T1, 5.5e-14 | T1, 9.4e-14 |
  | `csr/sigma` | T1, 5.4e-13 | T1, 4.3e-13 | T1, 3.1e-13 |
  | `csc/S_r` | T1, 3.7e-14 | T1, 3.7e-14 | T0 |
  | `csc/U` | T1, 5.5e-14 | T1, 5.5e-14 | T0 |
  | `csc/sigma` | T1, 4.3e-13 | T1, 4.3e-13 | T0 |
  | `csr/A`, `csr/B`, `csc/A`, `csc/B`, both digests, both `svd_algorithm`, `input/counts_sha256` | T0 | T0 | T0 |

  The change itself is what was expected: `csr/S_r`, `csr/U` and `csr/sigma` move at the 1e-13 level and every
  other item keeps its bits (last column). But the committed golden is not bitwise what the code gave before this
  change: its CSR and CSC items were already T1 apart (middle column). It was captured on 2026-12-25 (`e800769`,
  on Linux). D22 and PI (2026-12-28) moved the block operations of Halko on sparse and backed-sparse operators to
  the OpenMP team, and the PI commit recaptured the in-memory `reduce_kernel` golden only: the likely cause, not
  bisected. A recapture would
  therefore also replace the CSC items, which the instruction for this step excluded, so the golden was left as
  it is; `tests/core_cleanup` stays at 20 passed, 1 xfailed (the step is compared at its portable tier). To
  recapture: `python tests/core_cleanup/capture_goldens.py --dataset synthetic_backed --steps
  reduce_kernel_backed` (one thread; rewrites `reduce_kernel_backed.npz` and, in `manifest.json`, the environment
  block and the entry of this step; `subset_backed.npz` and `synthetic_small` are not touched).
- **Wall time,** streamed (`backed_resident=False`), Halko, seed 0, `fuse_normal=False` -> the default; three
  runs of each, alternating, each in its own process; median and range in seconds
  (`tests/benchmark_backed_resident.py solve --fuse`):

  | | 8 threads | 48 threads | passes read |
  |---|---:|---:|---:|
  | `run_svd`, 200k (fused by default) | 31.6 (30.9-31.8) -> 22.7 (22.5-23.7) | 21.2 (21.0-21.9) -> 13.1 (13.0-13.4) | 12 -> 6 |
  | `reduce_kernel`, 200k (fused by default) | 37.6 (37.0-37.7) -> 31.0 (30.8-31.2) | 27.3 (26.2-27.4) -> 21.5 (21.2-22.0) | 13 -> 7 |
  | `run_svd`, 25k (not fused) | 4.56 (4.38-4.62) -> 4.36 (4.30-4.50) | 3.19 (3.10-3.22) -> 3.13 (3.13-3.21) | 12 -> 12 |
  | `reduce_kernel`, 25k (not fused) | 5.90 (5.83-5.93) -> 5.73 (5.67-5.77) | 4.47 (4.41-4.55) -> 4.39 (4.31-4.47) | 13 -> 13 |

  At 200k the default takes 0.72 and 0.62 of the unfused time for `run_svd` and 0.83 and 0.79 for
  `reduce_kernel`; the seconds in reads halve (`run_svd`: 16.8 -> 8.5 and 16.4 -> 8.4). The single runs of the
  gate (e) at 200k are within 6% of these medians.
- **Found: the first run of a pair is 2 to 4% faster.** At 25k the two settings do the same work (12 and 13
  passes, no fused pass), yet the default, which ran first in every pair, has the lower median in all four cases
  (0.96 to 0.98). With the order reversed the ratios are 1.00, 1.03, 1.00 and 1.02 (medians 4.58 -> 4.57, 3.18
  -> 3.28, 5.96 -> 5.94, 4.44 -> 4.51 s). So 25k is unchanged, and the 200k ratios carry the same few percent.
  Not investigated.
- **Deviation: `normal_matmat` of a wide CSR file makes the two passes.** The one-pass product would have the same
  bits there and was allowed; it was not kept, so that what an operator reports is what it does. Nothing in the
  library calls the normal product of an operator that does not report a fused pass.
- **Deviation: the comparison of fused and unfused Halko on a wide file can no longer be run from Python.**
  `tests/benchmark_backed_fused_halko.py accuracy` says so for such a file and checks that the default is the
  unfused solve bit for bit; its record for `scale_25k` above stands as measured on the first commit. The C++
  tests still run the fused variant on a wide matrix through a test operator.
- **Found:** Halko on a backed CSR file with cells >= genes no longer gives the bits of in-memory input, and a CSR
  and a CSC file of one such matrix differ by rounding (T1); for fewer cells than genes both still agree bit for
  bit. The driver itself does not look at the shape: an operator of another kind that reports a fused pass with
  fewer rows than columns gets the fused variant (slice E should follow the rule of the sparse operator).
- **Not verified here:** macOS, MKL, LLVM and Intel OpenMP.

Changelog:

- `reduce_kernel`, `correct_batch_effect` and `correct_basal_expression` read a backed sparse file once less (13
  passes instead of 14 with Halko); results are bitwise unchanged.
- Halko on a backed CSR file with at least as many cells as genes computes both products of a power iteration in
  one pass: 6 passes instead of 12 for `run_svd` and 7 instead of 13 for `reduce_kernel` and a correction
  (streamed `run_svd` on 200k cells: 13.1 s instead of 21.2 s at 48 threads). Results change in their last
  digits. Other files are not affected.

### Slice D3 - prefetch (P8.11, second part)

A pass over a backed sparse file reads the next block on an I/O thread while the calling thread decodes and uses the
current one. **Kept, and on by default,** by the rule set before the measurements. The agent that was given this slice
stopped before it wrote any code; this is a new implementation from its brief. Everything here was measured on the
machine of this phase, one timing at a time (Verified by the implementing agent; not re-run independently). Scripts and
raw results: `/data/actionet_p8_check/scratch/sliceD3/`, `/data/actionet_p8_check/results/sliceD3*`.

| Item | Result | Tier |
|---|---|---|
| Read-ahead | `ReadAhead` (`src/io/backed_h5ad/read_ahead.hpp`): one thread per pass, created by the first read-ahead, joined before the pass returns or throws. It only calls `SparseChunkReader::read_block`, in one guarded section. The calling thread allocates its buffers. | T0 |
| Hand-over | An error of a read is thrown when its block is due. A visitor exception, a cancellation or a dropped store waits for the read in flight and drops it. | T0 |
| Where | Full passes: products, indicator products, `rowStats`, specificity; streamed, or filling a store; with and without values. Not column takes, dense files, kept blocks, or blocks below 1 MiB of raw bytes. | T0 |
| The CPU rule | A team that would run on every CPU gives one up, for the whole operator and its solver (`execution_policy()`); such a pass reads ahead only while its own work is at least 15% of its read time. Full teams below 6 threads or with a store do not read ahead. | T0 |
| Option | `prefetch` on the constructor, `createBackedOperator`, `_core.create_backed_operator`, `open_backed_operator_for`, `_open_solver_operator`; `None` is the core's default, `backed::kPrefetchDefault` = `true`. | - |
| Profile | `blocks_prefetched`, `prefetch_read_seconds` (part of `read_seconds`), `prefetch_wait_seconds`. | - |

- **Suite** (the commands of `run_suite.sh`, run side by side): 1809 passed, 3 skipped, 1 xfailed; native engine 826 passed,
  2 skipped, 9 xfailed; python engine 833 passed, 2 skipped, 2 xfailed; goldens 20 passed, 1 xfailed; ctest 22/22, 17/17
  without HDF5; 0 compiler warnings. 34 new Python tests (`tests/backed/test_backed_prefetch.py`: 32,
  `test_memory_regression.py`: 2) and a new C++ test (`read_ahead`); `backed_resident` runs all its checks without and
  with prefetch. The one new skip is the opt-in stress test, which now has a variant with prefetch.
- **Shared libhdf5** (conda-forge, HDF5 2.3.1): `tests/backed` gives 835 passed, 2 skipped, in two runs. An earlier run
  failed once in `test_many_short_passes_leave_no_thread`: a joined thread stays in `/proc` for up to 0.11 ms. In
  80,000 passes no thread was left; the test now waits for the count to settle.
- **Sanitizers:** `test_read_ahead`, `test_backed_resident` and `test_backed_h5_layer` give no report under ASan and UBSan,
  and none under ThreadSanitizer (one OpenMP thread, since libgomp is not instrumented; the I/O thread runs).
- **Reference hashes** (`reference_products.py --memory`, new switch `--prefetch`; `on` reads every block ahead, however
  small), against `ref_sliceD2_small.json` and `ref_sliceD2_large.json`: `0 differ, 0 missing, 0 new` in all 12 runs
  (3,168 cases small and 3,384 with `scale_25k`; prefetch at its default, on and off; streamed and `--resident`).
- **Stress test** (30 s, 4 threads, 2 operators, h5py reads), without and with prefetch: passes with two libhdf5 copies
  and with one shared copy (10,504 operator reads next to 74,961 h5py reads with prefetch).

**The criterion:** streamed `run_svd` on 200k with Halko. Seconds, median (range) of three alternating runs, each in its
own process, page cache warm. The 48-thread rows were measured with the final code. The 8-thread rows and
`reduce_kernel` were measured before the 15% rule was added. That rule cannot apply at 8 threads (40 CPUs are free);
the 48-thread `reduce_kernel` was not repeated.

| Streamed | Threads | off | on | on / off |
|---|---:|---:|---:|---:|
| **200k, Halko** | **48** | 16.11 (16.05-16.24) | 11.96 (11.93-12.14) | **0.74** |
| **200k, Halko** | **8** | 25.05 (24.90-26.22) | 15.97 (15.95-16.89) | **0.64** |
| 200k, Lanczos | 48 | 52.55 (52.23-52.84) | 52.74 (52.29-52.84) | 1.00 |
| 200k, Lanczos | 8 | 51.33 (50.26-54.51) | 45.61 (44.72-46.80) | 0.89 |
| 25k, Halko | 48 | 3.65 (3.49-3.71) | 3.20 (3.18-3.23) | 0.88 |
| 25k, Halko | 8 | 4.85 (4.84-4.85) | 3.20 (3.15-3.22) | 0.66 |
| 25k, Lanczos | 48 | 7.44 (7.41-7.90) | 7.13 (7.12-7.37) | 0.96 |
| 25k, Lanczos | 8 | 7.63 (6.95-7.67) | 6.64 (6.58-6.66) | 0.87 |
| 200k, `reduce_kernel`, Halko | 48 | 21.87 (21.78-22.54) | 18.98 (18.96-19.24) | 0.87 |
| 200k, `reduce_kernel`, Halko | 8 | 34.00 (31.70-34.12) | 27.03 (25.24-27.77) | 0.80 |
| 200k, Halko, one shared libhdf5 | 48 | 13.97 (13.66-14.14) | 10.92 (10.91-11.39) | 0.78 |
| 200k, Halko, one shared libhdf5 | 8 | 22.93 (21.78-23.22) | 14.10 (13.82-14.27) | 0.62 |

- **How much was overlapped** (200k, Halko): at 8 threads all of it, the calling thread waited 0.00 s for 9.4 s of
  reads. At 48 threads it waited 5.6 of 11.5 s: the products are shorter than the reads.
- **Resident solves:** 200k Halko at 8 threads 18.18 -> 15.72 s (0.86; the filling pass overlaps), Lanczos 0.99; 25k
  0.97 and 0.96. At 48 threads nothing is read ahead, and the ratios of the medians are 0.91 to 1.01.
- **One pass `S' D`,** 1 / 8 / 40 columns, on / off:

  | | 48 threads (final code, 6 rounds) | 8 threads (3 rounds) | 1 thread |
  |---|---|---|---|
  | 25k, raw | 1.01 / 1.00 / 0.89 | 0.94 / 0.91 / 0.68 | 0.69 / 0.63 / 1.00 |
  | 25k, lazy log-normalization | 0.91 / 0.89 / 0.85 | 0.74 / 0.69 / 0.61 | 0.88 / 0.86 / 0.91 |
  | 200k, raw | 0.98 / 0.99 / 0.88 | 0.91 / 0.88 / 0.59 | 0.66 / 0.66 / 0.79 (one run) |
  | 200k, lazy log-normalization | 0.90 / 0.87 / 0.83 | 0.64 / 0.63 / 0.58 | 0.79 / 0.90 / 1.00 (one run) |

  In absolute terms at 200k and 40 columns: 2.12 -> 1.87 s at 48 threads and 2.80 -> 1.66 s at 8.
- **The filling pass** at 200k, 1 / 40 columns: 2.87 -> 2.48 and 3.71 -> 2.57 s at 8 threads; unchanged at 48.
- **`OMP_PROC_BIND=true`** (two runs each): 14.2 -> 11.4 s at 48 threads, 40.1 -> 30.5 s at 8.
- **Cold cache** (file dropped before each run, 0% cached; 48 threads, two runs each): 37.6 and 39.4 -> 34.0 and 34.9 s.
- **Busy GIL, one shared libhdf5** (25k, 40 columns, 8 threads, a Python thread that spins): 0.43 -> 0.32 s with 7
  blocks and 1.43 -> 1.24 s with 98. Without the busy thread 0.34 -> 0.25 and 0.37 -> 0.21 s. No deadlock.
- **Peak RSS:** +124-126 MB for `run_svd` at 200k and 25k (539 -> 665 MB), +83 MB for `reduce_kernel` (float32); at most
  4 MB for resident solves.
- **Decision by the rule:** s48 = 26% and s8 = 36%, both at least 10%. No case that reads ahead is more than 2% slower
  (largest: +1.4%, one column on 25k at 48 threads). The tests and the stress test pass in both environments. So:
  on by default. Two medians are above 2%: a later pass over the 200k store (+3.5%, 4 ms) and the filling pass at
  25k (+2.4%, 9 ms), both with one column at 48 threads. Nothing is read ahead there, so they show the noise of
  single passes.
- **Found: a full team has to give up a CPU.** As first built, the criterion saved 5% at 48 threads (single runs): the
  products took 8.9 instead of 4.3 s, because the regions are static and the thread that shares its CPU with the
  reads holds up each of them. With 47 threads it took 10.7 s, with 24 threads 9.6 s.
- **Found: small teams should not give one up.** On 2 CPUs a 25k solve went from 9.0 to 13.8 s, on 4 from 5.7 to 5.0 s,
  on 6 from 4.8 to 3.5 s (single runs). At 4 the 200k solve would about break even, hence the minimum of 6.
- **Found: light passes on a full team lost up to 8%** (one column on 25k, 0.224 -> 0.241 s; 8 columns on 200k 4%) before
  the 15% rule. Their work is 7 to 10% of the read time, and the read gets up to a tenth slower next to the team.
- **Found: HDF5's buffers in another arena.** `test_over_budget_auto_streams_at_the_streaming_level` failed with the shared
  libhdf5 once prefetch was on: 103 MB against its limit of 93. Of the growth, 14 MB are the second raw block and
  14 MB are decompression buffers of HDF5 that glibc keeps in the arena of the I/O thread (gone with
  `MALLOC_ARENA_MAX=1`); later passes add nothing. The tests of the budget now open their operators without prefetch,
  with their limits unchanged, and `test_read_ahead_adds_one_raw_block` bounds what prefetch adds.
- **Informational: reading without HDF5.** `data` and `indices` of the 200k file (6.23 GB, chunks of 16,384 values, not
  compressed) by `pread` of the chunks' byte ranges; not implemented:

  | GB/s | h5py | `pread`, 1 thread | 2 | 4 | 8 | 16 |
  |---|---:|---:|---:|---:|---:|---:|
  | warm cache | 3.7 | 5.7 | 11.3 | 22.3 | 40.5 | 67.2 |
  | cold cache (one run) | 0.25 | 0.36 | 0.62 | 1.03 | 1.27 | 1.27 |

  A parallel direct read of uncompressed files could take a warm pass at 200k well below the 1.5 s that HDF5 needs,
  more than prefetch can. It bypasses HDF5 and its filters, so it would be a decision of its own.
- **Deviation: buffers are allocated on the calling thread,** so the `bad_alloc` fallback of the store never crosses
  threads. A failed allocation for the next block only means that this block is read when it is due.
- **Deviation: the CPU rule, the 15% rule and the 1 MiB minimum** are not in the brief. Below about 0.25 MiB per block
  the hand-over costs more than it saves (up to 1.5 times the pass at 0.08 MiB); at 1 MiB it saves 20 to 38%.
- **Deviation: the block plan does not count the second raw block.** Counting it would shrink the blocks of an
  operator at its byte limit and change its pass times. A block's byte target is therefore exceeded by one raw block.
- **For the next slices.** E: the dense operator ignores the option; `ReadAhead` has no sparse or HDF5 dependency, and
  the CPU rule would apply to BLAS teams as well. F: takes do not read ahead, but an operator on every CPU still
  scans with one thread less. G: `backed_n_threads` equal to the CPU count now means one thread less when streamed;
  Halko gains from prefetch and Lanczos hardly does, so the streamed comparison moves further towards Halko.
- **Not verified here:** macOS, MKL, LLVM and Intel OpenMP; a cgroup CPU quota (the rule counts the affinity mask).

Changelog:

- Backed sparse matrices are read ahead while the current block is computed: a streamed `run_svd` with Halko on 200k
  cells takes 16.0 s instead of 25.1 s with 8 threads and 12.0 s instead of 16.1 s with 48. Results are bitwise unchanged;
  a pass uses about 125 MB more memory there.

### Slice E - dense operator (P8.13): left out

Not implemented, by the user's decision of 2026-12-30: a dense backed matrix is a rare case. The operator stays correct
and slow: every pass reads the file, with no resident mode, read-ahead or fused pass (about 8 s per pass over
`scale_25k` stored dense, slice D2). Documented as a limitation in `docs/api/io.md` ("Dense backed matrices are slow"),
the README, `context/DECISIONS.md` ("Dense backed matrices stay slow") and the header of the operator. The remarks
"slice E" in the sections above refer to this work. Slice G measures sparse files only and does not depend on it.

### Slice G - solver defaults (P8.15, and the iteration count of P8.10)

Measurements only: **no default is changed.** The user decided (2026-12-30) to keep all three: Halko for backed input, the
Lanczos block size of 8 and Halko's 5 iterations. Everything here was measured on the machine of this phase (24 cores, 48 threads), one timing at a
time, with the file in the page cache (Verified by the implementing agent; not re-run independently). Scripts and raw
rows: `/data/actionet_p8_check/scratch/sliceG/`, `/data/actionet_p8_check/results/sliceG*`.

| Item | Result | Tier |
|---|---|---|
| Library code | Unchanged. | - |
| Block sizes | New `src/libactionet/tests/bench_lanczos_block_size.cpp` (built with the tests when HDF5 is on). | - |
| Solvers | `tests/benchmark_backed_resident.py`: `solve` has `--max-iter`, `--seed` and `--reference` (errors against ARPACK); new commands `reference` and `csc`. `tests/benchmark_backed_svd_algorithm.py`: new `--grid`. | - |
| Docs | The wall-time argument for Halko in `context/DECISIONS.md` and `docs/svd_algorithm_benchmark.md` is corrected. The decision itself is not. | - |

- **Suite** (the commands of `run_suite.sh`, run side by side): 1809 passed, 3 skipped, 1 xfailed; native engine 826 passed,
  2 skipped, 9 xfailed; python engine 833 passed, 2 skipped, 2 xfailed; goldens 20 passed, 1 xfailed; ctest 22/22, 17/17
  without HDF5; 0 compiler warnings. The counts are those of slice D3.
- **Method:** 30 components, seed 0. `run_svd` on the raw counts, `reduce_kernel` on normalized float32 copies. Tables
  give seconds, as median (range) of three alternating runs, each in its own process; `*` marks a single run of the
  screening. ARPACK references have `tol = 1e-13` (residuals below 2e-14 of `sigma_1`).

**Recommendation** (threshold: at least 10% faster at equal or better accuracy, or an accuracy problem removed at similar
cost, for kept and for streamed files):

| Question | Recommendation | Why |
|---|---|---|
| Lanczos block size | Keep 8. | In memory no other size is 10% faster in any repeated configuration. 24 halves a streamed `run_svd`, but takes 1.1 to 2.1 times as long in memory and on kept files. |
| Halko's iterations | Keep 5. | 10 remove the error above 1%, at 1.1 to 2.0 times the time. Where accuracy matters, Lanczos gives more of it, and for less if the matrix is kept. |
| Backed solver | Keep Halko, by the threshold. | Lanczos passes it for files that are kept (0.43 to 0.98 of the time, and accurate) and fails it for files that are streamed (1.4 to 4.2 times the time from 8 threads on). No single rule serves both. |

A rule by case is not worth it. Choosing by whether the matrix is kept would make results depend on the memory of the
machine: by up to 4% in the weakest singular values between the two solvers. `b = 24` for backed files only does not
depend on the memory, but it still takes up to 2.1 times as long as Halko-5 when streamed and gives up part of the
lead on kept files. The choice a user might still make against the threshold is Lanczos for every backed matrix, for
its accuracy: a backed run would then give the bits of the same run in memory (checked on 25k, CSR and CSC, kept and
streamed), and only streamed files would pay.

**Backed solver, matrix kept in memory** (`backed_resident="auto"`):

| | File | Threads | Lanczos | Halko-5 | Halko-10 | Lanczos / Halko-5 |
|---|---|---:|---:|---:|---:|---:|
| `run_svd` | 25k CSR | 1 | 6.98 * | 12.83 * | 22.20 * | 0.54 |
| `run_svd` | 25k CSR | 4 | 2.27 * | 3.59 * | 6.62 * | 0.63 |
| `run_svd` | 25k CSR | 8 | 1.41 (1.40-1.43) | 2.27 (2.25-2.31) | 3.90 * | 0.62 |
| `run_svd` | 25k CSR | 48 | 0.84 (0.84-0.87) | 1.04 (1.03-1.04) | 1.62 * | 0.81 |
| `run_svd` | 25k CSC | 1 | 6.36 * | 14.08 * | 28.05 * | 0.45 |
| `run_svd` | 25k CSC | 4 | 2.22 * | 4.06 * | 7.14 * | 0.55 |
| `run_svd` | 25k CSC | 8 | 1.41 (1.39-1.42) | 2.29 (2.24-2.34) | 3.88 * | 0.62 |
| `run_svd` | 25k CSC | 48 | 0.89 (0.81-2.52) | 1.15 (1.13-1.17) | 1.77 * | 0.77 |
| `run_svd` | 200k CSR | 1 | 49.19 * | 99.91 * | 175.38 * | 0.49 |
| `run_svd` | 200k CSR | 4 | 16.61 * | 27.83 * | 50.94 * | 0.60 |
| `run_svd` | 200k CSR | 8 | 10.98 (10.96-11.11) | 15.71 (15.69-16.14) | 28.15 * | 0.70 |
| `run_svd` | 200k CSR | 48 | 5.72 (5.62-5.78) | 7.73 (7.56-7.75) | 11.62 * | 0.74 |
| `run_svd` | 200k CSC | 1 | 66.19 * | 155.13 * | 279.46 * | 0.43 |
| `run_svd` | 200k CSC | 4 | 20.40 * | 40.47 * | 74.11 * | 0.50 |
| `run_svd` | 200k CSC | 8 | 12.49 (12.38-12.76) | 22.56 (22.52-22.89) | 38.91 * | 0.55 |
| `run_svd` | 200k CSC | 48 | 6.50 (6.48-6.60) | 11.68 (11.61-11.69) | 17.86 * | 0.56 |
| `reduce_kernel` | 25k CSR | 1 | 9.63 * | 15.35 * | 24.78 * | 0.63 |
| `reduce_kernel` | 25k CSR | 4 | 4.62 * | 5.86 * | 8.16 * | 0.79 |
| `reduce_kernel` | 25k CSR | 8 | 3.52 (3.51-3.53) | 4.11 (4.09-4.19) | 5.69 * | 0.86 |
| `reduce_kernel` | 25k CSR | 48 | 2.72 (2.63-2.72) | 2.77 (2.74-2.79) | 3.12 * | 0.98 |
| `reduce_kernel` | 25k CSC | 1 | 11.43 * | 15.10 * | 28.14 * | 0.76 |
| `reduce_kernel` | 25k CSC | 4 | 4.45 * | 5.99 * | 8.97 * | 0.74 |
| `reduce_kernel` | 25k CSC | 8 | 3.46 (3.44-3.52) | 4.20 (4.18-4.28) | 6.18 * | 0.82 |
| `reduce_kernel` | 25k CSC | 48 | 2.68 (2.64-2.76) | 3.00 (2.94-3.06) | 3.58 * | 0.89 |
| `reduce_kernel` | 200k CSR | 1 | 58.81 * | 104.80 * | 179.14 * | 0.56 |
| `reduce_kernel` | 200k CSR | 4 | 27.06 * | 38.85 * | 59.42 * | 0.70 |
| `reduce_kernel` | 200k CSR | 8 | 20.39 (20.39-20.61) | 27.05 (26.96-27.28) | 37.80 * | 0.75 |
| `reduce_kernel` | 200k CSR | 48 | 15.53 (15.38-15.66) | 16.96 (16.67-17.16) | 20.16 * | 0.92 |
| `reduce_kernel` | 200k CSC | 1 | 89.99 * | 154.79 * | 266.52 * | 0.58 |
| `reduce_kernel` | 200k CSC | 4 | 31.54 * | 47.10 * | 78.55 * | 0.67 |
| `reduce_kernel` | 200k CSC | 8 | 22.06 (21.41-22.23) | 30.05 (30.01-30.25) | 45.16 * | 0.73 |
| `reduce_kernel` | 200k CSC | 48 | 15.35 (15.16-15.43) | 19.09 (19.05-19.75) | 26.32 * | 0.80 |

**Backed solver, streamed** (`backed_resident=False`):

| | File | Threads | Lanczos | Lanczos, `b = 24` | Halko-5 | Halko-10 | Lanczos / Halko-5 | `b = 24` / Halko-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `run_svd` | 25k CSR | 1 | 8.67 * | 10.63 * | 13.37 * | 25.12 * | 0.65 | 0.80 |
| `run_svd` | 25k CSR | 4 | 6.51 * | 3.82 * | 4.40 * | 7.66 * | 1.48 | 0.87 |
| `run_svd` | 25k CSR | 8 | 6.46 (6.33-6.47) | 3.51 (3.40-3.52) | 3.04 (2.94-3.13) | 5.63 (5.34-5.63) | 2.12 | 1.15 |
| `run_svd` | 25k CSR | 48 | 6.53 (6.48-6.55) | 3.30 (3.28-3.32) | 2.90 (2.90-2.96) | 5.22 (5.18-5.25) | 2.25 | 1.14 |
| `run_svd` | 25k CSC | 1 | 8.28 * | 10.69 * | 16.43 * | 27.53 * | 0.50 | 0.65 |
| `run_svd` | 25k CSC | 4 | 6.61 * | 3.85 * | 4.46 * | 8.25 * | 1.48 | 0.86 |
| `run_svd` | 25k CSC | 8 | 6.40 (6.37-6.44) | 3.45 (3.44-3.57) | 3.10 (3.08-3.13) | 5.62 (5.58-5.69) | 2.06 | 1.11 |
| `run_svd` | 25k CSC | 48 | 6.77 (6.74-6.78) | 3.46 (3.45-3.57) | 3.00 (2.99-3.02) | 5.33 (5.31-5.36) | 2.26 | 1.15 |
| `run_svd` | 200k CSR | 1 | 58.43 * | 77.54 * | 101.87 * | 188.96 * | 0.57 | 0.76 |
| `run_svd` | 200k CSR | 4 | 45.15 * | 23.79 * | 28.83 * | 53.12 * | 1.57 | 0.83 |
| `run_svd` | 200k CSR | 8 | 44.13 (44.04-46.62) | 23.50 (22.93-23.66) | 15.60 (15.28-16.32) | 28.58 (27.80-28.71) | 2.83 | 1.51 |
| `run_svd` | 200k CSR | 48 | 45.18 (44.62-47.46) | 22.71 (22.61-24.13) | 10.81 (10.58-11.04) | 19.59 (19.45-19.89) | 4.18 | 2.10 |
| `run_svd` | 200k CSC | 1 | 77.61 * | 104.83 * | 159.29 * | 271.75 * | 0.49 | 0.66 |
| `run_svd` | 200k CSC | 4 | 49.01 * | 32.03 * | 41.43 * | 76.13 * | 1.18 | 0.77 |
| `run_svd` | 200k CSC | 8 | 43.65 (42.60-46.55) | 22.16 (22.08-23.49) | 24.88 (24.15-25.38) | 45.14 (44.77-46.11) | 1.75 | 0.89 |
| `run_svd` | 200k CSC | 48 | 44.85 (44.74-46.23) | 23.96 (23.46-25.19) | 21.81 (20.19-22.43) | 38.67 (38.03-41.39) | 2.06 | 1.10 |
| `reduce_kernel` | 25k CSR | 1 | 11.74 * | 19.23 * | 15.97 * | 26.70 * | 0.74 | 1.20 |
| `reduce_kernel` | 25k CSR | 4 | 8.61 * | 7.73 * | 5.89 * | 8.96 * | 1.46 | 1.31 |
| `reduce_kernel` | 25k CSR | 8 | 8.97 (8.48-9.07) | 6.89 (6.46-6.92) | 4.53 (4.48-4.68) | 6.46 (6.40-6.67) | 1.98 | 1.52 |
| `reduce_kernel` | 25k CSR | 48 | 9.09 (9.08-9.31) | 6.57 (6.54-6.82) | 4.37 (4.28-4.40) | 6.27 (5.88-6.33) | 2.08 | 1.50 |
| `reduce_kernel` | 25k CSC | 1 | 12.80 * | 21.44 * | 16.13 * | 27.05 * | 0.79 | 1.33 |
| `reduce_kernel` | 25k CSC | 4 | 8.16 * | 7.83 * | 6.13 * | 9.45 * | 1.33 | 1.28 |
| `reduce_kernel` | 25k CSC | 8 | 8.84 (8.51-8.94) | 6.66 (6.36-6.81) | 4.67 (4.60-4.71) | 6.80 (6.74-6.92) | 1.89 | 1.43 |
| `reduce_kernel` | 25k CSC | 48 | 9.21 (9.08-9.40) | 6.71 (6.66-6.84) | 4.39 (4.36-4.57) | 6.22 (6.18-6.42) | 2.10 | 1.53 |
| `reduce_kernel` | 200k CSR | 1 | 72.08 * | 112.33 * | 113.25 * | 185.92 * | 0.64 | 0.99 |
| `reduce_kernel` | 200k CSR | 4 | 42.96 (41.84-43.11) | 41.38 * | 38.44 (37.36-39.16) | 61.45 * | 1.12 | 1.08 |
| `reduce_kernel` | 200k CSR | 8 | 41.79 (41.52-43.07) | 33.10 (32.72-33.20) | 25.71 (25.49-26.05) | 36.81 (36.56-38.01) | 1.63 | 1.29 |
| `reduce_kernel` | 200k CSR | 48 | 44.31 (44.13-44.57) | 34.09 (33.36-35.94) | 18.26 (17.91-19.19) | 24.22 (24.03-24.42) | 2.43 | 1.87 |
| `reduce_kernel` | 200k CSC | 1 | 97.89 * | 169.62 * | 145.22 * | 271.98 * | 0.67 | 1.17 |
| `reduce_kernel` | 200k CSC | 4 | 41.50 (41.06-42.27) | 53.86 * | 48.01 (47.41-48.36) | 80.54 * | 0.86 | 1.12 |
| `reduce_kernel` | 200k CSC | 8 | 41.58 (41.18-43.92) | 36.05 (35.74-36.54) | 29.92 (29.89-31.44) | 46.22 (45.91-46.25) | 1.39 | 1.20 |
| `reduce_kernel` | 200k CSC | 48 | 42.28 (41.92-43.28) | 34.99 (33.95-35.49) | 24.64 (24.52-24.76) | 35.15 (35.15-35.30) | 1.72 | 1.42 |

- `reduce_kernel` includes the write of its result, about 1.8 s at 25k and 10 s at 200k. The solver alone (200k CSR,
  48 threads): kept 5.09 s (Lanczos) and 6.69 s (Halko-5), streamed 34.50 and 8.28 s.
- **Passes over the file:**

  | | Lanczos | Lanczos, `b = 24` | Halko-5 | Halko-10 |
  |---|---:|---:|---:|---:|
  | `run_svd`, 25k / 200k CSC | 28 / 28 | 14 / 14 | 12 / 12 | 22 / 22 |
  | `run_svd`, 200k CSR (fused) | 28 | 14 | 6 | 11 |
  | `reduce_kernel`, 25k / 200k CSC | 41 / 33 | 27 / 23 | 13 / 13 | 23 / 23 |
  | `reduce_kernel`, 200k CSR (fused) | 33 | 23 | 7 | 12 |

- **Peak RSS** at 200k (process, 8 threads, CSR; `run_svd` / `reduce_kernel`): streamed Lanczos 708 / 690 MB, with
  `b = 24` 879 / 865 MB, Halko 666 / 672 MB; kept 6.41 / 4.49 GB for Lanczos and 6.37 / 4.47 GB for Halko. The number
  of iterations does not change it.
- **Eight CPUs only** (`taskset`, 200k CSR `run_svd`, 8 threads, 3 runs): kept 10.88 s for Lanczos and 18.08 s for Halko-5,
  streamed 43.62 and 16.87 s. The picture is that of 8 threads with idle CPUs.

**Accuracy** (range over seeds 0 to 2 and both sizes, CSR; the CSC files agree at seed 0). The sine is that of the largest
angle between the leading 20 right vectors and the 30 of ARPACK:

| | Worst of 30 singular values | Components off by more than 1% | Leading 20 right vectors |
|---|---:|---:|---:|
| `run_svd`, Halko-5 | 0.09-0.63% | 0 | 2.4e-3 to 9.6e-3 |
| `run_svd`, Halko-10 | 4.7e-6 to 1.8e-4 | 0 | 1.8e-5 to 8.6e-5 |
| `run_svd`, Lanczos | 5.4e-9 to 1.3e-7 | 0 | 3.9e-8 to 2.9e-6 |
| `reduce_kernel`, Halko-5 | 1.3-4.1% | 1 to 4 | 4.4e-3 to 2.2e-2 |
| `reduce_kernel`, Halko-10 | 0.02-0.31% | 0 | 3.5e-5 to 2.5e-4 |
| `reduce_kernel`, Lanczos | 7.4e-9 to 1.7e-8 | 0 | 7e-12 to 3.3e-9 |

The errors of Halko sit in the last components: with all 30 vectors instead of the leading 20, the sine for the kernel is
0.29 to 0.80 with 5 iterations, 0.04 to 0.23 with 10, and below 4e-4 with Lanczos.

**Lanczos block size, in memory** (C++, `run_svd` on each matrix):

| Matrix | Threads | 1 | 4 | **8** | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| 25k CSR, raw | 8 | 2.41 * | 1.10 (1.08-1.11) | 1.06 (1.05-1.07) | 1.17 (1.17-1.18) | 1.40 * |
| 25k CSR, raw | 48 | 0.98 * | 0.39 (0.39-0.46) | 0.39 (0.38-0.43) | 0.46 (0.46-0.96) | 0.59 * |
| 25k CSC, raw | 8 | 2.52 * | 0.92 * | 0.96 * | 1.13 * | 1.49 * |
| 25k CSC, raw | 48 | 0.94 * | 0.36 * | 0.37 * | 0.46 * | 0.67 * |
| 200k CSR, raw | 8 | 19.42 * | 8.81 (8.79-8.84) | 7.73 (7.71-7.75) | 8.54 (8.54-8.61) | 10.30 * |
| 200k CSR, raw | 48 | 8.96 * | 3.39 (3.28-3.48) | 3.26 (2.95-5.15) | 3.94 (3.83-3.98) | 4.05 * |
| 200k CSC, raw | 8 | 16.59 * | 9.06 (9.06-9.14) | 9.50 (9.42-9.54) | 10.15 (10.04-10.23) | 12.11 * |
| 200k CSC, raw | 48 | 5.05 * | 4.67 (4.54-4.69) | 4.53 (4.52-4.53) | 4.26 (4.25-4.65) | 4.95 * |
| 25k CSR, normalized | 8 | 2.41 * | 1.29 * | 1.13 * | 1.34 * | 1.90 * |
| 25k CSR, normalized | 48 | 0.95 * | 0.47 * | 0.52 * | 0.53 * | 0.76 * |
| 25k CSC, normalized | 8 | 2.10 * | 1.11 (1.11-1.14) | 1.10 (1.09-1.10) | 1.41 (1.40-1.45) | 2.19 * |
| 25k CSC, normalized | 48 | 0.92 * | 0.46 (0.45-0.46) | 0.43 (0.42-0.43) | 0.58 (0.57-0.58) | 0.92 * |
| 200k CSR, normalized | 8 | 19.77 * | 8.50 (8.44-8.58) | 7.93 (7.92-7.96) | 9.78 (9.76-9.84) | 12.31 * |
| 200k CSR, normalized | 48 | 8.69 * | 4.33 (4.25-4.51) | 3.42 (3.26-3.72) | 4.34 (4.01-4.68) | 5.27 * |
| 200k CSC, normalized | 8 | 13.77 * | 9.98 (9.94-10.07) | 10.45 (10.45-10.47) | 12.62 (12.48-13.56) | 16.48 * |
| 200k CSC, normalized | 48 | 4.77 * | 4.80 (4.67-4.96) | 4.93 (4.62-5.05) | 5.83 (5.41-6.02) | 6.76 * |

**Lanczos block size, backed** (C++, single runs):

| Matrix | Threads | kept: 4 | **8** | 16 | 24 | streamed: 4 | **8** | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25k CSR, raw | 8 | 1.42 | 1.37 | 1.43 | 1.67 | 8.56 | 5.97 | 4.06 | 3.32 |
| 25k CSR, raw | 48 | 0.77 | 0.78 | 0.83 | 1.03 | 9.16 | 6.58 | 4.43 | 3.35 |
| 25k CSC, raw | 8 | 1.31 | 1.30 | 1.44 | 1.72 | 8.76 | 5.98 | 3.94 | 3.23 |
| 25k CSC, raw | 48 | 0.73 | 0.72 | 0.79 | 0.95 | 9.79 | 7.10 | 4.42 | 3.42 |
| 200k CSR, raw | 8 | 11.72 | 10.61 | 10.73 | 12.22 | - | 45.90 | 29.85 | 23.60 |
| 200k CSR, raw | 48 | 5.94 | 5.58 | 5.84 | 6.68 | - | 46.97 | 30.46 | 23.71 |
| 200k CSC, raw | 8 | 11.88 | 12.20 | 13.07 | 15.37 | - | 47.48 | 31.42 | 23.66 |
| 200k CSC, raw | 48 | 6.40 | 6.50 | 6.89 | 8.24 | - | 47.15 | 32.12 | 26.20 |
| 25k CSR, normalized | 8 | 1.60 | 1.40 | 1.58 | 2.13 | 8.25 | 5.49 | 3.94 | 3.82 |
| 25k CSR, normalized | 48 | 0.82 | 0.70 | 0.83 | 1.14 | 8.70 | 5.80 | 4.39 | 3.94 |
| 25k CSC, normalized | 8 | 1.46 | 1.36 | 1.63 | 2.39 | 7.83 | 5.16 | 3.88 | 3.91 |
| 25k CSC, normalized | 48 | 0.79 | 0.77 | 0.87 | 1.22 | 7.90 | 5.33 | 4.05 | 3.87 |
| 200k CSR, normalized | 8 | 11.19 | 9.63 | 11.29 | 13.45 | - | 33.27 | 25.07 | 21.54 |
| 200k CSR, normalized | 48 | 5.09 | 4.64 | 10.42 | 6.78 | - | 34.77 | 27.33 | 22.69 |
| 200k CSC, normalized | 8 | 11.66 | 12.35 | 15.04 | 19.09 | - | - | - | - |
| 200k CSC, normalized | 48 | 6.23 | 5.75 | 6.86 | 9.59 | - | - | - | - |

- **Products** for `b` = 1 / 4 / 8 / 16 / 24: raw 25k 118 / 40 / 28 / 18 / 14, raw 200k 116 / 42 / 28 / 18 / 14,
  normalized 25k 126 / 52 / 34 / 24 / 22, normalized 200k 122 / 46 / 32 / 24 / 20. Restarts: 1 to 3. A larger block
  reads the file less often but multiplies more columns in total (raw 200k: 116 / 168 / 224 / 288 / 336).
- **Accuracy:** every solve converged; the worst singular value is off by at most 2e-7 for every size.
- **Memory** above the matrix at 200k, 48 threads: 187 MB for `b = 4`, 223 for 8, 321 for 16, 430 for 24 (raw CSR).
- **Larger blocks** (product counts only): `b` = 32 / 40 / 48 needs 14 / 12 / 10-12 products on the raw counts and
  18-20 / 18-20 / 16-18 on the normalized ones. There is little left to gain beyond 24.
- The 10.42 s of the kept, normalized 200k CSR file (`b = 16`, 48 threads) look like a disturbed run; not repeated.
- **One thread,** raw 200k CSR, `b` = 4 / 8 / 16: 49.1 / 49.5 / 58.4 s (single runs).

**What each change would touch.** Each default was changed in a scratch copy, and the default suite and (for the two C++
defaults) ctest were run on it:

| Change | Failing Python tests | Goldens | C++ tests |
|---|---|---|---|
| Lanczos for backed input (T3) | `test_direct_reduction.py::test_solver_defaults_and_provenance[backed]`, `backed/test_lazy_transform_cache.py::test_minimal_lazy_workflow_matches_eager_layer_reference` (its in-memory side asks for Halko) | `synthetic_backed/reduce_kernel_backed` | none |
| Lanczos `b = 24` (T3) | `test_svd_robustness.py::test_lanczos_iteration_limit_gives_valid_partial_svd[3-dense, 3-sparse]`, `test_direct_reduction.py::test_corrections_warn_without_convergence` (both now converge within their limit) | `synthetic_small/reduce_kernel`, `synthetic_small/batch_correction` | `kernel_correction` (2 checks) |
| Halko, 10 iterations (T3) | `backed/test_backed_fused_normal.py::test_halko_pass_counts` (12 cases), `test_svd_robustness.py::test_svd_diagnostics_in_results_and_uns` | `synthetic_small/reduce_kernel`, `synthetic_backed/reduce_kernel_backed` | `decomp_utils` (4 checks), `kernel_correction` (3 checks) |

- The side-by-side ctest runs of the two C++ variants also failed `backed_resident` (`b = 24`) and `h5ad_matrix_io` (10
  iterations), both on opening a temporary file. The two runs shared one temporary directory; run one at a time, both
  tests pass in both variants, so the table leaves them out.
- The two C++ defaults also change R's results and in-memory ones: `b` those of sparse input, the iterations those of
  dense input. They would also need new reference hashes for `tests/backed/reference_products.py`. The backed solver is
  chosen in Python only (`_select_svd_algorithm_backed`).

- **Found:** Lanczos gains no time from more than 8 threads on streamed files (200k CSR 44.1 s at 8, 45.2 s at 48): its
  28 reads take most of the time, and its products are too light to hide them.
- **Found: Halko-10 is rarely the best choice.** Kept, Lanczos takes 0.23 to 0.87 of its time. Streamed, Lanczos with
  `b = 24` takes 0.39 to 1.08, except on the 200k CSR file at 48 threads (1.16 and 1.41), and is more accurate.
- **Deviation: the grid was trimmed.** Repeats cover 8 and 48 threads, and 4 for the close case (streamed `reduce_kernel` at
  200k). Kept Halko-10 runs, 1 thread and most 4-thread rows are single runs; their ratios are far from the
  threshold. Backed block sizes are single runs; 8 and 24 are repeated through Python in the streamed table. `b = 1`
  was not run on the backed 200k files.
- **Deviation: `b = 24` in the solver tables** comes from a scratch build of the same code with another default, since
  Python does not expose the block size.
- **Not verified here:** macOS, MKL, LLVM and Intel OpenMP; a cold page cache, which favors fewer passes further; more
  than 200k cells; the effect of Halko's error on the later steps of ACTIONet.

Changelog: none; no behavior changes.

### Slice F - column takes (P8.12)

Column takes of a CSR file read the indices and then only the values they need, for dense and, new, for sparse output.
Everything here was measured on the machine of this phase, one timing at a time, with the file in the page cache unless
stated (Verified by the implementing agent; not re-run independently). Scripts and raw rows:
`/data/actionet_p8_check/scratch/sliceF/`, `/data/actionet_p8_check/results/sliceF*`.

| Item | Result | Tier |
|---|---|---|
| Structure | `take_columns_dense_csr_` (about 315 lines) is replaced by a scan (`scan_rows_`), a read (`read_take_values_`) and a scatter that the two outputs supply (`take_columns_csr_`). | T0 |
| Sparse output | `takeColumnsSparse` uses the same scan and the same read. The CSC arrays are built by a counting sort instead of Armadillo's sort of triplets, for CSC files too. | T0 |
| Buffers | Both reads go into the raw buffers of the block source, at the widths of the file, instead of new arrays converted by HDF5 for every block. | T0 |
| Blocks in memory | A block in the buffers or in the resident store is scanned there, also for dense output and for selected rows. | T0 |
| Point reads | The 5% limit stays for contiguous data. Chunked data with chunks of at most 1 MiB: up to 50% of the chunks, with at most one point per 256 values. | T0 |
| Benchmark | `tests/benchmark_backed_take_columns.py`: `--columns`, `--rows`, `--n-threads`, `peak_rss_mb`. | - |

- **Suite** (the commands of `run_suite.sh`, split by test file, 8 at a time on 6 CPUs each): 1878 passed, 3 skipped, 1 xfailed; native
  engine 894 passed, 2 skipped, 9 xfailed; python engine 901 passed, 2 skipped, 2 xfailed; the goldens are part of the first
  run; ctest 22/22, 17/17 without HDF5; 0 compiler warnings. 69 new Python tests in `test_backed_take_columns.py`.
- **Reference hashes** (`reference_products.py --memory`) against `ref_sliceD2_large.json`:
  `0 differ, 0 missing, 0 new` streamed and `--resident`: 3,384 cases with `scale_25k`, of which 3,168 are the small ones.
  The process must see all 48 CPUs: pinned to 7, 90 dense products differ from the reference in the base build too, since
  OpenBLAS sizes its team by them. The two builds agree there as well (3,168 cases, 0 differ).
- **Further comparison of the two builds:** SHA-256 of the result arrays (for sparse output `indptr`, `indices` and `data`) in
  76,848 cases, before and after: CSR, CSC and non-canonical files; contiguous, chunked and gzip storage; 8 index and 10
  value types; NaN, infinities and stored zeros; repeated and reordered rows and columns; streamed and resident; 1 to
  48 threads. All results of valid files are identical. 504 cases differ, all of one kind, see "Found: corrupt files".
- **Sanitizers:** `test_backed_resident`, `test_backed_h5_layer` and a program that makes dense and sparse takes on 8 threads
  give no report under ASan and UBSan.
- **Shared libhdf5** (conda-forge, HDF5 2.3.1): `tests/backed` gives 904 passed, 2 skipped. The stress test (30 s, without and with
  prefetch) passes there and with two libhdf5 copies.

**Before and after.** Random columns, all rows. Seconds of one take, as median (range) of three alternating runs, each in
its own process; peak RSS of the process in MB (about 200 MB of it before the take):

| CSR file | Threads | Output | Columns | Before | After | After / before | Peak RSS |
|---|---:|---|---:|---:|---:|---:|---:|
| 200k | 48 | dense | 1 | 1.35 (1.29-1.37) | 0.55 (0.52-0.56) | 0.41 | 258 -> 258 |
| 200k | 48 | dense | 10 | 4.15 (3.63-4.18) | 1.45 (1.37-1.46) | 0.35 | 313 -> 354 |
| 200k | 48 | dense | 100 | 3.85 (3.79-4.32) | 1.42 (1.40-1.44) | 0.37 | 454 -> 494 |
| 200k | 48 | dense | 1000 | 5.01 (4.91-5.09) | 2.57 (2.53-2.61) | 0.51 | 1852 -> 1892 |
| 200k | 48 | sparse | 1 | 1.99 (1.95-2.15) | 0.57 (0.55-0.58) | 0.29 | 339 -> 257 |
| 200k | 48 | sparse | 10 | 2.08 (1.98-2.19) | 1.33 (1.30-1.41) | 0.64 | 341 -> 340 |
| 200k | 48 | sparse | 100 | 2.46 (2.34-2.48) | 1.48 (1.48-1.50) | 0.60 | 430 -> 389 |
| 200k | 48 | sparse | 1000 | 5.40 (5.23-5.92) | 2.10 (1.98-2.22) | 0.39 | 1474 -> 788 |
| 200k | 8 | dense | 1 | 1.40 (1.18-1.42) | 0.55 (0.50-0.56) | 0.39 | 258 -> 258 |
| 200k | 8 | dense | 10 | 3.61 (3.55-4.04) | 1.42 (1.34-1.46) | 0.39 | 313 -> 354 |
| 200k | 8 | dense | 100 | 3.88 (3.84-4.19) | 1.55 (1.55-1.58) | 0.40 | 453 -> 493 |
| 200k | 8 | dense | 1000 | 4.82 (4.82-5.21) | 2.60 (2.38-2.62) | 0.54 | 1858 -> 1893 |
| 200k | 8 | sparse | 1 | 1.98 (1.96-2.03) | 0.51 (0.51-0.54) | 0.26 | 339 -> 257 |
| 200k | 8 | sparse | 10 | 2.09 (1.90-2.10) | 1.34 (1.31-1.42) | 0.64 | 341 -> 340 |
| 200k | 8 | sparse | 100 | 2.36 (2.13-2.42) | 1.51 (1.46-1.52) | 0.64 | 430 -> 390 |
| 200k | 8 | sparse | 1000 | 5.51 (5.14-6.01) | 2.25 (2.21-2.26) | 0.41 | 1474 -> 788 |
| 25k | 48 | dense | 1 | 0.18 (0.18-0.18) | 0.09 (0.09-0.09) | 0.48 | 245 -> 245 |
| 25k | 48 | dense | 10 | 0.58 (0.57-0.58) | 0.16 (0.16-0.16) | 0.27 | 291 -> 331 |
| 25k | 48 | dense | 100 | 0.58 (0.54-0.59) | 0.25 (0.23-0.25) | 0.42 | 310 -> 350 |
| 25k | 48 | dense | 1000 | 0.66 (0.66-0.73) | 0.39 (0.37-0.39) | 0.59 | 507 -> 544 |
| 25k | 48 | sparse | 1 | 0.33 (0.29-0.34) | 0.09 (0.08-0.09) | 0.27 | 330 -> 245 |
| 25k | 48 | sparse | 10 | 0.32 (0.30-0.33) | 0.16 (0.15-0.16) | 0.49 | 330 -> 330 |
| 25k | 48 | sparse | 100 | 0.36 (0.34-0.36) | 0.24 (0.24-0.25) | 0.67 | 341 -> 338 |
| 25k | 48 | sparse | 1000 | 0.70 (0.70-0.72) | 0.36 (0.36-0.37) | 0.52 | 471 -> 415 |
| 25k | 8 | dense | 1 | 0.17 (0.16-0.20) | 0.09 (0.08-0.09) | 0.50 | 245 -> 244 |
| 25k | 8 | dense | 10 | 0.50 (0.49-0.57) | 0.16 (0.16-0.16) | 0.31 | 290 -> 331 |
| 25k | 8 | dense | 100 | 0.57 (0.49-0.58) | 0.23 (0.23-0.25) | 0.41 | 310 -> 350 |
| 25k | 8 | dense | 1000 | 0.68 (0.65-0.73) | 0.36 (0.36-0.40) | 0.53 | 513 -> 548 |
| 25k | 8 | sparse | 1 | 0.28 (0.28-0.32) | 0.09 (0.09-0.09) | 0.31 | 329 -> 245 |
| 25k | 8 | sparse | 10 | 0.30 (0.28-0.32) | 0.16 (0.16-0.16) | 0.51 | 330 -> 330 |
| 25k | 8 | sparse | 100 | 0.35 (0.35-0.36) | 0.25 (0.22-0.25) | 0.72 | 341 -> 338 |
| 25k | 8 | sparse | 1000 | 0.71 (0.61-0.72) | 0.37 (0.33-0.38) | 0.52 | 472 -> 417 |
| 25k | 1 | dense | 1 | 0.28 (0.27-0.28) | 0.13 (0.12-0.14) | 0.47 | 245 -> 245 |
| 25k | 1 | dense | 10 | 0.58 (0.53-0.65) | 0.22 (0.21-0.22) | 0.38 | 291 -> 331 |
| 25k | 1 | dense | 100 | 0.64 (0.64-0.66) | 0.31 (0.28-0.31) | 0.48 | 310 -> 350 |
| 25k | 1 | dense | 1000 | 0.87 (0.87-0.89) | 0.50 (0.45-0.52) | 0.57 | 524 -> 547 |
| 25k | 1 | sparse | 1 | 0.33 (0.30-0.34) | 0.14 (0.14-0.14) | 0.42 | 330 -> 245 |
| 25k | 1 | sparse | 10 | 0.34 (0.33-0.35) | 0.21 (0.21-0.22) | 0.63 | 330 -> 329 |
| 25k | 1 | sparse | 100 | 0.33 (0.32-0.38) | 0.31 (0.28-0.31) | 0.92 | 341 -> 338 |
| 25k | 1 | sparse | 1000 | 0.71 (0.68-0.74) | 0.43 (0.43-0.46) | 0.61 | 471 -> 423 |

- **Selected rows** (25k, 100 columns, 48 threads), before -> after: sparse output with 100 rows 0.239 -> 0.008 s, 4,096 rows
  0.255 -> 0.147 s, 10,000 rows 0.298 -> 0.241 s; dense 0.007 -> 0.008, 0.153 -> 0.147 and 0.570 -> 0.244 s.
- **Lazy log-normalization** (200k, 1000 columns, 48 threads; medians of three, two rounds): dense 5.5 and 5.3 -> 2.5 and
  2.7 s, sparse 5.7 and 5.8 -> 2.1 and 2.2 s.
- **CSC files** (25k, 48 threads): 1000 columns sparse 0.147 -> 0.108 s and 319 -> 264 MB; the other cases are unchanged (up
  to 0.02 s for 100 columns; dense output 0.150 and 0.138 s for 1000).
- **Guide calling's pattern** (sparse takes of 512 columns, one after the other): 200k cells x 2,000 guides 0.27 -> 0.09-0.11 s;
  all 31,728 genes of the 25k file 27.2-27.6 -> 14.9-15.3 s.

**The point-read threshold.** Time of a point read divided by the time of one read of the block's values, through
`SparseChunkReader` (blocks of 5M values, 10M for the 200k file; median of 3 warm and cold, one run for 200k cold). "Points"
is their number per touched unit:

| Units touched | Points | Contiguous, warm | cold | Chunks of 16,384, warm | cold | gzip, warm | 200k file, warm | cold |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2% | 16 | 0.04 | 0.89 | 0.01 | 0.04 | 0.02 | 0.01 | 0.03 |
| 5% | 16 | 0.09 | **2.15** | 0.03 | 0.10 | 0.05 | 0.04 | 0.06 |
| 10% | 16 | 0.19 | 3.90 | 0.07 | 0.22 | 0.10 | 0.06 | 0.14 |
| 30% | 16 | 0.64 | 1.11 | 0.18 | 0.63 | 0.29 | 0.18 | 0.44 |
| 50% | 16 | 1.13 | 1.22 | 0.28 | 0.91 | 0.47 | 0.27 | 0.64 |
| 50% | 256 | 8.39 | - | 0.73 | - | 0.54 | 0.49 | - |
| 100% | 256 | 18.7 | - | 1.45 | - | 1.06 | 0.96 | - |

- Contiguous data: 5% is right as a compromise. Warm, about 40% would do; cold, the break-even is near 2% on this disk.
- Chunked data: HDF5 reads whole chunks for points too, so they only save. The second limit is the cost of a point, about
  that of reading 100 values.
- **What it brings** (200k, sparse, 48 threads, the new code with the old rule -> with the new one, medians of three): a gene
  found in 0.5% of the cells 0.99 -> 0.56 s, 1% 1.40 -> 0.62 s, 2% 1.36 -> 0.68 s, 4% 1.43 -> 0.83 s, 6% 1.40 -> 1.23 s; ten genes of
  0.2% 1.40 -> 0.67 s. Outside that range (0.2% and 10%) nothing changes. Against the code before this slice the 1% gene
  takes 0.63 instead of 3.95 s (dense) and 2.15 s (sparse).

- **Found: the dense take was slower than the sparse one** from 10 columns on (200k, 48 threads: 4.15 against 2.08 s). It allocated
  and zeroed 12 bytes per nonzero for every block and let HDF5 convert the values. Sharing its code as it was would have
  slowed the sparse take down, hence the buffers.
- **Found: corrupt files.** A sparse take with selected rows now checks those rows only, as the dense take always did.
  An invalid index in another row raised an error before and is not noticed now; the returned rows are right. This
  follows from the selective scan. Takes of all rows raise the same errors as before.
- **Memory:** a dense take holds the raw indices next to the raw values: 34 to 41 MB more from 10 columns on. Sparse takes need
  less: 1000 columns at 200k 788 instead of 1474 MB.
- **Slower: many sparse takes on a matrix that fits one block** scan the file each time; before, the decoded block stayed in the
  buffers. 63 takes on 3,000 x 2,000 with 24,000 nonzeros: 7 -> 13-15 ms. At the default chunk size such a matrix has at
  most about 4,000 cells.
- **Resident operators:** the sparse take of all rows still fills the store. With at most 4,096 selected rows it no longer does.
- **Correction to the spec:** follow-up 4.10 is about merging gaps in `h5ad_matrix_io.cpp` (backed subsets), not about this threshold.
  It stays open, for P9.
- **Not verified here:** macOS, MKL, LLVM and Intel OpenMP; network storage; the takes of 200k CSC files; full takes from a cold
  cache (only the reads of the threshold table).

Changelog:

- Reading columns of a backed CSR matrix takes a quarter to two thirds of the time it took (200k cells, 1 to 1000 genes,
  dense or sparse output). Results are bitwise unchanged.

### Closing checks (Linux)

Full page: [linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md). Code: `2745237` / `7dd6558`. Only documentation changed after it.

- **Checks:** suites 1878 passed, native engine 894, python engine 901, shared libhdf5 904; ctest 22/22, 17/17 without HDF5; 3,384 reference
  hashes, 0 differ, streamed and resident.
- **Before -> after P8,** 200k, 48 threads: `run_svd` 162 -> 7.5 s (9.9 s streamed); `reduce_kernel` 199 -> 16.6 s (18.0 s streamed);
  `run_actionet_backed` 395 -> 221 s; one pass 14-17 -> 1.5-1.6 s. Peak memory 0.9 GB -> 0.7 GB streamed, 4.5-6.4 GB in memory.
- **In-memory code is not slower:** sparse kernels T0 at 0.99 of the time (median), `reduce_kernel` 4.56 -> 4.43 s (Lanczos).
- **Slower:** backed `normalize_anndata`, 26.5 -> 30.4 s at 200k and 3.6 -> 3.9 s at 25k. The likely cause is the exact `log1p` on one thread in
  the native persisted transform. Fixed afterwards, see below.
- **Found:** `benchmark_backed_annotation.py` calls a function that no longer exists. It was run through an adapter; the script is unchanged.
- **Acceptance:** met, except for dense files (14 passes for `reduce_kernel`, own team sizes), which are left out by decision.
- **Done afterwards** (2026-12-31): macOS, CI and the merge into `dev-core-cleanup`; MKL, LLVM and Intel OpenMP, see "Other builds".

### Faster backed normalization (2026-12-31)

Plan: [P8_NORMALIZE_SPEEDUP_PLAN.md](P8_NORMALIZE_SPEEDUP_PLAN.md), slices 1 to 3. Everything is Verified on the Linux machine unless marked.

| Slice | Result | Tier |
|---|---|---|
| 1 Row sums | One pass over the stored arrays, with scipy's bits. A CSC matrix is no longer loaded once per chunk of rows | T0 |
| 2 Native transform | Value loop and float32 conversion on the team; reused buffers; `indices` copied as stored; no chunk cache for whole chunks | T0 |
| 3 Writeback | Starts after every write instead of an `fsync` stop every 512 MB; failed writes are raised, also in subset and copy | T0 |

`tests/benchmark_backed_normalize.py`, seconds, medians of alternating runs on fresh copies ("before" is `bc78403`). The stored bits are equal in
every row with a "before":

| File | Threads | Before | After | Runs |
|---|---:|---:|---:|---|
| 25k CSR | 48 / 8 / 1 | 4.06 / 3.92 / 4.12 | 0.98 / 1.12 / 1.75 | 3 each |
| 25k CSC | 48 | 6.93 | 1.13 | 3 |
| 25k CSR, gzip | 48 | 15.0 | 11.7 | 2 |
| Dense, 4,000 x 31,728 | 48 | 2.38 | 0.94 | 3 |
| 200k CSR | 48 | 29.2 (28.1-30.0) | 7.11 (7.06-7.16) | 3 |
| 200k CSR | 8 / 1 | - | 7.58 / 12.4 | 1 |
| 200k CSC | 48 | 122 | 8.55 | 1 / 2 |
| 200k CSR, cold cache | 48 | 43.7 | 23.6 | 1 |
| 3,000 x 2,000, 300,000 nonzeros | 48 | 0.064 | 0.066 (0.055-0.068) | 5 |

- **Where the time goes at 200k CSR,** before -> after: row sums 4.9 -> 1.2, HDF5 reads 6.2 -> 1.3, value loop 6.1 -> 0.3, HDF5 writes 3.2 -> 1.6,
  waiting for the disk 3.4 -> 0.8.
- **Peak memory:** 1.16 -> 0.38 GB (200k CSR), 7.2 -> 0.33 GB (200k CSC). Dense stays at 1.2 GB: its row sums keep the general path.
- **Checks:** suites 1991 passed (default), 1007 (native), 1014 (python), 1017 (shared libhdf5 2.3.1); 113 new tests in each. ctest 23/23, 17/17 without HDF5.
  AddressSanitizer and UBSan clean on the three C++ tests of this code. 3,384 reference hashes, 0 differ. 0 compiler warnings. 54 edge cases
  (values around `FLT_MAX`, NaN, denormals, invalid indices) give the results and errors of the old build.
- **Found: failed writes were ignored** by every native writer, since before P8. `flush_and_fsync_file` returned false and no caller looked. The new
  C++ test makes `fsync` and `sync_file_range` fail and expects an error. That a damaged file could have been published follows from how
  Linux reports write errors (Reported; not reproduced).
- **Deviations from the plan:** source datasets are closed and reopened to turn off the chunk cache (a second open, as in the prototype, has no effect);
  a compressed chunk larger than a batch gets a batch of its own, up to the 128 MB limit.
- **Left:** gzip compression on one thread (slice 4, P9.7), 8 of the 11.7 s.
- **Not verified here:** macOS (no early writeback there; `fsync` as before), network storage. For MKL, Clang and `-march=native` see "Other builds".

Changelog:

- Backed `normalize_anndata` is about 4 times as fast for CSR and 14 times for large CSC files, with a third of the memory or less. Results are bitwise unchanged.
- A write to disk that fails during a backed normalization, subset or copy raises an error; the original file is kept.

### Other builds (2026-12-31)

Tables: [linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md), "Other builds". This covers what the slices above list as not verified for MKL, LLVM and
Intel OpenMP, and the real cgroup limit of slice D1.

- **Clang 18 with LLVM OpenMP, and GCC with MKL and Intel OpenMP:** every suite passes with the counts of the reference build; ctest 23/23. 0 warnings.
- **`actionet-r`** against the P8 core: 94 of 94, no warnings.
- **Real cgroup limits:** the budget follows the limit; `run_svd` keeps the matrix at 4 GB and streams at 2 GB, also at 200k. Nothing was killed.
- **`-march=native`:** fails tests that compare bits, because GCC then fuses multiplications and additions in some loops only: 2 Python and 3 C++ tests. The
  differences are one unit in the last place. With `-ffp-contract=off` they pass. Two of the three C++ tests fail on the pre-P8 core too. With Clang and the same flags only the AVX-512 `jsd`
  bound is missed. The default builds are not affected.
- **Fixed:** `install_optimized.sh --native` adds `-ffp-contract=off` on x86_64 (user, 2026-12-31), and every suite passes with it. It costs 5-9% in SVD and
  correction at 4 threads, up to 26% in Halko at 48 (0.65 -> 0.82 s), and nothing measurable in `run_action`. `--fp-contract-fast` brings the old flags back.
- **Done afterwards** (2026-12-31): CI, macOS and the merge into `dev-core-cleanup`.

Changelog:

- `install_optimized.sh --native` on x86_64 no longer changes the rounding of compiled loops. Add `--fp-contract-fast` for the previous flags.

### Audit after P8 (2026-12-31)

An audit of the whole phase, and the fixes the user asked for. Base: `85d586b` / `09e0f9b`. Rows marked Verified were measured or tested on the
Linux machine; the others follow from the code. Decisions: `context/DECISIONS.md`, "Backed compute operators".

| Finding | Fix | Evidence |
|---|---|---|
| **Edited layers of a backed object.** The solves read the layer from the file, AnnData holds the current copy in memory. `reduce_kernel` stored a reduction of the old values and then wrote the new layer to the same file | Layers are read from memory (user decision). `MatrixSource.reads_file` is the one check. `"auto"` stays Halko | Verified: `tests/backed/test_edited_layers.py`; anndata 0.12.10 and 0.13.5 |
| **`normalize_anndata` of a restructured layer** kept the indices of the file: an error, or silently wrong genes when the row counts agreed | The layer is written first when its structure differs from the file | Verified: the same tests |
| **Lost writes.** The normalization of a gzip or filtered matrix closed `indices` before the flush and dropped a failed write of that close. One failed `pwrite` replaced the file with wrong indices | Every written dataset stays open until `finish_destination()`; closing the destination file is checked | Verified: `check_one_failed_write` in `test_persist_blocks.cpp` (Linux only) |
| **Lock errors by text.** Python retried on text fragments, and the C++ matched HDF5's message with the path of the file in it | Only the type `BackedFileLockError` is retried. The C++ ignores the path, and a file system without locks (ENOLCK, ENOSYS, ENOTSUP) is no lock to retry. Failed opens print no HDF5 stack | Verified: `tests/backed/test_backed_open_operator.py`; the file system without locks from the code only |
| **Read-ahead on few CPUs.** The minimum of 6 looked at the requested threads: `OMP_NUM_THREADS=8` on 2 CPUs left a team of one thread | It uses the smaller of team and CPUs | Verified: passes had taken 1.6-1.9 times as long |
| **Views** of a backed object could be read before they were rejected | Rejected before anything is read | Verified: `tests/backed/test_backed_open_operator.py` |
| **Arguments.** `backed_chunk_size` was not checked everywhere; `install_optimized.sh -e` did not work; the backed specificity did not check the rows of `H` and took its team from another argument than the operator | A positive integer is required in corrections, specificity, guide calling and `open_backed_operator_for`; `-e` works; `H` is checked, and the scans use the operator's team | Verified: `tests/backed/test_backed_open_operator.py`; `-e` with a stand-in for `pip` |
| **Smaller crashes and gaps.** An `encoding-type` attribute with several strings overflowed the stack; Ctrl-C during the first HDF5 check left h5py's lock uninstalled for the process | The attribute must hold one string; the check runs again on the next call | Verified: `test_backed_open_operator.py`, `tests/test_hdf5_runtime.py` |
| **Dead code** | Removed: unused reader methods, `plan_dense_slabs` and `dense_slab_rows`, `detail::invalidate`, `validate_and_cast_index`, `MatrixSource.row_sum_of_squares` and `MatrixSource.feature_subset` | - |
| **Test-only bindings among those the package uses** | Moved to `_core._debug`: `operator_product`, `backed_row_stats`, `backed_pattern_counts`, `backed_block_profile`, `hdf5_guard_counters`, `set_backed_prefetch_min_bytes`, `BACKED_PREFETCH_MIN_BYTES`. The sections above use the old names | - |
| **A source file of 1,500 lines; one rule in two places** | Column takes are in `backed_sparse_column_takes.cpp` with the private header `block_stream.hpp`. `SideProductOperator::applies_to(S)` holds the rule for side products. A CSC take reads a repeated column once for dense output too | - |
| **Docs** | Superseded statements corrected in both `DECISIONS.md` files, the I/O guide, the chunking API and the plans; measurement tables of `DECISIONS.md` moved here | - |

**Layers, file against memory** (Verified; a layer of 384 MB, 8 threads; time and additional peak memory):

| | From the file | From memory |
|---|---:|---:|
| Halko | 0.74 s, +323 MB | 0.65 s, +2 MB |
| Lanczos | 2.61 s | 1.99 s |

In-memory Halko agrees with the solve over the file to 4e-15 in the singular values, Lanczos bit for bit. Choosing Lanczos for such layers would have
changed the weak singular values by up to 5.6% in the test.

**Suites after the fixes** (Verified; GCC 13.3, OpenBLAS, libgomp):

| Check | Result |
|---|---|
| Python, default engine | 2,111 passed, 3 skipped, 1 xfailed (with the specificity change below) |
| `tests/backed`, native / python engine | 1,072 passed, 20 xfailed / 1,090 passed, 2 xfailed; 2 skipped in each |
| anndata 0.12.10 with pandas 3 | 2,033 passed; 15 fail as on `85d586b` (dtype of string indices, a pandas deprecation), none new |
| C++ with / without HDF5 | 23/23 and 17/17; 0 warnings in the changed files |
| ASan and UBSan, the 8 C++ programs of this code | no report |
| `reference_products.py` against the hashes of slice D2, streamed and resident | 3,168 cases each, 0 differ |
| Random comparisons with numpy, scipy and the in-memory code | 17,525, 0 mismatches |
| `actionet-r` (`bfaf1e8`) | no warnings, 94 of 94 expectations |
| Time on 25k cells, 48 threads, before and after in alternation | product pass, takes, specificity, Halko solve, normalization: 0.94 to 1.02 |

**Specificity with negative values** (Verified; older than P8): in-memory sparse, backed sparse and dense input gave three different
answers. The user chose the rule of the first version, scores of `S - min(S)`. All paths agree with a numpy reference
(`tests/backed/test_specificity_negative_values.py`), and sparse results have the same bits in memory and backed. Simulated markers
among the 20 best genes: 9% (memory) and 7% (backed) before, 91% after.

Changelog:

- Functions use the current values of the layers of a backed AnnData. Before, solves, corrections and specificity used the values in the file, and
  results from a layer that was edited after the file was opened were wrong.
- A write that fails while a gzip-compressed backed matrix is normalized raises an error; the original file is kept.
- Feature specificity of sparse data with negative values is corrected; its scores change. Nonnegative data are unaffected.
- Test-only functions of `actionet._core` moved to `actionet._core._debug`.

## P9 - Backed subset, read and persist (2026-12-31, macOS and Linux)

Spec: [P9_backed_subset_read_persist.md](P9_backed_subset_read_persist.md); steps: [P9_IMPLEMENTATION_PLAN.md](P9_IMPLEMENTATION_PLAN.md). Branch
`core-cleanup/p9-backed-subset` in both repos, base `cebc305` / `eed8a96`. Machine: macOS arm64, 14 CPUs, 48 GB, APFS, two HDF5 libraries. Everything here is
Verified on that machine unless marked otherwise. Linux, with the
atlas: "Linux check" below.

| Item | Result | Tier |
|---|---|---|
| P9.0 rewrites keep edits | Every rewrite goes through `run_rewrite` and stores the object as it is in memory. Direct edits and deletions survive; the auto-persist setting stays out of the file | Fix |
| P9.1, P9.2 | The new file is checked by metadata. The object keeps its content: 0 calls of `ad.read_h5ad` in a rewrite | T0 |
| P9.3 lazy opening | Left out (user) | - |
| P9.4 | One warning per matrix and reason when the Python engine takes over. Locked files are read again without AnnData's handle | T0 |
| P9.5 cheap persist | A clone of the file is changed where the file system has clones; otherwise a complete file with `X` copied as it is stored | T0 |
| P9.6 filter | One native pass per iteration, CSR and CSC, also for views | T1 (sums of values that are not integers); the masks are the same |
| P9.7 | Copies without decompression; shared `indices` stay shared | T0 |
| P9.8, P9.11, 4.10 | One transfer loop for every selector, packed on the team | T0 |
| P9.9 | One rewrite for a view in place, dense rows in any order, objects without `X`, `ACTIONET_SCRATCH_DIR` | Fix |
| P9.10 | `h5ad_matrix_io.cpp` split into six files | T0 |
| After the Linux check | Read-ahead for files that are not in the page cache, Linux only; three of six rules for HDF5 versions removed ("Linux check", below). Tested on macOS ("macOS after the Linux check", below) | T0 |

### Times

Best of 2, each run in its own process on a copy of the file with a warm cache; base and P9 one after the other. The whole call, not only the transfer.

| Operation | File | Before | After | Peak memory, before -> after |
|---|---|---:|---:|---|
| Subset, 50% of the rows | 200k cells, 6.2 GB | 1.72 s | 1.02 s | 0.53 -> 0.43 GB |
| Subset, 99.9% of the rows | 200k | 2.91 s | 1.47 s | 0.65 -> 0.46 |
| Subset, 50% of the rows, 1% twice | 200k | 3.59 s | 1.05 s | 0.61 -> 0.43 |
| Subset, 50% of the rows, shuffled | 200k | 5.71 s | 2.01 s | 0.52 -> 0.44 |
| Subset, 50% of the columns | 200k | 6.40 s | 1.12 s | 0.67 -> 0.42 |
| Subset, 50% of the rows, with an unsaved column | 200k | 4.84 s | 1.03 s | 0.57 -> 0.43 |
| Save one `obs` column (clone) | 200k | 3.23 s | 0.14 s | 0.56 -> 0.36 |
| The same as a complete file (no clones) | 200k | 3.10 s | 1.23 s | 0.55 -> 0.38 |
| `checkpoint_backed(compact=True)` | 200k | 6.25 s | 1.22 s | 0.68 -> 0.38 |
| `normalize_anndata` | 200k | 2.00 s | 1.73 s | 0.46 -> 0.42 |
| `normalize_anndata(layer_added=...)` | 200k | 5.53 s | 2.03 s | 8.8 -> 4.6 (the layer in memory) |
| `compute_filter_masks`, 5 to 7 iterations | 200k | 15.15 s | 2.1 s | 0.80 -> 0.6 |
| `compute_filter_masks` | 50k | 5.05 s | 0.7 s | 0.73 -> 0.5 |
| `compute_filter_masks` | `test_adata`, CSC, 6,790 cells | 3.69 s | 0.14 s | 0.64 -> 0.47 |
| Subset, 50% of the rows | 13 GB, of it 3.7 GB `obsm`, `obsp` | 3.65 s | 2.29 s | 6.0 -> 6.6 |
| Save one `obs` column (clone) | 13 GB | 8.85 s | 0.72 s | 8.0 -> 4.4 |
| The same as a complete file | 13 GB | 8.32 s | 3.41 s | 8.0 -> 4.4 |

The memory of the 13 GB file is mostly its own content, which AnnData loads when the file is opened. Its subset keeps the old and the new arrays for a moment, 0.6 GB more
than before.

**Transfers of `X` alone** (200k cells, best of 3): rows 1.48 -> 0.83 s, 1% duplicates 3.17 -> 0.83, shuffled 5.36 -> 1.78, columns 6.05 -> 0.92, 99.9% of the rows 2.53 -> 1.35,
copy 2.63 -> 1.03. gzip (8k cells): rows 0.93 -> 0.92, shuffled 1.46 -> 1.12, columns 1.13 -> 0.95, copy 1.65 -> 0.01. The buffers stay within the budget of 128 MB.

**Acceptance.** Every target of the spec is met except one: the work besides `X` in the 50% subset of the 13 GB file takes 1.1 s (target 0.9, before 1.3). Of that, 0.56 s select
values in memory, mostly SciPy's selection of columns in the cell graph of 163M entries (0.39 s, one thread), and 0.4 s write 1.8 GB. It loads nothing twice. Not pursued: threads would
save about 0.2 s.

### Stored output

`tests/backed/reference_rewrites.py`, base against P9, on 11 small files (CSR, CSC, dense; float32, float64, int32, int64; 32 and 64-bit indices; gzip, chunked, duplicate
indices) and `scale_subset_25k`:

- **Native transfers:** 1,404 hashes (15 selectors and 2 copies per file) are unchanged in values and layout, for 1, 2 and all threads and three batch budgets.
- **Whole objects** (subset to a file and in place, views, checkpoint, normalization, decompression): all values of `X`, `raw` and every other element are unchanged, except normalized layers of layers (rounding, below). The layout differs
  where intended: compression of `obs`, `obsm`, `obsp` and `uns` is kept, small arrays are contiguous, unlimited dimensions of copied datasets stay.
- **Written into a clone**, elements that did not change keep their stored form. `X` with 64-bit indices then keeps them, where a complete file narrows them.
- **Python engine:** dense output has the requested dtype (float64 values were written into a float32 dataset), and normalized CSC stays CSC. Seven dense selectors that raised now work.

### Checks

| Check | Result |
|---|---|
| Python, default engine | 2,742 passed, 5 skipped (base: 2,111) |
| `tests/backed` and `tests/test_subset_anndata.py`, native / python engine | 1,822 passed, 4 skipped, 0 xfailed on each |
| anndata 0.12.10 with pandas 2.3, and 0.13.5: rewrite, subset, filter and normalization tests | 835 and 837 passed; 3 and 1 skipped |
| C++ | 23/23; 17/17 without HDF5 |
| Backed operators, `reference_products.py` against the base, 1 and 8 threads | 2,112 hashes, 0 differ |
| Random sequences of 14 kinds of operations, against an in-memory twin and a fresh read of the file after each rewrite | 25,800 rewrites, 0 differences; copy, clone and mixed mode, three formats, the python engine, anndata 0.12.10 |

The `native_gap` and `python_engine_gap` marks are gone: no expected failure is left in the backed suites.

### Independent review

A review by an agent that had not seen the work found five defects in the new code and two wrong statements in the docs. All are fixed, each with a test in
`tests/backed/test_rewrite_keeps_edits.py`.

| Finding | Effect | Now |
|---|---|---|
| Two objects on one file (for example view and parent after an in-place subset) | A rewrite through the outdated one stored `X` rows with the annotations of other cells, or left out elements | `RuntimeError` before anything is read or written |
| Data frame in `obsm` with old cell names after `adata.obs.index = ...`, anndata 0.13 | The file could not be opened afterwards | `ValueError`; the file is unchanged |
| A view that selects everything, in place | `KeyError` after the rewrite | Works |
| Key with `/` in `obsm` and the like, anndata 0.12 | The file could not be opened afterwards | `ValueError`; the file is unchanged |
| Column names with `/`, anndata 0.13 | Normalization and decompression raised | Kept |
| `normalize_anndata(layer=...)` that failed while writing (older than P9) | A second call normalized twice | The layer is put back |

It also raised an error at about 2,400 points and sent Ctrl-C at 70 more, and simulated a full disk 432 times: the file was always the complete old or the complete new one.

### Linux check

[linux_mkl/P9_LINUX_RESULTS.md](linux_mkl/P9_LINUX_RESULTS.md): Xeon 8581C, 48 threads, ext4 on a network disk (1.3 GB/s). No defect in P9.

- **Tests** pass with GCC 13, Clang 18 and conda-forge (GCC 16, one HDF5 library) on all engines, and on XFS, where the `FICLONE` path ran for the first time. `actionet-r`: 94 of 94. One C++ test, `jsd_distance`, misses a
  rounding bound with GCC 16, also before P9.
- **Stored output** is unchanged; on the atlas too (99.9% of the rows, 5.4e9 nonzeros, 0 differences).
- **Seconds, warm cache,** before -> after:

  | Operation | 200k cells, 6.2 GB | Atlas, 1.48M cells, 88 GB |
  |---|---:|---:|
  | Subset, 50% of the rows | 6.4 -> 3.0 | 115 -> 53 |
  | Subset, 99.9% of the rows | 11.6 -> 6.3 | 246 -> 108 |
  | Subset, 50% of the columns | 19.6 -> 3.8 | 307 -> 71 |
  | Subset, 50% of the rows, with an unsaved column | 37.6 -> 3.5 | - -> 52 |
  | Save one `obs` column (no clones) | 12.8 -> 6.1 | 285 -> 143 |
  | `compute_filter_masks` | 36.6 -> 10.9 | - -> 98 |

- **Cold files** (older than P9, solved after the check; user decision). HDF5 waits for one small read after the other and got 0.1-0.3 GB/s from files that are not in the page cache. On Linux the native readers
  now ask the disk for the next batch or block before HDF5 reads it (`ReadHints`). Files that were just written are cold too, because the writers drop them from the cache. Stored values, products and warm times are
  unchanged. Seconds, cold cache, without -> with it:

  | Operation | 200k cells | Atlas |
  |---|---:|---:|
  | Subset, 50% of the rows | 41 -> 7.1 | 438 -> 97 |
  | The same, shuffled | 133 -> 10.7 | - -> 114 |
  | Subset, 50% of the columns | 26 -> 8.7 | not run |
  | `compute_filter_masks` | 33 -> 17 | 357 -> 167 |
  | `normalize_anndata(layer_added=...)`, warm input, cold new layer | 22.5 -> 15.9 | 413 -> 352 |

- **Fewer rules for HDF5 versions** (user decision; the minimum stays 1.10.7, not 1.12.0). Three of six are gone from the library: one was always true, two chose between two forms of a call. Its replacement
  works in every version. With HDF5 1.10 it is also faster: opening a dense matrix of 200,000 chunks for a compute operator takes 13 instead of 29 ms.
- **Uncompressed files stay streamed in the filter** (user decision). In memory it takes 3.6 instead of 10.8 s here, but 6.5 instead of 0.5 GB. On the Mac it saved 0-13%.

### macOS after the Linux check

2026-12-31, `908e1be` / `38b9d99` against the P9 build before these changes (`296f4c3` / `150e4ab`), on the machine of this section (M4 Pro, Apple Clang 21, HDF5 2.3.1 and h5py's 2.0.0). No defect. Read-ahead does
nothing on macOS; the function that finds the type of a matrix does run there.

| Check | Result |
|---|---|
| Compiler warnings (extension, C++ tests) | 0; the linker notes that Homebrew's libraries target a newer macOS |
| Python, default engine | 2,776 passed, 6 skipped, 0 xfailed |
| `tests/backed` and `tests/test_subset_anndata.py`, native / python engine | 1,856 passed, 5 skipped, 0 xfailed on each |
| The same tests, default engine, anndata 0.12.10 with pandas 2.3.3 / 0.13.5 with pandas 3.1.2 | 1,854 passed, 7 skipped / 1,856 passed, 5 skipped |
| 30 s HDF5 stress test | passed |
| C++ | 24/24; 17/17 without HDF5. `read_hints` only reports that it does not run on this platform |
| `reference_rewrites.py`, small files and `scale_subset_25k`; native part with 1, 2 and all threads and three budgets | 17,992 hashes, 0 differ in values or layout |
| `reference_products.py`, 1 and 8 threads | 2,112 hashes, 0 differ |
| Profiler, 200k cells, all 16 warm cases, 2 runs per build | Times within noise, the same peak memory, 0 calls of `ad.read_h5ad` in the measured operations |
| Profiler, 13 GB file, best of 2, before / after | 50% of the rows 2.81 / 2.34 s; save of one `obs` column 0.72 / 0.70 s with a clone, 3.43 / 3.35 s as a complete file |

- The suites ran side by side with 3 to 5 OpenMP threads each.
- **Filter:** at 200k cells one pass takes 0.53 s, so the time depends on the thresholds: 4 passes 2.1 s, the profiler's 6 passes 3.2-3.4 s, 10 passes 5.4 s, in both builds and with the same masks. The 2.1 s under
  "Times" is for looser thresholds than the profiler's. At 50k cells: 0.44-0.89 s.
- **Not run:** a cold page cache.

### Findings on the way

- **Missing strings.** A persist of an object with a missing value in a string column raised `TypeError`. Such columns are now stored as nullable strings.
- **Engines differed in the last digit** (P0.1). The native engine stores the correctly rounded double result. The Python engine, and normalization of a layer in memory, computed in float32 and
  rounded several times: 6.4% of the values of a count matrix differed by one unit in the last place. They now compute in double too (user decision, T3), and all three store the same bits.
- **The filter keeps only compressed matrices in memory**, unlike the plan (`resident="auto"` for all). A gzip file takes 0.9 instead of 3.5 s. For the uncompressed 200k file it saved 0-13% and took
  6.6 instead of 0.6 GB.
- **A persist into a clone** adds about 7 MB to the 50k file and 20 MB to the 200k file (`obs`, `var` and `uns` are written again). The 10% limit bounds it.

Decisions: `context/DECISIONS.md`, "A rewrite stores the object as it is in memory" and "Native H5AD backed-I/O boundary" and "HDF5 version floor and file-locking policy"; `src/libactionet/context/DECISIONS.md`, "Transfers of H5AD
matrices" and "Readers tell the disk what they will read next".

Changelog:

- **Fixed:** `normalize_anndata`, `decompress_backed_storage`, and subsets after unsaved results no longer discard direct edits of a backed object. Keys and columns deleted from the object are deleted from its file.
- Backed subsets, filters and saves are faster; see "Times". On Linux, backed files that are not in the page cache are read 2 to 12 times as fast.
- `normalize_anndata` raises on a backed object opened read-only. It used to replace the file.
- Normalized layers of backed objects change in the last digit of about 6% of their float32 values.
- `set_auto_persist` is no longer stored in `adata.uns` or the file.
- New environment variables: `ACTIONET_SCRATCH_DIR`, `ACTIONET_H5AD_DEEP_VALIDATE`.
- Removed: `MatrixSource.set_rows` and `MatrixSource.apply_rowwise`, which wrote into the open file.

### Audit after P9 (2026-12-31)

An audit of P9 (`2f8fd9d` / `38b9d99`) with attention to HDF5 operations and to AnnData up to 0.14.0, and the fixes the user asked for. The user decided
to support anndata 0.14 (`context/DECISIONS.md`, "Supported AnnData versions"). macOS, M4 Pro, HDF5 2.3.1 and h5py's 2.0.0. All rows are Verified by a
test that fails without the fix, unless marked.

| Finding | Fix | Evidence |
|---|---|---|
| **anndata 0.14.0 could not be installed** (`anndata<0.14`). It worked otherwise: 2,780 tests passed, and every hash of `X`, `raw/X` and the layers equalled 0.13.4. 3 tests failed: `test_h5ad_validate.py` chose the path of the index by a string comparison of versions, and 0.14 stores the index as a plain string array again | `anndata>=0.12.10,<0.15`. The test reads the layout from the file. CI: the newest release on Python 3.14, the newest 0.13 on 3.12, and 0.12.10 with pandas 2 on 3.12 | The suites below |
| **A shuffle filter in `uns` stopped every save.** A value that replaces a stored one got its filters, `shuffle` included. AnnData drops `compression` for scalars but not `shuffle`, so a string (also inside a dict) raised `TypeError` in `checkpoint_backed` and in every `persist_updates`. New in P9 | `shuffle` only for arrays, sparse matrices and data frames | `test_rewrite_keeps_edits.py`, copy and clone; 0.13.4 and 0.14.0 |
| **Handles after a locked file.** After `BackedFileLockError` the handle is closed and opened again, but values of `layers` and the others that were handles into the file still pointed at the closed one | Closing notes them; opening again gives them new handles at their paths. After a rewrite they get them at their keys. Handles into other files stay as they are (before, a rewrite turned them into handles into the new file). A rewrite reads a handle into the file at another path by that path, as it reads `X`, so a lock during the rewrite cannot leave it stale; such a matrix is now copied natively | `test_handles_into_the_file_work_after_a_lock`, `test_a_lock_during_a_rewrite`, `test_a_handle_to_another_path_survives_a_lock` |
| **Outputs could not be appended to** (older than P9). Native writers made fixed-size datasets; AnnData writes `maxshape=(None,)` and appends with `sparse_dataset(...).append` | Native and Python engine: an output is unlimited where its source is. A subset whose number of values is known only at the end has unlimited `data` and `indices` in any case | `test_extendable_outputs.py` (88 cases, all engines); `check_extendable` |
| **One HDF5 guard for 32 MB of chunks** in the raw copy, against the rule of the guarded sections; with 8 KB chunks about 8,000 calls, during which h5py and Ctrl-C wait | At most 64 chunks per section, no allocation inside; the rule text says so in all four places | `check_copy_sections`; copy times unchanged (median of 7, 32M values: 8 KB chunks 0.264 / 0.262 s, 64 KB 0.071 / 0.071 s, gzip 0.180 / 0.180 s) |
| **The size that `H5Dread_chunk2` returns was not checked** (HDF5 2.x) | Checked | From the code |
| **Unsigned indices were clamped without an error** where the width stayed (uint32 to int32), in copies, subsets and transforms | Every converted index is checked | `check_unsigned_indices`, `check_bad_index` |
| **Scale-offset with a fill value** was copied as stored and decoded with the fill value of the copy: 108 of 515 values wrong | Scale-offset data is converted | `check_scale_offset` |
| **`MatrixReadAhead` was destroyed with the GIL held**, while it joined its thread and closed HDF5 handles | `close()`, bound without the GIL, called by `matrix_read_ahead` | `check_read_ahead_close`; `test_read_hints.cpp` (Linux only) |
| **Python-engine normalization dropped shuffle**, unlike the native engine | Shuffle and Fletcher-32 are kept | `test_backed_normalization_keeps_the_filters` |
| **An in-place subset in memory** used `adata.__dict__.update`, which left `adata.raw` and `adata.file` pointing at a temporary copy (older than P9) | `init_from_inmemory`, as `apply_filter` does | `test_inplace_keeps_the_object` |
| **`copy_h5_group`** is public, and its required `chunk_size` did nothing | Optional; a `DeprecationWarning` when given. Tested now | `test_checkpoint.py` |
| **Dead code and docs** | Removed `read_indices_slice`, `indices_are_unsigned`. Corrected: file names after the split of `h5ad_matrix_io.cpp`, the sharing of `indptr` in libactionet's `TODO.md`, the documentation of `MatrixReadAhead`, the stale `native_gap` note of the CI workflow, the supported AnnData versions | - |

**Suites after the fixes** (Verified):

| Check | Result |
|---|---|
| Python, default engine, anndata 0.13.4 | 2,892 passed, 6 skipped |
| `tests/backed` and the subset tests, native / python engine | 1,979 passed, 5 skipped on each |
| The same tests, anndata 0.12.10 with pandas 2.3.3 / 0.13.5 / 0.14.0 | 1,977 passed, 7 skipped / 1,979 passed, 5 skipped / 1,979 passed, 5 skipped |
| The rest of the suite, anndata 0.14.0 | 920 passed, 1 skipped |
| 30 s HDF5 stress test | passed |
| C++ with HDF5 2.3.1 / 1.14.6 / without HDF5 | 24/24, 24/24, 17/17; no new warnings |
| `reference_rewrites.py` against the build before the fixes, default engine, small files and `scale_subset_25k`, 1, 2 and all threads, three budgets | 17,992 hashes, 0 differ in values. 787 differ in layout, all in `maxshape` alone (checked by recomputing each layout with the old `maxshape`) |
| `reference_products.py` | 3,168 cases, 0 differ |

Changelog:

- **Fixed:** saving a backed object no longer fails when an element of `uns` was stored with the shuffle filter.
- anndata 0.14 is supported.
- Sparse matrices of rewritten and subset files can be appended to where their source could (`maxshape`).
- Unsigned indices that do not fit the output are an error.
- `copy_h5_group(chunk_size=...)` is deprecated.

---

## D17 - Node colors from an oriented SVD (2026-12-31, macOS)

- Parent and libactionet: `core-cleanup/d17-color-orientation`, from `2c7c20d` / `ccd4325`. Not merged into `dev-core-cleanup` yet.
- Machine: macOS arm64 (M4 Pro), Apple Clang, Accelerate, LLVM OpenMP. Linux is not checked yet.
- Decision: `context/DECISIONS.md`, "Node colors use an oriented SVD". Taken out of PL.6 (user, 2026-12-31).

| Item | Tier | Evidence |
|---|---|---|
| `compute_node_colors` orients its three left singular vectors with `orient_columns`, alone and not with V | T3: every item of the `colors` golden changed. `colors_layout` by up to 1.0 (all 1,200 rows), `colors_fixed` by up to 0.69 (1,108 of 1,200 rows) | `capture_goldens.py --classify` against the committed goldens |
| `orient_columns` is shared with the correction basis of `orthogonalization.cpp` (its private copy is gone) | T0 | `batch_correction` at a forced T0 |
| Every other step of both synthetic datasets, `layout` included | T0; `reduce_kernel_backed` T1, as before this change (its golden predates PI; P8, slice D2) | `--classify` of a full capture fed from the goldens; `ACTIONET_GOLDEN_TIER=T0` for `layout`, `colors` and `batch_correction` |

- **Margins:** a column is negated when its negative entries carry more of its squared norm, which is 1. The smallest difference
  between the two parts is 0.056 for `colors_layout` and 0.0038 for `colors_fixed` (isotropic input, singular values 34.7, 34.4 and
  33.6), far above rounding, so rounding on another platform cannot change the orientation.
- **Invariance** (`tests/test_node_colors.py`, 24 tests): sign flips of the coordinates (the global negation included), permutations
  of their columns, random rotations and reflections, and reorderings of the cells keep each node's color within 1e-9 (about 5e-15
  measured). With the build before the change, the sign flips already kept the colors on this machine, but 13 of 20 random
  rotations, 4 of 5 column permutations and 18 of 20 reorderings of a test cloud changed them by up to 1; the rotation and
  reordering tests fail on that build.
- **Golden:** `colors.npz` of `synthetic_small` recaptured with `capture_goldens.py --dataset synthetic_small --steps colors
  --feed-from tests/core_cleanup/goldens` (byte-identical to a second capture). `layout.npz` and the other goldens are unchanged.
  The portable tier of `colors` is T2 (`atol 1e-6`) in `tolerances.yaml` and in `harness.DEFAULT_TOLERANCES`; it was `report`.
- **Suites:** Python 2,895 passed, 6 skipped (`-m "not benchmark"`, without `tests/core_cleanup`); `tests/core_cleanup` 21 passed;
  ctest 24/24 (`test_decomp_utils` 184 checks, 4 of them new).

Changelog:

- Node colors (`compute_node_colors`, and the colors of `run_actionet`) no longer depend on the signs LAPACK returns: they are the
  same on every platform, and each node keeps its color when the layout is reflected or rotated or the cells are reordered. Colors
  computed before can differ. R's colors change in the same way once `actionet-r` moves its pin.

## PL - A second layout engine beside uwot (Stage 1, 2026-12-31 to 2027-01-01, macOS)

- Branch `feature/umap-layout` in both repos; the engine was written in a clean-room clone on `feature/umap-layout-impl`.
  Plan: [PL_umap_layout.md](PL_umap_layout.md); spec: [PL_umap_layout_spec.md](PL_umap_layout_spec.md) (revision 4); decision:
  `context/DECISIONS.md`, "UMAP layout implemented in libactionet" (D24; until Stage 3 a draft, "A second layout engine beside uwot"). Merged into `dev-core-cleanup` after Stage 1 (user,
  2027-01-01), because other branches build on it; uwot stays the default, and Stage 3 removes it.
- Machine: macOS arm64 (M4 Pro, 14 CPUs, 48 GB), Apple Clang, Accelerate, LLVM OpenMP. Linux: "Linux check" below (2027-01-01).
- Evidence: `tests/benchmark_results/core_cleanup/PL_reference/` (uwot, PL.1), `PL_gate/` (PL.5, with its addendum) and
  `PL6_final/` (the final engine). Datasets: `small_full` (6,790 cells), `scale_subset_25k`, `scale_subset_200k`; seeds 0-2; the
  run_actionet recipe (2D, then 3D from the 2D result, 100 and 50 epochs) unless marked.

| Item | Result | Tier |
|---|---|---|
| uwot path (`engine="uwot"`, the default) | `layout` and `colors` goldens recaptured bitwise equal after every merge; uwot's timing runs reproduce the PL.1 reference bytes. `layout_network` adds a parameter record, `uns[f"{key_added}_params"]` | T0 |
| Build option `LIBACTIONET_WITH_UWOT=OFF` | Builds without any uwot file; C++ 25 of 25, the Python suite passes with the uwot tests skipped | - |
| Quality of the new engine (final) | 18 of 18 rows within the margin of uwot (neighborhood preservation, label purity, trustworthiness; 3 datasets, 2D and 3D): -0.0010 to +0.0025, smallest slack +0.0090 | T3 (new output, same quality) |
| Determinism | Batch layouts bitwise equal at 1, 4 and 14 threads, every dataset, seed and dimension; the C++ tests also check 1, 2, 4 and 8 threads | T0 across thread counts |
| Speed (interleaved, new / uwot) | 25k: 0.84 (1 thread), 0.62 (4), 0.52 (14); 200k: 0.82 (1, not interleaved), 0.68 (4), 0.64 (14), 2D | - |
| Memory, 200k 2D layout call | 1.81 GB against 11.7 GB | - |
| `run_actionet` with the new engine: 200 epochs | 200k 2D label purity 0.998 and trustworthiness 0.970, against 0.960 and 0.949 at 100 epochs (either engine); about twice the time of 100 | T3 (new default, new engine only) |
| New goldens `layout_actionet`, `colors_actionet` (`synthetic_small`) | Captured twice byte-identically; layout values gated (T0 on this machine; across platforms `report`, colors `T2`, set by the Linux check) | T0 |

- **Gate (PL.5, the engine before PL.6):** 18 of 18 rows, smallest slack +0.0094; 0.55-0.86x uwot's time; step sizes observed with a
  replay of the engine's epoch loop (`PL_gate/step_size_observer.cpp`). Variants: attraction factor 1 passes with less slack
  (+0.0064); batch SGD fails every row at the default step and trails Adam at every step tried, in uwot too (25k 2D label purity
  0.557 and 0.556; 0.971 and 0.972 at a step of 0.01) and is no faster; the exact power is as fast as the approximation; in-place
  mode is at least as good as uwot's in-place mode and 1.2-1.4x slower at 14 threads; `largevis` matches uwot and is 2.8x faster.
  Visual review: side-by-side figures (`PL_gate/figures/`), signed off for internal use by the maintainer (2027-01-01).
- **PL.6 changes** (the maintainer's decisions after the gate): attraction factor fixed at 2; no batch SGD in the new engine
  (`opt_method="sgd"` with `batch=True` raises `ValueError`, before any computation); `approx_pow` has no effect on it; in-place
  mode an opt-in; `run_actionet` runs 200 epochs with the new engine (uwot keeps 100); `run_actionet` checks its layout arguments
  before step 1, and its 3D layout gets at least one epoch. Layouts with `approx_pow=False` are bitwise unchanged by the removals
  (108 layouts, 216 runs, checked by the implementer); the default `approx_pow=True` layouts of `umap` change slightly (the rows
  above moved by at most 0.0004).
- **Provenance:** spec by a clean author, reviewed against uwot and signed off (spec §18); engine by a clean implementer in a
  sparse clone without the uwot files (sources listed in the plan's Results); clean code review; independence scan
  (`PL_independence_scan.md`, not in the clean room): no shared run of 50 tokens or more across 297 file pairs, pooled 5-gram
  Jaccard at the level of unrelated ACTIONet code, no uwot-specific identifier. Revision 4 only removes engine content.
- **Default keys** (on `dev-core-cleanup`, 2027-01-01): `layout_network` writes `f"{method}_{n_components}d_{network_key}"` and
  `compute_node_colors` `"colors_actionet"` by default, the keys of `run_actionet` and the plots (T0 for the goldens).
- **Suites** (feature tip, full build): Python 3,276 passed and 8 skipped, with uwot and with `ACTIONET_LAYOUT_ENGINE=actionet` as
  the default; `tests/core_cleanup` 26 passed; ctest 25 of 25.

### Linux check

[linux_mkl/PL_LINUX_RESULTS.md](linux_mkl/PL_LINUX_RESULTS.md) (2027-01-01, `4ba48b8` / `d05e2d4`): Xeon 8581C, 48 threads. Evidence:
`tests/benchmark_results/core_cleanup/PL_linux/`. Correct and deterministic everywhere; two expectations not met. User, 2027-01-01: the atlas
memory is accepted; a clean-room agent gives the engine a faster power.

- **Builds:** GCC 13 with OpenBLAS, Clang 18, GCC 13 with MKL and Intel OpenMP, conda-forge GCC 16 with one HDF5, and GCC without uwot. 0 warnings,
  also under `-Wall -Wextra -Wpedantic` in the new files. Python 3,283 passed in both engine modes (conda-forge 3,271; without uwot 3,257 with the
  `requires_uwot` tests skipped), ctest 25 of 25 (conda-forge 24: `jsd_distance` with GCC 16, as in P9).
- **Determinism:** both engines bitwise equal at 1, 4, 16 and 48 threads on every dataset, and at 16 and 48 on the atlas. The five portable builds
  give the same layout bytes.
- **Quality:** 18 of 18 rows (smallest slack +0.0099) and 6 of 6 on the atlas (+0.0084).
- **Atlas** (1.48M cells, 1.1 billion edges): 17.7 GB against uwot's 79.7 GB, above the target of about 13 GB. The cost per edge equals that at 200k
  (16 bytes); the `k*nn` graph is denser than the target assumed. 0.73-0.93x uwot's time. **200 epochs are enough:** 400 improve every metric by less
  than 0.005.
- **Speed, interleaved:** 0.61-0.93x uwot at 16 and 48 threads, but **1.05-1.23x at one thread**. The exact power: uwot's approximation saves 28% with
  glibc and nothing on macOS; against uwot with the exact power the new engine takes 0.88x.
- **Faster power (after the check; user decision, clean room, spec revision 5, libactionet `05ce89c`):** `s^(b-1)` from tables set up once per call,
  within one ulp. New / uwot, interleaved: **0.81-0.90x at one thread**, 0.49-0.72x at 16 and 48; atlas 2D at 48 threads 454 s (uwot 671 s). Quality
  18 of 18 (every mean within 0.0010 of before), bitwise across thread counts; ctest and the suites pass. `layout_actionet` and `colors_actionet`
  recaptured (Linux).
- **Across platforms:** against the macOS goldens the new layout is T3 (Procrustes 0.097 in 2D); a build with FMA moves it to 0.0066. The portable
  tier of `layout_actionet` is now `report` (values reported, shape and finiteness fail), `colors_actionet` `T2` (measured T1). End to end on
  `small_full`, both engines differ from macOS like two seeds, with the same metrics.
- **The benchmark's atlas recipe does not fit 188 GB** (in-memory normalization), and `deterministic=True` networks take hours at this size. The
  cache was built backed with the lazy transform and with `deterministic=False`, and is shared by both engines.

Changelog (for when the branch merges):

- `layout_network(engine=...)` and `run_actionet(layout_engine=...)` select the layout engine; `build_info()["layout_engines"]`
  lists them. `layout_network` records its parameters in `uns[f"{key_added}_params"]`.
- `run_actionet(layout_epochs=None)`, the new default, runs 100 epochs with uwot (as before) and 200 with the new engine; its 3D
  layout gets at least one epoch, and its layout arguments are checked before the first step.

## PL Stage 3 - uwot removed, one layout engine (2027-01-01, macOS)

- Branch `core-cleanup/pl7-uwot-removal` in both repos, from `dev-core-cleanup`. Plan: [PL_umap_layout.md](PL_umap_layout.md), "Stage 3";
  decision: `context/DECISIONS.md`, "UMAP layout implemented in libactionet" (D24, final). Field tests closed by the maintainer's sign-off
  ([PL_FIELD_TESTS.md](PL_FIELD_TESTS.md)). `actionet-r` adopts separately (`r-adoption`).
- Machine: macOS arm64 (M4 Pro, 14 CPUs, 48 GB), Apple Clang, Accelerate, LLVM OpenMP.
- **Removed:** uwot and pcg (`include/extern/uwot`, `include/extern/pcg`), the uwot glue, `layoutNetwork`, `optimize_layout_uwot`,
  `find_ab`, `LIBACTIONET_WITH_UWOT`, `_core.layout_network`, `_layout_actionet.py`, `ACTIONET_LAYOUT_ENGINE`,
  `build_info()["layout_engines"]`, the record's `engine` key, and the `layout_network` keywords `engine`, `approx_pow`, `pcg_rand`,
  `rng_type`, `grain_size`, `ai`, `aj` (now `TypeError`) and the methods `leopold`, `leopold2` (`ValueError`); `run_actionet(layout_engine=)`
  (`TypeError`). No deprecation period and no `layoutNetwork` forwarder (user, 2027-01-01). In-place mode (`batch=False`) is unchanged.

| Item | Result | Tier |
|---|---|---|
| New engine across the removal | 80 arrays (`layout_network`: methods, dimensions, batch and in-place, seeds, thread counts; `run_actionet` with `layout_engine="actionet"` before) compared with the baseline on the branch point (1 and 4 threads): 0 differ | T0 |
| Default path (`layout_network`, `run_actionet`, `compute_node_colors`) | Was uwot, now the new engine; `run_actionet` runs 200 epochs (3D 100), and a 2-column init gets the D9 third column | T3 (changed layouts and colors, same quality) |
| Goldens `layout`, `colors` (`synthetic_small`) | Now the former `layout_actionet` / `colors_actionet` (Linux); `colors_fixed` kept from the old `colors`. macOS against them: layout Procrustes 0.081 (2D) and 0.011 (3D), reported (portable `report`); colors within their tier | report / T2 |
| Quality against the uwot reference (`PL_reference`, data only) | 12 of 12 rows (`small_full`, `scale_subset_25k`; 2D and 3D; seeds 0-2; 1, 4, 14 threads), -0.0008 to +0.0022, smallest slack +0.0092; metrics bitwise equal across thread counts | T3 (same quality) |
| Wall time, quality runs (not interleaved, new / uwot reference) | `small_full` 0.27-0.54; 25k 0.19-0.54; memory of the 25k 2D call 108 MB against 697 MB | - |
| macOS re-check of the faster power (open since the Linux check) | 25k 2D, 100 epochs, 1 thread, 3 alternating rounds: new engine 8.24-8.27 s, uwot with `approx_pow` 14.37-14.41 s (0.57x), uwot exact 19.22-19.25 s. `bench_umap_power`: PowerTable 0.68-0.70 ns against `std::pow` 2.30-2.32 ns (chained 8.0-8.6 against 16.4-16.6 ns), set up in 2.5 us; against `pow` in double PowerTable 0 ulp, `std::pow(float)` at most 1 ulp | - |
| Packaging | PEP 639 `license = "MIT"` and `license-files` (scikit-build-core >= 0.11.0); the wheel's `.dist-info/licenses/` holds the 9 files (Metadata-Version 2.4, License-Expression MIT); the sdist holds them and no uwot or pcg file. `THIRD_PARTY_NOTICES.md` in both repos, checked against `vendored.toml` by `tests/test_third_party_notices.py` | - |

- **Suites:** Python 3,257 passed, 6 skipped, 1 xfailed (the macOS `layout` golden, report only); `tests/core_cleanup` 23 passed, 1 xfailed;
  ctest 25 of 25; `vendor.py check` clean; `mkdocs build --strict` passes.
- **Sweep:** no tracked file under `include/extern/uwot` or `include/extern/pcg`. Remaining mentions of uwot are records: the golden manifest's
  environment record, the benchmark's reading of `PL_reference`, the notices test, and `_EXCLUDE/extra/stats_misc_ext.h` (not built).
- **Golden harness:** the `*_actionet` steps are folded into `layout` and `colors`; `LAYOUT_EPOCHS = 200`; `layout_engine` left the fingerprint,
  so exact mode on the golden machine needs a recapture there (the fingerprint includes the core's git sha anyway).

Changelog (for when the branch merges): see `context/MAINTAINER_NOTES.md` (uwot removed with changed layouts and colors; the removed keywords
raise `TypeError`; no `engine`, `layout_engine` or `layout_engines`; 200 and 100 epochs and D9 for 2-column inits; no "Optimization finished").
