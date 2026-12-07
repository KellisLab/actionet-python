# Core cleanup P2 build perf: library-LTO gate and P2 against P1 (scale_25k, macOS)

Run 2026-12-07 on the P2 branch `core-cleanup/p2-build-abi` (parent `680db2b`, libactionet `4e515db`), against
the P1 baseline `dev-core-cleanup` (parent `0226ea9`, libactionet `c84fde3`).

**Result.** Library LTO is neutral on every gate step (all medians within 1.3%, no step faster or slower by
the rule), so the default stays LTO on `_core` only (`ACTIONET_ENABLE_LIBRARY_LTO=OFF`); no build file was
changed. P2 is within 3% of P1 on every measured step, with no regression by the 5% rule; the only consistent
difference is +20 ms (2%) on the first backed operation of a process, from the one-time HDF5 runtime check
(P2.8). This is the macOS half of the P2.5 gate; it is provisional for Linux until the Linux check runs.

## Machine and builds

- Apple M4 Pro, 14 cores, 51.5 GB, macOS 27.2.1 (`macOS-27.2.1-arm64-arm-64bit-Mach-O`), on AC power.
- Python 3.14.5 (python.org framework build); numpy 2.5.4, scipy 1.18.1, anndata 0.13.4, h5py 3.16.0,
  pandas 3.1.0, igraph 1.0.0, psutil 7.2.2, threadpoolctl 3.8.0, identical in all three environments.
- Toolchain for all three builds: AppleClang 21.0.0.21000401, Release, `-O3 -DNDEBUG`, CMake 4.5.1,
  scikit-build-core 1.1.2, pybind11 3.1.0, Accelerate (`BLA_VENDOR=All`), Homebrew libomp 23.1.7
  (`omp_get_max_threads()` = 14 outside the agent sandbox), Homebrew HDF5 2.3.0, Armadillo 15.2.3.
  All builds and benchmarks ran outside the agent sandbox.

| Build | Install | LTO | OpenMP in binding TUs | `ARMA_OPENMP_THREADS` | Library visibility |
|---|---|---|---|---|---|
| P2-default | `.venv` editable (`pip install -e ".[dev]"`, rebuilt at HEAD) | `_core` thin (`-flto=thin`); library off | yes | 256 | hidden |
| P2-libLTO | wheel, `-Ccmake.define.ACTIONET_ENABLE_LIBRARY_LTO=ON`, scratch venv | `_core` and library thin | yes | 256 | hidden |
| P1 | wheel from `git archive` of `0226ea9` + `c84fde3`, scratch venv | `_core` full (`-flto=thin ... -flto`, last flag wins); library off | no | 12 (14 cores - 2) | default |

- `actionet.build_info()["compiler"]`: P2-default `lto_core=True, lto_library=False`; P2-libLTO
  `lto_core=True, lto_library=True`. P1 has no `build_info()`; its `_core.__file__` was checked to load from
  its own venv, and libomp reports 14 threads there (threadpoolctl).
- The scratch venvs were created from the same base interpreter as `.venv`, with the runtime dependencies
  pinned to `.venv`'s versions. Each build ran the same P2 harness files (`tests/core_cleanup`, unchanged
  between P1 and P2) with its own interpreter, and read the same prerequisite cache
  (`data/_p0_scratch/perf_cache/scale_25k`, built 2026-11-30 at P0; 25000 cells x 31728 genes, nnz 65.0M).
- The `-Wodr` check of P2.1 does not apply here: ld64 does not report ODR violations. The libLTO link printed
  only the usual "built for newer macOS" linker warnings, as do the other builds.

## Method

- `perf_baseline.py --datasets scale_25k --steps reduce_kernel,reduce_kernel_backed,run_action,build_network,batch_correction,imputation,diffusion --threads 4,14 --trials 1`,
  once per build per round. One child process per variant (chained `reduce_kernel_backed`: one child for
  normalize plus Halko). Variants are the harness defaults; `reduce_kernel` normalize and `build_network`
  knn k=30 come along with the requested steps. `layout` and the end-to-end cases were skipped.
- Six rounds. The build order rotates between rounds (default/libLTO/P1, libLTO/P1/default,
  P1/default/libLTO, then default/P1/libLTO, libLTO/default/P1, P1/libLTO/default), so slow drift affects
  every build equally.
- **Primary analysis: rounds 3-6** (4 trials per cell). Rounds 1-2 ran while the closed-lid machine was in a
  macOS maintenance DarkWake: `logd` near 100% CPU, `duetexpertd`, `mobileassetd` and XProtect scans, load
  average up to 35, and a 16-minute system sleep (03:41-03:58) in the middle of a child. For example, `run_action` at 14
  threads took 43-98 s in rounds 1-2 and 16.9-18.4 s in rounds 3-6, in every build. From round 3 on,
  `caffeinate -i -s` held the machine awake. The column "ratio, rounds 1-6" uses all six trials and gives the
  same verdicts. Per-round values are in `build/p2_perf/aggregate_runs.md`.
- Wall = median seconds of the measured call (min-max over the trials); dRSS = median peak RSS above the RSS
  at the start of the call (MB). Ratio = new median / old median.
- **LTO gate rule (P2.5):** libLTO is "slower" on a step if its median is more than 3% above P2-default's
  and the trial ranges don't overlap ("faster" symmetrically). Gate steps: `reduce_kernel` IRLB and Halko,
  `run_action`, `batch_correction` (vanilla, grouped), `imputation` (all four variants).
- **A/B rule:** P2 is flagged on a step if its median is more than 5% above P1's and the ranges don't overlap.

## LTO gate: P2-default against P2-libLTO (rounds 3-6)

| Step | Variant | Threads | P2-default wall s | P2-libLTO wall s | ratio | verdict | ratio, rounds 1-6 | dRSS MB default / libLTO |
|---|---|---|---|---|---|---|---|---|
| `reduce_kernel` | IRLB | 4 | 5.14 (5.11-5.18) | 5.11 (5.08-5.14) | 0.994 | same | 0.986 | 3451 / 3452 |
| `reduce_kernel` | IRLB | 14 | 4.47 (4.42-4.48) | 4.44 (4.42-4.48) | 0.995 | same | 0.990 | 3453 / 3455 |
| `reduce_kernel` | Halko | 4 | 17.63 (17.57-17.67) | 17.69 (17.65-17.73) | 1.003 | same | 1.001 | 3445 / 3449 |
| `reduce_kernel` | Halko | 14 | 17.64 (17.63-17.69) | 17.65 (17.60-17.69) | 1.000 | same | 1.000 | 3445 / 3445 |
| `run_action` | default | 4 | 37.22 (36.78-37.26) | 37.46 (36.73-37.79) | 1.006 | same | 1.014 | 517 / 511 |
| `run_action` | default | 14 | 17.89 (17.38-18.37) | 17.90 (17.89-18.39) | 1.000 | same | 1.000 | 697 / 706 |
| `batch_correction` | vanilla | 4 | 1.84 (1.82-1.87) | 1.84 (1.81-1.85) | 0.997 | same | 0.993 | 3527 / 3527 |
| `batch_correction` | vanilla | 14 | 1.83 (1.82-1.85) | 1.85 (1.84-1.86) | 1.011 | same | 1.011 | 3527 / 3527 |
| `batch_correction` | grouped | 4 | 2.64 (2.64-2.65) | 2.67 (2.65-2.70) | 1.009 | same | 1.007 | 3533 / 3531 |
| `batch_correction` | grouped | 14 | 2.65 (2.63-2.68) | 2.68 (2.65-2.74) | 1.012 | same | 1.015 | 3529 / 3531 |
| `imputation` | specificity | 4 | 1.50 (1.48-1.50) | 1.49 (1.48-1.51) | 0.997 | same | 1.002 | 3423 / 3424 |
| `imputation` | specificity | 14 | 1.29 (1.29-1.30) | 1.27 (1.27-1.28) | 0.987 | same | 0.987 | 3426 / 3426 |
| `imputation` | diffusion | 4 | 0.357 (0.349-0.363) | 0.354 (0.352-0.355) | 0.990 | same | 0.997 | 396 / 396 |
| `imputation` | diffusion | 14 | 0.279 (0.276-0.284) | 0.279 (0.275-0.281) | 0.999 | same | 1.003 | 398 / 398 |
| `imputation` | pca | 4 | 0.460 (0.454-0.464) | 0.458 (0.454-0.460) | 0.995 | same | 1.000 | 430 / 431 |
| `imputation` | pca | 14 | 0.315 (0.312-0.321) | 0.316 (0.312-0.329) | 1.005 | same | 1.012 | 432 / 432 |
| `imputation` | archetypes | 4 | 0.009 (0.009-0.009) | 0.009 (0.009-0.009) | 1.001 | same | 1.001 | 0 / 0 |
| `imputation` | archetypes | 14 | 0.009 (0.009-0.009) | 0.009 (0.009-0.009) | 0.983 | same | 0.972 | 0 / 0 |

The non-gate steps (normalize, backed reduction, `build_network`, `diffusion`) are also neutral: libLTO/default
ratios 0.984-1.023, with no verdict either way.

**Gate decision: neutral, so the default stays `_core`-only LTO (`ACTIONET_ENABLE_LIBRARY_LTO=OFF`).** No
change to `CMakeLists.txt` or `install_optimized.sh`; `--library-lto` stays opt-in. Provisional for Linux: the
2026-12-03 Linux runs saw an `install_optimized.sh` flag set including library LTO make Halko 21% and IRLB 13%
slower, but did not separate library LTO from the other flags. The Linux gate run (GCC, `gcc-ar`) can still
only confirm OFF or show a gain.

## A/B: P1 against P2-default (rounds 3-6)

| Step | Variant | Threads | P1 wall s | P2-default wall s | ratio | verdict | ratio, rounds 1-6 | dRSS MB P1 / P2 |
|---|---|---|---|---|---|---|---|---|
| `reduce_kernel` | normalize | 4 | 0.309 (0.300-0.313) | 0.312 (0.310-0.313) | 1.009 | same | 0.997 | 1300 / 1300 |
| `reduce_kernel` | normalize | 14 | 0.308 (0.306-0.311) | 0.309 (0.301-0.314) | 1.004 | same | 0.996 | 1300 / 1300 |
| `reduce_kernel` | IRLB | 4 | 5.12 (5.10-5.14) | 5.14 (5.11-5.18) | 1.004 | same | 1.006 | 3452 / 3451 |
| `reduce_kernel` | IRLB | 14 | 4.47 (4.44-4.50) | 4.47 (4.42-4.48) | 0.998 | same | 1.001 | 3453 / 3453 |
| `reduce_kernel` | Halko | 4 | 17.63 (17.16-17.68) | 17.63 (17.57-17.67) | 1.000 | same | 1.001 | 3401 / 3445 |
| `reduce_kernel` | Halko | 14 | 17.66 (17.47-17.67) | 17.64 (17.63-17.69) | 0.999 | same | 0.999 | 3447 / 3445 |
| `reduce_kernel_backed` | normalize | 4 | 1.04 (1.03-1.06) | 1.06 (1.06-1.06) | 1.022 | same | 1.024 | 1360 / 1344 |
| `reduce_kernel_backed` | normalize | 14 | 1.03 (1.02-1.04) | 1.05 (1.05-1.06) | 1.020 | same | 1.020 | 1357 / 1348 |
| `reduce_kernel_backed` | Halko (auto) | 4 | 8.67 (8.53-8.70) | 8.62 (8.60-8.63) | 0.995 | same | 0.995 | 588 / 783 |
| `reduce_kernel_backed` | Halko (auto) | 14 | 6.11 (5.95-6.33) | 6.28 (6.09-6.29) | 1.028 | same | 1.009 | 571 / 802 |
| `run_action` | default | 4 | 37.28 (36.76-37.77) | 37.22 (36.78-37.26) | 0.999 | same | 0.992 | 518 / 517 |
| `run_action` | default | 14 | 17.90 (16.91-17.93) | 17.89 (17.38-18.37) | 0.999 | same | 1.012 | 703 / 697 |
| `build_network` | k*nn | 4 | 9.58 (9.57-9.63) | 9.55 (9.52-9.60) | 0.997 | same | 0.997 | 585 / 585 |
| `build_network` | k*nn | 14 | 3.82 (3.79-3.92) | 3.72 (3.66-3.79) | 0.975 | same | 0.973 | 662 / 661 |
| `build_network` | knn k=30 | 4 | 2.95 (2.94-2.95) | 2.95 (2.93-2.98) | 1.002 | same | 1.006 | 115 / 114 |
| `build_network` | knn k=30 | 14 | 1.16 (1.16-1.18) | 1.16 (1.15-1.17) | 0.999 | same | 0.996 | 116 / 114 |
| `batch_correction` | vanilla | 4 | 1.84 (1.82-1.87) | 1.84 (1.82-1.87) | 1.000 | same | 1.004 | 3527 / 3527 |
| `batch_correction` | vanilla | 14 | 1.82 (1.81-1.90) | 1.83 (1.82-1.85) | 1.004 | same | 0.982 | 3527 / 3527 |
| `batch_correction` | grouped | 4 | 2.65 (2.63-2.69) | 2.64 (2.64-2.65) | 0.997 | same | 0.994 | 3535 / 3533 |
| `batch_correction` | grouped | 14 | 2.68 (2.65-2.72) | 2.65 (2.63-2.68) | 0.989 | same | 0.982 | 3529 / 3529 |
| `imputation` | specificity | 4 | 1.49 (1.48-1.51) | 1.50 (1.48-1.50) | 1.004 | same | 0.998 | 3424 / 3423 |
| `imputation` | specificity | 14 | 1.28 (1.28-1.30) | 1.29 (1.29-1.30) | 1.007 | same | 1.007 | 3426 / 3426 |
| `imputation` | diffusion | 4 | 0.355 (0.353-0.363) | 0.357 (0.349-0.363) | 1.006 | same | 0.995 | 397 / 396 |
| `imputation` | diffusion | 14 | 0.276 (0.273-0.289) | 0.279 (0.276-0.284) | 1.011 | same | 1.007 | 398 / 398 |
| `imputation` | pca | 4 | 0.462 (0.457-0.470) | 0.460 (0.454-0.464) | 0.997 | same | 0.995 | 430 / 430 |
| `imputation` | pca | 14 | 0.317 (0.310-0.327) | 0.315 (0.312-0.321) | 0.992 | same | 0.996 | 432 / 432 |
| `imputation` | archetypes | 4 | 0.009 (0.009-0.009) | 0.009 (0.009-0.009) | 0.989 | same | 0.989 | 0 / 0 |
| `imputation` | archetypes | 14 | 0.009 (0.009-0.010) | 0.009 (0.009-0.009) | 0.986 | same | 0.982 | 0 / 0 |
| `diffusion` | pagerank | 4 | 0.309 (0.307-0.313) | 0.309 (0.305-0.314) | 0.999 | same | 0.999 | 390 / 390 |
| `diffusion` | pagerank | 14 | 0.205 (0.205-0.211) | 0.203 (0.198-0.209) | 0.987 | same | 0.986 | 392 / 391 |

**No P2 regression.** Nothing is more than 3% slower. The P2 changes expected to move perf don't show up on
these steps:
- At 14 threads, P1's `ARMA_OPENMP_THREADS=12` cap against P2's 256: `run_action` 1.00, `build_network` k*nn
  0.975, IRLB 1.00.
- OpenMP in the binding TUs, thin instead of full LTO on `_core`, and the uncached `get_max_threads()`: within
  1% on every in-memory step.
- Backed normalize, +20 ms (about 2%; ranges don't overlap at 14 threads, below the 5% flag): this is the
  first backed call in its child, so it pays the one-time `check_hdf5_runtime()` added in P2.8. Timed
  separately: 14.7 ms on the first call, then free.
- Backed Halko dRSS: the medians differ (P1 571-588 MB, P2 783-802 MB), but the value is bimodal in every
  build, about 350 MB or about 800 MB from trial to trial (P1 at 14 threads: 784, 361, 790, 355, 786, 347;
  P2-default: 812, 817, 813, 785, 818, 791). This is run-to-run variation, not a build effect.

Extra check, `run_action --threads all` (`n_threads=0`, thread variables cleared), 2 trials each after round 6:
P1 19.43 s (19.42-19.43), P2-default 19.39 s (18.88-19.90), P2-libLTO 19.43 s (19.42-19.44). P0's official
value at `all` was 21.0 s.

**Outputs (optional check).** `capture_goldens.py --dataset synthetic` at threads=1 with the P1 wheel and the
P2-default build, then `--compare-dirs`: every `.npz` array in `synthetic_small` (9 steps) and
`synthetic_backed` (2 steps) is bitwise identical. The manifests differ only in the build fingerprint
(`core_build_info`, `fingerprint_id`), plus the P2.8 "more than one HDF5 library" warning recorded for
`reduce_kernel_backed`.

## Caveats

- The machine was a closed-lid MacBook in DarkWake (`pmset -g systemstate`: "CPU Network") throughout. Rounds
  1-2 are contaminated (see Method). In rounds 3-6 the 1-minute load average was 4.1-8.8 with the benchmark
  running (11.1 at the start of round 3, decaying from round 2). The trial spread (max/min) was within 3% in
  62 of the 84 cells longer than 50 ms, and at most 6.4% (P1 backed Halko at 14 threads; `run_action` at 14
  threads 5.7% for P2 and 6.0% for P1). Absolute times can still differ from `BASELINE.md`
  (P0) and the P1 records; only the ratios within this run are evidence.
- These are 14-thread runs with `n_threads=14` and `OMP/VECLIB_*_NUM_THREADS=14`, not P0's `all`; at `all`,
  `run_action` is about 8% slower than at an explicit 14 (19.4 s against 17.9 s) in every build.
- P2-default is an editable install and the other two are wheels. The compiled `_core` is built the same way;
  only the Python files are loaded from a different place.
- The harness records the parent repo's git SHA (P2) in every `results.json`, including the P1 runs. The build
  is identified by `environment.core_build_info` (null for P1) and the venv path.
- macOS only (Apple Clang, Accelerate, libomp). The P2.5 gate also needs the Linux run (GCC with `gcc-ar`;
  OpenBLAS/MKL); until then the library-LTO decision is provisional for Linux.

## Raw outputs (gitignored)

- `build/p2_perf/runs/r<round>_<build>/` (`results.json`, `summary.md`, per-child logs) for rounds 1-6;
  `build/p2_perf/runs_all/` for the `threads=all` check.
- `build/p2_perf/aggregate_runs_r3-6.md` (primary), `aggregate_runs.md` (all rounds, with per-round values),
  `aggregate_runs_all.md`; scripts `run_all.sh`, `run_more.sh`, `aggregate.py`, `render_tables.py`.
- `build/p2_perf/load.log` (`uptime` and power state around every invocation), build logs
  (`rebuild_venv_default.log`, `build_liblto.log`, `build_p1.log`), golden captures `goldens_p1/`,
  `goldens_p2/`.
- Wall time: builds about 1 min (wheels in parallel, about 38 s); rounds 1-3 55 min (including the 16-min
  sleep); rounds 4-6 plus the `all` check 30 min; golden check 30 s. About 1 h 35 min end to end.
