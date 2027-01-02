# PL Linux check: results (2027-01-01)

Instructions: [PL_LINUX_CHECK.md](PL_LINUX_CHECK.md). `dev-core-cleanup` at `4ba48b8` / `d05e2d4`, built from clean clones. Machine: Xeon 8581C, 24 cores / 48
threads, 188 GB. Summaries: `tests/benchmark_results/core_cleanup/PL_linux/` (README there); raw results, coordinates, logs and scripts:
`/data/actionet_pl_check/` (`results/`, `work/`).

**Outcome:** the new engine is correct and deterministic on Linux in every build, matches uwot's quality at every size including the atlas, and needs
4.5 times less memory there. Two expectations of the check are not met (Findings 1 and 2; the user's decisions are recorded there):

1. **One thread: 1.05-1.23x uwot's time** (expected: no slower in any cell). The cause is the exact power: uwot's default approximation saves 28% with
   glibc, nothing on macOS. Against uwot with the exact power the new engine is faster (0.88x). From 16 threads on it is faster than uwot (0.61-0.93x).
   **Fixed after the check** by a faster power (clean room): 0.81-0.90x at one thread, 0.49-0.72x at 16 and 48 ("Follow-up").
2. **Atlas: 17.7 GB** (target about 13 GB; uwot 79.7 GB). The cost per edge is that of 200k (16 bytes); the atlas graph is denser than the target assumed.

The portable tier of the new goldens is set (below). 200 epochs are enough for the atlas (3b).

## 1. Builds and suites

| Build | Compiler, BLAS, OpenMP | HDF5 | Warnings | C++ (ctest) | Python, default engine | `ACTIONET_LAYOUT_ENGINE=actionet` | `tests/core_cleanup` |
|---|---|---|---|---|---|---|---|
| GCC | GCC 13.3, system OpenBLAS, libgomp | 1.10.10 (h5py: 2.0.0) | 0 | 25/25 | 3283 passed, 8 skipped, 1 xfailed | the same | 25 passed, 1 xfailed |
| Clang | Clang 18.1, OpenBLAS, LLVM libomp | the same | 0 | 25/25 | the same | the same | the same |
| MKL | GCC 13.3, `mkl_rt` 2026.1, Intel libiomp5 | the same | 0 | 25/25 | the same | the same | the same |
| conda-forge | GCC 16.2, OpenBLAS, libgomp | one 2.3.1 | 0 | 24/25: `jsd_distance` | 3271 passed, 12 skipped, 1 xfailed | the same | the same |
| Without uwot (`LIBACTIONET_WITH_UWOT=OFF`), GCC | as GCC | as GCC | 0 | 25/25 | 3257 passed, 34 skipped, 1 xfailed | - | - |

- `build_info()` of each build: `PL_linux/build_info/`. All report clean SHAs, one OpenMP runtime, `layout_engines` `["uwot", "actionet"]` (`["actionet"]`
  without uwot). The MKL build finds MKL and libiomp5 through its RUNPATH, without the oneAPI environment.
- **The xfail is `layout_actionet`** (its soft tier, as expected); no other xfail. Skips: optional packages (`plotly`; `lets_plot` in conda-forge),
  opt-in tests, no reflinks on ext4, and without uwot 26 more: the `requires_uwot` tests.
- **`jsd_distance` with GCC 16** misses its rounding bound, as in the P9 check (P9 Finding 3); older than PL.
- **Warnings in the new files:** none. Beyond the builds' own flags, `umap_layout.cpp`, `umap_curve_fit.cpp`, `test_umap_layout.cpp` and
  `wp_layout_umap.cpp` compile without a diagnostic under `-Wall -Wextra -Wpedantic` with GCC 13 and Clang 18; Clang's one message is Armadillo's
  `ARMA_BLAS_UNDERSCORE` redefinition in `config.hpp`.
- **Run notes:** four `ctest` runs at once collide in one `TMPDIR` (HDF5 tests fail); one at a time they pass. The suites ran as one job per test file
  and mode on 16 slots of 3 CPUs; no failure, so nothing was re-run.

### Goldens of the new engine

`capture_goldens.py --steps layout_actionet,colors_actionet` for `synthetic_small`, one thread, classified against the macOS goldens
(`PL_linux/goldens/`). Fed from the committed goldens (as the goldens were captured, and as `test_goldens.py` runs):

| Build | `layout_actionet` 2D | 3D | `colors_actionet` |
|---|---|---|---|
| GCC, Clang, MKL, conda-forge, without uwot | T3, Procrustes 0.0974 | T3, 0.0048 | T1 (at most 2.7e-14) |
| GCC `-march=native` (AVX-512, FMA) | T3, 0.0066 | T3, 0.0114 | T1 |

- **The five portable builds are bitwise equal** to each other: GCC 13 and 16, Clang, MKL and the build without uwot give the same layout bytes.
- **The difference from macOS comes from how the float arithmetic is compiled,** not from BLAS: arm64 has FMA in its baseline, portable x86-64 builds
  have none. With `-march=native` (FMA) the 2D layout moves to 0.0066 from the macOS one and 0.097 from the portable Linux builds. The 3D layout, which
  starts from the 2D result, is 0.0114 from macOS; the engine amplifies any rounding difference, so only the size of the 2D change says much.
- Unfed (each build computes its own network), the layouts are T3 against macOS and the colors too; GCC, MKL and the build without uwot are equal.

**Portable tier** (`tests/core_cleanup/tolerances.yaml`, and the same defaults in `harness.py`): `layout_actionet` is `report`. Values are reported,
a wrong shape or a non-finite value fails; T2 (Procrustes 1e-6) cannot hold across CPU families. `T3` was considered and rejected: it never fails,
not even for NaN. `colors_actionet` is hard `T2` (measured T1). After the change, `tests/core_cleanup` passes with GCC (25 passed and the
`layout_actionet` xfail) and without uwot (24 passed, 1 skipped, the xfail); Clang, MKL and conda-forge give the same layout bytes and T1 colors.
A NaN or a wrong shape in either step fails, and so does a moved color.

## 2. Quality, speed, memory and determinism

`tests/benchmark_layout_quality.py` in the GCC build, the run_actionet recipe (100 epochs in 2D, 50 in 3D), metrics at k = 15 on 10,000 cells.
Summaries: `PL_linux/quality/summary.md`, `PL_linux/atlas/summary.md`.

| Dataset | Quality rows | Smallest slack | Bitwise across threads | Memory of the 2D call, new / uwot |
|---|---|---|---|---|
| `small_full`, `scale_subset_25k`, `scale_subset_200k`; threads 1, 4, 16, 48; seeds 0-2 | 18 of 18 | +0.0099 (small_full 2D trustworthiness) | yes, both engines, every dataset, seed and dimension | 200k: 1.81 / 8.17 GB; 25k: 0.11 / 0.49 GB |
| Atlas, 1,484,428 cells; threads 16, 48; seeds 0, 1 | 6 of 6 | +0.0084 (2D label purity) | yes, both engines | 17.7 / 79.7 GB |

- The new engine is within -0.0016 and +0.0024 of uwot in every row. Atlas, 2D: label purity 0.7039 against 0.7055, trustworthiness 0.9599 against
  0.9606, neighborhood preservation 0.0179 against 0.0177.
- **Atlas wall time** (not interleaved), new / uwot: 2D 965 / 1034 s at 16 threads and 589 / 671 s at 48; 3D 563 / 692 and 332 / 454 s.
- The wall times of step 2 at 1 and 4 threads are 0.94-1.25x uwot's, at 16 and 48 threads 0.53-1.15x (small_full, about a second, is the
  slow end); step 3 measures speed properly.
- **The atlas input cache was not built by the benchmark's recipe as written** (Finding 3). Same steps, but the normalization is lazy and the network
  is built with `deterministic=False`. Both engines read the same cache. Label column: `full_label` (59 types, every cell labeled), through
  `ACTIONET_ATLAS_LABEL_KEY`.

## 3. Interleaved timing

Seed 0, 2 repeats, the arms alternating; 12 pairs, none repeated for load. Median wall time of the `layout_network` call, new / uwot (`PL_linux/quality/summary.md`, "Interleaved timing"):

| Dataset | Dims | 1 thread | 16 threads | 48 threads |
|---|---|---|---|---|
| 25k | 2D | 40.3 / 32.8 s = **1.23** | 2.76 / 2.96 = 0.93 | 1.77 / 1.98 = 0.89 |
| 25k | 3D | 23.2 / 19.4 = **1.20** | 1.62 / 1.88 = 0.86 | 1.02 / 1.34 = 0.76 |
| 200k | 2D | 830 / 742 = **1.12** | 55.4 / 65.8 = 0.84 | 29.9 / 41.9 = 0.71 |
| 200k | 3D | 545 / 520 = **1.05** | 35.0 / 49.7 = 0.70 | 19.4 / 31.7 = 0.61 |

On macOS (`PL6_final`) the ratios were 0.52-0.84 at 1, 4 and 14 threads. See Finding 1.

## 3b. Epochs of the atlas

The new engine, 48 threads, seed 0 (`PL_linux/atlas_e200/`, `atlas_e400/`); the 100-epoch row is from step 2:

| 2D epochs (3D half) | 2D neighborhood pres. | 2D label purity | 2D trustworthiness | 3D label purity | 3D trustworthiness | 2D wall s |
|---|---|---|---|---|---|---|
| 100 | 0.0178 | 0.7042 | 0.9600 | 0.7983 | 0.9858 | 582 |
| 200 (`run_actionet`'s default) | 0.0215 | 0.7580 | 0.9781 | 0.8024 | 0.9878 | 1175 |
| 400 | 0.0228 | 0.7616 | 0.9792 | 0.8026 | 0.9889 | 2367 |

From 200 to 400 epochs every metric moves by less than 0.005 (label purity +0.0036, trustworthiness +0.0011), at twice the time. **200 epochs are
enough**; no rule by size is needed. 100 epochs leave the atlas as unconverged as the 200k layout was (label purity 0.704, uwot at 100 epochs: 0.706).

## 4. Across platforms

`small_full`, one thread, the Linux coordinates against the macOS ones: uwot against `PL_reference`, the new engine against `PL6_final`, the final
engine (`PL_gate` ran before PL.6, with the approximate power; listed in `PL_linux/step4_cross_platform.md`, with the same result).

**The inputs differ:** the Linux caches match the macOS ones only in the labels. The reduction differs already (OpenBLAS against Accelerate), and then
the network (the `jsd` kernel). These are end-to-end differences, as a user would see them:

| Engine | Procrustes error, 2D (seeds 0-2) | 3D | Metric differences, Linux - macOS |
|---|---|---|---|
| uwot | 0.040-0.044 | 0.11-0.23 | within ±0.0022 |
| New engine | 0.055-0.101 | 0.073-0.135 | within ±0.0027 |

The Procrustes errors are of the size of those between two seeds on one machine (small_full means 0.05-0.13), and the metrics agree; T2 in the
harness's sense (1e-6) does not hold for either engine. With the same inputs the engine alone differs by 0.097 (2D) and 0.0048 (3D) ("Goldens of the
new engine").

## Finding 1: on one thread the new engine is slower than uwot on Linux

The interleaved timing above: 1.05-1.23x at one thread. Step 2 also shows 1.10-1.16x at 4 threads in 2D, not interleaved. From 16 threads on, the new
engine is faster. The probe: 25k, one thread, 2D, 100 epochs, pinned to one core, three rounds of the six runs (`PL_linux/speed_probe.txt`; seconds, median):

| Build | uwot, `approx_pow=True` (default) | uwot, `approx_pow=False` | New engine (always exact) |
|---|---|---|---|
| Portable (GCC 13) | 32.8 | 45.4 | 40.1 |
| `-march=native` (AVX-512, FMA) | 38.1 | 48.4 | 38.0 |

- **The gap is the power `s^(b-1)`.** uwot's approximation saves 28% here, because glibc's `powf` is slower than Apple's; on macOS the exact power was as
  fast as the approximation (the gate; the reason for "`approx_pow` has no effect"). With the exact power in both, the new engine takes 0.88x uwot's time.
- `-march=native` saves the new engine 5%, so vector width is not the cause.
- Why the new engine wins from 16 threads on was not measured; its edge data are 4.5 times smaller.
- **Decision (user, 2027-01-01):** a clean-room agent gives the engine a faster power, with a spec revision (the plan's provenance protocol).
  Done: one thread now 0.81-0.90x uwot's time ("Follow-up: the faster power" below).

## Finding 2: atlas memory is above the target, in proportion to the edges

The 2D call takes 17.7 GB: 4.5x less than uwot (79.7 GB), but above the target of about 13 GB. Per stored edge it is the same as at 200k cells:
1.81 GB for 112.8 million edges, 17.7 GB for 1,102 million, 16 bytes each. The target assumed a graph like the 200k one scaled by the number of
cells. But the `k*nn` network's degree grows with the number of cells (its candidate list has `5 * round(sqrt(n))` cells): median 532 at 200k,
713 in the atlas. **Decision (user, 2027-01-01):** accepted; 16 bytes per edge meets the target's intent.

## Finding 3: the atlas input cache does not fit the benchmark's recipe

1. **`_prepare_main` normalizes the whole atlas in memory.** The read took 403 s and about 105 GB. Normalization then reached 195 GB and was killed
   (OOM) on this 188 GB machine. The cache was built by `PL_linux/scripts/prep_atlas_backed.py`: the same steps on a backed, read-only object. The
   normalization is `reduce_kernel`'s lazy transform, with `normalize_anndata`'s defaults, so `svd_algorithm="auto"` chose Halko, not Lanczos. Peak 29 GB.
2. **`build_network(deterministic=True)` inserts on one thread.** With `ef_construction` 6,090 at this size, it had not finished after 2.8 h and was
   stopped. The cache uses `deterministic=False`, `run_actionet`'s default: 968 s on 48 threads. The cache is built once and shared, so both engines
   get the same graph.

`inputs/prep_atlas.json` records both. **For the benchmark:** read the atlas backed and use the lazy transform, or document that the atlas needs more
than 188 GB; and build large networks with `deterministic=False`. Not changed here.

## Follow-up: the faster power (2027-01-01)

After Finding 1, a clean-room implementer changed the power (libactionet `05ce89c`, spec revision 5; its record is "Faster power, clean room" in
the Results of [PL_umap_layout.md](../PL_umap_layout.md)). Since `b - 1` is fixed for a call, `s^(b-1)` comes from two tables set up once per
call (10 KB): the exponent field gives a power of 2, the top 8 mantissa bits a cell with a cubic in the remaining bits. The result is within one
unit in the last place of the correctly rounded float power; zero, subnormal, infinite and negative `s` keep `std::pow`. The implementer
rejected `exp2f(e * log2f(s))` (no faster than `powf` here) and its own log2/exp2 polynomials (slower).

Checked here in a full build (with uwot) at parent `88a04fe` / libactionet `05ce89c`, against this check's uwot runs
(`PL_linux/faster_power/`):

- **Tests:** ctest 25 of 25; Python 3,283 passed in both engine modes, `tests/core_cleanup` 25 passed and the `layout_actionet` xfail; 0 warnings.
- **Quality:** 18 of 18 rows (smallest slack +0.0099, as before); every mean within 0.0010 of the engine's before the change (most within 0.0003).
  Bitwise equal across 4, 16 and 48 threads in all 18 groups. Atlas, 48 threads: the same metrics to 4 digits (2D label purity 0.7042).
- **Speed, interleaved against uwot** (new / uwot; 12 pairs, none repeated for load):

  | Dataset | Dims | 1 thread | 16 threads | 48 threads |
  |---|---|---|---|---|
  | 25k | 2D | 29.5 / 32.6 s = **0.90** | 0.69 | 0.72 |
  | 25k | 3D | 0.84 | 0.61 | 0.58 |
  | 200k | 2D | 609 / 734 s = **0.83** | 0.59 | 0.54 |
  | 200k | 3D | 0.81 | 0.55 | 0.49 |

  Before the change: 1.05-1.23 at one thread, 0.61-0.93 at 16 and 48. The expectation of step 3 now holds in every cell.
- **Atlas, 48 threads, 2D:** 454 s (before 582-595 s; uwot 671 s), 17.7 GB as before.
- Not re-checked: macOS (Apple's `powf` and Apple clang's FMA contraction; the implementer bounds the error with and without FMA), the builds
  other than GCC, and the goldens, which were recaptured after the merge.

## Not run

- `actionet-r`: PL does not touch it until Stage 3.
- The atlas at other thread counts than 16 and 48, the interleaved timing at 4 threads (the check's grid has 1, 16, 48), and the epochs test at
  more than one seed.
