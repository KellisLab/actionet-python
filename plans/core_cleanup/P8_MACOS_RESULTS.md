# P8 checks on macOS: results (2026-12-31)

The Mac part of [linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md), "Still open". Everything here is Verified on this machine.

- **Machine:** M4 Pro (10 performance and 4 efficiency cores), 48 GB, macOS 27.3.1; Apple Clang 21, Accelerate, libomp 23.1.8, Python 3.14.5,
  anndata 0.13.4, pandas 3.1.0. `_core` uses Homebrew's HDF5 2.3.1, h5py its own 2.0.0 (two copies).
- **P8:** `a374e7f` / libactionet `fddeb4f`. **Pre-P8:** `113020e` / `d4a30cf`, built in a clone and environment of its own.
- **Scope, reduced for this machine:** solver grid and comparisons at 25k cells with 3 runs; at 200k one or two runs, 14 threads only. CSR files only.
  Timings ran alone, with a warm page cache.
- Raw results, logs and scripts: `data/_p8_macos/` (local).

**Outcome:** the code passes. One test failed because of a pandas deprecation notice raised inside anndata (Finding 1; the test is **fixed**). At 25k cells backed solves take 9-18% of
the time they took and return the same singular values, bit for bit.

## Checks

| Check | Result |
|---|---|
| Python suites, default engine | 2,110 passed, **1 failed** (Finding 1), 4 skipped |
| `tests/backed`, native engine | 1,113 passed, **1 failed** (the same), 3 skipped, 20 xfailed |
| `tests/backed`, python engine | 1,131 passed, **1 failed** (the same), 3 skipped, 2 xfailed |
| HDF5 stress tests (`ACTIONET_RUN_HDF5_STRESS=1`), two HDF5 copies | 4 passed |
| C++ tests, with / without HDF5 | 23/23 and 17/17 |
| Compiler warnings | 0; only the linker notes that Homebrew's libraries target a newer macOS |
| `reference_products.py --memory`, streamed and `--resident` | 3,168 cases each; streamed and resident hashes are identical |
| Goldens, P8 against pre-P8, both captured here | T0 in 10 of 11 steps. `reduce_kernel_backed` is T1: only its CSR results differ, as intended (fused Halko, slice D2; at most 2.7e-15 relative in sigma) |
| Goldens, P8 against the committed ones | The same 10 steps T0; `reduce_kernel_backed` T1, also for CSC, where P8 equals pre-P8: that golden is older than the P8 base |

The skips are one test that reads `/proc`, one OpenBLAS timing test and, outside the stress run, the two stress tests.

## Solves

Seconds for the whole call, 30 components, seed 0. "Pre-P8" and "default" alternate in one series (median of 3; at 200k one run each). The other columns
come from the solver grid (median of 3; at 200k one run).

| | Threads | Pre-P8, Halko | Halko, default | Pre-P8, Lanczos | Halko, memory | Halko, streamed | Lanczos, memory | Lanczos, streamed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `run_svd`, 25k | 14 | 5.12 | 0.72 | 6.59 | 0.72 | 1.07 | 0.58 | 2.26 |
| `run_svd`, 25k | 4 | - | - | - | 1.33 | 1.50 | 0.84 | 2.19 |
| `reduce_kernel`, 25k | 14 | 6.66 | 1.21 | 11.85 | 1.19 | 1.42 | 1.25 | 2.76 |
| `reduce_kernel`, 25k | 4 | - | - | - | 1.89 | 2.01 | 1.63 | 2.86 |
| `run_svd`, 200k | 14 | 40.0 | - | - | 5.25 | 5.06 | 4.32 | 16.2 |
| `reduce_kernel`, 200k | 14 | 51.1 | - | - | 8.47 | 8.50 | 7.77 | 15.4 |

- **Singular values at 25k:** pre-P8 and P8 are bitwise equal for both solvers and both functions.
- **Passes** as on Linux: Halko `reduce_kernel` 13 at 25k and 7 at 200k (fused).
- **Peak memory, 200k:** 0.68-0.89 GB streamed, 4.4-6.5 GB with the matrix in memory; pre-P8 1.2-1.5 GB.
- **The Linux conclusions hold:** Lanczos is faster than Halko with the matrix in memory (at 14 threads and 25k `reduce_kernel` they are equal); streamed, Halko is
  faster. At 200k memory gains Halko nothing.

## One pass and column takes

Seconds, 14 threads.

| | 25k, pre-P8 | 25k, P8 | 200k, P8 |
|---|---:|---:|---:|
| `S' D`, 1 / 8 / 40 columns | 0.220 / 0.229 / 0.413 | 0.072 / 0.074 / 0.085 | 0.55 / - / 0.60 |
| The same with a lazy transform | 0.275 / 0.285 / 0.485 | 0.079 / 0.081 / 0.094 | 0.59 / - / 0.65 |
| Raw h5py read of `data` and `indices` | 0.075 | 0.071 | 0.77 |
| Column take, dense output, 1-1000 columns | 0.032-0.100 | 0.030-0.085 | 0.24-0.69 |
| Column take, sparse output, 1-1000 columns | 0.235-0.332 | 0.030-0.091 | 0.25-0.71 |

- A one-column pass takes about as long as the raw read (target of the spec: at most 1.5 times).
- `S' D` at 4 threads: 0.073 / 0.077 / 0.151; at 1 thread: 0.080 / 0.123 / 0.446. Reading takes 0.07 s of each, so only products of 40 columns gain from more than 4 threads.

## `normalize_anndata`

Seconds, alternating runs on fresh copies. The stored bits are the same in both builds.

| File | Threads | Pre-P8 | P8 | Runs | Peak memory |
|---|---:|---:|---:|---:|---|
| 25k | 14 / 4 / 1 | 1.12 / 1.01 / 1.00 | 0.52 / 0.47 / 0.60 | 3 | 1.7 -> 0.44 GB |
| 200k | 14 | 7.80 | 2.59 | 2 | 3.2 -> 0.45 GB |

`fsync` every 512 MB, which macOS uses instead of early writeback, costs 0.09 s at 25k and 0.31 s at 200k.

## Findings

1. **`test_default_path_has_no_new_warnings` failed with pandas 3.1 and anndata 0.13.4** (`tests/backed/test_backed_resident.py`). The test turns every
   warning into an error, and anndata reads `pd.options.future.infer_string`, which pandas now reports as deprecated (`Pandas4Warning`). Neither
   ACTIONet nor P8 causes it; the Linux audit also met a pandas deprecation with pandas 3.
   **Fixed in the test,** which now ignores that notice. Run on its own it also failed on the `HDF5RuntimeWarning` about two HDF5 copies, which is shown
   once per process and so stayed hidden in a full run; the test ignores it too, as `pyproject.toml` does for all others. Any other warning still fails it.
   The test passes alone, and its file with the default, native and python engines (48 passed each). The suites in "Checks" ran before the fix and were
   not run again.

**Not verified here:** CSC and dense files at scale (the suites cover them small); accuracy against ARPACK; `--native`; a cold page cache; `actionet-r` against
the P8 core.
