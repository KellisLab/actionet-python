# P8 closing checks on Linux: results (2026-12-30)

Plan: [../P8_IMPLEMENTATION_PLAN.md](../P8_IMPLEMENTATION_PLAN.md), "At the end". Results of the single slices: [../RESULTS.md](../RESULTS.md).
Machine: Xeon 8581C, 24 cores / 48 threads, 203 GB; GCC 13.3, OpenBLAS 0.3.26 (pthreads), libgomp. Everything here is Verified on it.

- **After:** `be96ad3` / libactionet `2fe7f75`, all P8 slices except E. Built again; `build_info()` reports both commits as clean, 0 warnings.
- **Before:** the pre-P8 build `/data/actionet_pre_p8_check/work/venv_fix`, the same code as the P8 base `113020e` / `d4a30cf`.
- **Data:** `scale_25k` (65M nonzeros) and `scale_200k` (519M nonzeros, 5.9 GB), CSR, warm page cache. Timings ran alone on the machine.
- Raw results and scripts: `/data/actionet_p8_check/scratch/wrapup/`.

**Outcome:** all checks pass, and backed Halko solves at 200k take 5-11% of the time they took. One step got slower:
`normalize_anndata` on backed files, by about 10-14% (Finding 1).

## Checks

| Check | Result |
|---|---|
| Python suites, default engine | 1878 passed, 3 skipped, 1 xfailed |
| `tests/backed`, native engine | 894 passed, 2 skipped, 9 xfailed |
| `tests/backed`, python engine | 901 passed, 2 skipped, 2 xfailed |
| `tests/backed`, h5py and `_core` on one libhdf5 (conda-forge, 2.3.1) | 904 passed, 2 skipped; the 4 stress tests pass in two more runs |
| C++ tests, with / without HDF5 | 22/22 and 17/17 |
| Reference hashes, streamed and resident | 3,384 cases each, 0 differ |
| `bench_sparse_kernels`, 50M nonzeros | Every product T0; time after/before 0.86-1.07, median 0.99 |
| `vendor.py check` | Pass (uwot is skipped until PL) |

The reference hashes were captured at slice D2. They confirm that D3 and F changed no bits; the earlier slices compared with the base
themselves.

## Solves

Seconds, 30 components, seed 0. Before: Halko, median of 3 at 25k, one run at 200k. After: median of 3. "Memory": the decoded matrix
is kept (`backed_resident=True`; the default "auto" does the same when it fits the budget). "Streamed": `backed_resident=False`.

| | Threads | Before, Halko | Halko, memory | Halko, streamed | Lanczos, memory | Lanczos, streamed |
|---|---:|---:|---:|---:|---:|---:|
| `run_svd`, 25k | 48 | 20.6 | 1.08 | 2.93 | 0.88 | 6.52 |
| `run_svd`, 25k | 8 | 23.6 | 2.20 | 2.99 | 1.42 | 6.18 |
| `reduce_kernel`, 25k | 48 | 24.9 | 2.63 | 3.98 | 2.65 | 8.45 |
| `reduce_kernel`, 25k | 8 | 28.2 | 3.96 | 4.30 | 3.33 | 7.93 |
| `run_svd`, 200k | 48 | 161.8 | 7.46 | 9.92 | 5.50 | 42.0 |
| `run_svd`, 200k | 8 | 185.2 | 15.5 | 14.8 | 10.6 | 42.2 |
| `reduce_kernel`, 200k | 48 | 198.6 | 16.6 | 18.0 | 14.9 | 43.3 |
| `reduce_kernel`, 200k | 8 | 233.9 | 25.8 | 26.0 | 20.2 | 41.7 |

- Backed Lanczos `run_svd` took 351-353 s at 200k before ([PRE_P8_LINUX_RESULTS.md](PRE_P8_LINUX_RESULTS.md)).
- **Peak memory of the process, 200k:** before 0.82-0.90 GB. Now 0.67-0.71 GB streamed, and 6.4 GB (`run_svd`, raw counts) or 4.5 GB
  (`reduce_kernel`, float32) with the matrix in memory. At 25k: 0.73-0.78, then 0.45-0.52 and 0.8-1.0 GB.
- **At 8 threads, memory gains Halko nothing at 200k** (15.5 against 14.8 s streamed): with 7 passes the products dominate.
- **Lanczos is faster than Halko when the matrix is in memory**, and more exact; streamed it takes 2 to 4 times as long. Halko stays the
  backed default (slice G, confirmed by the user).
- **Passes** of `reduce_kernel` with Halko: 7 at 200k (fused), 13 at 25k, where the file has fewer cells than genes. Before: 14.

## One pass and column takes

Seconds. The 200k values before P8 are those of `RESULTS.md`, "Setup".

| 48 threads | 25k before | 25k after | 200k before | 200k after |
|---|---:|---:|---:|---:|
| `S' D`, 1 / 8 / 40 columns | 1.65 / 1.67 / 1.70 | 0.22 / 0.22 / 0.24 | 14.3 / 17.1 / 17.1 | 1.52 / 1.52 / 1.62 |
| The same with a lazy transform | 1.98 / 1.93 / 2.02 | 0.22 / 0.23 / 0.24 | - / 18.6 / - | 1.52 / 1.49 / 1.54 |
| Raw h5py read of `data` and `indices` | 0.30-0.34 | the same | 2.8 | 2.54 |
| Column take, dense output, 1-1000 columns | 0.18-0.71 | 0.08-0.34 | 5.3-7.9 | 1.2-2.7 |
| Column take, sparse output, 1-1000 columns | 1.6-2.1 | 0.07-0.29 | 15-20 | 1.3-2.1 |

A pass is now faster than a plain h5py read of the file. Page faults per pass at 25k: about 500,000 before, at most 8,000 after.

## The other benchmarks of the spec

**`perf_baseline.py`, 200k,** one trial, seconds at 16 / 48 threads:

| Step | Before | After |
|---|---|---|
| `reduce_kernel_backed`: normalize | 24.3 / 23.6 | 28.5 / 28.8 (Finding 1) |
| `reduce_kernel_backed`: reduction | 211 / 198 | 28.7 / 27.0 |
| `run_actionet_backed`: normalize | 25.2 / 24.8 | 28.7 / 31.4 (Finding 1) |
| `run_actionet_backed`: `run_actionet` | 259 / 167 | 270 / 162 |
| `run_actionet_backed`: total | 495 / 395 | 328 / 221 |

- The "before" column ran on 2026-12-29, one trial, so a few percent between the columns mean nothing.
- `synthetic_backed` (small): no step differs beyond the noise; total 0.97 -> 0.95 s at 16 threads, 1.13 -> 1.12 s at 48.

**In-memory `reduce_kernel`, 200k, 48 threads** (P8 touched code it uses), median of 3 alternating runs: Lanczos 4.56 -> 4.43 s, Halko
7.23 -> 5.74 s.

**`benchmark_backed_parallel_stage1.py`, 25k,** one trial, seconds at 1 / 8 / 48 threads: `run_svd` 47.5 / 23.2 / 20.8 -> 14.3 / 2.2 / 1.0;
`reduce_kernel` 56.6 / 28.7 / 25.3 -> 15.4 / 4.4 / 3.1. The results agree with the in-memory ones as before (`sigma` equal, reduction within 3e-15).
The input was a copy of `scale_25k`, because the script can rewrite its default file, which belongs to another user. Its Markdown
summary needs `tabulate`, which neither environment has; the CSV files were written.

**`benchmark_backed_annotation.py`,** 5,000 x 5,000, best of 3, median of 3 alternating runs, ms (Finding 2):

| | CSR | CSC | Dense | In memory |
|---|---|---|---|---|
| `annotate_cells`, vision | 365 -> 133 | 373 -> 140 | 900 -> 895 | 154 -> 147 |
| `annotate_cells`, actionet | 340 -> 143 | 153 -> 108 | 428 -> 387 | 186 -> 142 |
| `impute_features` | 73 -> 45 | 12 -> 10 | 267 -> 271 | 20 -> 18 |

`benchmark_backed_take_columns.py` was not run again: slice F, the last code change, has its results.

## Findings

1. **`normalize_anndata` on backed files is slower.** Alternating runs, 3 per build, each on a fresh copy of the file:

   | | Before | After |
   |---|---|---|
   | 25k, wall time | 3.50-3.67 s | 3.84-4.17 s |
   | 200k, wall time | 26.5-27.4 s | 29.8-31.4 s |
   | 200k, CPU time in user code | 10.2-10.7 s | 13.5-14.3 s |

   The extra time is CPU time, about 7 ns per nonzero. The likely cause is the exact `log1p` of slice A (approved, T3), which replaced
   `log(x + 1)` in the native persisted transform: `transform_compressed` in `h5ad_matrix_io.cpp` computes it value by value on one
   thread. The cause was not isolated in a build of its own, and slice A did not record this cost.
   **Not fixed.** Running that loop on the thread team would change no bits and should win back more than was lost.
2. **`benchmark_backed_annotation.py` does not run** in either build: it calls `actionet.reduce`, which no longer exists, and builds the
   network without an ACTION run. It was run through an adapter (`annot.py` in the scratch directory) that replaces only this
   preparation. The script itself is unchanged.

## Acceptance

| Criterion of the spec | State |
|---|---|
| Lazy transforms match persisted ones to 1e-12; annotation honors `lazy_transform` | Met (A) |
| Views and shape mismatches rejected; retries only on lock errors | Met (A) |
| Closed operators free memory and reject calls | Met (A) |
| HDF5 calls serialized; stress test passes | Met (B), with separate and shared libhdf5 |
| Products bitwise equal to the in-memory kernels for every chunk size and thread count | Met for sparse files (C, D, F) |
| Time of a pass recorded against the raw read | Met (above) |
| `reduce_kernel` passes 14 -> 7 for CSR and dense files | **Partly met:** 7 for CSR with at least as many cells as genes, 13 for other sparse files. Dense files keep 13-14: slice E is left out by decision |
| Resident speedups recorded; prefetch kept or dropped with its numbers; peak RSS within budget | Met (D1, D3): prefetch kept |
| No backed region sizes its own team | **Met for sparse files.** The dense operator and the archetype loops of the dense and in-memory specificity still do (documented, slice E) |
| Block-size and backed-solver tables; defaults confirmed by the user | Met (G): all three kept |
| Goldens T0, except the approved changes | Met. The committed `reduce_kernel_backed` golden is older than the P8 base and differs from the base too, at rounding level; it was not captured again |

## Still open

These need the user's machine or a push.

**CI.** Push libactionet first, because the workflows check out the submodule. Pushing `core-cleanup/p8-backed-ops` in the parent starts `Tests`:
Python 3.12 and 3.14 with the default, native and python engines, vendored code, and the C++ tests with and without HDF5. The OpenBLAS ACTION
workflow (open since check 7 of the pre-P8 list; its OpenMP half has never run) starts with a pull request, or by hand:

```bash
gh workflow run openblas-action.yml --ref core-cleanup/p8-backed-ops
```

**Mac (M4 Pro).** Not run there: the suites, the C++ tests, and all timings. `FILE` is a CSR `.h5ad` file, for example `scale_25k`; choose the
thread counts for the machine:

```bash
pytest tests -q -m "not benchmark"
```

```bash
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
```

```bash
python tests/benchmark_backed_pass.py FILE --threads 12,4,1 --json pass_mac.json
```

```bash
python tests/benchmark_backed_svd_algorithm.py --grid FILE --threads 12 4 --solvers halko-5 lanczos --rounds 3 --workdir bench_mac --output-dir grid_mac
```

Look there at read-ahead and the thread rules: LLVM and Accelerate take branches that never ran on this machine.

**Not verified anywhere:** MKL, LLVM and Intel OpenMP with the P8 code; a real cgroup memory limit; network storage; a cold page cache for full
solves; atlas-scale files (deferred to the end of the program).
