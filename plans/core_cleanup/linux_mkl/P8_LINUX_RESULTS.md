# P8 closing checks on Linux: results (2026-12-30)

Plan: [../P8_IMPLEMENTATION_PLAN.md](../P8_IMPLEMENTATION_PLAN.md), "At the end". Results of the single slices: [../RESULTS.md](../RESULTS.md).
Machine: Xeon 8581C, 24 cores / 48 threads, 203 GB; GCC 13.3, OpenBLAS 0.3.26 (pthreads), libgomp. Everything here is Verified on it.

- **After:** `2745237` / libactionet `7dd6558`, all P8 slices except E. Built again; `build_info()` reports both commits as clean, 0 warnings.
- **Before:** the pre-P8 build `/data/actionet_pre_p8_check/work/venv_fix`, the same code as the P8 base `113020e` / `d4a30cf`.
- **Data:** `scale_25k` (65M nonzeros) and `scale_200k` (519M nonzeros, 5.9 GB), CSR, warm page cache. Timings ran alone on the machine.
- Raw results and scripts: `/data/actionet_p8_check/scratch/wrapup/`.

**Outcome:** all checks pass, and backed Halko solves at 200k take 5-11% of the time they took. One step got slower:
`normalize_anndata` on backed files, by about 10-14% (Finding 1; **fixed** on 2026-12-31, now 4 times as fast as before P8).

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
   **Fixed on 2026-12-31:** an experiment confirmed the cause, and the call now takes 7.1 s at 200k and 1.0 s at 25k with the same stored
   bits ([../RESULTS.md](../RESULTS.md), "Faster backed normalization"). The tables on this page show the state before that.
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
| `reduce_kernel` passes 14 -> 7 for CSR and dense files | **Partly met:** 7 for CSR with at least as many cells as genes, 13 for other sparse files. Dense files keep 14: slice E is left out by decision |
| Resident speedups recorded; prefetch kept or dropped with its numbers; peak RSS within budget | Met (D1, D3): prefetch kept |
| No backed region sizes its own team | **Met for sparse files.** The dense operator and the archetype loops of the dense and in-memory specificity still do (documented, slice E; in-memory sparse input no longer does since 2026-12-31) |
| Block-size and backed-solver tables; defaults confirmed by the user | Met (G): all three kept |
| Goldens T0, except the approved changes | Met. The committed `reduce_kernel_backed` golden is older than the P8 base and differs from the base too, at rounding level; it was not captured again |

## Other builds (2026-12-31)

The same checks on the code with the faster normalization (`RESULTS.md`, "Faster backed normalization"), in builds of their own. All compile
without warnings. Scripts and logs: `/data/actionet_p8_check/scratch/variants/`.

| Build | Python: default / native / python engine | C++ |
|---|---|---|
| GCC 13.3, OpenBLAS, libgomp (the reference) | 1991 / 1007 / 1014 passed | 23/23 |
| Clang 18.1, OpenBLAS, LLVM OpenMP | 1991 / 1007 / 1014 passed | 23/23 |
| GCC 13.3, MKL 2026.1, Intel OpenMP | 1991 / 1007 / 1014 passed | 23/23 |
| Clang 18.1 `-march=native`, LLVM OpenMP | 1991 / 1007 / 1014 passed | 22/23: `jsd_distance` (Finding 3) |
| GCC 13.3 `-march=native`, OpenBLAS, libgomp (the old `--native`) | 1989 / 1005 / 1012 passed, **2 failed** in each | 20/23 (Finding 3) |
| **`install_optimized.sh --native`** as fixed (`-ffp-contract=off -march=native`) | 1991 / 1007 / 1014 passed | 23/23 |

- **`actionet-r`** (`bfaf1e8`) against the P8 core: no warnings, 94 of 94 expectations. It does not build the HDF5 code.
- **Stored bits:** `normalize_anndata` on `scale_25k` writes the same bits in the GCC, Clang, MKL and GCC `-march=native` builds.
- **Speed,** 25k: normalization 1.0-1.1 s in these four builds. `run_svd` with Halko at 48 threads 0.89-1.09 s in memory and 2.8-3.1 s streamed; Lanczos 0.80-0.88 and
  6.6-6.9 s (one run each).
- **Real cgroup limits** (`systemd-run --user --scope -p MemoryMax=...`, no swap). Nothing was killed:

  | Limit | Call | Budget | What it did | Peak of the cgroup | Time |
  |---|---|---:|---|---:|---:|
  | 2 GB | `run_svd`, 25k | 537 MB | streamed (the matrix takes 744 MB) | 0.46 GB | 3.1 s |
  | 4 GB | `run_svd`, 25k | 1,074 MB | kept the matrix | 0.98 GB | 1.2 s |
  | 2 GB | `run_svd`, 200k | 537 MB | streamed | 0.63 GB | 11.3 s |
  | 600 MB | `normalize_anndata`, 25k | - | as without a limit (0.3 GB), the rest page cache | 0.63 GB | 7.6 s |

**Finding 3 (fixed): `-march=native` changed last digits, and tests that compare bits failed there.** With FMA instructions GCC fuses a multiplication and an addition
in some loops and not in others, so a product with one column can differ from the same column of a wider product by one unit in the last
place (at most 3.4e-16 relative in a 600 x 400 example; products of 8 and 40 columns did not differ).

- **Cause isolated:** the same GCC build with `-ffp-contract=off` passes the three C++ tests and the Python test file.
- **Older than P8:** `sparse_kernels` and `jsd_distance` fail the same way on the pre-P8 core (53 and 1 checks). New with P8 are tests that rely on the same
  property: `test_columns_of_a_product_do_not_depend_on_the_block` (Python, CSR and CSC) and one check of `SideProductOperator` (`decomp_utils`).
- `jsd_distance` misses its rounding bound in the AVX-512 kernel (4.35e-6, 1 of 33 checks). x86 only.
- **Default builds were never affected.** `install_optimized.sh --native` is opt-in. Its documentation had left the fusing to `--fp-contract-fast`; GCC fuses
  by default as soon as the CPU flags allow it.
- **Fixed** (user, 2026-12-31): on x86_64 `--native` adds `-ffp-contract=off`. `--native --fp-contract-fast` gives the old flags, and an `-ffp-contract` in
  `CXXFLAGS` is kept. ARM is unchanged: its portable builds have FMA and fuse as well. A build with `-march=native` in `CMAKE_ARGS` instead of the script still fuses.
- **Cost,** `scale_25k`, seconds, medians of 3 alternating runs, old -> new `--native`:

  | Step | 4 threads | 48 threads |
  |---|---|---|
  | `run_action` | 27.0 -> 25.8 | 4.54 -> 4.49 |
  | `build_network`, k\*nn / 30-NN | 8.88 -> 9.21 / 2.51 -> 2.60 | 1.25 -> 1.27 / 0.39 -> 0.38 |
  | `reduce_kernel`, Lanczos | 2.52 -> 2.69 | 0.57 -> 0.64 |
  | `reduce_kernel`, Halko | 3.41 -> 3.57 | 0.65 -> 0.82 |
  | Batch correction, plain / within groups | 3.72 -> 4.04 / 3.04 -> 3.22 | 0.84 -> 0.95 / 1.09 -> 0.96 |
  | Diffusion | 0.18 -> 0.21 | 0.046 -> 0.053 |

  Sparse kernels (20M nonzeros): 0.83-1.21 of the time, median 1.01. Products of rows with 8 or 40 columns lose 13-21%.

## Still open

| What | Where | State |
|---|---|---|
| CI: `Tests` (Python 3.12 and 3.14, three engines, vendored code, C++ with and without HDF5) | GitHub, on a push | **Done:** passes at `cebc305` (2026-12-31) and after P9. At `a374e7f` (the audit) one of 9 jobs had failed: `test_persist_blocks.cpp` did not compile with `_FILE_OFFSET_BITS=64`, which conda-forge's HDF5 sets. Fixed in libactionet `eed8a96` |
| OpenBLAS ACTION workflow (check 7 of the pre-P8 list) | GitHub, on a pull request or by hand | **Done:** both halves (pthreads, OpenMP) passed on `dev-core-cleanup` at `113020e` (2026-12-29) and `cebc305` (2026-12-31; the run shows its earlier hash, `bfbd54d`) |
| Suites, C++ tests and timings on the Mac (M4 Pro) | The user's machine | **Done** on 2026-12-31: [../P8_MACOS_RESULTS.md](../P8_MACOS_RESULTS.md) |
| Merge into `dev-core-cleanup` and `dev` | - | `dev-core-cleanup`: **done** on 2026-12-31. `dev`: needs approval |

**CI.** Push libactionet first, because the workflows check out the submodule. Pushing `core-cleanup/p8-backed-ops` in the parent starts `Tests`. The
other workflow by hand:

```bash
gh workflow run openblas-action.yml --ref core-cleanup/p8-backed-ops
```

**Mac.** `FILE` is a CSR `.h5ad` file, for example `scale_25k`; choose the thread counts for the machine:

```bash
pytest tests -q -m "not benchmark"
```

```bash
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
```

```bash
python tests/benchmark_backed_pass.py FILE --threads 12,4,1 --json pass_mac.json
```

The solver grid needs a normalized copy of the file in its working directory:

```bash
python tests/benchmark_backed_resident.py prepare FILE --workdir bench_mac
```

```bash
python tests/benchmark_backed_svd_algorithm.py --grid FILE --threads 12 4 --solvers halko-5 lanczos --rounds 3 --workdir bench_mac --output-dir grid_mac
```

```bash
python tests/benchmark_backed_normalize.py FILE --threads 12 4 1 --workdir bench_mac
```

What is left to see there is Accelerate, Apple's Clang and the ARM kernels. LLVM OpenMP and fused arithmetic with Clang pass on Linux. macOS has no
early writeback; normalization uses `fsync` every 512 MB there.

**Not verified anywhere:** network storage; a cold page cache for full solves; atlas-scale files (deferred to the end of the program).
