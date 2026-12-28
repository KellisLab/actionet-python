# P7 Linux check: results (2026-12-27)

Instructions: [P7_LINUX_CHECK.md](P7_LINUX_CHECK.md). Machine: Xeon 8581C, 24 cores / 48 threads. P7 at `d49bc7c` / `865b7ea`, pre-P7
("old") at `cc4000c` / `cceccb6` (the P6 check's build). Raw results and scripts: `/data/actionet_p7_linux_check/results/`.

**Outcome:** results are correct everywhere. The first run (`d49bc7c`) missed two performance targets:

1. Small corrections at 48 threads with pthreads OpenBLAS are 5-9x slower than at 8 threads (target: about 3x). **Open,** as a
   change of its own (D22). It is older than P7, so the user decided on 2026-12-27 to merge P7 without it. **Fixed by D22** on
   2026-12-28 ([RESULTS.md](../RESULTS.md)).
2. Plain correction was about 10% slower than before P7 at 200k cells (target: no step slower). **Fixed** in `1925ffb`; it is now 6-11%
   faster than before P7 ("Re-check" below).

## What passes

- **Builds:** GCC 13 with OpenBLAS (`openblas`), GCC 13 with MKL and Intel OpenMP (`mkl`), conda-forge GCC 15 (`cf`). No warnings.
- **Tests,** the same in all three builds: 1216 passed, 1 skipped; native engine 9 xfailed (known layer gap), python engine 3 xfailed
  (D13); goldens 20 passed, 1 soft xfail (color sign). ctest 15/15, also with Clang and LLVM OpenMP.
- **History columns:** `A` and `B` match the macOS golden within 2.5e-16 and 1e-14 in every build. Before P7.2 they differed by 0.37 and 14.
- **Parity with old,** 25k cells, one thread: imputation T0. Correction T1 (`S_r` within 7e-12, `U` within 8e-14), with the same ranks and
  groups, except the new columns of `A` and `B` (T3, intended). 16 threads against 1: T1.
- **R:** `actionet-r` `bfaf1e8` against both cores: no warnings, testthat 94/94. Kernel reductions and diffusion are identical. Corrections agree
  within 1e-13 in `S_r`, `sigma`, `U` and `B %*% t(A)`.

## Finding 1: thread contention

`tests/test_batch_correction_parity.py`, two runs each, seconds:

| Build | 8 threads | 16 | 48 | 48, one OpenBLAS thread | unset |
|---|---|---|---|---|---|
| old | 1.1-1.2 | 1.2 | 62-63 | 1.3-1.5 | 60-63 |
| `openblas` | 1.1-1.3 | 1.3 | 5.6-8.3 | 1.2-1.3 | 6.0-11.1 |
| `mkl` | 1.2 | 1.2 | 1.2-1.3 | 1.1-1.3 | 1.3 |
| `cf` | 1.1-1.2 | 1.0-1.2 | 2.1 | 1.1-1.2 | 1.9-2.1 |

One plain correction by matrix size, median of 5, seconds:

| Cells x genes (nonzeros) | old, 48 | `openblas`, 48 | `openblas`, 16 | `openblas`, 48, one OpenBLAS thread | `mkl`, 48 |
|---|---|---|---|---|---|
| 600 x 300 (0.12M) | 9.0 | 0.30 | 0.03 | 0.03 | 0.03 |
| 1,000 x 500 (0.32M) | 7.3 | 2.5 | 0.04 | 0.03 | 0.04 |
| 2,000 x 1,000 (1.3M) | 9.5 | 9.4 | 0.11 | 0.07 | 0.10 |
| 5,000 x 2,000 (6.6M) | 15.3 | 16.1 | 0.63 | 0.36 | 0.44 |
| 10,000 x 3,000 (20M) | 14.4 | 14.5 | 2.2 | 0.90 | 0.95 |
| 20,000 x 5,000 (65M) | 33.7 | 34.8 | 16.4 | 5.8 | 5.5 |
| 25k real cells | 4.9 | 4.7 | 2.4 | 1.7 | 1.3 |

- **P7.5 helps only the smallest input,** because larger products still use the whole OpenMP team. It is not a regression.
- **Cause:** IRLB alternates OpenMP sparse products with `cblas_dgemv` (`irlb_orthog`), and `RightFilteredOperator` adds more. Above about
  9,000 elements OpenBLAS runs these on its own pool. Both pools busy-wait on the same 48 hardware threads. 8 OpenMP and 48 OpenBLAS threads are
  as slow as 48 and 48; 48 and 1 are fast. A sample of the 600 x 300 case is dominated by `sched_yield` and libgomp's wait loop.
- `reduce_kernel` with IRLB is affected in the same way.
- **Workaround today:** `OPENBLAS_NUM_THREADS=1` for these calls, MKL, or fewer threads (16 and 24 are fine here).
- **Candidate fix (D22, not implemented):** run those vector products in blocks on the OpenMP team, as ACTION's kernels already avoid BLAS. It
  changes the last digits of every IRLB result, in R too, so it needs a decision.

## Finding 2: plain correction is slower (fixed)

200k cells, one OpenBLAS thread, median of 4, seconds:

| Threads | old | P7 | of which `design_product` |
|---|---|---|---|
| 48 | 9.8 | 10.8 | 1.0 |
| 16 | 16.2 | 17.9 | 1.1 |

- **Cause:** P7.1 makes two calls into `_core` per correction instead of one. Each call runs `held_sparse`, which checks on one thread that all 519M
  indices are in range and sorted (`verify_canonical_sparse`, added in the P0-P5 audit). That takes 1.0 s; the label product itself takes 0.09 s.
- Within-group correction is not slower, because its label products replace a dense one.
- **Fix (`1925ffb`, T0):** the check runs in parallel, in tasks of about 2^18 entries. One `design_product` call takes 0.13 instead of 1.2 s,
  and every binding that takes a sparse matrix gains the same.

### Re-check at `1925ffb`

Plain correction, medians of alternating runs (3 rounds of 3 calls at 200k cells, 2 of 5 at 25k), seconds:

| Case | old | P7 |
|---|---|---|
| 200k cells, 48 threads, one OpenBLAS thread | 9.7-10.0 | 8.7-8.8 |
| 200k cells, 16 threads, one OpenBLAS thread | 16.5-16.9 | 15.5-15.8 |
| 200k cells, 48 threads | 12.8-13.2 | 11.5-12.1 |
| 25k cells, 48 threads, one OpenBLAS thread | 1.6-1.9 | 1.4-1.5 |
| 25k cells, 16 threads, one OpenBLAS thread | 2.3-2.4 | 2.2 |

- Correction and imputation of 25k cells are bitwise equal to `d49bc7c`.
- All suites were run again in the three builds: 1220 passed, 1 skipped; native engine 9 xfailed, python engine 3 xfailed; goldens 20
  passed, 1 soft xfail. Only the bindings and a test changed, so ctest and R were not repeated.

## Other timings

At `d49bc7c`. 200k cells, 4 / 16 / 48 threads, two runs each, old -> P7, seconds. No step but plain correction is slower.

| Step | 4 | 16 | 48 |
|---|---|---|---|
| Correction, plain | 53.1 -> 53.6 | 18.1 -> 18.7 | 13.4 -> 14.7 |
| Correction, within groups | 52.9 -> 50.6 | 17.7 -> 17.7 | 13.2 -> 13.3 |
| Imputation, diffusion | 5.5 -> 5.5 | 2.6 -> 2.6 | 2.1 -> 2.2 |
| Imputation, PCA | 7.5 -> 7.3 | 3.2 -> 3.0 | 2.5 -> 2.4 |

Peak memory is unchanged (6.6 GB for corrections). With MKL, corrections take 9.8-10.0 s at 48 threads.
