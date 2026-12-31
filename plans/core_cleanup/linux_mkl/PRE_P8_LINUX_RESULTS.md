# Checks before P8 and PL: results (2026-12-29)

Instructions: [PRE_P8_LINUX_CHECK.md](PRE_P8_LINUX_CHECK.md). Machine: Xeon 8581C, 24 cores / 48 threads. Tip: `cc3b34e` / `db6f3d7` (contains the
SPA rank tolerance). `old` is D22, `f3199e9` / `5b8d87c`, built again from clean clones. Raw results and scripts:
`/data/actionet_pre_p8_check/results/`.

**Outcome:** results are correct in every build, and Lanczos is faster than IRLB on real data at every thread count. One target was missed:
on small sparse input, Lanczos was up to about 15x slower than IRLB at 48 threads with libgomp. **Fixed** the same day (Finding 1).

| # | Check | Result |
|---|---|---|
| 1 | Builds and suites | Pass, OpenBLAS and MKL |
| 2 | `USE_SSE` guard | Pass: sanitizers clean, graph T0, no measurable cost |
| 3 | AVX-512 `jsd` kernel | Pass: sse2, avx2 and avx512 all PASS; `build_info()` reports avx512 |
| 4 | Lanczos at 48 threads | Pass after a fix. Before it, small corrections were too slow with OpenBLAS/libgomp |
| 5 | Backed SVD baseline | Recorded |
| 6 | `actionet-r` `bfaf1e8` | Pass: no warnings, 94/94 |
| 7 | OpenBLAS ACTION workflow | Not run here; its pthread half passes locally (11 passed). **Done** on GitHub on 2026-12-29 (`113020e`) and 2026-12-31 (`cebc305`; the run shows its earlier hash, `bfbd54d`): both halves pass |
| 8 | SPA rank test, `-march=native` | Pass, 6 of 6, `[8]` included |
| 9 | MKL after an MKL-linked numpy | Layers correct. 5 bitwise tests fail intermittently (Finding 2) |
| 10 | Atlas subset profile | Not run here. **Done** with P9 on 2026-12-31 ([P9_LINUX_RESULTS.md](P9_LINUX_RESULTS.md)) |

## Builds and suites

| Build | Compiler, BLAS, OpenMP | Warnings | hnswlib / jsd |
|---|---|---|---|
| `openblas` | GCC 13.3, OpenBLAS 0.3.26 pthreads, libgomp | 0 | sse / avx512 |
| `mkl` | GCC 13.3, `mkl_rt` 2026.1, libiomp5 | 0 | sse / avx512 |
| `native` | GCC 13.3 `-march=native`, OpenBLAS, libgomp | not visible (pip ran without `-v`) | avx512 / avx512 |
| `old` | as `openblas` | 0 | sse / avx512 |

All report clean SHAs and one OpenMP runtime. `openblas` and `mkl` give the same counts: 1303 passed, 1 skipped, 1 xfailed (the expected 1283 plus the
20 goldens, which the command collects too); native engine 9 xfailed; goldens 20 passed, 1 xfailed; ctest 17/17.

## `USE_SSE` guard

- **AddressSanitizer:** clean with SSE, AVX2 and `-march=native`. Without patch 3, all three report a heap-buffer-overflow, so the test detects it.
- **ThreadSanitizer:** no data race in the three builds, only the lock-order inversions that are by design. Without patch 1 it reports data races.
  GCC 13's ThreadSanitizer aborts on this kernel ("unexpected memory mapping"); run it under `setarch -R`.
- **Graph,** 25k cells, one thread, against `old`: T0 for k\*nn and 30-NN. The tip's harness rejects the P6 capture as `$FEED` (it has no `lanczos`
  items), so both captures used the harness of `old`, with the library of each build.
- **Time,** 200k cells, median of 3 alternating runs, `old` -> tip: k\*nn 63.8 -> 62.7 s at 16 threads and 30.2 -> 30.1 s at 48; 30-NN 8.2 -> 8.1 s and
  3.9 -> 4.1 s.

## Lanczos on real data

Median of 3 alternating runs, seconds, IRLB (`old`) -> Lanczos:

| Step | 4 threads | 16 | 48 |
|---|---|---|---|
| `reduce_kernel`, 200k | 42.8 -> 18.3 | 12.3 -> 5.9 | 6.8 -> 4.7 |
| Correction, plain, 200k | 55.8 -> 28.2 | 15.9 -> 9.0 | 8.9 -> 6.8 |
| Correction, within groups, 200k | 53.8 -> 25.8 | 15.2 -> 8.1 | 8.5 -> 5.9 |
| `reduce_kernel`, 25k | 5.2 -> 3.0 | 1.6 -> 1.1 | 0.93 -> 0.83 |
| Correction, plain, 25k | 7.0 -> 4.4 | 2.1 -> 1.6 | 1.2 -> 1.1 |
| Correction, within groups, 25k | 6.7 -> 3.6 | 2.1 -> 1.3 | 1.3 -> 1.2 |

- **Memory** of `reduce_kernel` at 200k, by the parent's poll: 6.4 -> 0.16-0.20 GB. Corrections: 6.5-6.6 -> 0.31-0.39 GB.
- Halko is not slower, except in one noisy cell: 25k at 4 threads, median 4.2 -> 5.3 s, but both builds range from about 4.0 to 5.4-5.7 s.
- **Same bits:** `test_lanczos_svd_parity.py` and `test_direct_reduction.py` pass at 48 threads (73 passed), with OpenBLAS and with MKL.

## Finding 1: small sparse input (fixed)

Measured before the fix, at `db6f3d7`:

`tests/test_batch_correction_parity.py`, seconds, two rounds:

| Build | 1 thread | 8 | 16 | 48 |
|---|---|---|---|---|
| `openblas` | 0.5 | 0.6 | 0.9 | **4.6-4.7** |
| `mkl` | 0.5-0.6 | 0.4-0.5 | 0.5 | 0.6 |

The target was about 3x between 8 and 48 threads; `openblas` takes 7.6x. `old` takes 0.9 s at 48 (one run).

`reduce_kernel` / plain correction by size, 30 components, synthetic, ms (median of 3-5 calls; for "full team", see the cause):

| Cells x genes | IRLB, 8 threads | Lanczos, 8 | IRLB, 48 | Lanczos, 48 | Lanczos, 48, full team | Lanczos, 48, MKL |
|---|---|---|---|---|---|---|
| 600 x 300 | 40 / 18 | 50 / 61 | 67 / 31 | 390 / 455 | 39 / 50 | 43 / 54 |
| 1,000 x 500 | 35 / 41 | 109 / 115 | 38 / 47 | 452 / 556 | 95 / 87 | 101 / 100 |
| 2,000 x 1,000 | 150 / 241 | 180 / 221 | 78 / 129 | 687 / 784 | 133 / 164 | 152 / 188 |
| 5,000 x 2,000 | 658 / 1364 | 631 / 795 | 259 / 529 | 1284 / 1503 | 367 / 451 | 482 / 530 |
| 10,000 x 3,000 | 5811 / 17331 | 1927 / 2478 | 1028 / 3000 | 1542 / 2282 | 887 / 1111 | 885 / 1137 |
| 20,000 x 5,000 | 17623 / 43294 | 7081 / 12016 | 3502 / 8424 | 3016 / 5262 | - | 2517 / 4348 |

- **It is not the BLAS contention of D22:** one OpenBLAS thread does not help.
- **Cause:** the tiled dense copy in `materialize_into_` (`include/core/views_arma.hpp:98`) caps its team at a quarter of its tiles. Lanczos runs it around every
  block product, between regions with the full team. libgomp ends the surplus threads whenever a team shrinks, and creates them again for the next
  region. For 600 x 300 at 48 threads the team shrinks 66 times per solve (teams of 2 and 3), and one solve creates about 2,960 threads; IRLB
  created 46. libiomp5 keeps its threads and creates none.
- **Proof:** a preloaded shim that raises these small teams to the full size, with the same build, gives the "full team" column. 48 threads then
  take about as long as 8. At 8 threads it saves up to 30%, at 16 up to 55%.
- **The real data is not affected:** the team never shrinks on the 25k data (counted). With 48 threads the copy fills the team once both cells and genes
  exceed about 12,000.

### Fix (2026-12-29, libactionet `d4a30cf`, approved by the user)

`capped_policy_` in `core/views_arma.hpp` now follows the rule of the other kernels (libactionet `DECISIONS.md`, "Sparse SVD runs in one thread pool"): with libgomp, one
task runs on the calling thread and more tasks get the whole team. It covers every copy in that header, `to_sp_mat` included. libomp and libiomp5 keep their caps.

`reduce_kernel` / plain correction, 30 components, ms, mean of two alternating runs:

| Cells x genes | 8 threads, before | after | 48 threads, before | after |
|---|---|---|---|---|
| 600 x 300 | 52 / 65 | 35 / 44 | 417 / 463 | 39 / 50 |
| 1,000 x 500 | 116 / 114 | 84 / 84 | 501 / 504 | 88 / 88 |
| 2,000 x 1,000 | 179 / 222 | 167 / 205 | 764 / 828 | 138 / 169 |
| 5,000 x 2,000 | 641 / 781 | 634 / 787 | 1329 / 1710 | 375 / 466 |
| 10,000 x 3,000 | 2073 / 2603 | 1988 / 2506 | 1723 / 2443 | 947 / 1262 |
| 20,000 x 5,000 | 7120 / 12332 | 7133 / 12213 | 3210 / 5652 | 2843 / 4831 |

- **Check 4 now passes:** the small corrections take 0.5 s at 1, 8, 16 and 48 threads.
- **Cause gone:** the team no longer shrinks during a solve (counted, 600 to 20,000 cells, Lanczos and Halko).
- **T0:** 48 reductions with corrections (sparse and dense, float32 and float64, Lanczos and Halko, 400 to 5,000 cells) are bitwise equal before and after, at 1, 8 and 48 threads.
- **Real data:** unchanged. 200k corrections at 48 threads, median of 5: plain 6.9 -> 6.5 s, within groups 6.3 -> 6.4 s.
- **Suites:** the same counts as before with OpenBLAS; ctest 17/17 with libgomp and with libiomp5, no warnings. New test: `test_team_size` in `test_views.cpp`.
- **What remains:** up to about 2,000 cells, Lanczos takes up to 2.4x as long as IRLB, at most about 50 ms more. At 1,000 and 2,000 cells it needs 1.6-1.7x as many products with a vector.
- **P8:** the backed operators choose team sizes of their own and still need the same rule.

## Finding 2: MKL 2026.3 and bitwise tests

Environment: conda-forge numpy 2.5.5 on MKL 2026.3, actionet built with GCC 13 and `mkl_rt`; numpy imported first.

- **Layers:** if numpy started MKL with another threading layer (tested with SEQUENTIAL and GNU), `build_info()` reports `not_applied` and the layer in effect. If numpy
  already uses the requested layers (INTEL, LP64), it reports `applied`. That is right; the expectation in the check was too broad.
- **Suite:** 1298 passed, 5 failed: `test_binding_strides.py::test_reduce_kernel_from_svd_sigma_views`. Differences are below 1e-15 and come and go between runs.
  Identical calls differ in the last bit in this environment, on one thread too, and never with `MKL_CBWR=AVX512,STRICT`: MKL's results depend on memory alignment. The `mkl`
  build (2026.1) does not show it. The test compares bit for bit; a tolerance would fix it.

## Backed SVD baseline ("before" for P8)

`run_svd`, 30 components, raw counts, warm cache, two runs, seconds:

| Threads | 25k, Lanczos | 25k, Halko | 200k, Lanczos | 200k, Halko |
|---|---|---|---|---|
| 1 | 66-70 | 61-74 | | |
| 4 | 47 | 26-30 | | |
| 8 | 44-45 | 22-25 | 352-353 | 179-180 |
| 16 | 45-46 | 20-22 | 353-355 | 164-166 |
| 48 | 44-46 | 20 | 351-353 | 159-160 |

Lanczos stops scaling at 4 threads here, not 8, and takes about twice as long as Halko at 200k (1.4x on the Mac, with
`chunk_size=8192`).

`perf_baseline.py`, 200k, one trial, seconds at 16 / 48 threads:

| Step | 16 | 48 |
|---|---|---|
| `reduce_kernel_backed`: normalize | 24.3 | 23.6 |
| `reduce_kernel_backed`: reduction (Halko) | 211 | 198 |
| `run_actionet_backed`: `run_actionet` | 259 | 167 |
| `run_actionet_backed`: total | 495 | 395 |

The `openblas` build is kept in `/data/actionet_pre_p8_check/work/` (`src_sys`, `venv_sys`).

## `actionet-r`

Against D22, sparse results change as expected (T3, Lanczos): `sigma` within 6e-7, `S_r` and `U` within 2e-3. Dense results agree within 1e-13. Between 16 and 3
threads, the sparse kernel and basal correction are bitwise equal, and the sparse batch correction agrees within 1e-13. R uses MKL on this machine.

## Still open

- **Check 7: done** on GitHub, on 2026-12-29 at `113020e` and on 2026-12-31 at `cebc305` (the run shows its earlier hash, `bfbd54d`). Both halves pass, OpenBLAS with pthreads and with OpenMP.
- **Check 10: done** on 2026-12-31 ([P9_LINUX_RESULTS.md](P9_LINUX_RESULTS.md)). It had been deferred by the user (2026-12-29). The profiler's default atlas, `adata_agg_ALL_pass132_post.h5ad`, is no longer on the server. The closest file is
  `/data/tau_project/tmp/adata_agg_ALL_fil.h5ad` (1.484M x 28.9k, 5.44e9 nonzeros, with `obsp`); set `ACTIONET_ATLAS_H5AD` to it. Pass 2 needs about 180 GB, and `/data` has 248 GB free.
  `py-spy` is not installed.
