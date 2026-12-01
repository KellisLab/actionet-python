# Core cleanup P0 perf baseline (official)

Rendered from the raw run directory `20261201T001110Z_0024f6df/` (gitignored; `results.json` and per-child logs) by
`python tests/core_cleanup/perf_baseline.py summarize <dir>`. Later phases compare against this file.

Run conditions: 180/180 cases ok; the machine was otherwise idle, except for small D14 probes (at most 4 threads,
about 8 minutes) that overlapped the `scale_200k` `run_actionet` t=1 end-to-end case, which may be slightly high.
`dirty=True` below refers only to the then-uncommitted P0 test files and plans; nothing under `src/` was modified
(P0 test code was committed afterwards as `873008f`).

Notable at 200k cells (t=1 / t=4 / t=14 wall s):
- `reduce_kernel` Halko in memory: 219 / 219 / 210, no thread scaling (P3.4, P4.6). IRLB: 69 / 48 / 42.
- `run_action`: 1218 / 490 / 213. `build_network` k*nn: 988 / 334 / 149; 30x the 25k time for 8x the cells (P6).
- Peak RSS above baseline: diffusion about 11.6 GB, layout about 12 GB, local coreness about 6 GB, batch correction 7.6-10.4 GB,
  backed `run_actionet` end to end about 17-18 GB (P6.3, P6.4, P6.8, P7.1).
- `batch_correction`: 23-34 s at every thread count (P7.1).

---

# core_cleanup per-step perf baseline

- created: 2026-12-01T00:11:10Z (complete)
- actionet-python: `0024f6dfc4e98bc25bddb2547f1e022180bb967f` (dirty=True); libactionet: `bcd3bfd23f9b9be770df7d659877e0411c95fdf2` (dirty=False)
- machine: macOS-27.2.1-arm64-arm-64bit-Mach-O (arm64), cpu_count=14, RAM=51.5 GB; BLAS: accelerate unknown; OpenMP: libomp.dylib
- threads: 1, 4, all (`all` = n_threads=0, resolved by the library to 14); trials: 1; one child per variant (chained steps: one child per step)
- wall = seconds in the measured call only; dRSS = peak RSS above the RSS at the start of the call (MB, sampled every 50 ms); inputs are loaded before measurement.
- note: P0 official baseline; machine idle; parent 0024f6d libactionet bcd3bfd

## scale_25k

25000 cells x 31728 genes, nnz=64979549; prerequisite cache built at threads=all on 2026-11-30T23:49:35Z.

| step | variant | t=1 wall s | t=1 dRSS MB | t=4 wall s | t=4 dRSS MB | t=all wall s | t=all dRSS MB |
|---|---|---|---|---|---|---|---|
| reduce_kernel | normalize | 0.281 | 1300 | 0.291 | 1300 | 0.286 | 1300 |
| reduce_kernel | irlb | 7.379 | 3454 | 5.093 | 3454 | 4.492 | 3455 |
| reduce_kernel | halko | 16.961 | 3445 | 17.512 | 3445 | 17.625 | 3445 |
| reduce_kernel_backed | normalize | 0.972 | 1363 | 1.025 | 1350 | 1.062 | 1350 |
| reduce_kernel_backed | reduce_auto | 21.994 | 214 | 8.618 | 782 | 6.178 | 821 |
| run_action | default | 137.361 | 494 | 52.569 | 492 | 21.003 | 691 |
| build_network | kstar | 32.761 | 555 | 9.754 | 586 | 3.929 | 659 |
| build_network | knn30 | 9.832 | 108 | 3.009 | 117 | 1.224 | 110 |
| centrality | local_coreness | 0.232 | 382 | 0.236 | 377 | 0.239 | 377 |
| diffusion | pagerank | 1.134 | 730 | 0.642 | 730 | 0.548 | 732 |
| layout | 2d | 15.190 | 749 | 5.175 | 749 | 2.790 | 749 |
| layout | 3d | 8.632 | 736 | 3.425 | 735 | 1.623 | 736 |
| colors | layout3d | 0.002 | 0 | 0.003 | 1 | 0.003 | 1 |
| batch_correction | vanilla | 1.740 | 3527 | 1.780 | 3527 | 1.794 | 3527 |
| batch_correction | grouped | 2.585 | 3530 | 2.647 | 3530 | 2.644 | 3533 |
| imputation | specificity | 2.398 | 3422 | 1.477 | 3424 | 1.267 | 3424 |
| imputation | diffusion | 0.806 | 396 | 0.344 | 397 | 0.268 | 398 |
| imputation | pca | 1.134 | 429 | 0.447 | 430 | 0.305 | 432 |
| imputation | archetypes | 0.009 | 2 | 0.009 | 0 | 0.009 | 0 |
| subset_backed | obs5 | 0.503 | 93 | 0.510 | 95 | 0.518 | 96 |
| subset_backed | obs50 | 0.667 | 192 | 0.681 | 190 | 0.684 | 187 |
| subset_backed | var50 | 0.970 | 275 | 0.994 | 275 | 1.011 | 275 |
| run_actionet | normalize | 0.287 | 1300 | 0.287 | 1300 | 0.286 | 1300 |
| run_actionet | reduce_kernel | 7.671 | 2150 | 5.043 | 2151 | 4.391 | 2152 |
| run_actionet | run_actionet | 197.805 | 194 | 71.059 | 263 | 30.118 | 470 |
| run_actionet | total | 205.762 | 3644 | 76.389 | 3714 | 34.796 | 3922 |
| run_actionet_backed | normalize | 1.017 | 1349 | 1.025 | 1378 | 1.034 | 1344 |
| run_actionet_backed | reduce_kernel | 22.644 | 653 | 8.610 | 354 | 6.158 | 817 |
| run_actionet_backed | run_actionet | 203.504 | 814 | 74.280 | 49 | 36.362 | 732 |
| run_actionet_backed | total | 227.165 | 1675 | 83.914 | 1771 | 43.555 | 1787 |

## scale_200k

200000 cells x 31728 genes, nnz=519450130; prerequisite cache built at threads=all on 2026-12-01T00:39:44Z.

| step | variant | t=1 wall s | t=1 dRSS MB | t=4 wall s | t=4 dRSS MB | t=all wall s | t=all dRSS MB |
|---|---|---|---|---|---|---|---|
| reduce_kernel | normalize | 2.332 | 10389 | 2.454 | 10389 | 2.436 | 10389 |
| reduce_kernel | irlb | 69.472 | 7013 | 47.994 | 10347 | 41.887 | 10170 |
| reduce_kernel | halko | 219.495 | 9975 | 219.440 | 9871 | 210.109 | 11887 |
| reduce_kernel_backed | normalize | 8.236 | 2773 | 7.103 | 2795 | 6.971 | 2847 |
| reduce_kernel_backed | reduce_auto | 181.810 | 783 | 68.072 | 785 | 47.640 | 784 |
| run_action | default | 1218.017 | 3636 | 490.441 | 3501 | 212.854 | 4530 |
| build_network | kstar | 987.814 | 7421 | 333.700 | 6282 | 149.145 | 9748 |
| build_network | knn30 | 153.631 | 898 | 53.129 | 934 | 22.809 | 995 |
| centrality | local_coreness | 4.296 | 6039 | 4.501 | 6042 | 4.264 | 6039 |
| diffusion | pagerank | 23.683 | 11633 | 12.659 | 11635 | 10.138 | 11649 |
| layout | 2d | 261.107 | 11993 | 101.440 | 11993 | 40.562 | 12006 |
| layout | 3d | 150.058 | 11911 | 58.458 | 11905 | 23.866 | 11913 |
| colors | layout3d | 0.012 | 25 | 0.012 | 25 | 0.011 | 25 |
| batch_correction | vanilla | 23.384 | 7598 | 25.134 | 7904 | 24.023 | 9748 |
| batch_correction | grouped | 32.562 | 10150 | 34.279 | 8035 | 32.014 | 10439 |
| imputation | specificity | 28.125 | 10184 | 20.647 | 9931 | 17.237 | 11366 |
| imputation | diffusion | 16.311 | 6181 | 6.046 | 6185 | 4.285 | 6202 |
| imputation | pca | 23.088 | 6391 | 8.138 | 6389 | 5.430 | 6414 |
| imputation | archetypes | 0.026 | 3 | 0.021 | 3 | 0.021 | 2 |
| subset_backed | obs5 | 3.505 | 187 | 3.437 | 179 | 3.259 | 177 |
| subset_backed | obs50 | 5.946 | 265 | 5.423 | 229 | 5.318 | 252 |
| subset_backed | var50 | 7.905 | 386 | 7.878 | 401 | 7.525 | 413 |
| run_actionet | normalize | 2.518 | 10392 | 2.440 | 10389 | 2.417 | 10389 |
| run_actionet | reduce_kernel | 66.541 | 0 | 45.390 | 429 | 38.384 | 5217 |
| run_actionet | run_actionet | 2689.105 | 8102 | 997.764 | 11445 | 458.438 | 5050 |
| run_actionet | total | 2758.163 | 10392 | 1045.594 | 15708 | 499.239 | 15606 |
| run_actionet_backed | normalize | 8.000 | 2785 | 7.880 | 2804 | 7.162 | 2779 |
| run_actionet_backed | reduce_kernel | 181.630 | 784 | 68.197 | 788 | 46.995 | 784 |
| run_actionet_backed | run_actionet | 2611.587 | 15712 | 931.358 | 15705 | 460.762 | 17324 |
| run_actionet_backed | total | 2801.216 | 16869 | 1007.434 | 16859 | 514.918 | 18468 |
