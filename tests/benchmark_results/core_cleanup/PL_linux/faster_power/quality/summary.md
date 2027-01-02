# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-02T03:59:49Z. actionet-python `88a04fed6c0c941b96819f713f9352d87f8984fc`, libactionet `05ce89ca4de3cd8e1fe49f95db95c2934fdd9a6d`, INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz, 48 logical CPUs.

Runs: 27 (ok: 27).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 4 | 3 | 0.2531 ± 0.0003 | 0.9958 ± 0.0002 | 0.9638 ± 0.0001 | 0.079 ± 0.037 | 1.11 ± 0.03 | 18 ± 0 |
| small_full | actionet | 2D | 16 | 3 | 0.2531 ± 0.0003 | 0.9958 ± 0.0002 | 0.9638 ± 0.0001 | 0.079 ± 0.037 | 0.34 ± 0.00 | 18 ± 0 |
| small_full | actionet | 2D | 48 | 3 | 0.2531 ± 0.0003 | 0.9958 ± 0.0002 | 0.9638 ± 0.0001 | 0.079 ± 0.037 | 0.30 ± 0.00 | 19 ± 0 |
| small_full | actionet | 3D | 4 | 3 | 0.3653 ± 0.0013 | 0.9960 ± 0.0001 | 0.9789 ± 0.0001 | 0.101 ± 0.015 | 0.64 ± 0.01 | 15 ± 0 |
| small_full | actionet | 3D | 16 | 3 | 0.3653 ± 0.0013 | 0.9960 ± 0.0001 | 0.9789 ± 0.0001 | 0.101 ± 0.015 | 0.20 ± 0.00 | 15 ± 0 |
| small_full | actionet | 3D | 48 | 3 | 0.3653 ± 0.0013 | 0.9960 ± 0.0001 | 0.9789 ± 0.0001 | 0.101 ± 0.015 | 0.24 ± 0.11 | 15 ± 0 |
| scale_subset_25k | actionet | 2D | 4 | 3 | 0.1484 ± 0.0007 | 0.9943 ± 0.0006 | 0.9743 ± 0.0002 | 0.088 ± 0.014 | 7.58 ± 0.03 | 108 ± 0 |
| scale_subset_25k | actionet | 2D | 16 | 3 | 0.1484 ± 0.0007 | 0.9943 ± 0.0006 | 0.9743 ± 0.0002 | 0.088 ± 0.014 | 2.07 ± 0.04 | 109 ± 0 |
| scale_subset_25k | actionet | 2D | 48 | 3 | 0.1484 ± 0.0007 | 0.9943 ± 0.0006 | 0.9743 ± 0.0002 | 0.088 ± 0.014 | 1.35 ± 0.01 | 109 ± 0 |
| scale_subset_25k | actionet | 3D | 4 | 3 | 0.2388 ± 0.0007 | 0.9972 ± 0.0002 | 0.9846 ± 0.0000 | 0.097 ± 0.031 | 4.30 ± 0.05 | 107 ± 0 |
| scale_subset_25k | actionet | 3D | 16 | 3 | 0.2388 ± 0.0007 | 0.9972 ± 0.0002 | 0.9846 ± 0.0000 | 0.097 ± 0.031 | 1.17 ± 0.02 | 107 ± 0 |
| scale_subset_25k | actionet | 3D | 48 | 3 | 0.2388 ± 0.0007 | 0.9972 ± 0.0002 | 0.9846 ± 0.0000 | 0.097 ± 0.031 | 0.76 ± 0.01 | 107 ± 0 |
| scale_subset_200k | actionet | 2D | 4 | 3 | 0.0423 ± 0.0001 | 0.9605 ± 0.0006 | 0.9486 ± 0.0003 | 0.019 ± 0.002 | 151.66 ± 0.31 | 1812 ± 0 |
| scale_subset_200k | actionet | 2D | 16 | 3 | 0.0423 ± 0.0001 | 0.9605 ± 0.0006 | 0.9486 ± 0.0003 | 0.019 ± 0.002 | 38.58 ± 0.77 | 1813 ± 0 |
| scale_subset_200k | actionet | 2D | 48 | 3 | 0.0423 ± 0.0001 | 0.9605 ± 0.0006 | 0.9486 ± 0.0003 | 0.019 ± 0.002 | 22.27 ± 0.47 | 1813 ± 0 |
| scale_subset_200k | actionet | 3D | 4 | 3 | 0.1091 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.024 ± 0.004 | 105.16 ± 1.03 | 1812 ± 0 |
| scale_subset_200k | actionet | 3D | 16 | 3 | 0.1091 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.024 ± 0.004 | 26.74 ± 0.24 | 1812 ± 0 |
| scale_subset_200k | actionet | 3D | 48 | 3 | 0.1091 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.024 ± 0.004 | 15.62 ± 0.43 | 1812 ± 0 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 4,16,48 | 9 | 0.2531 ± 0.0003 | 0.9958 ± 0.0002 | 0.9638 ± 0.0001 |
| small_full | actionet | 3D | 4,16,48 | 9 | 0.3653 ± 0.0011 | 0.9960 ± 0.0001 | 0.9789 ± 0.0000 |
| scale_subset_25k | actionet | 2D | 4,16,48 | 9 | 0.1484 ± 0.0006 | 0.9943 ± 0.0005 | 0.9743 ± 0.0001 |
| scale_subset_25k | actionet | 3D | 4,16,48 | 9 | 0.2388 ± 0.0006 | 0.9972 ± 0.0002 | 0.9846 ± 0.0000 |
| scale_subset_200k | actionet | 2D | 4,16,48 | 9 | 0.0423 ± 0.0001 | 0.9605 ± 0.0005 | 0.9486 ± 0.0003 |
| scale_subset_200k | actionet | 3D | 4,16,48 | 9 | 0.1091 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| small_full | actionet | 0 | 2D | 4,16,48 | yes |  |
| small_full | actionet | 0 | 3D | 4,16,48 | yes |  |
| small_full | actionet | 1 | 2D | 4,16,48 | yes |  |
| small_full | actionet | 1 | 3D | 4,16,48 | yes |  |
| small_full | actionet | 2 | 2D | 4,16,48 | yes |  |
| small_full | actionet | 2 | 3D | 4,16,48 | yes |  |
| scale_subset_25k | actionet | 0 | 2D | 4,16,48 | yes |  |
| scale_subset_25k | actionet | 0 | 3D | 4,16,48 | yes |  |
| scale_subset_25k | actionet | 1 | 2D | 4,16,48 | yes |  |
| scale_subset_25k | actionet | 1 | 3D | 4,16,48 | yes |  |
| scale_subset_25k | actionet | 2 | 2D | 4,16,48 | yes |  |
| scale_subset_25k | actionet | 2 | 3D | 4,16,48 | yes |  |
| scale_subset_200k | actionet | 0 | 2D | 4,16,48 | yes |  |
| scale_subset_200k | actionet | 0 | 3D | 4,16,48 | yes |  |
| scale_subset_200k | actionet | 1 | 2D | 4,16,48 | yes |  |
| scale_subset_200k | actionet | 1 | 3D | 4,16,48 | yes |  |
| scale_subset_200k | actionet | 2 | 2D | 4,16,48 | yes |  |
| scale_subset_200k | actionet | 2 | 3D | 4,16,48 | yes |  |

## Interleaved timing (`timing`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 2 | 29.32, 29.67 | 29.50 | 108 | 0.0 | - |
| scale_subset_25k | 1 | 2D | uwot | 2 | 32.54, 32.67 | 32.60 | 488 | 0.0 | - |
| scale_subset_25k | 1 | 3D | actionet | 2 | 16.13, 16.51 | 16.32 | 107 | 0.0 | - |
| scale_subset_25k | 1 | 3D | uwot | 2 | 19.37, 19.41 | 19.39 | 472 | 0.0 | - |
| scale_subset_25k | 16 | 2D | actionet | 2 | 2.06, 2.04 | 2.05 | 109 | 0.0 | yes (quality run) |
| scale_subset_25k | 16 | 2D | uwot | 2 | 2.95, 2.94 | 2.95 | 488 | 0.0 | - |
| scale_subset_25k | 16 | 3D | actionet | 2 | 1.19, 1.15 | 1.17 | 107 | 0.0 | yes (quality run) |
| scale_subset_25k | 16 | 3D | uwot | 2 | 1.86, 1.96 | 1.91 | 472 | 0.0 | - |
| scale_subset_25k | 48 | 2D | actionet | 2 | 1.35, 1.36 | 1.35 | 109 | 0.0 | yes (quality run) |
| scale_subset_25k | 48 | 2D | uwot | 2 | 1.87, 1.91 | 1.89 | 489 | 0.0 | - |
| scale_subset_25k | 48 | 3D | actionet | 2 | 0.79, 0.77 | 0.78 | 107 | 0.0 | yes (quality run) |
| scale_subset_25k | 48 | 3D | uwot | 2 | 1.26, 1.40 | 1.33 | 472 | 0.0 | - |
| scale_subset_200k | 1 | 2D | actionet | 2 | 595.20, 622.23 | 608.72 | 1812 | 0.0 | - |
| scale_subset_200k | 1 | 2D | uwot | 2 | 750.36, 717.43 | 733.90 | 8166 | 0.0 | - |
| scale_subset_200k | 1 | 3D | actionet | 2 | 417.36, 427.71 | 422.54 | 1812 | 0.0 | - |
| scale_subset_200k | 1 | 3D | uwot | 2 | 526.98, 521.61 | 524.29 | 8135 | 0.0 | - |
| scale_subset_200k | 16 | 2D | actionet | 2 | 39.88, 39.95 | 39.91 | 1813 | 0.1 | yes (quality run) |
| scale_subset_200k | 16 | 2D | uwot | 2 | 65.61, 70.30 | 67.95 | 8168 | 0.0 | - |
| scale_subset_200k | 16 | 3D | actionet | 2 | 27.65, 28.00 | 27.83 | 1812 | 0.1 | yes (quality run) |
| scale_subset_200k | 16 | 3D | uwot | 2 | 51.43, 49.88 | 50.65 | 8136 | 0.0 | - |
| scale_subset_200k | 48 | 2D | actionet | 2 | 22.37, 22.01 | 22.19 | 1813 | 0.0 | yes (quality run) |
| scale_subset_200k | 48 | 2D | uwot | 2 | 41.95, 40.29 | 41.12 | 8167 | 0.0 | - |
| scale_subset_200k | 48 | 3D | actionet | 2 | 15.38, 15.29 | 15.33 | 1812 | 0.0 | yes (quality run) |
| scale_subset_200k | 48 | 3D | uwot | 2 | 31.50, 31.29 | 31.40 | 8134 | 0.0 | - |

| dataset | threads | dims | arm | uwot median s | median s | ratio | no slower than uwot | uwot dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 32.60 | 29.50 | 0.90 | yes | 488 | 108 |
| scale_subset_25k | 1 | 3D | actionet | 19.39 | 16.32 | 0.84 | yes | 472 | 107 |
| scale_subset_25k | 16 | 2D | actionet | 2.95 | 2.05 | 0.69 | yes | 488 | 109 |
| scale_subset_25k | 16 | 3D | actionet | 1.91 | 1.17 | 0.61 | yes | 472 | 107 |
| scale_subset_25k | 48 | 2D | actionet | 1.89 | 1.35 | 0.72 | yes | 489 | 109 |
| scale_subset_25k | 48 | 3D | actionet | 1.33 | 0.78 | 0.58 | yes | 472 | 107 |
| scale_subset_200k | 1 | 2D | actionet | 733.90 | 608.72 | 0.83 | yes | 8166 | 1812 |
| scale_subset_200k | 1 | 3D | actionet | 524.29 | 422.54 | 0.81 | yes | 8135 | 1812 |
| scale_subset_200k | 16 | 2D | actionet | 67.95 | 39.91 | 0.59 | yes | 8168 | 1813 |
| scale_subset_200k | 16 | 3D | actionet | 50.65 | 27.83 | 0.55 | yes | 8136 | 1812 |
| scale_subset_200k | 48 | 2D | actionet | 41.12 | 22.19 | 0.54 | yes | 8167 | 1813 |
| scale_subset_200k | 48 | 3D | actionet | 31.40 | 15.33 | 0.49 | yes | 8134 | 1812 |

Pairs: 12 attempts, 0 repeated because of external load.
