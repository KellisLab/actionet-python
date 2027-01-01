# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T06:26:59Z. actionet-python `75b5ee163fb10c8cc150d40fd6ae327a56826c75`, libactionet `4c268ae31fc82940ca3c9949bc2ba4614dbafe52`, Apple M4 Pro, 14 logical CPUs.

Runs: 0 ().

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|

## Interleaved timing (`timing_200k`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | 14 | 2D | actionet_adam | 2 | 25.71, 25.43 | 25.57 | 1812 | 0.5 | - |
| scale_subset_200k | 14 | 2D | actionet_sgd | 2 | 25.85, 25.82 | 25.83 | 1811 | 0.6 | - |
| scale_subset_200k | 14 | 2D | uwot_adam | 2 | 40.71, 37.81 | 39.26 | 11757 | 0.8 | - |
| scale_subset_200k | 14 | 2D | uwot_sgd | 2 | 41.54, 40.90 | 41.22 | 11759 | 0.6 | - |
| scale_subset_200k | 14 | 3D | actionet_adam | 2 | 14.82, 14.85 | 14.84 | 5 | 0.5 | - |
| scale_subset_200k | 14 | 3D | actionet_sgd | 2 | 14.85, 14.84 | 14.84 | 0 | 0.6 | - |
| scale_subset_200k | 14 | 3D | uwot_adam | 2 | 23.90, 23.47 | 23.68 | 1829 | 0.8 | - |
| scale_subset_200k | 14 | 3D | uwot_sgd | 2 | 23.57, 23.86 | 23.71 | 1831 | 0.6 | - |

| dataset | threads | dims | arm | uwot_adam median s | median s | ratio | no slower than uwot_adam | uwot_adam dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | 14 | 2D | actionet_adam | 39.26 | 25.57 | 0.65 | yes | 11757 | 1812 |
| scale_subset_200k | 14 | 2D | actionet_sgd | 39.26 | 25.83 | 0.66 | yes | 11757 | 1811 |
| scale_subset_200k | 14 | 2D | uwot_sgd | 39.26 | 41.22 | 1.05 | NO | 11757 | 11759 |
| scale_subset_200k | 14 | 3D | actionet_adam | 23.68 | 14.84 | 0.63 | yes | 1829 | 5 |
| scale_subset_200k | 14 | 3D | actionet_sgd | 23.68 | 14.84 | 0.63 | yes | 1829 | 0 |
| scale_subset_200k | 14 | 3D | uwot_sgd | 23.68 | 23.71 | 1.00 | NO | 1829 | 1831 |

Pairs: 2 attempts, 0 repeated because of external load.

## Interleaved timing (`timing_25k`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet_adam | 2 | 12.19, 12.15 | 12.17 | 108 | 0.7 | - |
| scale_subset_25k | 1 | 2D | actionet_sgd | 2 | 12.15, 12.15 | 12.15 | 108 | 0.6 | - |
| scale_subset_25k | 1 | 2D | uwot_adam | 2 | 14.22, 14.20 | 14.21 | 698 | 0.9 | - |
| scale_subset_25k | 1 | 2D | uwot_sgd | 2 | 14.22, 14.17 | 14.20 | 697 | 0.6 | - |
| scale_subset_25k | 1 | 3D | actionet_adam | 2 | 6.86, 6.86 | 6.86 | 1 | 0.7 | - |
| scale_subset_25k | 1 | 3D | actionet_sgd | 2 | 6.87, 6.86 | 6.86 | 0 | 0.6 | - |
| scale_subset_25k | 1 | 3D | uwot_adam | 2 | 8.04, 8.01 | 8.03 | 2 | 0.9 | - |
| scale_subset_25k | 1 | 3D | uwot_sgd | 2 | 8.04, 8.03 | 8.03 | 2 | 0.6 | - |
| scale_subset_25k | 14 | 2D | actionet_adam | 2 | 1.26, 1.28 | 1.27 | 109 | 0.8 | - |
| scale_subset_25k | 14 | 2D | actionet_sgd | 2 | 1.32, 1.31 | 1.31 | 108 | 1.0 | - |
| scale_subset_25k | 14 | 2D | uwot_adam | 2 | 2.45, 2.45 | 2.45 | 698 | 0.9 | - |
| scale_subset_25k | 14 | 2D | uwot_sgd | 2 | 2.29, 2.45 | 2.37 | 698 | 0.8 | - |
| scale_subset_25k | 14 | 3D | actionet_adam | 2 | 0.72, 0.73 | 0.72 | 1 | 0.8 | - |
| scale_subset_25k | 14 | 3D | actionet_sgd | 2 | 0.72, 0.73 | 0.73 | 0 | 1.0 | - |
| scale_subset_25k | 14 | 3D | uwot_adam | 2 | 1.38, 1.43 | 1.40 | 2 | 0.9 | - |
| scale_subset_25k | 14 | 3D | uwot_sgd | 2 | 1.25, 1.37 | 1.31 | 2 | 0.8 | - |

| dataset | threads | dims | arm | uwot_adam median s | median s | ratio | no slower than uwot_adam | uwot_adam dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet_adam | 14.21 | 12.17 | 0.86 | yes | 698 | 108 |
| scale_subset_25k | 1 | 2D | actionet_sgd | 14.21 | 12.15 | 0.85 | yes | 698 | 108 |
| scale_subset_25k | 1 | 2D | uwot_sgd | 14.21 | 14.20 | 1.00 | yes | 698 | 697 |
| scale_subset_25k | 1 | 3D | actionet_adam | 8.03 | 6.86 | 0.85 | yes | 2 | 1 |
| scale_subset_25k | 1 | 3D | actionet_sgd | 8.03 | 6.86 | 0.85 | yes | 2 | 0 |
| scale_subset_25k | 1 | 3D | uwot_sgd | 8.03 | 8.03 | 1.00 | NO | 2 | 2 |
| scale_subset_25k | 14 | 2D | actionet_adam | 2.45 | 1.27 | 0.52 | yes | 698 | 109 |
| scale_subset_25k | 14 | 2D | actionet_sgd | 2.45 | 1.31 | 0.54 | yes | 698 | 108 |
| scale_subset_25k | 14 | 2D | uwot_sgd | 2.45 | 2.37 | 0.97 | yes | 698 | 698 |
| scale_subset_25k | 14 | 3D | actionet_adam | 1.40 | 0.72 | 0.52 | yes | 2 | 1 |
| scale_subset_25k | 14 | 3D | actionet_sgd | 1.40 | 0.73 | 0.52 | yes | 2 | 0 |
| scale_subset_25k | 14 | 3D | uwot_sgd | 1.40 | 1.31 | 0.93 | yes | 2 | 2 |

Pairs: 4 attempts, 0 repeated because of external load.
