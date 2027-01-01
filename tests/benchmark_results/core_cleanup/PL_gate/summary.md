# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T05:29:22Z. actionet-python `ce7c686bbf68d51d0e43e9471cd4a55390038e61`, libactionet `30586c10ef79bc42725cf1526bc683446a7764bb`, Apple M4 Pro, 14 logical CPUs.

Runs: 27 (ok: 27).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 1 | 3 | 0.2524 ± 0.0009 | 0.9960 ± 0.0003 | 0.9635 ± 0.0002 | 0.108 ± 0.006 | 1.75 ± 0.00 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 1 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 2.20 ± 0.05 | 110 ± 0 |
| small_full | actionet | 2D | 4 | 3 | 0.2524 ± 0.0009 | 0.9960 ± 0.0003 | 0.9635 ± 0.0002 | 0.108 ± 0.006 | 0.48 ± 0.00 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 4 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.77 ± 0.10 | 110 ± 0 |
| small_full | actionet | 2D | 14 | 3 | 0.2524 ± 0.0009 | 0.9960 ± 0.0003 | 0.9635 ± 0.0002 | 0.108 ± 0.006 | 0.23 ± 0.02 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 14 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.51 ± 0.02 | 111 ± 0 |
| small_full | actionet | 3D | 1 | 3 | 0.3650 ± 0.0011 | 0.9960 ± 0.0002 | 0.9789 ± 0.0001 | 0.183 ± 0.008 | 0.97 ± 0.00 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 1 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 1.23 ± 0.01 | 0 ± 0 |
| small_full | actionet | 3D | 4 | 3 | 0.3650 ± 0.0011 | 0.9960 ± 0.0002 | 0.9789 ± 0.0001 | 0.183 ± 0.008 | 0.27 ± 0.00 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 4 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.47 ± 0.04 | 0 ± 0 |
| small_full | actionet | 3D | 14 | 3 | 0.3650 ± 0.0011 | 0.9960 ± 0.0002 | 0.9789 ± 0.0001 | 0.183 ± 0.008 | 0.12 ± 0.00 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 14 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.30 ± 0.01 | 0 ± 0 |
| scale_subset_25k | actionet | 2D | 1 | 3 | 0.1483 ± 0.0007 | 0.9937 ± 0.0004 | 0.9741 ± 0.0003 | 0.047 ± 0.028 | 12.35 ± 0.05 | 108 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 1 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 16.31 ± 2.65 | 697 ± 0 |
| scale_subset_25k | actionet | 2D | 4 | 3 | 0.1483 ± 0.0007 | 0.9937 ± 0.0004 | 0.9741 ± 0.0003 | 0.047 ± 0.028 | 3.20 ± 0.02 | 108 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 4 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 5.54 ± 0.13 | 697 ± 0 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.1483 ± 0.0007 | 0.9937 ± 0.0004 | 0.9741 ± 0.0003 | 0.047 ± 0.028 | 1.36 ± 0.04 | 109 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 14 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 3.71 ± 1.68 | 698 ± 0 |
| scale_subset_25k | actionet | 3D | 1 | 3 | 0.2377 ± 0.0007 | 0.9971 ± 0.0000 | 0.9846 ± 0.0000 | 0.064 ± 0.033 | 6.95 ± 0.05 | 0 ± 1 |
| scale_subset_25k | uwot (ref) | 3D | 1 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 8.39 ± 0.15 | 2 ± 1 |
| scale_subset_25k | actionet | 3D | 4 | 3 | 0.2377 ± 0.0007 | 0.9971 ± 0.0000 | 0.9846 ± 0.0000 | 0.064 ± 0.033 | 1.82 ± 0.03 | 1 ± 1 |
| scale_subset_25k | uwot (ref) | 3D | 4 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 3.16 ± 0.05 | 2 ± 1 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.2377 ± 0.0007 | 0.9971 ± 0.0000 | 0.9846 ± 0.0000 | 0.064 ± 0.033 | 0.79 ± 0.05 | 0 ± 1 |
| scale_subset_25k | uwot (ref) | 3D | 14 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 2.48 ± 0.77 | 2 ± 1 |
| scale_subset_200k | actionet | 2D | 1 | 3 | 0.0418 ± 0.0004 | 0.9602 ± 0.0010 | 0.9486 ± 0.0005 | 0.016 ± 0.001 | 256.14 ± 52.61 | 1809 ± 2 |
| scale_subset_200k | uwot (ref) | 2D | 1 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 262.65 ± 5.70 | 11746 ± 2 |
| scale_subset_200k | actionet | 2D | 4 | 3 | 0.0418 ± 0.0004 | 0.9602 ± 0.0010 | 0.9486 ± 0.0005 | 0.016 ± 0.001 | 59.96 ± 0.17 | 1812 ± 0 |
| scale_subset_200k | uwot (ref) | 2D | 4 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 92.48 ± 17.23 | 11750 ± 1 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0418 ± 0.0004 | 0.9602 ± 0.0010 | 0.9486 ± 0.0005 | 0.016 ± 0.001 | 32.71 ± 0.12 | 1813 ± 2 |
| scale_subset_200k | uwot (ref) | 2D | 14 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 46.63 ± 1.51 | 11761 ± 0 |
| scale_subset_200k | actionet | 3D | 1 | 3 | 0.1089 ± 0.0003 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 | 0.023 ± 0.000 | 154.36 ± 46.75 | 684 ± 1176 |
| scale_subset_200k | uwot (ref) | 3D | 1 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 148.12 ± 1.96 | 2487 ± 3320 |
| scale_subset_200k | actionet | 3D | 4 | 3 | 0.1089 ± 0.0003 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 | 0.023 ± 0.000 | 34.41 ± 0.37 | 5 ± 1 |
| scale_subset_200k | uwot (ref) | 3D | 4 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 55.32 ± 5.29 | 12 ± 4 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.1089 ± 0.0003 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 | 0.023 ± 0.000 | 18.65 ± 0.29 | 5 ± 0 |
| scale_subset_200k | uwot (ref) | 3D | 14 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 27.32 ± 1.27 | 1312 ± 2257 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 1,4,14 | 9 | 0.2524 ± 0.0008 | 0.9960 ± 0.0003 | 0.9635 ± 0.0002 |
| small_full | uwot (ref) | 2D | 1,4,14 | 9 | 0.2529 ± 0.0016 | 0.9957 ± 0.0002 | 0.9640 ± 0.0002 |
| small_full | actionet | 3D | 1,4,14 | 9 | 0.3650 ± 0.0009 | 0.9960 ± 0.0002 | 0.9789 ± 0.0001 |
| small_full | uwot (ref) | 3D | 1,4,14 | 9 | 0.3627 ± 0.0005 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 |
| scale_subset_25k | actionet | 2D | 1,4,14 | 9 | 0.1483 ± 0.0006 | 0.9937 ± 0.0004 | 0.9741 ± 0.0002 |
| scale_subset_25k | uwot (ref) | 2D | 1,4,14 | 9 | 0.1489 ± 0.0010 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 |
| scale_subset_25k | actionet | 3D | 1,4,14 | 9 | 0.2377 ± 0.0006 | 0.9971 ± 0.0000 | 0.9846 ± 0.0000 |
| scale_subset_25k | uwot (ref) | 3D | 1,4,14 | 9 | 0.2360 ± 0.0010 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 |
| scale_subset_200k | actionet | 2D | 1,4,14 | 9 | 0.0418 ± 0.0003 | 0.9602 ± 0.0009 | 0.9486 ± 0.0004 |
| scale_subset_200k | uwot (ref) | 2D | 1,4,14 | 9 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 |
| scale_subset_200k | actionet | 3D | 1,4,14 | 9 | 0.1089 ± 0.0003 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 |
| scale_subset_200k | uwot (ref) | 3D | 1,4,14 | 9 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| small_full | actionet | 0 | 2D | 1,4,14 | yes |  |
| small_full | actionet | 0 | 3D | 1,4,14 | yes |  |
| small_full | actionet | 1 | 2D | 1,4,14 | yes |  |
| small_full | actionet | 1 | 3D | 1,4,14 | yes |  |
| small_full | actionet | 2 | 2D | 1,4,14 | yes |  |
| small_full | actionet | 2 | 3D | 1,4,14 | yes |  |
| scale_subset_25k | actionet | 0 | 2D | 1,4,14 | yes |  |
| scale_subset_25k | actionet | 0 | 3D | 1,4,14 | yes |  |
| scale_subset_25k | actionet | 1 | 2D | 1,4,14 | yes |  |
| scale_subset_25k | actionet | 1 | 3D | 1,4,14 | yes |  |
| scale_subset_25k | actionet | 2 | 2D | 1,4,14 | yes |  |
| scale_subset_25k | actionet | 2 | 3D | 1,4,14 | yes |  |
| scale_subset_200k | actionet | 0 | 2D | 1,4,14 | yes |  |
| scale_subset_200k | actionet | 0 | 3D | 1,4,14 | yes |  |
| scale_subset_200k | actionet | 1 | 2D | 1,4,14 | yes |  |
| scale_subset_200k | actionet | 1 | 3D | 1,4,14 | yes |  |
| scale_subset_200k | actionet | 2 | 2D | 1,4,14 | yes |  |
| scale_subset_200k | actionet | 2 | 3D | 1,4,14 | yes |  |

## PL.5 checks against uwot

Quality: new mean >= uwot mean - margin, margin = max(0.01, 2 x uwot's sd); slack = new mean - (uwot mean - margin). Pooled over thread counts and seeds.

| dataset | dims | engine | metric | uwot | new | new - uwot | margin | slack | pass |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | actionet | neighborhood_preservation | 0.2529 ± 0.0016 | 0.2524 | -0.0006 | 0.0100 | +0.0094 | yes |
| small_full | 2D | actionet | label_purity | 0.9957 ± 0.0002 | 0.9960 | +0.0002 | 0.0100 | +0.0102 | yes |
| small_full | 2D | actionet | trustworthiness | 0.9640 ± 0.0002 | 0.9635 | -0.0005 | 0.0100 | +0.0095 | yes |
| small_full | 3D | actionet | neighborhood_preservation | 0.3627 ± 0.0005 | 0.3650 | +0.0023 | 0.0100 | +0.0123 | yes |
| small_full | 3D | actionet | label_purity | 0.9961 ± 0.0002 | 0.9960 | -0.0001 | 0.0100 | +0.0099 | yes |
| small_full | 3D | actionet | trustworthiness | 0.9788 ± 0.0001 | 0.9789 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_25k | 2D | actionet | neighborhood_preservation | 0.1489 ± 0.0010 | 0.1483 | -0.0006 | 0.0100 | +0.0094 | yes |
| scale_subset_25k | 2D | actionet | label_purity | 0.9938 ± 0.0004 | 0.9937 | -0.0002 | 0.0100 | +0.0098 | yes |
| scale_subset_25k | 2D | actionet | trustworthiness | 0.9740 ± 0.0001 | 0.9741 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_25k | 3D | actionet | neighborhood_preservation | 0.2360 ± 0.0010 | 0.2377 | +0.0017 | 0.0100 | +0.0117 | yes |
| scale_subset_25k | 3D | actionet | label_purity | 0.9973 ± 0.0002 | 0.9971 | -0.0002 | 0.0100 | +0.0098 | yes |
| scale_subset_25k | 3D | actionet | trustworthiness | 0.9846 ± 0.0000 | 0.9846 | +0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_200k | 2D | actionet | neighborhood_preservation | 0.0418 ± 0.0001 | 0.0418 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_200k | 2D | actionet | label_purity | 0.9597 ± 0.0002 | 0.9602 | +0.0005 | 0.0100 | +0.0105 | yes |
| scale_subset_200k | 2D | actionet | trustworthiness | 0.9483 ± 0.0003 | 0.9486 | +0.0002 | 0.0100 | +0.0102 | yes |
| scale_subset_200k | 3D | actionet | neighborhood_preservation | 0.1084 ± 0.0002 | 0.1089 | +0.0006 | 0.0100 | +0.0106 | yes |
| scale_subset_200k | 3D | actionet | label_purity | 0.9981 ± 0.0000 | 0.9982 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_200k | 3D | actionet | trustworthiness | 0.9843 ± 0.0000 | 0.9843 | -0.0000 | 0.0100 | +0.0100 | yes |

18 of 18 quality rows pass; the smallest slack is +0.0094 (scale_subset_25k 2D neighborhood_preservation).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | 1 | actionet | 2.20 | 1.75 | 0.80 | yes | 110 | 18 |
| small_full | 2D | 4 | actionet | 0.77 | 0.48 | 0.63 | yes | 110 | 18 |
| small_full | 2D | 14 | actionet | 0.51 | 0.23 | 0.45 | yes | 111 | 18 |
| small_full | 3D | 1 | actionet | 1.23 | 0.97 | 0.79 | yes | 0 | 0 |
| small_full | 3D | 4 | actionet | 0.47 | 0.27 | 0.57 | yes | 0 | 0 |
| small_full | 3D | 14 | actionet | 0.30 | 0.12 | 0.39 | yes | 0 | 0 |
| scale_subset_25k | 2D | 1 | actionet | 16.31 | 12.35 | 0.76 | yes | 697 | 108 |
| scale_subset_25k | 2D | 4 | actionet | 5.54 | 3.20 | 0.58 | yes | 697 | 108 |
| scale_subset_25k | 2D | 14 | actionet | 3.71 | 1.36 | 0.37 | yes | 698 | 109 |
| scale_subset_25k | 3D | 1 | actionet | 8.39 | 6.95 | 0.83 | yes | 2 | 0 |
| scale_subset_25k | 3D | 4 | actionet | 3.16 | 1.82 | 0.58 | yes | 2 | 1 |
| scale_subset_25k | 3D | 14 | actionet | 2.48 | 0.79 | 0.32 | yes | 2 | 0 |
| scale_subset_200k | 2D | 1 | actionet | 262.65 | 256.14 | 0.98 | yes | 11746 | 1809 |
| scale_subset_200k | 2D | 4 | actionet | 92.48 | 59.96 | 0.65 | yes | 11750 | 1812 |
| scale_subset_200k | 2D | 14 | actionet | 46.63 | 32.71 | 0.70 | yes | 11761 | 1813 |
| scale_subset_200k | 3D | 1 | actionet | 148.12 | 154.36 | 1.04 | NO | 2487 | 684 |
| scale_subset_200k | 3D | 4 | actionet | 55.32 | 34.41 | 0.62 | yes | 12 | 5 |
| scale_subset_200k | 3D | 14 | actionet | 27.32 | 18.65 | 0.68 | yes | 1312 | 5 |

## Inputs shared with the reference

Reference runs: `tests/benchmark_results/core_cleanup/PL_reference` (uwot).

| dataset | reference runs | same inputs (SHA-256) | same metric sample | same k |
|---|---|---|---|---|
| small_full | 9 | yes | yes | yes |
| scale_subset_25k | 9 | yes | yes | yes |
| scale_subset_200k | 9 | yes | yes | yes |

## Interleaved timing (`timing`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 2 | 12.16, 12.16 | 12.16 | 108 | 0.6 | yes (quality run) |
| scale_subset_25k | 1 | 2D | uwot | 2 | 14.06, 14.12 | 14.09 | 697 | 0.6 | yes (reference) |
| scale_subset_25k | 1 | 3D | actionet | 2 | 6.88, 6.87 | 6.87 | 0 | 0.6 | yes (quality run) |
| scale_subset_25k | 1 | 3D | uwot | 2 | 8.00, 8.00 | 8.00 | 3 | 0.6 | yes (reference) |
| scale_subset_25k | 4 | 2D | actionet | 2 | 3.19, 3.19 | 3.19 | 108 | 0.6 | yes (quality run) |
| scale_subset_25k | 4 | 2D | uwot | 2 | 5.54, 5.59 | 5.57 | 698 | 0.6 | yes (reference) |
| scale_subset_25k | 4 | 3D | actionet | 2 | 1.80, 1.80 | 1.80 | 0 | 0.6 | yes (quality run) |
| scale_subset_25k | 4 | 3D | uwot | 2 | 3.20, 3.22 | 3.21 | 3 | 0.6 | yes (reference) |
| scale_subset_25k | 14 | 2D | actionet | 2 | 1.32, 1.40 | 1.36 | 109 | 0.4 | yes (quality run) |
| scale_subset_25k | 14 | 2D | uwot | 2 | 2.49, 2.44 | 2.47 | 698 | 0.5 | yes (reference) |
| scale_subset_25k | 14 | 3D | actionet | 2 | 0.74, 0.77 | 0.76 | 1 | 0.4 | yes (quality run) |
| scale_subset_25k | 14 | 3D | uwot | 2 | 1.39, 1.28 | 1.33 | 3 | 0.5 | yes (reference) |
| scale_subset_200k | 1 | 2D | actionet | 2 | 219.99, 220.03 | 220.01 | 1812 | 0.7 | yes (quality run) |
| scale_subset_200k | 1 | 2D | uwot | 2 | 254.54, 254.60 | 254.57 | 11746 | 0.6 | yes (reference) |
| scale_subset_200k | 1 | 3D | actionet | 2 | 124.33, 124.28 | 124.31 | 6 | 0.7 | yes (quality run) |
| scale_subset_200k | 1 | 3D | uwot | 2 | 144.65, 144.99 | 144.82 | 3617 | 0.6 | yes (reference) |
| scale_subset_200k | 4 | 2D | actionet | 2 | 61.76, 60.85 | 61.31 | 1812 | 0.7 | yes (quality run) |
| scale_subset_200k | 4 | 2D | uwot | 2 | 107.50, 107.01 | 107.25 | 11749 | 0.6 | yes (reference) |
| scale_subset_200k | 4 | 3D | actionet | 2 | 33.96, 33.75 | 33.85 | 6 | 0.7 | yes (quality run) |
| scale_subset_200k | 4 | 3D | uwot | 2 | 61.93, 61.03 | 61.48 | 16 | 0.6 | yes (reference) |
| scale_subset_200k | 14 | 2D | actionet | 2 | 25.68, 25.51 | 25.59 | 1812 | 0.6 | yes (quality run) |
| scale_subset_200k | 14 | 2D | uwot | 2 | 39.63, 37.53 | 38.58 | 11762 | 0.5 | yes (reference) |
| scale_subset_200k | 14 | 3D | actionet | 2 | 15.08, 14.72 | 14.90 | 5 | 0.6 | yes (quality run) |
| scale_subset_200k | 14 | 3D | uwot | 2 | 24.02, 22.87 | 23.44 | 14 | 0.5 | yes (reference) |

| dataset | threads | dims | arm | uwot median s | median s | ratio | no slower than uwot | uwot dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 14.09 | 12.16 | 0.86 | yes | 697 | 108 |
| scale_subset_25k | 1 | 3D | actionet | 8.00 | 6.87 | 0.86 | yes | 3 | 0 |
| scale_subset_25k | 4 | 2D | actionet | 5.57 | 3.19 | 0.57 | yes | 698 | 108 |
| scale_subset_25k | 4 | 3D | actionet | 3.21 | 1.80 | 0.56 | yes | 3 | 0 |
| scale_subset_25k | 14 | 2D | actionet | 2.47 | 1.36 | 0.55 | yes | 698 | 109 |
| scale_subset_25k | 14 | 3D | actionet | 1.33 | 0.76 | 0.57 | yes | 3 | 1 |
| scale_subset_200k | 1 | 2D | actionet | 254.57 | 220.01 | 0.86 | yes | 11746 | 1812 |
| scale_subset_200k | 1 | 3D | actionet | 144.82 | 124.31 | 0.86 | yes | 3617 | 6 |
| scale_subset_200k | 4 | 2D | actionet | 107.25 | 61.31 | 0.57 | yes | 11749 | 1812 |
| scale_subset_200k | 4 | 3D | actionet | 61.48 | 33.85 | 0.55 | yes | 16 | 6 |
| scale_subset_200k | 14 | 2D | actionet | 38.58 | 25.59 | 0.66 | yes | 11762 | 1812 |
| scale_subset_200k | 14 | 3D | actionet | 23.44 | 14.90 | 0.64 | yes | 14 | 5 |

Pairs: 12 attempts, 0 repeated because of external load.

## Interleaved timing (`timing_approx_pow`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | approx_pow_false | 2 | 11.87, 11.89 | 11.88 | 108 | 0.6 | - |
| scale_subset_25k | 1 | 2D | approx_pow_true | 2 | 12.10, 12.16 | 12.13 | 108 | 0.6 | yes (quality run) |
| scale_subset_25k | 1 | 3D | approx_pow_false | 2 | 6.74, 6.74 | 6.74 | 1 | 0.6 | - |
| scale_subset_25k | 1 | 3D | approx_pow_true | 2 | 6.85, 6.87 | 6.86 | 0 | 0.6 | yes (quality run) |
| scale_subset_25k | 14 | 2D | approx_pow_false | 2 | 1.22, 1.25 | 1.23 | 109 | 0.5 | - |
| scale_subset_25k | 14 | 2D | approx_pow_true | 2 | 1.24, 1.31 | 1.28 | 109 | 0.7 | yes (quality run) |
| scale_subset_25k | 14 | 3D | approx_pow_false | 2 | 0.69, 0.71 | 0.70 | 1 | 0.5 | - |
| scale_subset_25k | 14 | 3D | approx_pow_true | 2 | 0.70, 0.72 | 0.71 | 1 | 0.7 | yes (quality run) |
| scale_subset_200k | 1 | 2D | approx_pow_false | 2 | 215.44, 215.34 | 215.39 | 1811 | 0.6 | - |
| scale_subset_200k | 1 | 2D | approx_pow_true | 2 | 219.90, 219.84 | 219.87 | 1812 | 0.6 | yes (quality run) |
| scale_subset_200k | 1 | 3D | approx_pow_false | 2 | 122.15, 122.04 | 122.09 | 5 | 0.6 | - |
| scale_subset_200k | 1 | 3D | approx_pow_true | 2 | 124.19, 124.30 | 124.24 | 6 | 0.6 | yes (quality run) |
| scale_subset_200k | 14 | 2D | approx_pow_false | 2 | 25.00, 24.82 | 24.91 | 1811 | 0.6 | - |
| scale_subset_200k | 14 | 2D | approx_pow_true | 2 | 23.60, 23.08 | 23.34 | 1817 | 0.7 | yes (quality run) |
| scale_subset_200k | 14 | 3D | approx_pow_false | 2 | 14.52, 14.30 | 14.41 | 5 | 0.6 | - |
| scale_subset_200k | 14 | 3D | approx_pow_true | 2 | 14.40, 14.16 | 14.28 | 5 | 0.7 | yes (quality run) |

| dataset | threads | dims | arm | approx_pow_true median s | median s | ratio | no slower than approx_pow_true | approx_pow_true dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | approx_pow_false | 12.13 | 11.88 | 0.98 | yes | 108 | 108 |
| scale_subset_25k | 1 | 3D | approx_pow_false | 6.86 | 6.74 | 0.98 | yes | 0 | 1 |
| scale_subset_25k | 14 | 2D | approx_pow_false | 1.28 | 1.23 | 0.96 | yes | 109 | 109 |
| scale_subset_25k | 14 | 3D | approx_pow_false | 0.71 | 0.70 | 0.98 | yes | 1 | 1 |
| scale_subset_200k | 1 | 2D | approx_pow_false | 219.87 | 215.39 | 0.98 | yes | 1812 | 1811 |
| scale_subset_200k | 1 | 3D | approx_pow_false | 124.24 | 122.09 | 0.98 | yes | 6 | 5 |
| scale_subset_200k | 14 | 2D | approx_pow_false | 23.34 | 24.91 | 1.07 | NO | 1817 | 1811 |
| scale_subset_200k | 14 | 3D | approx_pow_false | 14.28 | 14.41 | 1.01 | NO | 5 | 5 |

Pairs: 8 attempts, 0 repeated because of external load.

## Variants (pooled over the seeds run)

Against uwot (in the same variant set, else the uwot reference) with the PL.5 margin, and the default actionet runs (`default`).

| variant | change | engine | dataset | dims | seeds | neighborhood pres. | label purity | trustworthiness | wall s |
|---|---|---|---|---|---|---|---|---|---|
| approx_pow_false | approx_pow=False | actionet | small_full | 2D | 3 | 0.2519 ± 0.0007 (uwot 0.2529; default 0.2524) | 0.9959 ± 0.0004 (uwot 0.9957; default 0.9960) | 0.9635 ± 0.0002 (uwot 0.9640; default 0.9635) | 0.24 ± 0.03 |
| approx_pow_false | approx_pow=False | actionet | small_full | 3D | 3 | 0.3653 ± 0.0005 (uwot 0.3627; default 0.3650) | 0.9961 ± 0.0000 (uwot 0.9961; default 0.9960) | 0.9789 ± 0.0001 (uwot 0.9788; default 0.9789) | 0.14 ± 0.01 |
| approx_pow_false | approx_pow=False | actionet | scale_subset_25k | 2D | 3 | 0.1483 ± 0.0007 (uwot 0.1489; default 0.1483) | 0.9937 ± 0.0003 (uwot 0.9938; default 0.9937) | 0.9741 ± 0.0003 (uwot 0.9740; default 0.9741) | 1.32 ± 0.01 |
| approx_pow_false | approx_pow=False | actionet | scale_subset_25k | 3D | 3 | 0.2382 ± 0.0011 (uwot 0.2360; default 0.2377) | 0.9971 ± 0.0001 (uwot 0.9973; default 0.9971) | 0.9846 ± 0.0000 (uwot 0.9846; default 0.9846) | 0.79 ± 0.03 |
| approx_pow_false | approx_pow=False | actionet | scale_subset_200k | 2D | 3 | 0.0419 ± 0.0004 (uwot 0.0418; default 0.0418) | 0.9602 ± 0.0010 (uwot 0.9597; default 0.9602) | 0.9486 ± 0.0005 (uwot 0.9483; default 0.9486) | 26.35 ± 0.98 |
| approx_pow_false | approx_pow=False | actionet | scale_subset_200k | 3D | 3 | 0.1089 ± 0.0005 (uwot 0.1084; default 0.1089) | 0.9982 ± 0.0000 (uwot 0.9981; default 0.9982) | 0.9843 ± 0.0000 (uwot 0.9843; default 0.9843) | 15.44 ± 0.17 |
| eta1 | ACTIONET_LAYOUT_ATTRACTION_SCALE=1 | actionet | small_full | 2D | 3 | 0.2557 ± 0.0011 (uwot 0.2529; default 0.2524) | 0.9960 ± 0.0002 (uwot 0.9957; default 0.9960) | 0.9671 ± 0.0001 (uwot 0.9640; default 0.9635) | 0.25 ± 0.02 |
| eta1 | ACTIONET_LAYOUT_ATTRACTION_SCALE=1 | actionet | small_full | 3D | 3 | 0.3647 ± 0.0018 (uwot 0.3627; default 0.3650) | 0.9963 ± 0.0001 (uwot 0.9961; default 0.9960) | 0.9790 ± 0.0001 (uwot 0.9788; default 0.9789) | 0.14 ± 0.02 |
| eta1 | ACTIONET_LAYOUT_ATTRACTION_SCALE=1 | actionet | scale_subset_25k | 2D | 3 | 0.1498 ± 0.0006 (uwot 0.1489; default 0.1483) | 0.9903 ± 0.0004 (uwot 0.9938; default 0.9937) | 0.9738 ± 0.0001 (uwot 0.9740; default 0.9741) | 1.39 ± 0.02 |
| eta1 | ACTIONET_LAYOUT_ATTRACTION_SCALE=1 | actionet | scale_subset_25k | 3D | 3 | 0.2355 ± 0.0016 (uwot 0.2360; default 0.2377) | 0.9973 ± 0.0001 (uwot 0.9973; default 0.9971) | 0.9846 ± 0.0006 (uwot 0.9846; default 0.9846) | 0.77 ± 0.00 |
| eta1 | ACTIONET_LAYOUT_ATTRACTION_SCALE=1 | actionet | scale_subset_200k | 2D | 3 | 0.0410 ± 0.0002 (uwot 0.0418; default 0.0418) | 0.9643 ± 0.0006 (uwot 0.9597; default 0.9602) | 0.9503 ± 0.0003 (uwot 0.9483; default 0.9486) | 25.63 ± 0.65 |
| eta1 | ACTIONET_LAYOUT_ATTRACTION_SCALE=1 | actionet | scale_subset_200k | 3D | 3 | 0.1064 ± 0.0007 (uwot 0.1084; default 0.1089) | 0.9983 ± 0.0000 (uwot 0.9981; default 0.9982) | 0.9830 ± 0.0001 (uwot 0.9843; default 0.9843) | 14.92 ± 0.38 |
| largevis | method=largevis | actionet | scale_subset_25k | 2D | 3 | 0.1486 ± 0.0012 (uwot 0.1476; default 0.1483) | 0.9971 ± 0.0001 (uwot 0.9969; default 0.9937) | 0.9805 ± 0.0003 (uwot 0.9805; default 0.9741) | 0.68 ± 0.01 |
| largevis | method=largevis | actionet | scale_subset_25k | 3D | 3 | 0.1739 ± 0.0005 (uwot 0.1716; default 0.2377) | 0.9969 ± 0.0001 (uwot 0.9967; default 0.9971) | 0.9823 ± 0.0001 (uwot 0.9822; default 0.9846) | 0.38 ± 0.00 |
| largevis | method=largevis | uwot | scale_subset_25k | 2D | 3 | 0.1476 ± 0.0016 | 0.9969 ± 0.0004 | 0.9805 ± 0.0002 | 1.89 ± 0.04 |
| largevis | method=largevis | uwot | scale_subset_25k | 3D | 3 | 0.1716 ± 0.0011 | 0.9967 ± 0.0002 | 0.9822 ± 0.0001 | 1.13 ± 0.02 |
| sgd_batch | opt_method=sgd | actionet | small_full | 2D | 3 | 0.0941 ± 0.0009 (uwot 0.2529 FAIL; default 0.2524) | 0.7565 ± 0.0032 (uwot 0.9957 FAIL; default 0.9960) | 0.8347 ± 0.0026 (uwot 0.9640 FAIL; default 0.9635) | 0.26 ± 0.00 |
| sgd_batch | opt_method=sgd | actionet | small_full | 3D | 3 | 0.1198 ± 0.0040 (uwot 0.3627 FAIL; default 0.3650) | 0.9125 ± 0.0076 (uwot 0.9961 FAIL; default 0.9960) | 0.9074 ± 0.0045 (uwot 0.9788 FAIL; default 0.9789) | 0.14 ± 0.02 |
| sgd_batch | opt_method=sgd | actionet | scale_subset_25k | 2D | 3 | 0.0327 ± 0.0005 (uwot 0.1489 FAIL; default 0.1483) | 0.5571 ± 0.0010 (uwot 0.9938 FAIL; default 0.9937) | 0.7075 ± 0.0002 (uwot 0.9740 FAIL; default 0.9741) | 1.39 ± 0.02 |
| sgd_batch | opt_method=sgd | actionet | scale_subset_25k | 3D | 3 | 0.0512 ± 0.0009 (uwot 0.2360 FAIL; default 0.2377) | 0.7752 ± 0.0063 (uwot 0.9973 FAIL; default 0.9971) | 0.8267 ± 0.0017 (uwot 0.9846 FAIL; default 0.9846) | 0.78 ± 0.01 |
| sgd_batch | opt_method=sgd | actionet | scale_subset_200k | 2D | 3 | 0.0077 ± 0.0002 (uwot 0.0418 FAIL; default 0.0418) | 0.4908 ± 0.0012 (uwot 0.9597 FAIL; default 0.9602) | 0.6804 ± 0.0003 (uwot 0.9483 FAIL; default 0.9486) | 26.53 ± 1.01 |
| sgd_batch | opt_method=sgd | actionet | scale_subset_200k | 3D | 3 | 0.0249 ± 0.0003 (uwot 0.1084 FAIL; default 0.1089) | 0.7951 ± 0.0010 (uwot 0.9981 FAIL; default 0.9982) | 0.8246 ± 0.0006 (uwot 0.9843 FAIL; default 0.9843) | 15.55 ± 0.17 |
| sgd_batch_alpha0.0001 | opt_method=sgd, alpha=0.0001 | actionet | scale_subset_25k | 2D | 3 | 0.0360 ± 0.0006 (uwot 0.1489 FAIL; default 0.1483) | 0.5705 ± 0.0008 (uwot 0.9938 FAIL; default 0.9937) | 0.7248 ± 0.0010 (uwot 0.9740 FAIL; default 0.9741) | 1.34 ± 0.01 |
| sgd_batch_alpha0.0001 | opt_method=sgd, alpha=0.0001 | actionet | scale_subset_25k | 3D | 3 | 0.0712 ± 0.0003 (uwot 0.2360 FAIL; default 0.2377) | 0.7440 ± 0.0001 (uwot 0.9973 FAIL; default 0.9971) | 0.8270 ± 0.0007 (uwot 0.9846 FAIL; default 0.9846) | 0.74 ± 0.01 |
| sgd_batch_alpha0.001 | opt_method=sgd, alpha=0.001 | actionet | small_full | 2D | 3 | 0.1606 ± 0.0003 (uwot 0.2529 FAIL; default 0.2524) | 0.8231 ± 0.0002 (uwot 0.9957 FAIL; default 0.9960) | 0.8742 ± 0.0002 (uwot 0.9640 FAIL; default 0.9635) | 0.26 ± 0.01 |
| sgd_batch_alpha0.001 | opt_method=sgd, alpha=0.001 | actionet | small_full | 3D | 3 | 0.2674 ± 0.0011 (uwot 0.3627 FAIL; default 0.3650) | 0.9635 ± 0.0004 (uwot 0.9961 FAIL; default 0.9960) | 0.9499 ± 0.0006 (uwot 0.9788 FAIL; default 0.9789) | 0.14 ± 0.02 |
| sgd_batch_alpha0.001 | opt_method=sgd, alpha=0.001 | actionet | scale_subset_25k | 2D | 3 | 0.0892 ± 0.0007 (uwot 0.1489 FAIL; default 0.1483) | 0.8047 ± 0.0003 (uwot 0.9938 FAIL; default 0.9937) | 0.8498 ± 0.0000 (uwot 0.9740 FAIL; default 0.9741) | 1.36 ± 0.04 |
| sgd_batch_alpha0.001 | opt_method=sgd, alpha=0.001 | actionet | scale_subset_25k | 3D | 3 | 0.1578 ± 0.0005 (uwot 0.2360 FAIL; default 0.2377) | 0.9448 ± 0.0009 (uwot 0.9973 FAIL; default 0.9971) | 0.9457 ± 0.0005 (uwot 0.9846 FAIL; default 0.9846) | 0.79 ± 0.02 |
| sgd_batch_alpha0.001 | opt_method=sgd, alpha=0.001 | actionet | scale_subset_200k | 2D | 3 | 0.0280 ± 0.0002 (uwot 0.0418 FAIL; default 0.0418) | 0.8375 ± 0.0004 (uwot 0.9597 FAIL; default 0.9602) | 0.8849 ± 0.0004 (uwot 0.9483 FAIL; default 0.9486) | 26.57 ± 0.94 |
| sgd_batch_alpha0.001 | opt_method=sgd, alpha=0.001 | actionet | scale_subset_200k | 3D | 3 | 0.0726 ± 0.0003 (uwot 0.1084 FAIL; default 0.1089) | 0.9733 ± 0.0003 (uwot 0.9981 FAIL; default 0.9982) | 0.9590 ± 0.0001 (uwot 0.9843 FAIL; default 0.9843) | 15.53 ± 0.17 |
| sgd_batch_alpha0.01 | opt_method=sgd, alpha=0.01 | actionet | small_full | 2D | 3 | 0.2509 ± 0.0009 (uwot 0.2529; default 0.2524) | 0.9803 ± 0.0004 (uwot 0.9957 FAIL; default 0.9960) | 0.9571 ± 0.0004 (uwot 0.9640; default 0.9635) | 0.25 ± 0.02 |
| sgd_batch_alpha0.01 | opt_method=sgd, alpha=0.01 | actionet | small_full | 3D | 3 | 0.3647 ± 0.0014 (uwot 0.3627; default 0.3650) | 0.9931 ± 0.0005 (uwot 0.9961; default 0.9960) | 0.9758 ± 0.0006 (uwot 0.9788; default 0.9789) | 0.12 ± 0.00 |
| sgd_batch_alpha0.01 | opt_method=sgd, alpha=0.01 | actionet | scale_subset_25k | 2D | 3 | 0.1532 ± 0.0011 (uwot 0.1489; default 0.1483) | 0.9709 ± 0.0025 (uwot 0.9938 FAIL; default 0.9937) | 0.9575 ± 0.0018 (uwot 0.9740 FAIL; default 0.9741) | 1.33 ± 0.01 |
| sgd_batch_alpha0.01 | opt_method=sgd, alpha=0.01 | actionet | scale_subset_25k | 3D | 3 | 0.2247 ± 0.0017 (uwot 0.2360 FAIL; default 0.2377) | 0.9916 ± 0.0007 (uwot 0.9973; default 0.9971) | 0.9810 ± 0.0003 (uwot 0.9846; default 0.9846) | 0.76 ± 0.01 |
| sgd_batch_alpha0.01 | opt_method=sgd, alpha=0.01 | actionet | scale_subset_200k | 2D | 3 | 0.0580 ± 0.0003 (uwot 0.0418; default 0.0418) | 0.9433 ± 0.0014 (uwot 0.9597 FAIL; default 0.9602) | 0.9415 ± 0.0012 (uwot 0.9483; default 0.9486) | 25.01 ± 0.85 |
| sgd_batch_alpha0.01 | opt_method=sgd, alpha=0.01 | actionet | scale_subset_200k | 3D | 3 | 0.0975 ± 0.0004 (uwot 0.1084 FAIL; default 0.1089) | 0.9969 ± 0.0001 (uwot 0.9981; default 0.9982) | 0.9827 ± 0.0001 (uwot 0.9843; default 0.9843) | 14.69 ± 0.84 |
| sgd_batch_alpha0.1 | opt_method=sgd, alpha=0.1 | actionet | scale_subset_25k | 2D | 3 | 0.1025 ± 0.0006 (uwot 0.1489 FAIL; default 0.1483) | 0.7776 ± 0.0024 (uwot 0.9938 FAIL; default 0.9937) | 0.8257 ± 0.0016 (uwot 0.9740 FAIL; default 0.9741) | 1.34 ± 0.02 |
| sgd_batch_alpha0.1 | opt_method=sgd, alpha=0.1 | actionet | scale_subset_25k | 3D | 3 | 0.1336 ± 0.0021 (uwot 0.2360 FAIL; default 0.2377) | 0.9726 ± 0.0003 (uwot 0.9973 FAIL; default 0.9971) | 0.9607 ± 0.0003 (uwot 0.9846 FAIL; default 0.9846) | 0.78 ± 0.02 |
| sgd_inplace | batch=False | actionet | small_full | 2D | 3 | 0.2413 ± 0.0005 (uwot 0.2529 FAIL; default 0.2524) | 0.9959 ± 0.0001 (uwot 0.9957; default 0.9960) | 0.9667 ± 0.0001 (uwot 0.9640; default 0.9635) | 1.06 ± 0.00 |
| sgd_inplace | batch=False | actionet | small_full | 3D | 3 | 0.3254 ± 0.0005 (uwot 0.3627 FAIL; default 0.3650) | 0.9959 ± 0.0003 (uwot 0.9961; default 0.9960) | 0.9780 ± 0.0000 (uwot 0.9788; default 0.9789) | 0.55 ± 0.00 |
| sgd_inplace | batch=False | actionet | scale_subset_25k | 2D | 3 | 0.1384 ± 0.0003 (uwot 0.1489 FAIL; default 0.1483) | 0.9969 ± 0.0001 (uwot 0.9938; default 0.9937) | 0.9764 ± 0.0002 (uwot 0.9740; default 0.9741) | 6.07 ± 0.01 |
| sgd_inplace | batch=False | actionet | scale_subset_25k | 3D | 3 | 0.2036 ± 0.0011 (uwot 0.2360 FAIL; default 0.2377) | 0.9970 ± 0.0001 (uwot 0.9973; default 0.9971) | 0.9845 ± 0.0001 (uwot 0.9846; default 0.9846) | 3.23 ± 0.04 |
| sgd_inplace | batch=False | actionet | scale_subset_200k | 2D | 3 | 0.0425 ± 0.0002 (uwot 0.0418; default 0.0418) | 0.9978 ± 0.0005 (uwot 0.9597; default 0.9602) | 0.9723 ± 0.0001 (uwot 0.9483; default 0.9486) | 103.17 ± 1.32 |
| sgd_inplace | batch=False | actionet | scale_subset_200k | 3D | 3 | 0.0910 ± 0.0007 (uwot 0.1084 FAIL; default 0.1089) | 0.9981 ± 0.0000 (uwot 0.9981; default 0.9982) | 0.9847 ± 0.0004 (uwot 0.9843; default 0.9843) | 55.35 ± 0.48 |

## Step sizes per epoch (§16.3)

|y_after - y_before| per coordinate over the layout's per-axis standard deviation before the step: maximum and 99th percentile, at the first, middle and last epochs, and the largest over all epochs. The replay uses the engine's own stages; `replay = engine` says whether it gives the engine's bytes.

| dataset | mode | alpha0 | threads | first max / p99 | middle max / p99 | last max / p99 | all epochs max / p99 | replay = engine | np / lp / tw of the result |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | adam | 1 | 14 | 1 / 0 | 0.159 / 0.0805 | 0.00324 / 0.00224 | 1 (epoch 0) / 0.908 | yes | - |
| scale_subset_200k | inplace | 1 | 1 | 5.05 / 0 | 0.474 / 0.087 | 0.0503 / 0.0137 | 22.5 (epoch 1) / 17.9 | yes | - |
| scale_subset_200k | sgd | 1 | 14 | 80.6 / 0 | 0.0141 / 0.00251 | 0.00112 / 0.000171 | 2.4e+04 (epoch 1) / 1.27e+04 | yes | - |
| scale_subset_200k | sgd | 0.001 | 14 | 0.0806 / 0 | 0.045 / 0.0121 | 0.000856 / 0.000211 | 27.5 (epoch 1) / 14.6 | yes | - |
| scale_subset_200k | sgd | 0.01 | 14 | 0.806 / 0 | 0.257 / 0.123 | 0.00462 / 0.000377 | 275 (epoch 1) / 146 | yes | - |
| scale_subset_200k | sgd | 0.1 | 14 | 8.06 / 0 | 0.0606 / 0.0194 | 0.00163 / 7.19e-05 | 2.74e+03 (epoch 1) / 1.46e+03 | yes | - |
| scale_subset_25k | adam | 1 | 14 | 1 / 0 | 0.159 / 0.0902 | 0.00357 / 0.0024 | 1 (epoch 0) / 0.909 | yes | - |
| scale_subset_25k | inplace | 1 | 1 | 4.48 / 0 | 0.693 / 0.236 | 0.0711 / 0.0236 | 18.2 (epoch 1) / 12.5 | yes | - |
| scale_subset_25k | sgd | 1 | 14 | 12 / 0 | 0.031 / 0.011 | 0.00317 / 0.00124 | 8.16e+03 (epoch 1) / 5.5e+03 | yes | - |
| scale_subset_25k | sgd | 0.001 | 14 | 0.012 / 0 | 0.0238 / 0.0124 | 0.000414 / 0.000207 | 8.24 (epoch 1) / 5.56 | yes | - |
| scale_subset_25k | sgd | 0.01 | 14 | 0.12 / 0 | 0.459 / 0.066 | 0.00205 / 0.00046 | 82.4 (epoch 1) / 55.6 | yes | - |
| scale_subset_25k | sgd | 0.1 | 14 | 1.2 / 0 | 0.126 / 0.0645 | 0.0015 / 0.000246 | 824 (epoch 1) / 556 | yes | - |
| small_full | adam | 1 | 14 | 1 / 0 | 0.179 / 0.123 | 0.00429 / 0.00292 | 1 (epoch 0) / 0.909 | yes | - |
| small_full | inplace | 1 | 1 | 4.42 / 0 | 0.566 / 0.188 | 0.0395 / 0.0147 | 17.2 (epoch 1) / 11.4 | yes | - |
| small_full | sgd | 1 | 14 | 16 / 0 | 0.0793 / 0.0409 | 0.0074 / 0.00245 | 2.06e+03 (epoch 1) / 1.4e+03 | yes | - |
| small_full | sgd | 0.001 | 14 | 0.016 / 0 | 0.0246 / 0.0139 | 0.000413 / 0.00023 | 2.16 (epoch 1) / 1.48 | yes | - |
| small_full | sgd | 0.01 | 14 | 0.16 / 0 | 0.11 / 0.0551 | 0.00172 / 0.000855 | 21.6 (epoch 1) / 14.8 | yes | - |
| small_full | sgd | 0.1 | 14 | 1.6 / 0 | 0.33 / 0.165 | 0.00244 / 0.000662 | 216 (epoch 1) / 148 | yes | - |
