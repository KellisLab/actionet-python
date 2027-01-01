# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T09:17:32Z. actionet-python `d777ac3ae050080fdef89905eb5a9bfa06a5b1ac`, libactionet `6ebb50c3bf142d3b9aceabc3d8f099c5c2587f8d`, Apple M4 Pro, 14 logical CPUs.

Runs: 27 (ok: 27).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 1 | 3 | 0.2519 ± 0.0007 | 0.9959 ± 0.0004 | 0.9635 ± 0.0002 | 0.108 ± 0.005 | 1.72 ± 0.03 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 1 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 2.20 ± 0.05 | 110 ± 0 |
| small_full | actionet | 2D | 4 | 3 | 0.2519 ± 0.0007 | 0.9959 ± 0.0004 | 0.9635 ± 0.0002 | 0.108 ± 0.005 | 0.47 ± 0.00 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 4 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.77 ± 0.10 | 110 ± 0 |
| small_full | actionet | 2D | 14 | 3 | 0.2519 ± 0.0007 | 0.9959 ± 0.0004 | 0.9635 ± 0.0002 | 0.108 ± 0.005 | 0.26 ± 0.01 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 14 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.51 ± 0.02 | 111 ± 0 |
| small_full | actionet | 3D | 1 | 3 | 0.3653 ± 0.0005 | 0.9961 ± 0.0000 | 0.9789 ± 0.0001 | 0.155 ± 0.014 | 0.95 ± 0.01 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 1 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 1.23 ± 0.01 | 0 ± 0 |
| small_full | actionet | 3D | 4 | 3 | 0.3653 ± 0.0005 | 0.9961 ± 0.0000 | 0.9789 ± 0.0001 | 0.155 ± 0.014 | 0.27 ± 0.01 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 4 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.47 ± 0.04 | 0 ± 0 |
| small_full | actionet | 3D | 14 | 3 | 0.3653 ± 0.0005 | 0.9961 ± 0.0000 | 0.9789 ± 0.0001 | 0.155 ± 0.014 | 0.14 ± 0.01 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 14 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.30 ± 0.01 | 0 ± 0 |
| scale_subset_25k | actionet | 2D | 1 | 3 | 0.1483 ± 0.0007 | 0.9937 ± 0.0003 | 0.9741 ± 0.0003 | 0.043 ± 0.025 | 11.93 ± 0.06 | 108 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 1 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 16.31 ± 2.65 | 697 ± 0 |
| scale_subset_25k | actionet | 2D | 4 | 3 | 0.1483 ± 0.0007 | 0.9937 ± 0.0003 | 0.9741 ± 0.0003 | 0.043 ± 0.025 | 3.13 ± 0.01 | 108 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 4 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 5.54 ± 0.13 | 697 ± 0 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.1483 ± 0.0007 | 0.9937 ± 0.0003 | 0.9741 ± 0.0003 | 0.043 ± 0.025 | 1.30 ± 0.02 | 109 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 14 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 3.71 ± 1.68 | 698 ± 0 |
| scale_subset_25k | actionet | 3D | 1 | 3 | 0.2382 ± 0.0011 | 0.9971 ± 0.0001 | 0.9846 ± 0.0000 | 0.065 ± 0.036 | 6.75 ± 0.03 | 1 ± 0 |
| scale_subset_25k | uwot (ref) | 3D | 1 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 8.39 ± 0.15 | 2 ± 1 |
| scale_subset_25k | actionet | 3D | 4 | 3 | 0.2382 ± 0.0011 | 0.9971 ± 0.0001 | 0.9846 ± 0.0000 | 0.065 ± 0.036 | 1.79 ± 0.01 | 0 ± 0 |
| scale_subset_25k | uwot (ref) | 3D | 4 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 3.16 ± 0.05 | 2 ± 1 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.2382 ± 0.0011 | 0.9971 ± 0.0001 | 0.9846 ± 0.0000 | 0.065 ± 0.036 | 0.72 ± 0.01 | 1 ± 0 |
| scale_subset_25k | uwot (ref) | 3D | 14 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 2.48 ± 0.77 | 2 ± 1 |
| scale_subset_200k | actionet | 2D | 1 | 3 | 0.0419 ± 0.0004 | 0.9602 ± 0.0010 | 0.9486 ± 0.0005 | 0.016 ± 0.001 | 215.74 ± 0.41 | 1811 ± 1 |
| scale_subset_200k | uwot (ref) | 2D | 1 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 262.65 ± 5.70 | 11746 ± 2 |
| scale_subset_200k | actionet | 2D | 4 | 3 | 0.0419 ± 0.0004 | 0.9602 ± 0.0010 | 0.9486 ± 0.0005 | 0.016 ± 0.001 | 58.30 ± 1.47 | 1813 ± 1 |
| scale_subset_200k | uwot (ref) | 2D | 4 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 92.48 ± 17.23 | 11750 ± 1 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0419 ± 0.0004 | 0.9602 ± 0.0010 | 0.9486 ± 0.0005 | 0.016 ± 0.001 | 27.53 ± 1.93 | 1812 ± 0 |
| scale_subset_200k | uwot (ref) | 2D | 14 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 46.63 ± 1.51 | 11761 ± 0 |
| scale_subset_200k | actionet | 3D | 1 | 3 | 0.1089 ± 0.0005 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 | 0.022 ± 0.000 | 122.97 ± 0.58 | 6 ± 1 |
| scale_subset_200k | uwot (ref) | 3D | 1 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 148.12 ± 1.96 | 2487 ± 3320 |
| scale_subset_200k | actionet | 3D | 4 | 3 | 0.1089 ± 0.0005 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 | 0.022 ± 0.000 | 32.96 ± 0.48 | 5 ± 0 |
| scale_subset_200k | uwot (ref) | 3D | 4 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 55.32 ± 5.29 | 12 ± 4 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.1089 ± 0.0005 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 | 0.022 ± 0.000 | 16.27 ± 0.28 | 5 ± 1 |
| scale_subset_200k | uwot (ref) | 3D | 14 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 27.32 ± 1.27 | 1312 ± 2257 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 1,4,14 | 9 | 0.2519 ± 0.0006 | 0.9959 ± 0.0004 | 0.9635 ± 0.0002 |
| small_full | uwot (ref) | 2D | 1,4,14 | 9 | 0.2529 ± 0.0016 | 0.9957 ± 0.0002 | 0.9640 ± 0.0002 |
| small_full | actionet | 3D | 1,4,14 | 9 | 0.3653 ± 0.0005 | 0.9961 ± 0.0000 | 0.9789 ± 0.0001 |
| small_full | uwot (ref) | 3D | 1,4,14 | 9 | 0.3627 ± 0.0005 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 |
| scale_subset_25k | actionet | 2D | 1,4,14 | 9 | 0.1483 ± 0.0006 | 0.9937 ± 0.0003 | 0.9741 ± 0.0002 |
| scale_subset_25k | uwot (ref) | 2D | 1,4,14 | 9 | 0.1489 ± 0.0010 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 |
| scale_subset_25k | actionet | 3D | 1,4,14 | 9 | 0.2382 ± 0.0010 | 0.9971 ± 0.0001 | 0.9846 ± 0.0000 |
| scale_subset_25k | uwot (ref) | 3D | 1,4,14 | 9 | 0.2360 ± 0.0010 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 |
| scale_subset_200k | actionet | 2D | 1,4,14 | 9 | 0.0419 ± 0.0003 | 0.9602 ± 0.0009 | 0.9486 ± 0.0004 |
| scale_subset_200k | uwot (ref) | 2D | 1,4,14 | 9 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 |
| scale_subset_200k | actionet | 3D | 1,4,14 | 9 | 0.1089 ± 0.0004 | 0.9982 ± 0.0000 | 0.9843 ± 0.0000 |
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
| small_full | 2D | actionet | neighborhood_preservation | 0.2529 ± 0.0016 | 0.2519 | -0.0010 | 0.0100 | +0.0090 | yes |
| small_full | 2D | actionet | label_purity | 0.9957 ± 0.0002 | 0.9959 | +0.0001 | 0.0100 | +0.0101 | yes |
| small_full | 2D | actionet | trustworthiness | 0.9640 ± 0.0002 | 0.9635 | -0.0005 | 0.0100 | +0.0095 | yes |
| small_full | 3D | actionet | neighborhood_preservation | 0.3627 ± 0.0005 | 0.3653 | +0.0025 | 0.0100 | +0.0125 | yes |
| small_full | 3D | actionet | label_purity | 0.9961 ± 0.0002 | 0.9961 | -0.0001 | 0.0100 | +0.0099 | yes |
| small_full | 3D | actionet | trustworthiness | 0.9788 ± 0.0001 | 0.9789 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_25k | 2D | actionet | neighborhood_preservation | 0.1489 ± 0.0010 | 0.1483 | -0.0005 | 0.0100 | +0.0095 | yes |
| scale_subset_25k | 2D | actionet | label_purity | 0.9938 ± 0.0004 | 0.9937 | -0.0002 | 0.0100 | +0.0098 | yes |
| scale_subset_25k | 2D | actionet | trustworthiness | 0.9740 ± 0.0001 | 0.9741 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_25k | 3D | actionet | neighborhood_preservation | 0.2360 ± 0.0010 | 0.2382 | +0.0023 | 0.0100 | +0.0123 | yes |
| scale_subset_25k | 3D | actionet | label_purity | 0.9973 ± 0.0002 | 0.9971 | -0.0001 | 0.0100 | +0.0099 | yes |
| scale_subset_25k | 3D | actionet | trustworthiness | 0.9846 ± 0.0000 | 0.9846 | +0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_200k | 2D | actionet | neighborhood_preservation | 0.0418 ± 0.0001 | 0.0419 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_200k | 2D | actionet | label_purity | 0.9597 ± 0.0002 | 0.9602 | +0.0005 | 0.0100 | +0.0105 | yes |
| scale_subset_200k | 2D | actionet | trustworthiness | 0.9483 ± 0.0003 | 0.9486 | +0.0002 | 0.0100 | +0.0102 | yes |
| scale_subset_200k | 3D | actionet | neighborhood_preservation | 0.1084 ± 0.0002 | 0.1089 | +0.0006 | 0.0100 | +0.0106 | yes |
| scale_subset_200k | 3D | actionet | label_purity | 0.9981 ± 0.0000 | 0.9982 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_200k | 3D | actionet | trustworthiness | 0.9843 ± 0.0000 | 0.9843 | -0.0000 | 0.0100 | +0.0100 | yes |

18 of 18 quality rows pass; the smallest slack is +0.0090 (small_full 2D neighborhood_preservation).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | 1 | actionet | 2.20 | 1.72 | 0.78 | yes | 110 | 18 |
| small_full | 2D | 4 | actionet | 0.77 | 0.47 | 0.61 | yes | 110 | 18 |
| small_full | 2D | 14 | actionet | 0.51 | 0.26 | 0.51 | yes | 111 | 18 |
| small_full | 3D | 1 | actionet | 1.23 | 0.95 | 0.77 | yes | 0 | 0 |
| small_full | 3D | 4 | actionet | 0.47 | 0.27 | 0.57 | yes | 0 | 0 |
| small_full | 3D | 14 | actionet | 0.30 | 0.14 | 0.45 | yes | 0 | 0 |
| scale_subset_25k | 2D | 1 | actionet | 16.31 | 11.93 | 0.73 | yes | 697 | 108 |
| scale_subset_25k | 2D | 4 | actionet | 5.54 | 3.13 | 0.56 | yes | 697 | 108 |
| scale_subset_25k | 2D | 14 | actionet | 3.71 | 1.30 | 0.35 | yes | 698 | 109 |
| scale_subset_25k | 3D | 1 | actionet | 8.39 | 6.75 | 0.80 | yes | 2 | 1 |
| scale_subset_25k | 3D | 4 | actionet | 3.16 | 1.79 | 0.57 | yes | 2 | 0 |
| scale_subset_25k | 3D | 14 | actionet | 2.48 | 0.72 | 0.29 | yes | 2 | 1 |
| scale_subset_200k | 2D | 1 | actionet | 262.65 | 215.74 | 0.82 | yes | 11746 | 1811 |
| scale_subset_200k | 2D | 4 | actionet | 92.48 | 58.30 | 0.63 | yes | 11750 | 1813 |
| scale_subset_200k | 2D | 14 | actionet | 46.63 | 27.53 | 0.59 | yes | 11761 | 1812 |
| scale_subset_200k | 3D | 1 | actionet | 148.12 | 122.97 | 0.83 | yes | 2487 | 6 |
| scale_subset_200k | 3D | 4 | actionet | 55.32 | 32.96 | 0.60 | yes | 12 | 5 |
| scale_subset_200k | 3D | 14 | actionet | 27.32 | 16.27 | 0.60 | yes | 1312 | 5 |

## Inputs shared with the reference

Reference runs: `tests/benchmark_results/core_cleanup/PL_reference` (uwot).

| dataset | reference runs | same inputs (SHA-256) | same metric sample | same k |
|---|---|---|---|---|
| small_full | 9 | yes | yes | yes |
| scale_subset_25k | 9 | yes | yes | yes |
| scale_subset_200k | 9 | yes | yes | yes |

## Interleaved timing (`timing_200k`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | 4 | 2D | actionet | 2 | 59.38, 58.13 | 58.75 | 1812 | 1.2 | yes (quality run) |
| scale_subset_200k | 4 | 2D | uwot | 2 | 101.95, 71.43 | 86.69 | 9605 | 1.2 | yes (reference) |
| scale_subset_200k | 4 | 3D | actionet | 2 | 33.19, 32.83 | 33.01 | 6 | 1.2 | yes (quality run) |
| scale_subset_200k | 4 | 3D | uwot | 2 | 59.57, 41.38 | 50.47 | 3356 | 1.2 | yes (reference) |
| scale_subset_200k | 14 | 2D | actionet | 2 | 26.11, 25.93 | 26.02 | 1814 | 1.2 | yes (quality run) |
| scale_subset_200k | 14 | 2D | uwot | 2 | 41.61, 39.80 | 40.70 | 11497 | 1.2 | yes (reference) |
| scale_subset_200k | 14 | 3D | actionet | 2 | 14.85, 14.68 | 14.76 | 5 | 1.2 | yes (quality run) |
| scale_subset_200k | 14 | 3D | uwot | 2 | 24.79, 24.44 | 24.62 | 2776 | 1.2 | yes (reference) |

| dataset | threads | dims | arm | uwot median s | median s | ratio | no slower than uwot | uwot dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | 4 | 2D | actionet | 86.69 | 58.75 | 0.68 | yes | 9605 | 1812 |
| scale_subset_200k | 4 | 3D | actionet | 50.47 | 33.01 | 0.65 | yes | 3356 | 6 |
| scale_subset_200k | 14 | 2D | actionet | 40.70 | 26.02 | 0.64 | yes | 11497 | 1814 |
| scale_subset_200k | 14 | 3D | actionet | 24.62 | 14.76 | 0.60 | yes | 2776 | 5 |

Pairs: 4 attempts, 0 repeated because of external load.

## Interleaved timing (`timing_25k`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 2 | 11.82, 11.83 | 11.83 | 108 | 1.0 | yes (quality run) |
| scale_subset_25k | 1 | 2D | uwot | 2 | 14.01, 14.09 | 14.05 | 698 | 1.3 | yes (reference) |
| scale_subset_25k | 1 | 3D | actionet | 2 | 6.72, 6.74 | 6.73 | 0 | 1.0 | yes (quality run) |
| scale_subset_25k | 1 | 3D | uwot | 2 | 7.93, 7.99 | 7.96 | 3 | 1.3 | yes (reference) |
| scale_subset_25k | 4 | 2D | actionet | 2 | 3.12, 3.12 | 3.12 | 108 | 1.2 | yes (quality run) |
| scale_subset_25k | 4 | 2D | uwot | 2 | 5.87, 4.20 | 5.03 | 697 | 1.2 | yes (reference) |
| scale_subset_25k | 4 | 3D | actionet | 2 | 1.78, 1.79 | 1.79 | 1 | 1.2 | yes (quality run) |
| scale_subset_25k | 4 | 3D | uwot | 2 | 3.39, 2.36 | 2.87 | 1 | 1.2 | yes (reference) |
| scale_subset_25k | 14 | 2D | actionet | 2 | 1.31, 1.30 | 1.31 | 108 | 1.1 | yes (quality run) |
| scale_subset_25k | 14 | 2D | uwot | 2 | 2.48, 2.53 | 2.51 | 698 | 1.9 | yes (reference) |
| scale_subset_25k | 14 | 3D | actionet | 2 | 0.73, 0.72 | 0.73 | 0 | 1.1 | yes (quality run) |
| scale_subset_25k | 14 | 3D | uwot | 2 | 1.40, 1.42 | 1.41 | 1 | 1.9 | yes (reference) |

| dataset | threads | dims | arm | uwot median s | median s | ratio | no slower than uwot | uwot dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 14.05 | 11.83 | 0.84 | yes | 698 | 108 |
| scale_subset_25k | 1 | 3D | actionet | 7.96 | 6.73 | 0.85 | yes | 3 | 0 |
| scale_subset_25k | 4 | 2D | actionet | 5.03 | 3.12 | 0.62 | yes | 697 | 108 |
| scale_subset_25k | 4 | 3D | actionet | 2.87 | 1.79 | 0.62 | yes | 1 | 1 |
| scale_subset_25k | 14 | 2D | actionet | 2.51 | 1.31 | 0.52 | yes | 698 | 108 |
| scale_subset_25k | 14 | 3D | actionet | 1.41 | 0.73 | 0.52 | yes | 1 | 0 |

Pairs: 6 attempts, 0 repeated because of external load.
