# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T05:05:54Z. actionet-python `ce7c686bbf68d51d0e43e9471cd4a55390038e61`, libactionet `30586c10ef79bc42725cf1526bc683446a7764bb`, Apple M4 Pro, 14 logical CPUs.

Runs: 9 (ok: 9).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | uwot (ref) | 2D | 1 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 2.20 ± 0.05 | 110 ± 0 |
| small_full | uwot (ref) | 2D | 4 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.77 ± 0.10 | 110 ± 0 |
| small_full | actionet | 2D | 14 | 3 | 0.2557 ± 0.0011 | 0.9960 ± 0.0002 | 0.9671 ± 0.0001 | 0.097 ± 0.001 | 0.25 ± 0.02 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 14 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.51 ± 0.02 | 111 ± 0 |
| small_full | uwot (ref) | 3D | 1 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 1.23 ± 0.01 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 4 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.47 ± 0.04 | 0 ± 0 |
| small_full | actionet | 3D | 14 | 3 | 0.3647 ± 0.0018 | 0.9963 ± 0.0001 | 0.9790 ± 0.0001 | 0.191 ± 0.003 | 0.14 ± 0.02 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 14 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.30 ± 0.01 | 0 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 1 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 16.31 ± 2.65 | 697 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 4 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 5.54 ± 0.13 | 697 ± 0 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.1498 ± 0.0006 | 0.9903 ± 0.0004 | 0.9738 ± 0.0001 | 0.160 ± 0.049 | 1.39 ± 0.02 | 109 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 14 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 3.71 ± 1.68 | 698 ± 0 |
| scale_subset_25k | uwot (ref) | 3D | 1 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 8.39 ± 0.15 | 2 ± 1 |
| scale_subset_25k | uwot (ref) | 3D | 4 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 3.16 ± 0.05 | 2 ± 1 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.2355 ± 0.0016 | 0.9973 ± 0.0001 | 0.9846 ± 0.0006 | 0.253 ± 0.114 | 0.77 ± 0.00 | 1 ± 0 |
| scale_subset_25k | uwot (ref) | 3D | 14 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 2.48 ± 0.77 | 2 ± 1 |
| scale_subset_200k | uwot (ref) | 2D | 1 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 262.65 ± 5.70 | 11746 ± 2 |
| scale_subset_200k | uwot (ref) | 2D | 4 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 92.48 ± 17.23 | 11750 ± 1 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0410 ± 0.0002 | 0.9643 ± 0.0006 | 0.9503 ± 0.0003 | 0.029 ± 0.000 | 25.63 ± 0.65 | 1812 ± 0 |
| scale_subset_200k | uwot (ref) | 2D | 14 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 46.63 ± 1.51 | 11761 ± 0 |
| scale_subset_200k | uwot (ref) | 3D | 1 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 148.12 ± 1.96 | 2487 ± 3320 |
| scale_subset_200k | uwot (ref) | 3D | 4 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 55.32 ± 5.29 | 12 ± 4 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.1064 ± 0.0007 | 0.9983 ± 0.0000 | 0.9830 ± 0.0001 | 0.035 ± 0.002 | 14.92 ± 0.38 | 6 ± 1 |
| scale_subset_200k | uwot (ref) | 3D | 14 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 27.32 ± 1.27 | 1312 ± 2257 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 14 | 3 | 0.2557 ± 0.0011 | 0.9960 ± 0.0002 | 0.9671 ± 0.0001 |
| small_full | uwot (ref) | 2D | 1,4,14 | 9 | 0.2529 ± 0.0016 | 0.9957 ± 0.0002 | 0.9640 ± 0.0002 |
| small_full | actionet | 3D | 14 | 3 | 0.3647 ± 0.0018 | 0.9963 ± 0.0001 | 0.9790 ± 0.0001 |
| small_full | uwot (ref) | 3D | 1,4,14 | 9 | 0.3627 ± 0.0005 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.1498 ± 0.0006 | 0.9903 ± 0.0004 | 0.9738 ± 0.0001 |
| scale_subset_25k | uwot (ref) | 2D | 1,4,14 | 9 | 0.1489 ± 0.0010 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.2355 ± 0.0016 | 0.9973 ± 0.0001 | 0.9846 ± 0.0006 |
| scale_subset_25k | uwot (ref) | 3D | 1,4,14 | 9 | 0.2360 ± 0.0010 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0410 ± 0.0002 | 0.9643 ± 0.0006 | 0.9503 ± 0.0003 |
| scale_subset_200k | uwot (ref) | 2D | 1,4,14 | 9 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.1064 ± 0.0007 | 0.9983 ± 0.0000 | 0.9830 ± 0.0001 |
| scale_subset_200k | uwot (ref) | 3D | 1,4,14 | 9 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| small_full | actionet | 0 | 2D | 14 | yes |  |
| small_full | actionet | 0 | 3D | 14 | yes |  |
| small_full | actionet | 1 | 2D | 14 | yes |  |
| small_full | actionet | 1 | 3D | 14 | yes |  |
| small_full | actionet | 2 | 2D | 14 | yes |  |
| small_full | actionet | 2 | 3D | 14 | yes |  |
| scale_subset_25k | actionet | 0 | 2D | 14 | yes |  |
| scale_subset_25k | actionet | 0 | 3D | 14 | yes |  |
| scale_subset_25k | actionet | 1 | 2D | 14 | yes |  |
| scale_subset_25k | actionet | 1 | 3D | 14 | yes |  |
| scale_subset_25k | actionet | 2 | 2D | 14 | yes |  |
| scale_subset_25k | actionet | 2 | 3D | 14 | yes |  |
| scale_subset_200k | actionet | 0 | 2D | 14 | yes |  |
| scale_subset_200k | actionet | 0 | 3D | 14 | yes |  |
| scale_subset_200k | actionet | 1 | 2D | 14 | yes |  |
| scale_subset_200k | actionet | 1 | 3D | 14 | yes |  |
| scale_subset_200k | actionet | 2 | 2D | 14 | yes |  |
| scale_subset_200k | actionet | 2 | 3D | 14 | yes |  |

## PL.5 checks against uwot

Quality: new mean >= uwot mean - margin, margin = max(0.01, 2 x uwot's sd); slack = new mean - (uwot mean - margin). Pooled over thread counts and seeds.

| dataset | dims | engine | metric | uwot | new | new - uwot | margin | slack | pass |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | actionet | neighborhood_preservation | 0.2529 ± 0.0016 | 0.2557 | +0.0027 | 0.0100 | +0.0127 | yes |
| small_full | 2D | actionet | label_purity | 0.9957 ± 0.0002 | 0.9960 | +0.0003 | 0.0100 | +0.0103 | yes |
| small_full | 2D | actionet | trustworthiness | 0.9640 ± 0.0002 | 0.9671 | +0.0031 | 0.0100 | +0.0131 | yes |
| small_full | 3D | actionet | neighborhood_preservation | 0.3627 ± 0.0005 | 0.3647 | +0.0020 | 0.0100 | +0.0120 | yes |
| small_full | 3D | actionet | label_purity | 0.9961 ± 0.0002 | 0.9963 | +0.0002 | 0.0100 | +0.0102 | yes |
| small_full | 3D | actionet | trustworthiness | 0.9788 ± 0.0001 | 0.9790 | +0.0002 | 0.0100 | +0.0102 | yes |
| scale_subset_25k | 2D | actionet | neighborhood_preservation | 0.1489 ± 0.0010 | 0.1498 | +0.0009 | 0.0100 | +0.0109 | yes |
| scale_subset_25k | 2D | actionet | label_purity | 0.9938 ± 0.0004 | 0.9903 | -0.0036 | 0.0100 | +0.0064 | yes |
| scale_subset_25k | 2D | actionet | trustworthiness | 0.9740 ± 0.0001 | 0.9738 | -0.0002 | 0.0100 | +0.0098 | yes |
| scale_subset_25k | 3D | actionet | neighborhood_preservation | 0.2360 ± 0.0010 | 0.2355 | -0.0005 | 0.0100 | +0.0095 | yes |
| scale_subset_25k | 3D | actionet | label_purity | 0.9973 ± 0.0002 | 0.9973 | -0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_25k | 3D | actionet | trustworthiness | 0.9846 ± 0.0000 | 0.9846 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_200k | 2D | actionet | neighborhood_preservation | 0.0418 ± 0.0001 | 0.0410 | -0.0007 | 0.0100 | +0.0093 | yes |
| scale_subset_200k | 2D | actionet | label_purity | 0.9597 ± 0.0002 | 0.9643 | +0.0046 | 0.0100 | +0.0146 | yes |
| scale_subset_200k | 2D | actionet | trustworthiness | 0.9483 ± 0.0003 | 0.9503 | +0.0019 | 0.0100 | +0.0119 | yes |
| scale_subset_200k | 3D | actionet | neighborhood_preservation | 0.1084 ± 0.0002 | 0.1064 | -0.0020 | 0.0100 | +0.0080 | yes |
| scale_subset_200k | 3D | actionet | label_purity | 0.9981 ± 0.0000 | 0.9983 | +0.0002 | 0.0100 | +0.0102 | yes |
| scale_subset_200k | 3D | actionet | trustworthiness | 0.9843 ± 0.0000 | 0.9830 | -0.0013 | 0.0100 | +0.0087 | yes |

18 of 18 quality rows pass; the smallest slack is +0.0064 (scale_subset_25k 2D label_purity).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | 14 | actionet | 0.51 | 0.25 | 0.48 | yes | 111 | 18 |
| small_full | 3D | 14 | actionet | 0.30 | 0.14 | 0.46 | yes | 0 | 0 |
| scale_subset_25k | 2D | 14 | actionet | 3.71 | 1.39 | 0.37 | yes | 698 | 109 |
| scale_subset_25k | 3D | 14 | actionet | 2.48 | 0.77 | 0.31 | yes | 2 | 1 |
| scale_subset_200k | 2D | 14 | actionet | 46.63 | 25.63 | 0.55 | yes | 11761 | 1812 |
| scale_subset_200k | 3D | 14 | actionet | 27.32 | 14.92 | 0.55 | yes | 1312 | 6 |

## Inputs shared with the reference

Reference runs: `tests/benchmark_results/core_cleanup/PL_reference` (uwot).

| dataset | reference runs | same inputs (SHA-256) | same metric sample | same k |
|---|---|---|---|---|
| small_full | 9 | yes | yes | yes |
| scale_subset_25k | 9 | yes | yes | yes |
| scale_subset_200k | 9 | yes | yes | yes |
