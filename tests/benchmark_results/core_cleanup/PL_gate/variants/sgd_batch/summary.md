# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T05:08:36Z. actionet-python `ce7c686bbf68d51d0e43e9471cd4a55390038e61`, libactionet `30586c10ef79bc42725cf1526bc683446a7764bb`, Apple M4 Pro, 14 logical CPUs.

Runs: 9 (ok: 9).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | uwot (ref) | 2D | 1 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 2.20 ± 0.05 | 110 ± 0 |
| small_full | uwot (ref) | 2D | 4 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.77 ± 0.10 | 110 ± 0 |
| small_full | actionet | 2D | 14 | 3 | 0.0941 ± 0.0009 | 0.7565 ± 0.0032 | 0.8347 ± 0.0026 | 0.117 ± 0.001 | 0.26 ± 0.00 | 18 ± 0 |
| small_full | uwot (ref) | 2D | 14 | 3 | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 | 0.51 ± 0.02 | 111 ± 0 |
| small_full | uwot (ref) | 3D | 1 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 1.23 ± 0.01 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 4 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.47 ± 0.04 | 0 ± 0 |
| small_full | actionet | 3D | 14 | 3 | 0.1198 ± 0.0040 | 0.9125 ± 0.0076 | 0.9074 ± 0.0045 | 0.460 ± 0.056 | 0.14 ± 0.02 | 0 ± 0 |
| small_full | uwot (ref) | 3D | 14 | 3 | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 | 0.30 ± 0.01 | 0 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 1 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 16.31 ± 2.65 | 697 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 4 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 5.54 ± 0.13 | 697 ± 0 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.0327 ± 0.0005 | 0.5571 ± 0.0010 | 0.7075 ± 0.0002 | 0.067 ± 0.000 | 1.39 ± 0.02 | 108 ± 0 |
| scale_subset_25k | uwot (ref) | 2D | 14 | 3 | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 | 3.71 ± 1.68 | 698 ± 0 |
| scale_subset_25k | uwot (ref) | 3D | 1 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 8.39 ± 0.15 | 2 ± 1 |
| scale_subset_25k | uwot (ref) | 3D | 4 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 3.16 ± 0.05 | 2 ± 1 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.0512 ± 0.0009 | 0.7752 ± 0.0063 | 0.8267 ± 0.0017 | 0.174 ± 0.001 | 0.78 ± 0.01 | 0 ± 0 |
| scale_subset_25k | uwot (ref) | 3D | 14 | 3 | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 | 2.48 ± 0.77 | 2 ± 1 |
| scale_subset_200k | uwot (ref) | 2D | 1 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 262.65 ± 5.70 | 11746 ± 2 |
| scale_subset_200k | uwot (ref) | 2D | 4 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 92.48 ± 17.23 | 11750 ± 1 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0077 ± 0.0002 | 0.4908 ± 0.0012 | 0.6804 ± 0.0003 | 0.046 ± 0.001 | 26.53 ± 1.01 | 1810 ± 1 |
| scale_subset_200k | uwot (ref) | 2D | 14 | 3 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 | 46.63 ± 1.51 | 11761 ± 0 |
| scale_subset_200k | uwot (ref) | 3D | 1 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 148.12 ± 1.96 | 2487 ± 3320 |
| scale_subset_200k | uwot (ref) | 3D | 4 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 55.32 ± 5.29 | 12 ± 4 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.0249 ± 0.0003 | 0.7951 ± 0.0010 | 0.8246 ± 0.0006 | 0.134 ± 0.000 | 15.55 ± 0.17 | 0 ± 0 |
| scale_subset_200k | uwot (ref) | 3D | 14 | 3 | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 | 27.32 ± 1.27 | 1312 ± 2257 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 14 | 3 | 0.0941 ± 0.0009 | 0.7565 ± 0.0032 | 0.8347 ± 0.0026 |
| small_full | uwot (ref) | 2D | 1,4,14 | 9 | 0.2529 ± 0.0016 | 0.9957 ± 0.0002 | 0.9640 ± 0.0002 |
| small_full | actionet | 3D | 14 | 3 | 0.1198 ± 0.0040 | 0.9125 ± 0.0076 | 0.9074 ± 0.0045 |
| small_full | uwot (ref) | 3D | 1,4,14 | 9 | 0.3627 ± 0.0005 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.0327 ± 0.0005 | 0.5571 ± 0.0010 | 0.7075 ± 0.0002 |
| scale_subset_25k | uwot (ref) | 2D | 1,4,14 | 9 | 0.1489 ± 0.0010 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.0512 ± 0.0009 | 0.7752 ± 0.0063 | 0.8267 ± 0.0017 |
| scale_subset_25k | uwot (ref) | 3D | 1,4,14 | 9 | 0.2360 ± 0.0010 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0077 ± 0.0002 | 0.4908 ± 0.0012 | 0.6804 ± 0.0003 |
| scale_subset_200k | uwot (ref) | 2D | 1,4,14 | 9 | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.0249 ± 0.0003 | 0.7951 ± 0.0010 | 0.8246 ± 0.0006 |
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
| small_full | 2D | actionet | neighborhood_preservation | 0.2529 ± 0.0016 | 0.0941 | -0.1589 | 0.0100 | -0.1489 | NO |
| small_full | 2D | actionet | label_purity | 0.9957 ± 0.0002 | 0.7565 | -0.2392 | 0.0100 | -0.2292 | NO |
| small_full | 2D | actionet | trustworthiness | 0.9640 ± 0.0002 | 0.8347 | -0.1293 | 0.0100 | -0.1193 | NO |
| small_full | 3D | actionet | neighborhood_preservation | 0.3627 ± 0.0005 | 0.1198 | -0.2429 | 0.0100 | -0.2329 | NO |
| small_full | 3D | actionet | label_purity | 0.9961 ± 0.0002 | 0.9125 | -0.0836 | 0.0100 | -0.0736 | NO |
| small_full | 3D | actionet | trustworthiness | 0.9788 ± 0.0001 | 0.9074 | -0.0714 | 0.0100 | -0.0614 | NO |
| scale_subset_25k | 2D | actionet | neighborhood_preservation | 0.1489 ± 0.0010 | 0.0327 | -0.1162 | 0.0100 | -0.1062 | NO |
| scale_subset_25k | 2D | actionet | label_purity | 0.9938 ± 0.0004 | 0.5571 | -0.4368 | 0.0100 | -0.4268 | NO |
| scale_subset_25k | 2D | actionet | trustworthiness | 0.9740 ± 0.0001 | 0.7075 | -0.2665 | 0.0100 | -0.2565 | NO |
| scale_subset_25k | 3D | actionet | neighborhood_preservation | 0.2360 ± 0.0010 | 0.0512 | -0.1847 | 0.0100 | -0.1747 | NO |
| scale_subset_25k | 3D | actionet | label_purity | 0.9973 ± 0.0002 | 0.7752 | -0.2221 | 0.0100 | -0.2121 | NO |
| scale_subset_25k | 3D | actionet | trustworthiness | 0.9846 ± 0.0000 | 0.8267 | -0.1579 | 0.0100 | -0.1479 | NO |
| scale_subset_200k | 2D | actionet | neighborhood_preservation | 0.0418 ± 0.0001 | 0.0077 | -0.0341 | 0.0100 | -0.0241 | NO |
| scale_subset_200k | 2D | actionet | label_purity | 0.9597 ± 0.0002 | 0.4908 | -0.4689 | 0.0100 | -0.4589 | NO |
| scale_subset_200k | 2D | actionet | trustworthiness | 0.9483 ± 0.0003 | 0.6804 | -0.2679 | 0.0100 | -0.2579 | NO |
| scale_subset_200k | 3D | actionet | neighborhood_preservation | 0.1084 ± 0.0002 | 0.0249 | -0.0835 | 0.0100 | -0.0735 | NO |
| scale_subset_200k | 3D | actionet | label_purity | 0.9981 ± 0.0000 | 0.7951 | -0.2030 | 0.0100 | -0.1930 | NO |
| scale_subset_200k | 3D | actionet | trustworthiness | 0.9843 ± 0.0000 | 0.8246 | -0.1597 | 0.0100 | -0.1497 | NO |

0 of 18 quality rows pass; the smallest slack is -0.4589 (scale_subset_200k 2D label_purity).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | 14 | actionet | 0.51 | 0.26 | 0.52 | yes | 111 | 18 |
| small_full | 3D | 14 | actionet | 0.30 | 0.14 | 0.47 | yes | 0 | 0 |
| scale_subset_25k | 2D | 14 | actionet | 3.71 | 1.39 | 0.37 | yes | 698 | 108 |
| scale_subset_25k | 3D | 14 | actionet | 2.48 | 0.78 | 0.31 | yes | 2 | 0 |
| scale_subset_200k | 2D | 14 | actionet | 46.63 | 26.53 | 0.57 | yes | 11761 | 1810 |
| scale_subset_200k | 3D | 14 | actionet | 27.32 | 15.55 | 0.57 | yes | 1312 | 0 |

## Inputs shared with the reference

Reference runs: `tests/benchmark_results/core_cleanup/PL_reference` (uwot).

| dataset | reference runs | same inputs (SHA-256) | same metric sample | same k |
|---|---|---|---|---|
| small_full | 9 | yes | yes | yes |
| scale_subset_25k | 9 | yes | yes | yes |
| scale_subset_200k | 9 | yes | yes | yes |
