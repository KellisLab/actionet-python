# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T08:53:22Z. actionet-python `d777ac3ae050080fdef89905eb5a9bfa06a5b1ac`, libactionet `6ebb50c3bf142d3b9aceabc3d8f099c5c2587f8d`, Apple M4 Pro, 14 logical CPUs.

Runs: 9 (ok: 9).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 14 | 3 | 0.2663 ± 0.0011 | 0.9963 ± 0.0001 | 0.9673 ± 0.0000 | 0.093 ± 0.015 | 0.51 ± 0.01 | 18 ± 0 |
| small_full | actionet | 3D | 14 | 3 | 0.3726 ± 0.0019 | 0.9961 ± 0.0001 | 0.9790 ± 0.0001 | 0.162 ± 0.002 | 0.25 ± 0.04 | 0 ± 0 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.1568 ± 0.0010 | 0.9971 ± 0.0001 | 0.9762 ± 0.0000 | 0.254 ± 0.205 | 2.77 ± 0.18 | 109 ± 0 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.2436 ± 0.0003 | 0.9973 ± 0.0000 | 0.9854 ± 0.0000 | 0.165 ± 0.113 | 1.65 ± 0.18 | 1 ± 0 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0470 ± 0.0002 | 0.9979 ± 0.0001 | 0.9697 ± 0.0002 | 0.027 ± 0.002 | 57.33 ± 2.09 | 1812 ± 0 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.1121 ± 0.0009 | 0.9977 ± 0.0005 | 0.9842 ± 0.0008 | 0.093 ± 0.001 | 33.52 ± 0.29 | 5 ± 1 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 14 | 3 | 0.2663 ± 0.0011 | 0.9963 ± 0.0001 | 0.9673 ± 0.0000 |
| small_full | actionet | 3D | 14 | 3 | 0.3726 ± 0.0019 | 0.9961 ± 0.0001 | 0.9790 ± 0.0001 |
| scale_subset_25k | actionet | 2D | 14 | 3 | 0.1568 ± 0.0010 | 0.9971 ± 0.0001 | 0.9762 ± 0.0000 |
| scale_subset_25k | actionet | 3D | 14 | 3 | 0.2436 ± 0.0003 | 0.9973 ± 0.0000 | 0.9854 ± 0.0000 |
| scale_subset_200k | actionet | 2D | 14 | 3 | 0.0470 ± 0.0002 | 0.9979 ± 0.0001 | 0.9697 ± 0.0002 |
| scale_subset_200k | actionet | 3D | 14 | 3 | 0.1121 ± 0.0009 | 0.9977 ± 0.0005 | 0.9842 ± 0.0008 |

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
