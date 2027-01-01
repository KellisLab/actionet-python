# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T06:37:19Z. actionet-python `75b5ee163fb10c8cc150d40fd6ae327a56826c75`, libactionet `4c268ae31fc82940ca3c9949bc2ba4614dbafe52`, Apple M4 Pro, 14 logical CPUs.

Runs: 9 (ok: 9).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | uwot | 2D | 14 | 3 | 0.2193 ± 0.0009 | 0.9958 ± 0.0003 | 0.9653 ± 0.0004 | 0.609 ± 0.217 | 0.86 ± 0.04 | 111 ± 1 |
| small_full | uwot | 3D | 14 | 3 | 0.2609 ± 0.0028 | 0.9958 ± 0.0002 | 0.9755 ± 0.0001 | 0.782 ± 0.088 | 0.46 ± 0.01 | 0 ± 0 |
| scale_subset_25k | uwot | 2D | 14 | 3 | 0.1185 ± 0.0005 | 0.9968 ± 0.0002 | 0.9756 ± 0.0002 | 0.649 ± 0.177 | 4.66 ± 0.21 | 698 ± 0 |
| scale_subset_25k | uwot | 3D | 14 | 3 | 0.1442 ± 0.0025 | 0.9966 ± 0.0002 | 0.9819 ± 0.0003 | 0.705 ± 0.045 | 2.44 ± 0.05 | 3 ± 1 |
| scale_subset_200k | uwot | 2D | 14 | 3 | 0.0326 ± 0.0005 | 0.9980 ± 0.0001 | 0.9713 ± 0.0003 | 0.647 ± 0.264 | 74.44 ± 1.82 | 11755 ± 1 |
| scale_subset_200k | uwot | 3D | 14 | 3 | 0.0531 ± 0.0006 | 0.9980 ± 0.0001 | 0.9822 ± 0.0003 | 0.525 ± 0.161 | 40.41 ± 0.94 | 1822 ± 1812 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | uwot | 2D | 14 | 3 | 0.2193 ± 0.0009 | 0.9958 ± 0.0003 | 0.9653 ± 0.0004 |
| small_full | uwot | 3D | 14 | 3 | 0.2609 ± 0.0028 | 0.9958 ± 0.0002 | 0.9755 ± 0.0001 |
| scale_subset_25k | uwot | 2D | 14 | 3 | 0.1185 ± 0.0005 | 0.9968 ± 0.0002 | 0.9756 ± 0.0002 |
| scale_subset_25k | uwot | 3D | 14 | 3 | 0.1442 ± 0.0025 | 0.9966 ± 0.0002 | 0.9819 ± 0.0003 |
| scale_subset_200k | uwot | 2D | 14 | 3 | 0.0326 ± 0.0005 | 0.9980 ± 0.0001 | 0.9713 ± 0.0003 |
| scale_subset_200k | uwot | 3D | 14 | 3 | 0.0531 ± 0.0006 | 0.9980 ± 0.0001 | 0.9822 ± 0.0003 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| small_full | uwot | 0 | 2D | 14 | yes |  |
| small_full | uwot | 0 | 3D | 14 | yes |  |
| small_full | uwot | 1 | 2D | 14 | yes |  |
| small_full | uwot | 1 | 3D | 14 | yes |  |
| small_full | uwot | 2 | 2D | 14 | yes |  |
| small_full | uwot | 2 | 3D | 14 | yes |  |
| scale_subset_25k | uwot | 0 | 2D | 14 | yes |  |
| scale_subset_25k | uwot | 0 | 3D | 14 | yes |  |
| scale_subset_25k | uwot | 1 | 2D | 14 | yes |  |
| scale_subset_25k | uwot | 1 | 3D | 14 | yes |  |
| scale_subset_25k | uwot | 2 | 2D | 14 | yes |  |
| scale_subset_25k | uwot | 2 | 3D | 14 | yes |  |
| scale_subset_200k | uwot | 0 | 2D | 14 | yes |  |
| scale_subset_200k | uwot | 0 | 3D | 14 | yes |  |
| scale_subset_200k | uwot | 1 | 2D | 14 | yes |  |
| scale_subset_200k | uwot | 1 | 3D | 14 | yes |  |
| scale_subset_200k | uwot | 2 | 2D | 14 | yes |  |
| scale_subset_200k | uwot | 2 | 3D | 14 | yes |  |
