# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T06:12:20Z. actionet-python `75b5ee163fb10c8cc150d40fd6ae327a56826c75`, libactionet `4c268ae31fc82940ca3c9949bc2ba4614dbafe52`, Apple M4 Pro, 14 logical CPUs.

Runs: 3 (ok: 3).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | uwot | 2D | 14 | 3 | 0.1523 ± 0.0017 | 0.9718 ± 0.0017 | 0.9585 ± 0.0019 | 0.069 ± 0.011 | 2.43 ± 0.06 | 698 ± 1 |
| scale_subset_25k | uwot | 3D | 14 | 3 | 0.2246 ± 0.0004 | 0.9924 ± 0.0013 | 0.9814 ± 0.0008 | 0.147 ± 0.076 | 1.47 ± 0.18 | 2 ± 0 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| scale_subset_25k | uwot | 2D | 14 | 3 | 0.1523 ± 0.0017 | 0.9718 ± 0.0017 | 0.9585 ± 0.0019 |
| scale_subset_25k | uwot | 3D | 14 | 3 | 0.2246 ± 0.0004 | 0.9924 ± 0.0013 | 0.9814 ± 0.0008 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| scale_subset_25k | uwot | 0 | 2D | 14 | yes |  |
| scale_subset_25k | uwot | 0 | 3D | 14 | yes |  |
| scale_subset_25k | uwot | 1 | 2D | 14 | yes |  |
| scale_subset_25k | uwot | 1 | 3D | 14 | yes |  |
| scale_subset_25k | uwot | 2 | 2D | 14 | yes |  |
| scale_subset_25k | uwot | 2 | 3D | 14 | yes |  |
