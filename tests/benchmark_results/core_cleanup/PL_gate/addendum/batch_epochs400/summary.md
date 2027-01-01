# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T06:48:04Z. actionet-python `75b5ee163fb10c8cc150d40fd6ae327a56826c75`, libactionet `4c268ae31fc82940ca3c9949bc2ba4614dbafe52`, Apple M4 Pro, 14 logical CPUs.

Runs: 2 (ok: 2).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | actionet | 2D | 14 | 1 | 0.0485 | 0.9982 | 0.9707 | - | 108.22 | 1813 |
| scale_subset_200k | uwot | 2D | 14 | 1 | 0.0492 | 0.9983 | 0.9708 | - | 162.07 | 11753 |
| scale_subset_200k | actionet | 3D | 14 | 1 | 0.1146 | 0.9984 | 0.9854 | - | 64.41 | 5 |
| scale_subset_200k | uwot | 3D | 14 | 1 | 0.1132 | 0.9984 | 0.9853 | - | 81.40 | 3636 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| scale_subset_200k | actionet | 2D | 14 | 1 | 0.0485 | 0.9982 | 0.9707 |
| scale_subset_200k | uwot | 2D | 14 | 1 | 0.0492 | 0.9983 | 0.9708 |
| scale_subset_200k | actionet | 3D | 14 | 1 | 0.1146 | 0.9984 | 0.9854 |
| scale_subset_200k | uwot | 3D | 14 | 1 | 0.1132 | 0.9984 | 0.9853 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| scale_subset_200k | actionet | 0 | 2D | 14 | yes |  |
| scale_subset_200k | actionet | 0 | 3D | 14 | yes |  |
| scale_subset_200k | uwot | 0 | 2D | 14 | yes |  |
| scale_subset_200k | uwot | 0 | 3D | 14 | yes |  |

## PL.5 checks against uwot

Quality: new mean >= uwot mean - margin, margin = max(0.01, 2 x uwot's sd); slack = new mean - (uwot mean - margin). Pooled over thread counts and seeds.

| dataset | dims | engine | metric | uwot | new | new - uwot | margin | slack | pass |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | 2D | actionet | neighborhood_preservation | 0.0492 ± 0.0000 | 0.0485 | -0.0006 | 0.0100 | +0.0094 | yes |
| scale_subset_200k | 2D | actionet | label_purity | 0.9983 ± 0.0000 | 0.9982 | -0.0001 | 0.0100 | +0.0099 | yes |
| scale_subset_200k | 2D | actionet | trustworthiness | 0.9708 ± 0.0000 | 0.9707 | -0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_200k | 3D | actionet | neighborhood_preservation | 0.1132 ± 0.0000 | 0.1146 | +0.0014 | 0.0100 | +0.0114 | yes |
| scale_subset_200k | 3D | actionet | label_purity | 0.9984 ± 0.0000 | 0.9984 | -0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_200k | 3D | actionet | trustworthiness | 0.9853 ± 0.0000 | 0.9854 | +0.0001 | 0.0100 | +0.0101 | yes |

6 of 6 quality rows pass; the smallest slack is +0.0094 (scale_subset_200k 2D neighborhood_preservation).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_200k | 2D | 14 | actionet | 162.07 | 108.22 | 0.67 | yes | 11753 | 1813 |
| scale_subset_200k | 3D | 14 | actionet | 81.40 | 64.41 | 0.79 | yes | 3636 | 5 |
