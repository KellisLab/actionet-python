# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T20:40:41Z. actionet-python `4ba48b86cd6e46d0f8509e44283f0f88776a1c0f`, libactionet `d05e2d4e7feba95cb9b55fea71793654da49f1cf`, INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz, 48 logical CPUs.

Runs: 72 (ok: 72).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 1 | 3 | 0.2529 ± 0.0008 | 0.9958 ± 0.0003 | 0.9638 ± 0.0001 | 0.078 ± 0.031 | 5.58 ± 0.12 | 17 ± 0 |
| small_full | uwot | 2D | 1 | 3 | 0.2528 ± 0.0002 | 0.9958 ± 0.0001 | 0.9639 ± 0.0003 | 0.049 ± 0.005 | 4.62 ± 0.12 | 77 ± 0 |
| small_full | actionet | 2D | 4 | 3 | 0.2529 ± 0.0008 | 0.9958 ± 0.0003 | 0.9638 ± 0.0001 | 0.078 ± 0.031 | 1.46 ± 0.02 | 18 ± 0 |
| small_full | uwot | 2D | 4 | 3 | 0.2528 ± 0.0002 | 0.9958 ± 0.0001 | 0.9639 ± 0.0003 | 0.049 ± 0.005 | 1.25 ± 0.01 | 77 ± 0 |
| small_full | actionet | 2D | 16 | 3 | 0.2529 ± 0.0008 | 0.9958 ± 0.0003 | 0.9638 ± 0.0001 | 0.078 ± 0.031 | 0.44 ± 0.01 | 18 ± 0 |
| small_full | uwot | 2D | 16 | 3 | 0.2528 ± 0.0002 | 0.9958 ± 0.0001 | 0.9639 ± 0.0003 | 0.049 ± 0.005 | 0.39 ± 0.00 | 78 ± 0 |
| small_full | actionet | 2D | 48 | 3 | 0.2529 ± 0.0008 | 0.9958 ± 0.0003 | 0.9638 ± 0.0001 | 0.078 ± 0.031 | 1.48 ± 0.00 | 18 ± 0 |
| small_full | uwot | 2D | 48 | 3 | 0.2528 ± 0.0002 | 0.9958 ± 0.0001 | 0.9639 ± 0.0003 | 0.049 ± 0.005 | 1.30 ± 0.00 | 78 ± 0 |
| small_full | actionet | 3D | 1 | 3 | 0.3663 ± 0.0008 | 0.9961 ± 0.0001 | 0.9790 ± 0.0000 | 0.113 ± 0.014 | 3.18 ± 0.08 | 15 ± 0 |
| small_full | uwot | 3D | 1 | 3 | 0.3639 ± 0.0004 | 0.9961 ± 0.0002 | 0.9789 ± 0.0001 | 0.134 ± 0.025 | 2.72 ± 0.10 | 60 ± 0 |
| small_full | actionet | 3D | 4 | 3 | 0.3663 ± 0.0008 | 0.9961 ± 0.0001 | 0.9790 ± 0.0000 | 0.113 ± 0.014 | 0.85 ± 0.01 | 15 ± 0 |
| small_full | uwot | 3D | 4 | 3 | 0.3639 ± 0.0004 | 0.9961 ± 0.0002 | 0.9789 ± 0.0001 | 0.134 ± 0.025 | 0.73 ± 0.02 | 60 ± 0 |
| small_full | actionet | 3D | 16 | 3 | 0.3663 ± 0.0008 | 0.9961 ± 0.0001 | 0.9790 ± 0.0000 | 0.113 ± 0.014 | 0.26 ± 0.00 | 15 ± 0 |
| small_full | uwot | 3D | 16 | 3 | 0.3639 ± 0.0004 | 0.9961 ± 0.0002 | 0.9789 ± 0.0001 | 0.134 ± 0.025 | 0.24 ± 0.00 | 60 ± 0 |
| small_full | actionet | 3D | 48 | 3 | 0.3663 ± 0.0008 | 0.9961 ± 0.0001 | 0.9790 ± 0.0000 | 0.113 ± 0.014 | 0.76 ± 0.01 | 15 ± 0 |
| small_full | uwot | 3D | 48 | 3 | 0.3639 ± 0.0004 | 0.9961 ± 0.0002 | 0.9789 ± 0.0001 | 0.134 ± 0.025 | 0.68 ± 0.01 | 60 ± 0 |
| scale_subset_25k | actionet | 2D | 1 | 3 | 0.1484 ± 0.0005 | 0.9943 ± 0.0006 | 0.9743 ± 0.0001 | 0.088 ± 0.017 | 38.97 ± 0.19 | 108 ± 0 |
| scale_subset_25k | uwot | 2D | 1 | 3 | 0.1484 ± 0.0010 | 0.9939 ± 0.0003 | 0.9741 ± 0.0001 | 0.146 ± 0.017 | 31.97 ± 0.46 | 487 ± 0 |
| scale_subset_25k | actionet | 2D | 4 | 3 | 0.1484 ± 0.0005 | 0.9943 ± 0.0006 | 0.9743 ± 0.0001 | 0.088 ± 0.017 | 10.05 ± 0.08 | 108 ± 0 |
| scale_subset_25k | uwot | 2D | 4 | 3 | 0.1484 ± 0.0010 | 0.9939 ± 0.0003 | 0.9741 ± 0.0001 | 0.146 ± 0.017 | 9.15 ± 0.07 | 487 ± 0 |
| scale_subset_25k | actionet | 2D | 16 | 3 | 0.1484 ± 0.0005 | 0.9943 ± 0.0006 | 0.9743 ± 0.0001 | 0.088 ± 0.017 | 2.70 ± 0.03 | 108 ± 0 |
| scale_subset_25k | uwot | 2D | 16 | 3 | 0.1484 ± 0.0010 | 0.9939 ± 0.0003 | 0.9741 ± 0.0001 | 0.146 ± 0.017 | 2.91 ± 0.02 | 487 ± 0 |
| scale_subset_25k | actionet | 2D | 48 | 3 | 0.1484 ± 0.0005 | 0.9943 ± 0.0006 | 0.9743 ± 0.0001 | 0.088 ± 0.017 | 3.01 ± 0.01 | 109 ± 0 |
| scale_subset_25k | uwot | 2D | 48 | 3 | 0.1484 ± 0.0010 | 0.9939 ± 0.0003 | 0.9741 ± 0.0001 | 0.146 ± 0.017 | 3.43 ± 0.05 | 488 ± 0 |
| scale_subset_25k | actionet | 3D | 1 | 3 | 0.2385 ± 0.0010 | 0.9972 ± 0.0001 | 0.9846 ± 0.0000 | 0.095 ± 0.039 | 22.79 ± 0.18 | 107 ± 0 |
| scale_subset_25k | uwot | 3D | 1 | 3 | 0.2373 ± 0.0007 | 0.9972 ± 0.0001 | 0.9845 ± 0.0000 | 0.172 ± 0.015 | 18.98 ± 0.43 | 472 ± 0 |
| scale_subset_25k | actionet | 3D | 4 | 3 | 0.2385 ± 0.0010 | 0.9972 ± 0.0001 | 0.9846 ± 0.0000 | 0.095 ± 0.039 | 5.78 ± 0.04 | 107 ± 0 |
| scale_subset_25k | uwot | 3D | 4 | 3 | 0.2373 ± 0.0007 | 0.9972 ± 0.0001 | 0.9845 ± 0.0000 | 0.172 ± 0.015 | 5.40 ± 0.06 | 472 ± 0 |
| scale_subset_25k | actionet | 3D | 16 | 3 | 0.2385 ± 0.0010 | 0.9972 ± 0.0001 | 0.9846 ± 0.0000 | 0.095 ± 0.039 | 1.56 ± 0.02 | 107 ± 0 |
| scale_subset_25k | uwot | 3D | 16 | 3 | 0.2373 ± 0.0007 | 0.9972 ± 0.0001 | 0.9845 ± 0.0000 | 0.172 ± 0.015 | 1.84 ± 0.00 | 472 ± 0 |
| scale_subset_25k | actionet | 3D | 48 | 3 | 0.2385 ± 0.0010 | 0.9972 ± 0.0001 | 0.9846 ± 0.0000 | 0.095 ± 0.039 | 1.68 ± 0.02 | 107 ± 0 |
| scale_subset_25k | uwot | 3D | 48 | 3 | 0.2373 ± 0.0007 | 0.9972 ± 0.0001 | 0.9845 ± 0.0000 | 0.172 ± 0.015 | 2.11 ± 0.01 | 472 ± 0 |
| scale_subset_200k | actionet | 2D | 1 | 3 | 0.0422 ± 0.0001 | 0.9605 ± 0.0006 | 0.9486 ± 0.0003 | 0.019 ± 0.002 | 859.46 ± 18.12 | 1812 ± 0 |
| scale_subset_200k | uwot | 2D | 1 | 3 | 0.0418 ± 0.0002 | 0.9600 ± 0.0002 | 0.9483 ± 0.0001 | 0.016 ± 0.002 | 688.58 ± 11.24 | 8166 ± 0 |
| scale_subset_200k | actionet | 2D | 4 | 3 | 0.0422 ± 0.0001 | 0.9605 ± 0.0006 | 0.9486 ± 0.0003 | 0.019 ± 0.002 | 208.24 ± 5.18 | 1812 ± 0 |
| scale_subset_200k | uwot | 2D | 4 | 3 | 0.0418 ± 0.0002 | 0.9600 ± 0.0002 | 0.9483 ± 0.0001 | 0.016 ± 0.002 | 186.43 ± 2.28 | 8167 ± 0 |
| scale_subset_200k | actionet | 2D | 16 | 3 | 0.0422 ± 0.0001 | 0.9605 ± 0.0006 | 0.9486 ± 0.0003 | 0.019 ± 0.002 | 53.15 ± 1.53 | 1812 ± 0 |
| scale_subset_200k | uwot | 2D | 16 | 3 | 0.0418 ± 0.0002 | 0.9600 ± 0.0002 | 0.9483 ± 0.0001 | 0.016 ± 0.002 | 66.34 ± 2.55 | 8168 ± 0 |
| scale_subset_200k | actionet | 2D | 48 | 3 | 0.0422 ± 0.0001 | 0.9605 ± 0.0006 | 0.9486 ± 0.0003 | 0.019 ± 0.002 | 29.63 ± 0.94 | 1813 ± 0 |
| scale_subset_200k | uwot | 2D | 48 | 3 | 0.0418 ± 0.0002 | 0.9600 ± 0.0002 | 0.9483 ± 0.0001 | 0.016 ± 0.002 | 51.70 ± 1.92 | 8166 ± 0 |
| scale_subset_200k | actionet | 3D | 1 | 3 | 0.1092 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.024 ± 0.003 | 545.36 ± 2.72 | 1812 ± 0 |
| scale_subset_200k | uwot | 3D | 1 | 3 | 0.1084 ± 0.0005 | 0.9982 ± 0.0001 | 0.9843 ± 0.0000 | 0.022 ± 0.003 | 514.69 ± 0.67 | 8135 ± 0 |
| scale_subset_200k | actionet | 3D | 4 | 3 | 0.1092 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.024 ± 0.003 | 136.71 ± 1.02 | 1812 ± 0 |
| scale_subset_200k | uwot | 3D | 4 | 3 | 0.1084 ± 0.0005 | 0.9982 ± 0.0001 | 0.9843 ± 0.0000 | 0.022 ± 0.003 | 145.15 ± 0.70 | 8135 ± 1 |
| scale_subset_200k | actionet | 3D | 16 | 3 | 0.1092 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.024 ± 0.003 | 34.82 ± 0.10 | 1812 ± 0 |
| scale_subset_200k | uwot | 3D | 16 | 3 | 0.1084 ± 0.0005 | 0.9982 ± 0.0001 | 0.9843 ± 0.0000 | 0.022 ± 0.003 | 49.58 ± 0.31 | 8136 ± 1 |
| scale_subset_200k | actionet | 3D | 48 | 3 | 0.1092 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.024 ± 0.003 | 19.48 ± 0.08 | 1812 ± 0 |
| scale_subset_200k | uwot | 3D | 48 | 3 | 0.1084 ± 0.0005 | 0.9982 ± 0.0001 | 0.9843 ± 0.0000 | 0.022 ± 0.003 | 37.05 ± 3.28 | 8135 ± 1 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| small_full | actionet | 2D | 1,4,16,48 | 12 | 0.2529 ± 0.0006 | 0.9958 ± 0.0003 | 0.9638 ± 0.0001 |
| small_full | uwot | 2D | 1,4,16,48 | 12 | 0.2528 ± 0.0002 | 0.9958 ± 0.0001 | 0.9639 ± 0.0002 |
| small_full | actionet | 3D | 1,4,16,48 | 12 | 0.3663 ± 0.0007 | 0.9961 ± 0.0001 | 0.9790 ± 0.0000 |
| small_full | uwot | 3D | 1,4,16,48 | 12 | 0.3639 ± 0.0003 | 0.9961 ± 0.0002 | 0.9789 ± 0.0001 |
| scale_subset_25k | actionet | 2D | 1,4,16,48 | 12 | 0.1484 ± 0.0004 | 0.9943 ± 0.0005 | 0.9743 ± 0.0001 |
| scale_subset_25k | uwot | 2D | 1,4,16,48 | 12 | 0.1484 ± 0.0008 | 0.9939 ± 0.0002 | 0.9741 ± 0.0001 |
| scale_subset_25k | actionet | 3D | 1,4,16,48 | 12 | 0.2385 ± 0.0008 | 0.9972 ± 0.0001 | 0.9846 ± 0.0000 |
| scale_subset_25k | uwot | 3D | 1,4,16,48 | 12 | 0.2373 ± 0.0006 | 0.9972 ± 0.0001 | 0.9845 ± 0.0000 |
| scale_subset_200k | actionet | 2D | 1,4,16,48 | 12 | 0.0422 ± 0.0001 | 0.9605 ± 0.0005 | 0.9486 ± 0.0003 |
| scale_subset_200k | uwot | 2D | 1,4,16,48 | 12 | 0.0418 ± 0.0002 | 0.9600 ± 0.0002 | 0.9483 ± 0.0001 |
| scale_subset_200k | actionet | 3D | 1,4,16,48 | 12 | 0.1092 ± 0.0003 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 |
| scale_subset_200k | uwot | 3D | 1,4,16,48 | 12 | 0.1084 ± 0.0004 | 0.9982 ± 0.0001 | 0.9843 ± 0.0000 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| small_full | actionet | 0 | 2D | 1,4,16,48 | yes |  |
| small_full | actionet | 0 | 3D | 1,4,16,48 | yes |  |
| small_full | actionet | 1 | 2D | 1,4,16,48 | yes |  |
| small_full | actionet | 1 | 3D | 1,4,16,48 | yes |  |
| small_full | actionet | 2 | 2D | 1,4,16,48 | yes |  |
| small_full | actionet | 2 | 3D | 1,4,16,48 | yes |  |
| small_full | uwot | 0 | 2D | 1,4,16,48 | yes |  |
| small_full | uwot | 0 | 3D | 1,4,16,48 | yes |  |
| small_full | uwot | 1 | 2D | 1,4,16,48 | yes |  |
| small_full | uwot | 1 | 3D | 1,4,16,48 | yes |  |
| small_full | uwot | 2 | 2D | 1,4,16,48 | yes |  |
| small_full | uwot | 2 | 3D | 1,4,16,48 | yes |  |
| scale_subset_25k | actionet | 0 | 2D | 1,4,16,48 | yes |  |
| scale_subset_25k | actionet | 0 | 3D | 1,4,16,48 | yes |  |
| scale_subset_25k | actionet | 1 | 2D | 1,4,16,48 | yes |  |
| scale_subset_25k | actionet | 1 | 3D | 1,4,16,48 | yes |  |
| scale_subset_25k | actionet | 2 | 2D | 1,4,16,48 | yes |  |
| scale_subset_25k | actionet | 2 | 3D | 1,4,16,48 | yes |  |
| scale_subset_25k | uwot | 0 | 2D | 1,4,16,48 | yes |  |
| scale_subset_25k | uwot | 0 | 3D | 1,4,16,48 | yes |  |
| scale_subset_25k | uwot | 1 | 2D | 1,4,16,48 | yes |  |
| scale_subset_25k | uwot | 1 | 3D | 1,4,16,48 | yes |  |
| scale_subset_25k | uwot | 2 | 2D | 1,4,16,48 | yes |  |
| scale_subset_25k | uwot | 2 | 3D | 1,4,16,48 | yes |  |
| scale_subset_200k | actionet | 0 | 2D | 1,4,16,48 | yes |  |
| scale_subset_200k | actionet | 0 | 3D | 1,4,16,48 | yes |  |
| scale_subset_200k | actionet | 1 | 2D | 1,4,16,48 | yes |  |
| scale_subset_200k | actionet | 1 | 3D | 1,4,16,48 | yes |  |
| scale_subset_200k | actionet | 2 | 2D | 1,4,16,48 | yes |  |
| scale_subset_200k | actionet | 2 | 3D | 1,4,16,48 | yes |  |
| scale_subset_200k | uwot | 0 | 2D | 1,4,16,48 | yes |  |
| scale_subset_200k | uwot | 0 | 3D | 1,4,16,48 | yes |  |
| scale_subset_200k | uwot | 1 | 2D | 1,4,16,48 | yes |  |
| scale_subset_200k | uwot | 1 | 3D | 1,4,16,48 | yes |  |
| scale_subset_200k | uwot | 2 | 2D | 1,4,16,48 | yes |  |
| scale_subset_200k | uwot | 2 | 3D | 1,4,16,48 | yes |  |

## PL.5 checks against uwot

Quality: new mean >= uwot mean - margin, margin = max(0.01, 2 x uwot's sd); slack = new mean - (uwot mean - margin). Pooled over thread counts and seeds.

| dataset | dims | engine | metric | uwot | new | new - uwot | margin | slack | pass |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | actionet | neighborhood_preservation | 0.2528 ± 0.0002 | 0.2529 | +0.0002 | 0.0100 | +0.0102 | yes |
| small_full | 2D | actionet | label_purity | 0.9958 ± 0.0001 | 0.9958 | -0.0001 | 0.0100 | +0.0099 | yes |
| small_full | 2D | actionet | trustworthiness | 0.9639 ± 0.0002 | 0.9638 | -0.0001 | 0.0100 | +0.0099 | yes |
| small_full | 3D | actionet | neighborhood_preservation | 0.3639 ± 0.0003 | 0.3663 | +0.0024 | 0.0100 | +0.0124 | yes |
| small_full | 3D | actionet | label_purity | 0.9961 ± 0.0002 | 0.9961 | -0.0001 | 0.0100 | +0.0099 | yes |
| small_full | 3D | actionet | trustworthiness | 0.9789 ± 0.0001 | 0.9790 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_25k | 2D | actionet | neighborhood_preservation | 0.1484 ± 0.0008 | 0.1484 | +0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_25k | 2D | actionet | label_purity | 0.9939 ± 0.0002 | 0.9943 | +0.0004 | 0.0100 | +0.0104 | yes |
| scale_subset_25k | 2D | actionet | trustworthiness | 0.9741 ± 0.0001 | 0.9743 | +0.0001 | 0.0100 | +0.0101 | yes |
| scale_subset_25k | 3D | actionet | neighborhood_preservation | 0.2373 ± 0.0006 | 0.2385 | +0.0012 | 0.0100 | +0.0112 | yes |
| scale_subset_25k | 3D | actionet | label_purity | 0.9972 ± 0.0001 | 0.9972 | -0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_25k | 3D | actionet | trustworthiness | 0.9845 ± 0.0000 | 0.9846 | +0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_200k | 2D | actionet | neighborhood_preservation | 0.0418 ± 0.0002 | 0.0422 | +0.0004 | 0.0100 | +0.0104 | yes |
| scale_subset_200k | 2D | actionet | label_purity | 0.9600 ± 0.0002 | 0.9605 | +0.0006 | 0.0100 | +0.0106 | yes |
| scale_subset_200k | 2D | actionet | trustworthiness | 0.9483 ± 0.0001 | 0.9486 | +0.0003 | 0.0100 | +0.0103 | yes |
| scale_subset_200k | 3D | actionet | neighborhood_preservation | 0.1084 ± 0.0004 | 0.1092 | +0.0008 | 0.0100 | +0.0108 | yes |
| scale_subset_200k | 3D | actionet | label_purity | 0.9982 ± 0.0001 | 0.9981 | -0.0000 | 0.0100 | +0.0100 | yes |
| scale_subset_200k | 3D | actionet | trustworthiness | 0.9843 ± 0.0000 | 0.9843 | +0.0000 | 0.0100 | +0.0100 | yes |

18 of 18 quality rows pass; the smallest slack is +0.0099 (small_full 2D trustworthiness).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| small_full | 2D | 1 | actionet | 4.62 | 5.58 | 1.21 | NO | 77 | 17 |
| small_full | 2D | 4 | actionet | 1.25 | 1.46 | 1.16 | NO | 77 | 18 |
| small_full | 2D | 16 | actionet | 0.39 | 0.44 | 1.15 | NO | 78 | 18 |
| small_full | 2D | 48 | actionet | 1.30 | 1.48 | 1.14 | NO | 78 | 18 |
| small_full | 3D | 1 | actionet | 2.72 | 3.18 | 1.17 | NO | 60 | 15 |
| small_full | 3D | 4 | actionet | 0.73 | 0.85 | 1.17 | NO | 60 | 15 |
| small_full | 3D | 16 | actionet | 0.24 | 0.26 | 1.11 | NO | 60 | 15 |
| small_full | 3D | 48 | actionet | 0.68 | 0.76 | 1.13 | NO | 60 | 15 |
| scale_subset_25k | 2D | 1 | actionet | 31.97 | 38.97 | 1.22 | NO | 487 | 108 |
| scale_subset_25k | 2D | 4 | actionet | 9.15 | 10.05 | 1.10 | NO | 487 | 108 |
| scale_subset_25k | 2D | 16 | actionet | 2.91 | 2.70 | 0.93 | yes | 487 | 108 |
| scale_subset_25k | 2D | 48 | actionet | 3.43 | 3.01 | 0.88 | yes | 488 | 109 |
| scale_subset_25k | 3D | 1 | actionet | 18.98 | 22.79 | 1.20 | NO | 472 | 107 |
| scale_subset_25k | 3D | 4 | actionet | 5.40 | 5.78 | 1.07 | NO | 472 | 107 |
| scale_subset_25k | 3D | 16 | actionet | 1.84 | 1.56 | 0.84 | yes | 472 | 107 |
| scale_subset_25k | 3D | 48 | actionet | 2.11 | 1.68 | 0.80 | yes | 472 | 107 |
| scale_subset_200k | 2D | 1 | actionet | 688.58 | 859.46 | 1.25 | NO | 8166 | 1812 |
| scale_subset_200k | 2D | 4 | actionet | 186.43 | 208.24 | 1.12 | NO | 8167 | 1812 |
| scale_subset_200k | 2D | 16 | actionet | 66.34 | 53.15 | 0.80 | yes | 8168 | 1812 |
| scale_subset_200k | 2D | 48 | actionet | 51.70 | 29.63 | 0.57 | yes | 8166 | 1813 |
| scale_subset_200k | 3D | 1 | actionet | 514.69 | 545.36 | 1.06 | NO | 8135 | 1812 |
| scale_subset_200k | 3D | 4 | actionet | 145.15 | 136.71 | 0.94 | yes | 8135 | 1812 |
| scale_subset_200k | 3D | 16 | actionet | 49.58 | 34.82 | 0.70 | yes | 8136 | 1812 |
| scale_subset_200k | 3D | 48 | actionet | 37.05 | 19.48 | 0.53 | yes | 8135 | 1812 |

## Interleaved timing (`timing`)

Seed 0; the arms alternate within each repeat (A B A B). Median of the repeats of the `layout_network` call. External load is the average number of cores kept busy by other processes during the run.

| dataset | threads | dims | arm | runs | wall s | median s | dRSS MB | max external cores | same bytes as |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 2 | 40.34, 40.29 | 40.31 | 108 | 0.0 | yes (quality run) |
| scale_subset_25k | 1 | 2D | uwot | 2 | 32.89, 32.72 | 32.80 | 487 | 0.1 | yes (quality run) |
| scale_subset_25k | 1 | 3D | actionet | 2 | 23.17, 23.29 | 23.23 | 107 | 0.0 | yes (quality run) |
| scale_subset_25k | 1 | 3D | uwot | 2 | 19.42, 19.44 | 19.43 | 472 | 0.1 | yes (quality run) |
| scale_subset_25k | 16 | 2D | actionet | 2 | 2.77, 2.75 | 2.76 | 108 | 0.0 | yes (quality run) |
| scale_subset_25k | 16 | 2D | uwot | 2 | 2.93, 2.98 | 2.96 | 487 | 0.0 | yes (quality run) |
| scale_subset_25k | 16 | 3D | actionet | 2 | 1.64, 1.59 | 1.62 | 107 | 0.0 | yes (quality run) |
| scale_subset_25k | 16 | 3D | uwot | 2 | 1.88, 1.87 | 1.88 | 472 | 0.0 | yes (quality run) |
| scale_subset_25k | 48 | 2D | actionet | 2 | 1.76, 1.79 | 1.77 | 108 | 0.0 | yes (quality run) |
| scale_subset_25k | 48 | 2D | uwot | 2 | 1.93, 2.04 | 1.98 | 488 | 0.0 | yes (quality run) |
| scale_subset_25k | 48 | 3D | actionet | 2 | 1.06, 0.98 | 1.02 | 107 | 0.0 | yes (quality run) |
| scale_subset_25k | 48 | 3D | uwot | 2 | 1.34, 1.34 | 1.34 | 472 | 0.0 | yes (quality run) |
| scale_subset_200k | 1 | 2D | actionet | 2 | 837.60, 823.12 | 830.36 | 1812 | 0.0 | yes (quality run) |
| scale_subset_200k | 1 | 2D | uwot | 2 | 762.52, 722.13 | 742.33 | 8166 | 0.0 | yes (quality run) |
| scale_subset_200k | 1 | 3D | actionet | 2 | 544.12, 545.58 | 544.85 | 1812 | 0.0 | yes (quality run) |
| scale_subset_200k | 1 | 3D | uwot | 2 | 524.36, 514.97 | 519.67 | 8135 | 0.0 | yes (quality run) |
| scale_subset_200k | 16 | 2D | actionet | 2 | 52.56, 58.16 | 55.36 | 1812 | 0.1 | yes (quality run) |
| scale_subset_200k | 16 | 2D | uwot | 2 | 66.57, 65.11 | 65.84 | 8168 | 0.1 | yes (quality run) |
| scale_subset_200k | 16 | 3D | actionet | 2 | 34.58, 35.49 | 35.03 | 1812 | 0.1 | yes (quality run) |
| scale_subset_200k | 16 | 3D | uwot | 2 | 50.46, 48.98 | 49.72 | 8135 | 0.1 | yes (quality run) |
| scale_subset_200k | 48 | 2D | actionet | 2 | 29.89, 29.81 | 29.85 | 1813 | 0.0 | yes (quality run) |
| scale_subset_200k | 48 | 2D | uwot | 2 | 41.31, 42.55 | 41.93 | 8166 | 0.0 | yes (quality run) |
| scale_subset_200k | 48 | 3D | actionet | 2 | 19.46, 19.41 | 19.43 | 1812 | 0.0 | yes (quality run) |
| scale_subset_200k | 48 | 3D | uwot | 2 | 31.78, 31.57 | 31.67 | 8135 | 0.0 | yes (quality run) |

| dataset | threads | dims | arm | uwot median s | median s | ratio | no slower than uwot | uwot dRSS MB | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| scale_subset_25k | 1 | 2D | actionet | 32.80 | 40.31 | 1.23 | NO | 487 | 108 |
| scale_subset_25k | 1 | 3D | actionet | 19.43 | 23.23 | 1.20 | NO | 472 | 107 |
| scale_subset_25k | 16 | 2D | actionet | 2.96 | 2.76 | 0.93 | yes | 487 | 108 |
| scale_subset_25k | 16 | 3D | actionet | 1.88 | 1.62 | 0.86 | yes | 472 | 107 |
| scale_subset_25k | 48 | 2D | actionet | 1.98 | 1.77 | 0.89 | yes | 488 | 108 |
| scale_subset_25k | 48 | 3D | actionet | 1.34 | 1.02 | 0.76 | yes | 472 | 107 |
| scale_subset_200k | 1 | 2D | actionet | 742.33 | 830.36 | 1.12 | NO | 8166 | 1812 |
| scale_subset_200k | 1 | 3D | actionet | 519.67 | 544.85 | 1.05 | NO | 8135 | 1812 |
| scale_subset_200k | 16 | 2D | actionet | 65.84 | 55.36 | 0.84 | yes | 8168 | 1812 |
| scale_subset_200k | 16 | 3D | actionet | 49.72 | 35.03 | 0.70 | yes | 8135 | 1812 |
| scale_subset_200k | 48 | 2D | actionet | 41.93 | 29.85 | 0.71 | yes | 8166 | 1813 |
| scale_subset_200k | 48 | 3D | actionet | 31.67 | 19.43 | 0.61 | yes | 8135 | 1812 |

Pairs: 12 attempts, 0 repeated because of external load.
