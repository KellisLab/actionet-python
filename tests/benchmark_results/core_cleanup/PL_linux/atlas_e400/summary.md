# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T22:13:55Z. actionet-python `4ba48b86cd6e46d0f8509e44283f0f88776a1c0f`, libactionet `d05e2d4e7feba95cb9b55fea71793654da49f1cf`, INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz, 48 logical CPUs.

Runs: 1 (ok: 1).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| atlas | actionet | 2D | 48 | 1 | 0.0228 | 0.7616 | 0.9792 | - | 2366.95 | 17687 |
| atlas | actionet | 3D | 48 | 1 | 0.0803 | 0.8026 | 0.9889 | - | 1336.35 | 17720 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| atlas | actionet | 2D | 48 | 1 | 0.0228 | 0.7616 | 0.9792 |
| atlas | actionet | 3D | 48 | 1 | 0.0803 | 0.8026 | 0.9889 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| atlas | actionet | 0 | 2D | 48 | yes |  |
| atlas | actionet | 0 | 3D | 48 | yes |  |
