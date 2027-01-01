# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-01T18:47:20Z. actionet-python `4ba48b86cd6e46d0f8509e44283f0f88776a1c0f`, libactionet `d05e2d4e7feba95cb9b55fea71793654da49f1cf`, INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz, 48 logical CPUs.

Runs: 8 (ok: 8).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| atlas | actionet | 2D | 16 | 2 | 0.0179 ± 0.0001 | 0.7039 ± 0.0004 | 0.9599 ± 0.0002 | 0.008 | 965.17 ± 9.04 | 17686 ± 0 |
| atlas | uwot | 2D | 16 | 2 | 0.0177 ± 0.0002 | 0.7055 ± 0.0006 | 0.9606 ± 0.0000 | 0.008 | 1033.67 ± 36.34 | 79661 ± 0 |
| atlas | actionet | 2D | 48 | 2 | 0.0179 ± 0.0001 | 0.7039 ± 0.0004 | 0.9599 ± 0.0002 | 0.008 | 588.53 ± 8.73 | 17687 ± 0 |
| atlas | uwot | 2D | 48 | 2 | 0.0177 ± 0.0002 | 0.7055 ± 0.0006 | 0.9606 ± 0.0000 | 0.008 | 671.49 ± 0.39 | 79662 ± 0 |
| atlas | actionet | 3D | 16 | 2 | 0.0724 ± 0.0000 | 0.7989 ± 0.0008 | 0.9858 ± 0.0000 | 0.012 | 563.41 ± 0.74 | 17720 ± 0 |
| atlas | uwot | 3D | 16 | 2 | 0.0716 ± 0.0002 | 0.8002 ± 0.0003 | 0.9860 ± 0.0001 | 0.012 | 691.75 ± 0.48 | 79484 ± 0 |
| atlas | actionet | 3D | 48 | 2 | 0.0724 ± 0.0000 | 0.7989 ± 0.0008 | 0.9858 ± 0.0000 | 0.012 | 331.78 ± 2.19 | 17720 ± 0 |
| atlas | uwot | 3D | 48 | 2 | 0.0716 ± 0.0002 | 0.8002 ± 0.0003 | 0.9860 ± 0.0001 | 0.012 | 454.48 ± 3.94 | 79472 ± 17 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| atlas | actionet | 2D | 16,48 | 4 | 0.0179 ± 0.0001 | 0.7039 ± 0.0003 | 0.9599 ± 0.0001 |
| atlas | uwot | 2D | 16,48 | 4 | 0.0177 ± 0.0001 | 0.7055 ± 0.0005 | 0.9606 ± 0.0000 |
| atlas | actionet | 3D | 16,48 | 4 | 0.0724 ± 0.0000 | 0.7989 ± 0.0007 | 0.9858 ± 0.0000 |
| atlas | uwot | 3D | 16,48 | 4 | 0.0716 ± 0.0002 | 0.8002 ± 0.0003 | 0.9860 ± 0.0001 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| atlas | actionet | 0 | 2D | 16,48 | yes |  |
| atlas | actionet | 0 | 3D | 16,48 | yes |  |
| atlas | actionet | 1 | 2D | 16,48 | yes |  |
| atlas | actionet | 1 | 3D | 16,48 | yes |  |
| atlas | uwot | 0 | 2D | 16,48 | yes |  |
| atlas | uwot | 0 | 3D | 16,48 | yes |  |
| atlas | uwot | 1 | 2D | 16,48 | yes |  |
| atlas | uwot | 1 | 3D | 16,48 | yes |  |

## PL.5 checks against uwot

Quality: new mean >= uwot mean - margin, margin = max(0.01, 2 x uwot's sd); slack = new mean - (uwot mean - margin). Pooled over thread counts and seeds.

| dataset | dims | engine | metric | uwot | new | new - uwot | margin | slack | pass |
|---|---|---|---|---|---|---|---|---|---|
| atlas | 2D | actionet | neighborhood_preservation | 0.0177 ± 0.0001 | 0.0179 | +0.0002 | 0.0100 | +0.0102 | yes |
| atlas | 2D | actionet | label_purity | 0.7055 ± 0.0005 | 0.7039 | -0.0016 | 0.0100 | +0.0084 | yes |
| atlas | 2D | actionet | trustworthiness | 0.9606 ± 0.0000 | 0.9599 | -0.0008 | 0.0100 | +0.0092 | yes |
| atlas | 3D | actionet | neighborhood_preservation | 0.0716 ± 0.0002 | 0.0724 | +0.0008 | 0.0100 | +0.0108 | yes |
| atlas | 3D | actionet | label_purity | 0.8002 ± 0.0003 | 0.7989 | -0.0013 | 0.0100 | +0.0087 | yes |
| atlas | 3D | actionet | trustworthiness | 0.9860 ± 0.0001 | 0.9858 | -0.0002 | 0.0100 | +0.0098 | yes |

6 of 6 quality rows pass; the smallest slack is +0.0084 (atlas 2D label_purity).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| atlas | 2D | 16 | actionet | 1033.67 | 965.17 | 0.93 | yes | 79661 | 17686 |
| atlas | 2D | 48 | actionet | 671.49 | 588.53 | 0.88 | yes | 79662 | 17687 |
| atlas | 3D | 16 | actionet | 691.75 | 563.41 | 0.81 | yes | 79484 | 17720 |
| atlas | 3D | 48 | actionet | 454.48 | 331.78 | 0.73 | yes | 79472 | 17720 |
