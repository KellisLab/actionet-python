# Layout quality (tests/benchmark_layout_quality.py)

Generated 2027-01-02T04:12:27Z. actionet-python `88a04fed6c0c941b96819f713f9352d87f8984fc`, libactionet `05ce89ca4de3cd8e1fe49f95db95c2934fdd9a6d`, INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz, 48 logical CPUs.

Runs: 1 (ok: 1).

Mean ± sd over seeds. Quality metrics at k = 15 on the fixed sample; Procrustes error against seed 0 (seeds other than 0 only). Wall time and dRSS (peak RSS above the start of the call) of the `layout_network` call.

## Per thread count

| dataset | engine | dims | threads | seeds | neighborhood pres. | label purity | trustworthiness | Procrustes vs seed 0 | wall s | dRSS MB |
|---|---|---|---|---|---|---|---|---|---|---|
| atlas | uwot (ref) | 2D | 16 | 2 | 0.0177 ± 0.0002 | 0.7055 ± 0.0006 | 0.9606 ± 0.0000 | 0.008 | 1033.67 ± 36.34 | 79661 ± 0 |
| atlas | actionet | 2D | 48 | 1 | 0.0178 | 0.7042 | 0.9600 | - | 454.40 | 17688 |
| atlas | uwot (ref) | 2D | 48 | 2 | 0.0177 ± 0.0002 | 0.7055 ± 0.0006 | 0.9606 ± 0.0000 | 0.008 | 671.49 ± 0.39 | 79662 ± 0 |
| atlas | uwot (ref) | 3D | 16 | 2 | 0.0716 ± 0.0002 | 0.8002 ± 0.0003 | 0.9860 ± 0.0001 | 0.012 | 691.75 ± 0.48 | 79484 ± 0 |
| atlas | actionet | 3D | 48 | 1 | 0.0724 | 0.7983 | 0.9858 | - | 275.24 | 17720 |
| atlas | uwot (ref) | 3D | 48 | 2 | 0.0716 ± 0.0002 | 0.8002 ± 0.0003 | 0.9860 ± 0.0001 | 0.012 | 454.48 ± 3.94 | 79472 ± 17 |

## Pooled over thread counts and seeds

| dataset | engine | dims | threads | runs | neighborhood pres. | label purity | trustworthiness |
|---|---|---|---|---|---|---|---|
| atlas | actionet | 2D | 48 | 1 | 0.0178 | 0.7042 | 0.9600 |
| atlas | uwot (ref) | 2D | 16,48 | 4 | 0.0177 ± 0.0001 | 0.7055 ± 0.0005 | 0.9606 ± 0.0000 |
| atlas | actionet | 3D | 48 | 1 | 0.0724 | 0.7983 | 0.9858 |
| atlas | uwot (ref) | 3D | 16,48 | 4 | 0.0716 ± 0.0002 | 0.8002 ± 0.0003 | 0.9860 ± 0.0001 |

## Determinism across thread counts (same seed)

| dataset | engine | seed | dims | threads | bitwise equal | Procrustes vs lowest thread count |
|---|---|---|---|---|---|---|
| atlas | actionet | 0 | 2D | 48 | yes |  |
| atlas | actionet | 0 | 3D | 48 | yes |  |

## PL.5 checks against uwot

Quality: new mean >= uwot mean - margin, margin = max(0.01, 2 x uwot's sd); slack = new mean - (uwot mean - margin). Pooled over thread counts and seeds.

| dataset | dims | engine | metric | uwot | new | new - uwot | margin | slack | pass |
|---|---|---|---|---|---|---|---|---|---|
| atlas | 2D | actionet | neighborhood_preservation | 0.0177 ± 0.0001 | 0.0178 | +0.0001 | 0.0100 | +0.0101 | yes |
| atlas | 2D | actionet | label_purity | 0.7055 ± 0.0005 | 0.7042 | -0.0013 | 0.0100 | +0.0087 | yes |
| atlas | 2D | actionet | trustworthiness | 0.9606 ± 0.0000 | 0.9600 | -0.0007 | 0.0100 | +0.0093 | yes |
| atlas | 3D | actionet | neighborhood_preservation | 0.0716 ± 0.0002 | 0.0724 | +0.0008 | 0.0100 | +0.0108 | yes |
| atlas | 3D | actionet | label_purity | 0.8002 ± 0.0003 | 0.7983 | -0.0019 | 0.0100 | +0.0081 | yes |
| atlas | 3D | actionet | trustworthiness | 0.9860 ± 0.0001 | 0.9858 | -0.0002 | 0.0100 | +0.0098 | yes |

6 of 6 quality rows pass; the smallest slack is +0.0081 (atlas 3D label_purity).

Wall time of the quality runs (not interleaved; see the interleaved timing for the check):

| dataset | dims | threads | engine | uwot s | new s | ratio | pass | uwot dRSS MB | new dRSS MB |
|---|---|---|---|---|---|---|---|---|---|
| atlas | 2D | 48 | actionet | 671.49 | 454.40 | 0.68 | yes | 79662 | 17688 |
| atlas | 3D | 48 | actionet | 454.48 | 275.24 | 0.61 | yes | 79472 | 17720 |

## Inputs shared with the reference

Reference runs: `/data/actionet_pl_check/results/pl_linux_atlas` (uwot).

| dataset | reference runs | same inputs (SHA-256) | same metric sample | same k |
|---|---|---|---|---|
| atlas | 4 | yes | yes | yes |
