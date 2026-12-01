# Core cleanup P1 perf check (scale_200k)

Run `20261201T055709Z_b27dc23d` (2026-12-01): `perf_baseline.py --datasets scale_200k
--steps run_action,diffusion,run_actionet_backed --threads 4,all --trials 1`, same machine, build and
prerequisite cache as `BASELINE.md`. One trial per cell, so differences under ~5% are noise.

Wall time in seconds and peak RSS above baseline (dRSS, MB); P0 baseline -> P1.

| Step | Variant | t=4 wall | t=4 dRSS | t=all wall | t=all dRSS |
|---|---|---|---|---|---|
| run_action | default | 490.4 -> 350.7 | 3501 -> 4210 | 212.9 -> 197.2 | 4530 -> 4310 |
| diffusion | pagerank | 12.66 -> 6.35 | 11635 -> 6132 | 10.14 -> 4.03 | 11649 -> 6138 |
| run_actionet_backed | reduce_kernel | 68.2 -> 69.1 | 788 -> 949 | 47.0 -> 46.7 | 784 -> 870 |
| run_actionet_backed | run_actionet | 931.4 -> 784.8 | 15705 -> 12088 | 460.8 -> 420.1 | 17324 -> 14290 |
| run_actionet_backed | total | 1007.4 -> 860.9 | 16859 -> 13416 | 514.9 -> 473.7 | 18468 -> 15180 |

- `run_action`: largest-k-first dynamic scheduling of the k levels. At 4 threads the four largest levels
  now run together, which raises peak RSS by about 0.7 GB.
- `diffusion`: the empty-column diagonal fill in `normalizeGraph` no longer copies the graph into
  Armadillo's `std::map` cache.
- `run_actionet_backed`: both changes above, plus one deferred checkpoint instead of a full-file rewrite
  after every step.
