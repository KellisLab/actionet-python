# PL.1 reference: layout quality of the uwot engine

Reference numbers of the current (uwot) engine of `layout_network`, captured on 2026-12-31 with
`tests/benchmark_layout_quality.py` for the PL.5 gate (`plans/core_cleanup/PL_umap_layout.md`). uwot
was run as a black box. After Stage 3 these files are the only record of the uwot layouts.

## Build and machine

- actionet-python `2c7c20d` (branch `feature/umap-layout-ref`, the `dev-core-cleanup` tip), libactionet
  `ccd4325` (detached). The benchmark script was not committed yet during the capture and is committed
  with these results.
- Built with `pip install --no-deps -e .`. `actionet.build_info()`:
  - actionet 0.5.0, built from `2c7c20d` / `ccd4325`, both clean;
  - AppleClang 21.0.0.21000503, Release, `-O3 -DNDEBUG`, `march=default`, LTO of the core on;
  - BLAS Accelerate; OpenMP LLVM `libomp` 23.1.8 (Homebrew), max threads 14; Armadillo 15.8.1;
  - JSD SIMD: NEON; HDF5 2.3.1;
  - Python 3.14.5, numpy 2.5.4, scipy 1.18.1, anndata 0.13.4, h5py 3.16.0.
- Machine: Apple M4 Pro (`sysctl -n machdep.cpu.brand_string`), 14 cores (10 performance, 4
  efficiency), 48 GB, macOS 27.3.1.

**Machine load.** Other agents were building and testing on this machine during the capture. The
load average ranged from about 3 to 19. Wall times are indicative only: some runs were up to 2x
slower than their repeats (for example `scale_subset_25k` 14 threads seed 2, 5.6 s against 2.7 s, and
`scale_subset_200k` 4 threads, 73 s for seed 0 against 103 s for seeds 1 and 2). The quality numbers and
the coordinates don't depend on load. The 1-thread 2D times agree with the idle P0 baseline
(`BASELINE.md`): 14.6-15.0 s (one repeat 19.4 s) against 15.2 s at 25k, and 256-268 s against 261 s at
200k.

## Commands

```bash
python tests/benchmark_layout_quality.py --ab-grid
python tests/benchmark_layout_quality.py --datasets small_full --threads 1,4,14 --seeds 0,1,2
python tests/benchmark_layout_quality.py --engines uwot --datasets scale_subset_25k,scale_subset_200k \
    --threads 1,4,14 --seeds 0,1,2 --dims 2,3
python tests/benchmark_layout_quality.py --summarize-only
```

All defaults otherwise: `--epochs 100` (3D: 50), `--sample 10000`, `--k 15`, `--out` this directory,
`--coords-dir data/pl_reference`, `--cache-dir data/pl_reference_cache`, `--prep-threads 14`.

The worktree had no `data/`. `data/test_adata.h5ad` and `data/actionet_benchmark/` were symlinks to the
main checkout's files, which were only read. The atlas was not run (`ACTIONET_ATLAS_H5AD` unset).

## What a run is

One run is one (dataset, engine, threads, seed) in a fresh child process, with
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` set to the
thread count. It follows `op_layout` in `tests/core_cleanup/harness.py` and steps 5 and 6 of
`run_actionet`:

- 2D: `layout_network(initial_coords=scale(archetype_footprint), method="umap", n_components=2,
  min_dist=1, spread=1, n_epochs=100, seed=s, n_threads=t, verbose=False)`;
- 3D: `initial_coords=scale(column_stack([2D result, archetype_footprint[:, 2]]))`, `n_components=3`,
  `n_epochs=50`, with the same seed.

Wall time is that of the `layout_network` call. dRSS is the peak RSS during the call above the RSS at
its start, sampled every 50 ms (`StageProfiler`). The 3D call runs after the 2D call in the same
process and reuses the memory the 2D call freed, so its dRSS is small and noisy. The 2D dRSS is the
run's memory figure. `child_ru_maxrss_mb` in each run file is the child's overall peak.

**Inputs** (`data/pl_reference_cache/<dataset>/`, built once at 14 threads, SHA-256 in each run file):
`normalize_anndata` defaults; `reduce_kernel(n_components=30, svd_algorithm="auto", seed=0)` (the
harness recipe); then `run_actionet` steps 1, 2 and 4 with its arguments: `run_action` (k 2-30,
`return_c_matrices=False`), `build_network` (k*nn, JSD, density 1) and `compute_network_diffusion`
(`H_merged`, pagerank). The one change is `build_network(deterministic=True)`, so that a rebuilt cache
has the same graph. Centrality (step 3) does not feed the layout and was skipped. There is no batch
correction, as in the harness and `perf_baseline.py`.

| dataset | cells | labels (`label_key`) | graph nnz | degree median (max) | footprint columns |
|---|---|---|---|---|---|
| `small_full` | 6,790 | 16 (`CellLabel`) | 1.04 M | 151 (361) | 24 |
| `scale_subset_25k` | 25,000 | 18 (`CellType`) | 6.69 M | 257 (776); 1 isolated cell | 23 |
| `scale_subset_200k` | 200,000 | 18 (`CellType`) | 112.8 M | 532 (1,972); 4 isolated cells | 21 |

## Metrics

All at k = 15, with numpy and scipy only, on a fixed sample of `min(10000, n)` cells
(`np.random.default_rng(0).choice`, sorted; all 6,790 cells of `small_full`). Every run of a dataset
uses the same sample, and its SHA-256 is in the run files.

- **Neighborhood preservation:** for each sampled cell, the fraction of its up to 15 highest-weight
  graph neighbors (self-loops removed, ties by index; all of them when it has fewer) that are among
  its 15 nearest embedding neighbors. The embedding neighbors are searched over all cells
  (`cKDTree`). Cells without graph neighbors are left out (none were sampled).
- **Label purity:** the fraction of the 15 nearest embedding neighbors (over all cells) with the
  cell's label.
- **Trustworthiness** (Venna and Kaski, 2001) against the kernel reduction `obsm["action"]` (S_r,
  30 columns, Euclidean). It is computed on the sample as its own point set: the embedding neighbors
  and the ranks in S_r are both taken within the sample. The rank of j from i is 1 plus the number of
  sampled cells strictly closer to i than j, so ties are not broken by index. The implementation
  matches a brute-force reference on random data. The network itself is built from `H_stacked` (the
  ACTION footprints of S_r), not from S_r.
- **Procrustes error** against the seed-0 run of the same dataset, threads and dimension, after the
  best rotation, scaling and translation (the harness's `_procrustes_error`). Reported only.

## Results

Mean ± sd over seeds 0, 1 and 2. The quality metrics are identical at every thread count (see
"Determinism"), so they are shown once per dataset and dimension.

| dataset | dims | neighborhood preservation | label purity | trustworthiness | Procrustes vs seed 0 |
|---|---|---|---|---|---|
| `small_full` | 2D | 0.2529 ± 0.0018 | 0.9957 ± 0.0002 | 0.9640 ± 0.0003 | 0.055 ± 0.000 |
| `small_full` | 3D | 0.3627 ± 0.0006 | 0.9961 ± 0.0002 | 0.9788 ± 0.0001 | 0.166 ± 0.102 |
| `scale_subset_25k` | 2D | 0.1489 ± 0.0011 | 0.9938 ± 0.0004 | 0.9740 ± 0.0001 | 0.106 ± 0.043 |
| `scale_subset_25k` | 3D | 0.2360 ± 0.0011 | 0.9973 ± 0.0002 | 0.9846 ± 0.0000 | 0.131 ± 0.058 |
| `scale_subset_200k` | 2D | 0.0418 ± 0.0001 | 0.9597 ± 0.0002 | 0.9483 ± 0.0003 | 0.020 ± 0.003 |
| `scale_subset_200k` | 3D | 0.1084 ± 0.0002 | 0.9981 ± 0.0000 | 0.9843 ± 0.0000 | 0.025 ± 0.000 |

Wall time in seconds (mean ± sd over seeds) and 2D dRSS:

| dataset | dims | 1 thread | 4 threads | 14 threads | 2D dRSS | run peak RSS |
|---|---|---|---|---|---|---|
| `small_full` | 2D | 2.20 ± 0.05 | 0.77 ± 0.10 | 0.51 ± 0.02 | 110 MB | 0.32 GB |
| `small_full` | 3D | 1.23 ± 0.01 | 0.47 ± 0.04 | 0.30 ± 0.01 | | |
| `scale_subset_25k` | 2D | 16.31 ± 2.65 | 5.54 ± 0.13 | 3.71 ± 1.68 | 697 MB | 0.97 GB |
| `scale_subset_25k` | 3D | 8.39 ± 0.15 | 3.16 ± 0.05 | 2.48 ± 0.77 | | |
| `scale_subset_200k` | 2D | 262.65 ± 5.70 | 92.48 ± 17.23 | 46.63 ± 1.51 | 11.75 GB | 13.0 GB |
| `scale_subset_200k` | 3D | 148.12 ± 1.96 | 55.32 ± 5.29 | 27.32 ± 1.27 | | |

`summary.md` has the full tables (per thread count, pooled, and determinism), and `summary.json` the
same numbers with min and max.

**Determinism.** For every dataset, seed and dimension, the batch-mode uwot coordinates are bitwise
equal at 1, 4 and 14 threads (`SHA256SUMS`). A repeat run of `small_full` at 14 threads (seeds 0 and
1) gave the same bytes again.

**Other observations:**
- uwot prints `Optimization finished` with `verbose=False` (visible in the child logs). P6.9's
  "progress honors `verbose`" item applies to it.
- At 200k cells, the 2D layout scores clearly lower than the 3D layout (label purity 0.960 against
  0.998), and neighborhood preservation falls with the dataset size (0.25, 0.15, 0.04 in 2D). The
  graph degree grows with the size (median 151, 257, 532), so the 15 strongest edges are a smaller part
  of each cell's neighborhood. The 2D layout also gets 100 epochs at every size.
- 2D dRSS at 200k is 11.75 GB, the same as the P0 baseline (12.0 GB); at 25k it is 697 MB (P0: 749 MB).
  This is the figure the PL.5 memory check compares against.
- The coordinates are float64 arrays whose values are all exact float32 numbers.

## a/b reference grid (`ab_grid.json`)

`a` and `b` of `1 / (1 + a x^(2b))`, fitted with `scipy.optimize.curve_fit` (defaults: Levenberg-Marquardt,
`p0 = (1, 1)`) to umap-learn's target curve (BSD-3, `find_ab_params`): y = 1 for x < min_dist, else
exp(-(x - min_dist) / spread), on `linspace(0, 3 * spread, 300)` (x = 0 included). The grid is spread in
{0.5, 1, 2} x min_dist in {0.001, 0.01, 0.1, 0.5, 1}. The pipeline default, spread = 1 and min_dist = 1
(a = 0.114976, b = 1.929237), is in the grid and marked `used_by`. The fit for spread = 1,
min_dist = 0.1 gives a = 1.576943, b = 0.895061, the values usually quoted for umap-learn's defaults.

## Files

| file | content |
|---|---|
| `runs/<dataset>__uwot__t<threads>__s<seed>.json` | one run: inputs SHA-256, the sample, wall time, RSS, coordinate SHA-256 and metrics per dimension |
| `summary.json`, `summary.md` | per thread count, pooled over threads and seeds, determinism, and the environment when summarized |
| `SHA256SUMS` | SHA-256 of every coordinate file under `data/pl_reference/` (`shasum -a 256 -c` from that directory) |
| `coords_small_full.npz` | the `small_full` coordinates (compressed, 0.44 MB). Each distinct array is stored once, keyed `uwot_s<seed>_<dims>d_t1-4-14` (identical at all three thread counts) |
| `ab_grid.json` | the a/b grid |

The `scale_subset_*` coordinates (80 MB in all) and the input caches (1 GB) stay under the gitignored
`data/`. `.gitignore` ignores `tests/benchmark_results/core_cleanup/*/` and `tests/**/*.json`, so these
files were added with `git add -f`. Later changes to them show up in `git status`, but new files need
`-f` again.

The per-run load averages (`loadavg_start`, `loadavg_end`) and the build's SHAs (`build_git`) were
added to the script after this capture. These run files don't have them.
