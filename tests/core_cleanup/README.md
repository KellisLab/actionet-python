# Core-cleanup baselines (P0.1 goldens, P0.2 perf)

Per-step reference outputs and performance numbers for the core-cleanup program
(`plans/core_cleanup/P0_baselines_and_ci.md`). Later phases compare against these
to prove a change is T0/T1/T2 (see `plans/core_cleanup/README.md` for the tiers).

| File | Purpose |
|---|---|
| `harness.py` | Datasets, step runners, golden storage, environment manifest, comparison API |
| `capture_goldens.py` | CLI: capture goldens, bitwise-compare two capture dirs, classify a capture against goldens |
| `test_goldens.py` | pytest: every committed golden step, recomputed and compared |
| `test_harness.py` | pytest: self-checks of storage, tier ladder and policy resolution |
| `tolerances.yaml` | Numeric tolerances and the cross-platform (portable) expectations per step |
| `perf_baseline.py` | CLI: per-step wall time and RSS in child processes |
| `goldens/<dataset>/` | Committed goldens (`synthetic_small`, `synthetic_backed`), captured at `threads=1` |
| `goldens_local/` | Goldens of the local scale datasets (gitignored) |

## Quick start

```bash
# Tests (about 15 s)
.venv/bin/python -m pytest tests/core_cleanup -q

# Re-capture the committed goldens (threads=1)
.venv/bin/python tests/core_cleanup/capture_goldens.py --dataset synthetic

# Determinism check: two captures must be bitwise identical
.venv/bin/python tests/core_cleanup/capture_goldens.py --dataset synthetic --out /tmp/g1
.venv/bin/python tests/core_cleanup/capture_goldens.py --dataset synthetic --out /tmp/g2
.venv/bin/python tests/core_cleanup/capture_goldens.py --compare-dirs /tmp/g1 /tmp/g2

# Tier of a new capture per step (e.g. after a refactor, or at another thread count)
.venv/bin/python tests/core_cleanup/capture_goldens.py --dataset synthetic --threads 4 \
    --out /tmp/g4 --feed-from tests/core_cleanup/goldens
.venv/bin/python tests/core_cleanup/capture_goldens.py --classify /tmp/g4 tests/core_cleanup/goldens [-v]

# Local scale datasets (skipped with a message when missing)
.venv/bin/python tests/core_cleanup/capture_goldens.py --dataset scale_25k --threads 4
```

From Python: `harness.compare(step, new, golden, tier)` returns a `CompareResult`
(per-item `strict_tier`, `ok`, details; `.tier` is the strictest tier at which
every item matches), `harness.classify(step, new, golden)` returns that tier, and
`harness.assert_dirs_equal(a, b)` is the bitwise directory check. `new`/`golden`
are `StepResult`/`GoldenStep` objects or `{name: Item}` mappings.

## Datasets

| Name | Content | Golden steps |
|---|---|---|
| `synthetic_small` | Seeded generator `harness.make_synthetic_adata` (`SYNTHETIC_PARAMS`): 1200 cells x 1000 genes, Poisson counts, ~18% nonzero, 8 cell types with marker blocks, 28 decaying gene programs, 3 batches with log-fold effects and depth shifts, 2 regions (`obs`: `batch`, `cell_type`, `region`) | in-memory steps |
| `synthetic_backed` | The same counts written as CSR and CSC `.h5ad`, opened backed `r+`; the subset inputs also carry `layers["counts"]`, `obsm["X_fixed"]` and `obsp["fixed_graph"]` | `reduce_kernel_backed`, `subset_backed` |
| `scale_25k` ... `scale_200k` | `scale_subset_<n>.h5ad` under `ACTIONET_BENCHMARK_DATA_DIR`, else `/data/actionet_benchmark` if present, else `data/actionet_benchmark` (batch `UID`, groups `CellClass`, strata `Genotype`+`Condition`) | all steps (local only) |

The size was chosen to keep the committed goldens under 5 MB with lossless storage
(about 4.4 MB) and the test run well under 2 minutes; a 3000 x 2000 dataset would
need 10-12 MB.

## Steps and the golden-fed chain

`STEPS` holds the canonical names shared with `perf_baseline.py`:
`reduce_kernel` (normalize, then Lanczos `auto` and `halko`), `reduce_kernel_backed`,
`run_action`, `build_network` (k\*nn default and knn k=30), `centrality`
(local_coreness), `diffusion` (pagerank, approx), `layout` (run_actionet 2D/3D
recipe), `colors`, `batch_correction` (vanilla, grouped, and grouped with the
default `max_batch_frac`), `imputation`
(diffusion/pca/archetypes on 20 fixed genes), `subset_backed` (5%/50% obs, 50%
var), plus the perf-only `run_actionet` and `run_actionet_backed`. The library
calls live in the `harness.op_*` functions, used by both the goldens and the perf
runner. Every call uses `seed=0` and the harness thread count on every thread
parameter.

Prerequisites form a chain (`STATE_CHAIN`): normalized -> reduced (Lanczos) -> action
-> network (k\*nn) -> diffused -> layout. **In tests, each step's inputs are rebuilt
from the upstream goldens** (`Runner(feed=golden_dir)`), so a difference is
attributed to the step that produced it rather than to everything downstream of
it. `ACTIONET_GOLDEN_FEED=0` recomputes the whole chain instead; `capture_goldens.py
--feed-from ROOT` does the same for captures.

## Items, kinds and tiers

Each `.npz` holds named items with a kind that selects the comparison rule:

| Kind | T0 | T1 | T2 |
|---|---|---|---|
| `labels`, `index`, `checksum`, `flag` | identical (dtype too) | dtype change only | - |
| `digest` (sha256 of an intermediate) | identical | mismatch = informational | - |
| `float` | bitwise | `rtol=1e-8, atol=1e-10` | `abs(new - gold) <= 1e-6 * (abs(gold) + column max abs(gold))` |
| `diffusion` | bitwise | as float | as float |
| `embedding` (S_r) | bitwise | as float | per-column sign-aligned, then as float |
| `subspace` (U) | bitwise | as float | largest principal angle: sin(theta) < 1e-6 |
| `svd_sigma` | bitwise | as float | max relative difference < 1e-6 |
| `graph_csr` | identical CSR | same edge set, weights at T1 | Jaccard >= 0.999 and weight correlation over shared edges >= 0.99999 |
| `colors` | bitwise | as float | max abs difference < 1e-6 |
| `layout` | bitwise | as float | Procrustes error < 1e-6 |

T3 means "outside T2": reported, never failing. `layout` items gate on shape and
finiteness at any expected tier other than T3, and on their values only in steps that
set `gate_layout_values`, as `layout` does.

Every step also records `input/counts_sha256` (hard T0 everywhere) so a changed
synthetic generator (numpy RNG streams) shows up as such.

## Expected tiers: exact, portable, forced

The manifest records an environment fingerprint: OS, machine, `platform.platform()`,
numpy/scipy versions, numpy BLAS, the BLAS/OpenMP libraries linked by `_core`,
`_core.build_info()` (when present), `ACTIONET_BACKED_IO_ENGINE` and the thread count.
Of `build_info()` it leaves out the git SHAs, the version, the OpenMP default thread
count and the paths of the loaded HDF5 copies, which do not describe the environment;
the manifest's own `core_build_info` keeps them.

- **exact**: the fingerprint matches the step's manifest entry, so every item must be T0.
- **portable**: anything differs (another platform, a BLAS update, another thread
  count, another `ACTIONET_BACKED_IO_ENGINE`). Per-step policies from
  `tolerances.yaml` apply. Hard expectations fail the test; `soft:` expectations
  xfail (non-strict) with the comparison details. `portable_on` replaces a step's policy
  on one platform: the values of `layout` are a hard T2 on Linux x86-64, where CI runs,
  and reported elsewhere.
  Policies are conservative where cross-platform behavior is not verified yet
  (HNSW SIMD distances); tighten them once a second platform has been checked.
- **forced**: `ACTIONET_GOLDEN_TIER=T0|T1|T2|T3` applies one tier to every item.

Exact mode needs the environment of the capture, so in practice it triggers only on the machine
that captured a step. Until 2027-01-02 it never did, because the fingerprint held the git SHAs. The
`layout` entry of `synthetic_small` was converted to the new fingerprint from its recorded one;
the other steps match again once they are recaptured. To show T0 elsewhere, use
`ACTIONET_GOLDEN_TIER=T0` or `capture_goldens.py --classify`.

| Variable | Effect |
|---|---|
| `ACTIONET_GOLDEN_TIER` | Force a tier for all items |
| `ACTIONET_HARNESS_THREADS` | Thread count (`all` = 0 = library auto); tests default to the manifest's |
| `ACTIONET_GOLDEN_FEED=0` | Tests recompute the full chain instead of feeding from goldens |
| `ACTIONET_HARNESS_SCRATCH` | Scratch directory (default `data/_p0_scratch`) |
| `ACTIONET_BENCHMARK_DATA_DIR` | Location of the scale datasets |
| `ACTIONET_HARNESS_QUIET=1` | Silence `[harness]` progress messages |

## Updating goldens

When a phase changes outputs at an allowed tier, run `--classify` against the
committed goldens, record the per-step table in the phase notes, then re-capture
with `--dataset synthetic` (threads=1) and commit the goldens together with the
change. Captures are deterministic: same code + same machine gives byte-identical
`.npz` files (LZMA members, fixed zip timestamps, sorted members). Graphs are
stored as their upper triangle when symmetric, and sparse-ish dense matrices as CSR,
each only if the round trip is bitwise.

## Perf baseline

```bash
# Default matrix: scale_25k, scale_200k x threads 1, 4, all x all steps
.venv/bin/python tests/core_cleanup/perf_baseline.py [--trials 3] [--note "..."]
.venv/bin/python tests/core_cleanup/perf_baseline.py --datasets synthetic_small --threads 1
.venv/bin/python tests/core_cleanup/perf_baseline.py summarize tests/benchmark_results/core_cleanup/<run>/
```

- Output: `tests/benchmark_results/core_cleanup/<UTC ts>_<short sha>/` (gitignored)
  with `results.json` (one row per dataset/step/variant/threads/trial; written
  incrementally), `summary.md`, and per-child logs.
- Each variant runs in its own child process. The variants of the chained steps
  (`reduce_kernel_backed`, `run_actionet`, `run_actionet_backed`) share one child
  per step, and their `total` row sums them. `--group-variants` runs one child per
  step for all steps.
- `wall_s` and `peak_rss_mb` cover only the measured call, using
  `benchmark_support.StageProfiler` (RSS sampled every 50 ms, relative to the start
  of the call). Inputs are loaded before measurement. The parent also records the
  child's peak RSS (`child_peak_rss_mb`) and kills it on timeout or RSS limit.
- Threads `N`: `n_threads=N` plus `OMP/OPENBLAS/MKL/VECLIB_*_NUM_THREADS=N` in the
  child. `all`: `n_threads=0` with those variables cleared.
- Prerequisites are cached in `data/_p0_scratch/perf_cache/<dataset>/`
  (`normalized.h5ad`, `state.h5ad` without X, `prep.json`), built once at
  `--prep-threads` (default all) and reused across runs so that every phase times
  the same inputs. `--refresh-prep` rebuilds the cache; it is also rebuilt
  automatically if the source file changes.

Known limitation (2026-12-08): `peak_rss_mb` comes from `StageProfiler`'s sampling
thread, a Python thread that needs the GIL. It cannot sample while a binding holds
the GIL, so it misses memory allocated and freed inside such a binding.
- On Linux it misses P2's sparse-conversion copies, which were made under the GIL.
  At `scale_25k` it reads 1.1-1.3 GB for P2's in-memory `reduce_kernel` and
  `batch_correction`, where the parent's poll reads 3.2-3.4 GB
  (`plans/core_cleanup/linux_mkl/P3_LINUX_RESULTS.md`, Performance).
- On macOS the same column did show those copies (3.45 GB at `scale_25k`,
  `BASELINE.md`). Linux `peak_rss_mb` figures for steps that allocate under the GIL
  are therefore not comparable with the macOS tables (`BASELINE.md`, the RESULTS.md
  P2 and P3 tables).
- `child_peak_rss_mb` minus `rss_before_mb` catches those copies. It covers the
  whole child, including input loading, so it is an upper bound for the call, and
  its 100 ms poll can miss short peaks.

Follow-up: measure dRSS from `getrusage` `ru_maxrss` in the child, or from the
parent's poll. `ru_maxrss` is a lifetime high-water mark (kB on Linux, bytes on
macOS), so read it before and after the call.

## Known library behaviors (not fixed here)

- The synthetic spec passes `max_batch_frac=0.5` to grouped correction. Cell type
  is independent of batch there, so no group is dominated at 0.5 or at the default,
  and `grouped_default/same_as_grouped` checks that the two are bitwise identical.
  Until 2026-12-27 (D21) two cell types were merged by chance, because batch `B2`
  holds 48% of the cells.
- The last of the 30 kernel singular values is far below the others (about 29 vs 88
  for the 29th on `synthetic_small`, Lanczos and Halko alike).
- S_r is rounded to a grid (`epsilon = 0.01/sqrt(n)`), so tiny upstream differences
  can move single S_r entries by one grid step (about 3e-3 here), well above the T2
  rtol.
- `compute_node_colors` orients its SVD since D17 (2026-12-31): LAPACK's signs no
  longer change the colors, so `colors` is compared at a hard T2 on other platforms
  (not checked on Linux yet). Before, a sign flip changed every color, and
  `colors_fixed` differed between Linux and macOS.
- On this machine every step except `build_network` (k\*nn HNSW) is bitwise
  identical between `threads=1` and `threads=4` when fed the same inputs.
  `build_network` at `threads=4` is T2 (Jaccard 0.9999, shared-edge weights
  identical) and varies from run to run.
- Backed I/O engines: `native` matches the default (`auto`) bitwise. With
  `ACTIONET_BACKED_IO_ENGINE=python`, the backed normalize gives a slightly
  different matrix (S_r then moves by grid steps, `reduce_kernel_backed` xfails),
  and `subset_anndata` writes a CSC input back as CSR (same content; the
  `csc/*/X_layout` items are `soft:T0` in portable mode).

## Deviations from the P0 spec text

- Reduction keys: S_r is `obsm["action"]` (with `action_B`, `varm["action_U"]`,
  `varm["action_A"]`, `uns["action_reduction_params"]["sigma"]`). Batch correction writes
  `action_corrected` (vanilla) and `action_grouped` (grouped, `corrected_suffix="grouped"`).
- `run_action` does not expose landmark indices; the C support patterns (entries
  above 1e-6) are captured instead. Its defaults already return C matrices, so the
  "separate run" is the `return_c_matrices=False` run used by `run_actionet`, checked
  to give identical H and assignments.
- In-memory `reduce_kernel`, `local_coreness` and `correct_batch_effect` take no
  thread parameter; the backed reduction gets `backed_n_threads`.
