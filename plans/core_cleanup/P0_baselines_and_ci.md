# P0 - Baselines, golden harness, and CI

**Status (2026-12-28):** complete, except the atlas run of the subset profile (P0.4). It needs the Linux server and blocks only P9
([linux_mkl/PRE_P8_LINUX_CHECK.md](linux_mkl/PRE_P8_LINUX_CHECK.md), check 10). Deferred by the user until the end of the program (2026-12-29). Results: [RESULTS.md](RESULTS.md) ("P0").

**Repos:** parent only (test and CI code). No library behavior changes.
**Depends on:** nothing.
**Unblocks:** every other phase. Each phase states its parity tier and its perf/RSS delta against this harness.
**Suggested topic branch:** `core-cleanup/p0-baselines` (parent only)

## Goal

Before anything changes, capture reference outputs and performance for each step of the `run_actionet`
path, plus batch correction, imputation, and backed subsetting. The resulting harness should:
- answer "is this change T0, T1, T2 or T3?" mechanically;
- report wall time and peak RSS per step, so later phases can show their gains;
- force the native backed-I/O engine in CI, so silent fallbacks fail loudly;
- produce one atlas-scale profile of backed subsetting to confirm the P9 diagnosis.

## Scope

In scope:
- the new test harness;
- golden capture and compare tooling;
- a CI workflow;
- the profiling script and protocol for the backed subset;
- this program's results ledger.

Out of scope: any change under `src/`.

## Work items

### P0.1 Per-step golden harness

**Files (new):**
- `tests/core_cleanup/harness.py` — the library;
- `tests/core_cleanup/capture_goldens.py` — the CLI;
- `tests/core_cleanup/test_goldens.py` — pytest that compares against goldens;
- `tests/core_cleanup/README.md`.

**Datasets:**

| Name | Source | Purpose | In CI |
|---|---|---|---|
| `synthetic_small` | `tests/core_cleanup/harness.py::make_synthetic_adata`, seeded: 1200 cells x 1000 genes, sparse CSR, 3 batches, cell types, regions. It was reduced from ~3k x 2k to keep committed goldens under 5 MB (as built: 4.4 MB) | Fast CI goldens | yes |
| `synthetic_backed` | Same as above, written to `.h5ad` and opened backed (`r+`), in both CSR and CSC variants | Backed-path goldens | yes |
| `scale_25k` | `data/actionet_benchmark/scale_subset_25k.h5ad` (local, not synced) | Realistic small | no (local) |
| `scale_200k` | `data/actionet_benchmark/scale_subset_200k.h5ad` | Perf baseline | no (local) |

Local datasets are found through `ACTIONET_BENCHMARK_DATA_DIR`, falling back to `data/actionet_benchmark`, as in
`tests/benchmark_support.py`. If the files are missing, skip with a message rather than failing.

**Steps captured.** Each step runs in a fresh copy of the AnnData, with fixed `seed=0` and `n_threads` from the
`ACTIONET_HARNESS_THREADS` environment variable (default 4).

1. `normalize_anndata`, then `reduce_kernel` three ways:
   - in-memory sparse with `svd_algorithm="auto"` (IRLB);
   - explicit `"halko"`;
   - backed with `"auto"` (Halko).

   Capture: `obsm[key]`, `obsm[key_B]`, `varm[key_U]`, `varm[key_A]`, `uns[key_params]["sigma"]`.
2. `run_action` (k=2..30, defaults). Capture: `H_stacked`, `H_merged`, `C_stacked`/`C_merged`
   (with `return_c_matrices=True` in a separate run), `obs["assigned_archetype"]`, and the selected
   landmark indices if exposed.
3. `build_network` for k*nn/jsd (default) and knn/k=30. Capture the CSR structure (indptr, indices) and data.
4. `compute_network_centrality(local_coreness)`. Capture `obs["node_centrality"]`.
5. `compute_network_diffusion` (pagerank, approx=True). Capture `obsm["archetype_footprint"]`.
6. `layout_network`, 2D and 3D. Capture coordinates. Compare loosely (shape, finiteness, Procrustes error
   reported only), because uwot is threaded and out of scope.
7. `compute_node_colors`. Capture the colors.
8. `correct_batch_effect` in two modes: vanilla `batch_key`, and grouped with `groups` plus `strata_key`.
   Capture the corrected reduction keys.
9. `impute_features` with methods diffusion, pca and archetypes, on a fixed 20-gene list.
10. `subset_anndata` on backed input (5% and 50% of obs; 50% of var). Capture the output X checksum, the
    obs/var index, and the list of `obsm`/`obsp` keys with their shapes.

**Golden format:** one `.npz` per (dataset, step) under `tests/core_cleanup/goldens/<dataset>/`, plus a
`manifest.json` recording:
- the git SHAs of both repos;
- the BLAS vendor, from `numpy.show_config()` and, after P2, `_core.build_info()`;
- the OpenMP runtime;
- the thread count;
- the platform.

Commit the goldens only for `synthetic_*`. Local datasets write to an ignored directory
(`tests/core_cleanup/goldens_local/`); add it to `.gitignore`.

**Comparison API** (`harness.compare(step, new, golden, tier)`):

| Tier | Checks |
|---|---|
| T0 | Exact equality |
| T1 | Integer/label arrays exact; graph edge set exact; float arrays at the ACTION tolerance (`rtol=1e-8, atol=1e-10`) |
| T2 | Per-step defaults. SVD: sigma `rtol=1e-6`; U/V subspace via principal angles (`max sin(theta) < 1e-6`), sign-insensitive. Embeddings: sign-aligned columns at `rtol=1e-6`. Graphs: Jaccard of edge sets >= 0.999 and weight correlation >= 0.99999 over the shared edges (computed over the union, a handful of swapped edges already breaks it). Diffusion: `rtol=1e-6` |
| T3 | Reports the diff only. Never fails; the phase records the new golden |

Per-step tolerances are overridable in a `tolerances.yaml` next to the goldens.

**Platform-dependence caveat.** The Halko RNG is platform-dependent until P4 (Verified:
`src/libactionet/src/utils_internal/utils_decomp.cpp:141-152` uses `std::default_random_engine`). Golden
manifests therefore record the platform, and comparisons against a golden from a different platform
fall back to T2 for any step downstream of a Halko call. The `build_network` HNSW construction is
nondeterministic for `n_threads > 1` (Reported); network goldens are compared at T2 (Jaccard), or captured
with `n_threads=1` for T0/T1 checks.

**Acceptance:**
- `pytest tests/core_cleanup -q` runs in under 2 minutes on a laptop.
- It passes against freshly captured goldens.
- Re-capturing twice on the same machine with `n_threads=1` produces bitwise-identical goldens (proves
  the harness is deterministic).

### P0.2 Per-step perf and RSS baseline

**Files:**
- `tests/core_cleanup/perf_baseline.py` (CLI);
- results written to `tests/benchmark_results/core_cleanup/<timestamp>_<sha>/`.

- Reuse the `tests/benchmark_support.py` child-process runner and psutil RSS sampling. Each step runs in a
  child process so that peak RSS is attributable to that step.
- Default matrix: `scale_25k` and `scale_200k` (local), thread counts {1, 4, all}. Steps as in P0.1, plus
  `run_actionet` end to end, in-memory and backed.
- Output: a JSON with wall seconds, peak RSS, and RSS above baseline per step, plus a small markdown summary.
  Later phases attach before/after summaries to their "Results" section.
- Add `--steps` and `--datasets` filters so a phase can benchmark only its own steps. The phase files
  use these canonical step names, which the harness must accept:

  | Step name | Step |
  |---|---|
  | `reduce_kernel` | P0.1 step 1, in-memory variants |
  | `reduce_kernel_backed` | P0.1 step 1, backed variant |
  | `run_action` | step 2 |
  | `build_network` | step 3 |
  | `centrality` | step 4 |
  | `diffusion` | step 5 |
  | `layout` | step 6 |
  | `colors` | step 7 |
  | `batch_correction` | step 8 |
  | `imputation` | step 9 |
  | `subset_backed` | step 10 |
  | `run_actionet` | end to end, in memory |
  | `run_actionet_backed` | end to end, backed |

**Acceptance:** one baseline run on the developer's macOS machine, committed as
`tests/benchmark_results/core_cleanup/BASELINE.md`. If an x86 Linux host is available, add a second
baseline from it, because the OpenBLAS vs MKL behavior differs (`DECISIONS.md`, "BLAS policy for ACTION").

### P0.3 Native-engine CI job (follow-up 4.5 in `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`)

**Files:** `.github/workflows/tests.yml` (new). The only existing workflows are `docs.yml` and `openblas-action.yml`.

- Job matrix:
  - default engine;
  - `ACTIONET_BACKED_IO_ENGINE=native`;
  - `ACTIONET_BACKED_IO_ENGINE=python`.
- Linux x86_64 with conda-forge (`hdf5`, `openblas` or `mkl`, `compilers`), Python 3.12 and 3.14.
- Steps: `pip install -e ".[dev]"`, then `pytest tests -q -m "not benchmark"`, then
  `pytest tests/core_cleanup -q`.
- The `native` leg must fail when any backed path falls back to Python. Today auto-mode fallback is
  silent (Verified: `src/actionet/io/native_h5ad.py:71-89` returns `None` on inspection failure). In
  native mode, inspection failures already raise `NativeCapabilityError`, so this leg turns hidden
  fallbacks into failures.
- Expect native-leg failures on known capability gaps (the layer-normalization gaps noted in the
  follow-ups doc, Q5). Mark those tests `xfail(strict=True)` with a reason that links P9, rather than
  leaving the job red.
- Also build the C++ tests (`-DLIBACTIONET_BUILD_TESTS=ON`) and run `test_h5ad_matrix_io` and
  `test_xicor_enrichment`.

**Acceptance:** the workflow runs green on the branch, with documented xfails only.

### P0.4 Atlas profile of backed subsetting (evidence for P9)

**Files:**
- `tests/core_cleanup/profile_backed_subset.py`;
- results written to `tests/benchmark_results/core_cleanup/subset_profile_<date>.md`.

Run once on the atlas used in `plans/NATIVE_HDF5_BACKED_IO_ROLLOUT.md` (1.575M x 28.8k, 5.6e9 nnz,
uncompressed CSR with a 9.1 GB `obsp/actionet`). If it isn't available, use the largest local file.

Protocol (from the subset audit):

1. **Engine check.**
   - Run with `ACTIONET_BACKED_IO_ENGINE=native`; any error means auto mode would fall back.
   - Run `otool -L` (macOS) or `ldd` (Linux) on `_core*.so` and the h5py `.dylibs`/`.libs` to see
     whether one libhdf5 or two are loaded.
   - Compare `h5py.h5z.filter_avail(32000)` (LZF) with native decode availability.
   - A/B the run with `HDF5_USE_FILE_LOCKING=FALSE`.
2. **Stage timing.**
   - Call `_atomic_filtered_rewrite(..., profile_callback=events.append)`
     (`src/actionet/io/subset.py:1136-1144`) with span stats. Record `source_read_seconds`,
     `packing_seconds`, `destination_write_seconds`, `destination_fsync_seconds` and
     `peak_buffer_bytes`.
   - Wrap `perf_counter` around:
     - the initial `ad.read_h5ad(..., backed="r+")`;
     - the validation `ad.read_h5ad(dest, backed="r")` (Verified: `subset.py:1110`);
     - `adapter.reopen` (Verified: `subset.py:1196-1197`);
     - `_flush_pending`.
3. **Sampling.** `py-spy record --native -r 200` across the whole call. On Linux, also
   `perf record -g --call-graph dwarf` during the native transfer.
4. **Syscalls and I/O.**
   - `strace -f -c -e trace=pread64,pwrite64,fsync,fdatasync`;
   - compare `/proc/PID/io` `read_bytes` with `rchar`;
   - `iostat -x 1`.
5. **Memory.** `/usr/bin/time -v` and `memray run --native`. Sample peaks during validation and reopen.
6. **Matrix of runs:**
   - selection: obs 5%, 50% and 99.9%; var 10% and 50%; joint selection;
   - selector order: ordered, shuffled, with duplicates;
   - content: with and without `obsp`/layers;
   - cache state: cold and warm.

   Record end-to-end time, native-only time and RSS for each.
7. **Persist cost.** Time one `persist_updates` that adds a single `obs` column on the atlas.

**Acceptance:** a report that states the share of subset wall time spent in:
- the native X transfer;
- non-X eager loads (validation and reopen);
- the Python writer for non-X content;
- `_flush_pending`;
- fsync.

P9's work-item priority is re-ranked from this report.

### P0.5 Program results ledger

**File:** `plans/core_cleanup/RESULTS.md` (new). One section per phase with the date, both commit SHAs,
parity tier outcomes per item, perf/RSS deltas from P0.2, and any deferred items. It starts empty except
for the P0 baseline.

## Validation

```bash
pytest tests/core_cleanup -q
# determinism with n_threads=1 (both synthetic datasets)
python tests/core_cleanup/capture_goldens.py --dataset synthetic --out /tmp/g1 \
  && python tests/core_cleanup/capture_goldens.py --dataset synthetic --out /tmp/g2 \
  && python tests/core_cleanup/capture_goldens.py --compare-dirs /tmp/g1 /tmp/g2
# thread sensitivity: classify a threads=4 capture (fed from the goldens) against the goldens
python tests/core_cleanup/capture_goldens.py --dataset synthetic --threads 4 --out /tmp/g4 \
    --feed-from tests/core_cleanup/goldens \
  && python tests/core_cleanup/capture_goldens.py --classify /tmp/g4 tests/core_cleanup/goldens
python tests/core_cleanup/perf_baseline.py --datasets scale_25k --threads 1,4
```

## Risks and notes

- Thread-count-dependent nondeterminism in `build_network` and uwot means network and layout goldens
  must be T2, or captured single-threaded.
- Goldens are platform-specific. The manifest prevents false T0/T1 failures across machines.
- Keep committed goldens small (synthetic only, at most a few MB total).
