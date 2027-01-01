# PL - UMAP layout rewrite (remove all uwot-derived code; independent implementation)

**Status (2026-12-31):** not started; the only phase left. Nothing blocks it: P3 is done, P6 has handed over its layout items, and the checks before PL
passed ([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md)). With IRLB gone (PI), uwot is the last GPL-3 code. Three decisions are taken during this phase
("Open decisions"). Capture the PL.1 reference at the tip of `dev-core-cleanup`: `build_network` feeds it, and its graphs changed in P6. The code of the graph and the layout has
not changed since `cebc305` / `eed8a96` (the end of P8).

**Repos:** both, plus the `actionet-r` glue in PL.4.
**Depends on:** P3 only:
- `ExecutionPolicy`, `parallel_for_safe` / `ParallelGuard`, cancellation (`core/parallel.hpp`);
- `SparseView` / `DenseView` (`core/views.hpp`);
- `held_sparse`, `held_dense` and `interruptible()` (`wp_utils.h`).

**Absorbs P6 slice D:** P6.1 items 3-5, the layout consumer in P6.2, all of P6.8, the layout part
of P6.9, and P6.12 (see "Work taken over from P6").
**Unblocks:** nothing structurally. It removes the GPL-3 exposure, cuts layout memory, and leaves a
kernel seam for a later GPU layout.
**Runs:** now. Every other phase is complete.
**Suggested topic branch:** `core-cleanup/pl-umap-layout`, in both repos (and in `actionet-r` for PL.4).
**Added:** 2026-12-13, from maintainer decisions on 2026-12-10.

Line numbers below were taken at parent `a84c2d0`, libactionet `4aab3ee` and actionet-r `bfaf1e8`.
Re-check them before editing.

## Goal

1. Remove every uwot-derived file from libactionet.
2. Replace it with an independent UMAP layout, written only from public or permissively licensed
   sources and built on the P3 seams.
3. Keep `layout_network` working for current callers. The Perturb-seq pipeline passes `batch`,
   `grain_size`, `rng_type` and `opt_method`
   (`PerturbseqPipeline/src/pertpipeline/stages/secondary_analysis.py:389-408`).
4. Make the batch-mode layout bitwise identical across thread counts, with a random stream that is
   the same on every platform. Make the layout cancellable, and read the graph without copying it.

## Decisions taken (maintainer, 2026-12-10)

- The whole uwot repository is GPL-3. Every file derived from uwot is treated as GPL-3, whatever its
  header says, and is removed rather than re-vendored. Until PL lands, treat builds as containing
  GPL-3 code.
- The replacement is an independent rewrite. It is an intentional output change (T3) for `layout` and
  `colors`, approved in principle; the final sign-off is at the PL.5 gate.
- PL replaces P6 slice D and runs after P3, alongside P4 and P5.
- `leopold`, `leopold2`, `ai` and `aj` are removed with no deprecation period. They were never used
  outside tests, and a request for them gets the normal invalid-method error.

## Open decisions (deferred to PL by the user, 2026-12-31)

None of these is approved yet. Ask the user before the step in the last column. Without an approval, use the fallback.

| ID | Question | Recommendation | Fallback | Decide before |
|---|---|---|---|---|
| D15 | Add a CI leg with h5py from pip? The process then loads two HDF5 libraries, as most local installs do | **Yes:** one leg next to the conda-forge matrix, which has one shared library. It waited for P2.8 and P8.4, and both are done. So far this setup is tested only by hand | conda-forge only | PL.0 |
| D9 | Add a z-jitter to a 3D layout whose start has fewer than 3 columns? Today z starts at 0 for every cell | **Yes:** seeded, 1e-4. The output changes only in that case (T3) | Leave it, and document the flat z | PL.4 |
| D17 | Orient the SVD in `compute_node_colors`? Its signs are arbitrary, so colors differ between Linux and macOS | **Yes:** `orient_svd`. T3 for colors where the sign differs, in R too. PL.6 regenerates the `colors` goldens anyway, and they can then be checked at T2 | Keep `colors` at `report` in `tolerances.yaml` | PL.6 |

Record each answer here and in [X_decisions_docs_r_coordination.md](X_decisions_docs_r_coordination.md), X.1.4.

## Constraints (from `context/DECISIONS.md`; do not re-litigate)

- "Execution policy and parallel safety": no exception escapes an OpenMP region; cancellation goes
  through the policy token or the binding's scope.
- "Boundary views alias only into const consumers": the layout reads the graph and the initial
  coordinates through views and never writes to them.
- "OpenMP as hard requirement", and the HPC build guardrails: no new build or runtime dependencies.
- R parity rule (README): the `actionet-r` glue switches in the same logical change as the submodule
  bump, and the change is logged in `src/libactionet/TODO.md`.
- The provenance protocol below is mandatory.

## Licensing scope (Verified 2026-12-10)

Files to remove, all under `src/libactionet/`:
- `include/extern/uwot/` (all 10 headers). Only `coords.h`, `epoch.h`, `gradient.h`, `optimize.h`,
  `sampler.h`, `tauprng.h` and `update.h` are compiled in; `perplexity.h`, `supervised.h` and
  `transform.h` are dead.
- `src/visualization/_UmapFactory.hpp`: its header calls it a modified copy of the `UmapFactory` in
  uwot's Rcpp interface.
- `src/visualization/_uwot_rng.hpp` and `_uwot_parallel.hpp`: added in `880be74` ("License cleanup")
  as MIT replacements for the GPL `rng.h` and `rparallel.h`. They reproduce those files' public names
  and seed layout, so they are treated as derived.
- `src/visualization/uwot_actionet.cpp`, `include/visualization/uwot_actionet.hpp`,
  `include/visualization/UwotArgs.hpp` and `include/visualization/OptimizerArgs.hpp`: ACTIONet glue
  modeled on uwot's interface.
- `src/visualization/find_ab.cpp` and `include/visualization/find_ab.hpp`: from umappp, which is
  itself a port of uwot.

Also remove `include/extern/pcg/`: only `_uwot_rng.hpp` uses it. Delete the `pcg` and `uwot` entries of
`vendor/vendored.toml` with the files; `vendor/vendor.py check` then covers everything that is left.

Out of scope:
- The other vendored libraries: Armadillo, hnswlib, aarand and colorspace. PL.0 adds their notices, and the one of
  fastapprox: P8 removed its files, but the `jsd` distance still uses its `fasterlog2` formula. StatsLib and gcem were unused and are gone (2026-12-28).
- IRLB, which was derived from the GPL-3 R package irlba. PI replaced it on 2026-12-28
  ([PI_irlb_cleanroom.md](PI_irlb_cleanroom.md)), so removing uwot is the last step to an MIT/BSD-only package.
- `actionet-r`: it has no uwot code of its own and gets the cleanup through its `src/libactionet`
  submodule.
- Git history: earlier commits and tags still contain the uwot files. PL keeps them out of every
  future release and does not rewrite history. Whether that matters is the maintainer's call.

## Provenance protocol

**Sources the spec may cite** (and the only ones the implementer may consult):
- the UMAP paper (McInnes, Healy and Melville, 2018, arXiv:1802.03426);
- umap-learn (BSD-3), for the edge pruning, the epochs-per-sample schedule, the negative-sample
  schedule, the gradient clamp, the linear learning-rate decay, the default `n_epochs` and the a/b
  curve fit;
- Adam (Kingma and Ba, 2015);
- LargeVis (Tang et al., 2016) and its reference implementation (Apache-2.0);
- SplitMix64 (Vigna, public domain), and Lemire's multiply-shift bounded random draw (2019).

**Roles:**
- **Spec author.** Writes `PL_umap_layout_spec.md` in PL.1: behavior, formulas, constants and
  contracts, each with its citation, and no code. The agent that planned PL has read uwot, so it may
  write the spec but must not implement it.
- **Spec reviewer.** A separate agent or person checks the spec for anything specific to uwot (type
  or function names, internal structure, comments) and signs it off in the spec file.
- **Implementer.** A fresh agent session that has never seen uwot or umappp does PL.3 and PL.4 from the
  spec, this file's "Design" section and the cited sources. It starts after PL.2 has deleted the
  files. It must not inspect the history of the removed paths (`git log -p`, `git show <old>:<path>`)
  and must not fetch uwot or umappp. It records every source it consulted in the Results section.
- **Independence reviewer.** In PL.5, a separate agent compares the new files with the removed files at
  the pre-removal commit and records the result. Only this reviewer reads both.

**Attribution.** If the implementer consults umap-learn source, it is credited (BSD-3) in
`THIRD_PARTY_NOTICES.md` in PL.6.

## File ownership

| Slice | Files |
|---|---|
| PL.0 (notices) | new `THIRD_PARTY_NOTICES.md` (parent and submodule), `pyproject.toml` (`license-files` only), `MANIFEST.in`; `.github/workflows/tests.yml` if D15 is approved |
| PL.1 (reference, spec) | new `tests/benchmark_layout_quality.py`, new `tests/benchmark_results/core_cleanup/PL_reference/` (small artifacts only), new `plans/core_cleanup/PL_umap_layout_spec.md` |
| PL.2 (removal) | the licensing-scope files (deleted), `src/libactionet/src/visualization/layout_network.cpp`, `src/libactionet/include/visualization/layout_network.hpp`, `src/libactionet/include/libactionet.hpp` (includes only), `src/actionet/bindings/wp_visualization.cpp` (`layout_network` only), `src/actionet/visualization/layout.py` (`layout_network` only) |
| PL.3 (core) | new `src/libactionet/include/visualization/umap_layout.hpp`, new `src/libactionet/src/visualization/umap_layout.cpp`, `_umap_gradients.hpp`, `_umap_optimizers.hpp`, `_umap_rng.hpp`, `umap_curve_fit.{hpp,cpp}`, `layout_network.{hpp,cpp}`, new `src/libactionet/tests/test_umap_layout.cpp`, `src/libactionet/tests/CMakeLists.txt` |
| PL.4 (surface) | `src/actionet/bindings/wp_visualization.cpp` (`layout_network` only), `src/actionet/visualization/layout.py` (`layout_network` only), `src/actionet/pipeline.py` (the layout steps 5-6 only), new `tests/test_layout_network.py` (replaces `tests/test_layout_network_uwot_options.py`), `tests/test_binding_strides.py`, `tests/test_const_inputs.py`; `actionet-r`: `src/wr_visualization.cpp`, `R/r_visualization.R`, `R/RcppExports.R`, `src/RcppExports.cpp` |
| PL.5 (gate) | `tests/benchmark_layout_quality.py`, `plans/core_cleanup/RESULTS.md`, this file's Results |
| PL.6 (finish) | `tests/core_cleanup/` (layout and colors goldens, `tolerances.yaml`, harness), `context/DECISIONS.md`, `src/libactionet/context/DECISIONS.md`, `src/libactionet/TODO.md`, `THIRD_PARTY_NOTICES.md` |

In `pipeline.py`, PL touches only the two layout steps.
`compute_node_colors` in `wp_visualization.cpp` and `color_map.cpp` are PL.6's (moved from P6.12 on 2026-12-26).

---

## P0 baseline evidence (`tests/benchmark_results/core_cleanup/BASELINE.md`)

- `layout` 2D, wall time in seconds at threads 1 / 4 / 14: 15.2 / 5.2 / 2.8 at 25k cells (dRSS
  0.75 GB); 261 / 101 / 41 at 200k cells (dRSS 12.0 GB).
- (Reported, P6.8) layout peak RSS is 69-91 GB at 1.15M cells.
- The harness compares layouts loosely (shape, finiteness, Procrustes error reported only), and
  `colors` is at `report` in `tests/core_cleanup/tolerances.yaml`.

## Evidence about the current integration (Verified)

1. **Graph and coordinate copies.**
   - The binding converts the scipy graph with `scipy_to_arma_sparse` and the init with
     `numpy_to_arma_mat` (`wp_visualization.cpp:50-51`).
   - The glue copies the graph, prunes the copy, and builds a transposed second copy even in non-batch
     mode, where it is unused (`uwot_actionet.cpp:133-138`).
   - `getCoords` makes three copies of the init (`uwot_actionet.cpp:121-131`).
2. **32-bit counters.** Edge heads, tails, offsets and the loop index are 32-bit
   (`uwot_actionet.cpp:140-167`). The index overflows at 2^31 edges.
3. **Dangling references.** `UwotArgs` holds `float& alpha` and `float& gamma`, which point at the
   source object after a copy (`UwotArgs.hpp:48-49`).
4. **Seeds aren't portable.** Seeds are drawn through `std::uniform_int_distribution`
   (`_uwot_rng.hpp:66-77`), whose algorithm the C++ standard doesn't fix. The same seed can therefore
   give different layouts under libstdc++ and libc++.
5. **Non-batch results depend on the thread count,** because each chunk of edges gets its own random
   stream and the chunks depend on the thread count and `grain_size`.
6. **No cancellation.** The layout runs with the GIL released and never checks for Ctrl-C
   (`wp_visualization.cpp:73-76`).
7. **Current defaults** (`layout.py:13-45`): `method="umap"`, `batch=True`, `opt_method="adam"`,
   `approx_pow=True`, `negative_sample_rate=3.0`, `beta1=0.5`, `beta2=0.9`, `eps=1e-7`,
   `n_epochs=0` (auto).
8. **Unused methods.** `leopold` and `leopold2` appear only in tests
   (`test_layout_network_uwot_options.py`, `test_binding_strides.py:120`) and in the wrappers.

## Work taken over from P6

- P6.1 item 3 (32-bit edge-count guard): no longer needed, because offsets are 64-bit.
- P6.1 item 4 (`UwotArgs` accessors): dropped. `UwotArgs` is deleted, so the R glue changes only
  once.
- P6.1 item 5 (3D z-init, decision D9): done in PL.4, only if D9 is approved.
- P6.2, the layout consumer: the new layout reads CSR rows directly, so it needs neither a transpose
  nor the symmetric flag.
- P6.8 (layout without graph copies): PL.3 and PL.4, including init columns sliced before `scale` in
  `pipeline.py`.
- P6.9, the layout part: C++ progress honors `verbose` and writes to stderr.
- P6.12 (color orientation) moved to PL.6 on 2026-12-26; its evidence is in P6. If D17 is approved, regenerate the `colors`
  goldens once, in PL.6.

## Work taken over from the docs cleanup (2026-12-31)

The docs cleanup (branch `docs-cleanup`) rewrote every public docstring except that of
`layout_network`, which PL replaces. Its findings that belong to the layout
(`plans/DOCS_CLEANUP_FINDINGS.md`):

- **Default keys disagree** (user-visible). `layout_network` writes `obsm["X_umap"]` by default, but
  `plot_umap*` and `plot_feature_expression*` read `basis="umap_2d_actionet"`, which only
  `run_actionet` writes. `compute_node_colors` writes `obsm[f"colors_{embedding_key}"]`, but
  `plot_umap` reads `color_slot="colors_actionet"`. PL.4 decides one set of defaults (it changes
  output keys, so it needs the user's approval) and updates those docstrings.
  **Fixed** on `dev-core-cleanup`, before PL (user, 2027-01-01: ACTIONet's names everywhere):
  `layout_network(key_added=None)` writes `obsm[f"{method}_{n_components}d_{network_key}"]`, and
  `compute_node_colors` defaults to `key_added="colors_actionet"` (`None` still gives
  `f"colors_{embedding_key}"`). The readers keep their defaults, which now match. PL's rewrite keeps
  `key_added=None` and its `key_added` docstring entry, and a parameter record in `uns` uses the
  resolved key (`context/DECISIONS.md`, "Default layout and color keys are those of `run_actionet`").
- `run_actionet(layout_epochs=1)` gives the 3D layout `layout_epochs // 2 = 0` epochs, which the core
  reads as automatic (500 or 200), more than the 2D layout gets.
- `run_actionet` checks `layout_method` and a one-column `layout_init_key` only at step 5, after
  the earlier steps have written their results.
- `layout_network` prints "Optimization finished" whatever `verbose` is (P6.9 covers the C++ side).
- `plot_feature_expression`'s 3D fallback is hard-coded to `obsm["umap_3d_actionet"]`.
- The comment before `_core.compute_node_colors` in `src/actionet/visualization/layout.py` describes
  the mapping to Lab; after D17 it should say that the singular vectors are oriented first.

---

## Design

The full functional spec is written in PL.1 (`PL_umap_layout_spec.md`). This section fixes the
structure, contracts and parameter surface.

**Public C++ surface** (`include/visualization/umap_layout.hpp`):
- `UmapLayoutParams`, a value type with no reference members:
  - method `{umap, tumap, largevis}`, `n_components`, `spread`, `min_dist`, `a`, `b` (0 means fit from
    `spread` and `min_dist`);
  - `n_epochs` (0 means auto), `learning_rate`, `repulsion_strength`, `negative_sample_rate`,
    `approx_pow`, `batch`;
  - optimizer `{adam, sgd}` with `alpha`, `beta1`, `beta2`, `eps`; and `verbose`.
- `void layoutUmap(const SparseView& G, const DenseView& init, DenseView out, const UmapLayoutParams&,
  const ExecutionPolicy&)`.
- `layout_network.hpp`: `layoutNetwork(G, init, UmapLayoutParams, ExecutionPolicy)` replaces both
  current overloads. Neither front end uses the flat-argument overload, and the `UwotArgs` overload goes
  with `UwotArgs`.

**Methods.**
- `umap`: exact pow, or a fast pow when `approx_pow` is set.
- `tumap`: UMAP with a = b = 1.
- `largevis`.

**Semantics** (from the cited sources; constants and formulas go in the spec, with citations):
- Edges with `w < w_max / n_epochs` are pruned; `epochs_per_sample = w_max / w`.
- Negative samples come from the epoch-accumulator schedule at `negative_sample_rate`.
- The learning rate decays linearly.
- Gradient components are clamped to ±4.
- The UMAP and LargeVis gradients use their sources' constants.
- Adam uses bias correction. The current public defaults (`beta1=0.5, beta2=0.9, eps=1e-7`) are kept.
- `n_epochs = 0` means 500 epochs when n ≤ 10k, otherwise 200.
- a/b come from a two-parameter Levenberg-Marquardt fit of `1/(1+a x^(2b))` to the target curve on 300
  points in `(0, 3*spread]`.
- `approx_pow=True` uses float `exp2f(b * log2f(d2))`. If PL.5 shows no speed difference over
  `std::pow`, the flag becomes a deprecated no-op.

**Update modes.**
- `batch=true` (the default, used by the pipelines):
  - the loop runs in parallel over head vertices, one CSR row each, through `parallel_for_safe` with a
    dynamic schedule;
  - every gradient is computed from the coordinates at the start of the epoch and accumulated per head
    vertex, then one optimizer step is applied over all coordinates;
  - the scaling is derived from the objective and checked by finite differences;
  - results are bitwise identical for every thread count;
  - `cancellation_point()` is checked once per epoch.
- `batch=false`: in-place, edge-parallel SGD, which is lock-free and therefore racy. It is
  deterministic only on one thread. With `ExecutionPolicy::deterministic` set, it runs on one thread.

**Random numbers.**
- Each draw is the SplitMix64 finalizer applied to `(seed, epoch, head vertex or edge, sample index)`.
- A bounded draw uses `(uint64(u32) * n) >> 32`.
- Draws are independent of the thread count and chunking, identical on every platform, and usable
  as-is in a future CUDA kernel.

**Memory.**
- The graph is read through a `SparseView` (CSR, f32 or f64 values, i32 or i64 indices); CSC input is
  converted once. No `arma::sp_mat` copy is made.
- Per-edge state is 16 bytes: tail (u32), `epochs_per_sample`, next sample and next negative sample
  (f32 each). Row offsets are u64.
- Coordinates, the gradient and the Adam moments are float32 arrays of size n x d.
- `init` is read straight into the float buffer, and the result is written straight into the caller's
  f64 output.

**Python, R and pipeline.**
- `layout.py`:
  - remove `leopold`, `leopold2`, `ai` and `aj`;
  - `pcg_rand`, `rng_type` and `grain_size` stay accepted for the existing callers. They raise a
    `DeprecationWarning` when set to non-defaults and are otherwise ignored;
  - remove "uwot" from the docstrings (`docs/api/visualization.md` renders them).
- `wp_visualization.cpp`: use `held_sparse`, then `held_dense` sliced to `n_components`, then
  `interruptible()`, and return a numpy array the result is written into directly.
- `pipeline.py`: slice the init columns before `scale`. Apply the D9 z-jitter only if D9 is approved.
- `actionet-r`:
  - `wr_visualization.cpp` switches to `UmapLayoutParams`;
  - `r_visualization.R` drops `leopold`, `leopold2`, `ai` and `aj`, and deprecates `rng_type`,
    `pcg_rand` and `grain_size`;
  - regenerate `RcppExports`.

---

## PL.0 Notices (independent; can land now)

**Change:**
- Add `THIRD_PARTY_NOTICES.md` in both repos:
  - one section per vendored library (Armadillo, hnswlib, pcg until it is removed, aarand, colorspace), for
    fastapprox's formula, and for pybind11, each with its upstream URL, version, license name and license text. All of
    these except pybind11's are in `src/libactionet/vendor/vendored.toml` and next to the vendored files; fastapprox's
    is `src/libactionet/vendor/notices/fastapprox.txt`;
  - Armadillo's `NOTICE.txt`, as Apache-2.0 requires;
  - no entries for uwot or umappp; they are removed before the next release.
- Ship the file in the sdist and in the wheel's `.dist-info/licenses/`: list it in
  `project.license-files` and in `MANIFEST.in`.
- If D15 is approved: one leg in `.github/workflows/tests.yml` that installs h5py from pip.
- Done already (2026-12-26): the stale GPL item at the top of `src/libactionet/TODO.md` points to PL.

**Test:** `python -m build`, then list the sdist and wheel contents and confirm the file is present.

## PL.1 Reference capture and spec

**Change:**
- New `tests/benchmark_layout_quality.py`, reusing `tests/benchmark_support.py` and the harness
  datasets (toy, `scale_25k`, `scale_200k`, and the atlas if available). On the current code:
  - run the `run_actionet` layout recipe (2D, then 3D from the 2D result) with seeds 0, 1 and 2, at
    1, 4 and 14 threads;
  - record wall time and peak RSS;
  - record the metrics below for each seed, which gives uwot's own seed-to-seed spread.
- **Metrics.** scipy only; scikit-learn is not a dependency.
  - Neighborhood preservation at k = 15: for each cell in a fixed 10k sample, the overlap between its
    15 highest-weight graph neighbors (all of them if it has fewer) and its 15 nearest neighbors in the
    embedding (`scipy.spatial.cKDTree`).
  - Label neighbor purity at k = 15: the fraction of a cell's 15 nearest embedding neighbors that share
    its label (`label_key` from `benchmark_support.py`: `CellLabel` or `CellType`).
  - Trustworthiness at k = 15 (Venna and Kaski, 2001), on the 10k sample, against the reduction
    `S_r`.
  - Procrustes error against the seed-0 reference (reported only).
- **a/b grid.** Record the current `a` and `b` for `spread` in {0.5, 1, 2} crossed with `min_dist` in
  {0.001, 0.01, 0.1, 0.5, 1}, plus the pairs the pipelines use.
- **Artifacts.** Commit only the small ones (metrics JSON, the a/b grid, toy coordinates) under
  `tests/benchmark_results/core_cleanup/PL_reference/`. Keep the large coordinates locally under
  `data/` (not synced) and commit their SHA-256 checksums.
- **Spec.** Write `plans/core_cleanup/PL_umap_layout_spec.md` under the provenance protocol. It
  contains:
  - the objective;
  - each method's attractive and repulsive gradients, with constants and citations;
  - the pruning rule, the epochs-per-sample and negative-sample schedules, and the learning-rate decay;
  - the SGD and Adam updates;
  - the batch and in-place modes, and the gradient scaling derived from the objective;
  - the random-number definition, with test vectors;
  - the curve fit, and the `n_epochs` default;
  - the input and output contracts, and the threading, determinism and cancellation contracts;
  - the parameter table, with defaults and deprecations;
  - the reviewer's sign-off.

**Acceptance:** the artifacts are committed or checksummed, and the spec is signed off by its
reviewer.

## PL.2 Removal

**Change:**
- Delete every file in the licensing scope, and their includes in `layout_network.cpp`,
  `layout_network.hpp` and `libactionet.hpp`.
- Remove the `layoutNetwork` overloads and the `layout_network` binding. The Python `layout_network`
  raises `NotImplementedError` on the topic branch.
- The build stays green. Tests that call `layout_network`, or `run_actionet` with a layout step, are
  expected to fail until PL.4. Record that list here, and check at PL.4 that it is empty again.
- `actionet-r` pins its submodule, so it is unaffected until PL.4 bumps it.

## PL.3 Core (fresh agent, spec only)

**Change:** implement the Design above from the spec.
- `umap_layout.cpp`:
  - edge preparation from the CSR view: prune, compute `epochs_per_sample`, and build per-edge state
    with u64 offsets;
  - the epoch driver for both modes, on `parallel_for_safe` and the policy's thread count;
  - progress messages through `stderr_printf` when `verbose`, at most about once per 10% of epochs.
- `_umap_gradients.hpp`, `_umap_optimizers.hpp`, `_umap_rng.hpp`, and `umap_curve_fit.{hpp,cpp}`.
- `layoutNetwork(G, init, UmapLayoutParams, ExecutionPolicy)`: an `arma` adapter over `layoutUmap`,
  for the R glue.
- Validate inputs up front, with `std::invalid_argument`:
  - G square, and `init` rows equal to `n`;
  - `n_components` at least 1, and `init` columns at least `n_components`;
  - finite weights and coordinates;
  - positive `spread`, `negative_sample_rate` and `learning_rate`;
  - `min_dist` at least 0.

**Tests (`src/libactionet/tests/test_umap_layout.cpp`, registered in `tests/CMakeLists.txt`):**
- the curve-fit `a, b` match the PL.1 grid (`rtol=1e-3`) and umap-learn's published value for
  `spread=1, min_dist=0.1`;
- each method's gradient matches a finite difference of its objective;
- over a full schedule, each edge is sampled the expected number of times and gets the expected number
  of negative samples;
- fixed random-number test vectors (the same on every platform), and a uniformity check on the bounded
  draw;
- edge preparation matches a reference built by brute force on random graphs, including empty rows,
  pruned rows, f32 and f64 values, and i32 and i64 indices;
- batch output is bitwise equal at 1, 2, 4 and 8 threads;
- a cancellation request stops the run within one epoch, and an exception thrown in the parallel body
  surfaces after the region;
- the edge-offset arithmetic stays correct above 2^32 (test the helper directly; don't allocate a
  graph that big).

## PL.4 Python, R and pipeline surface

**Change:** as in the Design: the binding, `layout.py`, the two layout steps of `pipeline.py`, and the
`actionet-r` glue. The R change lands in the same logical change as the submodule bump that `actionet-r`
picks up.

**Tests:**
- `tests/test_layout_network.py` (new; replaces `tests/test_layout_network_uwot_options.py`):
  - the three methods run, and an invalid method (including `leopold`) raises `ValueError`;
  - `pcg_rand`, `rng_type` and `grain_size` warn when set to non-defaults;
  - batch output is identical at 1 and 4 threads;
  - f32 graph weights, i64 indices, and strided or C-order init all work;
  - Ctrl-C interrupts a long layout (reuse the `tests/test_parallel_safety.py` pattern).
- `tests/test_binding_strides.py`: switch the layout case from `leopold2` to `umap`.
- `tests/test_const_inputs.py`: the layout inputs are unchanged after the call.
- The test list recorded in PL.2 passes again.

## PL.5 Gate

Compare against the PL.1 artifacts. The margins are provisional; adjust them after the first run.
- **Neighborhood preservation, label purity and trustworthiness:** for each dataset and dimension,
  each new mean is at least uwot's mean minus `max(0.01, 2 x uwot's seed-to-seed standard
  deviation)`.
- **Wall time:** no slower than uwot at 1, 4 and 14 threads on `scale_25k` and `scale_200k`.
- **Memory:** 200k dRSS well below the P0 value of 12.0 GB, and at or below the P6.8 target of about
  13 GB at 1.15M cells (measured on the atlas, or extrapolated from 200k).
- **Determinism:** batch output bitwise equal across thread counts on every dataset.
- **Independence:** the independence reviewer runs an identifier and token-shingle similarity scan
  (normalized tokens, 5-grams, Jaccard per file pair) between each new file and each removed file at
  the pre-removal commit. Every shared run of 50 tokens or more is reviewed, and the result is
  recorded.
- **Visual review:** side-by-side 2D and 3D PNGs per dataset. The maintainer signs off on the output
  change.

## PL.6 Finish

**Change:**
- Regenerate the `layout` and `colors` goldens (T3), together with the color orientation (`orient_svd` in `color_map.cpp`, from P6.12) if D17
  is approved by then.
- `tests/core_cleanup/tolerances.yaml` and the harness: add a check that batch layout output is equal
  at 1 and 4 threads on the capture machine. Keep cross-platform layout comparisons at T2.
- Add umap-learn to `THIRD_PARTY_NOTICES.md` if the implementer consulted its source.
- Make the doc and decision updates below.

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/test_layout_network.py tests/test_binding_strides.py tests/test_const_inputs.py tests/test_parallel_safety.py -q
pytest tests/core_cleanup -q -k "layout or colors"
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/benchmark_layout_quality.py --datasets toy,scale_25k,scale_200k --threads 1,4,14 --seeds 0,1,2
python tests/core_cleanup/perf_baseline.py --steps layout --datasets scale_25k,scale_200k --threads 1,4,14
```

`actionet-r`: `R CMD INSTALL .`, then the layout examples, against the bumped submodule.

## Acceptance

- No file from the licensing scope remains in either repo's working tree, and no source file includes
  one.
- The provenance record is complete: the signed-off spec, the implementer's list of sources, and the
  independence scan result.
- The PL.5 gate passes, and the maintainer has signed off.
- Batch layouts are bitwise equal across thread counts; the layout is cancellable; there are no 32-bit
  edge limits.
- The P6 items taken over are each done (or, for D9, waiting on its decision).

## Docs and `DECISIONS.md`

- A new `context/DECISIONS.md` entry, "UMAP layout implemented in libactionet", mirrored in
  `src/libactionet/context/DECISIONS.md`. It covers:
  - the GPL-3 treatment of uwot-derived code, and the provenance protocol;
  - the intentional output change for `layout` and `colors`, with the PL.5 evidence;
  - the methods kept, and the removal of `leopold`, `leopold2`, `ai` and `aj`;
  - the random-number contract: the same seed gives the same random stream on every platform, while
    floating-point results may still differ across compilers and CPUs;
  - batch mode is bitwise identical across thread counts, and non-batch mode is not;
  - the deprecated parameters (`pcg_rand`, `rng_type`, `grain_size`; `approx_pow` if PL.5 makes it a
    no-op).
- `src/libactionet/TODO.md`, R follow-ups: the new `layoutNetwork` overload and `UmapLayoutParams`, the
  removed methods and parameters, the deprecations, and the new layout outputs in R.
- The `layout_network` docstring, and the layout parameters of `run_actionet`, follow
  `context/DOCSTRING_STYLE.md` (the reference is `src/actionet/decomposition/kernel.py`).
  `mkdocs build --strict` checks them (`docs/hooks/check_docstrings.py`).
- `plans/core_cleanup/RESULTS.md`: PL's gate numbers, tiers and perf deltas.

## Risks

- **Changed layouts.** Users will see different embeddings. That's why there is a quantitative gate
  plus maintainer sign-off, and the change is announced in the changelog and `DECISIONS.md`.
- **Spec leakage.** The spec author has read uwot. The mitigations are a functional-only spec that
  cites its sources, a reviewer for the spec, a separate implementer, and the PL.5 similarity scan.
- **Layout missing between PL.2 and PL.4.** The topic branch merges into `dev-core-cleanup` only after
  PL.6.
- **R coordination.** The R glue edit, the `RcppExports` regeneration and the submodule bump land
  together.

## Results

To be filled in as the slices land: decisions taken, the sources the implementer consulted, the
independence scan result, the gate numbers, deviations and follow-ups.
