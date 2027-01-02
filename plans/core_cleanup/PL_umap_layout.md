# PL - An independent UMAP layout, first beside uwot, then replacing it (Stage 3)

**Status (2027-01-01, Stage 3):** uwot is removed. The maintainer signed off on the field tests
("Real-world tests of the actionet UMAP engine have been successful. PL phase may proceed."), which
closes Stage 2 ([PL_FIELD_TESTS.md](PL_FIELD_TESTS.md)). Stage 3 ran on `core-cleanup/pl7-uwot-removal` in both
repos: every uwot and pcg file and their glue are deleted, `layout_network` and `run_actionet` have one
engine with no selector, the uwot-only arguments are removed without a deprecation period, and both
repos ship `THIRD_PARTY_NOTICES.md` ("Stage 3" and "Results"). **Merged into `dev-core-cleanup`** in both
repos, with the submodule bumped, and pushed (user, 2027-01-02; libactionet `7853407`, parent `c860920`); CI passed
(11 of 11 jobs). PL is complete in these two repos. `actionet-r`'s adoption is a separate
follow-up (item `r-adoption` of the program plan). The sections below Stage 3 keep the history of
Stages 1 and 2; where they say uwot "stays", that held until Stage 3.

**Status (2027-01-01, Stage 1):** Stage 1 done on macOS and **merged into `dev-core-cleanup`** (user,
2027-01-01: other branches build on it). The PL.5 gate passed and the maintainer signed off on
internal use; PL.6 is done, with the defaults decided after the gate ("PL.6 defaults"). uwot stays
the default, and no release ships before it is removed. The Linux check ran on 2027-01-01
([PL_LINUX_RESULTS.md](linux_mkl/PL_LINUX_RESULTS.md)): correct and deterministic everywhere, with two results for the
maintainer (one-thread speed, atlas memory). Stages 2 and 3 continue from `dev-core-cleanup`.

**Status (2026-12-31):** Stage 1 started. On 2026-12-31 the user restructured PL from a replacement
into a feature. The new engine is built on its own branch and runs beside uwot. uwot stays intact, is
the default, and is removed only after the new engine has been used in real work. The branch is for
internal testing and does not ship until uwot is gone. The plan below replaces the PL plan of
2026-12-13. Its design of the new engine is kept ("Design"); what changed is how the engine gets into
the code base and when uwot leaves ("What changed on 2026-12-31").

**Repos:** both. `actionet-r` is untouched until Stage 3.
**Branches:** `feature/umap-layout` in both repos, from the `dev-core-cleanup` tips (parent `2c7c20d`,
libactionet `ccd4325`). It merged `dev-core-cleanup` in from time to time, and Stage 1 was merged back
into `dev-core-cleanup` on 2027-01-01 (user), before Stage 3 as first planned, because other branches
build on it. Later work (Stage 2 fixes, Stage 3) starts from `dev-core-cleanup`. The clean-room work
happens on `feature/umap-layout-impl` ("Working setup").
**Depends on:** P3 only:
- `ExecutionPolicy`, `parallel_for_safe` / `ParallelGuard`, cancellation (`core/parallel.hpp`);
- `SparseView` / `DenseView` (`core/views.hpp`);
- `held_sparse`, `held_dense` and `interruptible()` (`wp_utils.h`).

**Absorbs P6 slice D:** P6.1 items 3-5, the layout consumer in P6.2, all of P6.8, the layout part of
P6.9 ("Work taken over from P6"). P6.12, the color orientation (D17), now lands on its own
on `dev-core-cleanup`.

Line numbers below were taken at parent `2c7c20d` and libactionet `ccd4325`. Re-check them before editing.

## Stages

| Stage | What | Where | Ends with |
|---|---|---|---|
| 0 | D17 (oriented color SVD) and D15 (pip-h5py CI leg) | own topic branches into `dev-core-cleanup` | merged there; the feature branch picks them up |
| 1 | The new engine, opt-in: PL.1-PL.6 | `feature/umap-layout` | the PL.5 gate and your sign-off for internal use |
| 2 | Field testing | `dev-core-cleanup`, installs for internal users | your sign-off to remove uwot (**given 2027-01-01; closed**) |
| 3 | Removal of uwot and licensing: PL.7 | `core-cleanup/pl7-uwot-removal` in both repos, from `dev-core-cleanup` | merge into `dev-core-cleanup` (**done, 2027-01-02**; R adoption is a separate follow-up) |

## Goal

1. Add an independent UMAP layout, written only from public or permissively licensed sources and built
   on the P3 seams, as `layout_network(..., engine="actionet")`.
2. Keep uwot intact and the default (`engine="uwot"`) until Stage 3.
3. Keep `layout_network` working for current callers. The Perturb-seq pipeline passes `batch`,
   `grain_size`, `rng_type` and `opt_method`
   (`PerturbseqPipeline/src/pertpipeline/stages/secondary_analysis.py:389-408`). **Superseded in Stage 3**
   (user, 2027-01-01): the uwot-only arguments are removed without a deprecation period, and the
   Perturb-seq pipeline is disregarded.
4. Make the new engine's batch-mode layout bitwise identical across thread counts, with a random stream
   that is the same on every platform. Make it cancellable, and read the graph without copying it.
5. In Stage 3, remove every uwot-derived file, so the package is MIT/BSD-only.

## Decisions

### Maintainer, 2026-12-10 (still in force)

- The whole uwot repository is GPL-3. Every file derived from uwot is treated as GPL-3, whatever its
  header says. Such files are removed rather than re-vendored (Stage 3). Until then, treat builds as
  containing GPL-3 code.
- The replacement is an independent rewrite under the provenance protocol below.
- `leopold`, `leopold2`, `ai` and `aj` are removed with no deprecation period. That now happens in
  Stage 3, and until then they work with `engine="uwot"`.

### User, 2026-12-31

- **Feature, not replacement:** a branch of its own, with the new engine beside uwot.
- **Rollout:** opt-in, then removal. uwot is the default until it is deleted, with no default flip in
  between. Removal starts on the maintainer's sign-off. A field-test log is kept
  ([PL_FIELD_TESTS.md](PL_FIELD_TESTS.md), from PL.6), with no fixed checklist.
- **Shipping:** internal testing only, and no release until uwot is stripped. The licensing work (PL.0's
  notices, `license-files`) moves to Stage 3.
- **Names:** `engine="uwot"` (the default) and `engine="actionet"`, plus a private environment switch,
  `ACTIONET_LAYOUT_ENGINE`.
- **D9** (z-jitter): approved, for the new engine only. uwot output does not change.
- **D15** (pip-h5py CI leg) and **D17** (oriented color SVD): approved. Each lands on its own on
  `dev-core-cleanup`, not on the feature branch.
- **D24:** this restructuring, in [X_decisions_docs_r_coordination.md](X_decisions_docs_r_coordination.md), X.1.4.
- **The spec's open questions** (after both spec reviews; spec §2.5):
  - Q1: batch attraction factor 2 by default, the balance of umap-learn and of the in-place mode. PL.5
    also measures factor 1, through the private benchmark switch `ACTIONET_LAYOUT_ATTRACTION_SCALE`,
    which goes once PL.5 fixes the value. **Fixed at 2** after the gate (2027-01-01); the switch is
    removed in PL.6.
  - Q2: `largevis` as the spec has it: clip 4, uniform negatives, γ = `repulsion_strength`.
  - Q3-Q9: accepted as the spec wrote them.

### PL.6 defaults (user, 2027-01-01)

Decided after the PL.5 gate and its addendum (`tests/benchmark_results/core_cleanup/PL_gate/`,
`addendum/README.md`). The engine changes come from a clean-room agent, with spec revision 4.

- **Attraction factor 2**, fixed; `ACTIONET_LAYOUT_ATTRACTION_SCALE` is removed. Factor 2 stays within
  0.0023 of uwot in every gate row; factor 1 passes too but with less slack (+0.0064 against +0.0094).
- **No batch SGD.** Batch mode uses Adam; `opt_method="sgd"` with `batch=True` raises `ValueError` with
  the new engine. At the default step batch SGD fails every gate row, in both engines (25k 2D label
  purity 0.557 and 0.556 against 0.994); at a step of 0.01 it reaches 0.971 and 0.972; it is no faster
  than Adam (interleaved timing within noise). uwot keeps it until Stage 3.
- **`approx_pow` has no effect** with the new engine: it always computes the power exactly (no
  consistent speed difference, quality within 0.0005; spec §5.5). The keyword stays for uwot and for
  callers that pass it (the Perturb-seq pipeline); it is recorded for uwot only. At removal it
  becomes a deprecated no-op, and the release after removes it (**superseded:** Stage 3 removed it outright). **Since the Linux check** (user, 2027-01-01; spec revision 5) the one
  power comes from tables set up once per call, within one ulp, because glibc's `powf` left one
  thread slower than uwot ("Faster power, clean room" in Results).
- **In-place mode stays an opt-in** (`batch=False`, SGD). Against uwot's in-place mode it is at least as
  good (neighborhood preservation clearly higher) and 1.2-1.4x slower at 14 threads, the one
  configuration where the new engine is slower. Its speed is not worked on unless field tests use it;
  whether it survives Stage 3 depends on that.
- **`run_actionet` runs 200 epochs with the new engine** (`layout_epochs=None`: 200 in 2D, 100 in 3D);
  uwot keeps 100 and 50, so its layouts do not change. In batch mode each cell moves once per epoch:
  at 200k cells 100 epochs leave the 2D layout unconverged in both engines (label purity 0.960 against
  0.998 at 200), and 200 epochs beat 100 on every dataset and metric, while 500 add little (measured on
  the new engine, 14 threads, seeds 0-2):

  | 2D epochs | small_full NP / trust. | 25k NP / purity | 200k purity / trust. | 200k wall s (seed 0) |
  |---|---|---|---|---|
  | 100 | 0.2524 / 0.9635 | 0.1483 / 0.9937 | 0.9602 / 0.9486 | 25.6 |
  | 200 | 0.2665 / 0.9673 | 0.1572 / 0.9971 | 0.9978 / 0.9697 | 51.6 |
  | 500 | 0.2691 / 0.9674 | 0.1620 / 0.9973 | 0.9983 / 0.9707 | 152.7 (under load) |

  The atlas (1.48M cells) was measured at 200 and 400 epochs in the Linux check: 400 improve every metric
  by less than 0.005 (2D label purity 0.758 -> 0.762) at twice the time, so 200 stay the default at every
  size.
- **Default keys** (user, 2027-01-01, on `dev-core-cleanup`): `layout_network` writes
  `f"{method}_{n_components}d_{network_key}"` and `compute_node_colors` `"colors_actionet"`, the keys of
  `run_actionet` and the plots (`context/DECISIONS.md`, "Default layout and color keys are those of
  `run_actionet`").
- `run_actionet` checks its layout arguments before step 1, and its 3D layout gets at least one epoch
  (two docs-cleanup findings).

## What changed on 2026-12-31

| Plan of 2026-12-13 | Now |
|---|---|
| PL.2 deletes uwot before the implementer starts. That deletion is what keeps the implementer from seeing uwot | uwot stays. A clean-room clone keeps the implementer away from it instead: a sparse checkout without the uwot files, built with `LIBACTIONET_WITH_UWOT=OFF` |
| `layoutNetwork(G, init, UmapLayoutParams, ExecutionPolicy)` replaces both overloads | New code goes only in new files (`layoutUmap`). The uwot overloads and binding stay until Stage 3 |
| Remove `leopold`, `leopold2`, `ai` and `aj`; deprecate `pcg_rand`, `rng_type` and `grain_size` | All stay for `engine="uwot"`. With `engine="actionet"`, the uwot-only arguments warn that they are ignored, and the leopold methods raise. Removal and deprecation happen in Stage 3 |
| Regenerate the `layout` and `colors` goldens (T3) | The uwot goldens stay (T0 on the default path). The new engine gets its own goldens |
| PL.4 forces `actionet-r` to move its pin | R is untouched until Stage 3 |
| PL.0 notices first | Moved to Stage 3 |
| D9 z-jitter in the pipeline for every layout | New engine only |
| D15 and D17 inside PL | Own changes on `dev-core-cleanup`, now |
| The spec author may have read uwot | The spec author is clean too |
| Datasets `toy`, `scale_25k`, `scale_200k`, `atlas` | Harness names: `small_full`, `scale_subset_25k`, `scale_subset_200k`, and the atlas through `ACTIONET_ATLAS_H5AD` |

## Constraints (from `context/DECISIONS.md`; do not re-litigate)

- "Execution policy and parallel safety": no exception escapes an OpenMP region. Cancellation goes
  through the policy token or the binding's scope.
- "Boundary views alias only into const consumers": the layout reads the graph and the initial
  coordinates through views and never writes to them.
- "OpenMP as hard requirement" and the HPC build guardrails: no new build or runtime dependencies.
- "Third-party code is changed only through patch files": the uwot files stay byte-for-byte as they are.
- R parity rule (README): `actionet-r` switches its glue in the same logical change as its submodule
  bump (Stage 3). The change is logged in `src/libactionet/TODO.md`.
- The provenance protocol below is mandatory.

## Licensing scope (verified 2026-12-10; extended 2026-12-31)

Files removed in Stage 3, all under `src/libactionet/`:
- `include/extern/uwot/`, all 10 headers. Only `coords.h`, `epoch.h`, `gradient.h`, `optimize.h`,
  `sampler.h`, `tauprng.h` and `update.h` are compiled in. `perplexity.h`, `supervised.h` and
  `transform.h` are dead.
- `src/visualization/_UmapFactory.hpp`. Its header calls it a modified copy of the `UmapFactory` in
  uwot's Rcpp interface.
- `src/visualization/_uwot_rng.hpp` and `_uwot_parallel.hpp`. These were added in `880be74` ("License
  cleanup") as MIT replacements for the GPL `rng.h` and `rparallel.h`. They reproduce those files'
  public names and seed layout, so they are treated as derived.
- ACTIONet glue modeled on uwot's interface: `src/visualization/uwot_actionet.cpp`,
  `include/visualization/uwot_actionet.hpp`, `include/visualization/UwotArgs.hpp` and
  `include/visualization/OptimizerArgs.hpp`.
- `src/visualization/find_ab.cpp` and `include/visualization/find_ab.hpp`, from umappp, which is
  itself a port of uwot.
- **Added 2026-12-31:** `_EXCLUDE/extra/visualization_ext.cc` and its header `visualization_ext.h`.
  The `.cc` uses `uwot::Coords`. Both are tracked but not built. The clean room leaves out all of `_EXCLUDE/`.
- `include/extern/pcg/`. Only `_uwot_rng.hpp` uses it. Its `vendor/vendored.toml` entry goes with the
  files, and so does the entry of `uwot`.

ACTIONet glue that calls the scope and goes with it in Stage 3:
- `src/visualization/layout_network.cpp` and `include/visualization/layout_network.hpp`. Both are pure
  glue: the two `layoutNetwork` overloads, and the default constants `LR_OPT_ALPHA` and `ADAM_*`, which
  come from `UwotArgs.hpp` / `OptimizerArgs.hpp`.
- The `layout_network` binding (moved to `src/actionet/bindings/wp_layout_uwot.cpp` in PL.2).

Out of scope:
- The other vendored libraries: Armadillo, hnswlib, aarand and colorspace, plus fastapprox's
  `fasterlog2` formula, which the `jsd` distance uses. Stage 3 adds their notices.
- Git history. Earlier commits and tags still contain the uwot files.

## Provenance protocol (adapted 2026-12-31)

**Sources** the spec may cite and the implementer may consult:
- the UMAP paper (McInnes, Healy and Melville, 2018, arXiv:1802.03426);
- umap-learn (BSD-3), for the edge pruning, the epochs-per-sample schedule, the negative-sample
  schedule, the gradient clamp, the linear learning-rate decay, the default `n_epochs` and the a/b
  curve fit;
- Adam (Kingma and Ba, 2015);
- LargeVis (Tang et al., 2016) and its reference implementation (Apache-2.0);
- SplitMix64 (Vigna, public domain), and Lemire's multiply-shift bounded random draw (2019).

**Off limits** for the spec author, the implementer and the code reviewer:
- the licensing-scope files and the glue that goes with them;
- their git history (`git log -p`, `git show <rev>:<path>`, `git cat-file` on those paths);
- uwot and umappp in any form, including web copies.

**Roles:**

| Role | Reads uwot? | Steps |
|---|---|---|
| Orchestrator (the planning session) | Only the ACTIONet glue that PL.2 moves or guards. Never the licensing-scope files | setup, PL.2, PL.5 runs, PL.6, merges |
| Spec author (fresh agent) | No. It reads the cited sources, the public parameters of `layout.py`, and this file | PL.1 spec |
| Spec reviewer (fresh agent) | Yes. It compares the spec with uwot and the glue | PL.1 sign-off |
| Reference and benchmark agent | No. It runs uwot as a black box | PL.1 capture, PL.5 runs |
| Implementer (fresh agent, clean-room clone) | No | PL.3, PL.4, and later fixes |
| Code reviewer (fresh agent) | No. Its findings go back to the implementer | PL.5 |
| Independence reviewer (fresh agent) | Yes. It compares the new files with the scope files in the same tree | PL.5 |

The implementer records every source it consulted in "Results". If it used umap-learn source, Stage 3
credits it (BSD-3) in `THIRD_PARTY_NOTICES.md`.

## Working setup

Stages 1 and 2 (historical): the worktrees and the clone below were removed on 2027-01-02, with their local
branches, after every commit on them had reached `dev-core-cleanup` (`PL_reference` there is byte-identical to
`feature/umap-layout-ref`). Stage 3 ran in the main checkout.

The main checkout stays on whatever branch the user works on. All PL work happens in siblings of it,
each with its own `.venv` (Python 3.14, the main venv's packages, `pip install --no-deps -e .`).

| Directory | Kind | Branch (parent / libactionet) | Used by |
|---|---|---|---|
| `../actionet-python-umap` | linked worktrees (parent and submodule) | `feature/umap-layout` / `feature/umap-layout` | orchestrator |
| `../actionet-python-umap-ref` | linked worktrees | `feature/umap-layout-ref` / detached at the base | reference agent. A stable uwot build for long runs while PL.2 changes the build. Its commits merge into `feature/umap-layout` |
| `../actionet-python-umap-cleanroom` | **separate clones** (parent and libactionet), cut after PL.2 | `feature/umap-layout-impl` / `feature/umap-layout-impl` | implementer only |

The clean room uses clones rather than linked worktrees. `git sparse-checkout` turns on
`extensions.worktreeConfig` in the repository it runs in, and a clone keeps that out of the main
repositories' configuration.
- Sparse patterns: everything except the licensing scope, `layout_network.{hpp,cpp}`,
  `_EXCLUDE/extra/visualization_ext.cc` and the parent's `wp_layout_uwot.cpp`.
- It is built with `CMAKE_ARGS=-DLIBACTIONET_WITH_UWOT=OFF`.
- A commit in a sparse checkout keeps the excluded files in the tree. This was checked in a scratch
  repository on 2026-12-31, and is checked again with `git ls-tree` when the clean room is cut.
- Its branches reach the worktrees by `git fetch` from the clones.

**CI:** `tests.yml` runs on pushes to `dev`, `main`, `dev-core-cleanup` and `core-cleanup/**`. PL.2
adds `feature/**`. Every push to `origin` needs the user's approval.

## File ownership

| Step | Files |
|---|---|
| PL.1 reference | new `tests/benchmark_layout_quality.py`, new `tests/benchmark_results/core_cleanup/PL_reference/` (small artifacts only) |
| PL.1 spec | new `plans/core_cleanup/PL_umap_layout_spec.md` |
| PL.2 seam | `src/libactionet/CMakeLists.txt`, `src/libactionet/include/libactionet.hpp`, `src/libactionet/tests/CMakeLists.txt`; parent `CMakeLists.txt`, `src/actionet/bindings/{_core.cpp, wp_visualization.cpp, wp_build_info.cpp}`, new `wp_layout_uwot.cpp`; `src/actionet/visualization/layout.py`, new `src/actionet/visualization/_layout_actionet.py` (stub); `src/actionet/pipeline.py` (the layout steps 5-6 only); `tests/conftest.py` (the `requires_uwot` marker), the four uwot test files; `tests/core_cleanup/{harness.py, perf_baseline.py}` (engine fingerprint and cache key); `.github/workflows/tests.yml`; `pyproject.toml` (marker only) |
| PL.3 core | new `src/libactionet/include/visualization/umap_layout.hpp`, new `src/libactionet/src/visualization/{umap_layout.cpp, _umap_gradients.hpp, _umap_optimizers.hpp, _umap_rng.hpp, umap_curve_fit.hpp, umap_curve_fit.cpp}`, new `src/libactionet/tests/test_umap_layout.cpp`, `src/libactionet/tests/CMakeLists.txt`, `src/libactionet/include/libactionet.hpp` (one include) |
| PL.4 surface | new `src/actionet/bindings/wp_layout_umap.cpp`, parent `CMakeLists.txt` and `_core.cpp` (one line each), `src/actionet/bindings/wp_build_info.cpp` (adds `"actionet"` to `layout_engines`), `src/actionet/visualization/_layout_actionet.py`, `src/actionet/pipeline.py` (the engine resolution and D9 only), new `tests/test_layout_network.py` (spec §1.4 is the full list) |
| PL.5 gate | `tests/benchmark_layout_quality.py`, `plans/core_cleanup/RESULTS.md`, new `plans/core_cleanup/linux_mkl/PL_LINUX_CHECK.md`, this file's Results |
| PL.6 finish | `tests/core_cleanup/` (new `layout_actionet` and `colors_actionet` steps and goldens, `tolerances.yaml`), `context/DECISIONS.md` and `src/libactionet/context/DECISIONS.md` (draft entry), `src/libactionet/TODO.md`, new `plans/core_cleanup/PL_FIELD_TESTS.md` |
| PL.7 removal | the licensing scope and its glue (deleted), `vendor/vendored.toml`, the build option, the uwot tests, `layout.py`, the goldens, `THIRD_PARTY_NOTICES.md` (new, both repos), `pyproject.toml`; `actionet-r` glue |

In `pipeline.py`, PL touches only the two layout steps. `compute_node_colors` and `color_map.cpp`
belong to D17.

---

## P0 baseline evidence (`tests/benchmark_results/core_cleanup/BASELINE.md`)

- `layout` 2D, wall time in seconds at threads 1 / 4 / 14: 15.2 / 5.2 / 2.8 at 25k cells (dRSS
  0.75 GB); 261 / 101 / 41 at 200k cells (dRSS 12.0 GB).
- (Reported, P6.8) layout peak RSS is 69-91 GB at 1.15M cells.
- The harness compares layouts loosely (shape and finiteness; Procrustes error reported only), and
  `colors` is at `report` in `tests/core_cleanup/tolerances.yaml` until D17 lands.

## Evidence about the current integration (verified; re-checked 2026-12-31)

1. **Graph and coordinate copies.** The binding converts the scipy graph with `scipy_to_arma_sparse`
   and the init with `numpy_to_arma_mat` (`wp_visualization.cpp:50-51`). The glue makes further copies
   of the graph and the init.
2. **32-bit counters** in the glue: the edge index overflows at 2^31 edges.
3. **Dangling references.** `UwotArgs` holds references to `alpha` and `gamma`, which dangle after a
   copy.
4. **Seeds aren't portable.** Seeds are drawn through `std::uniform_int_distribution`, whose algorithm
   the C++ standard doesn't fix.
5. **Non-batch results depend on the thread count and `grain_size`.**
6. **No cancellation.** The binding releases the GIL with a plain `gil_scoped_release`
   (`wp_visualization.cpp:73-76`), not `interruptible()`.
7. **Current defaults** (`layout.py:13-45`): `method="umap"`, `batch=True`, `opt_method="adam"`,
   `approx_pow=True`, `negative_sample_rate=3.0`, `beta1=0.5`, `beta2=0.9`, `eps=1e-7`, `n_epochs=0`
   (auto), `alpha=-1` (meaning `learning_rate`). The C++ header's own defaults differ
   (`negative_sample_rate=5`, `approx_pow=false`); the binding passes all of them.
8. **Unused methods.** `leopold` and `leopold2` appear only in tests
   (`test_layout_network_uwot_options.py`, `test_binding_strides.py:102-127`) and in the wrappers.
9. **No padding in the binding.** `layout.py:200-204` rejects an init with fewer than `n_components`
   columns. The only zero z is in `pipeline.py:327-331`, when the init has fewer than 3 columns.
10. **No parameter record.** `layout_network` writes only `obsm[key_added]`.

## Work taken over from P6

- P6.1 item 3 (32-bit edge-count guard): not needed in the new engine, whose offsets are 64-bit.
- P6.1 item 4 (`UwotArgs` accessors): dropped. `UwotArgs` is deleted in Stage 3.
- P6.1 item 5 (3D z-init, D9): approved for the new engine only, and done in PL.4.
- P6.2, the layout consumer: the new engine reads CSR rows directly.
- P6.8 (layout without graph copies): PL.3 and PL.4 for the new engine. The init columns are sliced
  before `scale` in `pipeline.py` (PL.2, for both engines if it is T0 for uwot).
- P6.9, the layout part: the new engine's progress honors `verbose` and writes to stderr.
- P6.12 (color orientation): D17, on its own branch.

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
  reads as automatic (500 or 200), more than the 2D layout gets. **Fixed** in PL.6: the 3D layout gets
  `max(1, layout_epochs // 2)`, and `0` stays automatic for both.
- `run_actionet` checks `layout_method` and a one-column `layout_init_key` only at step 5, after
  the earlier steps have written their results. **Fixed** in PL.6: `layout_method`, `layout_epochs`,
  `layout_engine` and the shape of `layout_init_key` are checked before step 1
  (`tests/test_run_actionet_layout.py`).
- `layout_network` prints "Optimization finished" whatever `verbose` is (P6.9 covers the C++ side).
  The new engine prints nothing with `verbose=False`; uwot's message stays until Stage 3.
- `plot_feature_expression`'s 3D fallback is hard-coded to `obsm["umap_3d_actionet"]` (it is
  `plot_umap_interactive`'s). **Resolved** by the default keys: it is the default key of
  `layout_network(n_components=3)`.
- The comment before `_core.compute_node_colors` in `src/actionet/visualization/layout.py` describes
  the mapping to Lab; after D17 it should say that the singular vectors are oriented first.
  **Fixed** by the docs cleanup.

---

## Design (of the new engine; unchanged except where marked)

The functional spec is `PL_umap_layout_spec.md` (PL.1). This section fixes the structure, contracts
and parameter surface.

**Public C++ surface** (`include/visualization/umap_layout.hpp`, new):
- `UmapLayoutParams`, a value type with no reference members and with its own defaults:
  - method `{umap, tumap, largevis}`, `n_components`, `spread`, `min_dist`, `a`, `b` (0 means fit from
    `spread` and `min_dist`);
  - `n_epochs` (0 means auto), `learning_rate`, `repulsion_strength`, `negative_sample_rate`,
    `approx_pow`, `batch`;
  - optimizer `{adam, sgd}` with `alpha`, `beta1`, `beta2`, `eps`; and `verbose`.
- `void layoutUmap(const SparseView& G, const DenseView& init, DenseView out, const UmapLayoutParams&, const ExecutionPolicy&)`.
- An `arma` overload of `layoutUmap`, for the R glue in Stage 3. **(2026-12-31)** `layoutNetwork`
  keeps its uwot overloads until Stage 3, when it becomes a thin forwarder to `layoutUmap`.

**Methods.**
- `umap`: exact pow, or a fast pow when `approx_pow` is set.
- `tumap`: UMAP with a = b = 1.
- `largevis`.

**Semantics** (from the cited sources; constants and formulas go in the spec, with citations):
- Edges with `w < w_max / n_epochs` are pruned, and `epochs_per_sample = w_max / w`.
- Negative samples come from the epoch-accumulator schedule at `negative_sample_rate`.
- The learning rate decays linearly.
- Gradient components are clamped to ±4.
- The UMAP and LargeVis gradients use their sources' constants.
- Adam uses bias correction. The current public defaults (`beta1=0.5, beta2=0.9, eps=1e-7`) are kept.
- `n_epochs = 0` means 500 epochs when n ≤ 10k, otherwise 200.
- a and b come from a two-parameter Levenberg-Marquardt fit of `1/(1+a x^(2b))` to the target curve, on
  300 points in `(0, 3*spread]`.
- `approx_pow=True` uses float `exp2f(b * log2f(d2))`. If PL.5 shows no speed difference over
  `std::pow`, the flag is kept as accepted but has no effect in the new engine.

**Update modes.**
- `batch=true` (the default, which the pipelines use):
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
- The graph is read through a `SparseView` (CSR, f32 or f64 values, i32 or i64 indices). CSC input is
  converted once. No `arma::sp_mat` copy is made.
- Per-edge state is 16 bytes: tail (u32), `epochs_per_sample`, next sample and next negative sample
  (f32 each). Row offsets are u64.
- Coordinates, the gradient and the Adam moments are float32 arrays of size n x d.
- `init` is read straight into the float buffer, and the result is written straight into the caller's
  f64 output.

**Python and pipeline (2026-12-31).**
- `layout_network(..., engine=None)` picks the engine in this order: the argument, then
  `ACTIONET_LAYOUT_ENGINE`, then `"uwot"`. In a build without uwot, the last fallback is `"actionet"`.
  `engine="uwot"` raises `ValueError` in such a build.
- With `engine="actionet"`:
  - `pcg_rand`, `rng_type`, `grain_size`, `ai` and `aj` warn when set to non-defaults, and are ignored;
  - `method="leopold"` and `"leopold2"` raise `ValueError`.
- `uns[f"{key_added}_params"]` records the engine and the resolved parameters, for both engines.
- `run_actionet(..., layout_engine=None)` passes the engine to both layout steps.
- D9: when the pipeline's 3D init has fewer than 3 columns and the engine is `"actionet"`, the z column
  is a seeded N(0, 1e-4) draw added after `scale`, so it stays at 1e-4. With uwot, z stays flat.

---

## Stage 0: own changes on `dev-core-cleanup`

**D17, oriented SVD in `compute_node_colors`** (`core-cleanup/d17-color-orientation`, both repos).
- **Done 2026-12-31** and merged into `dev-core-cleanup` (parent `4d7ec99`, libactionet `3bee248`), then into
  this branch (`de5183c`). Its docstring sentence was dropped before the merge: the docs rewrite on
  `docs-cleanup` owns that docstring, and the rule is recorded in `DECISIONS.md` and `color_map.cpp`.
  `computeNodeColors` orients its three left singular vectors alone with `orient_columns`, the rule of
  the correction basis, which is now shared in `utils_decomp`. It does not orient them with V
  (`orient_svd`), because that would tie the colors to the orientation of the axes. Each node keeps its
  color when the coordinates are reflected, rotated or reordered.
- T3 for colors: the `colors` golden is recaptured (the `layout` golden is unchanged), and
  `steps.colors.portable` moves from `report` to T2. New `tests/test_node_colors.py`.
- `DECISIONS.md` in both repos ("Node colors use an oriented SVD"), the ledger row, and the R
  follow-up in `src/libactionet/TODO.md`.

**D15, pip-h5py CI leg** (`core-cleanup/d15-pip-h5py`, parent only). One `include` leg in the `python`
job of `tests.yml`, with h5py from pip. The leg asserts that `_core` and h5py load two libraries.
**Done 2026-12-31** and merged into `dev-core-cleanup` (`01e805b`). It runs once the branch is pushed.

## Stage 1: the new engine, opt-in

### PL.1 Reference capture and spec (in parallel)

**Reference** (reference agent, in `../actionet-python-umap-ref`):
- New `tests/benchmark_layout_quality.py` on `tests/benchmark_support.py`, with
  `--engines uwot,actionet`. Engines missing from the build are skipped.
- It runs the pipeline's layout recipe: 2D, then 3D from the 2D result, as `op_layout` in
  `tests/core_cleanup/harness.py:1715` does. Seeds 0, 1 and 2; threads 1, 4 and 14; datasets
  `small_full`, `scale_subset_25k`, `scale_subset_200k`, and the atlas if `ACTIONET_ATLAS_H5AD` is set.
- **Metrics**, with scipy only (scikit-learn is not a dependency):
  - neighborhood preservation at k = 15: on a fixed sample of 10k cells, the overlap between a cell's
    15 highest-weight graph neighbors (all of them if it has fewer) and its 15 nearest neighbors in the
    embedding (`scipy.spatial.cKDTree`);
  - label neighbor purity at k = 15 (`CellLabel` or `CellType`);
  - trustworthiness at k = 15 (Venna and Kaski, 2001) against the reduction;
  - Procrustes error against seed 0 (reported only);
  - wall time and peak RSS.
- **a/b reference grid:** `spread` in {0.5, 1, 2} x `min_dist` in {0.001, 0.01, 0.1, 0.5, 1}, plus the
  pairs the pipelines use. It is fitted with `scipy.optimize.curve_fit` on the target curve that
  umap-learn fits. The C++ test of the curve fit checks against this grid and umap-learn's published
  value for `spread=1, min_dist=0.1`.
- **Artifacts:** small ones go to `tests/benchmark_results/core_cleanup/PL_reference/`. Large
  coordinates stay under `data/`, and their SHA-256 sums are committed. These are the uwot baseline
  after Stage 3.

**Spec** (spec author, then spec reviewer). `plans/core_cleanup/PL_umap_layout_spec.md`, modeled on
`PI_lanczos_spec.md`:
- provenance;
- the objective, and each method's attractive and repulsive gradients, with constants;
- pruning, the epochs-per-sample and negative-sample schedules, the learning-rate decay, the clamp;
- SGD and Adam, with `alpha=-1` meaning `learning_rate`;
- the batch and in-place modes, and the gradient scaling derived from the objective;
- the random-number definition, with test vectors;
- the curve fit and the `n_epochs` default;
- the contracts:
  - input validation;
  - threading, determinism and cancellation;
  - `verbose=False` prints nothing;
- the parameter table, with the uwot-only arguments marked "ignored with a warning";
- D9;
- the reviewer's sign-off.

PL.3 starts only after the sign-off.

### PL.2 Coexistence seam (orchestrator; T0 for uwot)

All of it lands before the clean room is cut.
- **Build option.** `option(LIBACTIONET_WITH_UWOT "Build the uwot-based layout (GPL-3; removed in PL Stage 3)" ON)`.
  - When OFF, a `list(FILTER SOURCES_VISUALIZATION EXCLUDE ...)` drops `uwot_actionet.cpp`,
    `find_ab.cpp` and `layout_network.cpp`. This follows the HDF5 filter at `CMakeLists.txt:93-100`.
  - When OFF, `target_compile_definitions(actionet PUBLIC LIBACTIONET_NO_UWOT)`, the pattern of
    `LIBACTIONET_NO_HDF5`. **(Built 2026-12-31)** The plan had a definition when ON; a definition when
    OFF means that a build that doesn't use this CMake file keeps uwot.
  - `libactionet.hpp:43` includes `layout_network.hpp` only without `LIBACTIONET_NO_UWOT`.
- **Binding split (a move, T0).**
  - The `layout_network` binding moves from `wp_visualization.cpp:37-79,94-106` to
    `wp_layout_uwot.cpp` (`init_layout_uwot`). The parent `CMakeLists.txt` adds the file only with
    uwot, and `_core.cpp` calls it under the definition.
  - `build_info()` reports `layout_engines`.
- **Python dispatch** in `layout.py`, as in "Design". The new engine is a stub in `_layout_actionet.py`
  that raises `NotImplementedError` until PL.4. The engine name is resolved and validated on every
  call, as `backed_io_engine()` does in `io/native_h5ad.py:56-62`.
- **Parameter record** `uns[f"{key_added}_params"]`: the one change on the uwot path. It adds a key and
  leaves the coordinates as they are.
- **Pipeline.** Add `layout_engine`. Slice the init before `scale`. A before/after `run_actionet` on
  `small_full` must give bitwise-equal `obsm`; if it doesn't, the slicing applies to the new engine only.
- **Tests and harness.**
  - A `requires_uwot` marker covers `test_layout_network_uwot_options.py`, the layout cases of
    `test_binding_strides.py` and `test_const_inputs.py`, the stderr check of
    `test_network_robustness.py:389`, and the uwot `layout` and `colors` goldens.
  - `ACTIONET_LAYOUT_ENGINE` goes into the harness fingerprint and env record.
  - **(Built 2026-12-31)** `op_layout` takes `engine="uwot"` and pins it, because the `layout` goldens
    and `perf_baseline`'s prepared 2D state are uwot's. The cache therefore needs no engine key. PL.6
    gives the new engine its own step.
- **CI.** Add `feature/**` to the triggers. Add a C++ job and a Python leg with
  `-DLIBACTIONET_WITH_UWOT=OFF`.
- **Docs.** The `engine` and `layout_engine` docstrings. The environment switch is recorded here and in
  the draft decision. It moves to `context/MAINTAINER_NOTES.md` ("Private switches") once that file
  exists on this branch; it is new on `docs-cleanup`.
- **Acceptance.**
  - Full build: all suites pass, and the `layout` and `colors` goldens are unchanged.
  - The OFF build: all suites pass, except the `requires_uwot` skips and the stub.
  - **Result (2026-12-31, macOS).** Full build: every suite passes. The uwot `layout` and `colors`
    items are bitwise equal to their goldens. A before/after `run_actionet` on `small_full` is bitwise
    equal for both layouts and the colors, so the init slicing applies to both engines.
  - OFF build: libactionet's C++ tests pass (24/24), with no uwot source compiled. In Python, the
    `requires_uwot` tests and the `layout` golden are skipped. These tests fail on the stub and must
    pass again after PL.4:
    - `tests/backed/test_backed_parity.py`: `TestAnnotateCellsParity::test_actionet_parity[csr]`,
      `TestAnnotateCellsParity::test_vision_parity[csr]` and `TestImputeFeaturesParity::test_parity[csr]`
      (errors in a fixture that runs `run_actionet`);
    - `tests/backed/test_backed_extension.py`: `test_backed_e2e_layer`, `test_backed_e2e_x`,
      `test_backed_parity_markers_and_imputation` and `test_backed_persistence_after_reopen`;
    - `tests/backed/test_lazy_transform_cache.py`: `test_annotate_cells_lazy_transform_runs_without_error`
      and `test_lazy_transform_cache_reused_across_reduce_correct_and_run_actionet`;
    - `tests/backed/test_run_actionet_persist.py`: `test_backed_run_rewrites_file_once` and
      `test_backed_run_leaves_pending_updates_when_auto_persist_off`;
    - `tests/test_network_robustness.py`: `test_run_actionet_deterministic_network`,
      `test_run_actionet_is_silent_without_verbose` and `test_run_actionet_messages`.

### PL.3 Core (implementer, clean room, from the signed-off spec only)

New files only (see "File ownership"). The engine is built on `core/parallel.hpp` and `core/views.hpp`,
and prints with `stderr_printf`. The pattern is `network/network_measures.cpp`: a view overload plus an
arma convenience overload, with `with_indices`, `cancellation_point` and `parallel_for_safe`.

Validate inputs up front, with `std::invalid_argument`:
- G square, and `init` rows equal to `n`;
- `n_components` at least 1, and `init` columns at least `n_components`;
- finite weights and coordinates;
- positive `spread`, `negative_sample_rate` and `learning_rate`;
- `min_dist` at least 0.

**Tests** (`src/libactionet/tests/test_umap_layout.cpp`, registered as in `tests/CMakeLists.txt:58-60`
with `test_common.hpp`):
- the curve fit matches the PL.1 grid (`rtol=1e-3`) and umap-learn's published value for
  `spread=1, min_dist=0.1`;
- each method's gradient matches a finite difference of its objective;
- over a full schedule, each edge is sampled the expected number of times and gets the expected number
  of negative samples;
- fixed random-number test vectors (the same on every platform), and a uniformity check on the bounded
  draw;
- edge preparation matches a brute-force reference on random graphs, including empty rows, pruned rows,
  f32 and f64 values, and i32 and i64 indices;
- batch output is bitwise equal at 1, 2, 4 and 8 threads;
- a cancellation request stops the run within one epoch, and an exception thrown in the parallel body
  surfaces after the region;
- the edge-offset arithmetic stays correct above 2^32 (test the helper directly).

### PL.4 Surface for the new engine (implementer, clean room)

- **Binding.** `wp_layout_umap.cpp` (always compiled): `held_sparse(G)`, then `held_dense` of `init`
  sliced to `n_components`, then `interruptible(thread_no, ...)`. It writes into the numpy array it
  returns. The pattern is `wp_network.cpp:65-76`.
- **Python.** `_layout_actionet.py` implements the rules in "Design".
- **Pipeline.** D9.
- **Tests:** a new `tests/test_layout_network.py`, parametrized by engine where it applies:
  - the three methods;
  - an invalid method (including `leopold` with the new engine) raises `ValueError`;
  - the uwot-only arguments warn;
  - batch output is identical at 1 and 4 threads;
  - f32 weights, i64 indices, and strided or C-order init all work;
  - Ctrl-C interrupts a long layout (`tests/test_parallel_safety.py`'s `_interrupt_latency`);
  - the inputs are unchanged after the call (`test_const_inputs._call_and_check`);
  - `verbose=False` prints nothing;
  - `tests/backed/test_run_actionet_persist.py` passes with `ACTIONET_LAYOUT_ENGINE=actionet`: backed
    and in-memory runs are equal at one thread.
- **Acceptance.** All suites pass in the clean room's OFF build, where the new engine is the default.

### PL.5 Gate

Merge `feature/umap-layout-impl` into `feature/umap-layout`, and run everything in the full build:
both engines, and the uwot goldens unchanged. The margins are provisional; adjust them after the
first run.
- **Quality:** for each dataset and dimension, the new mean is at least uwot's mean minus
  `max(0.01, 2 x uwot's seed-to-seed standard deviation)`, for neighborhood preservation, label purity
  and trustworthiness.
- **Wall time:** no slower than uwot at 1, 4 and 14 threads, on `scale_subset_25k` and
  `scale_subset_200k`.
- **Memory:** 200k dRSS well below the P0 value of 12.0 GB.
- **Determinism:** batch output bitwise equal across thread counts on every dataset.
- **Independence:** an identifier and token-shingle scan (normalized tokens, 5-grams, Jaccard per file
  pair) of each new file against each scope file. Every shared run of 50 tokens or more is reviewed.
  The result is recorded, as in PI (`PI_lanczos_spec.md` §10.2).
- **Code review:** by a clean reviewer. Its findings go back to the implementer.
- **Linux:** `linux_mkl/PL_LINUX_CHECK.md`, run by the user on the server. It covers GCC and Clang,
  OpenBLAS and MKL, 48 threads, and the atlas's memory.
- **Visual review:** side-by-side 2D and 3D PNGs per dataset. The maintainer signs off on internal use.

### PL.6 Ready for internal testing

- **Engine changes from the gate** ("PL.6 defaults"): a clean-room agent removes the attraction switch,
  the approximate power and batch SGD, with spec revision 4; `run_actionet`'s epochs and argument
  checks, the docstrings and the records are the orchestrator's.
- **Goldens.** New `layout_actionet` and `colors_actionet` steps in the harness:
  - in `STEPS`, `IN_MEMORY_STEPS`, `STEP_FUNCS` and `perf_baseline.STEP_VARIANTS` (`perf_baseline.py:77`
    asserts that the last two agree);
  - the run_actionet recipe with the new engine and its default epochs (200 / 100), in a state of
    their own, so the uwot `colors` step never sees them;
  - a golden for `synthetic_small`. Its layout values are gated (`gate_layout_values`): T0 on the
    golden's machine; `soft:T2` across platforms until the Linux check has measured them (since the check:
    `report`, and `T2` for `colors_actionet`);
  - a check that batch output is equal at 1 and 4 threads (`test_goldens.py`).
- **Records:** a draft entry in both `DECISIONS.md` files, `RESULTS.md`, and the R notes in
  `src/libactionet/TODO.md`.
- **Docs.** The `layout_network` docstring (which the docs cleanup left to PL), and the layout
  parameters of `run_actionet`, follow `context/DOCSTRING_STYLE.md` (the reference is
  `src/actionet/decomposition/kernel.py`). `mkdocs build --strict` checks them
  (`docs/hooks/check_docstrings.py`).
- **Field-test log.** New `PL_FIELD_TESTS.md`. Internal users opt in with
  `ACTIONET_LAYOUT_ENGINE=actionet`. The Perturb-seq pipeline needs no code change: its defaults
  `rng_type=""` and `grain_size=1` don't warn.

## Stage 2: field testing

Runs were to be logged in `PL_FIELD_TESTS.md`, with fixes from a clean agent on `feature/umap-layout-impl`.
**Closed on 2027-01-01:** the maintainer signed off ("Real-world tests of the actionet UMAP engine have been
successful. PL phase may proceed."). No dataset rows were logged, and the engine needed no fix.

## Stage 3: PL.7, removal and licensing

Decided with the user on 2027-01-01, replacing the earlier Stage 3 plan (a deprecation period, an engine
selector that defaults to `"actionet"`, a `layoutNetwork` forwarder and the R adoption in the same stage):

- **Scope:** `actionet-python` and libactionet, on `core-cleanup/pl7-uwot-removal` in both. `actionet-r`
  adopts the change separately (item `r-adoption` of the program plan); `src/libactionet/TODO.md` lists
  what it needs.
- **Removal:** the licensing scope and its glue are deleted by path only (the provenance protocol still
  holds): `include/extern/uwot/`, `include/extern/pcg/`, `_UmapFactory.hpp`, `_uwot_rng.hpp`,
  `_uwot_parallel.hpp`, `uwot_actionet.cpp`, `find_ab.cpp`, `layout_network.cpp` and their headers
  (`uwot_actionet.hpp`, `UwotArgs.hpp`, `OptimizerArgs.hpp`, `find_ab.hpp`, `layout_network.hpp`), the
  unbuilt `_EXCLUDE/extra/visualization_ext.*`, the `uwot` and `pcg` entries of `vendor/vendored.toml`,
  the build option `LIBACTIONET_WITH_UWOT`, `wp_layout_uwot.cpp`, the uwot CI legs, and the uwot tests
  with their `requires_uwot` marker.
- **No selector:** `engine`, `layout_engine`, `ACTIONET_LAYOUT_ENGINE`, `build_info()["layout_engines"]` and
  the `engine` key of the parameter record are removed. `_layout_actionet.py` is folded into
  `layout.py`.
- **No deprecation period:** `approx_pow`, `pcg_rand`, `rng_type`, `grain_size`, `ai` and `aj` are removed;
  passing one raises `TypeError`. `"leopold"` and `"leopold2"` are invalid methods (`ValueError`).
- **No forwarder:** libactionet has no `layoutNetwork`. R calls the arma overload of `layoutUmap`.
- **In-place mode** (`batch=False`, SGD) stays as it is.
- **Defaults:** `run_actionet(layout_epochs=200)` (100 in 3D); D9 applies to every 3D layout from a 2D
  start.
- **Goldens:** the `layout` and `colors` goldens are the former `layout_actionet` and `colors_actionet`
  goldens (T3 for the default path, T0 for the new engine); `colors_fixed`, which does not depend on the
  layout, is kept from the old `colors` golden. The harness runs 200 epochs, and the
  `perf_baseline.py` prerequisite cache is versioned so that no uwot layout is reused.
- **Licensing:** `THIRD_PARTY_NOTICES.md` in both repos (Armadillo with its `NOTICE.txt`, hnswlib, aarand,
  colorspace, fastapprox's formula; the parent adds pybind11). umap-learn is not credited: the
  implementer's record says its source was not used. `pyproject.toml` has a PEP 639 `license = "MIT"`
  and `license-files`, with `scikit-build-core>=0.11.0` (its first release with PEP 639) and without the
  `License ::` classifier, which scikit-build-core rejects beside an SPDX expression.
- The final `DECISIONS.md` entry, "UMAP layout implemented in libactionet", in both repos. Then merge
  into `dev-core-cleanup` in both repos and bump the submodule, each with the user's approval (**done,
  2027-01-02**).

## Audit after completion (2027-01-02)

Findings of a cleanup audit of PL, all fixed on `dev-core-cleanup`. Layouts and colors are unchanged (T0, macOS:
63 arrays of `layout_network` and `run_actionet`, against `478915c`).

- **Checks before expensive steps.** `_core.resolve_umap_layout` exposes `resolveUmapLayout`. `layout_network` calls it
  before the SVD start, and `run_actionet` before step 1, where it also checks `seed` and that the columns of
  `layout_init_key` are finite. Before, only the method, a negative epoch count and the shape were checked there.
- **Sparse starts.** `initial_coords` and `layout_init_key` take sparse coordinates (user, 2027-01-02).
- **Seeds of the SVD start.** A seed outside the solver's C int range is folded into it; it raised `TypeError`.
- **Golden gate.** The `layout` values are a hard T2 on Linux x86-64 (`portable_on` in `tolerances.yaml`), where all
  seven Python legs of CI were already within T2 (run 53267447867), and reported elsewhere. The harness's fingerprint
  leaves out the commit, so exact mode can match on the machine of a capture.
- **Benchmark.** `benchmark_layout_quality.py` writes to `data/layout_quality` by default and refuses the committed
  result directories. Its step-size mode and the attraction switch are gone.
- **Leftovers.** The last pcg include (`_EXCLUDE/extra/stats_misc_ext.*`, libactionet) and test P13 are removed.

---

## Validation

```bash
pip install --no-deps -e . -v
pytest tests -q -m "not benchmark"
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/benchmark_layout_quality.py --datasets small_full,scale_subset_25k --threads 1,4,14 --seeds 0,1,2 \
    --reference tests/benchmark_results/core_cleanup/PL_reference
python tests/core_cleanup/perf_baseline.py --steps layout --datasets scale_25k,scale_200k --threads 1,4,14
```

## Acceptance

**Stage 1:**
- The signed-off spec, the implementer's list of sources, and the independence scan are recorded.
- The PL.5 gate passes, and the maintainer signs off on internal use.
- The uwot path is unchanged: the goldens are T0, and the `uns` params record is the only addition.
- The new engine's batch layouts are bitwise equal across thread counts. It is cancellable, and it has
  no 32-bit edge limits.

**Stage 3:**
- No file from the licensing scope remains in either repo's working tree, and no source file includes
  one.
- Both `THIRD_PARTY_NOTICES.md` files ship, and so does `license-files`.
- `layout_network` and `run_actionet` have one engine. The removed keywords raise `TypeError`, and
  in-place mode works.
- The new engine's outputs are bitwise unchanged by the removal. The `layout`/`colors` goldens are the
  former `*_actionet` goldens, and every suite passes.
- `actionet-r`'s move is a separate follow-up.

## Risks

- **Spec leakage.** The spec author and the implementer are both clean, and the spec reviewer and the
  PL.5 scan check for leakage. The uwot files stay in the tree, so the clean room is a sparse clone,
  and the off-limits rules forbid git history and web copies.
- **Long-lived branch.** It merges `dev-core-cleanup` in regularly. Expect conflicts with the
  `docs-cleanup` work in the docstrings of `pipeline.py` and `layout.py`.
- **Two engines drift apart in parameters.** One parameter surface, with the engine-specific rules in
  one place (`_layout_actionet.py`, folded into `layout.py` in Stage 3, when the risk ended).
- **Changed layouts** reach users only in Stage 3, after field testing and the maintainer's sign-off.

## Results

The numbers are in [RESULTS.md](RESULTS.md), "PL - A second layout engine beside uwot" and "PL Stage 3 - uwot removed, one
layout engine"; the evidence is under
`tests/benchmark_results/core_cleanup/` (`PL_reference/`, `PL_gate/` with its addendum, `PL6_final/`).

### Stage 1 in short (macOS, 2027-01-01)

- **PL.5 gate:** passed (18 of 18 quality rows, no slower than uwot at 1, 4 and 14 threads, 1.8 GB against 11.7 GB at 200k,
  bitwise across thread counts, uwot unchanged); independence scan clean; clean code review's findings fixed; figures signed off
  for internal use.
- **PL.6:** the defaults above ("PL.6 defaults"), spec revision 4, goldens `layout_actionet` and `colors_actionet`, the
  `layout_network` docstring, draft D24 entries, the R notes, [PL_FIELD_TESTS.md](PL_FIELD_TESTS.md). The gate on the final
  engine passes again (smallest slack +0.0090).
- **Merged** into `dev-core-cleanup` in both repos and pushed with `feature/umap-layout` (user, 2027-01-01).
- **Linux check** (2027-01-01, [PL_LINUX_RESULTS.md](linux_mkl/PL_LINUX_RESULTS.md), evidence in
  `tests/benchmark_results/core_cleanup/PL_linux/`): five builds (GCC, Clang, MKL, conda-forge, without uwot) pass with 0
  warnings; both engines bitwise equal at 1-48 threads; 24 of 24 quality rows, the atlas included; 200 atlas epochs are
  enough. The portable tier of the new goldens is set: `layout_actionet` `report`, `colors_actionet` `T2`.
  Decisions (user, 2027-01-01):
  - **Faster power, clean room.** On one thread the new engine takes 1.05-1.23x uwot's time (0.61-0.93x from 16 threads
    on). uwot's approximate power saves 28% with glibc; against uwot with the exact power the new engine takes 0.88x. A
    clean-room agent gives the engine a faster power, with a spec revision. **Done** (libactionet `05ce89c`, spec
    revision 5, "Faster power, clean room" below): 0.81-0.90x uwot at one thread and 0.49-0.72x at 16 and 48, checked
    by the orchestrator in a full build; `layout_actionet` and `colors_actionet` recaptured on Linux. The macOS
    re-check is done (Stage 3 below).
  - **Atlas memory accepted.** The atlas layout takes 17.7 GB (uwot 79.7 GB), above the target of about 13 GB, at the 16
    bytes per edge of 200k; the `k*nn` graph of 1.48M cells has 1.1 billion edges.
  - Open, not decided: the benchmark's atlas input recipe needs more than 188 GB, and `deterministic=True` networks take
    hours at that size.
- **Follow-ups (not blocking):** balance of the pass-B schedule; scratch memory for layouts of other than 2 or 3 dimensions;
  in-place speed (only if field tests use it); a `.gitignore` exception for `tests/benchmark_results/` (results are added
  with `-f`).

### Stage 3 (macOS, 2027-01-01)

- **Removal:** uwot, pcg and the glue deleted by path (not opened), with `layoutNetwork`, `optimize_layout_uwot`, `find_ab`,
  `LIBACTIONET_WITH_UWOT`, the engine selector and the uwot-only arguments (see "Stage 3" above). The new engine's output
  is unchanged: 80 arrays against the baseline on the branch point, 0 differ (T0).
- **macOS re-check of the faster power:** 25k 2D, 100 epochs, one thread, three alternating rounds: the new engine 8.24-8.27 s,
  uwot with `approx_pow` 14.37-14.41 s (0.57x), uwot exact 19.22-19.25 s. `bench_umap_power`: PowerTable 0.68-0.70 ns
  against `std::pow` 2.30-2.32 ns (chained 8.0-8.6 against 16.4-16.6 ns), set up in 2.5 us; against `pow` in double,
  PowerTable 0 ulp and `std::pow(float)` at most 1 ulp.
- **Quality against `PL_reference`:** 12 of 12 rows (`small_full`, `scale_subset_25k`; 1, 4, 14 threads; seeds 0-2), smallest
  slack +0.0092, bitwise across thread counts.
- **Goldens:** `layout_actionet` and `colors_actionet` became `layout` and `colors` (`colors_fixed` kept); macOS against them:
  layout Procrustes 0.081 (2D) and 0.011 (3D), reported; colors pass.
- **Packaging:** `THIRD_PARTY_NOTICES.md` in both repos, PEP 639 `license`/`license-files`; the wheel and sdist carry the 9
  license files and no uwot or pcg file.
- **Suites:** Python 3,257 passed, 6 skipped, 1 xfailed; `tests/core_cleanup` 23 passed, 1 xfailed; ctest 25 of 25;
  `vendor.py check` and `mkdocs build --strict` pass.
- **Merged** (user, 2027-01-02): fast-forward of `dev-core-cleanup` in libactionet (`59998ec..7853407`) and the parent
  (`2e77f24..c860920`, with the submodule at `7853407`), both pushed with `core-cleanup/pl7-uwot-removal`. CI on
  `dev-core-cleanup` passed, 11 of 11 jobs (Python 3.12 and 3.14, the three backed-I/O engines, the oldest anndata,
  pip h5py, the C++ tests with and without HDF5, the vendored-code check). The PL worktrees and the clean-room
  clone are removed.

### PL.3/PL.4 implementer: sources consulted

The implementer (clean room, `feature/umap-layout-impl`, 2026-12-31) worked from the signed-off spec
(revision 2) and ACTIONet's own files. No licensing-scope file, glue file or git history of them was
opened, searched or listed; every search named allowed files only.

- **Web:** none. No uwot, umappp, umap-learn or LargeVis source, paper or page was fetched. The
  constants, formulas and test vectors come from the spec, which cites them. umap-learn's source was not
  used, so Stage 3 owes it no credit for this code.
- **Spec and plans:** `plans/core_cleanup/PL_umap_layout_spec.md` (all of it);
  `plans/core_cleanup/PL_umap_layout.md` (all of it). The technical review was not read.
- **Project rules:** `AGENTS.md`; `context/AGENT_PLAYBOOK.md`; `context/PROJECT_CONTEXT.md`;
  `context/DECISIONS.md` (the headings, and "Graph weights are float32", "Network determinism",
  "Portable build defaults", "Thread count follows the OpenMP runtime", the four subsections of
  "Parallel execution and the Python/C++ boundary", "Parameter records in `uns`", "Backward
  compatibility", "Agent behavior"). `DOCSTRING_STYLE.md`, `DATA_CONTRACTS.md` and `MAINTAINER_NOTES.md`
  are not on this branch.
- **libactionet:** `include/core/{execution_policy, parallel, threads, checks, views, views_arma}.hpp`;
  `src/network/network_measures.cpp`; `include/kernels/sparse_kernels.hpp` (lines 1-120);
  `src/kernels/sparse_kernels.cpp` (lines 600-740 and 850-910: `dispatch`, `overlaps`,
  `check_indptr_ends`, `check_sparse_input`, `fill_other_format`, `other_format`);
  `include/libactionet.hpp`; `include/libactionet_config.hpp` (lines 1-120);
  `include/visualization/color_map.hpp` and `src/visualization/color_map.cpp` (lines 1-40, for the file
  style); `include/utils_internal/utils_decomp.hpp` (lines 1-30, 85-110) and
  `src/utils_internal/utils_decomp.cpp` (`fill_standard_normal`, `randNorm`); `CMakeLists.txt` (a grep
  for the options, the source globs and the compile flags); `tests/CMakeLists.txt`;
  `tests/test_common.hpp`; `tests/test_views.cpp` (its `throws_invalid_argument` helper and `main`);
  `tests/test_decomp_utils.cpp` (its includes).
- **actionet-python:** `src/actionet/bindings/{wp_utils.h, wp_network.cpp, _core.cpp}`;
  `src/actionet/bindings/wp_visualization.cpp` as it is now (after `b842715`; no history);
  `src/actionet/bindings/wp_build_info.cpp` (lines 470-500); `src/actionet/bindings/wp_utils.cpp`
  (`dense_view_of`, `as_float64`, `as_array_2d`, `hold_materialized`, `held_dense_any`, `held_dense`,
  `held_dense_f`, the start of `held_sparse`); the parent `CMakeLists.txt` (lines 108-132 and a grep);
  `src/actionet/visualization/{layout.py, _layout_actionet.py, __init__.py}`; `src/actionet/pipeline.py`
  (the imports, the signature and docstring of `run_actionet`, steps 1-6); `src/actionet/tools/scale.py`;
  `tests/conftest.py`; parts of `tests/test_parallel_safety.py` (`_interrupt_latency`, its constants,
  `_big_graph`), `tests/test_const_inputs.py` (lines 1-121), `tests/test_network_robustness.py` (`_adata`,
  `pipeline_input`, the two silence tests) and `tests/backed/test_run_actionet_persist.py` (lines 1-80);
  `pyproject.toml` (a grep for the markers); `tests/benchmark_layout_quality.py` (`--help`, `_run_main`);
  `tests/benchmark_results/core_cleanup/PL_reference/summary.md` (uwot's black-box numbers);
  `tests/core_cleanup/tolerances.yaml` (a grep for `layout`).
- **Not read:** `tests/test_layout_network_uwot_options.py`, and every file that the clean room's sparse
  patterns leave out.
- **After the clean code review** (fixes on top of `b2ed8db`): the review's report and probes in the
  scratch folder (`REVIEW.md`, `build_env.sh`, `mutate.sh`, the diff of `probe_u16.cpp` and
  `probe_u16_loop.cpp`, and the diffs of the mutant copies of the engine against it); spec revision 3 (`ce7c686`, read with `git show` without checking it out); and the benchmark's
  input cache (small_full), read as data by the bitwise-identity check.
- **PL.6, the three gate decisions (2027-01-01;** attraction factor 2, `approx_pow` without effect, batch
  SGD removed; spec revision 4). Nothing outside the clean room was read except the data file below;
  every search named allowed files only.
  - **Web:** none.
  - **Brief:** the maintainer's decisions and their evidence, as given to the implementer.
  - **Project rules:** `AGENTS.md`; `context/{AGENT_PLAYBOOK, PROJECT_CONTEXT, AGENT_BOOTSTRAP,
    DOCSTRING_STYLE, MAINTAINER_NOTES}.md`; `context/DECISIONS.md` (the headings, lines 1-90, "Node
    colors use an oriented SVD", the first three subsections of "Parallel execution and the Python/C++
    boundary", "Documentation", and "Change management" to the end; a grep for layout, uwot, UMAP and
    messages). `DATA_CONTRACTS.md` is not on this branch.
  - **Spec and plan:** `PL_umap_layout_spec.md` revision 3 (all of it except §10-§11, with greps);
    this plan (lines 1-60 and 469-684).
  - **Gate results** (`tests/benchmark_results/core_cleanup/PL_gate/`, uwot as black-box numbers only):
    `README.md`, `addendum/README.md`, the headings of `summary.md` and its "Interleaved timing
    (`timing_approx_pow`)", "Variants" and "Step sizes per epoch" sections, and the folder lists of
    `variants/` and `addendum/`.
  - **libactionet:** `include/visualization/umap_layout.hpp`, `src/visualization/{umap_layout.cpp,
    _umap_engine.hpp, _umap_gradients.hpp, _umap_optimizers.hpp}`; `tests/test_umap_layout.cpp` (lines
    1-630, 900-1000, 1105-1475, 1590-1900 and 2030-2062, with greps); a grep of `tests/CMakeLists.txt`;
    `.gitignore` (by `git check-ignore`).
  - **actionet-python:** `src/actionet/bindings/wp_layout_umap.cpp`;
    `src/actionet/visualization/_layout_actionet.py`; `layout.py` (lines 100-360, and a grep);
    `pipeline.py` (lines 25-70 and 318-375, and a grep); `src/actionet/_warnings.py`; greps of
    `decomposition/svd.py` (whether `run_svd` writes into `adata`) and `decomposition/kernel.py`
    (`reduce_kernel`'s signature); `tests/test_layout_network.py`; `tests/test_warning_locations.py`
    (lines 1-80); greps of `tests/benchmark_layout_quality.py` (the switch and the step modes) and
    `pyproject.toml` (`[tool.scikit-build]`).
  - **Data:** `data/test_adata.h5ad`, a link into the main checkout's data folder, read only as the
    input of the bitwise check's pipeline graph.
  - **git:** `status`, `log --oneline` and `sparse-checkout list` in both repositories; `fetch` and the
    merge of `origin/feature/umap-layout` (`3d297e2`) in the parent, with the names of the files it
    changes (the off-limits paths excluded by pathspec) and its diff of `layout.py` and this plan. No
    history of any off-limits path.
  - **Follow-up** (the same day, after the orchestrator's PL.6 work): the merges of
    `feature/umap-layout` in libactionet (`30d937d`) and the parent (`58eb2f6`), with the names of the
    files they change (off-limits paths excluded by pathspec); `layout.py` (a grep, and lines 262-270,
    the call of `check_arguments`); `tests/test_layout_network.py`.

### PL.3/PL.4 implementer: deviations from spec revision 2

- **V4 on degenerate shapes** (`check_out` in `umap_layout.cpp`). An empty `out` (n·d = 0) is accepted
  whatever its strides and data pointer, and the stride of a length-1 axis is ignored, in the
  distinct-element test and in the extent. Revision 2's literal rule rejected the 0 x d F-order view
  (cs = 0) that n = 0 produces, and valid n x 1 or 1 x d views whose length-1 axis has an arbitrary
  stride. Spec revision 3 adopts this rule. Tests: U13(4) (accepted shapes) and U10 (an n x 1 view with
  rs = 0 and a 1 x d view with cs = 0 are still rejected).
- **One extra private header**, `src/visualization/_umap_engine.hpp`. It declares the internal stages the
  C++ tests call (edge preparation, the schedule step, `batch_gradient`, passes A and B, `inplace_epoch`,
  the offset helper); §1.4's file list has no place for them.

### PL.6 implementer: the three gate decisions (2027-01-01)

Spec revision 4 (`PL_umap_layout_spec.md`, revision history) records the decisions and their evidence.
- **Changes.** libactionet: `UmapOptimizer`, `UmapLayoutParams::optimizer` and `approx_pow`, the batch
  SGD pass and step, and the `exp2f`/`log2f` power are removed; `batch_attraction_scale` stays with its
  default 2. Binding: no `approx_pow`, `opt_method` or `batch_attraction_scale`. `_layout_actionet.py`:
  no `ACTIONET_LAYOUT_ATTRACTION_SCALE`; `opt_method` is checked before the layout runs (`"sgd"` with
  `batch=True` raises `ValueError`); `approx_pow` is ignored without a warning; the record gains
  `resolved_opt_method` and loses `resolved_batch_attraction_scale`; `check_arguments` warns through
  `actionet._warnings.warn`.
- **Bitwise check** (scratch script; build without uwot, macOS arm64). Before the change, at the clean
  build of parent `f34a1b5` and libactionet `444e061`, 108 layouts were saved through `layout_network`:
  - three graphs: U14's ring of clusters (n = 1000, random init), the Python tests' random graph
    (n = 300), and the network `run_actionet` builds on `data/test_adata.h5ad` (6790 cells, 1.2 million
    stored entries, footprint init);
  - every method, 2D and 3D, seeds 0 and 7, `approx_pow=False`: batch Adam at 1 and 4 threads, and the
    in-place mode at 1 thread.

  After the change, the same 108 calls with `approx_pow=False` and with `approx_pow=True` (216 runs) give
  arrays bitwise equal to the saved ones, and their records have `resolved_opt_method` ("adam" or "sgd")
  and no attraction key. Batch output is bitwise equal at 1 and 4 threads in all 36 pairs. With the
  default `approx_pow=True`, `umap` layouts differ from the gate's, which used the approximate power.
- **Tests.** `ctest` in the build without uwot: 25 of 25 (`test_umap_layout`: 52 checks). The engine
  files and their test compile without a diagnostic under `-Wall -Wextra -Wpedantic` (the one warning is
  in Armadillo's `config.hpp`). `pytest tests -q -m "not benchmark"` in the clean room, after the merge
  of `feature/umap-layout` (`3d297e2`, the default layout key `f"{method}_{n_components}d_{network_key}"`):
  3230 passed, 32 skipped, none failed.
- **Follow-up** (after the merges of `feature/umap-layout`: libactionet `30d937d`, parent `58eb2f6`).
  `check_arguments` takes `opt_method="adam"` and `batch=True` as keyword arguments and checks them with
  `compute_layout`'s helper, so that the errors come before the SVD initialization once `layout.py`
  passes them; until then the test of that order (P15) is a strict `xfail`, which a simulated `layout.py`
  change turns into a pass. `approx_pow` is a uwot-only key in the tests, as `layout.py` now records it.
  `ctest`: 25 of 25. `pytest tests -q -m "not benchmark"`: 3246 passed, 35 skipped, 3 xfailed, none
  failed.

### Faster power, clean room (2027-01-01)

Spec revision 5 (`PL_umap_layout_spec.md`, §5.5 and the revision history) records the decision, the method and its
error bound. The implementer worked in the clean room (`feature/umap-layout-impl`) on the Linux server of the check (Xeon
8581C, portable GCC 13 build, OpenBLAS, without uwot). Evidence: `/data/actionet_pl_check/scratch/cleanroom/` (`timing/`,
`t_mt/`, `q/`, `exp/`, `methods/`, `power_check_default.txt`; not committed).
- **Change.** libactionet `05ce89c`: `PowerTable` (`src/visualization/_umap_gradients.hpp`) computes $Q = s^{b-1}$ from
  two tables set up once per call, $2^{(E-127)e}$ per exponent field and, per cell of the top 8 mantissa bits, a cubic
  in the other 15 bits; in double, rounded to float once; zero, subnormal, infinite, NaN and negative $s$ keep
  `std::pow`. `TermConstants::b_minus_1` becomes `power`, one table per call shared read-only by the threads (10 KB).
  New: U2(5), `tests/umap_power_check.py` (the bound), `tests/bench_umap_power.cpp` (a benchmark target, not a test).
  Parent: the spec, this section, and one line of `_layout_actionet.py`'s module documentation. One code path:
  `approx_pow` still has no effect, and no Python behavior changes.
- **Why the power.** On one pinned core, the 25k probe takes 40.2 s with `umap` and 17.7 s with `tumap`, which computes
  the same terms without a power: 2.0 billion powers cost about 11 ns each in the engine, while glibc's `powf` takes
  5.5 ns alone (20 ns when each call waits for the previous one).
- **Candidates**, in the engine (a C++ harness calling `layoutUmap` on the 25k graph, 2D, 100 epochs; one run each, side
  by side on separate cores; the variants came from a temporary switch in `_umap_gradients.hpp`, restored before the
  change):

  | Power | Seconds |
  |---|---|
  | `std::pow` in float (before) | 40.1 |
  | `exp2f((b - 1) * log2f(s))` | 41.2 |
  | Polynomials of $\log_2$ (in $z = (m-1)/(m+1)$, degree 3 in $z^2$) and $2^f$ (degree 6), Remez fits, error $\le 3 \cdot 10^{-10}$, in double | 49.0 |
  | Tables, $2^{(E-127)e} \cdot c_i^e \cdot$ series in $r$ (Horner or Estrin) | 30.4 |
  | Tables with the cubic folded per cell (chosen) | 29.3-29.5 |
  | The same without the fallback branch | 28.9 |
  | The same with a quadratic (misses the bound at given $b = 16$) | 28.1 |
  | No power ($Q = s$, wrong; the floor) | 18.4 |

  In the engine, a power costs by the instructions and the latency it adds to each term; the polynomials have both.
  The tables remove most of both because $e$ is fixed for a call. Microbenchmark (`bench_umap_power`, one core):
  1.95 ns per power against 5.6 ns for `std::pow`, 14.1 against 20.2 ns chained.
- **Error** (`umap_power_check.py`, default run: every mantissa of $[1, 2)$ and $2^{21}$ random floats of the normal
  range and of $[2^{-40}, 2^{40}]$, 17 exponents per range, against long double, with and without fused multiply-add):
  at most $5.96 \cdot 10^{-8}$ ($2^{-24} \times 1.0000$) relative for fitted $b$ ($e \in [-0.21, 2.89]$), at most
  $7.8 \cdot 10^{-8}$ ($2^{-24} \times 1.31$) for given $b \in [10^{-3}, 16]$, never more than 1 ulp from the correctly
  rounded float. The truncation of the series contributes $1.1 \cdot 10^{-12}$ and $2.0 \cdot 10^{-8}$. On the
  benchmark's 65,536 values the tables are correctly rounded everywhere and glibc's `powf` is off by 1 ulp on 52.
- **Speed, one thread** (the Linux check's probe: 25k, 2D, 100 epochs, seed 0, the `layout_network` call, `taskset -c 2`,
  before and after alternating, load below 1):

  | Build | Runs (s) | Median |
  |---|---|---|
  | Before (parent `7b16909`, libactionet `d05e2d4`) | 39.62, 40.24, 40.13 | 40.13 |
  | After | 29.34, 28.76, 29.37 | **29.34** (0.73x; uwot with its approximate power: 32.8) |

- **Speed, 16 and 48 threads** (`benchmark_layout_quality.py --timing`, arms before and after, 3 repeats, seed 0, the
  run_actionet recipe; median seconds, after / before):

  | Dataset | Threads | 2D | 3D |
  |---|---|---|---|
  | 25k | 16 | 2.76 / 2.10 = 0.76 | 1.61 / 1.19 = 0.74 |
  | 25k | 48 | 1.77 / 1.35 = 0.76 | 0.99 / 0.79 = 0.80 |
  | 200k | 16 | 53.46 / 39.62 = 0.74 | 34.77 / 26.63 = 0.77 |
  | 200k | 48 | 30.23 / 22.88 = 0.76 | 19.82 / 15.36 = 0.77 |

  The quality runs below (not interleaved) took 30.2 and 17.1 s at one thread on 25k (2D, 3D; the check: 39.0 and 22.8,
  uwot 32.0 and 19.0), 604.5 and 423.2 s on 200k (859.5 and 545.4; uwot 688.6 and 514.7), and 7.6 and 156.0 s for the
  2D layouts at 4 threads (uwot 9.2 and 186.4).
- **Quality** (the brief's command: `small_full`, `scale_subset_25k`, `scale_subset_200k`, threads 1, 4, 16, 48, seeds
  0-2, 36 runs; pooled over threads and seeds; uwot and "before" from `PL_linux/quality/summary.json`):

  | Dataset | Dims | Metric | uwot | Before | After | Change | Slack |
  |---|---|---|---|---|---|---|---|
  | small_full | 2D | neighborhood pres. | 0.2528 ± 0.0002 | 0.2529 | 0.2531 | +0.0001 | +0.0103 |
  | small_full | 2D | label purity | 0.9958 ± 0.0001 | 0.9958 | 0.9958 | -0.0000 | +0.0099 |
  | small_full | 2D | trustworthiness | 0.9639 ± 0.0002 | 0.9638 | 0.9638 | -0.0000 | +0.0099 |
  | small_full | 3D | neighborhood pres. | 0.3639 ± 0.0003 | 0.3663 | 0.3653 | -0.0010 | +0.0114 |
  | small_full | 3D | label purity | 0.9961 ± 0.0002 | 0.9961 | 0.9960 | -0.0001 | +0.0099 |
  | small_full | 3D | trustworthiness | 0.9789 ± 0.0001 | 0.9790 | 0.9789 | -0.0000 | +0.0101 |
  | 25k | 2D | neighborhood pres. | 0.1484 ± 0.0008 | 0.1484 | 0.1484 | -0.0000 | +0.0100 |
  | 25k | 2D | label purity | 0.9939 ± 0.0002 | 0.9943 | 0.9943 | +0.0000 | +0.0104 |
  | 25k | 2D | trustworthiness | 0.9741 ± 0.0001 | 0.9743 | 0.9743 | -0.0000 | +0.0101 |
  | 25k | 3D | neighborhood pres. | 0.2373 ± 0.0006 | 0.2385 | 0.2388 | +0.0003 | +0.0115 |
  | 25k | 3D | label purity | 0.9972 ± 0.0001 | 0.9972 | 0.9972 | -0.0000 | +0.0100 |
  | 25k | 3D | trustworthiness | 0.9845 ± 0.0000 | 0.9846 | 0.9846 | +0.0000 | +0.0100 |
  | 200k | 2D | neighborhood pres. | 0.0418 ± 0.0002 | 0.0422 | 0.0423 | +0.0000 | +0.0105 |
  | 200k | 2D | label purity | 0.9600 ± 0.0002 | 0.9605 | 0.9605 | +0.0000 | +0.0106 |
  | 200k | 2D | trustworthiness | 0.9483 ± 0.0001 | 0.9486 | 0.9486 | -0.0000 | +0.0103 |
  | 200k | 3D | neighborhood pres. | 0.1084 ± 0.0004 | 0.1092 | 0.1091 | -0.0001 | +0.0107 |
  | 200k | 3D | label purity | 0.9982 ± 0.0001 | 0.9981 | 0.9981 | -0.0000 | +0.0099 |
  | 200k | 3D | trustworthiness | 0.9843 ± 0.0000 | 0.9843 | 0.9843 | -0.0000 | +0.0100 |

  18 of 18 rows pass the PL.5 margin (0.01 in every row); the smallest slack is +0.0099, as before the change. Every
  change is within ±0.0003 except small_full 3D neighborhood preservation, -0.0010: one seed (0.3639; seeds 0 and 1
  give 0.3658 and 0.3663), about the row's seed standard deviation (0.0011), and still above uwot. Batch output is
  bitwise equal across 1, 4, 16 and 48 threads in all 18 (dataset, seed, dimension) groups.
- **Other checks.** `tumap` and `largevis` layouts are bitwise unchanged, in batch mode and in place (small_full, one
  thread); `umap` in place keeps its label purity (0.9957 before, 0.9959 after). The probe's repeats give the same
  bytes, and the Python path gives the C++ harness's bytes.
- **Tests.** `ctest` in the build without uwot: 25 of 25 (`test_umap_layout`: 53 checks, U2(5) new; a mutant without
  the cubic term fails it at $b = 16$). `pytest tests -q -m "not benchmark"`: 3257 passed, 25 skipped, 1 deselected,
  1 xfailed, none failed. With `-Wall -Wextra -Wpedantic`, GCC 13 and Clang 18 give no diagnostic for `umap_layout.cpp`,
  `umap_curve_fit.cpp`, `test_umap_layout.cpp` and `bench_umap_power.cpp`; the binding's two GCC warnings are in
  `wp_utils.h` (unchanged) and come from compiling it without the build's `-fvisibility=hidden`.
- **arm64 and Apple clang** (not testable here). The power uses standard C++17 only: `std::memcpy` of the float's bits,
  integer shifts and masks, double arithmetic, `std::exp2` and `std::pow` in double for the tables, and no
  over-aligned type (`std::make_shared` of an over-aligned type needs aligned `operator new`, which old macOS
  deployment targets lack). Apple clang contracts the cubic into three fused multiply-adds (checked in the arm64
  assembly that this machine's Clang 18 emits for `--target=arm64-apple-macos11`); the bound holds with and without
  contraction (the check replays both). The double value moves by about $10^{-16}$ relative, and the tables may differ
  in the last bit of a double between libms; either changes $Q$ only for values that close to a float rounding
  boundary. So $Q$ is in practice the same on both platforms, where the float `powf` of Apple and glibc differed.
  Determinism across threads does not depend on it. Whether the tables are faster than Apple's `powf`, which was as fast
  as `exp2f`/`log2f` there, needs the macOS re-check.
- **Deviation from the brief.** The polynomial candidate was fitted (Remez, scratch `rejected/umap_power_fit.py`,
  `explore_degrees.py`, `debug_remez.py`, `coeffs.py`) and rejected at 49.0 s; the chosen method has no fitted
  coefficients, so the core clone keeps the check of its bound (`tests/umap_power_check.py`) instead of a fit script.
- **Left to the orchestrator.** The goldens of `layout_actionet` (and `colors_actionet`, computed from it) change for
  `umap`. Text that calls the power exact or `std::pow`: `context/DECISIONS.md` (D24, "`approx_pow` is ignored: the
  exact power is as fast"), this plan's "PL.6 defaults" (the `approx_pow` bullet), `PL_FIELD_TESTS.md` ("the power is
  computed exactly, as fast"), `layout.py`'s `approx_pow` docstring ("always computes it exactly, as fast"), and
  `RESULTS.md`. A macOS re-check: `bench_umap_power` and the one-thread probe against the float `std::pow`.
- **Sources consulted.** Web: none. Nothing outside the two clean-room clones was read except the data below; every
  search named allowed files only.
  - **Brief:** the user's decision and the Linux check's black-box timings.
  - **Project rules:** `AGENTS.md`; `context/{AGENT_PLAYBOOK, PROJECT_CONTEXT, MAINTAINER_NOTES}.md`;
    `context/DECISIONS.md` (the headings; lines 1509-1558, "A second layout engine beside uwot"; lines 1910-2150,
    "Third-party code is changed only through patch files" to the start of "Const input contracts of core entry
    points", which covers "Portable build defaults", "Thread count follows the OpenMP runtime" and the first three
    subsections of "Parallel execution and the Python/C++ boundary"; lines 2427-2433, "Agent behavior").
    `DOCSTRING_STYLE.md` was not needed (no public docstring changed).
  - **Plans:** this plan and `PL_umap_layout_spec.md` (all of both); `linux_mkl/PL_LINUX_RESULTS.md`;
    `git log --oneline` of the spec (revision 4's commits); greps for the power and `approx_pow` over the clean room,
    with the matching lines of `src/libactionet/TODO.md`, `RESULTS.md`, `X_decisions_docs_r_coordination.md`,
    `PL_FIELD_TESTS.md`, `context/DECISIONS.md` and `context/MAINTAINER_NOTES.md`.
  - **Check results** (`tests/benchmark_results/core_cleanup/PL_linux/`, uwot as black-box numbers only):
    `quality/summary.md` and `quality/summary.json` (its `pooled`, `gate` and `determinism` entries), `speed_probe.txt`,
    `scripts/speed_probe.py`, a grep of `README.md`.
  - **libactionet:** `include/visualization/umap_layout.hpp`; `src/visualization/{umap_layout.cpp, _umap_engine.hpp,
    _umap_gradients.hpp, _umap_optimizers.hpp, _umap_rng.hpp, umap_curve_fit.hpp, umap_curve_fit.cpp}`;
    `tests/test_umap_layout.cpp` (lines 1-420, and a grep); `tests/CMakeLists.txt`; `tests/test_common.hpp` (`report`,
    by grep); `include/core/views.hpp` (lines 95-124, and a grep); `context/DECISIONS.md` (lines 695-710, and a grep);
    `git sparse-checkout list`; `compile_commands.json` of `build-nouwot` and of the Python build (compile flags).
  - **actionet-python:** `src/actionet/bindings/wp_layout_umap.cpp`; `src/actionet/visualization/_layout_actionet.py`;
    `layout.py` (lines 100-139, and a grep); `tests/test_layout_network.py` (lines 595-638, and a grep);
    `tests/benchmark_layout_quality.py` (`--help`; lines 370-435 and 1425-1505; greps); `cleanroom_env.sh`; the
    editable install's `_editable_skbc_actionet.pth` and `_editable_skbc_actionet.py` (lines 700-775), to load the
    "before" build with `PYTHONPATH` and a `sitecustomize.py` in scratch.
  - **Data:** `/data/actionet_pl_check/work/pl_cache/{small_full, scale_subset_25k, scale_subset_200k}/` (copied to
    scratch, read from the copies); the benchmark reads the size of `/data/actionet_benchmark/*.h5ad` to validate its
    cache; `pytest` reads `data/test_adata.h5ad`, a link to `/data/adatas/test_adata.h5ad`.
  - **git:** `status`, `log --oneline`, `diff` of the own changes, `show --stat` of the own commit, and the commits.
