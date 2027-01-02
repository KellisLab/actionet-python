# X - Cross-cutting: decisions, docs and R coordination

**Repos:** both. `context/` and `docs/` are in the parent; `src/libactionet/context/`,
`src/libactionet/docs/` and `src/libactionet/TODO.md` are in the submodule.
**Depends on:** each phase. This file is a ledger and checklist, worked alongside the phases, not a
phase of its own.
**Suggested topic branch:** none. Each phase's PR carries its own doc and decision edits. Only the
standalone hygiene items in X.4 get their own small PR (`core-cleanup/x-docs-hygiene`).

## Goal

Keep the program's decision record, user docs and R-front-end obligations consistent while the phases
land independently:

- every output change gets the right record;
- every pending decision is visible before anyone implements it;
- every R-facing shim is logged.

---

## X.1 Decision ledger

### X.1.1 Approved T3 items (README list, approved 2026-11-30)

Each item needs a `DECISIONS.md` entry, regenerated references and a changelog note **in the same PR**
as the change.

| # | Item | Phase | `DECISIONS.md` section | Evidence required in the entry |
|---|---|---|---|---|
| 1 | Portable Halko sketch RNG (`mt19937_64` + `aarand`, host-generated; seeds 0 and 1 now differ) | P4.1 | "Public SVD surface" | Cross-platform golden equality; first-values test |
| 2 | Fused backed Halko and kernel terms (14 to 7 passes) | P8.10 (driver P4.5) | "Backed operator path: Halko as default" (replaces the "`2*(iters+1)` passes" wording) | Sigma and subspace parity across tiers; downstream ACTION decisions; wall time |
| 3 | Tolerance-level kernel changes (parallel sparse products, diffusion SpMM, JSD precompute, block QR) | P3.4 (T0 target; T2 only in the recorded cases), P4.3, P6.3, P6.5, P7.1, P8.9 | No separate entry; each phase's Results records the T2 deltas | Max abs/rel deltas against goldens |
| 4 | Exact zero-preserving `log1p` in lazy transforms | P8.1 | New: "Lazy transform numerics" | Lazy equals persisted; dense zeros exact; cost |
| 5 | Lazy non-X backed elements | P9.3 | New: "Lazy non-X backed open" | Spike findings; opt-in surface. **Left out (user, 2026-12-31):** decision 4 of `P9_IMPLEMENTATION_PLAN.md` |
| 6 | float32 `obsp` graph weights | P6.7 | New: "Graph weight storage dtype" | Downstream T0 from the same graph; size savings |
| 7 | `max_batch_frac` semantics | P1.12 | "Batch correction" (the confounding-threshold bullet) | 2/3-batch cases; the three-regime check, or "provisional" |
| 8 | Smoothing and PCA imputation of corrected reductions undo only the kernel columns | P7.6 | New: "Corrected-reduction smoothing semantics" | Removed directions absent from the smoothed loadings |
| 9 | Sign orientation after `perturbedSVD` | P4.4 | "Public SVD surface" | Sign stability across BLAS and thread counts; ACTION T1 |
| 10 | New UMAP layout (`layout` and `colors` outputs); approved in principle 2026-12-10, final sign-off at the PL.5 gate | PL.5, PL.6 | New: "UMAP layout implemented in libactionet" | PL.5 quality metrics against uwot's seed-to-seed spread; wall time and RSS; bitwise equality across thread counts; independence scan; maintainer sign-off |

Item 11 (approved 2026-12-24): direct solves for the kernel reduction and every correction, P4.9.
Sections "Batch correction" and "Public SVD surface". Evidence: sigma against an exact reference,
removed directions absent from the loadings, batch R², products and passes, wall time at 25k and 200k.

Item 12 (approved 2026-12-25, D6): Halko oversampling 10, P4.5. Section "SVD algorithm strategy". Evidence: worst
sigma error against IRLB over three seeds, wall time in memory and backed.

Item 13 (approved 2026-12-25, user): ACTION `k_max` clamped to the reduction dimension, P5.1. Section "ACTION
numerical decision stability". Evidence: SPA picks past d come from residuals around 1e-16; output is bitwise
unchanged for `k_max <= d`.

Item 14 (approved 2026-12-27, D1): missing batch labels raise in plain correction too, P7.4. Section "Batch correction".
Evidence: changes only runs with missing labels.

Item 15 (approved 2026-12-27, D20): reproducible correction columns, P7.2. Section "Batch correction". Evidence: `B A'`,
sigma, `S_r` and `U` unchanged to rounding; the columns agree between dense and sparse input.

Item 16 (approved 2026-12-27, D21): dominance threshold relative to each batch's share, P7.8. Section "Batch correction".
Evidence: false warnings 47% -> 3%, batch-driven clusters still flagged in 98.5% of runs.

Item 17 (approved 2026-12-27, D22): last digits of every IRLB result on sparse and backed input, T1. Section "SVD algorithm
strategy". Evidence: T1 in three Linux builds; bitwise equal across thread counts. Superseded by item 18.

Item 18 (2026-12-28, PI): clean-room Thick-Restart Block Lanczos SVD replacing GPL-3 IRLB (`ALG_IRLB -> ALG_LANCZOS`,
`svdIRLB -> svdLanczos`, `"irlb" -> "lanczos"`), shared `CpuOperatorBackend`, block-only `MatrixOperator`, deletion of
`SparseMatrixOperator::cache_transpose()` / `mirror_`, consolidation of 9 pybind SVD/kernel bindings into 3, and removal of
`orthogonalization.cpp`'s `k_solve = k + 2`. Section "SVD algorithm strategy". Evidence: independence audit in
`PI_lanczos_spec.md` §10.2, ARPACK accuracy and wall-time/RSS benchmarks in `docs/svd_algorithm_benchmark.md` and `RESULTS.md`.

Items 2 and 4 landed in P8 (2026-12-29): the fused pass is the default for CSR files with cells >= genes; CSC and dense files stay
unfused (user, 2026-12-29). The entries are in `DECISIONS.md`, "Backed compute operators".

Item 19 (approved 2026-12-28, user): ACTION `k_max` lowered to the numerical rank, P5 "Rank tolerance". Section "ACTION numerical
decision stability". Evidence: noise past the rank at most 1.6e-15 against a tolerance of 1e-12; T0 on full-rank input.

Item 21 (approved 2026-12-31, D17): node colors from an oriented SVD, taken out of PL.6. Section "Visualization". Evidence: colors
unchanged under reflections, rotations and reorderings of the coordinates; every other golden step bitwise unchanged.

### X.1.2 `DECISIONS.md` updates that are not output changes

| Item | Phase | Section |
|---|---|---|
| OpenMP and Armadillo configuration propagate to consumers; fixed `ARMA_OPENMP_THREADS`; `-march=native` is opt-in; MKL layer at init | P2 | New "Build / platform" (or extend "OpenMP as hard requirement") |
| HDF5 version floor | P2.8 | "Build / platform" |
| Execution policy, exception capture, cancellation contract, boundary/view/GIL rules | P3 | New: "Execution policy and parallel safety" |
| IRLB diagnostics and non-convergence warning; unified Halko driver (`fused_power` exists, off by default) | P4.2, P4.5 | "Public SVD surface" |
| Refreshed in-memory SVD benchmark numbers | P4.6 | "Sparse in-memory: IRLB" (evidence list) |
| ACTION workspace reuse landed (T0) | P5.5, P5.6 | "BLAS policy for ACTION", Deferred list |
| NaN-safe backbone; L1 prenormalization in C++ with a fixed summation order (T1; T0 waived by the user 2026-12-25; T3 if a discrete decision changes). The `k_max` clamp is item 13 above | P5.3, P5.4 | "ACTION numerical decision stability" |
| `uns["action_params"]` belongs to `run_action`; reduction and correction parameters move to `uns[f"{key}_reduction_params"]`, with a fallback for old files and a migration in `run_action` (user, 2026-12-25) | P5.0, P5.8 | New: "Parameter records in `uns`" |
| Optional deterministic network build; graphs depend on the CPU's SIMD level (P6.13) | P6.10, P6.13 | New: "Network determinism" |
| One orthogonalization core with two bindings; label designs; both layers named when the matrix does not match | P7.1, P7.3, P7.4 | "Batch correction" |
| Serialized HDF5 calls; backed products on the shared kernels; matrices kept in memory within a budget; reading ahead; selective column takes; dense backed files stay slow | P8.4, P8.7-P8.14 | "Backed compute operators" |
| Layers of a backed AnnData are read from memory (user, 2026-12-31) | P8, audit | "Backed compute operators" |
| Backed solver (Halko), Lanczos block size (8) and Halko iterations (5) kept (user, 2026-12-30) | P8.15 | "Backed operator path: Halko as default" |
| Metadata-only validation; replace-not-merge persist; visible fallback; identity copies; fsync pacing | P9 | "Native H5AD backed-I/O boundary" |
| Files that are not in the page cache are read ahead on Linux (user, 2026-12-31) | P9, after the Linux check | "Native H5AD backed-I/O boundary"; libactionet: "Readers tell the disk what they will read next" |
| The HDF5 floor stays at 1.10.7 (not 1.12.0); library code depends on the version in three places (user, 2026-12-31) | P9, after the Linux check | "HDF5 version floor and file-locking policy" |
| The filter keeps reading uncompressed files from disk (user, 2026-12-31) | P9.6 | "Backed compute operators" |
| uwot-derived code treated as GPL-3 and removed; provenance protocol; `THIRD_PARTY_NOTICES.md`; `leopold`/`leopold2`/`ai`/`aj` removed; `pcg_rand`/`rng_type`/`grain_size` deprecated | PL.0, PL.2, PL.4 | New: "UMAP layout implemented in libactionet" (with item 10) |

### X.1.3 Output-changing bug fixes (changelog note only; no decision entry)

Outputs change only where the old behavior crashed, hung or was wrong.

| Fix | Phase | Old behavior |
|---|---|---|
| Centrality with missing labels | P1.4 | `local_coreness`: hang (uninterruptible). `local_pagerank`: missing cells formed their own group; now 0 |
| `decomp_action` out-of-range k | P1.5 | Wrong slices or exception |
| Strided input readers | P1.6 | Wrong values or segfault |
| Python `_core.normalize_graph` / `normalize_graph_with_col_sums` on graphs with empty rows or columns (only consumer: `annotate_cells` graph enrichment) | P1.9 | The unit diagonal fill was missing and the converter read past the CSC arrays (they were stale until `sync()`). R was unaffected |
| `k_max` above the reduction rank, when SPA's residual is exactly exhausted | P3.2 (exception), P5.1 (clamp) | Process abort. Since P3 it raises `RuntimeError`; P5.1 clamps `k_max`. For ordinary input with `k_max > d`, which ran before, the clamp is item 13 (T3) |
| `run_action` with `k_min < 2` | P5.3 | Raised to 2 silently; now `ValueError`, as in `decompose_action` |
| Constant H row in pruning | P5.3 | Pruning silently disabled |
| Active-set solver on entries of about 100 or more | P5.2 | Wrote past its buffers; now `ValueError` |
| Misaligned numpy input to any dense binding | P5.4 (bug since P3) | Read as a 0 x 0 matrix |
| Non-converged IRLB assembly | P4.2 | Invalid partial SVD |
| Small-scale Halko rank collapse | P4.3 | Zeroed sketch |
| `annotate_cells(method="actionet")` with `lazy_transform` on backed input | P8.2 | Ran on raw counts |
| Edited layers of a backed AnnData in solves, corrections, specificity, `annotate_cells(method="vision")` and guide calling | P8, audit (bug older than P8) | The values in the file were used, not the current ones in memory |
| `normalize_anndata` of a backed layer whose structure was edited | P8, audit | Error, or values stored next to the wrong genes |
| Failed write while a filtered (gzip) backed matrix is normalized | P8, audit | Ignored: the file was replaced by one with wrong indices |
| Persist deletions (replace-not-merge) | P9.0 | Deleted keys and columns survived on disk |
| Direct edits of a backed object before normalization, decompression, or a subset with unsaved results | P9.0 | Lost, in the object and the file |
| `normalize_anndata` on a read-only backed object | P9.0 | Replaced the file; raises now |
| Persist of a string column with missing values | P9.0 | `TypeError` |
| `basal_genes` or `features` as a string | P7.4 | Split into characters |

### X.1.4 Pending decisions (not approved; do not implement the output-changing variant until approved)

| ID | Question | Phase | Recommendation | Fallback if not approved |
|---|---|---|---|---|
| D1 | Missing batch-label policy | P7.4 | **Decided 2026-12-27 (user): raise for both vanilla and grouped** (T3 for vanilla runs with NaN labels) | Keep vanilla's ignore, add a warning |
| D2 | HDF5 file-locking policy | P2.8 | Never touch the environment at import; native read-only opens use `H5Pset_file_locking(true, ignore_when_disabled=true)`. **Decided 2026-12-07 (maintainer): native read-only opens use HDF5's default locking flags (like h5py) and retry once with locking disabled; writers use strict locking; actionet never sets `HDF5_USE_FILE_LOCKING`. Landed in P2 (`DECISIONS.md` "HDF5 version floor and file-locking policy")** | Document only |
| D3 | HDF5 serialization against h5py on a shared libhdf5 | P8.4 | Hold `h5py._objects.phil` around native HDF5 sections. **Decided 2026-12-29 (user): a hook in the guard, taken per HDF5 section and only when one libhdf5 is shared. Landed in P8 slice B** (`DECISIONS.md` "HDF5 calls are serialized") | Keep the GIL during HDF5 calls |
| D4 | Vendor the LZF filter natively | P9.4 | Only if P0.4 shows LZF inputs are common. None found. **Decided 2026-12-31 (user): no** (decision 3 of `P9_IMPLEMENTATION_PLAN.md`) | Document the single-libhdf5 setup |
| D5 | Sparse in-memory SVD default after the P3 kernels | P4.6 | **Decided 2026-12-24 (user): keep IRLB, for accuracy.** Halko at its defaults was 1.4-2.6x faster but 5.5-7.5% off in its worst component; at comparable accuracy it is slower from 100k cells. With D6's oversampling of 10 it is 1.8-4.5% off and no faster on Linux. Without the transposed copy (P4 audit, 2026-12-25) it is 1.4-1.7x faster at 5 iterations and ties IRLB at 10 (macOS) | Switch to Halko |
| D6 | Halko oversampling and iteration defaults | P4.5 | **Decided 2026-12-25 (user): oversampling 10 (was 2); 5 iterations for now.** The worst error falls from 5.5-9.9% to 1.8-6.6%, for about 22% more time in memory and 4-5% on backed data. T3 for Halko results. The iteration count is revisited in P8.10, which halves the backed passes: 10 iterations keep every component within 1%. **Decided 2026-12-30 (user): 5 stays.** With the fused pass, 10 iterations take 1.1-2.0x as long (`RESULTS.md`, P8 "Slice G") | n/a |
| D7 | ACTION inner threads for the tail, and whenever there are more threads than k levels (19 of 48 threads idle at k = 2..30; P1 Linux check) | P5.B3 | Changes "BLAS policy for ACTION"; needs explicit approval. **Approved and landed 2026-12-26 (user):** on top of B1 and B2, 55 -> 36 s at 48 threads and 76 -> 67 s at 16 (200k cells), bitwise identical at every thread count | Not implemented |
| D8 | ACTION T2 algorithm changes (no stored residual, chunked `cor`) | P5.B2, P5.B5 | **Approved and landed 2026-12-26 (user).** T1 measured for both. B2 is 1.3x faster than B1 and lowers the peak at 48 threads by 31%; B5 lowers it by a further 7-16%. `P5_action.md`, "P5.B results" | Not implemented |
| D18 | ACTION's early stop when the tolerance is below machine epsilon (added in P5.B) | P5.B2 | **Approved and landed 2026-12-26 (user).** With `tolerance=1e-100`, AA stops when two rounded residual norms happen to be equal. Any change in rounding moves that point, and C by about 3e-8. Proposed: stop only at an exact fixed point. Needed for B2 to be T1. Changes "AA convergence" in `DECISIONS.md` | Keep; B2 is then T2 on some data |
| D19 | Hold C as indices and values inside ACTION (added in P5.B) | new P5.B6 | **Approved and landed 2026-12-26 (user):** the peak falls to 1.4-1.8 GB at 200k cells. C has about 12 nonzero cells per archetype: 523 MB dense at 200k cells, 0.05 MB sparse. It would remove one of the two full-size matrices everywhere; the public output stays dense | Not implemented |
| D9 | 3D layout z-jitter when the init has fewer than 3 columns | PL.4 (moved from P6.1 on 2026-12-13) | Seeded 1e-4 jitter (changes output only in that case). **Deferred to PL (user, 2026-12-31). Decided 2026-12-31 (user): yes, for the new engine only (`engine="actionet"`); the jitter is added after `scale`. uwot output does not change** | Leave as is; document the flat z |
| D10 | `max_batch_frac` diagnostic constant (1.5 / n_batches) | P1.12 | Confirm against the three-regime evaluation | Ship as provisional. **Shipped provisional in P1 (2026-11-30).** The evaluation (25-129 batches) can't test it. On 2-4-batch MSN/Scn4b subsets, well-mixed label groups (entropy ratio 0.94-0.99) still warn in 4-81% of subsets and every group counts as dominated in up to 27%, because batch sizes are unequal. Candidate replacement: threshold relative to each batch's overall share (`1.5 x share`, clipped to `[0.3, 0.95]`), which kept the median dominated share at 3% or less; not yet checked on batch-driven clusters. **Decided 2026-12-01 (user): keep 1.5 as provisional; evaluate the share-relative threshold in P7 (P7.8)**. Evaluated 2026-12-27: see D21 |
| D11 | Approximate vs exact diffusion output scale | P7.7 | Document the difference | Align (T3) |
| D12 | Delete `tests/new_batch_corr.qmd` (at the repository root until `cfce581`) | P7.9 | Delete, or move to `docs/drafts/` | Keep |
| D13 | Python-engine divergences (CSC rewritten as CSR; dense subset rejects unordered/duplicate selectors): fix the rollback engine, or scope those boundaries to native only? (added after P0) | P9.9 | **Decided 2026-11-30 (user): fix the dense selector bug; scope orientation preservation to the native engine and make the 2 orientation tests engine-aware** | n/a |
| D14 | Truncation loss in the low-rank updates: the kernel reduction's last component is degenerate, and batch correction loses about `n_batches - 1` more tail components (9/30 more than 5% off with 26 samples). Inherited from the original ACTIONet (added after P0; investigated 2026-11-30, see P4.9) | P4.9, P7.1 | **Decided 2026-12-24 (user): solve the centered or corrected matrix directly for `reduce_kernel` and every correction, backed input included; no stored headroom and no `exact=` flag. Both land in P4. T3 for every reduction; R and `precomputed_svd` keep the Brand update** | Document that the last `1 + (n_batches - 1)` columns are unreliable; recommend a larger `k` |
| D15 | CI h5py source: conda (one shared HDF5 1.14) or pip (bundled second copy, like local dev) (added after P0) | PL.0 (was P0.3 / P2.8) | Conda for the main matrix; add one pip-h5py leg after P2.8/P8.4 land. Both have landed. **Deferred to PL (user, 2026-12-31). Decided 2026-12-31 (user): yes.** One leg of the `python` job (Python 3.12, default engine, newest anndata) installs h5py's wheel from pip and asserts that two libhdf5 copies are loaded; on its own branch `core-cleanup/d15-pip-h5py` | Conda only |
| D16 | Forced `native` engine still uses the Python writer for non-X content that anndata loads into memory (`layers`, `obsp`, `varp`) (added after P0) | P9.3 / P9.4 | Keep until P9.3; count and log it under P9.4's fallback visibility | Raise in native mode (breaks current native-leg passes) |
| D17 | Orient the SVD in `compute_node_colors` (signs are arbitrary today; `colors_fixed` is T3 between Linux and macOS from a sign flip) (added after the P1 Linux check) | PL.6 (moved from P6.12 on 2026-12-26) | Apply `orient_svd`; T3 for colors on platforms whose sign differs; R follow-up, since the core is shared. PL.6 regenerates the colors goldens anyway. **Decided 2026-12-31 (user): yes. Landed on `core-cleanup/d17-color-orientation`** in both repos, from `2c7c20d` / `ccd4325`: the left singular vectors are oriented alone, with `orient_columns` (the one-factor form of `orient_svd`, shared with the correction basis), so the colors depend only on the geometry of the nodes. `colors` golden recaptured, portable tier T2 (was `report`). Not merged into `dev-core-cleanup` yet (`DECISIONS.md` "Node colors use an oriented SVD"; `RESULTS.md`, "D17") | Keep `colors` at `report` in `tolerances.yaml` |
| D20 | The columns a correction adds to `A` and `B` are an arbitrary basis that rounding rotates, so they differ between platforms and input formats (added in the P7 review) | P7.2 | **Decided 2026-12-27 (user): make them reproducible.** T3 for those columns only, in R too | Keep them; the `batch_correction` goldens stay soft for `A` and `B` |
| D21 | Replace the dominance threshold `max(max_batch_frac, min(0.95, 1.5 / n_batches))` by one per batch, `max(max_batch_frac, min(0.95, 1.5 x share_b))`, with `share_b` the batch's share of all cells (added after P7.8) | P7.8 | **Decided 2026-12-27 (user): adopt.** T3 for merging and for the warning. On 2-8-batch subsets of MSN and Scn4b, cell-type labels warn in 3% of runs instead of 47% and never raise (8%), while runs with batch-driven clusters still warn in 98.5% (100%). With many batches the two rules agree | n/a |
| D22 | IRLB's vector products (`irlb_orthog`, `RightFilteredOperator`) go to pthreads OpenBLAS, whose pool competes with the OpenMP team: on 48 hardware threads, corrections of 600 to 20k cells take 6-130x longer than with one OpenBLAS thread, and `reduce_kernel` with IRLB is affected too (added after the P7 Linux check) | own change, after P7 | **Decided 2026-12-27 (user): run them in blocks on the OpenMP team, with sums that do not depend on the thread count.** Implemented 2026-12-28, with an SVD of the projected matrix that does not call LAPACK. T1 for IRLB on sparse and backed input, in R too; dense input unchanged. The goldens pass without a recapture | Document `OPENBLAS_NUM_THREADS=1` for OpenBLAS builds |
| D23 | Feature specificity with negative values: in-memory sparse, backed sparse and dense input gave different results for one matrix (added after the audit of P8, 2026-12-31; older than P8) | own change, after P8 | **Decided 2026-12-31 (user): restore the rule of the first version**, scores of `S - min(S)`; sparse input shifts its stored values only. Implemented the same day. T3 for sparse input with negative values, in R too | n/a |
| D24 | Build PL as a feature: a second, independent layout engine beside uwot, on its own branch, instead of replacing uwot (added 2026-12-31) | PL ([PL_umap_layout.md](PL_umap_layout.md)) | **Decided 2026-12-31 (user):** branch `feature/umap-layout` in both repos from the `dev-core-cleanup` tips; `engine="uwot"` stays the default and intact until removal, `engine="actionet"` is opt-in (`ACTIONET_LAYOUT_ENGINE`); opt-in, then removal on the maintainer's sign-off, with no default flip; internal testing only, no release before uwot is removed; licensing work deferred to the removal; D15 and D17 land on their own on `dev-core-cleanup`. **After the PL.5 gate (user, 2027-01-01):** internal use signed off; the new engine's attraction factor is fixed at 2, batch SGD is removed from it, `approx_pow` has no effect on it, in-place mode stays an opt-in, and `run_actionet` runs 200 epochs with it (uwot keeps 100). Draft entry in both `DECISIONS.md` files, "A second layout engine beside uwot". **Stage 1 merged into `dev-core-cleanup` (user, 2027-01-01)**, before uwot's removal, because other branches build on it; uwot stays the default and no release ships before it is removed. **Stage 3 (user, 2027-01-01):** the field tests are signed off and uwot is removed on `core-cleanup/pl7-uwot-removal`: one engine, no selector (`engine`, `layout_engine`, `ACTIONET_LAYOUT_ENGINE` and `build_info()["layout_engines"]` removed), the uwot-only arguments removed without a deprecation period (`TypeError`), no `layoutNetwork` forwarder, in-place mode kept, `actionet-r` adopts separately; final entry in both `DECISIONS.md` files, "UMAP layout implemented in libactionet" | Replace uwot in one phase (the plan of 2026-12-13) |

Record each answer here (date, decision, by whom) and then in `DECISIONS.md` if it lands.

---

## X.2 R front-end coordination (`src/libactionet/TODO.md`)

Rule (README): `libactionet` APIs that `actionet-r` uses keep their signatures as shims. New typed or
struct APIs sit alongside them. Log every shim and every R-visible behavior change under
`## Primary`, or `## Secondary` for nice-to-haves, in `src/libactionet/TODO.md`, in the same submodule
commit.

| Phase | R-facing item | Kind |
|---|---|---|
| P1.5 | `ResACTION` gains `k_min`, `k_max`, `col_offset` (the R wrapper can use them) | Opportunity |
| P1.12 | `max_batch_frac` semantics (if R exposes the grouped design) | Behavior |
| P2.10 | `get_max_threads()` moved into `namespace actionet`; the global alias is deprecated | Shim |
| P2.14 | `stderr_printf` now writes to stderr (R uses `REprintf` through its own branch, so unaffected) | Note |
| P3.1 | `int thread_no` entry points become shims over `ExecutionPolicy` | Shim |
| P3.7 | Const-correct signatures (non-const arguments still bind) | Compatible |
| P4.1 | Portable RNG changes Halko results in R too | Behavior (T3) |
| P4.5 | Halko oversampling 10 (D6) changes Halko results in R too | Behavior (T3) |
| P4.2 | `SVDResult` diagnostics (struct only; field shims unchanged) | Opportunity |
| P4.4 | Perturbed-SVD sign orientation affects R reductions | Behavior (T3) |
| P4.5 | `reduceKernelFromSVD(svd, A, B)` removed, unless R uses it (check first) | Shim or removal |
| P4.7 | Field-returning `reduceKernel<T>`, `runSVD<T>` kept as R shims | Shim |
| P4.9 | R's field entry points (`reduceKernel<T>`, `orthogonalize*` on fields) keep the Brand update and its truncation loss. To opt in, call the typed `reduceKernel_Operator` and `orthogonalize*_Operator` / `_Labels` | Opportunity (T3 when adopted) |
| P5.3 | `mergeArchetypes` takes `ExecutionPolicy` (int shim kept) | Shim |
| P5.0 | Python stores reduction parameters, including `sigma`, in `uns[["<slot>_reduction_params"]]`; `action_params` now holds `run_action`'s parameters. R reads and writes `<slot>_params$sigma` (`r_reduction.R`, `batch_correct.R`) and folds it in `utils_anndata_adapter.R`. Adopt the new key with a fallback to the old one. Until then R can't find `sigma` in files written by Python; Python still reads R's | **Breaking for Python-to-R files** |
| P5.1 | `runACTION` clamps `k_max` to `ncol(S_r)` | Behavior (T3) for `k_max > ncol(S_r)` |
| P5.4 | `runACTION(cells x k)` kept as an R shim over `runACTION_internal` | Shim |
| P5.4 | The core can L1-normalize the input (`prenormalize`, default false in the shim). R's `runACTION` can pass it and drop its `normalize.matrix` call. Check first that both give the same norms up to rounding | Opportunity (T1 when adopted) |
| P6.1 | ~~`UwotArgs` reference members become accessors~~. Superseded by PL: `UwotArgs` is deleted | n/a |
| PL.4 | `UwotArgs`, `OptimizerArgs` and both `layoutNetwork` overloads are replaced by `layoutNetwork(G, init, UmapLayoutParams, ExecutionPolicy)`. `wr_visualization.cpp` must switch, and `RcppExports` must be regenerated, in the same change as the submodule bump | **Breaking for R glue** |
| PL.4 | `leopold`, `leopold2`, `ai` and `aj` removed from `r_visualization.R`; `rng_type`, `pcg_rand` and `grain_size` deprecated | **Breaking for the R API** |
| PL.6 | New layout outputs in R too (same core) | Behavior (T3) |
| D17 | Node colors from an oriented SVD, in R too (same core) | Behavior (T3) |
| P6.4 | Centrality runs in parallel and takes an `ExecutionPolicy` (the current signature stays as a shim) | Opportunity |
| P6.3 | `computeNetworkDiffusion` no longer copies the graph; results change in the last digits | Behavior (T2) |
| P6.5, P6.13 | The JSD kernel changes graphs built with `jsd` slightly, and they depend on the CPU's SIMD level | Behavior (T2) |
| P6.7 | float32 graph weights (if R reads obsp from h5ad) | Behavior (storage) |
| P7.1 | The typed `orthogonalize*_Operator` and `_Labels` are replaced by `orthogonalize(S, reduction, Z_raw, ...)`; R does not call them. The field-returning templates stay, on the parallel kernels | Opportunity |
| P7.2 | The columns a correction adds to `A` and `B` become reproducible | Behavior (T3 for those columns) |
| P7.6 | Smoothing semantics on corrected reductions | Behavior (T3) |
| PI | Clean-room Block Lanczos replaces GPL-3 IRLB: `ALG_IRLB -> ALG_LANCZOS`, `svdIRLB -> svdLanczos`, `"irlb" -> "lanczos"`; `cache_transpose()` deleted; `matvec`/`rmatvec` are non-virtual 1-column wrappers | **Breaking for direct `ALG_IRLB`/`svdIRLB` refs**; Behavior (T3) for `algorithm = 0` |
| P8.1 | Exact `log1p` in backed lazy transforms (if R uses backed operators) | Behavior (T3) |
| P8.1 | fastapprox (`include/extern/fastapprox`) is removed. R code that includes it must drop the include; the `jsd` distance keeps its own copy of the `fasterlog2` formula | Note |
| P8.5 | A read-only open that fails because another handle holds the file throws `actionet::h5::FileLockError` (a `std::runtime_error`); every other open error ends with HDF5's reason. A file system without locks is not a lock error | Behavior (errors) |
| P8.6 | A closed backed operator throws `std::invalid_argument` ("operator is closed") from every method that reads the matrix | Behavior (errors) |
| P8.7 | Non-canonical backed files are canonicalized when read | Behavior (T2 for such files) |
| P8, audit | Native transfers throw when closing the destination file fails; the backed specificity throws `std::invalid_argument` when `H` has the wrong number of rows | Behavior (errors) |
| P8.10, P8.11 | `createBackedOperator` gains `resident_budget_bytes`, `fuse_normal` and `prefetch`, all with defaults. Halko on CSR files with rows >= columns is fused | Compatible; Behavior (T3, rounding level) |
| P8.14 | The public backed headers no longer include `<hdf5.h>` | Note |
| P9.7, P9.8 | `copy_matrix` gains `structure_path`; `TransferStats` gains `bytes_copied_raw` and `bytes_decoded`; transfers can be cancelled. `filterStats` of the sparse operator is new. `h5ad_matrix_io.cpp` is six files now: a build that lists sources by name must add them | Compatible; Opportunity |
| P9, after the Linux check | `h5ad::MatrixReadAhead` is new, and so is the source `read_hints.cpp`. Matrices whose datatype this HDF5 cannot open are reported as that, with a new text | Compatible |
| P9 | `actionet-r` (`bfaf1e8`) builds against the P9 core without changes: no warnings, 94 of 94 (Linux, 2026-12-31). It builds without HDF5 | Checked |
| P8 | `actionet-r` (`bfaf1e8`) builds against the P8 core without changes: no warnings, 94 of 94 expectations (Linux, 2026-12-31). It builds without HDF5, so the rows above concern a future R binding | Checked |

Also carry forward the existing open R items (Feng/PRIMME binding removal, per `DECISIONS.md` "Public
SVD surface"), so the R patch can be done in one pass.

---

## X.3 Docs checklist per phase

Each phase PR updates, where applicable:

- `context/DECISIONS.md` (X.1) and `src/libactionet/context/DECISIONS.md` (it mirrors the C++-side
  entries; keep the two consistent);
- `context/PROJECT_CONTEXT.md`: architecture (P3 seams), diagnostics (`build_info()` from P2.9);
- `docs/api/*.md` for any changed public behavior or new parameters (SVD and kernel metadata P4.8,
  ACTION params P5.8, run_actionet logging P6.9, batch correction P7, backed I/O options P8/P9);
- `src/libactionet/docs/`: `batch_orthogonalization_algorithm.md` (P7.9),
  `backed_io_chunking_api.md` (P1.7, P8.14);
- `src/libactionet/plans/GPU_BACKEND_PLAN.md`: the seam pointers (P3, P4.5, P5.9, P8.14);
- `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`: 4.1, 4.2, 4.3, 4.4 and 4.10 are marked as addressed, with the
  Python-engine retirement note as 4.11 (done);
- `README.md`: install (P2.8, P2.11, P2.12);
- `THIRD_PARTY_NOTICES.md` in both repos (PL.0; umap-learn added in PL.6 if its source was consulted),
  and the `layout_network` docstring rendered by `docs/api/visualization.md` (PL.4, PL.6);
- `plans/core_cleanup/RESULTS.md` (P0.5): every phase appends its tiers, deltas and perf numbers;
- the phase file's own **Results** section: decisions taken, deviations, follow-ups.

---

## X.4 Standalone docs hygiene (small PR, can land any time)

**Dangling references (Verified).** `DECISIONS.md` in both repos links to plan files that no longer
exist in the working tree:

| Reference | Referenced from | Removed in |
|---|---|---|
| `plans/openblas_threading_and_odr_findings.md` | `context/DECISIONS.md:109, 213`; `src/libactionet/context/DECISIONS.md:144` | commit `d34d9d6` ("Cleanup") |
| `plans/openblas_threading_fix_handoff.md` | `context/DECISIONS.md:258`; `src/libactionet/context/DECISIONS.md:179` | commit `d34d9d6` |
| `plans/SVD_STRATEGY_REDESIGN_v2.md` | `context/DECISIONS.md:110` | commit `71a4860` ("Update GPU docs") |

**Change:** pick one of these, then apply it consistently:
- **(recommended)** rewrite each reference as "`<path>` (removed in `<sha>`; see git history)";
- or restore the files under `plans/_archive/` and repoint the references.

`context/_old/*` also references them. It is an archive, so leave it unchanged.

**Other hygiene:** `README.md:478` `ACTIONET_ENABLE_OPTIMIZED` (handled in P2.12); the GPU-flag
sentence at `README.md:191` (P2.12).

---

## X.5 Agent rules reminder (from `context/AGENT_PLAYBOOK.md` / `AGENTS.md`)

- Read `context/AGENT_PLAYBOOK.md`, `PROJECT_CONTEXT.md` and `DECISIONS.md` before starting any
  phase. (`DATA_CONTRACTS.md` doesn't exist at present.)
- Do not re-litigate recorded decisions. A deviation requires explicit human approval: use X.1.4.
- Commit the submodule change and the matching parent pointer bump together on the phase's topic
  branches (README "Branches").
