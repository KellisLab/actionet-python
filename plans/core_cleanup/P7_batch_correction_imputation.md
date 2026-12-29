# P7 - Batch correction and imputation

**Status (2026-12-28):** complete, checked on Linux and in R, merged into `dev-core-cleanup`. Not in `dev` yet. The thread contention found by the
Linux check is fixed by D22. Corrections now run on PI's Block Lanczos: on Linux it is faster on real
data, and the slowdown on small input at 48 threads is fixed ([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md), Finding 1).

**Repos:** both.
**Depends on:** P3 (kernels, held views), P4 (direct solves, `layer` in the reduction record), P5.0
(`load_reduction_params`), P6 (diffusion without graph copies).
**Unblocks:** nothing structurally.
**Topic branch:** `core-cleanup/p7-batch-impute`, in both repos, cut from `core-cleanup/p6-network` (parent `cc4000c`,
libactionet `cceccb6`). It merges into `dev-core-cleanup` after P6.

**Reviewed 2026-12-27** against the P0-P6 results. P4.9 and P6 had already done part of this phase, so its scope shrank.
"What the review changed" lists how. Items were renumbered:

| Now | Before |
|---|---|
| P7.1 One core, two bindings | P7.1 |
| P7.2 Reproducible correction columns | A note in P7.1 |
| P7.3 Designs without dense per-cell matrices | P7.3 |
| P7.4 Correction API fixes | P7.2 |
| P7.5 Threads on small input | A note in P7.1 |
| P7.6 Smoothing corrected reductions | P7.4 |
| P7.7 Imputation, plotting, feature lookup | P7.5, P7.6 |
| P7.8 Dominance threshold | P7.8 |
| P7.9 Docs | P7.7 |

## Goal

1. One orthogonalization core and two bindings, in place of seven entry points.
2. Indicator designs with no dense `cells x batches` matrix on sparse input.
3. Stored correction columns that do not depend on the platform or the input format.
4. Correct semantics when smoothing or imputing from a corrected reduction.
5. Imputation whose memory does not grow with several copies of the output.
6. Fix the Python bug bundle and the docs drift.

## Decisions

- **D1 (user, 2026-12-27):** missing batch labels raise `ValueError` in plain and grouped correction. T3 for plain runs
  with missing labels only.
- **D20 (user, 2026-12-27):** the stored correction columns become reproducible. T3 for the added columns of
  `varm[*_A]` and `obsm[*_B]` only, in R too.
- **Item 8 (user, 2026-11-30):** smoothing and PCA imputation of a corrected reduction undo only the centering columns (T3).
- **D21 (user, 2026-12-27):** the dominance threshold follows each batch's share of all cells (T3).
- **D11:** the scales of approximate and exact diffusion are documented, not aligned.

## Constraints (from `context/DECISIONS.md` "Batch correction"; do not re-litigate)

- Project `Z = orth(S'D)` off `span([A_prior, 1_g])`, with rank detection (relative tolerance 1e-10), and solve the
  corrected matrix directly (P4.9).
- Plain `batch_key` stays the default. Decorrelation is opt-in.
- `uns[f"{key}_reduction_params"]` contains `correction_rank`; `grouped_design` records its fields.
- `actionet-r` calls the templated `orthogonalizeBatchEffect<T>` and `orthogonalizeBasal<T>`. Those signatures stay.
- Calls run through `interruptible()`; the sparse operator builds its transposed copy only for IRLB; backed input is opened
  through `_open_solver_operator`.

## What the review changed

| Before | Now | Why |
|---|---|---|
| `CorrectionSpec` with four kinds | Dropped | Every correction reduces to one `genes x q` matrix `Z_raw`. A product binding and a solve binding cover all of them |
| Python aliases for the seven old `_core` names | Dropped | `_core` is private, and only this repo calls them |
| `allow_layer_mismatch` | Dropped | The core compares the stored history with the matrix (P4.9). The error also names both layers when they differ |
| Return only the new history columns | Dropped | The full `A` and `B` are stored anyway |
| `n_kernel_perturbation_cols` in `uns` | Dropped | The kernel always writes two centering columns, and `historyFilter` enforces it |
| A binding that diffuses batches on one `PreparedGraph` | Dropped | Preparing the graph again costs one or two passes over its edges |
| `dtype=`, `feature_batch_size=` | Dropped | No use for them yet |
| Batched imputation is T0 | T0 or T2 | The diffusion stops early on the change over all features of a batch |
| `correction_rank` for basal runs; parallel label sums in memory | Done in P4.9 | |

---

## P7.1 One core, two bindings (T2)

**Evidence (Verified):**
- `wp_decomposition.cpp` has seven entry points with the same marshalling. The core has three typed ones that differ only in
  how they form `Z_raw`.
- R's sparse design product, `S.t() * design`, is Armadillo's serial one.

**Change:**
- `MatrixOperator::rmatmat_indicator(labels, n_levels, Y)`: `Y = S'D` for one-hot designs given as labels, one column of
  `labels` per factor, negative labels skipped.
  - Default: a dense one-hot and `rmatmat`.
  - In-memory sparse: `kernels::group_sum`.
  - Backed sparse: one pass over the file for all factors.
- `orthogonalize(S, reduction, Z_raw, svd_alg, max_it, seed)` replaces the three typed entry points.
- `_core.design_product(S, labels, n_levels, dense)` returns `Z_raw`; `_core.orthogonalize(S, ...)` solves. Both take a
  sparse or dense matrix or a backed operator.
- The field-returning functions stay for R, on the parallel kernels.

## P7.2 Reproducible correction columns (T3, D20)

**Evidence (Verified 2026-12-25):** the last step of `correction_basis_` is an SVD of a matrix that is already orthonormal.
All its singular values are 1, so rounding picks the basis: dense and sparse input, or Linux and macOS, give columns rotated
by up to 0.6 in `A`. `B A'`, sigma, `S_r` and `U` agree to 1e-13. The basis before that SVD is stable (8e-16).

**Change:** replace that SVD with `orthonormalize`, which stays next to the basis it is given, and fix the sign of each
column.

**Gate:** `B A'`, sigma, `S_r` and `U` agree with the old build to about 1e-12, and `correction_rank` is identical. Then `*/A`
and `*/B` become strict in `tolerances.yaml`.

## P7.3 Designs without dense per-cell matrices (T2)

The within-group design is `D = E_batch - E_group P`, where `P` is the share of each batch in each group. So
`S'D = S'E_batch - (S'E_group) P`: two label products and a small dense one. Depth and the decorrelation basis are extra dense
columns.

- `_batch_design` returns the labels and the weights. `build_batch_design` still returns the same dense array (T0).
- Existing categorical codes are reused, in today's sorted order.

**Gate:** the same `correction_rank` as the dense design in every test. Otherwise the grouped path keeps the dense design.

## P7.4 Correction API fixes

1. Missing labels raise in both paths (D1), through `_obs_labels`.
2. A plain run removes the `obs[f"{key}_groups"]` an earlier grouped run left. On backed files the column stays until P9.5
   persists deletions; `grouped_design` in the record says whether a correction was grouped.
3. A single string works as `basal_genes` and as `features`. It used to be split into characters.
4. The basal record has the matched gene names and the requested and matched counts.
5. `inplace=False` on backed data fails before the computation, with P6's message.
6. `estimate_batch_groups(distance_metric="jsd")` rejects a signed reduction.

## P7.5 Threads on small input (T0)

**Evidence (P5 Linux check, 2026-12-26):** with 48 OpenMP threads and OpenBLAS's pthreads pool, the tiny corrections in
`tests/test_batch_correction_parity.py` take 65 s, against 0.3 s with 8 threads. IRLB alternates OpenMP products with small BLAS
calls, and both pools spin. `DECISIONS.md` "BLAS policy for ACTION" rules out a runtime BLAS-thread guard.

**Change:** the sparse kernels use at most one thread per fixed amount of work. Their results do not depend on the thread
count. Only the Linux check can show whether this is enough.

## P7.6 Smoothing corrected reductions (T3, approved)

**Evidence (Verified):** `smooth_kernel` reverses all of `A` and `B`. In a corrected reduction these hold the centering
columns and the correction columns, so smoothing, and `impute_features(method="pca")` through it, undoes the correction.

**Change:** reverse only the two centering columns. If the second column of `A` is not all ones, warn and keep the old
behavior.

**Gate:** `||Z'u||` at most 5e-5 for every smoothed component (it was close to 1). Uncorrected reductions are T0. The batch R²
of the smoothed components is reported, not gated: diffusion over the graph raises it even when the reversal is right.

## P7.7 Imputation, plotting and feature lookup (T0 or T2)

**Evidence (Verified):**
- `impute_features` makes all requested features dense at once, and diffusion then holds about five arrays of that size.
- `method="pca"` makes the features dense only to take their maxima.
- Plotting transposes the whole matrix (`X.T.tocsr()`) to read a few features.
- An unknown `method` runs diffusion; an unknown `norm_method` string means `"pagerank"`.
- The feature lookup calls `pd.isna` twice per gene.

**Change:**
- Diffuse 64 features at a time, scale in place, and write into one output array.
- `pca` takes the maxima from the sparse columns.
- Backed input: one dense read for up to 64 features, one sparse read for more.
- Unknown `method` and `norm_method` strings raise, and `alpha` must be in [0, 1].
- Messages go to the `actionet.progress` logger, with a `verbose` argument.
- Imputation and plotting share one column reader.
- The feature lookup is vectorized, with the same first-match semantics.

## P7.8 Share-relative dominance threshold (T3, D21)

D10 (decided 2026-12-01): the P1.12 floor `min(0.95, 1.5 / n_batches)` is provisional. P1 showed that with 2-4 unequal batches
it still flags well-mixed label groups (MSN and Scn4b subsets: a warning in 4-81% of subsets, every group dominated in up to
27%). The candidate: a group is dominated by batch b when b's fraction in it exceeds `clip(1.5 x share_b, 0.3, 0.95)`.

Compare both on well-mixed groupings and on clusters that really follow batches. Propose the candidate only if it keeps the
latter flagged while cutting false flags.

## P7.9 Docs (T0)

- `DECISIONS.md` in both repos; `docs/api/batch_correction.md`; `src/libactionet/docs/batch_orthogonalization_algorithm.md`;
  `src/libactionet/TODO.md`.
- Delete `tests/new_batch_corr.qmd` (D12). Its design function lives on in `tests/_batch_design_reference.py`.
- `linux_mkl/P7_LINUX_CHECK.md`.

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/core_cleanup/perf_baseline.py --steps batch_correction,imputation --datasets scale_25k,scale_200k --threads 4,14
```

## Acceptance

- One C++ core and two bindings. Results are T2 against the pre-P7 build, except the T3 items above.
- No dense `cells x batches` array on the default sparse paths, checked on a synthetic design with 1M cells and 129 batches.
- Correction is no slower than before, and many-feature imputation has a lower peak.
- Smoothing and PCA imputation keep the correction (the P7.6 gate).
- Every fix in P7.4 has a test.
- The Python, native backed, C++ and `actionet-r` suites pass.

## Risks

- **Rank detection.** `S'E_batch - (S'E_group) P` subtracts large sums. The noise must stay below the relative tolerance of
  1e-10, or a dependent direction would count as new.
- **P8 rewrites the backed operator.** P7 adds one self-contained method there.
- **Linux.** The strict `A` and `B` goldens and the thread limit stay provisional until the check passes. (It passed on 2026-12-27; the
  goldens are strict.)

## Results (2026-12-27, macOS)

Branch `core-cleanup/p7-batch-impute` in both repos, from `cc4000c` / `cceccb6`, with the P6 Linux check merged in. M4 Pro (14 cores), Accelerate,
libomp. Linux: [linux_mkl/P7_LINUX_RESULTS.md](linux_mkl/P7_LINUX_RESULTS.md).

Tiers against the pre-P7 build, over 190 outputs on synthetic data and 25k real cells, in memory and backed:

| Item | Tier | Evidence |
|---|---|---|
| P7.1 Core and bindings | T0 (T2 expected) | All 190 outputs bitwise equal |
| P7.2 History columns | T3 for the new columns of `A` and `B`, T1 otherwise | `B A'` within 4e-14, `S_r` and `U` within 2e-12, ranks equal. With last-digit noise in the data, the columns move by 7e-15 (before: 0.48) |
| P7.3 Label designs | T1 for within-group runs, T0 for `build_batch_design` | Within 2e-12; same ranks. Dropped directions at 1.4e-13 or less, kept ones at 6e-3 or more (25k and 200k cells), against a threshold of 1e-10 |
| P7.4 API fixes | T3 for missing labels only | `tests/test_batch_correction_api.py` |
| P7.5 Threads on small input | T0 | A 600 x 300 correction at 14 threads takes 29 instead of 47 ms, as with 4. Larger input still uses all cores |
| P7.6 Smoothing | T3 for corrected reductions, T0 for others | Largest `\|\|Z'u\|\|` on 25k cells: 0.98 -> 8e-11 |
| P7.7 Imputation, plotting, lookup | T0 | Bitwise equal, also for 400 features in batches and read as sparse from a file |

**Batch R² of the smoothed components** (25k cells, largest; reported, not gated): 0.39 -> 0.04 after the reversal and
0.37 -> 0.07 after diffusion.

**Time and peak memory**

| Case | Before | After |
|---|---|---|
| Correction, 200k cells, in memory, plain / grouped, 14 threads, interleaved runs | 17.0 / 17.6 s | 16.3 / 15.2 s |
| Correction, 200k cells, backed, plain / grouped / with depth | 50.3 / 50.0 / 50.6 s | 48.4 / 48.9 / 50.4 s |
| Within-group design, 1M cells, 129 batches | 2.1 GB | 0.01 GB |
| Grouped correction, same data | 14.7 s, 2.3 GB | 14.3 s, 1.2 GB |
| Diffusion imputation, 2,000 features, 200k cells | 73.5 s, 13.2 GB | 56.5 s, 2.7 GB |
| PCA imputation, same | 5.1 s, 7.2 GB | 2.9 s, 3.2 GB |

The output of the last two is 3.2 GB, so 2.7 GB is an underestimate; macOS probably compressed idle pages. Corrections did not get faster: since P4.9 the SVD dominates, not the design product.
Run-to-run drift is about 20%. Few-feature imputation is unchanged.

**Suites:** 1237 passed, 1 skipped; `tests/backed` with the native engine 374 passed, 9 xfailed, with the python engine 381
passed, 2 xfailed (as before P7); ctest 15/15. `actionet-r` `bfaf1e8`: testthat 94/94 on both cores; its corrections change only in
the new columns of `A` and `B`. Golden: `batch_correction` recaptured.

### P7.8 Dominance threshold

2-8 batches drawn from MSN (strong technical batches) and Scn4b (none), 20 subsets for each number of batches. Groups are the
cell-type labels, or Leiden clusters of the uncorrected reduction at resolutions 0.05 and 0.5. A cluster counts as batch-driven
if its batch composition differs from the one its cell types predict by a total variation distance of 0.3 or more.

| Groupings | Runs | Warns, old / new rule | Raises, old / new rule |
|---|---|---|---|
| Cell-type labels | 200 | 47% / 3% | 8% / 0% |
| Clusters, at most 5% of cells batch-driven | 111 | 54% / 5% | 9% / 0% |
| Clusters, more than 20% of cells batch-driven | 269 | 100% / 98.5% | 59% / 53% |

- In the last row, the new rule leaves 1.2% of cells in unflagged batch-driven clusters, the old one 0.3%.
- With all batches of at least 300 cells (25 in MSN, 19 in Scn4b), the two rules give the same decisions.
- MSN's three protocols are the clearest case: the labels mix them almost perfectly (entropy ratio 0.997), yet the old rule
  flagged every label group and refused to merge, because one protocol has 70% of the cells.
- Limits: two datasets, subsets of them, and labels that were annotated on corrected data.

**Adopted 2026-12-27 (D21)** as `max(max_batch_frac, min(0.95, 1.5 x share_b))`. The maximum is outside the cap, so
`max_batch_frac=1` still means that nothing is dominated.

- **Newly flagged groups.** A group can be dominated by a small batch although it mixes batches evenly: with 27% of all cells in one
  of two batches, a 50/50 group exceeds that batch's threshold of 0.4. In a second run of the evaluation, well-mixed groups that only
  the new rule flags hold 0.7-1.0% of the cells, all with 2-4 batches.
- **Variant, not adopted:** requiring the old threshold as well avoids these. False warnings fall from 3% to 1.5% with labels and from
  5% to 3% with clusters, but unflagged batch-driven clusters rise from 1.2% to 1.5% of cells.
- **Effect:** the grouped items of the `batch_correction` golden change, because two cell types that are independent of batch are no
  longer merged. Plain correction is T0. The 26-batch benchmark data makes the same decisions.

### Findings and deviations

- **A backed correction with depth or `decorrelate_from_reduction` reads the file once more,** for the dense columns. It is within the
  noise above.
- `ExecutionPolicy::work_per_thread` is new. Without it the kernel tests would have become serial on their small matrices.
- `list(basal_genes)` was not the only place that split a string: `impute_features` did too. Both go through
  `resolve_requested_features`.
- The feature lookup takes 3.4 instead of 7.1 ms for 32,000 genes.

### Open

- Thread contention between IRLB and pthreads OpenBLAS at 48 threads. P7.5 helps only the smallest input. Fixed by D22 (2026-12-28),
  which also renamed `work_per_thread` to `min_parallel_work`.
- Deleting the stale `obs[f"{key}_groups"]` from backed files (P9.5).
