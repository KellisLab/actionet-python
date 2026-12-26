# P7 - Batch correction and imputation

**Repos:** both.
**Depends on:**
- P3: kernels (`spmm_t`, `group_sum`), views, the named rvalue dict converters in `wp_to_dict.hpp`
  (P3.5);
- P4: the `layer` and resolved metadata in reduction params, `perturbedSVD` orientation (signs), the
  orthonormalization helpers;
- P6: `PreparedGraph` (P6.3). There is no cache: preparing a graph copies nothing.

**Unblocks:** nothing structurally.
**Suggested topic branch:** `core-cleanup/p7-batch-impute`, in both repos.

## Goal

1. One operator-based orthogonalization core and one binding, in place of seven duplicated entry
   points.
2. Fast, memory-lean correction designs: multithreaded `S^T D`; indicator designs with no dense
   `n x b` matrix.
3. Correct semantics when smoothing or imputing from a *corrected* reduction (approved T3).
4. Fix the Python bug bundle.
5. Cache and batch imputation.
6. Fix the docs drift.

## Constraints (from `context/DECISIONS.md` "Batch correction"; do not re-litigate)

- Project `Z = orth(S^T D)` off `span([A_prior, 1_g])`, with rank detection (relative tolerance 1e-10)
  and the direct solve of the corrected matrix (P4.9). No intercept augmentation.
- Vanilla `batch_key` stays the default. Decorrelation is opt-in.
- `uns[f"{key}_reduction_params"]` (renamed from `{key}_params` in P5.0) contains `correction_rank`. `grouped_design` records its fields, including
  `batch_confounding`. P1.12 has already updated the `max_batch_frac` semantics.
- Reference fixture: `tests/fixtures/batch_correction_grouped_reference.npz`. Its sign may have been
  regenerated in P4.4.

## File ownership

| Slice | Files |
|---|---|
| A (C++ core + binding) | `src/libactionet/src/decomposition/orthogonalization.cpp`, `src/libactionet/include/decomposition/orthogonalization.hpp`, `src/libactionet/include/decomposition/matrix_operator.hpp` (`rmatmat_indicator` only), `src/libactionet/src/io/backed_h5ad/backed_sparse_matrix_operator.cpp` and `backed_dense_matrix_operator.cpp` (`rmatmat_indicator` override only), `src/actionet/bindings/wp_decomposition.cpp` (orthogonalize entries only) |
| B (batch Python) | `src/actionet/tools/batch_correction.py` |
| C (smoothing + imputation) | `src/actionet/decomposition/kernel.py` (`smooth_kernel` and the reduce-params key only), `src/actionet/network/imputation.py` |
| D (plotting + feature lookup) | `src/actionet/visualization/feature_expression.py`, `src/actionet/_feature_lookup.py` |
| E (docs) | `src/libactionet/docs/batch_orthogonalization_algorithm.md`, `docs/batch_correction_benchmark.md`, `docs/api/batch_correction.md`, `tests/new_batch_corr.qmd` (delete) |

**Order:** A, then B. C and D are independent of A and B. E goes last.

---

## P0 baseline evidence (`tests/benchmark_results/core_cleanup/BASELINE.md`)

- `correct_batch_effect` at 200k cells takes 23 s (vanilla) and 32-34 s (grouped) at every thread
  count, with 7.6-10.4 GB peak RSS above baseline. At 25k cells it takes 1.7-2.6 s with 3.5 GB.
  The single-pass operator core (P7.1) should parallelize it and remove those copies.
- Imputation at 200k (threads 1 / 14):
  - specificity 28 / 17 s, about 10-11 GB;
  - diffusion 16 / 4.3 s;
  - PCA 23 / 5.4 s.

## P0 finding: truncation loss in corrected reductions (D14): fixed in P4.9

Decided 2026-12-24. Corrections solve the corrected matrix directly (P4.9), so P7.1 needs no headroom and
no `exact=` option. P7.1 is a T2 refactor of that solve: `orthogonalize(...)` also takes the solver
settings `(svd_alg, max_it, seed)` and returns the solver diagnostics.

## P7.1 One orthogonalization core and one binding (T2)

**Evidence:**
- (Verified) Seven binding entry points with near-identical marshalling: `wp_decomposition.cpp:11-219`
  (`orthogonalize_batch_effect_sparse`, `_sparse_labels`, `_dense`, `orthogonalize_basal_sparse`,
  `_dense`, `orthogonalize_batch_effect_operator`, `orthogonalize_basal_operator`).
- (Verified) `orthogonalization.cpp:170-175`: `arma::mat Z_raw = arma::mat(S.t() * design);` is a
  serial Armadillo sparse-transpose product.
- (Verified) `:202-232`: the sparse-labels path accumulates `Z` with a serial walk over every nonzero.
- (P3 Results) P3 moved only the operator products (`SparseMatrixOperator`) onto the parallel kernels.
  `Z_raw = S.t() * design` (`orthogonalization.cpp:174-175`) still uses Armadillo, and the
  `_sparse_labels` `Z` loop above is still serial. Even so, vanilla correction
  is 3.7-4.7x faster than P2 at `scale_25k`, about 8x at `scale_200k`, with about a third of the peak
  memory at 25k (RESULTS.md, P3 gate).
- (Verified 2026-12-25) The removed directions `Z`, stored as the new columns of `A` and `B`, are an arbitrary
  basis. `correction_basis_` ends with an SVD of a matrix that is already orthonormal, so all its singular
  values are 1 and rounding picks the basis: dense and sparse input, or Linux and macOS, give rotated columns
  (up to 0.6 in `A`). `B A'`, sigma, `S_r` and `U` agree to 1e-13. The basis before that SVD is stable (8e-16).
  Re-orthonormalizing with `orthonormalize` (CholeskyQR2) instead would keep it and let the `batch_correction`
  goldens be hard on every platform. It changes the stored `A` and `B` (T3 for those columns only), in R too.
- (Verified) The basal path builds a dense `n_vars x 1` indicator (`batch_correction.py:743-745`).
- (Reported) The grouped design is a dense `n x q` matrix: one-hot columns centered within groups, plus
  an optional depth column. That's about 4 GB at 1M cells and q=500.

**Change:**
- C++:
  ```cpp
  struct CorrectionSpec {                       // exactly one source of Z = S^T D (or gene-side basal Z)
      enum Kind { Design, Labels, GroupedLabels, GeneIndicator } kind;
      const arma::mat* design = nullptr;                    // Design: cells x q (dense)
      arma::Col<arma::sword> labels; arma::uword n_levels;  // Labels: one-hot (negatives skipped)
      arma::Col<arma::sword> groups; arma::uword n_groups;  // GroupedLabels: centring within group x stratum
      arma::mat dense_extra;                                // optional continuous columns (e.g. depth)
      arma::uvec gene_idx;                                  // GeneIndicator (basal)
  };
  KernelReductionResult orthogonalize(const MatrixOperator& S, const KernelReductionResult& prior,
                                      const CorrectionSpec& spec, const ExecutionPolicy& pol);
  ```
- `MatrixOperator::rmatmat_indicator(labels, n_levels, Y)` computes `Y = S^T D` for a one-hot D without
  building D.
  - Default: build a sparse indicator and call `rmatmat`.
  - In-memory sparse: the P3 `group_sum`.
  - Backed: a chunked group-sum. Implement it here as an override that reuses the operator's chunk
    loop, or defer to P8's block visitor and use the default until then.
- `GroupedLabels`: the within-group-centered one-hot is
  `D = onehot(batch) − onehot(group) * (group-batch proportions)`. So
  `S^T D = S^T onehot(batch) − S^T onehot(group) * P`, which is two indicator products plus a small
  dense product. No `n x q` matrix.
- Continuous columns (depth) use the regular `rmatmat`.
- `GeneIndicator` builds Z from `gene_idx` directly.
- The result reports **history columns**:
  `n_prior_cols, n_new_cols, history = {kernel: [0,c0), corrections: [(kind, start, len), ...]}`
  (P7.4 uses this).
- Keep the existing typed and field entry points (`orthogonalizeBatchEffect<T>`, `_Operator`,
  `_sparse_labels`) as thin shims for R, and log them in `src/libactionet/TODO.md`.
- Binding: one `_core.orthogonalize(S_or_op, reduction_state: dict, spec: dict, n_threads)`. It accepts
  in-memory dense, sparse (`held_sparse`) or a backed operator, and returns through the
  orthogonalization-result converter in `wp_to_dict.hpp` (P3.5). The seven
  old names stay as Python-side aliases for one release, implemented on top of it. Delete the C++
  duplicates.
- (P4 audit, 2026-12-25) Keep these when rewriting the bindings:
  - calls run through `interruptible()`, directly or through `with_sparse_operator` / `with_dense_operator`;
  - the sparse operator builds its transposed copy only for IRLB (`caches_transpose`);
  - the Python side opens backed input through `_open_solver_operator` (`decomposition/svd.py`), shared with `run_svd`
    and `reduce_kernel`. Both corrections already take `backed_n_threads`.

**Expected:** 5-15x on the in-memory sparse path (multithreaded `S^T D`, no `tocsc`), and no dense
`n x q` design.

- **From the P5 Linux check (2026-12-26): thread contention on small input.** With 48 OpenMP threads and OpenBLAS's
  pthreads pool, the tiny corrections in `tests/test_batch_correction_parity.py` take 65 s, against 0.3 s with 8 threads
  and 0.6 s with one OpenBLAS thread. IRLB alternates OpenMP products with small BLAS calls, and both pools spin. Cap
  the thread count by problem size, or send small BLAS calls through the inline kernels as ACTION does. `DECISIONS.md`
  "BLAS policy for ACTION" rules out a runtime BLAS-thread guard.

**Tests:**
- `tests/test_batch_correction_parity.py` and `tests/test_batch_correction_grouped.py` pass at T2
  against the reference fixture;
- new: indicator versus dense-design equivalence for Labels and GroupedLabels (T2);
- backed versus in-memory equivalence (T2);
- `marshal_stats` shows no dense `n x q` allocation (instrument the `design` path).

## P7.2 Python bug bundle (T0, except where noted)

**Evidence:**
1. **(Verified) Stale group labels.** `batch_correction.py:650-666`: `obs[f"{corrected_key}_groups"]`
   is written only for grouped runs. A later non-grouped run with the same `corrected_key` leaves the
   old column.
2. **(Verified) Inconsistent missing-label policy.**
   - The grouped path (`_factorize_labels`, `:51-60`) raises on missing values.
   - The vanilla path (`:577-584`) uses `astype("category")`, so NaN becomes code −1, and the C++ fast
     path skips those cells silently (`orthogonalization.cpp:219`, `if (lbl < 0) continue;`).
3. **(Verified) Basal string argument.** `:737-738`: `list(basal_genes)` on a string `"Actb"` gives
   `['A','c','t','b']`.
4. **(Verified) Basal metadata.**
   - `:781-784`: `basal_genes` is recorded through `np.isin(basal_genes, var_names)`, not the resolver's
     matched names, so aliases and symbol columns are lost.
   - There is no `correction_rank`, unlike the batch path at `:646`.
5. **(Reported) No layer check.** Correction can run on a different `layer` than the one the reduction
   was computed from.

**Change:**
1. Always remove `obs[f"{corrected_key}_groups"]` when the run is not grouped. This needs P9.5
   delete-persistence for backed objects; until then, pop it in memory and document.
2. One label helper, `_obs_labels(adata, key, param, missing=...)`, used by both paths.
   **Decision point (not on the approved T3 list):**
   - recommended default `missing="raise"` for both paths, which is T3 for vanilla runs with NaN labels;
   - or keep vanilla's "ignore with warning" and make grouped accept `missing="ignore"` explicitly.

   Implement the recommended option only after approval. Otherwise add the warning and keep behavior.
3. Accept `str | Sequence[str]` for `basal_genes`; wrap a string in a list.
4. Record `basal_genes = resolved.matched_names` (or the resolver's equivalent), `correction_rank`, and
   `n_basal_genes_requested` / `n_basal_genes_matched`.
5. Read `layer` with P5.0's `load_reduction_params(adata, reduction_key)["layer"]` (written by P4.8; old files
   and R-written files may lack it).
   - If it's present and differs from the `layer` argument: raise `ValueError`, unless
     `allow_layer_mismatch=True`.
   - If it's absent (older files): warn once.

**Tests (`tests/test_batch_correction_grouped.py`, plus new `tests/test_batch_correction_api.py`):**
- grouped run then vanilla run: no stale groups column;
- the missing-label policy, per the decision;
- `basal_genes="Actb"` works;
- the basal metadata keys exist;
- a layer mismatch raises.

## P7.3 Design construction without dense matrices (T2)

**Change:**
- `build_batch_design` / `_batch_design` (`batch_correction.py`) produce a `CorrectionSpec`-shaped dict:
  labels, groups, extra columns. A dense `design` is materialized only when the user asks for it
  (public `build_batch_design(..., return_dense=True)`, which keeps the current return type by default
  for API stability).
- `correct_batch_effect` passes the spec to `_core.orthogonalize`.
- Use the existing categorical codes (`.cat.codes`) instead of re-factorizing (Reported).

**Tests:** spec versus dense design is T2 on the reference fixture. Peak memory recorded on
`scale_200k` with a grouped design.

## P7.4 Smoothing and imputation from a corrected reduction (T3, approved)

**Evidence (Verified):**
- `kernel.py:376-385` `smooth_kernel` reads `varm[f"{reduction_key}_A"]` and
  `obsm[f"{reduction_key}_B"]` and calls `perturbed_svd(U, sigma, V, -A, B)`.
- For a corrected reduction, A and B hold the kernel perturbation columns *and* the correction
  columns. Reversing all of them reconstructs the uncorrected operator: **smoothing undoes the batch
  correction.**
- `imputation.py:190-202` (`method="pca"`) goes through `smooth_kernel`, so it has the same problem.

**Change:**
- `reduce_kernel` records `n_kernel_perturbation_cols` in `uns[f"{key}_reduction_params"]` (P5.0's key).
- Corrections propagate it unchanged, and record their own column ranges from the P7.1 history.
- `smooth_kernel` reverses only the kernel columns: `perturbed_svd(U, sigma, V, -A[:, :c0], B[:, :c0])`.
  Perturbations are additive, so this gives the SVD of `raw + Σ corrections`, which is the corrected
  operator without kernel centering.
- Older files without the key, if the reduction has a `correction_rank` or `original_reduction`:
  - derive `c0` from the root reduction's A width when it's available;
  - otherwise warn and use the old behavior.

**Validation (required before landing):**
- On the synthetic batch data in `tests/test_batch_correction_grouped.py`, the loadings of a smoothed
  corrected reduction stay orthogonal to the removed directions: `||Z' u||` at most 5e-5 per component.
  Today it is close to 1.
- Do not gate on the batch-indicator R² of the smoothed components (the earlier criterion). Adding the
  depth direction back and diffusing over the graph both raise it even when the reversal is correct
  (P4.9, `astra.md`: 0.0002 to 0.003 after the reversal and 0.11 after diffusion). Report it only.
- Uncorrected reductions are T0.

**Docs:** a `DECISIONS.md` entry ("corrected-reduction smoothing semantics") and the
`smooth_kernel` / `impute_features` docs.

## P7.5 Imputation: caching, batching, validation (T0, except P7.5.4)

**Evidence:**
- (Verified) `imputation.py:178-183` densifies all requested features at once (`X0 = S[:, idx].toarray()`).
  F=2,000 at 1M cells is 16 GB, and `X_imputed` doubles it.
- (Verified) `:204-209` scales with `X_imputed * scale_factors`, a new array.
- (Verified) `:136-163` uses `print` for messages.
- (Reported) Diffusion re-prepares the graph on every call. Since P6.3 that is one pass over the edges, with no copy.
- (Reported) Missing validation: unknown `method` / `norm_method`, a string `features` (the same
  char-split risk), the alpha message, `jsd` on a signed embedding.
- (Reported) The approximate and exact diffusion paths have different output scales.

**Change:**
1. Feature batches of 64 (configurable `feature_batch_size`): densify the batch, diffuse it on one
   `PreparedGraph` (P6.3) shared by all batches, scale in place, and write it into a preallocated output (float32 output
   optional, `dtype=` parameter).
2. Validate `method ∈ {diffusion, pca, archetypes}` and `norm_method`. Wrap a string `features` in a
   list. Give a clear alpha range message. Reject `jsd` with signed input.
3. Use `logging` with `verbose`.
4. Either align the approximate and exact diffusion scales, or document the difference. If aligning
   changes outputs, that is T3 and needs a `DECISIONS.md` note; prefer documenting.

**Tests:**
- batched equals unbatched (T0, same arithmetic per column);
- the graph is prepared once per `impute_features` call;
- each validation error is raised.

## P7.6 Plotting and feature lookup (T0)

**Evidence:**
- (Verified) `feature_expression.py:89-93`: `anndata_to_matrix(adata, layer, transpose=True)` makes a
  full `X.T.tocsr()` copy just to read a few features.
- (Reported) `_feature_lookup.py` uses Python loops for name resolution.

**Change:**
- `S = anndata_to_matrix(adata, layer)` (no transpose), then `S[:, feature_indices]`, then `.toarray()`.
  CSR column fancy indexing is O(nnz) with no full transpose. Use CSC when the input is CSC.
- Vectorize the lookup with `pd.Index.get_indexer`, keeping the current alias, symbol and duplicate
  semantics.

**Tests:** `tests/test_feature_lookup.py` and `tests/test_plotting_static.py` stay T0. Add a
timing/memory note for an in-memory 200k x 30k input.

## P7.7 Docs drift (T0)

**Evidence:**
- (Reported) `src/libactionet/docs/batch_orthogonalization_algorithm.md` describes decorrelation as
  always on.
- (Reported) `docs/batch_correction_benchmark.md` still describes `c = b + 1` and QR.
- (Verified) A stray `new_batch_corr.qmd` sits in `tests/` (moved there from the repository root in `cfce581`).

**Change:**
- Update both documents to match `DECISIONS.md` "Batch correction" and P7.1's single core.
- Delete `tests/new_batch_corr.qmd`, after confirming with the maintainer that it isn't a working draft. If
  it is, move it under `docs/drafts/`.

---

## P7.8 Share-relative dominance threshold (evaluation; T3 if adopted, needs approval)

D10 (decided 2026-12-01): the P1.12 floor `min(0.95, 1.5 / n_batches)` stays provisional. P1 showed
that with 2-4 unequal batches it still flags well-mixed label groups (MSN/Scn4b subsets: warning in
4-81% of subsets, every group dominated in up to 27%). Evaluate the candidate replacement before
proposing it:

- Threshold per batch relative to its overall share: a group is dominated by batch b when b's
  fraction in the group exceeds `clip(1.5 x share_b, 0.3, 0.95)`.
- Check it on well-mixed groupings (the P1 subsets; scripts in `data/_p0_scratch/p1delta/`) and on
  clusters that really are batch-driven (e.g. Leiden on the uncorrected reduction of a strongly
  batch-affected dataset), comparing the merge and warning decisions with the current floor.
- Propose it only if it keeps true batch-driven clusters flagged while cutting false flags; otherwise
  record the 1.5 floor as final.

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/test_batch_correction_parity.py tests/test_batch_correction_grouped.py tests/test_batch_correction_api.py \
       tests/test_feature_lookup.py tests/test_plotting_static.py -q
pytest tests/core_cleanup -q -k "batch or impute"
python tests/benchmark_batch_correction.py
python tests/validate_grouped_batch_correction_atlas.py   # if atlas data available
python tests/core_cleanup/perf_baseline.py --steps batch_correction,imputation --datasets scale_200k
```

## Acceptance

- One C++ core and one binding. The old names work as aliases. Results are T2 against the reference.
- No dense `n x q` design on the default paths. Speedup and peak memory recorded.
- Smoothing and pca-imputation of corrected reductions keep the correction (the P7.4 validation
  passes).
- Every Python bug in P7.2 has a test. The missing-label policy is implemented per the decision.
- The docs match `DECISIONS.md`.

## Docs and `DECISIONS.md`

- "Batch correction": the single core and `CorrectionSpec`; the history columns; the layer check; the
  missing-label policy (if approved).
- New entry: "corrected-reduction smoothing semantics".
- `docs/api/batch_correction.md`: the API notes (`basal_genes` string, layer check,
  `return_dense`).
- `src/libactionet/TODO.md`: R follow-ups (the new core, the R shims, smoothing semantics).

## Risks

- Reconstructing `c0` for older files is heuristic. When it's ambiguous, warn and keep the old
  behavior, rather than guessing.
- The `GroupedLabels` algebra must match the Python centering exactly. Gate it on the
  indicator-versus-dense equivalence test before deleting the dense path.
