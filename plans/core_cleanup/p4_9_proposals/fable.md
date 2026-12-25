# P4.9 proposal (fable): one exact SVD of `S G` for the kernel and for every correction

## Summary

- **Recommendation.** Stop using the Brand update on the main path. Every stored perturbation column is
  `S` times a gene-side vector, so the kernel and every corrected kernel are `K = S G` with
  `G = I + C A'` built from the stored history `A` alone. Run the existing IRLB or Halko operator driver
  on a thin `GeneSideOperator(S, A)` for `reduce_kernel` **and** for every correction (vanilla, grouped,
  basal, stacked). No headroom arrays, no `exact=` flag, no new user parameters, stored layout unchanged.
- **Cost.** Kernel: about +10% IRLB matvecs on 25k (158 against 144); Halko passes unchanged. Correction:
  one more SVD instead of a k-space update. On 25k that is 172-620 IRLB matvecs against 158 for the
  kernel; backed, 14 passes against 2 today (12 with pass folding, about 6 after P8.10).
- **Main risk.** The correction cost, and Halko's own 5-10% tail error on the backed default, which the
  fix exposes but does not cause (D6 stays a separate decision).

Evidence labels: **[M]** measured by me (script named), **[C]** read in code, **[B]** from the brief,
**[P]** from plan files or `BASELINE.md`, **[A]** assumed or derived, not measured.
Scripts and raw outputs: `data/_p4_scratch/p49_fable/` (`p0_refs.py` to `p7_stacked.py`, logs and JSON in
`out/`). All runs: k=30, 4 threads, the brief's normalization. Datasets: `synth` (1200 x 1000, 3 batches),
`synth120` (6000 cells, 120 batches, correction rank 119), `25k` (26 samples, rank 25; grouped by
`CellType`, rank 25), `25kp130` (each sample split at random into 5 pseudo-batches, rank 128).
"Exact" is a dense SVD (synthetic) or a dense `eigh` of the gene Gram matrix `G'(S'S)G` (25k; residuals
at most 7.5e-13) **[M: `p0_refs.py`]**.

## 1. Mechanism

The brief's diagnosis is right but incomplete, and P4.9's account of where the bad component comes from
is wrong.

**Gene-side form [M: `p0_refs.py`, `p7_stacked.py`; C: `reduce_kernel.cpp:33-45`,
`orthogonalization.cpp:132-135`].** With history `A = [a1, 1, Z]`, every stored column of `B` is `S c`:
`C[:,0] = -a1`, `C[:,1] = mean(a1) a1 - 1/n_genes`, `C[:,j] = -A[:,j]` for correction columns. So
`K = S + B A' = S (I + C A') = S G`. Measured `max|S C - B| / max|B|`: 1.2e-16 (synth), 5.4e-16 (25k,
also with 27 and 130 history columns), 1.2e-16 for batch-then-basal and basal-then-batch.

**One identity explains both failures [A: algebra; M: confirmed to 1e-6].** Let `R` be the part of the
input that the rank-k SVD discarded. Brand computes the exact SVD of
`M = S_k + S C A' = S_k G + R C A' = K - R`. The update applies the perturbation to the tail (`R C A'`,
because `B = S C` comes from the full `S`) but never adds the tail itself, so the tail's perturbation
appears alone, with the wrong sign:

- **Kernel:** `R C A' ~ -(R 1/n) 1'`, the row-centering of the discarded tail. The last output is this
  rank-1 term, not a component of `K`.
- **Correction:** the same algebra gives `M_c = K_c - R` with spurious term `-(R Z) Z'`: the batch effect
  carried by the tail, sign-flipped, on gene vectors inside `span(Z)`, which an exact correction removes.

| Measured [M: `p1_mechanism.py`] | synth | 25k |
|---|---|---|
| last `sigma` from the library | 41.828 | 74.437 |
| `norm(R_S 1) / sqrt(n_genes)` (prediction of the identity) | 41.8271 | 74.4375 |
| exact `sigma_30(K)` | 126.466 | 265.176 |
| `sigma_1 sin(angle(a1, v1))` (P4.9's explanation) | 29.3 | 767.0 |
| correlation of the last cell column with `R_S 1` | 0.999995 | 0.999996 |
| share of the last gene vector inside the exact top-60 of `K` | 0.0015 | 0.00002 |

Corrections on 25k vanilla [M: `p1_mechanism.py`]: 10 components more than 5% off (worst 30.0%). Four
output components lie inside `span(Z)` (`norm(Z' v)` 0.9995-1.0) with sigma 207.27, 192.69, 178.18,
172.16; the top singular values of `R Z` are 207.18, 192.67, 178.18, 172.09. One-way batch R^2 of the
corrected embedding columns [M: `p1_mechanism.py`, `p6_consumers.py`]:

| | uncorrected, max | current corrected, max / mean | exact corrected, max / mean |
|---|---|---|---|
| 25k vanilla | 0.370 | 0.422 / 0.069 | 0.0021 / 0.0002 |
| 25k grouped | 0.370 | 0.443 / 0.077 | 0.107 / 0.0076 (within-group design) |
| synth | 0.381 | 0.746 / 0.048 | 0.0001 / 0.0000 |
| synth120, 25kp130 | 0.077, 0.370 | 0.216, 0.421 (max) | 0.0002, 0.0023 (max) |

So the tail columns of a corrected reduction are not merely lost: they are the most batch-confounded
columns, more than before correction, and the mean batch R^2 on 25k hardly moves (0.074 to 0.069).

**Corrections to P4.9 and the brief:**
1. The k-th kernel output is not "a residue of size `sigma_1 sin(angle)`" from removing `a1`. That
   expression gives 767 on 25k against the observed 74.4. The `a1` term only produces the (k+1)-th value
   of the update (6.4 observed, `sigma_1 sin(angle(a1, span V_k))` = 6.6), which is truncated anyway.
2. "The first 29 components are unaffected, relative error below 1e-4": measured 4.9e-4 (synth) and
   1.25e-3 (25k).
3. "`k + 2` recovers the exact value": it recovers it to about 1e-3, not exactly (25k: 1.2e-3 at +1 and
   +2, 8.6e-4 at +20) [M: `p2_headroom.py`]. P4.9's own 1e-6 test is reachable only with the operator.
4. Corrections do not only "cost tail components": they insert sign-flipped out-of-basis batch effect.
5. "This is the default `run_actionet` path for multi-sample data": `src/actionet/pipeline.py` has no
   batch-correction call [C]. The user calls `correct_batch_effect` explicitly.
6. The brief's 1404 IRLB matvecs for synthetic `K` is a seed artifact: 298 with seed 1. The synthetic
   spectrum is nearly degenerate at the cut (`sigma_30/sigma_31` differ by 2.7e-4), and plain `S` at
   k=31 needs 734-860 [M: `p3_irlb_cost.py`].
7. P4.9's synthetic sigma values (28.99 against 87.66) differ from mine (41.83 against 126.47) under the
   brief's normalization; they appear to come from a different normalization [A].
8. Spectra are near-degenerate at k=30 on several fixtures (25k grouped: `sigma_30, sigma_31` = 245.936,
   245.923), so per-vector tests at the cut are ill-posed; see section 9.

## 2. Kernel reduction

Compute the rank-k SVD of `K = S G` directly, for every input kind and both algorithms.

- **New C++ class** `GeneSideOperator` (new header `include/decomposition/gene_side_operator.hpp`, on
  the `MatrixOperator` interface of `matrix_operator.hpp:46-89`). It holds a reference to the inner
  operator and owns `A`, `C` (genes x p):
  - `matvec(x)`: `S.matvec(x + C (A' x))`; `rmatvec(y)`: `z = S' y; z += A (C' z)`;
  - `matmat`, `rmatmat`: the same on blocks;
  - `normal_matmat(P, Y, Z)`: `S.normal_matmat(P + C (A' P), Y, Z); Z += A (C' Z)`. This is why the
    gene-side form is preferred over P4.9's `S + B A'`: it composes with P8.10's fused pass.
  - free function `geneSideC(A, n_kernel_cols)` builds `C` as in section 1.
- **`reduceKernel_Operator`** (`reduce_kernel.cpp:187-195`) becomes:
  1. `mu = S' 1 / m`, `a1 = mu / norm(mu)` (as `:115-125`); `A = [a1, 1]`; `C = geneSideC(A)`;
  2. `svd = runSVD_Operator(GeneSideOperator(S, A, C), k, max_it, seed, svd_alg)` (`svd_main.cpp:72`);
  3. `B = S C` (one block product, 2 columns); identical to today's `B` [M: 1e-16];
  4. `orient_svd`, then the rounding and scaling of `applyKernelPostSVD` (`:154-163`), moved into a
     helper `finalizeKernelReduction(svd, A, B)`. No `perturbedSVD` call.
- **In-memory** `reduceKernel_InMemory<T>` (`:231-250`) wraps `S` with `DenseMatrixOperator` /
  `SparseMatrixOperator` (as `orthogonalization.cpp:164-165` already does) and calls the same function.
  The operator overloads of both solvers exist today (`svd_irbla.cpp:401`, `svd_halko.cpp:113`) [C].
- **Precomputed SVD** (`reduceKernelFromSVD*`, `kernel.py` `precomputed_svd`) keeps `applyKernelPostSVD`
  with Brand: there is no matrix-free alternative without a solver run. If the supplied SVD has more
  components than `n_components`, update with all of them and truncate (1e-3 accuracy from +1) [M:
  `p2_headroom.py`]; with exactly `n_components`, warn that the last component is not a component of `K`.

Accuracy [M: `p3_irlb_cost.py`, library C++ IRLB on a dense copy of the same matrix; `p6_consumers.py`,
ARPACK on the matrix-free operator with sparse `S`]: worst relative sigma error 5e-9 (25k, IRLB),
1.8e-14 (25k, ARPACK on the operator). Halko: section 4.

## 3. Corrections

Same computation with a longer history. `orthogonalize_core_` (`orthogonalization.cpp:100-145`) keeps
its construction of `Z` (`correction_basis_`, `:86-94`, projected off `span([A_prior, 1])`) and then:

1. `A_full = [A_prior, Z]`, `C_full = geneSideC(A_full)`. Because `Z` is orthogonal to `a1` and `1`,
   `G Z = Z`, so `S (I + C_full A_full') = S G (I - Z Z')`, the exactly corrected kernel [A; M: 1e-16].
2. `svd = runSVD_Operator(GeneSideOperator(S, A_full, C_full), k = reduction.sigma.n_elem, ...)`.
3. `B_new = -S Z` as today (`:133-135`), `B_full = [B_prior, B_new]`; output `S_r = U diag(sigma)`
   unrounded, as today (`reduction_from_perturbed_`, `:56-67`).

`geneSideC` must know which columns are the kernel's: the first two when column 1 is all ones, which
`reduce_kernel` always writes [C: `reduce_kernel.cpp:41-43`]; an empty history means `G = I`. P7.1's
history descriptor makes this explicit. Any other layout falls back to the cell-side form `S + B A'`.

Consequences:
- **Only `A` is read from the prior reduction.** Not `S_r`, `sigma`, `U` (so the rounded, slightly
  non-orthonormal `S_r / sigma`, measured off-diagonal 8e-5 to 3.3e-4, no longer enters), and not `B`
  except to append. `svd_from_reduction_` leaves the main path.
- **Vanilla, grouped, basal** differ only in how `Z_raw` is built; nothing else changes.
- **Stacked corrections** are exact and order-independent: batch-then-basal and basal-then-batch give
  the same exact sigma to 3.3e-15, while the current library output is 64% and 70% off in the two
  orders [M: `p7_stacked.py`].
- **Many batches.** The cost of `G` grows as `O(n_genes q)` per product: 0.06% of an `S` block product
  at q=25 and 0.21% at q=128 on 25k [M: `p6_consumers.py`]. Accuracy does not depend on `q`: IRLB on
  the exact matrices gives 7e-8 at q=25 and 1.1e-8 at q=128 (242 matvecs) [M: `p3_irlb_cost.py`], and
  Halko behaves the same at q=128 as at q=25. Headroom does depend on `q`; see section 10.
- The solver settings come from the reduction being corrected (section 7).

Accuracy [M: `p3_irlb_cost.py`]: IRLB worst sigma error 7e-8 and 3e-8 (25k vanilla, seeds 0 and 1);
4.2e-5 and 4.7e-5 for 25k grouped, entirely the near-degenerate pair at the cut. `norm(Z' v)` is zero
by construction (ARPACK on the operator: 4.4e-15) [M: `p6_consumers.py`].

## 4. Halko accuracy

Halko is the default for dense and backed input [B], so this is what most large runs get.

| Halko on the exact operator, 25k, worst sigma error (components > 5%) [M: `p4_halko.py`] | `K` | corrected, q=25 | corrected, q=128 |
|---|---|---|---|
| oversample 2, 5 iterations (today's setting), seeds 0-2, 12 passes | 5.1-8.9% (1-3) | 7.8-10.2% (4-6) | 8.6-10.9% (5-6) |
| oversample 10, 5 iterations, seeds 0-2, 12 passes | 2.4-3.7% (0) | 5.2-6.2% (1-2) | 6.1-6.9% (2-3) |
| oversample 20, 5 iterations, 12 passes | 1.8% (0) | 3.4% (0) | - |
| oversample 20, 7 iterations, 16 passes | 0.45% (0) | 1.4% (0) | - |
| block Krylov, oversample 2, 8 passes | 3.7% (0) | 5.6% (2) | - |
| block Krylov, oversample 2, 12 passes (last pass 192 wide) | 0.087% (0) | 0.38% (0) | 0.74% (0) |

- The prototype matches the library: C++ Halko on dense copies gives 5.8-9.8% (`K`), 8.8-9.5%
  (vanilla), 9.9-10.6% (grouped) over three seeds [M: `p4_halko.py --cpp`]; the brief has 5.8% / 9.5%.
- Synthetic, today's setting: 4.4-5.2% (`K`), 4.2-6.1% (corrected); `synth120`: 5.5-6.3%, 5.3-5.8%.
- **What the backed user gets after the fix:** the 72% spurious component and the sign-flipped batch
  components are gone; what remains is Halko's own error, which underestimates sigma in the tail. The
  number of kernel components more than 5% off does not drop (2 today [B], 1-3 after); the worst error
  drops from 72% to 5-9%. For corrections the count drops from 12 [B] to 4-6, and the batch R^2 of a
  Halko-corrected embedding equals the exact one (max 0.0021 on 25k, 0.0002 on synth) [M:
  `p6_consumers.py`].
- **D6 stays separate.** The operator fix is exact for IRLB and removes the artifact for Halko without
  touching Halko's settings. D6 should then be decided with the table above. Oversampling alone buys
  little (10 extra columns: 5-9% to 2.4-3.7%). Keeping the intermediate blocks (block Krylov) is
  20-100x more accurate at the same 12 passes, for `(iters + 1) l` columns of memory instead of `l`
  (1.5 GB of doubles at 1M cells) and a wider last pass. I recommend D6 evaluate it; it is not part of
  this proposal.

## 5. Cost

Primary counts [M: `p3_irlb_cost.py` for IRLB (C++ solver, seeds 0 / 1); C for pass counts]:

| Operation | Today | Proposed |
|---|---|---|
| `reduce_kernel`, IRLB, 25k | 144 + 2 | 158 + 3 (`S'1`, 2 columns of `B`) |
| `reduce_kernel`, IRLB, synth / synth120 | 200-214 / 242-312 | 298-1404 / 228 (gap-dependent) |
| `reduce_kernel`, Halko, any input | 12 + 2 = 14 passes [P] | 1 + 12 + 1 = 14; 12 with folding (section 8) |
| correction, IRLB, 25k vanilla (q=25) | 1 pass + q matvecs + Brand | 1 pass + 396 / 620 + q |
| correction, IRLB, 25k grouped (q=25) | same | 1 pass + 172 / 186 + q |
| correction, IRLB, 25kp130 (q=128) | same | 1 pass + 242 / 242 + q |
| correction, IRLB, synth (q=2) / synth120 (q=119) | same | 396 / 354, 326 / 382 |
| correction, Halko or backed | 2 passes | 1 + 12 + 1 = 14; 12 with folding; about 6 after P8.10 |

- P4.9's "essentially no extra cost" for the kernel holds on 25k: `K` at k costs 158, `S` at k+1 costs
  160, and the headroom alternative `S` at k+2 costs 204. The operator is cheaper than headroom.
- A correction costs between 1.1 and 4 kernel SVDs in IRLB matvecs, depending on the spectrum at the
  cut. ARPACK with a larger subspace needs 250 (`K`) and 282 (corrected) products on 25k, so IRLB's
  `dim + 7` work size is on the expensive side for the flatter corrected spectrum [M:
  `p6_consumers.py`]; tuning it is outside this proposal.
- `G` adds 0.04% (p=2), 0.06% (p=27), 0.21% (p=130) to a 32-column block product with `S` on 25k [M].

Wall time, indicative:
- Measured [M: `p0_refs.py`]: 25k `reduce_kernel` IRLB 4.5 s (about 31 ms per matvec); current
  `correct_batch_effect` 0.43 s (q=25), 0.66 s (q=128), 1.09 s grouped.
- Estimated from matvecs, not run in C++ [A]: 25k exact correction 5-19 s in memory.
- `BASELINE.md` (P0) at 4 threads [P]: 200k `reduce_kernel` 48 s (IRLB), 68 s backed (4.9 s per
  pass). Vanilla correction at 200k was 23 s at P0 and is about 8x faster since P3 [P: P7.1], so
  about 3 s today.
- Extrapolated linearly [A]: 200k correction about 55-200 s (IRLB) or 60-70 s backed, against about
  3 s. At 1M backed, about 24 s per pass: kernel about 5.7 min (unchanged), correction about 5 min
  against about 50 s today, about 2.5 min once P8.10 reaches 6 passes. At 1M in memory with IRLB:
  kernel about 4 min, correction about 4-16 min against about 15 s.

Memory: the operator adds `A` and `C` (genes x p; 31 MB at p=130), independent of the cell count. Nothing
new is stored. The stored `B` (cells x p) is unchanged from today: 1 GB at 1M cells and q=128, 4 GB at
q=500 [P: P7.1]. It is no longer needed to compute anything (open decision 3).

## 6. Other consumers

- **`smooth_kernel` (`kernel.py:397-398`) and PCA imputation (`imputation.py:192-205`).** They recover
  `S` from the reduction with `perturbed_svd(U, sigma, S_r/sigma, -A, B)`. With today's reduction this
  returns exactly `S_k`, because `M - B A' = S_k`: the current design is self-consistent for this one
  consumer. From an exact `K_k` the reversal returns the top k of `S - R_K`: sigma within 3.4e-4 of
  exact `S` on 25k (today 2.3e-5) and 1.8e-3 on synth (today 1.3e-3), gene subspace capture at least
  0.9998 [M: `p6_consumers.py`]. No code change; a small T3 change. Not worth a second SVD of `S`.
- **P7.4** (reverse only the kernel columns of a corrected reduction): for an exact corrected reduction
  `K_c - B_kernel A_kernel' = S (I - Z Z')`, the corrected uncentered matrix, because
  `A_kernel' (I - Z Z') = A_kernel'` [A]. The intent of P7.4 becomes exact algebra.
- **`precomputed_svd`:** section 2. `kernel_method = "brand"` in the params marks these reductions.
- **Rounding (`applyKernelPostSVD:154-157`).** Kept exactly where it is, applied to the solver's `U`.
  Corrections stay unrounded as today [C] and no longer consume the rounded `S_r` (open decision 4).
- **Stored `A`, `B`, `U`, `sigma`.** Same keys, shapes and meaning. The documented invariant (`sigma`,
  `S_r / sigma`, `U` are the top-k SVD of `S + B A'`) becomes true; today it fails for the last column.
- **Files written by older versions.** A correction reads only `A`, which the old code wrote correctly,
  so correcting an old reduction gives the exact result. The old uncorrected reduction itself keeps its
  spurious last column until `reduce_kernel` is rerun; detect it by the missing `kernel_method` key.
- **R.** `C_reduceKernel*` reaches `reduceKernel<T>` and `C_orthogonalize*` reach the field shims [C:
  grep]; R's `r_reduction.R:157` reversal behaves as `smooth_kernel`. The shims can either follow the
  new core or stay on the retained Brand functions (open decision 2). R's default k=50 does not avoid
  the problem: the mechanism does not depend on k [A].
- **CUDA.** The wrapper calls the inner operator's block products, so a device backend (P4.5 product
  backend) is used unchanged; the gene-side term is two small dense products that can run on either
  side. Brand's host-side small SVD leaves the hot path [A].

## 7. API and defaults

- **No new user parameters.** `reduce_kernel` always uses the operator. `correct_batch_effect` and
  `correct_basal_expression` reuse the solver recorded for the reduction they correct:
  `uns[f"{reduction_key}_params"]["svd_algorithm"]`, falling back to the standard selection
  (`_select_svd_algorithm_inmemory` / `_backed`) when absent or when the reduction was precomputed.
- **Metadata** (additions only): `reduce_kernel` params gain `kernel_method` (`"operator"` or `"brand"`),
  `seed`, `max_iter`. Corrected params gain `kernel_method`, `svd_algorithm`, `svd_algorithm_name` and
  the slice-B diagnostics (`svd_converged`, `svd_n_restarts`, `svd_n_matvec`).
- **Warnings:** (1) `precomputed_svd` with exactly `n_components` components; (2) a correction whose
  solver did not converge (existing `_warn_if_not_converged`); (3) one note when a correction is applied
  to a reduction without `kernel_method`, saying the uncorrected reduction predates the fix.
- **C++ signatures:** `orthogonalize_core_` and the public `orthogonalize*` entry points gain
  `(int svd_alg, int max_it, int seed)`; in P7.1 these go into the call next to `CorrectionSpec`.
  `reduceKernel_*` signatures do not change.
- No `exact=`, no `reduction_headroom`, no `n_components_computed`.

## 8. Sequencing

- **P4, new slice E (can land before slices C and D).** `GeneSideOperator`, `reduceKernel_*` through
  `runSVD_Operator`, `finalizeKernelReduction`, metadata. It needs nothing from P4.5: both solvers
  already take a `MatrixOperator`. When slice C lands, its driver receives the wrapped operator; when
  P4.6 lands, the inner operator gets faster underneath. Tier: **T3** for every reduction (the last
  column is replaced; the others move by up to 1.3e-3 in sigma [M]); recapture goldens once.
  Landing it before slice C means the in-memory kernel path switches from the templated solvers to the
  operator overloads one slice earlier than planned; measure that switch (not verified here).
- **P7.1.** The single orthogonalization core is written directly on the operator: build `Z`, run the
  SVD, append history. It no longer needs P4.9's headroom items (`P7_*.md:67-71` can be deleted).
  Tier: **T3** for corrected reductions. Can land as soon as slice E is in; before P7.1 the same change
  fits in `orthogonalize_core_` as it stands.
- **P7.4, `smooth_kernel`.** No code change; re-baseline at T3 with the section 9 threshold.
- **P8.10.** The extra passes fold into the solver, because `G` is gene-side and can be applied after
  a product [A: design, not prototyped]:
  - the first pass (transposed, or the transposed half of a fused pass) computes `S' [Y, 1, D]`: the
    sketch, the column sums (so `a1`) and, for a correction, `Z_raw = S'D`. Applying `G'` afterwards
    turns `S'Y` into `K'Y`, a valid range sketch. Today the first product is forward when cells >=
    genes (`svd_halko.cpp:141-144`), so the order changes (P8.10 is already T3);
  - any later forward product carries `[a1, 1]` or `Z` as extra columns and returns `B`.

  This removes the 2 extra passes (14 to 12) without fusion, and the target of 6 then holds for the
  kernel and for a correction. Specify P8.10's `FirstPassExtras` this way.
- **D6** is decided after slice E, on the exact operator, with the section 4 table.
- **R / X.2:** log the behaviour change in `src/libactionet/TODO.md`.

## 9. Tests and acceptance

Oracle: dense SVD of `S + B A'` on synthetic fixtures (`tests/core_cleanup/harness.py`); for 25k the
Gram oracle in `common.py:exact_from_gram`. Use sorted sigma; never compare single vectors at the cut.

| Test | Threshold | Evidence it is reachable |
|---|---|---|
| `B == S C` for kernel, corrected and stacked histories | 1e-12 relative | 1.2e-16 to 5.4e-16 [M] |
| operator adjoint and block products against dense `S + B A'` | 1e-12 | exact algebra [A] |
| kernel sigma, IRLB, all k components | 1e-6 relative | 5e-9 (25k), 2e-8 (synth [B]) |
| no spurious component (IRLB): each gene vector's share in the exact top-(k+30) | at least 0.99 | today 0.00002 for the last, 0.9998 for the other 29 [M]; not measured on the new path [A] |
| corrected sigma, IRLB, fixtures with a clear gap at k | 1e-6 | 7e-8, 3e-8 [M]; 2e-9 [B] |
| corrected sigma, IRLB, any fixture (near-degenerate cut allowed) | 1e-4 | 4.7e-5 worst (25k grouped) [M] |
| `norm(Z' v_j)` for every corrected component, both solvers | 1e-10 | 4.4e-15 [M]; today 0.9995-1.0 for 4 columns |
| batch R^2 of corrected columns, vanilla, max | 0.01 (25k), 1e-3 (synth) | 0.0021, 0.0001 [M]; today 0.42, 0.75 |
| stacked corrections: both orders agree in sigma | 1e-6 | 3.3e-15 on the exact matrices [M] |
| correction of an old-format reduction equals correction of a new one | 1e-6 in sigma | only `A` is read [C] |
| Halko, today's setting, on the operator: worst / mean sigma error | 12% / 2.5% | 5.1-10.9% / 0.6-2.0% [M] |
| Halko sigma never above exact | 1e-10 relative | property of the projection [A] |
| `smooth_kernel` recovered sigma against exact `S` | 5e-3 | 3.4e-4 (25k), 1.8e-3 (synth) [M] |
| `reduce_kernel` IRLB matvecs against plain `S` at the same k, 25k | at most 1.25x | 1.10x [M] |

- Do not use the harness default at k=30 for matvec or per-vector assertions: `sigma_30` and `sigma_31`
  of `K` differ by 2.7e-4 and matvecs vary 298-1404 with the seed [M]. Use k=29 (1% gap) or a planted
  spectrum.
- P4.9's third test ("no component below 0.5x its neighbour") is weaker than the leak and batch-R^2
  tests and can be dropped.
- Downstream ACTION output is T3 and is not an acceptance criterion (brief: ARI 0.67-0.77 across k).

## 10. Rejected alternatives

1. **Headroom for corrections (P4.9 option 1).** It converges slowly and fails with many batches,
   because the error term `-(R Z) Z'` depends on the batch mass in the tail beyond `k + h` [M:
   `p2_headroom.py`, `h` = extra components beyond the kernel's own 2]:

   | | h=0 | h=10 | h=30 | h=68 |
   |---|---|---|---|---|
   | 25k vanilla, q=25: worst (components > 5% / > 1%) | 30% (9 / 18) | 5.0% (0 / 16) | 3.1% (0 / 11) | 2.6% (0 / 11) |
   | 25kp130, q=128 | 27% (10 / 27) | 6.4% (1 / 27) | 3.7% (0 / 25) | 3.2% (0 / 21) |
   | synth120, q=119 | 11% (29 / 30) | 12.6% (28 / 30) | 10.9% (21 / 30) | 5.9% (3 / 30) |

   Residual batch R^2 (max) on 25k vanilla is 0.047 at h=10 and 0.014 at h=68, against 0.0021 exact.
   It also needs `cells x (k+h)` and `genes x (k+h)` side arrays, three metadata keys, a warning rule,
   and a more expensive kernel SVD (25k IRLB: 220 matvecs at k=40 against 158 for the operator at k=30).
   Grouped designs reach q=500 [P], far beyond any headroom.
2. **Headroom plus one Rayleigh-Ritz pass** (my variant: project the stored `k+h` gene loadings off `Z`,
   one block product with the true operator, small SVD) [M: `p5_warm.py`]. At h=10, one pass: 0.85%
   (25k, q=25), 1.3% (q=128), 4.1% (synth120); two passes: 0.43%, 0.9%, 2.65%. From Halko-quality
   loadings: 4.9-5.7%. It is 4-15x cheaper than an exact correction and much better than option 1, but it
   is approximate, needs stored headroom loadings, and adds a second code path. **This is the fallback I
   would choose if the exact correction cost is ruled unacceptable for backed data.**
3. **Warm-started solvers without headroom** [M: `p5_warm.py`]. Block Krylov from the existing k
   loadings, 8 passes: 0.8-1.9% (exact loadings), 0.04-0.96% (Halko loadings); 6 passes: 0.4-3.4%;
   a cold start with the same 8 passes gives 2.5-7.3%. Not cheaper than cold IRLB in matvecs (330
   against 172-620 for 1e-7) and a new solver. Worth revisiting only if D6 adopts block Krylov. Warm
   subspace iteration is worse (4% after 8 passes).
4. **Document only (option 3).** Rejected: the affected columns carry sign-flipped batch effect.
5. **An `exact=True` opt-in.** Rejected: correctness behind a flag, and two behaviours to test forever.
6. **Cell-side operator `S + B A'` (P4.9's `PerturbedOperator`).** Correct, but it needs `B` before the
   SVD (a pass up front), keeps `cells x p` in memory during the solve, and does not compose with the
   fused `normal_matmat`. The gene-side form has none of these costs.
7. **Gene Gram eigen-solver** (`eigh` of `G'(S'S)G`). Exact and fast at 15k genes, but it is a third
   algorithm, needs `genes^2` memory and squares the condition number. Kept as the test oracle only.

**What would change my mind:** a C++ measurement at 200k+ showing the operator IRLB needs several times
more matvecs than at 25k; a maintainer budget for corrections below one kernel SVD (then alternative 2
for backed input); or a requirement that R output stays unchanged (then the Brand path lives longer).

## Implementation plan

1. **Slice E1 (P4, C++).** `gene_side_operator.hpp` + `geneSideC`; unit tests for products, adjoint and
   `B == S C`. No behaviour change. T0.
2. **Slice E2 (P4).** `reduceKernel_Operator` and `reduceKernel_InMemory<T>` on the operator;
   `finalizeKernelReduction`; Brand kept for `reduceKernelFromSVD*` with the truncation rule and warning;
   `kernel_method`, `seed`, `max_iter` in `kernel.py` params. Kernel tests of section 9. T3; recapture
   goldens. Measure in-memory wall time against the templated path before merging.
3. **Slice E3 (P7.1 or directly in `orthogonalize_core_`).** Corrections on the operator; solver
   arguments through `wp_decomposition.cpp` and `batch_correction.py` (read from the reduction's params);
   diagnostics in corrected params; correction tests of section 9, including stacked and old-format
   fixtures. T3. Delete `svd_from_reduction_` and `prior_from_reduction_` if the R shims follow.
4. **Slice E4 (P7.4, docs).** Re-baseline `smooth_kernel` and PCA imputation; update `DECISIONS.md`
   ("Batch correction": exact re-SVD instead of the Brand update) and `src/libactionet/TODO.md`.
5. **P8.10.** Transposed first pass with extra columns, forward-pass side outputs for `B`, fused
   `normal_matmat` through the wrapper; record pass counts for the kernel and for a correction.
6. **D6.** Decide Halko settings on the exact operator (section 4), block Krylov included.

## Open decisions for the maintainer

1. Accept an exact re-SVD for every correction (1.1-4 kernel SVDs in memory; 12-14 passes backed, about
   6 after P8.10), or take alternative 2 (headroom loadings plus one pass, about 1-4% error) for backed
   input.
2. R: switch the field shims to the new core now (my preference: it is a bug fix), or keep them on the
   retained Brand functions until the R package opts in.
3. Keep writing the correction columns of `B` (`cells x q`, nothing reads them, one pass and up to 4 GB
   at 1M cells and q=500), or store only the kernel columns.
4. Rounding: keep today's split (kernel output rounded, corrected output not) or make it uniform.
5. `precomputed_svd`: warn at exactly k and truncate when more is supplied (proposed), or require extra
   components.
6. Whether `correct_*` should expose `svd_algorithm` / `seed`, or silently inherit (proposed).
7. D6, separately: oversampling, more iterations, or block Krylov.

## Not verified

- No C++ was built. Exactness numbers come from the library's IRLB and Halko on dense copies of the same
  matrices and from Python prototypes of the operator. In-memory operator-overload speed against the
  templated solvers, and all wall times of the new correction path, are estimates.
- Nothing above 25k was run (the optional 50k check was not used); 200k and 1M figures are linear
  extrapolations of `BASELINE.md` with 25k matvec counts. The backed path was not run by me.
- Basal correction was measured only on the synthetic stacked case. `decorrelate_from_reduction` and
  lazy transforms were not examined. R behaviour was read by grep only. CUDA is a design argument.
- Block Krylov numbers are from a Householder-QR prototype, not CholeskyQR2, and not at scale. The
  pass-folding scheme of section 8 (P8.10) is a design and was not prototyped.
- No downstream (ACTION, network, clustering) effect was measured, by the brief's rule.
