# D14: solve the filtered matrix, not the previous embedding
**[A]** Approve a direct rank-k solve for the kernel and every nonzero correction, including backed.
Apply the filters on the gene side; keep A/B for compatibility. No stored spare rank or `exact` flag.
**[M]** On 25k, IRLB worst relative error fell from 71.93% to 5.32e-9 (kernel) and 29.99% to 6.91e-8 (26 samples).
The two solves took 158 + 396 products. A single rank-55 kernel cost 670 and Brand still erred by 3.17%.
**[M]** Backed Halko costs 12 solver scans per solve and still errs by 5.76% / 9.54% at seed 0.
**[A]** The main risk is paying another solve per correction, especially on disk. Keep D6 separate.
**[C/A]** Changing the mandated Brand correction needs explicit approval. Preserve the old R field APIs.

## Evidence and reproduction
Labels apply through a paragraph/list unless overridden: **[M]** measured here, **[C]** read in code
or project decisions (including direct algebra from those definitions), **[B]** brief, **[A]** proposal,
assumption or extrapolation. Times are indicative single runs on a shared Mac, not default-selection evidence.

**[M]** Parent `1db9a77`, core `ba12578`; the installed extension reports dirty build hashes
`03c43cb`/`1dc47da`, but returns slice-B diagnostics. I used the existing extension for current Python
calls and the existing Release static archive for a separate C++ `MatrixOperator` prototype. No rebuild
of either. `probe.cpp` wraps `SparseMatrixOperator` on CSR buffers or `BackedSparseMatrixOperator`
on the read-only file, counts actual product calls, and invokes `runSVD_Operator` unchanged.
This measures the P3 product path intended for P4.D, not today's serial `sp_mat` binding.

**[M]** Reproduce from repo root, with the existing local build, in `d=data/_p4_scratch/p49_astra`:

```bash
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4
d=data/_p4_scratch/p49_astra
bash "$d/compile.sh"
.venv/bin/python -B "$d/reference.py"
for mode in main disk tune; do .venv/bin/python -B "$d/bench.py" "$mode"; done
for s in secondary checks residual; do .venv/bin/python -B "$d/$s.py"; done
```

**[M]** See corresponding `*.log` (bench uses mode names), plus raw `*.npz` factors. `reference.py`
uses the prescribed normalized 1200×1000 harness fixture and shared 25000×14764 CSR (64,406,679 nnz).
K = centered; C = vanilla corrected (`batch` or `Sample_ID`). ARPACK on additive `S+B Aᵀ`
from installed reductions, k=31, `ncv=95,tol=1e-12`, compare first 30. Largest two-sided reference
residual divided by σ31 < 9e-14. A reference, not proof of exactness. Worst error means
`max_i |σ_i/σ_i,ref − 1|`; `mincos` is the smallest singular value of the overlap of the top-30
gene bases; `cell_min` is its cell analogue. Compare subspaces rather than paired signs.

## 1. What fails
**[C]** Let S be m cells × n genes, `a=normalize(Sᵀ1_m)`, `e=1_n/√n`, `P_x=I−xxᵀ`.
`src/libactionet/src/action/reduce_kernel.cpp::assemblePerturbationFromMeansAndProjection`
stores `A₀=[a,1_n]`, `B₀=[−Sa,−S P_a e/√n]`. Consequently

`K = S P_a P_e = S + B₀ A₀ᵀ`.

**[C]** This is ordered centering, **not** the orthogonal projector off `[a,e]`. `K e=0` and
`1_mᵀ K=0`, but generally `K a ≠ 0`. **[M]** `||K a||` was 42.49 / 301.54 (`secondary.log`).
**[C]** `svd_main.cpp::perturbedSVD` does see *some* information from S via B. Even with
perfect orthonormal factors it diagonalizes `S_h + B₀ A₀ᵀ` then truncates. The missing matrix is
`S−S_h`, not a missing slot one can infer from the old σ's. The update is not `S_h P_a P_e` either.

**[C]** With prior target T and orthonormal new gene basis Z perpendicular to `[A_prior,1_n]`,
`T Z = S Z`, hence `T_new = T − S Z Zᵀ = T P_Z`. The left-sided projection in P4.9 is wrong.
Brand on an ideal `T_h` instead gives `T_h P_Z − (T−T_h) Z Zᵀ`. The second term can put
removed gene directions back into the retained factors. Its left and right spaces are orthogonal
to those of the first term. Even when the second term falls below the cutoff, `T_h P_Z` is
missing `(T−T_h)P_Z`. Interlacing bounds singular values; it does not recover directions.

**[M]** Counterexample (`secondary.py`): T = diag(10,8,7), k=1, h=2, `Z=(√.3,0,√.7)ᵀ`.
Brand with exact h=k+rank returns 8.3666 vs true 9.2033. On 25k, `||Zᵀ V30||₂` was ≈1
after today's IRLB correction vs 1.14e-5 direct (`reference.log`, `main.log`). On 130
pseudo-donors only 11 values erred by >5%, not 129. Rank is not a count of bad components.

**[M]** The brief's error/count pattern reproduces. P4.9's older absolute values are not the
specified fixture's current values: legacy vs reference σ30 = 41.83 vs 126.47 and 74.44 vs 265.18.
`σ1 sin(angle)` was 29.31 and 767.05, not a useful prediction. First-29 worst errors were
4.88e-4 / 1.25e-3, not <1e-4. Raw IRLB k+2 then Brand still missed by 4.32e-4 / 1.19e-3
across 30; the latter σ30 was 265.114. **[C]** There is no identity with the old k+1 vector.
`src/actionet/pipeline.py::run_actionet` consumes a supplied reduction via `run_action`,
which raises if absent. It does not automatically reduce or correct multi-sample inputs.

## 2–3. Kernel and corrections
**[A]** New typed Python-facing C++ path, common to dense, sparse and backed. Compute existing
terms before solving, validate the zero-mean guard, and use one `GeneFilteredOperator` borrowing
the base operator and immutable `a, Z_all` for the solve. `Z_all` concatenates correction blocks,
not the two centering columns. Let `F=P_a P_e P_Zall`. For vectors and blocks:

- forward: copy gene input, subtract `Z_all(Z_allᵀX)`, subtract each column's mean over genes,
  subtract `a(aᵀX)`, then `S.mat{vec,mat}`. Skip Z for K.
- adjoint: `S.rmat{vec,mat}` first, then a, e, Z in that order. No dense K, n×n projector,
  m×m projector or m×rank update on each multiply. Respect fixed-output aliases in IRLB.
- `normal_matmat(P,Y,W)`: delegate to `S.normal_matmat(FP,Y,W)` then `W←FᵀW`. This works
  because the filter is on the right. Until fusion, the inherited two-call implementation suffices.
- Call `runSVD_Operator` once on the result; **do not** call `applyKernelPostSVD` again.
  Split out a finalizer taking already oriented factors, history and diagnostics. Keep raw
  `run_svd` unchanged. Preserve the `ExecutionPolicy`, cancellation, safe OpenMP, held-view/GIL
  lifetimes and moved results. CUDA eventually implements F and Fᵀ on device at P4.5's product
  boundary (host sketch, streamed data blocks, no CPU product upload).

**[A/C]** In `orthogonalization.cpp::orthogonalize_core_` keep `prior_gene_basis_` and
`correction_basis_` with the existing two projections, relative rank test 1e-10 against raw
scale, reprojection and normalization. Change only the solver for the new typed entry.

- Vanilla: `Z_raw=SᵀD` for one-hots; explicit design uses the same product. Grouped: preserve
  `_batch_design`'s groups, merges, strata, confounding warning, within-group centering, depth
  and opt-in decorrelation. Use P7.1 group sums:
  `SᵀD=SᵀD_batch−(SᵀD_group)P`; if decorrelating, subtract `(SᵀQ)(QᵀD)` where Q uses the
  current pivoted QR of `[1_m,B_prior]`. Compute `QᵀD` by group sums too. Keep `groups="auto"`
  and merges using the **visible prior embedding**. A changed embedding may change the design.
- Basal: one gene-indicator column for the resolved set, not one direction per gene. No design scan.
  Append `A_new=Z`, `B_new=−SZ` to the history, solve with all Z, and store each block's
  kind/start/length per P7.1. Do not re-derive prior groups. A rank-zero correction returns
  the prior unchanged (record no new solve); repeated directions must not consume rank.
- For hundreds of donors no k+r solve or dense one-hot. Keep tall B for compatibility and
  decorrelation. Fill into final storage from row blocks or budgeted column tiles; count extra
  scans if tiled. Avoid copying B into `prior_buf` and back, and avoid coercing all prior arrays to
  C order in `_load_reduction_state`. Check bytes before allocation; fail clearly if the history
  itself exceeds budget. A compact history would be a separate format change.

**[M]** `bench.py main`, default solvers, identical fixed histories as additive reference:

- Synthetic K/C direct IRLB: 1404/396 products, errors 2.29e-8 / 1.89e-9; legacy
  66.93% / 69.75%. Grouped `cell_type × region`, basal first 50 genes, grouped then basal:
  396/620/592 products, errors 2.96e-9 / 1.21e-8 / 7.78e-9. Direct Halko worst ≤5.09%
  over all five. This freezes grouping; not a rerun of auto-group inference.
- 25k K/C direct IRLB: 158/396 products, 5.32e-9 / 6.91e-8, `cell_min` ≥0.999976.
  Split each sample randomly five ways (seed 9): 130 levels, rank 129. IRLB 396 products,
  4.37e-8, `cell_min` 0.999978; Halko 9.34%, legacy IRLB 26.63%. This tests rank and
  work, **not** independent donor biology.

## 4. Halko is a separate approximation
**[C]** `svd_main.cpp::default_max_it` and `svd_halko.cpp::finish_halko`: q=5, ℓ=k+2,
`2(q+1)ℓ=384` vector-equivalent products in 12 block scans. `converged=True` is completion,
not a residual guarantee. Keep auto IRLB for sparse memory, Halko for dense and all backed;
honor explicit choices. Do not call the new mode “exact”.

**[M]** Actual backed CSR (`checks.py`, `bench.py disk`), k=30, seed 0:

- Current K/C: 71.69% / 28.81%, 2 / 12 values >5% off. New: 5.76% / 9.54%, 1 / 5 >5%.
  New `cell_min` 0.522 / 0.111, mean squared cell cosines 0.945 / 0.877. Using identical
  A, backed vs P3 CSR gave bitwise equal σ and gene factors. Independently built correction
  A/B can rotate or flip together (`checks.log`); test products/subspaces, not raw columns.
- CSR seeds 0,1,42: worst ranges 5.76–9.80% / 8.79–10.41%. `bench.py tune` uses
  rank `30+p−2`, then slices 30, i.e. the same sketch and powers as oversampling p.
  At seed 0, p=5/10/20, q=5: K 3.90/3.64/2.19%, C 8.44/6.39/4.76%;
  420/480/600 products, still 12 scans. p=2,q=10: 0.68/2.26%, 704 products, 22 scans.
  p=10,q=10: 0.18/0.62%, 880 products, 22 scans; synthetic 0.78/0.88% but K
  `cell_min` only 0.074. A small gap can hide bad directions even with good σ.

**[A]** D14 removes truncation, not randomized-solver error. Keep defaults; document `max_iter`
for accuracy, or explicit IRLB with a scan warning. Evaluate D6 independently across tiers,
seeds, gaps, wall/RSS; p=10 alone does not meet a 5% C target. D5 needs the separate ≥10%
wall gate and approval. **[B]** No downstream quality inference given k sensitivity.

## 5. Costs and P8
**[M]** `main.log` solve-only, already-built history, 25k P3 CSR, four threads. IRLB raw/K/C
2.06/2.27/5.77 s; Halko K/C 1.00/1.01 s. Current installed sparse IRLB reduction/correction
4.40/0.43 s including setup (`reference.log`); not a same-backend speed comparison.
Raw/K IRLB synthetic took 200/1404 products, 0.028/0.186 s. K σ30/31 = 126.466/126.432:
the “essentially free” claim is unsafe. `checks.log` backed K/C old 7.08/1.00 s including
setup vs new 6.71/6.69 s **excluding** setup, no persistence. Backed IRLB one iteration
rank-129 correction: 74 scans, 15.71 s, unconverged (`residual.log`).

**[C/A]** Count logical traversals, not physical reads; exclude lazy scale creation, decompression,
metadata, validation and atomic rewrites. IRLB has one scan per vector; default limit 1000
outer iterations. K setup: one `Sᵀ1`, one `S[a,1]` (3 vector products, 2 scans). Vanilla setup:
one label scan or 26-column dense adjoint, one `SZ` width 25. Basal one `SZ`; grouped
two label scans unless combined, extras for continuous/design QR products, plus `SZ`.
Keep these out of `svd_n_matvec`. Thus on 25k:

- IRLB K+C = 160+398 logical traversals if the measured counts hold (today 146+2).
  Backed at 15.71/74 s per scan would be ~118 s, **not measured to convergence**.
- Backed Halko K+C = 14+14 vs 14+2 now; each further nonzero basal adds 13. Estimate ~15 s
  total new at 25k including plain setup. A future combined direct request with a fixed design
  and no need to retain the parent could skip the initial solve, not when groups depend on it.
- Extra filtering work `O(n(r+2)ℓ)` per block, plus `O(nnz·ℓ)` sparse or `O(mnℓ)` dense;
  `SZ` costs `O(nnz·r_new)` sparse. Dense multithreaded BLAS or backed dense slabs use the
  same scan counts for a given solver trace, not the same seconds.

**[M/A]** High-water RSS, decimal MB: current memory Python process 2,189 after C, P3 test
process 1,212 through C, disk-only `checks.py` 215 loaded / 1,424 peak including old and new.
These are cumulative, not isolated deltas. At fixed density per row, widths, bandwidth and
iteration counts, 1M is 40×: ~2.58B nnz, ~31 GB f64+i32 payload with 64-bit offsets
(~41 GB if both indices widen); ~0.87 TB streamed over 28 scans before caches at 31 GB/scan.
Illustrative solve times: memory IRLB K+C ~322 s, memory Halko ~80 s, backed Halko ~535 s,
backed IRLB ~79 min; not predictions for different spectra, storage or page cache.
Dense f64 25k/1M at this n: 2.95/118 GB input. No extra copy of this matrix.

**[C/A]** f64 costs: one m×30 array 6/240 MB, m×32 6.4/256 MB. IRLB's four main
`svdIRLB_core` basis buffers `16(m+n)(k+7)` bytes ≈24/601 MB before outputs. Halko
needs several blocks, order `8(m+n)ℓ` per pair plus QR/SVD workspace and backed chunks.
At rank 129, cumulative m×131 B alone 26.2 MB / 1.048 GB, plus n×131 A ≈15.5 MB.
Each persisted child duplicates history. One additional 25-column spare basis on both axes
would add 8/203 MB per reduction if stored unrounded with no duplication of visible factors.

**[A]** P8.10: `a` depends on the complete first scan. A naive same-pass `Sa` side output is
not available on streamed CSR. For tall CSR (also row-slab dense), first get a; then q+1
pairs `Y=T P`, `W=TᵀY` via the normal override, accumulating B on the first pair using
extra RHS `[a,1]` (or new Z for correction). Between pairs orthonormalize W. At the last
pair use `Y=QR`, `TᵀQ=W R⁻¹` by triangular solve. Check conditioning and rank; fall back
to an explicit adjoint on Q or stable unfused iteration, logging real scans. This is **7**
K scans, not 6, with one stats scan; 6 solver scans alone. Vanilla correction similarly 7
if B piggybacks. Even without fusion, B can piggyback on a forward block after stats.

**[M]** `secondary.py` tested this algebra, not streaming, with a common NumPy sketch, both
fixtures K/C: fused vs half-step QR worst relative σ difference <6e-15, max gene angle
<3e-13 rad. **[A]** Not enough for the P8 default. CSC cannot generally fuse `SᵀS` column
chunks this way. For wide CSC mirror using `T Tᵀ = SSᵀ − LLᵀ` where
`L=[Sa,S P_a e,S Z]` is available from B with the second column rescaled. Apply
`Fᵀ` to get `TᵀP` separately. Otherwise fall back to unfused, especially for mismatched
orientation. Gate on P8's 1e-6 σ / 1e-4 rad, downstream decisions, wall and memory.

## 6–7. API, storage and consumers
**[A]** No public headroom or mode knob. Add trailing `svd_algorithm="auto", max_iter=0, seed=0`
to both correction functions for the new solve. Resolve on current storage exactly as reduction;
do not silently inherit an in-memory IRLB choice on a reopened backed file. Document independent
choices. Keep P4.2 diagnostics and warnings, backend, resolved k, layer, lazy provenance,
record seed/max_iter and P7 `n_kernel_perturbation_cols=2`, correction history/rank and parent.
One `svd_target` key (`filtered`, `precomputed_brand`, `unchanged`) distinguishes semantics.
Mark skipped solves as such, omit fresh diagnostics, don't copy a fake convergence result.
Warn on explicit backed IRLB about scans. No per-run randomized accuracy warning.

**[A/C]** Validate shapes, finite factors, layer and transform (including pre/post P8 log semantics),
source shape and ordered axes; metadata fingerprints alone cannot detect all same-shape edits.
Require unchanged source. Reject mismatches, backed views, or missing/inconsistent history before
re-solving. For old files without layer/history metadata, warn once, walk `original_reduction`
with cycle detection, verify first two columns and `−SZ` against the supplied source plus
orthogonality/centering; rebuild root terms and compare by blocks, allowing extra scans.
If uncertain require re-reduction/reapplication rather than silently assuming legacy deflations
are orthogonal. Do not rewrite older files on read. Preserve existing atomic persistence.

**[A]** Keep `obsm[key]=U_cell diag(σ)`, `varm[key_U]=V_gene`, `uns` σ, gene A and cell B.
For **new direct** solves store unrounded scores; this separate T3 detail needs approval.
`applyKernelPostSVD` currently rounds cell vectors at `0.01/√m`; `svd_from_reduction_` divides
by σ, which cannot undo rounding. **[M]** Rounded direct synthetic IRLB Gram max defect 4.25e-4;
Brand reversal on those factors had 1.94e-4 σ error even vs the explicitly reconstructed
rounded target (`secondary.log`). **[A]** If retaining root rounding, never use it to re-solve;
factor the rounded product via QR + small SVD before reversal under separate approval.
Do not add a second cell basis. Validate small dimensions/solver clamps and finite output;
reject all-zero filtered problems clearly, guard initial/restart division by zero in IRLB,
and handle null σ in smoothing by factoring only supported modes, never dividing by zero.

**[C/A]** `kernel.py::reduce_kernel_from_svd` infers width; `reduce_kernel(precomputed_svd=…)`
currently passes all supplied columns regardless of `n_components`. Preserve that shortcut
and actual width in resolved metadata, validate u/d/v, warn for truncated raw input that this
is Brand on supplied factors, no solver diagnostics. Do not ignore the input or promise spare
rank is sufficient. Subsequent nonzero correction can use the full source. Keep R/precomputed
legacy assembly and rounding. `wr_action.cpp` uses `reduceKernel<T>`; `wr_decomposition.cpp`
uses field orthogonalization, raw SVD and `perturbedSVD`, not `reduceKernelFromSVD(svd,A,B)`.
Route field shims explicitly to legacy logic before changing typed dispatch. Log in core TODO.
R `r_reduction.R::smoothKernel` reverses all and may overwrite `_U`; `batch_correct.R` uses
`slot_U_suffix` etc., not Python's `slot_suffix_U`. Coordinate metadata, key lookup and
opt-in together; don't assume cross-reader parity or change R without its maintainer.

**[C/A]** P7.4: `smooth_kernel` operates transposed. Reverse only `−A₀,B₀`, not correction
columns. This produces `trunc_k(T_k−B₀A₀ᵀ)`, **not** the exact raw corrected SVD; no new
source scans. Keep full reversal for uncorrected inputs, unchanged results on the same valid
input. For ambiguous historical smoothing follow P7.4's warned fallback. PCA in
`network/imputation.py` must use `SVD_out["u"]` with diffused scaled H; compare pre-clip
reconstruction, then separately test current per-feature rescaling and clipping.

**[M]** P7.4's proposed relative batch R² gate is unsafe. On the grouped test fixture with
vanilla donor correction and a symmetric binary 20-NN graph from direct IRLB scores
(`checks.py`), centered score energy explained by batch indicators was 0.000226 before,
0.00339 after reversing two terms and 0.108 after diffusion. Yet gene leakage after reversing
two was 2.06e-7 vs 0.999 reversing all. On 25k before diffusion R² rose 0.000122→0.0126
even with correct reversal (`secondary.log`). **[A]** Restoring depth and diffusing both
change R². Test against an explicit truncated reversal + same diffusion, use gene leakage
and a negative control; report mixing separately, do not promise invariance.

## Rejected alternatives and what would change the choice
**[M]** P4.9 hybrid, giving Brand **unrounded** projected K factors (`main.log`):
IRLB h=35/40/55 cost 210/220/670 products and gave worst C errors 15.83/4.86/3.17%,
`cell_min` 0.221/0.688/0.738. At h=55 the spare rank covers the entire correction and
costs more than 158+396. At h=40 rank-129 C still errs by 6.62%. Halko h=40/55 took
504/684 products and C missed by 9.97/6.58%. Synthetic IRLB h=32 actually cost **less**
than h=30 (372 vs 1404) but Brand C still missed by 6.69e-4. No linear cost or accuracy rule.

**[A]** Reject document-only, rank-based warnings as a guarantee, and hidden switching.
Reconsider optional preview/reuse only with repeated-correction workloads, a validated
error criterion and explicit approximation semantics. For D6 investigate retaining earlier
power blocks, not just widening. **[M]** Exploratory `secondary.py` retained the last three
`Y,TᵀY` pairs, rank-revealing SVD on scaled stacked Y and recombination of adjoints:
25k C 9.04→1.14% on that NumPy sketch with no extra solver products. **[A]** More
workspace, near-dependent blocks and changed algorithm semantics need a separate decision.

## Acceptance and slice-by-slice plan
**[A]** Put the following gates on fixed fixtures, not arbitrary spectra:

1. Operator forward, adjoint and normal vs explicit additive dense oracle including wide,
   tall, rank-deficient, chained and repeated designs: relative Frobenius ≤1e-10 at ordinary
   scale. Check `ZᵀZ`, `A_priorᵀZ`, `B_new+SZ` to 1e-10, allow basis rotations.
2. IRLB k=30 seed 0 K/C and rank-129: worst σ ≤1e-6, both minimum cosines ≥0.999,
   max per-vector two-sided residual / σ1 ≤2e-5 and leakage ≤5e-5. For both solvers
   orthogonality and `||UᵀTV−diag(σ)||₂/σ1` ≤1e-10. **[M]** `residual.log`: worst IRLB
   residual 9.03e-6 or less, both solvers' Gram and Ritz defects <2e-14.
3. **[A]** Unfused Halko vs same-seed explicit solver on dense small data and across
   CSR/CSC/backed: P4.5 T2 1e-10 σ, 1e-8 rad on separated spectra. Seed-0 regression
   ceilings against ARPACK: synthetic 6%, 25k K 7%, C/many 11%; measure subspace overlap
   and seed spread. No cross-k T2 requirement: changed sketch and IRLB stopping differ.
4. Test rank zero, zero mean, tiny/degenerate scales, `max_iter=1`, legacy/precomputed,
   wrong layer, lazy transform, persistence/reopen/subset, cancellation and memory limits.
   P7.4 explicit oracle plus leakage <5e-5 on the tested fixture. R smoke tests on shims.

**[A]** Sequence:

- P4 early: isolated operator + oracle tests can land before C/D (no behavior change, T0).
  C unifies Halko T2 unfused; D migrates views and metadata T2/T0. Neither is mathematically
  required, but land before switching Python to avoid duplicate dispatch and confounded gates.
  Bindings are `wp_action.cpp` and `wp_io.cpp` for reduction, not just `wp_decomposition.cpp`.
- P4.9 after approval: typed direct finalizer, root operator, diagnostics/history, precomputed
  warning and legacy shims (T3 direct; T0 legacy numerics). P7.1 design plumbing separately
  T2 vs frozen Brand fixture, then P7 direct correction T3 with matched binding and Python
  updates. Ship the switches together; no release claiming fixed corrections between them.
- P7.4 approved T3 corrected reversal, T0 uncorrected on fixed input. Keep historical Brand
  fixture for legacy/tests, new oracles and regenerated direct goldens. P8 unfused parity
  first, then fusion T3 only after its gates. D6 separate T3 if accepted. Each T3 needs
  decisions, changelog, docs, P0 goldens and perf ledger; keep ACTION T1 on controlled input
  (identical discrete choices, C/H rtol 1e-8 atol 1e-10), not across changed reductions.

**[A] Open decisions:** approve replacing mandatory Brand for Python corrections and paying
fresh solves; decide unrounded direct storage, correction solver keywords, conservative old-file
policy, revised P7.4 validation and R opt-in timing. Decide D6 and revised P8 scan target separately.
**[M] Limits:** no atlas, full backed IRLB, real 130-donor cohort, live fused I/O, CSC performance,
Linux, R runtime, GPU, end-to-end ACTION, persistence or biological quality validation.
