# P4.9 investigation brief

Three agents get this brief independently. Each writes one proposal. The maintainer will choose a path
(decision D14) from them. This is an investigation and a plan, not an implementation.

## Problem

`reduce_kernel` computes a rank-k SVD of the cells x genes matrix `S`, then applies a rank-2 centering
update `K = S + B A'` with a Brand low-rank update (`perturbedSVD`), truncated to k. The update sees only
the rank-k SVD, never the discarded part of `S`. Removing the dominant gene-mean direction frees one
slot, and nothing correct is available to fill it, so the last component is garbage.
`correct_batch_effect` and `correct_basal_expression` apply the same truncated update again to remove
batch or basal directions, and lose more.

Work out how kernel reduction and the corrections should produce accurate rank-k results, and what that
costs, across in-memory and backed inputs and both SVD algorithms.

## Read first

- `AGENTS.md`, then `context/AGENT_PLAYBOOK.md`, `context/PROJECT_CONTEXT.md`, `context/DECISIONS.md`
  (binding constraints; note "Batch correction", "SVD algorithm strategy", "Backed SVD algorithm
  default", "ACTION numerical decision stability").
- `plans/core_cleanup/P4_kernel_reduction_svd.md`: all of it, P4.9 most closely. P4.9 contains a
  recommendation. **Treat it as one candidate, not as the answer**; its cost and accuracy claims are
  to be tested.
- `plans/core_cleanup/README.md` (parity tiers T0-T3, constraints), `P7_batch_correction_imputation.md`
  (P7.1, P7.4), `P8_backed_compute_operators.md` (P8.10), and D5, D6 and D14 in
  `X_decisions_docs_r_coordination.md`.
- Code: `src/libactionet/src/action/reduce_kernel.cpp`,
  `src/libactionet/src/decomposition/{svd_main,svd_irbla,svd_halko,orthogonalization}.cpp`,
  `src/libactionet/include/decomposition/matrix_operator.hpp`, `src/actionet/decomposition/kernel.py`
  (`reduce_kernel` and `smooth_kernel`), `src/actionet/tools/batch_correction.py`.
- R consumers: `../actionet-r/src/wr_action.cpp`, `wr_decomposition.cpp`, `R/r_reduction.R`,
  `R/batch_correct.R` (read-only).

## State of the code

Branch `core-cleanup/p4-svd` in both repos. P4 slices A and B have landed (portable sketch, CholeskyQR2,
orientation, IRLB diagnostics). **Slices C (P4.5, unified Halko driver) and D (P4.6-P4.8) have not.**
Say what your proposal needs from them, and whether it could land before them.

## Measurements to build on (2026-12-24, current build, k=30)

"Exact" is ARPACK (`svds`, `tol=1e-12`) on `S + B A'`, using the stored `A` and `B` of the reduction or of
the corrected reduction. Error is the relative singular value error per component.

| Case | Data | Components >5% off | Worst error |
|---|---|---|---|
| `reduce_kernel`, IRLB | synthetic, 1200 x 1000 | 1 | 67% (last) |
| `reduce_kernel`, IRLB | 25k cells | 1 | 72% (last) |
| corrected, IRLB | synthetic, 3 batches (rank 2) | 3 | 70% |
| corrected, IRLB | 25k cells, 26 samples (rank 25) | 10 | 30% |
| `reduce_kernel`, Halko | 25k cells | 2 | 72% |
| corrected, Halko | 25k cells, 26 samples | 12 | 29% |

Running each solver directly on the exact matrix instead (dense copies, so the same solver code):

| Matrix | IRLB matvecs | IRLB worst error | Halko worst error |
|---|---|---|---|
| synthetic `S` / `K` / corrected `K` | 200 / 1404 / 396 | - / 2e-8 / 2e-9 | - / 4.4% / 5.1% |
| 25k `S` / `K` / corrected `K` | 144 / 158 / 396 | - / 5e-9 / 7e-8 | - / 5.8% / 9.5% |

Halko is the default for dense and for all backed input. Verify anything your argument depends on.

## Questions every proposal must answer

1. **Mechanism.** Is the diagnosis right and complete? Correct anything in P4.9 that is wrong.
2. **Kernel reduction.** What should it compute, for in-memory and backed input, IRLB and Halko?
3. **Corrections** (vanilla, grouped, basal, and one applied on top of another). What should they compute?
   Many batches (100+ donors) must be handled, not just 3 or 26.
4. **Halko accuracy.** What accuracy does the user actually get on the default backed path, and is
   changing Halko's settings part of the fix or a separate decision (D6)?
5. **Cost.** Matvecs, passes over the data, wall time and memory; in-memory and backed, at 25k and
   extrapolated to 1M+ cells.
6. **Other consumers.** `smooth_kernel` and P7.4 (which reverse stored perturbation terms), PCA
   imputation, `precomputed_svd`, rounding in `applyKernelPostSVD`, stored `A`/`B`/`U`/`sigma`, files
   written by older versions, R, and the future CUDA backend.
7. **API and defaults.** New parameters, metadata keys, warnings. Prefer the fewest.
8. **Sequencing.** What lands in P4, P7 and P8, in what order, and at which parity tier.
9. **Tests and acceptance** thresholds, with the evidence that they are reachable.
10. **Rejected alternatives**, and what would change your mind.

## Rules

- Write only to your own proposal file and your own scratch directory (both given in your prompt). Do not
  edit source, tests, other plans or context files. Do not commit, and do not rebuild or reinstall into
  `.venv`. Prototypes in Python (or standalone C++) in your scratch directory are encouraged.
- Work independently: do not read other files in `plans/core_cleanup/p4_9_proposals/`, or other
  `data/_p4_scratch/p49_*` directories except `p49_shared`.
- Use `.venv/bin/python`. Preprocessed 25k data: `data/_p4_scratch/p49_shared/scale_25k_norm.h5ad`
  (25000 x 14764, 64M nonzeros, normalized and log2-transformed; batch column `Sample_ID`; labels
  `CellType`, `full_label`). Synthetic: `tests/core_cleanup/harness.py` `make_synthetic_adata()`, then
  `an.normalize_anndata(a, target_sum=1e4, log_transform=True, log_base=2, inplace=True)`.
- Two other agents share this machine (14 cores, 51 GB RAM). Set `OMP_NUM_THREADS=4`, keep each process
  below 12 GB, and stay at 25k cells apart from at most one 50k check. Wall times will be noisy: report
  matvec and pass counts as the primary cost, and mark wall times as indicative.
- ACTION's discrete output moves by about ARI 0.67-0.77 between k=29, 30 and 31, so do not claim a
  downstream quality gain from one dataset and one seed.
- Mark each claim as measured by you, read in code, taken from this brief, or assumed.

## Proposal format

Markdown, at most about 400 lines. Start with a summary of 10 lines or fewer: the recommendation, its
cost, and the main risk. Then answer the questions above, with file and function references precise enough
for someone else to implement from. End with a slice-by-slice implementation plan and the open decisions
for the maintainer.
