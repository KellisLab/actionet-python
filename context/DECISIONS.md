# Decisions (ADR-lite)

This document records **deliberate architectural and operational decisions** for the ACTIONet ecosystem. These decisions are considered settled unless explicitly revised.

---

## Software architecture

### Multi-repo structure

**Decision:** Maintain separate repositories for:

- `libactionet` (C++ core)
- `actionet-r` (R front-end)
- `actionet-python` (Python front-end)
- `ACTIONetExperiment` (Deprecated: AnnData symmetric data container for `actionet-r`)

**Rationale:**

- Clear separation of concerns
- Independent packaging and release cycles (C++ / CRAN-style / PyPI-style)
- Avoids monorepo friction while preserving coordination via shared specs

---

## Language bindings

### C++ core + wrappers

**Decision:**

- C++ core built with **CMake**
- R bindings via **Rcpp**
- Python bindings via **pybind11**

**Rationale:**

- Mature, stable tooling
- Explicit control over ABI and performance
- Good compatibility with HPC environments

---

## Front-end prioritization

### Python vs R

**Decision:**

- Python front-end is the **performance-first and pipeline-critical interface**
- R front-end remains supported and is more feature-complete

**Rationale:**

- R performance and ecosystem limitations at scale
- Python integration with pipeline and HPC workflows
- Preserve compatibility with R users

---

<!-- ## Reproducibility and stability

### Output contracts
**Decision:**
- Output formats, directory structures, and file naming are treated as **contracts**
- Changes require explicit documentation and migration plans

### Versioning
**Decision:**
- Critical dependencies (especially `actionet-python`) must be version-pinned and logged in pipeline runs

--- -->

## OpenMP as hard requirement

**Decision:**

- OpenMP is a **hard build requirement** for `libactionet` and all front-ends.
- The CMake build emits `FATAL_ERROR` if no OpenMP runtime is found.
- Valid runtime options are `AUTO`, `GNU`, `INTEL`, `LLVM`. There is no `OFF` option.

**Rationale:**

- OpenMP is used pervasively in C++ for parallel loops across decomposition, network, annotation, I/O, and tool code paths.
- Removing OpenMP would leave the library single-threaded with no practical benefit.
- HPC environments universally provide OpenMP via GCC (`libgomp`), Intel (`libiomp5`), or LLVM (`libomp`).

---

## SVD algorithm strategy

### Public SVD surface: Lanczos, Halko (IRLB replaced; PRIMME and Feng removed)

**Decision:**

- The public Python SVD API exposes two algorithms: `"lanczos"` (`ALG_LANCZOS = 0`) and `"halko"` (`ALG_HALKO = 1`), plus `"auto"`.
- `"auto"` selects Lanczos for in-memory sparse inputs, Halko for in-memory dense inputs, and Halko for backed (HDF5-streamed) operator inputs.
- GPL-3 `irlba`-derived IRLB (`svd_irbla.{hpp,cpp}`, `ALG_IRLB`, `svdIRLB`, `"irlb"`) has been deleted and replaced by a clean-room **Thick-Restart Block Golub-Kahan-Lanczos** solver (see "Clean-room Block Lanczos SVD & module consolidation (PI, 2026-12-28)" below). Requesting `"irlb"`, `"feng"`, or `"primme"` raises `ValueError` from `_normalize_algorithm` listing the allowed set `{auto, halko, lanczos}`.
- `"primme"` has been removed from the public Python API, from `_SVD_ALGORITHM_TO_ID`, and from every auto-selection heuristic. The C++ sources (`svd_primme.{cpp,hpp}`, `runSVD_PRIMME_Operator`, `ALG_PRIMME`), the vendored `src/libactionet/src/extern/primme/` tree, and the `cmake/ConfigurePRIMME.cmake` module have been deleted.
- `"feng"` has been removed from the public Python API and from `_SVD_ALGORITHM_TO_ID`. The C++ sources (`svd_feng.{cpp,hpp}`, `ALG_FENG`) and the Feng switch cases in `runSVD`/`runSVD_Operator` have been deleted.
- Python pybind `_core` SVD entry points (`_core.run_svd`, `_core.reduce_kernel`, `_core.reduce_kernel_from_svd`) validate raw algorithm IDs and reject anything other than Lanczos (`0`) or Halko (`1`), so private `_core` calls cannot bypass the public wrapper policy.
- The `MatrixOperator::prefer_block_solver_for_irlb()` hint and its two backed overrides have been removed. Backed operators requesting `svd_algorithm="lanczos"` unconditionally use the honest `svdLanczos(const MatrixOperator&, ...)` overload; there is no hidden dispatch to any other algorithm.
- The R-package (`actionet-r`, out-of-tree) still exposes `algorithm=2` (Feng) and `algorithm=3` (PRIMME) bindings and names its default algorithm `"irlb"`, and requires a matching cleanup patch. This is tracked in `src/libactionet/TODO.md`.

**Rationale:**

- Sparse `nnz > 2^31 - 1` no longer requires PRIMME. `libactionet` force-defines `ARMA_64BIT_WORD`, so `arma::sp_mat` and `SparseMatrixOperator` handle 64-bit index arrays directly.
- The backed `IRLB -> PRIMME` fast path was a design leak: users who explicitly requested the iterative solver on backed inputs silently ran PRIMME's block Lanczos SVD, doubling the maintenance surface and violating the algorithm contract exposed to callers.
- PRIMME's cuBLAS path is a poor fit for the planned GPU work (confirmed by the scrapped July 2026 attempt documented in `plans/GPU_INTEGRATION.md`).
- PRIMME also introduced persistent ODR/LTO warnings against Armadillo's BLAS/LAPACK prototypes (documented in `plans/openblas_threading_and_odr_findings.md`, removed in `d34d9d6`; see git history), which the deletion obsoletes.
- Feng was never auto-selected and never wins a default on the benchmark set: 3.8-6.7x slower than IRLB on sparse in-memory, 5-9% slower than Halko on dense in-memory, and within ~5% of Halko on backed data at <=150k cells (13% faster only at 200k, below the repo's 10% wall-time threshold for switching a default). It is numerically indistinguishable from Halko (`sigma_corr >= 0.999998`) and belongs to the same randomized-power-iteration category. Halko is strictly the recommended randomized option; Lanczos serves the deterministic/iterative need. Feng added no distinct capability while duplicating Halko's category. Retiring it aligns the public surface with the "one randomized SVD family" direction recorded in `plans/SVD_STRATEGY_REDESIGN_v2.md` (removed in `71a4860`; see git history).

**Related:**

- `plans/core_cleanup/PI_irlb_cleanroom.md` and `plans/core_cleanup/PI_lanczos_spec.md` for the clean-room Block Lanczos replacement and provenance audit.
- `plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md` for the active GPU-backed SVD implementation context.
- `plans/GPU_INTEGRATION.md` for the Python-facing GPU roadmap.
- `src/libactionet/plans/GPU_BACKEND_PLAN.md` for C++/build-side GPU constraints.
- `docs/svd_algorithm_benchmark.md` for the empirical evidence behind defaults and the Feng retirement.

### Clean-room Block Lanczos SVD & module consolidation (PI, 2026-12-28)

**Decision:**

- **Clean-room replacement:** Deleted the GPL-3 `irlba`-derived `src/libactionet/include/decomposition/svd_irbla.hpp` and `src/libactionet/src/decomposition/svd_irbla.cpp`, plus the single-vector broken-arrow helper `svd_lanczos` in `utils_decomp.{hpp,cpp}`. Implemented **Thick-Restart Block Golub-Kahan-Lanczos** (`include/decomposition/lanczos_driver.hpp`, `include/decomposition/svd_lanczos.hpp`, `src/decomposition/svd_lanczos.cpp`) with `block_size = 8` (`w = 64` at `k = 30`), full two-sided per-column DGKS reorthogonalization, scale-invariant breakdown recovery, and non-locked cluster-guarded thick restarts under the PL clean-room firewall (spec authored from 6 published papers `[GK65]`, `[GLO81]`, `[DGKS76]`, `[WS00]`, `[BR05]` published equations, `[HRT08]`; independently audited and signed off before implementation; implemented by a fresh agent from the spec alone after deletion).
- **Canonical naming:** `ALG_IRLB = 0` -> `ALG_LANCZOS = 0`, `svdIRLB` -> `svdLanczos`, Python `algorithm="irlb"` -> `algorithm="lanczos"` (allowed set `{auto, halko, lanczos}`). Auto-selection policy is unchanged in structure: sparse in-memory -> `"lanczos"`, dense in-memory -> `"halko"`, backed HDF5 -> `"halko"`.
- **Shared SVD backend:** `CpuOperatorBackend` (`include/decomposition/svd_backend.hpp`) now serves both `lanczos_driver.hpp` (`ALG_LANCZOS`) and `halko_driver.hpp` (`ALG_HALKO`). On sparse and backed-sparse operators (`products_use_blas() == false`), every between-product block operation runs on `kernels::Engine::Team` (zero BLAS/LAPACK calls, bitwise thread-count determinism per D22); on dense operators (`products_use_blas() == true`), operations stay on `kernels::Engine::Blas` (preserving `T0` bitwise parity for dense Halko).
- **Block-only `MatrixOperator`:** `matvec` and `rmatvec` are now non-virtual 1-column convenience wrappers over `matmat` and `rmatmat`, eliminating 10 single-vector overrides across `DenseMatrixOperator`, `SparseMatrixOperator`, `RightFilteredOperator`, `BackedSparseMatrixOperator`, and `BackedDenseMatrixOperator`. `RightFilteredOperator` block filters honor `Engine::Team`.
- **No sparse transpose mirror:** Deleted `SparseMatrixOperator::cache_transpose()`, `mirror_`, and pybind `caches_transpose()`.
- **Consolidated pybind11 SVD/kernel bindings:** Replaced 9 storage-specific pybind11 functions (`run_svd_{sparse,dense,backed_operator}`, `reduce_kernel_{sparse,dense,backed_operator}`, `reduce_kernel_from_svd_{sparse,dense,backed_operator}`) with 3 `with_operator` entry points (`_core.run_svd`, `_core.reduce_kernel`, `_core.reduce_kernel_from_svd`).
- **No `k + 2` orthogonalization workaround:** Removed `orthogonalization.cpp`'s `k_solve = k + 2` special case because guarded thick restarts (`r >= k + max(8, b)`) natively retain guard Ritz vectors across restarts.

**Rationale:**

- **License compliance:** `svd_irbla.{hpp,cpp}` derived from GPL-3 `irlba`; independent token-shingle review (`plans/core_cleanup/PI_lanczos_spec.md` §10.2) verified clean-room independence against both the original GPL-3 import `5785927:svd_irbla.cpp` (27 shared 5-grams, Jaccard `0.0048`; 2 shared 8-grams, zero algorithmic overlap) and pre-deletion `HEAD` (pooled 5-gram Jaccard `0.0343`, 8-gram `0.0107`, all public API / Armadillo boilerplate or in-house MIT helpers from `5b8d87c`/`2080449`), with zero forbidden-symbol matches in active source.
- **Performance & memory (Apple M4 Pro, 14 threads, `k = 30`, `seed = 0`, `tol = 1e-5`):**
  - Block Lanczos (`block_size = 8`) amortizes cross-format `spmm_t` in L2 tiles and same-format `spmm` in `outer_block<8>` registers in 32-34 products of 8 columns instead of about 144 of one column. On `scale_200k` sparse (`6.23 GB` f64), `run_svd` without a transpose mirror takes `3.92-4.10 s` (CSR) / `3.87 s` (CSC) with `+222 MB` (`0.035x`) RAM — faster than `cache_transpose=true` (`5.14 s`, `+6.54 GB`), faster than Halko-5 (`5.09 s`, `2.9%` error), and `2.0x` faster than old IRLB (`7.98 s`, `+6.5 GB`).
  - `scale_200k` `reduce_kernel` drops to `3.81 s` (`+277 MB`, `0.044x` f64; `3.69 s` / `0.067x` f32), saving **5.9 GB (22.3x less overhead)** vs mirroring and running `2.2x` faster than old IRLB (`8.69 s`, measured side by side); `correct_batch_effect` drops to `6.03 s` (`+541 MB`, `0.087x`), `2.1x` faster (`12.31 s`, `+5.85 GB`).
  - On flat/clustered spectra (`20,000 x 5,000`, `sigma_1 / sigma_30 = 1.0168`), Block Lanczos is `1.4-1.5x` faster than old IRLB (`0.91 s` vs `1.25 s` at `k = 30`, `1.13 s` vs `1.69 s` at `k = 50`; error `2e-9`), and on `scale_25k` at `k = 50` it is `2.4x` faster (`1.37 s` vs `3.30 s`).
  - On backed HDF5 sparse data (`chunk_size = 8192`), Block Lanczos is `4.1-4.4x` faster than old IRLB (`7.92 s` vs `32.44 s` at `25k`; `58.55 s` vs `255.17 s` at `200k`), while Halko remains the backed default (`5.39 s` / `42.58 s`) for fixed I/O passes. (Before P8; current numbers: "Backed operator path: Halko as default" below.)
  - Corrected by the PI audit (2026-12-28): this entry first claimed 18-19x and 10.2x, against IRLB timings from before the sparse products were multithreaded. The numbers above alternate both solvers in one session (`plans/core_cleanup/RESULTS.md`, "PI audit").
- **Accuracy:** singular values are within 1e-6 of ARPACK for both solvers. Lanczos is less accurate than IRLB was on `scale_25k` at `k = 30` (`1.5e-7` vs `5e-9`) and after batch correction (`3.1e-9` vs `7e-13`), equal in the kernel (`1.2e-8`), and more accurate at `k = 50` and on the flat spectrum.
- **Tolerance:** the convergence tolerance (`1e-5`, relative to `sigma_1`) is an option of the C++ API only, decided by the user (2026-12-28). Python keeps the default: on 25k real cells the worst singular vector is off by 5e-4 at `k = 30` and 4e-3 at `k = 50`. Data with a far larger first singular value would need a tighter one; details in `src/libactionet/context/DECISIONS.md`.

**Effect:** T3 for every Lanczos (formerly IRLB) solve on dense, sparse, backed, and right-filtered inputs, and for R too; dense Halko is T0. R follow-ups (`ALG_IRLB -> ALG_LANCZOS`, `svdIRLB -> svdLanczos`, `"irlb" -> "lanczos"`) are tracked in `src/libactionet/TODO.md`.

**Related:**

- `plans/core_cleanup/PI_lanczos_spec.md` (specification & §10.2 provenance sign-off), `plans/core_cleanup/PI_irlb_cleanroom.md`, `plans/core_cleanup/RESULTS.md` (PI).
- `src/libactionet/include/decomposition/svd_backend.hpp`, `lanczos_driver.hpp`, `svd_lanczos.hpp`, `src/libactionet/tests/test_svd_lanczos.cpp`.
- `docs/svd_algorithm_benchmark.md`.

### Portable Halko sketch, block orthonormalization and oriented perturbed SVD (2026-12-15)

**Decision:**

- Halko's Gaussian sketch comes from `randNorm` (`utils_internal/utils_decomp.hpp`): `std::mt19937_64(seed)` with aarand Box-Muller pairs, filled in column-major order. IRLB uses the same generator and fill (`fill_standard_normal`). Neither depends on the C++ standard library, so the sketch is the same on every platform up to libm rounding. Seeds 0 and 1 now give different sketches.
- The sketch is generated on the host. Accelerator backends upload it and never draw their own (no cuRAND), so their sketches match the CPU's.
- Halko orthonormalizes each block with CholeskyQR2 (`orthonormalize`): two passes of `chol(Y'Y)` and a triangular solve, with a sign-fixed Householder QR fallback when the Cholesky factorization fails or the first factor's reciprocal condition number is below 1e-7. There is no absolute threshold.
- `perturbedSVD` orients its output columns with `orient_svd`, the rule IRLB already applied: a column pair is negated when its negative mass is the larger part. This covers `reduce_kernel`, batch orthogonalization and `smooth_kernel`.

**Rationale:**

- The previous `std::default_random_engine` and `std::normal_distribution` differ between libstdc++ and libc++, which made Halko goldens T3 between Linux and macOS. That engine also maps seed 0 to seed 1.
- The previous column-wise Gram-Schmidt zeroed the remaining columns as soon as one residual norm fell below an absolute 1e-4, so small-scale input (entries around 1e-3 and below) silently lost rank. CholeskyQR2 is all BLAS-3 and maps directly to cuBLAS and cuSOLVER.
- Perturbed-SVD signs depended on LAPACK, BLAS threading and the RNG. ACTION, simplex regression and graph construction are invariant to column sign flips, so orienting only makes outputs comparable.

**Effect:** on the synthetic goldens, IRLB paths and every step fed from them are bitwise unchanged. Halko (dense in-memory and all backed input) is T3 from the new sketch, with the same accuracy: the mean relative error of its 30 singular values against IRLB is 1.46% before and 1.47% after. Batch correction flips the sign of 17-18 of 30 columns and is otherwise bitwise equal. R follow-ups are in `src/libactionet/TODO.md`.

**Cross-platform check (2026-12-25):** Halko, in memory and backed, matches the macOS goldens at T1 on
Linux (GCC 13 and 15, OpenBLAS; singular values within 3e-15 relative). Before, it was T3 (up to 3.3%). The
`reduce_kernel` goldens are now a hard T2 on every platform.

**Related:**

- `plans/core_cleanup/P4_kernel_reduction_svd.md` (P4.1, P4.3, P4.4); output changes 1, 3 and 9 in `plans/core_cleanup/X_decisions_docs_r_coordination.md`.
- `src/libactionet/tests/test_decomp_utils.cpp`, `tests/test_svd_robustness.py`.

### Halko oversampling is 10 (2026-12-25)

**Decision:**

- Halko's sketch has `k + 10` columns (`HalkoOptions::oversample`), up to the smaller matrix dimension. It had
  `k + 2`. The default number of power iterations stays 5.
- A matrix too small for the full sketch gets a narrower sketch, not fewer components: `k` is still limited to
  `min(n_obs, n_vars) - 2`.
- Decided by the user (D6). The number of iterations is revisited with P8.10.

**Rationale** (`k = 30`, 25k and 200k cells, seeds 0-2; `docs/svd_algorithm_benchmark.md`):

- The worst singular value's error falls from 5.5-7.5% to 1.8-4.5% on the matrix, from 5.5-8.4% to 2.5-4.1% in the
  kernel, and from 8.5-9.9% to 3.7-6.6% after batch correction.
- It costs about 22% more time in memory and 4-5% on backed data, where the number of passes is unchanged.
- Getting every component within 1% also takes 10 iterations: 1.9-2.5x the old time in memory, and 22 passes
  instead of 12 on backed data. P8.10 halves the passes, so that choice waits for it.

**Effect:** T3 for every Halko result: dense in-memory and backed input by default, and explicit
`algorithm="halko"`. R's Halko results change too. IRLB is bitwise unchanged. In the synthetic goldens only the
Halko items of `reduce_kernel` and `reduce_kernel_backed` changed.

**Related:**

- `src/libactionet/include/decomposition/halko_driver.hpp`, `tests/benchmark_halko_oversampling.py`,
  `tests/test_svd_robustness.py`.

### Lanczos (formerly IRLB) diagnostics and the non-convergence warning (2026-12-15; updated in PI, 2026-12-28)

**Decision:**

- Every SVD binding (`_core.run_svd`; before PI, `_core.run_svd_*`) and every kernel reduction that runs its own SVD (`_core.reduce_kernel`; before PI, `_core.reduce_kernel_*`) returns `svd_converged`, `svd_n_restarts` and `svd_n_matvec` (products with the matrix or its transpose, counted per vector). Halko reports `converged=True` and 0 restarts.
- `run_svd(..., return_operator_compatible=False)` and `reduce_kernel`'s `uns[f"{key_added}_reduction_params"]` record these three keys. The operator-compatible `run_svd` result stays `{"u", "d", "v"}`, and `reduce_kernel` omits the keys when `precomputed_svd` is supplied.
- When Lanczos (previously IRLB) stops at `max_iter` without converging, `run_svd` and `reduce_kernel` emit a `RuntimeWarning` that names `max_iter`. The C++ message prints only with `verbose=True`.
- At the iteration limit, Lanczos returns the approximation from its last live Krylov basis, which is a valid partial SVD (orthonormal `U` and `V`, `U' A V = diag(d)`).
- The Krylov basis is at most `min(n_obs, n_vars)` wide, so small inputs (for example 10 x 8 with `n_components=5`) are exact in Cycle 0 (`n_restarts = 0`).
- *(Historical — superseded by PI, 2026-12-28:)* IRLB previously kept restarting with at most `n_components` Ritz vectors (the `k > dim` clamp). Clean-room Block Lanczos replaces this with guarded thick restarts (`r >= k + max(8, b)`, with cluster-split protection), and is 1.4-2.4x faster in memory.

**Rationale:**

- At the iteration limit, IRLB used to return `U` and `V` that were not orthonormal (errors of 0.5-0.7 with `max_iter` 1 to 3), and the only signal was a message on stderr.
- A basis wider than the matrix produced singular values around 1e11 on small inputs.
- The restart clamp benchmark (IRLB, sparse; median of 3 runs, 2 interleaved reps; `max_iter=0`):

  | Matrix | k | Clamp (s) | No clamp (s) | Sigma error, clamp | Sigma error, no clamp |
  |---|---|---|---|---|---|
  | Synthetic flat spectrum, 20000 x 5000 | 30 | 13.9 | 17.1 | 9.7e-7 | 1.3e-6 |
  | Synthetic flat spectrum, 20000 x 5000 | 50 | 16.4 | 19.5 | 1.7e-6 | 1.3e-6 |
  | `scale_subset_25k` (normalized) | 30 | 5.35 | 5.05 | 1.8e-8 | 7.4e-8 |
  | `scale_subset_25k` | 50 | 15.5 | 13.1 | 1.3e-6 | 1.4e-5 |
  | `scale_subset_50k` | 30 | 11.8 | 10.7 | 2.1e-10 | 1.5e-8 |
  | `scale_subset_50k` | 50 | 25.2 | 23.1 | 1.2e-6 | 1.1e-6 |

  Sigma error is the largest relative error against ARPACK (`scipy.sparse.linalg.svds`, `tol=1e-13`). Removing the clamp is 6-15% faster on the real data but up to 70x less accurate, and about 20% slower on the flat spectrum, so the clamp stays.

**Effect:** converged results are bitwise unchanged (every synthetic golden is T0). Non-converged IRLB results and small inputs with `n_components + 7 > min(n_obs, n_vars)` change (T3; both were invalid before). R follow-ups are in `src/libactionet/TODO.md`.

**Related:**

- `plans/core_cleanup/P4_kernel_reduction_svd.md` (P4.2); `src/libactionet/context/DECISIONS.md` "IRLB iteration limit, basis width and SVD diagnostics".
- `tests/test_svd_robustness.py`, `tests/test_marshalling.py`.

### Invalid SVD requests and interrupts (2026-12-25)

**Decision:**

- `run_svd` and `reduce_kernel` raise `ValueError` when `n_components < 1` or a matrix dimension is below 2, for
  both algorithms. A request above what the matrix allows is still clamped, and `reduce_kernel` records the result
  as `n_components_resolved`.
- Ctrl-C stops `run_svd`, `reduce_kernel`, `correct_batch_effect` and `correct_basal_expression`. In-memory solves
  stop within the 0.2 s poll interval plus one product; backed solves stop within the poll interval plus one block
  of the file (since P8, 2026-12-29; before, after the pass over the file they were in).
- IRLB's breakdown bound follows the scale of the matrix when its singular values are below 1, so small-scale input
  is solved correctly. Before, it could be 100% off and report convergence.

**Effect:** T0 for valid input at ordinary scale: every synthetic golden is unchanged.

**Related:** `src/libactionet/context/DECISIONS.md` "SVD requests, breakdowns and cancellation";
`tests/test_svd_robustness.py`, `tests/test_parallel_safety.py`.

### Sparse SVD does not depend on the thread count (D22, 2026-12-28; generalized in PI)

**Decision:**

- For sparse and backed-sparse input, `CpuOperatorBackend` (`include/decomposition/svd_backend.hpp`, introduced in PI) runs all between-product vector and block work for both Lanczos (formerly IRLB) and Halko on the OpenMP team (`Engine::Team`), not in BLAS and LAPACK. Dense input (in memory and backed) stays in BLAS (`Engine::Blas`).
- `run_svd(algorithm="lanczos")` (formerly `"irlb"`) on sparse and backed-sparse input is bitwise the same for every thread count. In the
  tests, so are `reduce_kernel` and `correct_batch_effect` with Lanczos, although their dense steps still use BLAS.
- There is still no runtime BLAS-thread guard and no environment requirement. Approved by the user (D22).

**Rationale:** with pthreads OpenBLAS, its thread pool and the OpenMP team waited actively on the same cores. On 48
hardware threads, a correction of 1,000 cells took 4 s (now 0.06 s) and one of 25k cells 4.8 s (now 1.2 s).

**Effect:** T1 for D22 on sparse or backed-sparse input, in R too (later superseded by T3 in PI's clean-room Block Lanczos replacement). Dense input and dense Halko are unchanged.

**Related:**

- `src/libactionet/context/DECISIONS.md` "Sparse SVD runs in one thread pool" and "Clean-room Block Lanczos SVD, shared backend & module consolidation"; measurements in `plans/core_cleanup/RESULTS.md` (D22, PI).
- `tests/test_lanczos_svd_parity.py` (`tests/test_irlb_svd_parity.py` before PI), `src/libactionet/tests/test_svd_lanczos.cpp`.

---

## Backed SVD algorithm default

### Backed operator path: Halko as default

**Decision:**

- For backed (HDF5-streamed) operator SVD, `auto` selects **Halko**.
- Lanczos (formerly IRLB) is available as an explicit backed option (pass `svd_algorithm="lanczos"`) and runs the honest `svdLanczos(const MatrixOperator&, ...)` overload with no hidden fallback.
- Feng is no longer part of the public Python API (see "SVD algorithm strategy" above); the benchmark evidence that informed its retirement remains available.

**Rationale:**

- Halko's number of passes is fixed, regardless of matrix conditioning, giving a predictable NNZ-proportional I/O cost model. Every product with a backed matrix is one pass over the file. At the defaults (5 power iterations), since P8.10 (2026-12-29):
  - **CSR file with cells >= genes:** the two products of a power iteration are fused into one pass. `iters+1` = 6 passes for `run_svd`, and `iters+2` = 7 for `reduce_kernel` and for a correction (one more for the gene means, or for the design product `S' D`).
  - **CSR file with cells < genes, CSC file, dense matrix:** `2*(iters+1)` = 12 passes for `run_svd`, and `2*(iters+1)+1` = 13 for `reduce_kernel` and a correction.
  - The other setup products of `reduce_kernel` and of a correction ride on the solve for sparse files (they were a 14th pass before), and still cost a pass for a dense file.
  - Lanczos cannot fuse; it makes one pass per product it needs.
  - The rule, its evidence and the `fuse_normal` option: "Side products ride on the solve; the fused Halko pass on CSR files with cells >= genes" below.
- With PI's clean-room Block Lanczos (`block_size = 8`), backed Lanczos is **4.1-4.4x faster** than retired IRLB (M4 Pro, 14 threads, `chunk_size = 8192`, `k = 30`): `7.92 s` vs old IRLB `32.44 s` at `25k` (`1.46x` Halko-5 `5.39 s`; faster than Halko-10 `9.73 s`), and `58.55 s` vs old IRLB `255.17 s` at `200k` (`1.38x` Halko-5 `42.58 s`; faster than Halko-10 `78.40 s`). These timings predate P8 and no longer describe the code.
- Wall time after P8 (slice G, 2026-12-30; Linux, 24 cores / 48 threads, 25k and 200k cells, CSR and CSC, `k = 30`). It no longer favors Halko in general; it depends on whether the matrix is kept in memory:

  | Lanczos / Halko-5, wall time | 1 thread | 4 threads | 8 threads | 48 threads |
  |---|---:|---:|---:|---:|
  | kept in memory, `run_svd` | 0.43-0.54 | 0.50-0.63 | 0.55-0.70 | 0.56-0.81 |
  | kept in memory, `reduce_kernel` | 0.56-0.76 | 0.67-0.79 | 0.73-0.86 | 0.80-0.98 |
  | streamed, `run_svd` | 0.49-0.65 | 1.18-1.57 | 1.75-2.83 | 2.06-4.18 |
  | streamed, `reduce_kernel` | 0.64-0.79 | 0.86-1.46 | 1.39-1.98 | 1.72-2.43 |

  - **Kept in memory** (`backed_resident="auto"`, the default, for a file within the budget): Lanczos is the faster one at every thread count, because passes cost no reads.
  - **Streamed** (a file over the budget): Halko is the faster one from 8 threads on, most of all on CSR files with cells >= genes, where it makes 6 passes against 28.
- Accuracy favors Lanczos in both cases: its singular values are within 2e-7 of ARPACK. The worst of Halko-5's 30 is off by 0.1-0.6% for `run_svd` and 1.3-4.1% for `reduce_kernel` (seeds 0-2).
- So the argument for Halko is the streamed file: a fixed, small number of passes. Choosing by whether the matrix is kept would make the result depend on the memory of the machine, which the backed operators avoid by design ("Side products ride on the solve" below). Tables and recommendation: `plans/core_cleanup/RESULTS.md`, "Slice G".
- Feng tracked Halko to within ~5% median wall time at tiers <=150k and beat Halko by ~13% at 200k, but the crossover point did not clear our 10% wall-time threshold for switching a documented default and it belonged to the same randomized-power-iteration category as Halko without adding a distinct capability.
- All benchmarked algorithms produced correctness-equivalent results (`sigma_corr >= 0.999998`) on the backed benchmark set.

**Benchmark reference:**

- `tests/benchmark_backed_svd_algorithm.py` — Halko vs Lanczos (historically IRLB) benchmark on backed data across cell-count tiers.
- The benchmark measures wall time, peak RSS, I/O bytes read, singular value correlation (accuracy), and reconstruction error.
- Results and the full auto-selection table are in `docs/svd_algorithm_benchmark.md`.
- Reference run: 25k, 50k, 100k, 150k, 200k cell tiers, 2 trials per configuration, `n_components=30`, plus the PI Block Lanczos re-benchmark (2026-12-28).

**Status:** Confirmed. Halko is the auto-default for all backed inputs. Measured again in P8 slice G; the user decided (2026-12-30) to keep it, together with the Lanczos block size (8) and Halko's 5 iterations.

---

## Backed compute operators

### Lazy transforms use the exact `log1p` (P8.1, 2026-12-29)

**Decision:**

- The lazy transform of the backed operators is `log1p(row_scale * x) * log_scale` with the C library's `log1p`, in
  double. It was a float approximation (`fastlog`) with up to 0.3% relative error. One function
  (`lazy_transform.hpp`) defines it for the sparse and the dense operator.
- Zeros of a dense file stay exactly 0; they used to become about -1.65e-6. `rowStats` of a dense operator with a
  lazy transform therefore counts the nonzero entries, as without the transform.
- The native persisted transform (backed `normalize_anndata`) calls the same function when the pseudocount is exactly
  1. Other pseudocounts keep `log(x + pseudocount)`.
- The transform runs on the operator's thread team for chunks of 2^20 values or more, and on the calling thread below
  that. Results do not depend on the thread count. (Since slice C of P8 this holds for the dense operator only; the
  sparse operator transforms in its decode pass, on the team from about 11,000 values on. See "Backed sparse
  products run on the shared kernels, block by block".)
- fastapprox is no longer vendored. Its notice stays in `src/libactionet/vendor/notices/fastapprox.txt`, because the
  `jsd` distance uses its `fasterlog2` formula.
- Approved by the user: T3 item 4 of the core-cleanup program, and decision 2 of P8 for the persisted transform
  (2026-12-29).

**Rationale:**

- Lazy results differed from persisted ones by up to 0.3%. The native engine's `log(x + 1)` also differed from the
  `log1p` of the Python engine and of in-memory normalization in the last digits, and by more for very small values.
  Now the lazy and the native persisted values are the same doubles, and both agree with numpy's `log1p` to the last
  bit or two. Tests compare them at `1e-12`.
- A device `log1p` gives the same values, which a GPU backend needs.
- Cost, one pass `S' D` with 8 columns over `scale_25k` (65.0M nonzeros, CSR; Xeon 8581C; median of 3 alternating
  rounds of 3 warm passes):

  | | `fastlog`, serial transform | `log1p`, transform on the team |
  |---|---:|---:|
  | 1 thread | 2.83 s | 2.99 s |
  | 48 threads | 2.00 s | 1.76 s |
  | untransformed, 1 / 48 threads | 2.40 / 1.68 s | 2.42 / 1.68 s |

  The transform itself takes 0.57 s on one thread (was 0.43 s) and 0.08 s on 48 (was 0.32 s, serial).
- The persisted transform ran on one thread and made backed `normalize_anndata` 10-14% slower. It runs on the team since
  2026-12-31 ("Backed normalization uses the thread team").
- The threshold of 2^20 values is high because the products still run on teams of the block width. With GNU OpenMP,
  a whole-team transform between two such products ends and creates threads: a 3,000 x 2,000 fixture in 22 chunks
  took 280-820 ms per product at 48 threads with a threshold of 4,096 values, against 3-9 ms untransformed. Below
  2^20 values (9-13 ms of `log1p`) the serial transform is cheaper. Lower it when the products use the whole team
  (P8.9).

**Effect:**

- T3 for every result computed through a lazy transform. On `scale_25k` (library-size factors, natural log) the
  transformed values change by at most 5.4e-4 relative (mean 5.9e-5), and `S' D` for 8 random columns by 5.9e-5 of
  its column norms.
- T0 for operators without a transform or with row scaling only: all 2,112 such reference hashes
  (`tests/backed/reference_products.py`) are unchanged.
- Native persisted values: with `dtype_out="float64"`, about 2% of the values of a count fixture change by one unit
  in the last place (at most 2.9e-16 relative). With the default float32 output, none of its 286,810 values changed.
- The synthetic goldens are unchanged (they use no lazy transform).

**Related:**

- `src/libactionet/include/io/backed_h5ad/lazy_transform.hpp`; `src/libactionet/context/DECISIONS.md` "Backed H5AD
  operators".
- `tests/backed/test_lazy_transform_exact.py`, `tests/backed/test_backed_parity.py` (annotation with a lazy
  transform).
- `plans/core_cleanup/P8_backed_compute_operators.md` (P8.1, P8.2).

### Backed normalization uses the thread team, reads each value once and reports failed writes (2026-12-31)

**Decision:**

- **Row sums.** `MatrixSource.row_sums` of a whole backed sparse matrix is one pass over the stored arrays: a CSR matrix
  without its `indices`, a CSC matrix in stored order. It gives the bits of scipy's `sum(axis=1)`, because the stored
  values depend on it. CSR therefore sums pairwise (`np.add.reduceat`), CSC in stored order; the C++ `rowStats` adds from left
  to right and must not replace it. Views, column or row subsets and invalid structures keep the general path.
- **Native transform** (`h5ad::transform_matrix`): the value loop runs on the team from 65,536 values on; buffers are reused,
  64 MB for a batch; `indices` are copied without conversion; float32 output is narrowed on the team with HDF5's rule (beyond
  `FLT_MAX` a value becomes infinite). Whole chunks bypass HDF5's chunk cache, for which the output has the fill time "never".
- **Writeback.** On Linux it starts after every write (`sync_file_range`), and the call waits only for the output before the last
  256 MB window. Elsewhere it stays an `fsync` every 512 MB. The final `fsync` and the atomic rename are unchanged.
- **A failed `fsync` or writeback is an error** in the native normalization, subset and copy. It was ignored. Linux reports a failed write
  once, so the `fsync` before the rename could succeed and a damaged file could replace the original.

**Rationale:** the exact `log1p` had made backed normalization 10-14% slower, and most of the rest of the call was avoidable:
conversions, new zeroed buffers, a second read, waiting for the disk. Seconds, medians, 48 threads (Xeon 8581C, NVMe):

| | Before | After | Peak memory |
|---|---:|---:|---|
| 25k cells, CSR | 4.06 | 0.98 | 1.03 -> 0.31 GB |
| 200k cells, CSR | 29.2 | 7.1 | 1.16 -> 0.38 GB |
| 200k cells, CSC | 122 | 8.6 | 7.2 -> 0.33 GB |
| 25k cells, CSR, gzip | 15.0 | 11.7 | 1.03 -> 0.32 GB |

**Known edges:** gzip output is still compressed on one thread (P9.7). The other sums and counts of `MatrixSource` still load a whole CSC
matrix for every chunk of rows (P9.6).

**Effect:** T0. Only the fill time property of the output differs.

**Related:** `plans/core_cleanup/P8_NORMALIZE_SPEEDUP_PLAN.md`; `tests/backed/test_normalize_native.py`,
`tests/backed/test_backed_row_sums.py`; `tests/benchmark_backed_normalize.py`.

### Open errors, views and lifetime of backed operators (P8.3, P8.5, P8.6, 2026-12-29)

**Decision:**

- **Views are rejected.** `open_backed_operator_for` raises `ValueError` for an AnnData view, and names
  `subset_anndata` and `to_memory()`. It also raises `ValueError`, after closing the operator, when the matrix in the
  file does not have the shape of the AnnData object; this covers the decompressed temporary copy of a solve.
  `read_columns` still accepts views: it passes the parent and the view's own selectors.
- **Lock errors have a type.** A native read-only open that fails because another handle holds the file raises
  `actionet.io.BackedFileLockError` (`actionet::h5::FileLockError` in C++), a `RuntimeError` subclass. Every other
  open failure stays a `RuntimeError`. Both messages keep the prefix `"<context>: failed to open h5ad file: <path>"`
  and end with HDF5's reason.
- **Only lock errors are retried.** `_open_backed_operator` retries on `BackedFileLockError`, and on messages that
  name EAGAIN (errno 11) or "unable to lock file", for errors without the type. After `retry_attempts` (3) it raises
  `BackedFileLockError` with the last error. The fragments `"createbackedoperator"` and `"failed to open h5ad file"`
  are gone: they matched every open failure.
- **What counts as a lock error** (C++, from HDF5's error stacks of the two attempts of `open_h5_readonly`):
  - the attempt without locking reports a lock that could not be taken, a file that a writer has marked as open, or
    mismatched locking or SWMR flags of a handle in the same library, or errno EAGAIN or EWOULDBLOCK;
  - or the attempt with locking found the lock held (EAGAIN) and the attempt without locking failed for any reason.
- **Lifetime.** `close()` frees the chunk cache, the resident store (since slice D1 of P8) and the HDF5 handles.
  A closed operator raises `ValueError`
  ("operator is closed") from every binding that reads the matrix; its shape and paths stay readable. The operator
  classes have no Python constructor: `_core.create_backed_operator` is the only way to create one.

**Rationale:**

- `run_svd` on a 100-cell view of a 400-cell backed object returned `u` with 400 rows, without an error.
- Every open failure was retried 3 times with backoff, and the message had no reason. A wrong path or a missing layer
  now fails at once.
- Measured with HDF5 1.10.10 in `_core` and h5py's HDF5 2.0 (two libraries), on 2026-12-29:

  | Situation | With locking | Without locking | Result |
  |---|---|---|---|
  | Missing file, not HDF5, no permission, truncated | fails | fails, same reason | `RuntimeError` with the reason |
  | Writer holds an OS lock (h5py `r+`, or `flock`) | "unable to lock file, errno = 11" | opens | opens |
  | The same, with `HDF5_USE_FILE_LOCKING=TRUE` or `BEST_EFFORT` | errno 11 | errno 11 | lock error |
  | Writer with a version 3 superblock (`libver="latest"`, SWMR), also after it crashed | errno 11, or as on the right | "file is already open for write" | lock error |
  | Writer that has not flushed a new file yet | errno 11 | "truncated file", "bad object header" | lock error |
  | Handle in the same library with locking off | "file locking flag values don't match" | opens | opens |

- A closed sparse operator kept its chunk cache (up to 256 MiB with the automatic chunk target) until the Python
  object was collected, and calls on it failed inside HDF5 with unrelated messages.

**Known edges:**

- `HDF5_USE_FILE_LOCKING=TRUE` and `BEST_EFFORT` override the property list, so the retry without locking locks too.
  A file that a writer holds then fails with a lock error instead of being read. `FALSE` or no value avoid this.
- The mark of a version 3 superblock stays after a writer crashed, until `h5clear -s`. Such a file is retried and
  then fails with a lock error whose message names `h5clear`.

**Related:**

- `src/actionet/io/operator.py`, `src/actionet/bindings/wp_io.cpp`,
  `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp`,
  `src/libactionet/include/io/backed_h5ad/file_lock_error.hpp`.
- `tests/backed/test_backed_open_operator.py`, `tests/backed/test_backed_operator_lifecycle.py`,
  `tests/backed/test_memory_regression.py` (Part D).
- "HDF5 version floor and file-locking policy" below; `plans/core_cleanup/P8_backed_compute_operators.md`.

### HDF5 calls are serialized (P8.4, P8.14, 2026-12-29)

**Decision:**

- **One mutex for native HDF5 calls.** Every sequence of HDF5 calls of `libactionet` runs in a *guarded section*:
  the lifetime of an `actionet::h5::H5Guard` (`io/h5_guard.hpp`), which holds a process-wide recursive mutex. This
  covers opening and closing an operator, every read of an operator, and the native transfers (`_core.h5ad_*`).
  One thread is inside a guarded section at a time. An operator object is still used from one thread at a time;
  different operators, also on one file, can be used from different threads.
- **h5py's lock, when libhdf5 is shared.** `check_hdf5_runtime` runs before the first native backed operation. When
  one libhdf5 is loaded and its version is the one h5py reports, it installs `h5py._objects.phil` as the *outer
  lock* of the guarded sections (`_core.set_hdf5_outer_lock`). The guard takes the outer lock before the mutex and
  releases it after, once per section. h5py is blocked for one section at a time: one open, one chunk read, one
  close. This is decision 4 of P8, confirmed by the user on 2026-12-29.
- **Two libraries.** No outer lock is installed: each copy has its own state, so only the calls into the same copy
  have to exclude each other. `HDF5RuntimeWarning` stays as it was.
- **Lock order:** `phil`, then the mutex; never the reverse. A thread never waits for the GIL while it holds the
  mutex. `phil` is taken and released with the GIL held, both outside the mutex, and it releases the GIL while it
  waits. Waiting for the mutex with the GIL held is allowed.
- **A guarded section holds HDF5 calls only:** no cancellation point, no Python call, no OpenMP region that calls
  HDF5, and no decode, transform or product. A transfer loop takes one guard per read and per write, never one
  around the loop. A failed `H5Fopen` and the reading of its error stack are one section.
- **Bindings.** Every binding that reaches HDF5 releases the GIL around the native call (`close_backed_operator`
  did not). HDF5 runs with the GIL held in two places: the destruction of an operator by reference counting or by
  the garbage collector, and the first query of the HDF5 version (`_core.hdf5_version`, `build_info`), which also
  holds `phil` when h5py is imported and is cached afterwards.
- **One file open per operator, owned by a reader.** `create_backed_operator` called `H5Fopen` three times (a probe,
  `inspect_matrix`, the constructor); it now opens once. The HDF5 identifiers belong to a private reader class, so a
  constructor that throws leaves none open, and the public operator headers no longer include `<hdf5.h>`. The
  transfer engine and the operators share one set of read helpers (follow-ups 4.2 and 4.3 of
  `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`).

**Rationale:**

- The bindings release the GIL, so two Python threads (or Dask workers) could be inside a libhdf5 that is not
  thread-safe at the same time. With one shared libhdf5, h5py's lock did not cover native calls, and h5py reads
  with the GIL released and only `phil` held.
- A thread that waits for the GIL while it holds the mutex deadlocks with a thread that holds the GIL and waits for
  the mutex, for example the collector destroying an operator. The cancellation poll of `interruptible()`
  reacquires the GIL, so it must not run inside a guarded section.
- Alternatives that were not chosen:
  - *Hold `phil` in Python for the whole native call.* Every Python entry point that reaches a product (solves,
    column takes, specificity, guide calling, transfers) would need the context manager, and `phil` would be held
    for a whole solve: AnnData could not read `obs` from another thread for minutes.
  - *Keep the GIL during HDF5 calls.* It blocks every Python thread during every read, and it does not exclude
    h5py's reads, which release the GIL.
- Cost (conda-forge build, one shared libhdf5 2.3.1, Xeon 8581C; `tests/benchmark_backed_hdf5_guard.py`, one pass
  with `chunk_size=1`, 40,000 sections of 50 values): a section takes 1.86 us with the mutex alone and 2.07 us with
  `phil` as the outer lock. The outer lock costs 0.2 us per section: two GIL round trips and two calls of the lock.
  A pass over `scale_25k` has 14 sections (7 chunks), and its time is unchanged.

**Effect:** T0. All 3,168 reference hashes of `tests/backed/reference_products.py` and the 216 of `scale_25k` are
unchanged.

**Known edges:**

- **A Python thread that keeps the GIL busy slows the outer lock down.** Each section then waits for the GIL twice,
  up to the interpreter's switch interval each time (5 ms): 9.8 ms per section, measured with a thread that spins
  in Python, against 0.2 us when the GIL is free. It applies only with one shared libhdf5, and it scales with the
  number of sections: 2 per chunk of a sparse pass, 1 per slab of a dense one, 2 per selected row of a column take
  with at most 4,096 rows. Threads that wait, or that run native code, keep the GIL free and cost nothing.
- Dense operators now open the file with the 4 KiB data sieve buffer of the sparse operator (HDF5's default is
  64 KiB): the file is opened before its kind is known. Slab reads are larger than either buffer.
- While the interpreter shuts down, the outer lock is skipped and only the mutex is taken.
- A lock object installed through `_core.set_hdf5_outer_lock` lives until the process ends.
- With two libraries, h5py and the native code still meet through OS file locks ("HDF5 version floor and
  file-locking policy" below).

**Related:**

- `src/libactionet/include/io/h5_guard.hpp`, `src/libactionet/src/io/backed_h5ad/chunk_reader.hpp`,
  `src/actionet/bindings/wp_io.cpp`, `src/actionet/io/_hdf5_runtime.py`;
  `src/libactionet/context/DECISIONS.md` "HDF5 calls run in guarded sections".
- `tests/backed/test_hdf5_concurrency.py` (with the opt-in 30 s stress test), `tests/backed/test_hdf5_outer_lock.py`,
  `tests/test_hdf5_runtime.py`, `src/libactionet/tests/test_backed_h5_layer.cpp`.
- `plans/core_cleanup/P8_backed_compute_operators.md` (P8.4, P8.14, decision 4).

### Backed sparse products run on the shared kernels, block by block (P8.7, P8.8, P8.9, P8.14, 2026-12-29)

**Decision:**

- **Products are the in-memory kernels.** `matmat`, `rmatmat`, `rmatmat_indicator` and `rowStats` of
  `BackedSparseMatrixOperator` call the block kernels of `kernels/sparse_kernels.hpp` (`spmm_block`,
  `group_sum_block`, `sums_block`) once per block, in file order. A block whose outer slices are output rows
  writes those rows; any other block adds to an output that is stored by row and was zeroed before the first block.
  Every output element receives the additions of the in-memory kernel in the same order, so backed products are
  **bitwise equal to the in-memory ones, for every block size and thread count**. The four hand-written product
  loops are gone.
- **One read and one decode pass per block.** The blocks are planned once (`backed::plan_blocks`). Each block is
  read in one guarded HDF5 section, at the widths of the file, into buffers that the operator keeps for all blocks
  and all calls. One pass over its rows (columns of a CSC file), on the calling thread or on the team, checks every
  index against the sign and the minor extent, converts the indices to `int32` (or `int64` when the minor extent
  or the block's nonzeros need it) with a block-local `indptr`, converts the values to float64 and applies the
  lazy transform. Arrays that have the width of the file are decoded in place. float32 values without a transform
  stay float32, which the kernels widen exactly. A pass that needs only the pattern does not read `data`.
- **The buffers hold one decoded block.** A request for the block that is in the buffers reads nothing, so a
  matrix that fits one block is read once for any number of products, as before. (An operator with a resident
  store keeps every block instead: "Backed solves keep the matrix in memory when it fits".)
- **Non-canonical files are canonicalized during decode** (P8.7). A row with unsorted or duplicate indices is
  sorted, its duplicates are summed in stored order, and explicit zeros are kept: scipy's canonical form, as for
  in-memory input ("Non-canonical sparse input is canonicalized"). Duplicates are summed **before** the lazy
  transform (`log1p(a + b)`), in float32 for float32 values and in float64 otherwise. `rowStats` counts a
  duplicated entry once. Canonical files take no extra pass.
- **Team rule.** With GNU OpenMP, every parallel region of the backed sparse code uses the calling thread or the
  operator's whole team: the decode, the kernels, the copies of `core/views_arma.hpp`, the index scan of CSR
  column takes (it was capped at 8 threads) and the backed specificity scans (they used a team of the number of
  archetypes). No region sizes its team by a block width or a column count.
- **Interrupts stop within about one block.** Every pass calls `cancellation_point()` once per block (per slab of
  a dense matrix), outside the HDF5 sections and the OpenMP regions. The backed specificity, `vision`, marker
  statistics, guide calling and column-take bindings run through `interruptible()`; they released the GIL without
  it before and could not be interrupted.
- **`for_each_block(visitor, content)`** hands every decoded block to a visitor, in file order, as a
  `backed::DecodedBlock`: a canonical `SparseView` of the block with its outer range and its entry range in the
  file. The backed specificity scans use it; the operator has no `friend` left. It is the boundary the resident
  store of decoded blocks (below) and a future CUDA streaming path build on.
- **The byte estimate of a block is honest.** A nonzero counts its raw bytes plus the decoded bytes of the arrays
  that cannot be decoded in place (`backed::decode_bytes_per_nnz`): 12 bytes for float64 values with int32
  indices. It was a fixed 16, while a chunk really took 32 to 48. An explicit `backed_target_chunk_mb`
  (`io_target_chunk_bytes`) and the automatic 256 MiB cap therefore hold 4/3 as many nonzeros for such files; the
  automatic target below the cap is unchanged. A block holds at most 2^31 - 1 nonzeros, unless one row has more.

**Rationale:**

- A pass was limited by its serial decode, not by its products: 1.6 s per pass over `scale_25k` against 0.35 s
  for the raw read. Every chunk allocated and zero-filled 32 bytes per nonzero, HDF5 converted the values and the
  indices to 64 bits, and two more serial passes copied and checked the indices.
- The products ran on teams of the block width, so one-column products were serial, and with libgomp the team
  changed size between regions (Finding 1 of `plans/core_cleanup/linux_mkl/PRE_P8_LINUX_RESULTS.md`).
- Adding up per-block results would have made the output depend on the block size. Adding into one output, block
  after block, keeps the order of the additions, which is why the tier is T0 and not T2.
- Measured on the Xeon 8581C (48 threads, GCC 13, OpenBLAS, libgomp, warm page cache, default `chunk_size=8192`):

  | One pass `S' D` | Before P8 | Now | Raw h5py read of `data` and `indices` |
  |---|---:|---:|---:|
  | `scale_25k` (65M nonzeros), 1 / 8 / 40 columns, 48 threads | 1.61 / 1.62 / 1.67 s | 0.22 / 0.22 / 0.26 s | 0.34-0.37 s |
  | `scale_25k`, 1 thread | 1.72 / 2.48 / 6.46 s | 0.37 / 0.52 / 0.92 s | |
  | system time and page faults per pass, `scale_25k` | 1.0 s, 0.5M | 0.12-0.22 s, below 1,000 (7,300 with 40 columns) | 0.24-0.27 s, 1,800 |
  | `scale_200k` (519M nonzeros), 1 / 8 / 40 columns, 48 threads | 14.3 / 17.1 / 17.1 s | 1.57 / 1.65 / 1.84 s | 2.56-2.79 s |
  | system time and page faults per pass, `scale_200k` | 8.5-9 s, 4.1M | 0.9-1.1 s, 16,000 | 1.9-2.0 s, 17,000 |
  | peak RSS of a process that runs passes only, `scale_25k` | 501-536 MB | 135-154 MB | |
  | `run_svd`, `scale_25k`, Lanczos / Halko, 48 threads | 44-46 / 20 s | 6.0 / 3.3 s | |
  | `run_svd`, `scale_200k`, Lanczos / Halko, 48 threads | 351-353 / 159-160 s | 42 / 21 s | |

  At 48 threads a pass with one column is 93% read, 1% decode and 6% products (82%, 1% and 15% with 40
  columns). On one thread it is 58% read, 11% decode and 28% products.

**Effect:**

- T0 for canonical files. All 3,168 reference hashes of `tests/backed/reference_products.py` and the 216 of
  `scale_25k` are unchanged (products, indicator products, row statistics, column takes, both specificity variants,
  `run_svd`; CSR, CSC and dense files; three chunk sizes; 1, 8 and 48 threads; three transforms), and every
  untransformed product equals the in-memory kernels bit for bit. 832 further hashes of cases the script does not
  cover are unchanged too: specificity with negative values (the support passes), and dense takes of more than
  4,096 rows.
- T2 for files that are not canonical: duplicates are summed, and summed before the transform. Before, the
  products added `log1p(a) + log1p(b)`, the dense take of a CSR file kept the last duplicate, and `rowStats`
  counted each duplicate.
- The `target_chunk_nnz` of an operator with an explicit byte target or at the cap changes with the byte estimate
  (above). Results do not depend on the blocks.

**Known edges:**

- **Specificity of a CSC file with a negative minimum** still depends on the thread count in the last digits: with
  more than one thread and more than one column, the support pass scales the sum of the memberships of a gene;
  otherwise it adds the scaled memberships one by one. The choice is unchanged (T0); unifying it is T2.
- **Specificity with non-finite stored values:** `Obs` is now the product `S' H` of the kernels for every thread
  count. The former parallel loop skipped cells with a zero membership, so an infinite value of such a cell gave a
  finite `Obs` with several threads and NaN with one.
- **Small matrices that fit one block.** The kernels check indices and prefetch, and the sums of `rowStats` are
  separate passes. On a 3,000 x 2,000 matrix that stays in the buffers, a product or a row statistic takes 0.2 to
  0.6 ms more than the former loops (0.4 against 0.2 ms for one column on one thread; 0.9 against 0.25 ms for an
  indicator product at 8 threads). With more than one block every case is faster than before.
- **Kernel calls per block use a higher parallel threshold** (`block_execution_policy()`, 131,072 multiply-adds
  instead of 32,768, GNU OpenMP only): a call on a block follows a serial read, and below that the calling thread
  was faster than the team. One case is still slower than before this slice at 48 threads: `S X` with 40 columns
  on blocks of 4 rows (6,800 nonzeros), 1.5 against 1.1 s per pass over `scale_25k`.
- **A team on every CPU is sensitive to other load.** On the idle machine a region on 48 threads costs 8-15 us
  while the team is still spinning and about 0.15 ms after a read of 30 ms (0.07 ms on 8 threads); per pass over
  `scale_25k` that is below 1%. In one of three timing runs, four products of small fixtures took 6 to 420 ms
  instead of 0.1 to 2 ms at 48 threads, for a few seconds.
- The dense operator keeps its threshold of 2^20 values for the `log1p` pass and its BLAS products ("Lazy
  transforms use the exact `log1p`"): a whole-team region between BLAS calls made a 600 x 400 fixture 10 to 20
  times slower at 48 threads. The two loops over the archetypes at the end of a specificity computation keep a
  team of the number of archetypes for the dense and the in-memory paths, for the same reason.

**Related:**

- `src/libactionet/include/io/backed_h5ad/backed_sparse_matrix_operator.hpp`, `decoded_block.hpp`,
  `block_planner.hpp`; `src/libactionet/src/io/backed_h5ad/block_decode.hpp`;
  `src/libactionet/src/annotation/specificity.cpp`; `src/libactionet/context/DECISIONS.md` "Backed sparse
  operators decode blocks and run the shared kernels".
- `tests/backed/test_backed_block_products.py` (the permanent gate, stored dtypes, invalid and non-canonical
  files, pattern-only passes), `tests/backed/test_backed_interrupt.py`, `tests/backed/reference_products.py`;
  `src/libactionet/tests/test_block_decode.cpp`, `test_backed_h5_layer.cpp`.
- `tests/benchmark_backed_pass.py`, `tests/benchmark_backed_block_overhead.py`; `plans/core_cleanup/RESULTS.md`
  (P8, slice C).
- `plans/core_cleanup/P8_backed_compute_operators.md` (P8.7, P8.8, P8.9, P8.14).

### Backed solves keep the matrix in memory when it fits (P8.11, 2026-12-29)

**Decision:**

- **Resident mode is on by default for solves.** `run_svd`, `reduce_kernel`, `reduce_kernel_from_svd`,
  `correct_batch_effect` and `correct_basal_expression` take `backed_resident: bool | "auto" = "auto"` and
  `backed_resident_budget_mb: float | None = None`. With `"auto"`, a backed sparse matrix whose decoded size fits
  the budget is kept in memory once the first pass has read it, and the other passes read nothing. The memory is
  freed when the call returns. This is decision 1 of P8, confirmed by the user on 2026-12-29.
- **Decoded size:** 12 bytes per stored value for float64 values with int32 indices (0.8 GB for 65M values, 6.2 GB
  for 519M), 8 for float32 values without a lazy transform, plus 4 bytes per row (per column of a CSC file) and
  per block. The operator knows it before it reads anything (`resident_decoded_bytes`).
- **Default budget:** `min(0.25 * memory limit, 0.5 * memory available now)`, computed in Python
  (`actionet.io._resident`) right before the operator is opened, after an automatic decompression.
  - *Memory limit:* the smallest of
    - the physical memory (`MemTotal`);
    - the limit of the process's cgroup and of every parent, found through `/proc/self/cgroup` and
      `/proc/self/mountinfo`: `memory.max` and `memory.high` of cgroup v2, `memory.limit_in_bytes` of the v1 memory
      controller. `max`, negative values and values of 2^60 or more mean no limit;
    - the address-space limit of the process (`RLIMIT_AS`, `ulimit -v`), if it has one.
  - *Available memory:* `MemAvailable`; under a cgroup limit, what is left of it if that is less, for every
    limited level; under `RLIMIT_AS`, what is left of the address space.
  - What is left of a cgroup limit is the limit minus the usage (`memory.current`, `memory.usage_in_bytes`)
    **without the file cache of the group** (`inactive_file + active_file` of `memory.stat`; the `total_` fields
    in v1).
  - Without `/proc`: the physical memory from `os.sysconf` or, on Windows, `GlobalMemoryStatusEx`; the available
    memory from `GlobalMemoryStatusEx` or from `psutil` if it is installed. If the available memory is unknown the
    budget is a quarter of the limit; if the limit is unknown it is 0.
- **`backed_resident` values:** `False`: budget 0, the solve streams. `True`: the matrix is kept whatever its size
  (the largest budget). `"auto"`: the default budget, or `backed_resident_budget_mb` MiB, which is taken as given
  and is not limited by the memory of the machine. Any other value raises `ValueError`, also for in-memory input;
  a budget must be finite and above 0. In-memory inputs ignore valid values, like the other `backed_*` options.
- **Only solves keep the matrix.** `open_backed_operator_for(..., resident=False, resident_budget_bytes=None)`
  defaults to off: column reads, specificity, `annotate_cells`, guide calling and row statistics make one or two
  passes and keep nothing. `run_actionet` does not read the expression matrix and has no such option.
- **The C++ core has no policy.** `_core.create_backed_operator(..., resident_budget_bytes=0)` passes bytes, and
  the operator keeps its blocks when all of them fit (`src/libactionet/context/DECISIONS.md`, "Resident store of
  decoded blocks"). If an allocation for the store fails, the operator frees it and streams.
- **Dense files ignore the option.** A dense backed matrix is read on every pass ("Dense backed matrices stay
  slow" below).
- **Not a parameter of the result.** The option is not stored in `uns`: results are bitwise the same, and the
  records hold no other I/O option either.
- **Messages.** With `verbose=True`, `run_svd` and `reduce_kernel` log one line on the `actionet` logger that says
  whether the matrix is kept and how large it is. Nothing is logged or warned otherwise.

**Rationale:**

- A pass over a backed file is limited by its serial HDF5 read, and a solve makes 12 (Halko `run_svd`), 14
  (Halko `reduce_kernel`) or 28 to 42 (Lanczos) of them. Kept, the matrix is read once.
- Measured on the Xeon 8581C (48 threads, GCC 13, OpenBLAS, libgomp, files in the page cache; one run per
  configuration, each in its own process; `tests/benchmark_backed_resident.py`). Streaming -> resident:

  | 30 components, seed 0 | 25k, 8 threads | 25k, 48 threads | 200k, 8 threads | 200k, 48 threads |
  |---|---:|---:|---:|---:|
  | `run_svd`, Halko (s) | 4.41 -> 2.34 | 3.08 -> 1.05 | 32.5 -> 17.7 | 22.0 -> 7.61 |
  | `run_svd`, Lanczos (s) | 6.79 -> 1.45 | 6.30 -> 0.87 | 50.1 -> 10.9 | 47.3 -> 5.87 |
  | `run_svd`, peak RSS (GB) | 0.41-0.42 -> 1.06-1.07 | 0.40-0.41 -> 1.05-1.06 | 0.56-0.61 -> 6.66-6.72 | 0.55-0.61 -> 6.66-6.71 |
  | `reduce_kernel`, Halko (s) | 5.76 -> 4.02 | 4.66 -> 2.70 | 38.8 -> 25.4 | 28.5 -> 15.8 |
  | `reduce_kernel`, Lanczos (s) | 9.50 -> 3.42 | 8.93 -> 2.61 | 52.8 -> 19.8 | 46.7 -> 14.7 |
  | `reduce_kernel`, peak RSS (GB) | 0.41-0.42 -> 0.82-0.83 | 0.40-0.42 -> 0.81-0.82 | 0.59-0.62 -> 4.66-4.70 | 0.58-0.62 -> 4.66-4.69 |

  `run_svd` reads the raw counts (float64: 0.78 and 6.23 GB kept). `reduce_kernel` reads the file that
  `normalize_anndata` wrote (float32: 0.52 and 4.16 GB kept), and its time includes writing the result, which
  rewrites the file: 1.7 s at 25k and 9.5 s at 200k. The peak is that of the whole process (Python and its
  imports take 0.23-0.33 GB before the call). GB are 10^9 bytes.
- One pass `S' D` at 48 threads, 1 / 8 / 40 columns (median of 3 runs): streamed 0.23 / 0.24 / 0.26 s at 25k and
  1.65 / 1.73 / 1.96 s at 200k; over the kept matrix 0.012 / 0.015 / 0.039 s and 0.10 / 0.13 / 0.31 s; the
  in-memory kernel on the same matrix 0.014 / 0.015 / 0.039 s and 0.13 / 0.14 / 0.33 s. The pass that fills the
  store takes 0.36 / 0.36 / 0.39 s and 2.73 / 2.73 / 2.97 s: new memory costs page faults and zeroing.
- The budget follows the job, not the machine: 25% of the physical memory alone can exceed the limit of a SLURM
  job. Half of the available memory keeps a machine that is already full from swapping.
- The file cache of a cgroup is charged to it, and a backed workflow fills it: the file it has just read or
  written. The limit minus the plain usage would shrink to nothing in a job that has done I/O, although the kernel
  gives that cache up under pressure. `MemAvailable` counts the cache of the machine as available in the same way.
  (On this machine the user slice was charged 63 GB: 60 GB of file cache and 0.9 GB of anonymous memory.)
- On this machine the default budget is 50.6 GB (47.2 GiB): a quarter of 202.6 GB of physical memory, with no
  cgroup limit and 198-199 GB available.

**Effect:**

- T0. Results with resident mode are bitwise those of streaming, for every method, chunk size and thread count:
  all 3,168 reference hashes of `tests/backed/reference_products.py` and the 216 of `scale_25k` are unchanged
  with `--resident` (every sparse operator forced resident) and without it.
- Memory: a backed solve of a matrix that fits the budget now takes the decoded matrix on top of the few hundred
  MB of streaming, until it returns. `backed_resident=False` restores the former use.

**Known edges:**

- **The budget is a rule of thumb.** The memory is taken during the first pass; another process can take its own
  in the meantime. Linux overcommits, so an allocation that does not fit usually ends in the OOM killer, not in
  `std::bad_alloc`, and the fallback to streaming does not help there. Two solves at a time each take a budget.
  Limits that are set by other means (memory binding, a scheduler that kills by its own accounting) are not seen.
- **macOS:** without `psutil` the available memory is unknown and the budget is 25% of the physical memory.
  macOS and Windows were not run. No real cgroup limit was run either: the policy is tested with fake files, and
  the walk up the hierarchy was checked on this machine's unlimited v2 tree.
- **Not covered:** cgroup v1 swap accounting (`memsw`), hierarchies whose memory controller is mounted in more
  than one place (every matching mount is read), and a cgroup path outside the mount's root (only the mount
  point is read).
- **Column takes on a resident operator** use the kept blocks of a CSR file, and read the file for every column of
  a CSC take. No public function does this: takes open their operator without a store.
- **One-slice blocks.** A kept block costs about 0.3 kB outside the count. With `backed_chunk_size=1` on a
  matrix of 3 values per row the store takes 7 times its counted size.
- **`reduce_kernel` on backed data is now mostly writing.** At 200k, 9.5 of its 15.8 s (48 threads, Halko) are
  `persist_updates`, which rewrites the file. And a file that has just been rewritten is not in the page cache
  (12% of the 4.3 GB file after the run), so the first pass of the next call reads it from disk: 12 s instead of
  1.7 s here. Both are outside this slice.

**Related:**

- `src/actionet/io/_resident.py`, `src/actionet/io/operator.py`, `src/actionet/decomposition/svd.py`
  (`_open_solver_operator`), `kernel.py`, `src/actionet/tools/batch_correction.py`,
  `src/actionet/bindings/wp_io.cpp`; `src/libactionet/context/DECISIONS.md` "Resident store of decoded blocks".
- `tests/test_resident_budget.py`, `tests/backed/test_backed_resident.py`,
  `tests/backed/test_memory_regression.py` (Part E), `tests/backed/reference_products.py` (`--resident`),
  `tests/benchmark_backed_resident.py`; `src/libactionet/tests/test_backed_resident.cpp`.
- `docs/api/io.md` ("Keeping the matrix in memory during a solve"); `plans/core_cleanup/RESULTS.md` (P8, slice D1).
- `plans/core_cleanup/P8_backed_compute_operators.md` (P8.11, decision 1).

### Side products ride on the solve; the fused Halko pass on CSR files with cells >= genes (P8.10, 2026-12-29)

**Decision:**

- **Side products.** On a backed sparse file, `reduce_kernel` and the corrections no longer make a pass of their
  own for their setup product. The solve operator `S (I + C A')` needs only gene-side matrices; the cell-side
  products (`S [a1, 1]` of the kernel, `S [Z, C_prior w]` of a correction) are appended to the first forward
  product of the solve as extra columns (`SideProductOperator` in libactionet). This holds for Halko and Lanczos,
  for CSR and CSC files, streamed or resident, and does not depend on `fuse_normal`. In-memory input and dense
  backed files make the separate product as before.
- **The history check of a correction** on a backed sparse file therefore runs when that first forward product
  returns, inside the solve: after one pass, or two when the solver starts with the transposed product. It raises
  the same `ValueError` with the same message. The progress line `Solving for the corrected reduction ...` is
  then printed, and ended, before the error.
- **The fused pass is on by default.** A backed sparse operator on a CSR file with at least as many cells as
  genes computes a normal product (`Y = S P`, `Z = S' Y`) in one pass, with the bits of the two products. It
  reports this (`normal_matmat_is_fused`), and `svdHalko` then runs its fused variant: one pass per power
  iteration.
- **The rule: an operator fuses exactly when its file is CSR and cells >= genes** (equality included), unless
  `fuse_normal` is off. The rule depends on the storage format and the shape only, never on resident mode, the
  budget, the block size or the thread count.
  - With fewer cells than genes a CSR file stays unfused, also with `fuse_normal=True`: there is no way to force
    the fused pass from Python, and none is needed. Its results are bitwise those of the unfused solve.
  - CSC files stay unfused (decision 3 of P8). Dense files are unfused and make separate setup products (slice
    E). Lanczos cannot fuse.
- **`fuse_normal`** is an option of the operator only: `_core.create_backed_operator(..., fuse_normal=...)`,
  `open_backed_operator_for(..., fuse_normal=None)` and `_open_solver_operator(..., fuse_normal=None)`, where
  `None` is the default of the core (`_core.BACKED_FUSE_NORMAL_DEFAULT`, `backed::kFuseNormalDefault` in
  libactionet: `True`). `False` forces the unfused path for every file; every result is then bitwise what it was
  before the fused pass, and that of in-memory input. The public functions have no such parameter.
- **How it was decided** (2026-12-29). The slice first landed with the option off (parent `770f815`, libactionet
  `e3465d3`), because criterion (b) of its evidence gate failed as written (below). The user then gave this
  reasoning and left the choice of the rule to the review of the slice: in practice there are always more cells
  than genes; a dataset with fewer cells than genes would be small and almost certainly in memory. The rule above
  was chosen from it and from the evidence: where cells >=
  genes the fused solve is the unfused one up to rounding (gate (a)), and with fewer cells than genes the operator
  does not fuse, so the trade in the accuracy of the cell-side vectors that (b) showed never occurs.
- Halko's iteration count and the backed solver default are unchanged (slice G).

**Passes** (blocks read over blocks of a streamed operator; 30 components, the defaults; synthetic 1,200 x 1,000
in 37 blocks, and test files of 600 x 400, 500 x 500 and 400 x 600; on `scale_200k` Halko reads 6 passes for
`run_svd` and 7 for `reduce_kernel`, on `scale_25k`, which has fewer cells than genes, 12 and 13):

| | `run_svd` | `reduce_kernel` | `S' D` + correction |
|---|---:|---:|---:|
| Halko, before P8.10 | 12 | 14 | 1 + 13 |
| Halko, CSR file with cells >= genes (`iters + 1`, `iters + 2`) | 6 | 7 | 1 + 6 |
| Halko, CSR file with cells < genes, CSC file, or `fuse_normal=False` (`2 * (iters + 1)`, `2 * (iters + 1) + 1`) | 12 | 13 | 1 + 12 |
| Lanczos on the synthetic data, before P8.10 | 56 | 72 | 1 + 69 |
| Lanczos on the synthetic data, now | 56 | 71 | 1 + 68 |

**Evidence** (the gate of P8.10, run on the first version of the slice, in which `fuse_normal=True` fused every
CSR file and the option was off by default; "fused" and "unfused" below are that option on and off. Xeon 8581C,
48 threads, GCC 13, OpenBLAS, libgomp; 30 components; `run_svd` on raw counts, `run_svd` with the lazy
log-normalization, and `reduce_kernel` on the log-normalized matrix; `tests/benchmark_backed_fused_halko.py`):

| Criterion of P8.10 | Result | Verdict |
|---|---|---|
| (a) cells >= genes: fused against unfused, sigma within 1e-6 and subspace sines within 1e-4 | `scale_200k` (200,000 x 31,728), seeds 0-4: sigma within 1.6e-14, sines within 1.7e-12. Synthetic (1,200 x 1,000): 6.7e-15 and 1.5e-13. | holds: **fused here** |
| (b) cells < genes: fused sigma error against a reference no larger than unfused, for every component | `scale_25k` (25,000 x 31,728), against ARPACK (`tol=1e-13`; the library's Lanczos is within 5e-9, 1.5e-7 and 1.2e-8 of it). Seeds 0-4: fused is no worse in 8 to 24 of the 30 components, never in all. | fails as written: **not fused here** |
| (c) CSR against CSC file of one matrix | The unfused CSC results are the bits of the unfused CSR ones (synthetic and `scale_25k`). Fused CSR against unfused CSC: 6.7e-15 in sigma on the synthetic data; on `scale_25k` 0.05-0.18% (raw counts) and 1.0-2.8% (log-normalized, kernel) in sigma, with largest sines of 0.1-0.2 and 0.5-1.0. | with the rule: rounding apart where cells >= genes, the same bits otherwise |
| (d) `run_action` on the P0 synthetic from the fused and the unfused reduction is T1 | Assignments and both support patterns identical; `C` and `H` within 1.1e-11. | holds |
| (e) wall time | below | recorded |

What `scale_25k` shows beyond the verdict on (b):

- **The singular values are as accurate.** Seeds 0-4, fused | unfused: worst error 2.9e-3 | 2.0e-3 (raw counts),
  4.5e-2 | 4.5e-2 (log-normalized), 4.3e-2 | 4.1e-2 (kernel); mean error 1.2e-4 | 1.3e-4, 2.8e-3 | 2.4e-3,
  3.7e-3 | 3.2e-3. Over 30 seeds the means are 1.42e-4 | 1.67e-4, 2.59e-3 | 2.56e-3 and 3.42e-3 | 3.35e-3, each
  pair within 1.5 standard errors, and fused is no worse in 51.9%, 47.9% and 49.2% of the 900 comparisons.
- **The criterion cannot be met by two equally accurate randomized variants.** The fused variant sketches the
  genes, the unfused one the cells; each component is then better in one or the other by chance. On `scale_200k`,
  where the two agree to 14 digits, fused is "no worse" in 6 to 19 of 30 components. For the leading dozen
  components both errors are below 1e-8, and the comparison depends on the last digits of the reference.
- **The vectors trade sides.** Each variant is more accurate on the side it does not sketch. Against the subspace
  of Lanczos, for the leading 20 components over 30 seeds, the fused sine is 1.5, 1.6 and 1.7 times the unfused
  one on the cell side (kernel: 2.1e-2 against 1.3e-2) and 0.56, 0.60 and 0.67 times on the gene side. With
  cells >= genes both variants sketch the genes and nothing changes. This is why a file with fewer cells than
  genes does not fuse: the cell side is what `S_r` and ACTION use.
- **Fused against unfused is like one seed against another**: two unfused seeds differ by 0.08-0.09% (raw counts)
  and 1.1-3.3% in sigma, with largest sines of 0.12-0.14 and 0.5-1.0. The weakest of 30 directions is loosely
  determined at 5 iterations in every regime, fused or not.

Wall time of the gate (e): Halko, seed 0, one run per configuration in its own process, fused pass off -> on
in the first version, where the 25k file fused too (seconds; `tests/benchmark_backed_resident.py solve --fuse`):

| | 25k, 8 threads | 25k, 48 threads | 200k, 8 threads | 200k, 48 threads |
|---|---:|---:|---:|---:|
| `run_svd`, streamed | 4.29 -> 3.23 | 3.29 -> 2.01 | 33.4 -> 23.6 | 22.5 -> 13.3 |
| `reduce_kernel`, streamed | 5.59 -> 4.69 | 4.43 -> 3.49 | 37.2 -> 31.2 | 26.7 -> 21.2 |
| `run_svd`, resident | 2.50 -> 2.52 | 1.12 -> 1.09 | 17.7 -> 17.7 | 7.64 -> 7.36 |
| `reduce_kernel`, resident | 3.91 -> 4.00 | 2.52 -> 2.52 | 26.2 -> 26.8 | 16.7 -> 16.6 |

Streamed, the read time halves (200k `run_svd`: 17.6 -> 8.7 s); the products, the dense work between passes and,
for `reduce_kernel`, the rewrite of the file remain. Peak memory is within 40 MB in every pair.

Wall time with the rule: streamed (`backed_resident=False`), Halko, seed 0, `fuse_normal=False` -> the default;
three runs of each, alternating, each in its own process; median and range in seconds:

| | 8 threads | 48 threads | passes read |
|---|---:|---:|---:|
| `run_svd`, 200k (fused by default) | 31.6 (30.9-31.8) -> 22.7 (22.5-23.7) | 21.2 (21.0-21.9) -> 13.1 (13.0-13.4) | 12 -> 6 |
| `reduce_kernel`, 200k (fused by default) | 37.6 (37.0-37.7) -> 31.0 (30.8-31.2) | 27.3 (26.2-27.4) -> 21.5 (21.2-22.0) | 13 -> 7 |
| `run_svd`, 25k (never fused) | 4.56 (4.38-4.62) -> 4.36 (4.30-4.50) | 3.19 (3.10-3.22) -> 3.13 (3.13-3.21) | 12 -> 12 |
| `reduce_kernel`, 25k (never fused) | 5.90 (5.83-5.93) -> 5.73 (5.67-5.77) | 4.47 (4.41-4.55) -> 4.39 (4.31-4.47) | 13 -> 13 |

At 200k the default takes 0.72 and 0.62 of the unfused time for `run_svd` and 0.83 and 0.79 for `reduce_kernel`,
whose time includes the rewrite of the file. At 25k both settings make the same 12 and 13 passes and the times are
unchanged: the medians differ by 2 to 4% in favour of the setting that runs first in a pair (the default in the
table; with the order reversed 4.58 -> 4.57, 3.18 -> 3.28, 5.96 -> 5.94 and 4.44 -> 4.51 s). The 200k ratios
carry the same few percent of uncertainty.

**Rationale:**

- The setup products cost a pass each, and a pass over a streamed file is limited by its serial read. The sparse
  kernels compute every column of a block on its own, so a wider block gives the same bits: the pass is saved at
  no change in results. BLAS does not promise that, so dense input keeps its separate product.
- **Fused where it is the same computation.** With cells >= genes the fused and the unfused variant of Halko
  sketch the genes and apply the same polynomial of the matrix to the same sketch; they differ in the order of
  their operations only. Measured: 1.6e-14 in the singular values and 1.7e-12 in the sines of the subspaces at
  200k. Half the passes at no change in accuracy, for the shape that real data have.
- **Not fused where it would be another result.** With fewer cells than genes the two variants are two
  approximations: equally accurate in the singular values, but the fused one is 1.5 to 1.7 times less accurate in
  the leading cell-side vectors, which `S_r` and ACTION use, and a CSR and a CSC file of one matrix would differ
  at the percent level, because a CSC file cannot fuse. With the rule neither happens. The price is that a
  streamed file of that shape keeps its 12 passes (3.3 instead of 2.0 s for `run_svd` on `scale_25k` at 48
  threads); such data are small and almost always fit the resident budget, where fusing saves nothing.
- **By format and shape only,** so that a result does not depend on the memory of the machine, the block size or
  the thread count.
- The gate's rule was: default on only if (a), (b) and (d) hold as written. (b) cannot hold for two equally
  accurate randomized variants (above). The decision replaces it by a rule under which (b) does not arise.

**Effect:**

- **Side products: T0.** With `fuse_normal=False` every result is bitwise what it was before P8.10, for every
  input kind: 666 hashes of solves, kernel reductions, corrections and their errors agree with the build before
  the change (Lanczos and Halko; in memory and backed; CSR, CSC and dense input: 514 on the synthetic data, 152
  on `scale_25k`), and all 3,384 reference hashes of `tests/backed/reference_products.py` (3,168 of the small
  fixtures, 216 of `scale_25k`) are unchanged, streamed and resident. A backed sparse `reduce_kernel` and a
  correction read the file once less.
- **The fused default: T3 (item 2 of the program), T1 in size.** Halko results on backed CSR files with cells >=
  genes change in their last digits: `run_svd`, `reduce_kernel` and the corrections, for which Halko is the
  backed default. Nothing else changes:
  - of the reference hashes, the 72 `svd_halko` hashes of the four CSR fixtures (3,000 x 2,000) and no other,
    streamed and resident; the new references are `ref_sliceD2_small.json` and `ref_sliceD2_large.json`;
  - on `scale_25k` (fewer cells than genes) 120 hashes of solves, kernel reductions and corrections with Halko
    and Lanczos, on the CSR and the CSC file and in memory, equal the build before P8.10;
  - CSC files, dense files, every Lanczos result and every in-memory result are bitwise unchanged.
- **CSR and CSC files of one matrix** gave the same Halko bits before. Now they differ by rounding (T1) when
  cells >= genes (6.7e-15 in sigma and 1.5e-13 in the sines on the synthetic data) and not at all otherwise.
  For the same reason Halko on a backed CSR file with cells >= genes no longer gives the bits of in-memory input.
- **Goldens:** the `reduce_kernel_backed` step of `synthetic_backed` (1,200 x 1,000) moves in `csr/S_r`, `csr/U`
  and `csr/sigma` by 2.8e-14, 9.4e-14 and 3.1e-13 (T1); `csr/A`, `csr/B` and every `csc/*` item keep their bits.
  Whether and when the committed golden was recaptured is recorded in `plans/core_cleanup/RESULTS.md` (slice D2).

**Known edges:**

- **The variant is not recorded in `uns`.** It follows from the storage format and the shape of the file, and
  `fuse_normal` is not a parameter of the public functions.
- **The same data can differ in the last digits** by how they are stored: CSR against CSC, and backed CSR against
  in memory, when cells >= genes and the solver is Halko.
- **The first fused pass is wider than it needs to be.** The wrapper appends the side columns to the whole normal
  product, so `S' (S R)` is computed for them and dropped: `l + 2` columns for the kernel, `l + q + 1` for a
  correction of `q` directions, in one pass of six.
- **A correction of other data fails later**: after the first forward product of the solve instead of before the
  solve.
- **The driver does not look at the shape.** `svdHalko` runs the fused variant on any operator that reports a
  fused pass. The backed sparse operator reports it by the rule; an operator written elsewhere that reported it
  with fewer rows than columns would get the other approximation. The dense backed operator reports none; if it
  ever fuses it should follow the same rule.
- **Not run:** macOS, MKL, LLVM and Intel OpenMP.

**Related:**

- `src/libactionet/include/decomposition/side_product_operator.hpp`, `matrix_operator.hpp`, `svd_halko.hpp`;
  `src/libactionet/include/io/backed_h5ad/backed_sparse_matrix_operator.hpp`, `backed_options.hpp`;
  `src/libactionet/context/DECISIONS.md` "Fused normal product and side products".
- `src/actionet/io/operator.py`, `src/actionet/decomposition/svd.py` (`_open_solver_operator`),
  `src/actionet/bindings/wp_io.cpp`.
- `tests/backed/test_backed_fused_normal.py`, `tests/backed/reference_products.py` (`--fuse-normal`);
  `src/libactionet/tests/test_decomp_utils.cpp`, `test_kernel_correction.cpp`, `test_backed_resident.cpp`.
- `tests/benchmark_backed_fused_halko.py`, `tests/benchmark_backed_resident.py` (`--fuse`);
  `docs/api/io.md` ("Passes over the file, and the fused pass"); `plans/core_cleanup/RESULTS.md` (P8, slice D2).
- `plans/core_cleanup/P8_backed_compute_operators.md` (P8.10, decision 3).

### Passes over a backed sparse file read the next block ahead (P8.11, 2026-12-30)

**Decision:**

- **Prefetch is on by default** (`backed::kPrefetchDefault`, `_core.BACKED_PREFETCH_DEFAULT`). In a pass over a backed
  sparse matrix, one I/O thread reads the raw bytes of block `i+1` while the calling thread decodes and uses block
  `i`. Blocks, order and arithmetic do not change, so results are bitwise the same. `prefetch` is an option of
  `_core.create_backed_operator` and `open_backed_operator_for` (`None`: the default of the core); the public
  functions have none.
- **Thread rules.** The I/O thread only reads: no decode, no OpenMP region, no cancellation poll. It takes the HDF5
  guard per block as every reader does ("HDF5 calls are serialized"), and so h5py's lock and the GIL for a moment
  when libhdf5 is shared. It lives within one pass. The calling thread waits for it, so a pass must not start with
  the GIL or an `H5Guard` held; the bindings release the GIL.
- **The I/O thread needs a CPU.** An operator whose team would run on every CPU of the process uses one thread
  less, in all its regions and in the solver, so the team size stays constant (the libgomp rule). Such a pass reads
  ahead only while its own work is at least 15% of its read time. With fewer than 6 threads, or with a resident
  store, a full team is left as it is and does not read ahead.
- **An error of a read** is raised when its block is due, after the blocks before it, as without prefetch.
- Blocks below 1 MiB of raw bytes, column takes and dense files do not read ahead.

**Rationale:**

- Reading is 55 to 93% of a streamed pass and was strictly serial with the computation. Median of three alternating
  runs (Xeon 8581C, 48 hardware threads, file in the page cache; 30 components), off -> on:

  | Streamed | 8 threads | 48 threads |
  |---|---:|---:|
  | `run_svd`, 200k, Halko (the criterion) | 25.1 -> 16.0 s | 16.1 -> 12.0 s |
  | `run_svd`, 200k, Lanczos | 51.3 -> 45.6 s | 52.6 -> 52.7 s |
  | `run_svd`, 25k, Halko | 4.85 -> 3.20 s | 3.65 -> 3.20 s |
  | `run_svd`, 25k, Lanczos | 7.63 -> 6.64 s | 7.44 -> 7.13 s |
  | `reduce_kernel`, 200k, Halko | 34.0 -> 27.0 s | 21.9 -> 19.0 s |

  The rule set beforehand was: on if the criterion saves 10% at 8 and at 48 threads and nothing gets more than 2%
  slower.
- Without the CPU rule the 48-thread criterion saved only about 5%: the thread that shared its CPU with the reads
  held up every region, and the products took twice as long. Without the 15% rule, passes with 1 or 8 columns on a full
  team were up to 8% slower, since they have almost no work to overlap and the read is up to a tenth slower next to
  a busy team.

**Effect:** T0. Memory: a pass holds one more raw block (about 125 MB at 200k and the default chunk size).
The block plan does not count it: counting it would shrink the blocks of an operator at its byte limit.

**Known edges:**

- **CPU quotas are not seen.** The rule counts the CPUs of the affinity mask. Under a cgroup CPU quota below it, the
  I/O thread takes its time from the team's share.
- **HDF5's own buffers.** For compressed files the I/O thread's allocator arena keeps some of the library's
  decompression buffers (14 MB in the memory test, with HDF5 2.3.1). They do not grow from pass to pass.
- **A resident solve on every CPU** reads its first pass without prefetch.
- **Not run:** macOS, MKL, LLVM and Intel OpenMP.

**Related:** `src/libactionet/context/DECISIONS.md` "Read-ahead of the next block"; `docs/api/io.md` ("Reading ahead");
`tests/backed/test_backed_prefetch.py`, `src/libactionet/tests/test_read_ahead.cpp`; `plans/core_cleanup/RESULTS.md`
(P8, slice D3).

### Column takes read the indices, then only the values they need (P8.12, 2026-12-30)

**Decision:**

- Reading columns of a backed CSR file scans `indices` block by block and then reads values only where an entry was
  found, for dense **and** for sparse output. The sparse take used to read and decode everything.
- Both reads use the operator's buffers, at the widths of the file.
- **How values are read.** By HDF5 point selection for at most 5% of the read units (4 KiB of a contiguous dataset, or a
  chunk), as before. New: for at most 50% of the chunks, if a chunk is at most 1 MiB (HDF5's default chunk cache)
  and there is at most one point per 256 values. Else with one read of the block's values.
- Blocks that are in memory already are used from there.

**Rationale:**

- Median of three alternating runs, 200k cells (519M nonzeros), 48 threads, file in the page cache:

  | Columns | Dense output | Sparse output |
  |---:|---:|---:|
  | 1 | 1.35 -> 0.55 s | 1.99 -> 0.57 s |
  | 10 | 4.15 -> 1.45 s | 2.08 -> 1.33 s |
  | 100 | 3.85 -> 1.42 s | 2.46 -> 1.48 s |
  | 1000 | 5.01 -> 2.57 s | 5.40 -> 2.10 s |

- For contiguous data 5% stays: from a cold disk, points at 5% of the 4 KiB units already take twice as long as the
  whole block (warm, a tenth of it).
- For chunked data HDF5 reads whole chunks either way. At 50% of the chunks points take 0.3 to 0.7 of the time of the
  block warm and 0.4 to 0.9 cold. A point costs about as much as reading 100 values, hence the second limit. A gene
  that is found in 1% or 4% of the cells is read in 0.6 and 0.9 s instead of 1.4 s with the old rule.

**Effect:** T0. All reference hashes are unchanged.

**Known edges:**

- **Corrupt files.** A sparse take with selected rows checks only those rows, as the dense take always did. An invalid
  index in a row that was not selected is no longer reported by it.
- A dense take holds the raw indices and the raw values of a block: up to 40 MB more at the default chunk size.
- **Many sparse takes on a matrix of one block** (about 4,000 cells at the default chunk size) scan the file each time
  instead of the decoded block: 0.1 ms more per take on 24,000 nonzeros.
- Chunks above 1 MiB get the rule for contiguous data.

**Related:** `src/libactionet/context/DECISIONS.md` "Column takes scan, read and scatter"; `docs/api/io.md`;
`tests/backed/test_backed_take_columns.py`, `tests/benchmark_backed_take_columns.py`; `plans/core_cleanup/RESULTS.md` (P8,
slice F).

### Dense backed matrices stay slow (P8.13 left out, 2026-12-30)

**Decision:** the rework of the dense backed operator (P8.13, slice E of P8) is not done. The operator stays supported
and correct, and its performance is a documented limitation. Decided by the user: a dense backed matrix is a rare
case.

**What it does not have:** a resident mode, read-ahead, the fused Halko pass, side products, native-width reads (HDF5
converts every value to double), slabs aligned to the HDF5 chunks, and column takes that read only their columns.
A pass over `scale_25k` stored dense (float32, 3.2 GB) takes about 8 s, against about 0.25 s sparse.

**Rationale:**

- Expression matrices are sparse. A dense one can be stored as CSR, or loaded into memory, where dense input is fast.
- The rework is as large as slice D3 and the riskiest one left: its products run in BLAS, so results would change in
  their last digits (T2).

**Reopen it** if a real workflow needs dense backed input. The findings and the design are kept in
`plans/core_cleanup/P8_backed_compute_operators.md` (P8.13).

**Related:** `docs/api/io.md` ("Dense backed matrices are slow");
`src/libactionet/include/io/backed_h5ad/backed_dense_matrix_operator.hpp`.

---

## In-memory SVD algorithm defaults

### Sparse in-memory: Lanczos. Dense in-memory: Halko

**Decision:**

- For **sparse** in-memory inputs, `auto` selects **Lanczos** (`"lanczos"`, formerly `"irlb"`).
- For **dense** in-memory inputs, `auto` selects **Halko**.
- Feng is no longer part of the public Python API (see "SVD algorithm strategy" above); the benchmark evidence that informed its retirement remains available.

**Rationale:**

- **Sparse:** With PI's clean-room Block Lanczos (`block_size = 8`, no transpose mirror; M4 Pro, 14 threads, `k = 30`, `tol = 1e-5`), Lanczos is now both **accurate** (max rel error of the singular values vs ARPACK `1.45e-7` on `scale_25k`, `1.25e-8` on `reduce_kernel`, `3.11e-9` on `correct_batch_effect`, `2.09e-9` on flat spectrum) and **faster than Halko-5** while using comparable memory (`+0.04-0.08x` RAM overhead):
  - `scale_25k` (`780 MB` f64): Lanczos `0.54 s` CSR / `0.50 s` CSC (`+58-86 MB`) vs Halko-5 `0.58 s` (`+56 MB`, `1.30%` error), Halko-10 `1.08 s`, and old IRLB `0.94 s` (`+1.05x` RAM). At `k = 50`: `1.37 s` vs old IRLB `3.30 s` (`2.4x` faster).
  - `scale_200k` (`6.23 GB` f64): Lanczos `3.92-4.10 s` CSR / `3.87 s` CSC (`+222 MB`, `0.035x`) vs Halko-5 `5.09 s` (`+202 MB`, `2.9%` error) and old IRLB `7.98 s` (`+6.5 GB`). `reduce_kernel` is `3.81 s` (`+277 MB`, `0.044x` f64) — saving 5.9 GB (22.3x less overhead) vs the deleted transpose mirror and `2.2x` faster than old IRLB.
  - Sparse `nnz` is 64-bit clean under `ARMA_64BIT_WORD`, so Lanczos carries no residual size limitation vs randomized methods.
- **Dense:** Halko remains the fastest dense in-memory algorithm: on `scale_25k` filtered dense (`25,000 x 14,764`, `2.95 GB`), Halko-5 takes `0.88 s` (`3.7%` err) vs Lanczos `1.22 s` (`1.6x` faster than old IRLB, `1.29 s` vs `2.04 s` side by side; faster than Halko-10's `1.39 s`). Feng narrowly trailed Halko (~5%) prior to retirement.

**Transposed copy of sparse input — removed in PI (2026-12-28):** The P4 audit (2026-12-25) added `SparseMatrixOperator::cache_transpose()` for IRLB's many single-vector products (about 144 at `k = 30`). PI deleted `cache_transpose()`, `mirror_`, and pybind `caches_transpose()`: Block Lanczos (`block_size = 8`) runs in 32-34 products of 8 columns, where cross-format `spmm_t` is amortized in L2 tiles and same-format `spmm` in `outer_block<8>` registers, making transpose mirroring both slower at `200k` (`5.14 s` vs `3.92-4.10 s`) and `+6.3 GB` heavier.

**Benchmark reference:**

- `tests/benchmark_svd_inmemory_defaults.py` — sparse and dense Lanczos-vs-Halko (historically IRLB-vs-Halko) benchmark across `{25k, 50k, 100k, 150k, 200k}` (dense capped at 100k to fit typical single-node RAM).
- Full results, ratio tables, PI Block Lanczos re-benchmarks, and reproduction commands: `docs/svd_algorithm_benchmark.md`.

**Status:** Confirmed (re-validated in PI, 2026-12-28; original D5 review 2026-12-24).

---

## BLAS policy for ACTION

### Shape-specialized dense kernels under coarse OpenMP parallelism

**Decision:**

- ACTION's outer OpenMP decomposition across archetype count `k` owns
  parallelism for the default AA workload. Since 2026-12-26, threads without a
  level of their own help with the running ones (below).
- Private column-major kernels handle copy, dot, scale, axpy, symmetric
  matvec, gemv, rank-one update, Gram, residual-product, norm, and
  normalization operations when the smaller matrix dimension is at most 128.
- Larger general-purpose matrices continue through the configured BLAS and
  Armadillo paths.
- The policy is based only on operation shape. There is no public API change,
  BLAS-vendor detection, new environment requirement, runtime BLAS-thread
  guard, import warning, or diagnostic Python API.
- Assignment results must remain identical across supported backends/thread
  counts; C and H comparisons use `rtol=1e-8`, `atol=1e-10`.

**Rationale:**

- Same-source measurement on the cached toy reduction was 9.40 s with MKL
  versus 79.36 s with OpenBLAS-OpenMP. SPA was backend-neutral; profiling
  isolated the gap to AA's high-frequency tiny/skinny BLAS dispatch.
- OpenBLAS runtime setters changed reported counts but did not reliably select
  its low-overhead serial path after initialization. The runtime-guard design
  on `bad-fix` is therefore rejected.
- Inline kernels keep the existing algorithm and coarse-grained OpenMP model
  while retaining vendor BLAS for shapes where its throughput is valuable.

**Deferred:**

- Near-MKL-parity redesign may evaluate batched active-set solves,
  blocked/fused AA updates, and convergence policy. Those changes require
  separate numerical and performance evidence because they reorganize the
  algorithm or alter semantics.

**Landed since (2026-12-25): workspace reuse.** AA and the active-set solvers
keep their buffers for a whole level, and write C and H straight into the
stacked matrices. The order of operations is unchanged, so results are bitwise
identical: on the synthetic goldens at 1, 4 and 8 threads, and on 25k real cells.
Each level runs as an `AAJob`, the unit a batched or device implementation would
replace.

**Landed since (2026-12-26): cheaper archetype (C) updates, same decisions.**

- `activeSet_arma` computes the gradient of every cell only to test for optimality,
  not after every step.
- Across AA iterations, `GradientScreen` remembers the cells with the smallest
  gradients at earlier tests. When a bound proves that no other cell can be the
  minimum, the scan over all cells is skipped. The result is bitwise that of a full
  scan.
- `run_action` takes about half the time (200k cells: 354 to 182 s at 8 threads, 159 to
  75 s at 48), for 2-4% more peak memory.
- T1: on 25k and 200k real cells, assignments are identical and C and H agree within
  1e-12, with OpenBLAS and MKL, at 1 to 48 threads.
- The residual matrix is gone. Each iteration forms `R H'` and `H H'` once, over fixed
  blocks of 4096 cells, with the residual of one cell at a time. The archetype updates
  need only these small matrices.
- Threads without a level run blocks of the running levels (`share_blocks`): from the start when there are more threads than levels, and otherwise
  once the levels run out. There are no nested teams, and results are bitwise identical at
  every thread count. Inputs below 4096 cells don't share. Approved by the user (D7).
- With these two, 200k cells take 131 / 67 / 36 s at 8 / 16 / 48 threads, still at T1.
  Approved by the user (D8).
- C is sparse from the decomposition to the output, because an archetype mixes about 12
  cells. It is made dense only when returned. Peak memory at 200k cells falls from
  2.2-2.5 to 1.5-1.8 GB. Approved by the user (D19).
- A warm start from the previous iteration was measured and rejected. It is about as
  fast, but the solver stops within a tolerance of 1e-5, so another starting point ends
  at another solution: 2-6 of 25k cells changed archetype per level.

**Related:**

- `plans/openblas_threading_and_odr_findings.md` (removed in `d34d9d6`; see git history)
- `tests/benchmark_action_blas_backends.py`

---

## ACTION numerical decision stability

### Meaningful simplex support, not exact floating-point positivity

**Decision:**

- ACTION's private numerical constants are named in the shared internal
  `utils_action_numeric_policy.hpp` header so CPU and future accelerator
  implementations use the same decision policy.
- A simplex coefficient represents meaningful support only when it is
  strictly greater than `1e-6`. The same predicate is used for landmark
  reproducibility and trivial-membership counting.
- SPA tie handling, AA convergence and singularity handling, active-set
  regularization/optimality decisions, H-landmark proximity, specificity
  pruning, merge effective-rank rounding, and assignment argmax retain their
  existing values and behavior.
- Exact discrete ACTION decisions are the reproducibility contract for a
  controlled input. C/H matrices are compared numerically rather than
  bitwise. Seeded `reduce_kernel` output is a separate reproducibility
  boundary and is not promised bitwise-identical across BLAS builds.

**Rationale:**

- Recomputing the toy reduction under two MKL builds changed the normalized
  ACTION input by at most `7.22e-16`. One active-set coefficient consequently
  changed from exact zero to `1.73e-18`; the former `C > 0` landmark test
  treated that roundoff residue as biological support and retained one extra
  archetype.
- Any support cutoff from `1e-16` through `1e-6` removed the observed flip.
  `1e-6` is selected because simplex coefficients are dimensionless and the
  existing membership filter already uses that value.
- Controlled margin analysis found no crossing in SPA, specificity,
  H-landmark proximity, merge rank, or final assignment. Changing AA
  tolerances or iteration limits would alter the fitted model and is not a
  parity repair.
- Replacing one elementwise comparison has no meaningful runtime cost and may
  slightly reduce merge work for numerically unsupported archetypes.

**Related:**

- `plans/openblas_threading_fix_handoff.md` (removed in `d34d9d6`; see git history)
- `tests/test_action_small_dense_kernels.py`

### `k_max` limit, pruning and input normalization (2026-12-25)

**Decision:**

- `k_max` is lowered to the number of components of the reduction (or of cells,
  if there are fewer), and to the rank SPA finds. `k_max=-1` asks for that
  maximum. Python warns when it lowers an explicit value, and records the value
  used as `uns["action_params"]["k_max_effective"]`. Decided by the user.
- SPA runs once, at `k_max`. Its picks at k are the first k of them.
- The rank is the number of picks whose squared residual exceeds `1e-12` of the first
  one's (2026-12-28, approved by the user). Before, only a residual of exactly 0 ended the
  range. Rounding rarely leaves one, so low-rank reductions ran extra levels that started
  from noise. The test is in `decomposeLevels`; `runSPA` and the merge are unchanged.
- An archetype with a constant H row counts as uncorrelated with the others in
  the specificity test. Without any spread in transitivity, no archetype is
  non-specific.
- A run in which every archetype is pruned raises `ValueError`, as do NaN or
  infinite reductions and `k_min < 2`. Since 2026-12-26 so do `max_iter < 1`, a NaN
  tolerance, and NaN or infinite input to the lower-level ACTION functions, except
  `run_simplex_regression`, where a bad column affects only itself.
- The active-set solvers raise `ValueError` when their active set is full.
- `run_action` normalizes cells in C++ (`l1NormalizeCells`): `|x|` is summed in
  component order in a plain loop, and the values are divided by the sum.
- A tolerance below machine epsilon means "run `max_iter` iterations". AA then ends early
  only if no archetype moved, when every later iteration would be the same. Decided by the
  user on 2026-12-26 (D18). It used to stop when two rounded residual norms were equal,
  which any change in rounding moved, and C with it by about 3e-8. Tolerances of machine
  epsilon and above work as before.

**Rationale:**

- Past the rank of the reduction, SPA picks from residuals around 1e-16. Those
  levels started from arbitrary cells and differed between platforms.
- One constant H row made every transitivity 0, which silently switched
  specificity pruning off for the whole run.
- The solvers used to write past their buffers in that case. It needs entries of
  about 100 or more, so normalized input is safe.
- A fixed summation order gives the same bits on every platform and thread
  count, and one implementation for Python and R. The core reads any layout, so
  this is also the only copy of the input.

**Effect:**

- T3 for `k_max` above the number of components; bitwise unchanged otherwise.
- The rank tolerance is T3 for `k_max` above the rank of a low-rank reduction, and an error if
  `k_min` is above it. Full-rank input is T0 (goldens, 25k real cells). On 136 low-rank inputs,
  noise past the rank is at most 1.6e-15; on 25k real cells the smallest residual is 2.3e-3.
- The correlations of the specificity test are summed over blocks of cells, without a
  centered copy of H (2026-12-26, D8, T1).
- T1 for the normalization: numpy summed pairwise. On the synthetic data and on
  25k and 200k real cells, archetypes and assignments are identical, and C and H
  differ by about 3e-11 at most.

**Related:**

- `plans/core_cleanup/P5_action.md` (P5.1-P5.4)
- `tests/test_action_contract.py`; `src/libactionet/tests/test_action_decomp.cpp`,
  `test_action_post.cpp`, `test_active_set.cpp`

---

## GPU backend scope and platform

### NVIDIA CUDA backend: Python-first, SVD-first

**Decision:**

- GPU support is an optional execution backend, not a new public SVD algorithm.
- The first GPU target is Halko-style randomized SVD for dense/sparse and
  in-memory/backed inputs.
- Disk-backed GPU SVD is a first-class v1 requirement; do not implement GPU SVD
  by calling CPU `MatrixOperator::matmat` and copying the result to device.
- Native CUDA toolkit primitives are the default implementation direction.
  RAFT/RAPIDS may be evaluated only as an optional spike after the product and
  streaming boundaries exist.
- PRIMME and Feng have been deleted; they are not GPU routes.

**Platform contract:**

- Linux x86_64 with NVIDIA GPUs is the production/runtime target.
- Windows 11 + WSL2 with NVIDIA GPUs is the developer hardware validation
  target.
- CUDA 12.2 is the minimum toolkit target. CUDA 11.x is out of scope.
- Supported hardware starts at SM 8.0 / Ampere. Pre-Ampere GPUs are out of
  scope.
- macOS remains CPU-only. Native Windows outside WSL2 is out of scope.
- GPU support is disabled by default and must not change CPU-only builds.
- R-facing GPU API work is deferred; Python is the first supported front-end.

**Rationale:**

- The scrapped PRIMME/cuBLAS attempt showed that GPU support needs explicit
  host/device ownership, streaming boundaries, runtime canaries, and hardware
  validation.
- CUDA 12.2 and Ampere+ keep the target aligned with current HPC and WSL2
  development hardware without adding a legacy CUDA 11.x support burden.
- Keeping backend policy separate from algorithm choice preserves the simplified
  SVD public surface.

**Related:**

- `plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md`
- `plans/GPU_INTEGRATION.md`
- `src/libactionet/plans/GPU_BACKEND_PLAN.md`

---

## Network construction parameters

### HNSW parameters auto-resolved in C++

**Decision:**

- `build_network` / `run_actionet` expose `M`, `ef_construction`, and `ef`
  (`network_M`, `network_ef_construction`, `network_ef`) as `Optional[int] = None`.
  `None` means auto; explicit values must be positive integers.
- `libactionet` owns resolution. `BuildNetworkParams` uses `0` as the auto
  sentinel (never exposed in Python); negative values are rejected.
- Rules, with `kNN = min(n-1, 5*round(sqrt(n)))`:
  - `M`: 16. Explicit values must be at least 2.
  - `knn`: `ef_construction = max(200, 4k)`, `ef = max(200, 5k)`. Explicit
    values are used as given.
  - `k*nn`: both `max(200, kNN)`. Explicit values are floored at `kNN`.
- Default outputs are unchanged for `k*nn` and for `knn` with `k <= 40`.
  `run_actionet(network_algorithm="knn")` with the default `network_k=100`
  now uses `ef_construction=400, ef=500` instead of `200/200`.

**Rationale:**

- Choosing HNSW parameters requires HNSW knowledge that users should not need.
  The fixed `200/200` defaults under-search for large `knn` `k`, which led the
  Perturb-seq pipeline to hard-code `4k/5k`; the `k=100, 400/500` baseline is
  also the one used by the scaling benchmark suite.
- Resolving in C++ keeps the `k*nn` `kNN` heuristic in one place and lets the R
  front-end adopt the same behavior (tracked in `src/libactionet/TODO.md`).

**Related:**

- `src/libactionet/include/network/build_network_core.hpp`
- `tests/test_build_network_params.py`

### Jensen-Shannon distance of `build_network` (2026-12-26)

**Decision:**

- The `jsd` distance evaluates one approximate logarithm per element (`fasterlog2`, as
  before) instead of three. The terms that depend on one cell only are computed once and
  stored after its coordinates in the search index.
- x86-64 builds contain SSE2, AVX2 and AVX-512 versions and choose one at runtime, whatever
  `-march` is. `build_info()["simd"]["jsd"]` reports it. The `l2` and `ip` distances still
  use hnswlib's compile-time choice.

**Rationale:**

- The distance took 86% of `build_network`, and `build_network` is the longest step of
  `run_actionet`. With 200k cells, k\*nn falls from 149 to 61 s at 14 threads and from 417 to
  158 s at 4 (macOS), and from 165 to 63 s at 16 threads and from 81 to 29 s at 48 (Linux).
- Portable builds are now as fast as `-march=native` ones for `jsd` (63 s each).
- AVX-512 is preferred over AVX2 by width only: they were equally fast on a Xeon 8581C. Their
  graphs have edge Jaccard 0.99998 (25k cells).
- The logarithms of a cell's own values were recomputed for every one of its distances.

**Effect:** T2. At one thread on 25k real cells, the k\*nn graph has edge Jaccard 0.99998 and weight
correlation 1.0000 with the old one, and the 30-NN graph 0.99992 and 1.0000. Rounding errors are about 6
times smaller. Where many neighbors are tied at the cutoff, more edges change: 5% of a 20-NN graph of
3,000 cells on 20 columns. Brute force differs from both graphs by as much there, and slightly less from
the new one.

**Related:** `src/libactionet/src/network/_hnsw_jensen_shannon.hpp`,
`src/libactionet/tests/test_jsd_distance.cpp`; P6.5 and P6.13 in
`plans/core_cleanup/P6_network_downstream.md`.

### Graph weights are float32 (2026-12-26)

**Decision:**

- `build_network` stores float32 weights in `obsp`, with int32 indices below 2^31 edges. The
  matrix takes over the buffers of the C++ core.
- Every consumer accepts float32 and float64 weights, so older files keep working.

**Rationale:**

- The core computes float32 weights; float64 was an exact widening that doubled their size in
  memory and on disk (457 MB at 200k cells).

**Effect:** T3 for the dtype only. Results computed from the same graph are bitwise identical.

### Network determinism (2026-12-26)

**Decision:**

- With several threads, `build_network` depends on the order in which threads insert cells, also
  with a fixed seed. That stays the default.
- `build_network(deterministic=True)` and `run_actionet(network_deterministic=True)` insert cells on
  one thread. The graph is then the same for every thread count and run on one machine.
- No determinism is promised across machines: the `jsd` version depends on the CPU, and hnswlib's
  level generator on the C++ standard library.

**Rationale:**

- Serial insertion costs about as much as half of a one-thread build, so it cannot be the default.
- Replacing the level generator would change every graph and still not make platforms agree.

**Related:** `tests/test_network_robustness.py`.

---

## Batch correction

### Orthogonalization basis and within-group designs

**Decision:**

- The orthogonalization entry points (`batch`, `basal`, dense, sparse, sparse
  labels, operator) project the correction basis `Z = orth(S' D)` off
  `span([A_prior, 1_g])` before deflating, where `A_prior` is the reduction's
  gene-side history (`varm[f"{key}_A"]`). The intercept augmentation
  (`A = [1 | Z]`, `B = [-mu | B]`) is removed; after the projection it is
  identically zero.
- `Z` and the perturbed-SVD residuals `P`, `Q` are orthonormalized with rank
  detection (relative tolerance `1e-10`). Dependent design columns drop only
  their own direction. Designs may be rank deficient.
- Every correction solves for the SVD of the corrected matrix (see "Kernel
  reductions and corrections are direct solves" below). This replaces the
  full Brand (2006) rank-k update used until 2026-12-24.
- Within-group batch correction is part of the Python API:
  `estimate_batch_groups`, `build_batch_design`, and `correct_batch_effect`
  parameters `groups`, `strata_key`, `depth`, `max_batch_frac`,
  `group_kwargs`, `decorrelate_from_reduction`. Batch one-hots are centred
  within cluster x stratum. The depth column is opt-in and experimental.
- Decorrelating the design from `[1_n, obsm[f"{key}_B"]]` (the prototype's
  constraint) is opt-in: `decorrelate_from_reduction=False` by default in
  `build_batch_design` and `correct_batch_effect`.
- Vanilla correction (`batch_key` only) stays the default. `groups="auto"` is
  not a general default and is not presented as the standard call in the
  docs. User guidance is organized by data regime
  (`docs/api/batch_correction.md`).
- `strata_key` accepts one `obs` column or a list of them. Each observed
  combination of levels is one stratum.
- Batch-confounded groups trigger a `UserWarning`. The diagnostic is computed
  on the clusters before merging and before strata, because batches may be
  nested in strata. It warns above either threshold:
  - more than 20% of cells in groups where one batch exceeds its dominance
    threshold (below);
  - size-weighted within-group batch entropy below 0.7 of the overall batch
    entropy.

  Both values are stored as `grouped_design["batch_confounding"]`.
- The dominance threshold, for both the merge and the warning, follows the size
  of each batch: `max(max_batch_frac, min(0.95, 1.5 x share))`, with `share` the
  batch's share of all cells and 0.3 standing in for `max_batch_frac=None`. The
  thresholds are recorded, one per batch in sorted order, as
  `grouped_design["batch_confounding"]["effective_max_batch_frac"]`.
  `max_batch_frac` must be in `(0, 1]`.
  - Decided by the user on 2026-12-27 (D21; T3). It replaces the provisional floor
    `1.5 / n_batches` of 2026-11-30, which flagged groups that mix batches of
    unequal size in proportion.
  - Evidence: 2-8-batch subsets of the MSN and Scn4b samples. With cell-type
    labels as groups, the warning fires in 3% of runs instead of 47%, and merging
    never raises (8% before). With batch-driven clusters it still fires in 98.5%
    of runs (100% before). The decisions are the same with all batches of both
    datasets, and on the 26-batch benchmark data.
  - Limit: a small batch can dominate a group that mixes batches evenly, because
    the group holds much more of that batch than the dataset does. With 2-4 batches,
    about 1% of cells are in well-mixed groups that only the new rule flags.
- Output changes (breaking): `batch_key`, `design`, and basal corrections no
  longer reflect the gene-mean direction back into the embedding, so their
  `sigma` and embeddings differ from earlier releases. The prototype design
  with more than 16 batches reproduces earlier outputs to `1e-13`.
  Default grouped corrections differ from the prototype design; pass
  `decorrelate_from_reduction=True` to reproduce it.
  `uns[f"{key}_reduction_params"]` gains `correction_rank`, and
  `grouped_design` records `decorrelate_from_reduction`.
- Missing batch labels raise `ValueError` in plain correction too, as missing
  group and stratum labels do (2026-12-27, decided by the user). Before, plain
  correction left these cells out of the batch directions but corrected them.

**Rationale:**

- Re-removing directions already removed by `reduce_kernel` (the gene-mean
  direction `a1` and the all-ones vector) reflected `s = S a1` back into the
  embedding as a depth-correlated axis. On the synthetic regression data this
  axis was the leading component (`sigma_1` 46.4 vs 36.6 after the fix).
- The silent rank-dependent switch between two different updates made results
  depend on the number of donors.
- The within-group design fixes the two limitations found on multi-region
  brain atlases: sequencing depth as the largest unwanted axis, and
  over-correction of biology that differs between strata (e.g. region).
- Decorrelation was needed on the old build to block the gene-mean
  reflection, which the C++ now prevents itself. Without the reflection, the
  constraint mainly keeps within-batch depth variation out of the
  correction, because `B` tracks depth.
- Two real datasets favoured turning decorrelation off (synthetic data
  favoured keeping it):
  - PFC/VMB atlas (1.15M cells, 129 donors): within-label depth R² fell from
    0.66 to 0.30. Same-label and same-region purity and sample mixing all
    improved in both the embedding and the ACTIONet graph.
  - Hm STR MSN: within-subtype depth R² fell from 0.80 to 0.64, with subtype
    and region purity within 0.005.
- A cross-dataset evaluation covered three regimes:
  - the atlas (composition-heavy, asymmetric depth);
  - MSN (strong technical batches, libraries re-sequenced across protocols
    and years);
  - Scn4b (littermates, no technical batch, one batch per mouse nested in
    genotype).

  It was scored on embeddings and ACTIONet graphs, and found:
  - **No configuration is best everywhere.** Vanilla is the safe default.
    Groups are needed when composition differs: they remove the vanilla
    endothelial leak on the atlas (graph 0.0147 to 0.0017; lineage labels
    0.0015; Region strata alone 0.0145) and on Scn4b.
  - **Auto groups fail under strong batch effects.** On MSN, 64% of cells
    were in batch-dominated clusters, and mixing was worse than vanilla
    (same-UID 0.30 vs 0.23; cell-class label groups 0.21). The warning
    thresholds separate MSN (64%, ratio 0.38) from the atlas (1.2%, 0.94),
    Scn4b (0.4%, 0.98) and every label grouping (ratio 0.95 or higher) at
    resolutions 0.02 to 1.0.
  - **Decorrelation off** is confirmed on MSN (graph mixing 0.21 vs 0.33)
    and Scn4b. On the atlas it is a trade-off: the prototype keeps more
    donor-level, phenotype-associated structure within sequencing date
    (76% vs 67% kept, emb). Phenotype strata do not recover it, so it is
    depth-linked.
  - **Batch-nested biology needs strata, especially with groups.** Comparing
    batches within a cell type isolates cell-type-specific condition
    effects. Scn4b genotype structure kept: vanilla 0.62, lineage groups
    0.42, lineage groups with Genotype x Condition strata 1.07 (graph).

**Related:**

- `src/libactionet/src/decomposition/orthogonalization.cpp`
- `src/libactionet/src/utils_internal/utils_decomp.cpp` (`orthonormal_basis`,
  `orthonormal_factor`)
- `src/actionet/tools/batch_correction.py`
- `tests/test_batch_correction_grouped.py`
- `plans/GROUPED_BATCH_CORRECTION_HANDOFF.md` (atlas validation: section 4c;
  MSN: section 4b)
- `plans/BATCH_CORRECTION_CROSS_DATASET_EVAL.md` (three-regime evaluation and
  the user guidance behind `docs/api/batch_correction.md`)
- `docs/api/batch_correction.md`
- R front-end follow-up tracked in `src/libactionet/TODO.md`

### Kernel reductions and corrections are direct solves (2026-12-24)

**Decision:**

- `reduce_kernel`, `correct_batch_effect` and `correct_basal_expression`
  return the truncated SVD of the matrix they describe, `S + B A'`, for
  in-memory and backed input. They no longer update a truncated SVD of `S`.
- `B = S C`, with `C` derived from the stored history `A` (`historyFilter`),
  so the solver works on `S (I + C A')` through `RightFilteredOperator` and
  never forms the dense matrix.
- Corrections take `svd_algorithm`, `max_iter`, `seed` and
  `allow_compressed`, with the same `auto` rule as `reduce_kernel`. *(Updated in PI, 2026-12-28:)* the earlier `k_solve = k + 2` workaround for IRLB was removed from `orthogonalization.cpp` because Block Lanczos's guarded thick restarts (`r >= k + max(8, b)`) natively retain guard Ritz vectors across restarts. The solver, its diagnostics and
  the layer are recorded in `uns[f"{key}_reduction_params"]`.
- A correction must be given the matrix its reduction was computed from.
  The stored `B` is checked against it during the `S Z` pass, with relative
  tolerance `1e-3`; a mismatch raises `ValueError`. *(P8.10, 2026-12-29:)* for
  a backed sparse file that product rides on the first forward product of the
  solve, so the check runs there, with the same error.
- `precomputed_svd` keeps the low-rank update and its width, and warns that
  the last component is unreliable. R's field entry points also keep it and
  are bitwise unchanged.

**Rationale:**

- The part of `S` that a rank-k SVD discards is missing from the update. The
  removed directions come back through it, about one bad trailing component
  per direction removed.
- On 25k cells (26 batches, k = 30), the worst singular value was 72% off in
  the kernel and 30% off after batch correction. Batch explained 42% of the
  variance of the worst corrected component. Now: 5e-9, 3e-13 and 0.2%.
- Batch-then-basal and basal-then-batch corrections now agree (5e-15 in
  sigma); before, they did not.
- Storing extra components instead was rejected: at 26 batches, 30 extra
  components still left 11 of 30 singular values more than 1% off (3% at
  worst), and the need grows with the number of batches.
- The tolerance separates legitimate differences on 25k cells (float32
  storage 4e-8, lazy against eager log transform 1.2e-4) from wrong data (one
  zeroed cell 5e-3; another log base, target sum or raw counts at least 0.15).

**Cost:** a correction costs about as much as `reduce_kernel`. At 200k cells
with PI Block Lanczos: `6.03 s` (`+541 MB`) in memory (the kernel takes `3.81 s`, `+277 MB`;
down from `12.3 s` / `8.7 s` with retired IRLB) and `47-51 s` backed with Halko.

**Limits:**

- Halko's own error remains: over seeds 0-2 on 25k cells, the worst singular
  value is up to 4.1% off in the kernel and 6.6% off after batch correction
  (with oversampling 10; "Halko oversampling is 10" above).
  Halko is the default for dense and backed data. Pass
  `svd_algorithm="lanczos"` (formerly `"irlb"`) for accurate results.
- Halko's iteration count is revisited with P8.10.

**Effect:** T3 for every reduction and everything computed from it. Results
from earlier versions cannot be reproduced exactly.

**Related:**

- `plans/core_cleanup/P4_kernel_reduction_svd.md` (P4.9)
- `src/libactionet/include/decomposition/right_filtered_operator.hpp`
- `src/libactionet/tests/test_kernel_correction.cpp`,
  `tests/test_direct_reduction.py`

### One correction core, label designs and reproducible history columns (2026-12-27)

**Decision:**

- Two bindings serve every correction and storage: `_core.design_product`
  computes the gene-space directions `S' D`, and `_core.orthogonalize` removes
  directions from a reduction. They replace seven bindings.
- `correct_batch_effect` keeps designs as labels. A within-group design is
  `D = E_batch - E_group P`, so `S' D` needs two label products and no
  cells x batches matrix on sparse data. `build_batch_design` still returns `D`.
- The columns a correction appends to `varm[*_A]` and `obsm[*_B]` no longer
  depend on rounding. T3 for these columns only, in R too; decided by the user.

**Rationale:**

- Those columns were an arbitrary basis of the removed directions. A change in the
  last digit of the data moved them by up to 0.5, so they differed between
  platforms, and the `batch_correction` goldens could not check them. Now they
  move by 1e-14.
- On 1M cells with 129 batches, the dense design took 2.1 GB, the labels take
  0.01 GB. The peak of a grouped correction falls from 2.3 to 1.2 GB.

**Effect:** `B A'`, `sigma`, `S_r` and `U` agree with the previous build within
3e-12. Ranks are identical: on 200k cells, dropped directions are at 1.4e-13 of the
largest and kept ones at 6e-3 or more, against a threshold of 1e-10.

**Related:** `tests/test_batch_correction_grouped.py`,
`tests/test_batch_correction_api.py`; P7.1-P7.3 in
`plans/core_cleanup/P7_batch_correction_imputation.md`.

### Corrected-reduction smoothing semantics (2026-12-27)

**Decision:**

- `smooth_kernel`, and `impute_features(method="pca")` through it, undo only the
  centering of `reduce_kernel`: the first two columns of `A` and `B`. The columns
  of corrections stay. T3 for corrected reductions, approved by the user on
  2026-11-30; other reductions are bitwise unchanged.
- If the second column of `A` is not all ones, the history is unknown: all columns
  are reversed, as before, with a `UserWarning`.

**Rationale:**

- Reversing every column put the removed directions back, so smoothing undid the
  correction. On 25k cells (25 batch directions), the largest share of a removed
  direction in a smoothed loading falls from 0.98 to 8e-11, and the largest batch
  R² of a component, before diffusion, from 0.39 to 0.04. Depth, which centering
  removes and smoothing restores, still differs between batches.

**Related:** `tests/test_smooth_corrected.py`; P7.6 in
`plans/core_cleanup/P7_batch_correction_imputation.md`.

---

## Build and platform

### OpenMP and Armadillo configuration are usage requirements of libactionet

**Decision:**

- Outside the R SHLIB build, `libactionet`'s OpenMP compile and link
  settings, its Armadillo macros (`ARMA_DONT_USE_WRAPPER`,
  `ARMA_BLAS_UNDERSCORE`, `ARMA_USE_LAPACK`, `ARMA_USE_BLAS`,
  `ARMA_64BIT_WORD`, `ARMA_OPENMP_THREADS`) and its include directories are
  `PUBLIC` usage requirements, so every consumer translation unit compiles
  Armadillo the way the library does.
- The Python bindings enforce this at compile time: `wp_utils.h` includes
  `libactionet_config.hpp` and fails without `_OPENMP`, and
  `wp_abi_checks.cpp` fails unless `arma::uword` is 64-bit, Armadillo's
  wrapper is off and `ARMA_USE_OPENMP` is defined.
- `ARMA_OPENMP_THREADS` is a fixed 256, so the runtime
  `omp_get_max_threads()` decides Armadillo's thread count.
- The static library is compiled with hidden visibility (inline functions
  included). On Linux, `_core` also links with `--exclude-libs,ALL`, and
  `-fno-gnu-unique` is added when the compiler accepts it. `_core` exports
  `PyInit__core` plus the two lock variables of Armadillo's named
  `omp critical` sections, which visibility flags cannot hide.

**Rationale:**

- The bindings compiled without `-fopenmp` and with Armadillo's default
  configuration, so shared inline templates differed between binding and
  library objects. That is an ODR violation (15 `-Wodr` warnings in Linux
  builds with LTO on both targets), and `#pragma omp` in headers compiled into
  the bindings was silently ignored.
- The previous `ARMA_OPENMP_THREADS` was the build host's core count minus 2.
  It capped Armadillo on larger compute nodes, and a sandboxed build silently
  baked in 1.
- With default visibility, `_core` re-exported 225 symbols (Armadillo, hnswlib,
  HDF5 wrappers) that can interpose with other extensions in the process.

**Related:**

- `src/libactionet/cmake/ConfigureOpenMP.cmake`, `src/libactionet/CMakeLists.txt`
- `src/actionet/bindings/wp_abi_checks.cpp`
- `plans/core_cleanup/P2_build_abi_hygiene.md` (P2.1-P2.4, P2.6)

### HDF5 version floor and file-locking policy

**Decision:**

- HDF5 must be at least 1.10.7 and not 1.12.0, the releases that provide
  `H5Pset_file_locking`. CMake and a compile-time `#error` both enforce it.
- Native read-only opens use HDF5's default file-locking flags, the same as
  h5py and AnnData, so `HDF5_USE_FILE_LOCKING` applies to them. If that open
  fails, they retry once with locking disabled; HDF5 error printing is
  suppressed for the first attempt only.
- Native writers (the private temporary destination of a rewrite) use the
  default strict locking with no fallback.
- actionet never sets `HDF5_USE_FILE_LOCKING`.
- `actionet.io.HDF5RuntimeWarning` is emitted once per process, at the first
  native backed operation, when more than one libhdf5 is loaded or the
  versions differ from h5py's. The recommended setups share one libhdf5
  (`README.md`). With one shared libhdf5, the same check makes h5py's lock
  the outer lock of the native HDF5 sections ("HDF5 calls are serialized").
- Approved by the maintainer on 2026-12-07.

**Rationale:**

- Within one libhdf5, HDF5 refuses a second open of an already-open file when
  the locking flags differ; both the use-locking and ignore-when-disabled flags
  are compared. The previous forced "locking off" therefore broke every native
  open of a file AnnData held open whenever h5py and `_core` shared a libhdf5,
  which is what failed GitHub CI. Taking HDF5's defaults, as h5py does, keeps
  the flags equal without hard-coding them (a probe on HDF5 2.0 found h5py's
  default open compatible only with h5py's `best-effort` flags).
- With two libraries, opens interact only through OS locks. The unlocked
  retry covers an exclusive lock held through the other library, a
  same-library holder that disabled locking, and filesystems without lock
  support.
- No h5py handle is open on a native write destination during native writes,
  so writers can stay strict.

**Known edges:**

- A same-library h5py handle opened with an explicit `locking=True` still
  blocks native opens. AnnData never passes `locking=`; any
  `HDF5_USE_FILE_LOCKING` value works around it.
- With two libraries, a native read-only handle holds a shared OS lock for
  its lifetime, so writing that file through h5py while the handle is open
  now fails instead of racing silently.

**Related:**

- `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp`
- `src/actionet/io/_hdf5_runtime.py`
- `plans/core_cleanup/P2_build_abi_hygiene.md` (P2.8)

### Third-party code is changed only through patch files (2026-12-28)

**Decision:** the vendored libraries of `libactionet` equal their upstream versions plus the patches in
`src/libactionet/vendor/patches/`. CI checks it. Never edit files under `extern/` directly.

**Related:** `src/libactionet/context/DECISIONS.md` "Third-party code"; `src/libactionet/vendor/vendored.toml`.

### MKL threading and interface layers selected at import

**Decision:**

- When the extension links `mkl_rt`, module init selects MKL's threading
  layer to match the OpenMP runtime (GNU for libgomp; INTEL for libiomp5 and
  libomp) and the LP64 interface, unless `MKL_THREADING_LAYER` or
  `MKL_INTERFACE_LAYER` is set. The entry points are resolved with `dlsym`, so
  builds without MKL headers get the same behavior.
- `build_info()` reports each layer as applied, not applied (MKL was already
  initialized, for example by an MKL-linked numpy imported first), skipped
  because of the environment, or symbol missing. Not applied is reported,
  not raised.
- ILP64 BLAS/LAPACK is rejected at configure time, because Armadillo passes
  32-bit integers. Configure warns when more than one OpenMP runtime family
  reaches the link, or when an explicit MKL threading library does not match
  the runtime.

**Rationale:**

- With `mkl_rt` and GNU OpenMP, MKL defaults to Intel threading and loads
  `libiomp5` next to `libgomp`: two OpenMP runtimes, oversubscription and
  possible crashes. The previous configure-time `set(ENV{MKL_THREADING_LAYER})`
  had no effect at runtime.

**Related:**

- `src/actionet/bindings/wp_build_info.cpp`, `src/libactionet/cmake/ConfigureBLAS.cmake`
- `plans/core_cleanup/P2_build_abi_hygiene.md` (P2.7)

### Portable build defaults

**Decision:**

- Default builds are portable: `-O3` with no `-march=native` and no
  `-ffp-contract=fast`. `install_optimized.sh --native` and
  `--fp-contract-fast` opt in to them.
- On x86_64, `--native` also sets `-ffp-contract=off` (user, 2026-12-31). GCC
  fuses multiplications and additions by default once the CPU has FMA, in some
  loops and not in others, so last digits depended on the number of columns of
  a product and tests that compare bits failed. Portable x86_64 builds have no
  FMA. The price is 5-9% in SVD and correction at 4 threads
  (`plans/core_cleanup/linux_mkl/P8_LINUX_RESULTS.md`, Finding 3). On arm64
  portable builds fuse as well, so nothing is set there.
- LTO applies to the `_core` extension by default (`ACTIONET_ENABLE_LTO=ON`).
  LTO of the static library is opt-in (`ACTIONET_ENABLE_LIBRARY_LTO=ON` or
  `--library-lto`) and requires `_core` LTO. The build defines
  `CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF` and ignores a user value, which also
  stops pybind11 from adding its own `-flto`.

**Rationale:**

- `-march=native` binaries can crash with `SIGILL` on older nodes sharing the
  install, and `-ffp-contract=fast` makes results differ between builds. On
  Linux, `-march=native` alone gave every gain of the old optimized flag set
  (`build_network` 1.6x faster from hnswlib's compile-time SIMD kernels);
  the other flags only cost time.
- Library LTO gate on macOS (`scale_25k`, 4 and 14 threads, `reduce_kernel`,
  `run_action`, `batch_correction`, `imputation`): library-LTO/default median
  ratios 0.98-1.01, with no step faster or slower by the gate rule, so library
  LTO stays opt-in. The Linux gate (2026-12-07) is neutral too: 0.95-1.04.

**Related:**

- `install_optimized.sh`, `CMakeLists.txt`
- `tests/benchmark_results/core_cleanup/P2_build_perf.md`
- `plans/core_cleanup/P2_build_abi_hygiene.md` (P2.5, P2.11)

### Thread count follows the OpenMP runtime

**Decision:**

- `actionet::get_max_threads()` returns `omp_get_max_threads()` on every
  call, with no caching and no parsing of `OMP_NUM_THREADS` or the affinity
  mask. `OMP_NUM_THREADS`, `omp_set_num_threads()` and `threadpoolctl` limits
  therefore apply at any time, and `OMP_NUM_THREADS` is no longer capped at the
  hardware count.
- A deprecated global-namespace `get_max_threads()` forwards to it for one
  release, for `actionet-r`.

**Rationale:**

- The cached value ignored any limit set after the first call, including
  `threadpoolctl`. The OpenMP runtimes already apply `OMP_NUM_THREADS` and the
  affinity mask, and the call is cheap.

**Related:**

- `src/libactionet/include/utils_internal/utils_parallel.hpp`
- `tests/test_thread_limits.py`

---

## Parallel execution and the Python/C++ boundary

### Execution policy and parallel safety

**Decision:**

- One execution-policy object, `actionet::ExecutionPolicy`
  (`core/execution_policy.hpp`), carries the thread count, the backend (CPU;
  CUDA reserved), a deterministic flag, a seed, a memory budget, an
  explicit cancellation token and, since P6, whether to print progress. `n_threads` keeps the `thread_no` meaning
  (0 = all available, 1 = serial, more = cap). New and migrated C++ APIs take
  `const ExecutionPolicy&`; `int thread_no` entry points stay as shims. The
  Python API is unchanged.
- No exception escapes an OpenMP region. Parallel bodies run through
  `ParallelGuard` (inside the existing pragmas) or `parallel_for_safe`: the
  first exception is captured, the remaining iterations are skipped, and the
  exception is rethrown after the region. Each module phase converts its own
  regions.
- Cancellation is hybrid:
  - The explicit `ExecutionPolicy::cancel` token is the primary path.
  - A thread-local `CancellationScope`, installed by the bindings, covers
    entry points that don't take a policy yet. An explicit token wins over
    the scope.
  - The bridge is temporary. Each module phase removes it for the entry
    points it gives policy overloads, and it is deleted once no binding needs
    it.
  - Only the token's owner, the thread that constructed it, runs the poll, at
    most every 200 ms. `omp_get_thread_num() == 0` is not used, because it is
    true in every serialized nested team.
  - Python: `interruptible()` (`wp_utils.h`) releases the GIL and polls
    `PyErr_CheckSignals`, and Ctrl-C surfaces as `KeyboardInterrupt`. Signal
    handlers run only on Python's main thread, so a call made from another
    Python thread can't be interrupted.
- The CPU product backend is a library of deterministic gather kernels
  (`kernels/sparse_kernels.hpp`) over sparse views. Each output is owned by
  one thread and accumulated in increasing inner index, as in Armadillo's
  serial products. Results are identical for every thread count and bitwise
  equal to Armadillo 15.8.1, except in the recorded cases (T2): Armadillo's
  BLAS `gemv` branch (within `1e-12`), and column sums against `sum(S, 0)`.
  `SparseMatrixOperator` runs on these kernels.
- The scatter fallback (per-thread accumulators; T2 and thread-count
  dependent unless deterministic) was not built. P4 chooses between it and a
  cached transposed copy for the cross-format `k = 1` products.
- Decided 2026-12-07.

**Rationale:**

- `int thread_no` had mixed semantics, and no place for determinism, seeds,
  memory budgets, cancellation or a backend. The GPU backend needs the
  backend field before any module adopts it.
- An exception escaping an OpenMP structured block calls `std::terminate`,
  which killed the Python process. For example, `decomp_action` with `k_max`
  above the reduction rank exited with code 134; it now raises
  `RuntimeError`.
- Long loops released the GIL and never checked signals, so Ctrl-C did
  nothing. Ctrl-C now stops `build_network` about 0.05-0.2 s after the
  signal, and `decomp_action` and `run_action` 0.2-0.7 s, bounded by
  `ProgressMonitor`'s 500 ms tick; all within the 1 s acceptance. (P5 removed
  that tick, and with it a 0.5 s minimum for every ACTION call.)
- Explicit policy passing is the target, but it needs a new overload at every
  entry point. The bridge gives the pilot bindings cancellation now and
  shrinks as the module phases add overloads.
- Gathers need no per-thread accumulators or memory budget, keep results
  independent of the thread count, and keep today's Armadillo results. On a
  200k x 30k matrix with 1e8 nonzeros at 14 threads, they are 33-193x faster
  than Armadillo's serial products for `k >= 30`. At `k = 1`, same-format
  products reach 87-88% of the STREAM triad bandwidth and cross-format
  products 24-27%.

**Related:**

- `src/libactionet/include/core/` (`execution_policy.hpp`, `parallel.hpp`,
  `threads.hpp`), `src/libactionet/include/kernels/sparse_kernels.hpp`
- `src/actionet/bindings/wp_utils.h` (`interruptible`),
  `src/actionet/bindings/_core.cpp` (`Cancelled` translator)
- `tests/test_parallel_safety.py`,
  `src/libactionet/tests/test_parallel_safe.cpp`,
  `src/libactionet/tests/test_sparse_kernels.cpp`
- `plans/core_cleanup/P3_shared_cpp_seams.md` (P3.1, P3.2, P3.4, Results)

### Boundary views alias only into const consumers

**Decision:**

- Bindings build views of numpy and scipy buffers (`core/views.hpp`) before
  releasing the GIL. A `Held<>` object keeps the Python owners alive until
  the call returns.
- GIL rule (`wp_utils.h`): convert every Python object with the GIL held,
  compute inside `py::gil_scoped_release` or `interruptible()` without
  touching Python objects, then build the outputs with the GIL held again.
- An alias of a Python buffer is passed only to functions that take it by
  const reference. Functions that write to an input get an owned copy.
- Inputs must not be mutated from other Python threads during a call (the
  numpy and scipy C API rule).
- `arma::sp_mat` cannot alias external memory, so a consumer that needs one
  pays exactly one conversion (`to_sp_mat`). Consumers should move to sparse
  views or `MatrixOperator`.
- In P3 the production bindings still pass owned copies. Each module phase
  switches its consumers to aliases. The SVD and reduction bindings (P4), the
  ACTION bindings (P5), and `build_network`, diffusion and centrality (P6) have switched.

**Rationale:**

- Aliasing removes the input copies (float64 dense in F or C order: 0 bytes;
  canonical CSR or CSC into `sp_mat`: one pass instead of 4-5 copies). A
  function that wrote through an alias would silently modify the caller's
  array.

**Related:**

- `src/libactionet/include/core/views.hpp`, `core/views_arma.hpp`
- `src/actionet/bindings/wp_utils.h`, `tests/test_marshalling.py`
- `plans/core_cleanup/P3_shared_cpp_seams.md` (P3.3, P3.5)

### Non-canonical sparse input is canonicalized

**Decision:**

- Sparse input whose `has_canonical_format` is false or missing is
  canonicalized in C++ by the binding (`held_sparse`) to scipy's canonical
  form: indices sorted within each row or column, duplicates summed in stored
  order, explicit zeros kept.
- Results for such input are T2 against earlier releases. Canonical input is
  unchanged (T0).

**Rationale:**

- Such input previously reached Armadillo unchanged, with unsorted or
  duplicate entries. The cross-format kernels also require canonical input.

**Related:**

- `src/actionet/bindings/wp_utils.cpp` (`held_sparse`), `tests/test_marshalling.py`

### Const input contracts of core entry points

**Decision:**

- These entry points take their inputs by const reference, with no writes and
  no internal copies: `layoutNetwork` and `optimize_layout_uwot`,
  `computeCoreness`, `computeArchetypeCentrality`, `computeFeatureStats`,
  `computeFeatureStatsVision` (all overloads),
  `computeFeatureStatsVisionFromStats`, `orthogonalizeBatchEffect`,
  `orthogonalizeBasal`, `reduceKernel` and `MWM_hungarian`.
- `normalizeGraph` stays in place by design. Its header documents it, and the
  bindings pass owned copies. Diffusion does not use it: it scales the vectors
  around the product instead of copying the graph (P6.3).
- The signature changes are const-only, so the R wrappers are unaffected.
- The remaining non-const or undocumented in-place inputs are left to their
  module phases (list in the P3 Results).

**Rationale:**

- Aliasing numpy memory is safe only into const consumers (previous
  entries); the compiler now enforces it for these functions.
  `tests/test_const_inputs.py` checks that numpy inputs are unchanged.

**Related:**

- `plans/core_cleanup/P3_shared_cpp_seams.md` (P3.7, Results)
- `tests/test_const_inputs.py`

---

## Parameter records in `uns`

### `action_params` belongs to `run_action`; reductions use `<key>_reduction_params` (2026-12-25)

**Decision:**

- `reduce_kernel` and the corrections store their parameters, `sigma` included, in
  `uns[f"{key}_reduction_params"]`, for example `action_reduction_params` and
  `action_corrected_reduction_params`. The name was `uns[f"{key}_params"]`.
- `uns["action_params"]` holds the parameters of `run_action`. The name is fixed, like
  `H_stacked` and its other outputs, whatever `reduction_key` is.
- `load_reduction_params` (`_reduction_params.py`) reads the new slot and falls back to
  `uns[f"{key}_params"]` if that entry contains `sigma`. This covers files from earlier
  versions and from `actionet-r`.
- `run_action` moves an old reduction record from `action_params` to
  `action_reduction_params` in the same write as its own results, in memory and on disk.
- Decided by the user.

**Rationale:**

- `run_action` had no parameter record, and its natural name was the reduction's slot for the
  default key. Writing there would have destroyed `sigma`, which corrections and
  `smooth_kernel` read.

**Limits:**

- Until R adopts the new name, it cannot find `sigma` in files written by Python. If such a
  file also has an old record, R reads that one, which is stale once Python has recomputed the
  reduction.

**Related:**

- `src/actionet/_reduction_params.py`, `tests/test_reduction_params.py`
- `plans/core_cleanup/P5_action.md` (P5.0, P5.8); R follow-up in `src/libactionet/TODO.md`

---

## Change management

### Native H5AD backed-I/O boundary

**Decision:**

- AnnData remains the sole public Python data model, but bulk backed dense,
  CSR, and CSC transfers are owned by a path-based `actionet::h5ad` C++ API.
- Native readers accept only explicitly supported H5AD matrix encoding
  versions and never depend on AnnData backed wrapper classes or SciPy
  indexing behavior.
- Transfer operations preserve exact source dtypes and values. Compute
  operators may continue to convert values to `double`.
- Python owns metadata serialization, AnnData-version adaptation, and one
  same-directory atomic rewrite transaction shared by subset, materialize,
  repack/decompress, normalization, checkpoint, and persistence paths.
- `backed_write_chunk_size` remains public as a maximum rows-per-batch. Native
  byte limits may lower the effective batch size.
- `ACTIONET_BACKED_IO_ENGINE=auto|native|python` is a private one-release
  rollback switch. Only pre-transfer capability rejection can fall back;
  runtime transfer failures abort the rewrite.
- Pre-transfer capability rejection raises a single canonical exception type,
  `actionet.io.native_h5ad.NativeCapabilityError` (a `RuntimeError` subclass),
  across the subset, normalization, and checkpoint/repack paths. Callers that
  fall back rely on the boolean return of the native-transaction helpers, not
  on catching a specific exception type.

**Rationale:**

- Historical AnnData and SciPy backed internals have changed independently of
  the stable HDF5 storage contract, causing version-sensitive behavior and
  position-dependent sparse-read performance.
- Workloads legitimately retain any fraction of either axis. A gap-aware
  selected-range/sequential-scan planner gives a bounded performance floor
  across that space while preserving arbitrary selector semantics.
- Keeping native code restricted to numeric matrix payloads avoids
  reimplementing AnnData metadata semantics and leaves a reusable C++ boundary
  for a future R binding.

**Related:**

- `plans/NATIVE_HDF5_BACKED_IO_IMPLEMENTATION_HANDOFF.md`
- `plans/NATIVE_HDF5_BACKED_IO_ROLLOUT.md`
- `src/libactionet/include/io/backed_h5ad/h5ad_matrix_io.hpp`
- `src/actionet/io/backed_adapter.py`
- `src/actionet/io/rewrite.py`

### Backward compatibility

**Decision:**

- Breaking changes are allowed if justified.
- Such changes must substantially improve:
  - Performance
  - Resource usage
  - User ease-of-use
  - Reproducibility

### Agent behavior

**Decision:**

- LLM/coding agents should not re-litigate decisions recorded in this document
- Deviations require explicit human approval

---
