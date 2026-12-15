# P4 - Kernel reduction and SVD

**Repos:** both.
**Depends on:**
- P3: `ExecutionPolicy`, views, kernels, `normal_matmat`, marshalling;
- P1.3: IRLB integer sizes.

**Unblocks:** P8 (fused backed Halko builds on the unified driver), and the CUDA Halko backend.
**Suggested topic branch:** `core-cleanup/p4-svd`, in both repos.

## Goal

Make SVD and kernel reduction:
- *portable*: the same sketch on every platform;
- *robust*: honest convergence reporting, no silent rank collapse, no empty results;
- *fast in memory*: multithreaded sparse products, zero-copy input;
- *single-sourced*: one Halko driver for dense, sparse, in-memory and backed inputs.

The driver is structured so that a CUDA backend can implement the same products without wrapping
CPU `matmat`.

## Settled decisions (do not re-litigate)

From `context/DECISIONS.md` "Public SVD surface", "Backed operator path: Halko as default" and "Sparse
in-memory: IRLB. Dense in-memory: Halko":
- the only algorithms are `irlb` and `halko`;
- `auto` selects IRLB for in-memory sparse inputs, and Halko for dense and for all backed inputs;
- a documented default changes only on a 10% or larger wall-time win.

P4.6 may *propose* a default change backed by benchmarks. That requires a `DECISIONS.md` update and
explicit approval.

## File ownership

| Slice | Files |
|---|---|
| A (RNG, orthonormalization, signs; T3 bundle) | `src/libactionet/src/utils_internal/utils_decomp.cpp`, `src/libactionet/include/utils_internal/utils_decomp.hpp`, `src/libactionet/src/decomposition/svd_main.cpp` (`perturbedSVD` orientation only) |
| B (IRLB robustness) | `src/libactionet/src/decomposition/svd_irbla.cpp`, `src/libactionet/include/decomposition/svd_irbla.hpp`, `src/libactionet/include/decomposition/svd_main.hpp` (`SVDResult` diagnostics fields) |
| C (unified Halko driver) | `src/libactionet/src/decomposition/svd_halko.cpp`, `src/libactionet/include/decomposition/svd_halko.hpp`, new `src/libactionet/include/decomposition/halko_driver.hpp`, `src/libactionet/src/decomposition/svd_main.cpp` (dispatch only; coordinate with A) |
| D (in-memory path + Python) | `src/actionet/decomposition/svd.py`, `src/actionet/decomposition/kernel.py`, `src/actionet/bindings/wp_decomposition.cpp` (SVD and reduce entries only), `src/libactionet/src/action/reduce_kernel.cpp`, `src/libactionet/include/action/reduce_kernel.hpp` |

**Order:**
1. A lands first, as one T3 commit with regenerated goldens.
2. B and C in parallel.
3. D after C.

---

## P4.1 Portable sketch RNG (T3)

**Evidence (Verified):**
- `src/libactionet/src/utils_internal/utils_decomp.cpp:141-152`: `randNorm(int l, int m, int seed)`
  uses `std::default_random_engine` and `std::normal_distribution`. Both are implementation-defined
  (libstdc++ vs libc++), so Halko results differ between macOS and Linux for the same seed.
- `default_random_engine` is a linear congruential engine, which maps seed 0 to state 1. **Seeds 0 and
  1 therefore produce identical sketches.**
- IRLB already uses the portable pair `std::mt19937_64` plus vendored `aarand::standard_normal`
  (`svd_irbla.cpp:51-57, 192`; `include/extern/aarand/aarand.hpp`).
- (Measured on Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`)
  - Golden-fed Halko on `synthetic_small` is T3 between Linux (libstdc++) and macOS (libc++). The
    trailing singular values differ by up to 3.3%.
  - **That gap is not only the RNG.** Against IRLB on the same input, Halko underestimates singular
    values 17-28 by 1.1-5.5% on *both* platforms, while the leading 10 agree to 1e-4. For example,
    sigma 27 is 89.22 with IRLB, 84.39 with macOS Halko and 84.63 with Linux Halko.
  - The two random starts land at different points inside Halko's own tail error on this
    flat-tailed spectrum. This matches the side note under P4.9.
- **Expected effect:**
  - After this change, golden-fed Halko should agree across platforms at T1-T2. Check this on the
    Linux and macOS captures, then tighten `reduce_kernel` in `tolerances.yaml`.
  - The tail error against IRLB does not change. Accuracy is the oversampling evaluation in P4.5.

**Change:**
- `randNorm` uses `std::mt19937_64 engine(static_cast<uint64_t>(seed))` with
  `aarand::standard_normal(engine)` pairs, filled in column-major order. Use the same fill helper as
  IRLB (`irlb_StdNorm`), moved into `utils_decomp`.
- Widen the signature to `arma::uword` sizes (`randNorm(arma::uword l, arma::uword m, uint64_t seed)`).
- The sketch is generated on the host. That is the contract a CUDA backend will reuse: upload the
  host-generated sketch, never use cuRAND for the sketch, so CPU/GPU parity is preserved.

**Tests (C++ `src/libactionet/tests/test_decomp_rng.cpp`):**
- hard-coded first 8 values for seeds {0, 1, 42}. This is portable by construction, so the test runs on
  every CI platform;
- `randNorm(.., 0) != randNorm(.., 1)`.

**Goldens:** regenerate `reduce_kernel` and everything downstream on Halko paths (dense in-memory and
all backed). Record in `RESULTS.md`.

## P4.2 IRLB robustness and diagnostics (T0 for converged runs; T3 for non-converged output)

**Evidence:**
- (Verified) `svd_irbla.cpp:296-322`: when not converged, every iteration *restarts* (compresses `V`
  and `W` to k columns and resets `B`) before `iter++`. When the loop exits on `maxit`, the final
  assembly at `:324-334` multiplies the compressed `W`/`V` by `BU`/`BV` sized for `work` columns, which
  mixes stale columns. The non-converged output is therefore not a valid partial SVD.
- (Verified) `:336-339`: non-convergence is only a `stderr_printf`, which actually goes to stdout until
  P2.14.
- (Verified) `:130` clamps `dim <= min(m,n) - 1`, but `work = dim + 7` (`:140`) can exceed
  `min(m, n)` on small inputs. The Lanczos basis then goes past the rank.
- (Reported) The return value of the small `arma::svd` of B is unchecked.
- (Verified) `:292-295`: `if (k > dim) k = dim;` restricts the restart subspace (commit `d2ca4c5`),
  which slows convergence compared with irlba's adjusted-k rule.

**Change:**
1. Add `bool converged; int n_restarts; int64_t n_matvec;` to `SVDResult` (`svd_main.hpp`). The field
   shims for R keep their 3-element shape; the diagnostics are struct-only.
2. On the last permitted iteration, skip the restart, so the final assembly uses the live basis.
3. `work = std::min(dim + 7, static_cast<int>(std::min(m, n)))`. Also adjust `lwork`.
4. Check the small SVD's return value and throw `std::runtime_error("IRLB: small SVD failed at restart N")`.
5. Benchmark with and without the `k > dim` clamp using `tests/benchmark_irlb_svd_simple.py` and
   `tests/benchmark_svd_inmemory_defaults.py` (sparse tiers). Remove the clamp if wall time improves
   with equal accuracy (sigma relative error below 1e-8 against a converged reference). Otherwise keep
   it and document why.
6. Python (`svd.py`, `kernel.py`):
   - copy the diagnostics into the result dict and into `uns[f"{key}_params"]` (`svd_converged`,
     `svd_n_restarts`, `svd_n_matvec`);
   - emit `warnings.warn(..., RuntimeWarning)` when not converged, naming `max_iter`.

**Tests (`tests/test_irlb_svd_parity.py` plus a new `tests/test_svd_robustness.py`):**
- `max_iter=1`: the result is finite, `U^T U ≈ I`, `V^T V ≈ I`, `converged=False`, and the warning is
  emitted;
- a 10 x 8 matrix with k=5 succeeds (the `work` clamp);
- converged runs are T0 against current goldens, except where the clamp removal applies (T2).

## P4.3 Orthonormalization in Halko (T2)

**Evidence (Verified):**
- `utils_decomp.cpp:11-28` `gram_schmidt`: single-pass classical Gram-Schmidt, column by column, with
  BLAS-1 work. It has an **absolute** cutoff `col_norm < 1e-4`, and when that triggers it **zeros the
  remaining columns** and returns.
- Halko is its only caller (`svd_halko.cpp:43, 54, 57` and `:138-177`).
- For inputs with small overall scale (normalized or scaled data with entries around 1e-3), the sketch
  collapses to rank 0 or a low rank with no error.
- `orthonormal_factor` / `gram_schmidt_checked` (`:34-135`) belong to orthogonalization (P7). Leave
  them alone.

**Change:**
- Replace it with `orthonormalize(arma::mat& Y, const ExecutionPolicy&)`:
  - CholeskyQR2: `G = Y^T Y; R = chol(G); Y = Y R^{-1}`, done twice. That is all BLAS-3 and maps
    directly to cuBLAS/cuSOLVER.
  - Fall back to `arma::qr_econ` when `chol` fails or `cond(R)` is above about 1e7.
  - Make the result unique by sign: the diagonal of the effective R is positive.
  - No absolute threshold. Rank-deficient inputs still give an orthonormal Q (Householder fallback),
    and the extra directions are harmless for Halko.
- Delete `gram_schmidt` once nothing calls it.

**Tests:**
- Halko on `1e-8 * A` returns `1e-8 * sigma(A)` (relative error below 1e-6). This currently collapses,
  so it's a regression test.
- Halko on a rank-3 matrix with k=10 returns 3 nonzero singular values plus about-zero ones, with no
  exception.

## P4.4 Sign orientation after `perturbedSVD` (T3, signs only)

**Evidence:**
- (Verified) `orient_SVD` (`utils_decomp.cpp:154-176`, which aligns each column pair so that the
  positive mass is the larger part) is applied to raw IRLB output (`svd_irbla.cpp:341`).
- (Reported) It is *not* applied after `perturbedSVD` (`svd_main.cpp:103`), which feeds `reduce_kernel`
  (`reduce_kernel.cpp:137-163`) and the batch orthogonalization (`orthogonalization.cpp`).
- Final reduction signs therefore depend on LAPACK, BLAS threading and the RNG.

**Change:**
- Orient U and V at the end of `perturbedSVD`, using the same rule as `orient_SVD`, rewritten on the
  struct. This covers kernel reduction and orthogonalization with one change.
- Brand rank-k updates (`prior`) remain valid, because U, sigma and V are flipped consistently.

**Why this is safe downstream:**
- ACTION is invariant to sign flips of reduction components. SPA column norms and simplex regression
  are invariant under orthogonal transforms of feature space.
- Graph construction uses H.

So downstream steps should be T1. Verify with P0 goldens.

**Coordination:** P7's reference fixture (`tests/fixtures/batch_correction_grouped_reference.npz`) may
change sign. Regenerate it in this commit, with a note.

## P4.5 Unified Halko driver over a product backend (T2 against the post-P4.1 goldens)

**Evidence:**
- (Verified) `svd_halko.cpp:6-101` (template over `arma::mat` / `arma::sp_mat`) and `:103-201`
  (`MatrixOperator`) are duplicate implementations.
- (Verified) The oversampling is `l = dim + 2` (`:20`). Halko-Martinsson-Tropp recommend 5-10.
- (Verified) `m < 2 || n < 2` returns an empty field silently (`:12-14`).
- (Reported) Stale header docs in `svd_halko.hpp:23, 32-34, 39`.

**Change:** add `include/decomposition/halko_driver.hpp`:

```cpp
struct HalkoOptions { int k; int oversample = 2; int power_iters; uint64_t seed;
                      bool fused_power = false;   // use normal_matmat (one pass per iteration); P8 decides default for backed
                      bool verbose = false; };
template <class Backend>   // Backend concept below
SVDResult halko(Backend& be, const HalkoOptions& opt, const ExecutionPolicy& pol);
```

The **Backend concept** is CPU now and CUDA later:

```cpp
using Block = /* arma::mat on CPU; device buffer handle on CUDA */;
arma::uword rows() const; arma::uword cols() const;
Block alloc(arma::uword r, arma::uword c);
Block upload(const arma::mat& host);           // CPU: move/alias
void  A (const Block& X, Block& Y);            // Y = A X
void  At(const Block& X, Block& Y);            // Y = A^T X
void  AtA(const Block& X, Block& Y, Block& Z); // Y = A X, Z = A^T Y (normal_matmat)
void  orthonormalize(Block& Y);                // P4.3
arma::mat download(const Block& Y);            // CPU: move
```

- `CpuOperatorBackend` wraps any `MatrixOperator`: `DenseMatrixOperator` (BLAS gemm),
  `SparseMatrixOperator` (P3 kernels, CSR or CSC views), and the backed operators.
- The small dense steps (`B = Q^T A`, SVD of `l x n` via `svd_econ` or `B B^T` eigen) stay on the host
  in the driver, as today.
- **Keep the current algorithm and constants** (orientation branch on `m < n`, `l = k + 2`,
  orthonormalize after every half-step) when `fused_power=false`. That is T2 against current Halko
  with the new RNG.
- `fused_power=true` orthonormalizes once per `A^T A` application. That halves the passes but is less
  stable for ill-conditioned inputs. It's implemented here, off by default, and P8 evaluates it for
  backed defaults.
- Oversampling stays at 2 in P4. Evaluate `oversample ∈ {2, 5, 10}` in the benchmark and record
  accuracy and time. Changing the default is a separate T3 proposal.
  - Measure accuracy as the per-index relative sigma error against a converged IRLB reference, on
    `synthetic_small` and `scale_25k`. Today it reaches 5.5% in the synthetic tail (P4.1 evidence).
- Inputs with `m < 2 || n < 2` throw `std::invalid_argument`.
- `runSVD` and `runSVD_Operator` (`svd_main.cpp:38-90`) dispatch Halko through the driver for every
  input type.
- Delete the duplicate implementations and fix the header docs.
- Delete `reduceKernelFromSVD(const SVDResult&, const arma::mat& A, const arma::mat& B)`
  (`reduce_kernel.cpp:199-201`, `reduce_kernel.hpp:103`). It has no callers in the libactionet or
  Python sources. Confirm `actionet-r` doesn't call it first; if it does, keep it as an R shim and log
  that in `src/libactionet/TODO.md`.

**Tests:**
- **New property:** dense, in-memory sparse (CSR and CSC) and backed (CSR and CSC) inputs of the same
  matrix give the same Halko result with the same seed (T2: sigma relative error below 1e-10, subspace
  angles below 1e-8). This is impossible today, because the implementations and products differ.
- Existing Halko tests stay T2.
- `m=1` throws `ValueError`.

## P4.6 Zero-copy in-memory sparse path (T2 for IRLB and Halko; T3 only if a default changes)

**Evidence:**
- (Done in P3.5) `svd.py` no longer converts sparse input to CSR before `_core.run_svd_sparse`, and
  `scipy_to_arma_sparse` is one pass (`to_sp_mat(held_sparse(obj))`, GIL released). The `sp_mat`
  copy itself remains until the bindings pass the view to `SparseMatrixOperator`.
- (Reported) In-memory IRLB uses Armadillo `sp_mat` products in its matvec lambda, which are serial.
- (Verified) `reduce_kernel.cpp:59-76` `computeKernelPerturbationTermsInMemory` has its own path,
  separate from the operator version (`:106-132`).
- (Measured in P0.2 smoke, `scale_25k`, 4 threads) In-memory `reduce_kernel` peaks about 3.45 GB above
  the post-load baseline for a 0.78 GB normalized matrix, for both IRLB and Halko. Halko takes 17.6 s
  against 5.1 s for IRLB. The official baseline in
  `tests/benchmark_results/core_cleanup/BASELINE.md` supersedes these numbers.
- (P3 Results) Cross-format `k = 1` kernel products (CSC `A X`, CSR `A^T X`) reach only 24-27% of the
  STREAM triad bandwidth at 14 threads, and the scatter fallback was not built. When the SVD matvecs
  move to the kernels, choose between a cached transposed copy (T0, deterministic, twice the memory)
  and the scatter fallback (T2, thread-count dependent unless `deterministic` is set).
- (P3 Linux check, 2026-12-08; `linux_mkl/P3_LINUX_RESULTS.md`, Performance) On the 24-core Xeon,
  cross-format `k = 1` keeps scaling past 8 threads, but its share of the triad falls.
  - CSC `A X`: 42 -> 56 -> 69 -> 85 GB/s at 8 / 16 / 24 / 48 threads, and 53% of the triad at 4 threads
    -> 30% at 16.
  - CSR `A^T X`: 23 -> 37 -> 40 -> 36 GB/s, gaining little from 16 to 24 threads and losing at 48, and
    30% -> 19%.
  - So macOS's stop at 8 threads was partly its efficiency cores, but the ceiling is the algorithm: at
    `k = 1` each thread gets one chunk, and every chunk rescans all the outer slices. CSR `A^T X` has
    about 500 nonzeros per row, so a chunk finds about 31 per row at 16 threads and 10 at 48, while the
    per-chunk cursor setup grows with the thread count (about 77 MB at 48 threads).
  - Same-format `k = 1` reaches 54-63% of the triad at 16 threads, which is what a cached transposed copy
    would give. This supports choosing that copy or the scatter fallback.
- (P3 Results) Cross-format kernel calls allocate their per-slice cursor array on every call (up to about
  90 MB transient). Cache it in `SparseMatrixOperator`.

**Change:**
- Bindings (`run_svd_sparse`, the in-memory `reduce_kernel` entries in `wp_decomposition.cpp`):
  `held_sparse`, then `SparseMatrixOperator(view, policy)`. Dispatch:
  - Halko goes through the driver;
  - IRLB goes through the existing `svdIRLB(const MatrixOperator&, ...)` overload, so both algorithms
    use the multithreaded P3 kernels;
  - reduction perturbation terms use the operator version (`computeKernelPerturbationTerms`);
  - delete the in-memory duplicate.
- Expected speedups: Halko 5-10x, IRLB 1.5-2x at 8-16 threads. Measure them.
- **Re-benchmark the auto defaults:**
  - run `tests/benchmark_svd_inmemory_defaults.py` across {25k, 50k, 100k, 150k, 200k};
  - if Halko now beats IRLB on sparse by at least 10%, write a `DECISIONS.md` proposal (T3) and stop
    for approval;
  - otherwise record the new numbers in the existing decision's evidence list.

**Tests:**
- `_core._debug.marshal_stats()` reports zero dense copies and zero sparse conversions for canonical
  CSR f64/f32 input to `run_svd`.
- Results are T2 against goldens.
- Peak RSS above baseline for in-memory `reduce_kernel` is at most about 1.5x the normalized matrix
  (P0.2 measured about 4.4x).

## P4.9 Truncation loss in the low-rank (Brand) updates (T3; pending decision D14; added after P0)

### Mechanism (Verified)

- `reduceKernel` computes exactly `k` SVD components (`reduce_kernel.cpp:193, 236`). It then applies a
  rank-2 update through `perturbedSVD` (`:144`) and truncates back to `k`. The update has two parts:
  - `b1 a1'` projects the gene-mean profile `a1` out of every cell;
  - `b2 a2'` row-centers what remains.
- `perturbedSVD` works only inside `span([U_k, B]) x span([V_k, A])`, so it never sees
  `S - U_k Sigma_k V_k'`.
- For non-negative expression data, `a1` is almost exactly `v_1`: 1.18 degrees apart on the
  synthetic data, where `sigma_1 = 989`. Projecting it out removes one strong component from the basis.
  - The k-th output is then a residue of size about `sigma_1 * sin(angle)`.
  - The true k-th component of the perturbed matrix is the original `sigma_(k+1)` direction, which
    was never computed.
- Batch orthogonalization (`orthogonalization.cpp:140`) uses the same truncated update. Each removed
  batch direction costs tail components the same way, so the losses add up.
- **History:** inherited from the original ACTIONet. libactionet's initial upload (`473ce1d`,
  2024-07, `src/decomposition/reduced_kernels.cc`, `SVD2ACTIONred`) already computes `dim` components
  and truncates after the same two updates. The R package calls the same C++ (`C_reduceKernelSparse`).
  This is not a regression.

### Measurements (P0, `.venv` build at `0024f6d` / `bcd3bfd`)

**Kernel reduction, last component:**

| Data | `sigma_30` now | `sigma_30` exact or reference | Correlation of column 30 with the true direction |
|---|---|---|---|
| synthetic, IRLB | 28.99 | 87.66 (exact SVD of the perturbed matrix) | 0.011 (fix: 0.994) |
| `scale_25k`, IRLB | 37.13 | 183.69 (k=40 reference) | 0.114 (fix: 1.000) |

- The first 29 components are unaffected: relative sigma error below 1e-4.
- Emulating the fix (compute `k + 2`, keep `k`) recovers the exact value for IRLB.

**Batch correction, tail loss:**
- Synthetic, 3 batches, k=30: the last 3 corrected components are degenerate (34, 31, 26 against
  about 88). That is 1 inherited plus `n_batches - 1 = 2`.
- `scale_25k`, `batch_key="Sample_ID"` (26 samples), k=30, compared with a k=56 reference cut to 30:
  - 9 of 30 corrected components are more than 5% off, from component 22 onward;
  - 4 corrected directions are nearly orthogonal to the reference (cosines 0.015, 0.032, 0.09, 0.13).
- With k=40 computed and the first 30 kept, all 30 components are within 5%.
- This is the default `run_actionet` path for multi-sample data.

**Downstream (ACTION on `scale_25k`, 4 threads, adjusted Rand index):**

| Reduction | Merged archetypes | vs `CellType` | vs `full_label` |
|---|---|---|---|
| Current k=30 | 22 | 0.459 | 0.501 |
| Fix k=29 | 22 | 0.467 | 0.513 |
| Fix k=30 | 23 | 0.429 | 0.472 |
| Fix k=31 | 22 | 0.454 | 0.496 |

- ARI between any two of these runs is 0.67-0.77; current vs fix at k=30 is 0.75. The quality change
  from the fix is inside the spread from changing k by one, so no gain or loss is measurable with one
  dataset and one seed.
- Separate observation: ACTION's discrete output is very sensitive to small changes in the reduction.
  Every T3 change to a reduction will move assignments by about this much.

**Halko side note:** on the flat-tailed synthetic spectrum, Halko (oversampling 2, 5 power iterations)
has 4-5% sigma error even on the exact perturbed matrix. Its accuracy is limited by the spectrum, not
by the mean component, which is evidence for D6. Real-data accuracy wasn't measured here.

### Options (choose under D14)

1. **Extra components ("headroom"), recommended baseline.**
   - `reduceKernel` computes `k + p` components, with `p = 2 + headroom`.
   - Keep the extra components in the stored reduction metadata (`uns`/`varm`/`obsm` side arrays), so
     later orthogonalizations (batch correction, basal correction) have spare basis to absorb removed
     directions.
   - Expose only `k` columns.
   - Batch correction truncates to `k` after its own update and warns when the removed rank exceeds
     the remaining headroom.
   - Cost: IRLB time grows about linearly in the component count (k=40 instead of 30 is about +33%);
     memory is small.
2. **Implicit perturbed operator, exact.**
   - Run IRLB or Halko on `S + B A'` (and `(I - P_batch)(...)` for correction) as a `MatrixOperator`
     wrapper. Each matvec costs only `O(m + n)` extra, and sparsity is kept.
   - Exact with no extra components, and it fits the P4.5 product backend and P8.10 (folding the
     perturbation into Halko's first pass).
   - Batch correction then needs a fresh SVD pass over `S` instead of the cheap k-space update, which
     is expensive for backed data. Offer it as `exact=True` for correction; make it the default for
     the kernel reduction.
3. **Document only.** Note that the last `1 + (n_batches - 1)` columns are unreliable, and recommend a
   larger `k`.

**Recommendation:** option 2 for `reduce_kernel` (exact, essentially no extra cost), plus option 1's
headroom for batch and basal correction. Keep an `exact=True` re-SVD path for correction once P4.5's
driver exists. The R legacy field APIs keep the current behavior until the R package opts in (X.2).

**Change (only after D14 is approved):**
- C++: a `PerturbedOperator` (`S + B A'`) in `include/decomposition/` on the P3 operator interface;
  `reduceKernel_*` runs the SVD on it. A precomputed SVD with exactly `k` components still uses the
  Brand update, with a warning.
- Python: record `n_components_computed`, `reduction_headroom` and `exact_perturbation` in
  `uns[f"{key}_params"]` (P4.8). Batch correction reads the headroom (P7.1).

**Tests:**
- Synthetic: `sigma_k` within 1e-6 relative of the exact SVD of the perturbed matrix (IRLB).
- `sigma[:k]` of a `k` run matches a `k + 5` run at T2.
- Corrected reduction with 3 batches: no component below 0.5x its neighbor when the spectrum is flat.

**R parity:** the R package shares this code path. Log the behavior change and the opt-in shim in
`src/libactionet/TODO.md` (X.2).

## P4.7 Result path and memory (T0)

- Move results (`std::move`) into `SVDResult` / `KernelReductionResult`, and round and scale in place
  in `applyKernelPostSVD` (`reduce_kernel.cpp:137-163`).
- Python calls the struct APIs (`reduceKernel_Operator`, `runSVD_Operator`, and the new in-memory
  operator dispatch). The field-returning APIs (`reduceKernel<T>`, `runSVD<T>`) stay as thin R shims.
  List them in `src/libactionet/TODO.md`.
- Returns use the P3 capsule-move path.
- C-to-F candidates left by P3 (still C-order through `arma_mat_to_numpy_c` in `wp_to_dict.hpp`):
  `reduction_field_to_dict` and `kernel_reduction_to_dict` (`S_r`, `U`, `A`, `B`), `svd_to_dict` and
  `svd_field_to_dict` (`u`, `v`), `perturbed_svd_to_dict` (`u`, `v`, `A`, `B`). On backed persist a flip
  moves the transpose into the h5py write, so check that path when flipping.

## P4.8 Python metadata and UX (T0, metadata additions only)

**Evidence:**
- (Verified) `kernel.py:140-141`: `inplace=False` calls `adata.copy()`, which raises an obscure anndata
  error on backed objects.
- (Verified) `svd.py:83, 88, 112`: the auto-selection messages use `print`.
- (Reported) The message prints even when `precomputed_svd` is supplied, and the resolved
  `n_components` is not recorded when clamped.

**Change:**
- `uns[f"{key_added}_params"]` adds:
  - `n_components_resolved`;
  - `svd_backend_requested="cpu"` and `svd_backend_resolved="cpu"`, matching the launchpad's "metadata
    records requested and resolved backend";
  - `layer` (P7 uses this to check the correction runs on the same layer);
  - the IRLB diagnostics (P4.2).
- Skip algorithm selection and its message entirely when `precomputed_svd` is given.
- Messages: only under `verbose=True`, through `logging.getLogger("actionet")`. P6 sets the pipeline
  logging convention; use the same logger name.
- `inplace=False` with backed input raises `ValueError` before any work, with a message suggesting
  `adata.to_memory()` or `inplace=True`.

**Tests:** extend `tests/test_fused_pipeline_parity.py` or add `tests/test_kernel_metadata.py`:
- the new keys are present;
- there is no algorithm message when a precomputed SVD is used;
- backed `inplace=False` raises `ValueError`.

## Deferred to P8 (do not do here)

- The fused backed `normal_matmat` implementation, and folding the kernel perturbation passes
  (`reduce_kernel.cpp:106-132`, 2 extra passes) into Halko's first pass. Target: `reduce_kernel` on
  backed input goes from 14 passes to 6.
- Changing the `fused_power` default for backed inputs.

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/test_irlb_svd_parity.py tests/test_svd_robustness.py tests/test_kernel_metadata.py -q
pytest tests/core_cleanup -q            # after regenerating goldens for P4.1 + P4.4
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/benchmark_svd_inmemory_defaults.py
python tests/benchmark_irlb_svd_simple.py
python tests/core_cleanup/perf_baseline.py --steps reduce_kernel --datasets scale_25k,scale_200k
```

## Acceptance

- The RNG is portable: the C++ test passes on macOS and Linux, and Halko goldens match across
  platforms (T2).
- No silent rank collapse (the 1e-8-scaled test passes). Non-converged IRLB is valid and warns.
- Dense, sparse and backed Halko agree (T2).
- In-memory sparse SVD speedups recorded. Default re-benchmark recorded, with a proposal if the
  threshold is met.
- Every T3 change has a `DECISIONS.md` entry and regenerated references.

## Docs and `DECISIONS.md`

- `DECISIONS.md` "Public SVD surface":
  - the portable sketch RNG (`mt19937_64` + `aarand`, host-generated; seeds 0 and 1 now differ);
  - the orientation of perturbed SVD outputs;
  - IRLB diagnostics and the non-convergence warning;
  - unified Halko driver; `fused_power` exists but is off by default.
- `DECISIONS.md` "Sparse in-memory: IRLB": refreshed benchmark numbers after the kernel change.
- `docs/` SVD / kernel pages: the new `uns` keys and the warning.
- `src/libactionet/plans/GPU_BACKEND_PLAN.md`: a pointer to `halko_driver.hpp`'s Backend concept as the
  CUDA implementation target.

## Risks

- **Many references at once.** The T3 RNG change touches every reference that includes Halko output.
  Keep it in one commit with regenerated goldens, and the R coordination note
  (`X_decisions_docs_r_coordination.md`).
- **CholeskyQR2 stability.** It's less stable for very ill-conditioned blocks; the `qr_econ` fallback
  covers that. Log the fallback count under `verbose`.
- **Small-matrix behavior changes** with the IRLB `work` clamp. Covered by the new test.

## Results

In progress on `core-cleanup/p4-svd` in both repos, from parent `a84c2d0` and libactionet `4aab3ee`.
Ledger entry: [RESULTS.md](RESULTS.md) ("P4 - Kernel reduction and SVD").

### Slice A (P4.1, P4.3, P4.4), 2026-12-15

Commits: libactionet `1dc47da`; parent: the commit that bumps the submodule to it.

| Item | Tier | Evidence |
|---|---|---|
| P4.1 Portable Halko sketch | T3 for Halko; T0 for IRLB | `randNorm(l, m, seed)` is `std::mt19937_64` with aarand pairs through `fill_standard_normal`, IRLB's former `irlb_StdNorm` stream (including its even-`n` last draw). `test_decomp_utils`: the first 8 draws for seeds 0, 1 and 42 match an independent Python implementation of mt19937_64 and aarand to 1e-14; seeds 0 and 1 differ |
| P4.3 CholeskyQR2 | T2 for regular input (inside P4.1's T3 for Halko); fixes the small-scale collapse | `orthonormalize` replaces `gram_schmidt` (deleted). `tests/test_svd_robustness.py`: Halko on `1e-8 A` and `1e6 A` equals the scaled Halko of `A` to about 1e-15 relative, dense and sparse, both orientations. At `1e-8` the sketch columns have norms of about 3e-6, below the old absolute 1e-4 cutoff, so the old code zeroed the whole sketch. Rank-3 input with k = 10 gives the exact 3 singular values, the rest below 1e-15, and orthonormal U and V. `test_decomp_utils` covers the fallback (rank 3, cond 1e10, zero block) and the no-fallback case (cond 1e5) |
| P4.4 Orientation after `perturbedSVD` | T3, signs only | `batch_correction` flips 18 (vanilla) and 17 (grouped) of 30 columns and is bitwise equal after the flips. `reduce_kernel` with IRLB was already oriented, so it stays T0. `smooth_kernel` (`_core.perturbed_svd`) and R's `C_perturbedSVD` are oriented too |

Goldens (fresh capture against the P3 goldens at threads = 1; the chained and golden-fed captures
classify the same):
- T0: `reduce_kernel` IRLB items, `run_action`, `build_network`, `centrality`, `diffusion`, `layout`,
  `colors`, `imputation`, `subset_backed`.
- T2 (column signs): `batch_correction`.
- T3: `reduce_kernel` Halko items and `reduce_kernel_backed` (CSR and CSC bitwise equal to each other).
  Halko's singular values move by up to 2.6%, with unchanged accuracy: against IRLB, mean relative
  error 1.46% before and 1.47% after, max 5.4% and 4.8%, captured energy 0.014% lower. That spread
  is Halko's own tail error at oversampling 2 (D6), not the change.
- Re-captured at libactionet `1dc47da`. `pytest tests/core_cleanup`: 20 passed; 11/11 with
  `ACTIONET_GOLDEN_TIER=T0`.

Tests: full suite 938 passed, 1 skipped (P3 had 925; 13 new robustness tests); ctest 9/9.

Deviations from the plan text:
- The C++ tests are in `test_decomp_utils.cpp`, which covers the RNG, orthonormalization and
  orientation, instead of a separate `test_decomp_rng.cpp`.
- `orthonormalize(arma::mat&)` takes no `ExecutionPolicy`. It does only BLAS-3 and LAPACK work, which
  the policy doesn't control; the slice C driver's backend owns that choice.
- The P7 fixture `tests/fixtures/batch_correction_grouped_reference.npz` is not regenerated. It
  records the pre-change prototype output on purpose, and `test_batch_correction_grouped.py` compares
  columns up to sign, so it still passes and stays a regression anchor.
- `reduce_kernel` stays `soft:T2` in `tolerances.yaml` until a Linux capture confirms that Halko
  agrees across platforms; the comment is updated.
- The orthonormalization fallback count is logged under `verbose` in slice C, where the driver takes
  over Halko's progress output.

### Slice B (P4.2), 2026-12-15

Commits: libactionet `ba12578`; parent: the commit that bumps the submodule to it.

| Item | Tier | Evidence |
|---|---|---|
| Live-basis result at the iteration limit | T3 for non-converged output; T0 when converged | IRLB breaks before restarting on its last permitted iteration. `max_iter` 1 and 3 on a 300 x 200 matrix (k = 10, dense and sparse) give orthonormal U and V and `U' A V = diag(d)` to about 1e-15, plus the `RuntimeWarning`. With the old restart restored through a temporary toggle, the orthonormality error is 0.5-0.7 |
| Basis width `min(dim + 7, min(m, n))` | T3 where `dim + 7 > min(m, n)` | 10 x 8 and 8 x 10 with k = 5 match LAPACK to 3e-15 and 1.3e-9 (the wide case stops on the normal residual test). Without the clamp: errors around 7e11. Once the width is clamped, an exhausted basis has a zero residual, so IRLB also counts as converged when the residual is at most `1e-12 * sigma_max` |
| Small-SVD check | T0 | A failed `arma::svd` of B throws `std::runtime_error("IRLB: small SVD failed at restart N")` |
| Diagnostics and warning | T0 (new keys) | `SVDResult::diagnostics` (`converged`, `n_restarts`, `n_matvec`) reaches the `_core` dicts, `run_svd(return_operator_compatible=False)` and `uns["action_params"]`; omitted for `precomputed_svd`. The C++ message is verbose-only |
| `k > dim` restart clamp | Kept | Benchmark below |

Clamp benchmark (IRLB, sparse, `max_iter=0`, default threads; median of 3 runs, 2 interleaved reps
that agree to within 2%; separate processes per setting). Real data is `scale_subset_25k` and
`scale_subset_50k` with `_prepare_sparse_matrix` from `tests/benchmark_svd_inmemory_defaults.py`. The
reference is ARPACK (`svds`, `tol=1e-13`).

| Matrix | k | Clamp (s) | No clamp (s) | Restarts | Matvecs | Sigma error, clamp | Sigma error, no clamp |
|---|---|---|---|---|---|---|---|
| Synthetic flat spectrum, 20000 x 5000 | 30 | 13.9 | 17.1 | 79 / 216 | 1180 / 1446 | 9.7e-7 | 1.3e-6 |
| Synthetic flat spectrum | 50 | 16.4 | 19.5 | 91 / 244 | 1388 / 1630 | 1.7e-6 | 1.3e-6 |
| 25k cells | 30 | 5.35 | 5.05 | 5 / 9 | 144 / 136 | 1.8e-8 | 7.4e-8 |
| 25k cells | 50 | 15.5 | 13.1 | 22 / 39 | 422 / 356 | 1.3e-6 | 1.4e-5 |
| 50k cells | 30 | 11.8 | 10.7 | 6 / 10 | 158 / 142 | 2.1e-10 | 1.5e-8 |
| 50k cells | 50 | 25.2 | 23.1 | 16 / 31 | 338 / 308 | 1.2e-6 | 1.1e-6 |

Removing the clamp is 6-15% faster on real data but up to 70x less accurate there, and 19-23% slower
on the flat spectrum. It fails the plan's bar (faster at equal accuracy), so the clamp stays, with a
comment in `svd_irbla.cpp`.

Goldens: a fresh capture classifies T0 on all 11 steps against the slice A goldens, so they are not
re-captured.

Tests: full suite 949 passed, 1 skipped (11 new in `tests/test_svd_robustness.py`); ctest 9/9.

Deviations from the plan text:
- The diagnostics are a nested `SVDDiagnostics` struct (`SVDResult::diagnostics`), so
  `KernelReductionResult` carries them as one member.
- Added the invariant-residual convergence test. The width clamp needs it: without it an exhausted
  basis never passes `irlb_convtests` on the first iteration.
- The clamp A/B used a scratch script instead of `benchmark_irlb_svd_simple.py` and
  `benchmark_svd_inmemory_defaults.py`. The toggle is read once per process, and the plan's accuracy
  criterion needs a converged reference, which neither script computes. It uses the same tiers and
  preprocessing.
- The tests are in `tests/test_svd_robustness.py`. `tests/test_marshalling.py` (exact key lists) and
  the `_core` fakes in `tests/backed/test_write_chunk_controls.py` include the new keys.

Findings, not changed:
- At its fixed tolerance (residual below `1e-5 * sigma_max`), IRLB's singular values are accurate to
  about 1e-6 relative at k = 50 on these matrices, with or without the clamp, so the plan's 1e-8 bar
  isn't reachable at the default. The tolerance isn't exposed.
- IRLB's breakdown thresholds are absolute (`eps = 3e-13`), so input with entries below about 1e-12
  can trigger spurious breakdowns.
