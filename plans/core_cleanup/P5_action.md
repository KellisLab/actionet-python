# P5 - ACTION

**Repos:** both.
**Depends on:**
- P3: `parallel_for_safe` (already piloted on the k-loop), `ExecutionPolicy`, views and capsule
  returns, `throw_if`;
- P1.1, P1.2, P1.5, P1.10: overflows, offsets, schedule.

**Unblocks:** nothing structurally. It improves `run_actionet` wall time and peak memory.
**Suggested topic branch:** `core-cleanup/p5-action`, in both repos.

## Goal

1. Remove the remaining ACTION crash and undefined-behavior paths.
2. Make ACTION input and output zero-copy.
3. Cut allocation churn and transient memory in the AA and simplex-regression hot loops, without
   changing arithmetic order.
4. Add a small seam so per-k AA jobs can later be batched on an accelerator.

Algorithmic changes that alter the iteration path are kept in a separate, evidence-gated sub-phase
(P5.B).

## Constraints (from `context/DECISIONS.md`; do not re-litigate)

- **"BLAS policy for ACTION":** outer OpenMP over k owns parallelism. Private inline kernels handle
  shapes up to 128. Assignment results must be identical across backends and thread counts; C/H are
  compared at `rtol=1e-8, atol=1e-10`.
- **"Deferred" list in that entry:** batched active-set solves, blocked/fused AA updates, workspace
  reuse and convergence policy "require separate numerical and performance evidence". The workspace
  items in P5.5/P5.6 must be T0 (no output change), so they are not T3. They are gated on T0 evidence
  plus a benchmark, and they update that `DECISIONS.md` entry's deferred list when they land.
- **"ACTION numerical decision stability":** the support threshold is 1e-6, and SPA tie handling, AA
  convergence, merge effective-rank rounding and the argmax all keep their values.

## File ownership

| Slice | Files |
|---|---|
| A (decomposition loop + AA) | `src/libactionet/src/action/action_decomp.cpp`, `src/libactionet/include/action/action_decomp.hpp`, `src/libactionet/src/action/aa.cpp`, `src/libactionet/include/action/aa.hpp` |
| B (solvers + small kernels) | `src/libactionet/src/action/simplex_regression.cpp`, `src/libactionet/include/action/simplex_regression.hpp`, `src/libactionet/src/utils_internal/utils_active_set.cpp`, `src/libactionet/include/utils_internal/utils_active_set.hpp`, `src/libactionet/include/utils_internal/utils_small_dense.hpp` |
| C (post-processing) | `src/libactionet/src/action/action_post.cpp`, `src/libactionet/include/action/action_post.hpp` |
| D (I/O + Python) | `src/libactionet/src/action/action_main.cpp`, `src/libactionet/include/action/action_main.hpp`, `src/actionet/bindings/wp_action.cpp`, `src/actionet/action/run_action.py`, `src/actionet/action/archetypes.py` (docstrings only) |

B defines the solver workspace API (P5.6) before A uses it in AA (P5.5). C and D are independent.

---

## Baseline (2026-12-25, merged P4 tip)

Compare P5 against these numbers, not `BASELINE.md`: P4.9 changed the reduction that ACTION runs on. `run_action`,
k = 2..30, C matrices returned, on the Linux server (Xeon 8581C, 24 cores / 48 threads; GCC 13, OpenBLAS, `-O3`), at
parent `b08aefb` and libactionet `8202e04`.

| Dataset | Threads | Trials | Wall s, median (range) | Peak dRSS MB, parent / in-child |
|---|---|---|---|---|
| `scale_25k` | 1 | 3 | 308.3 (293.3-309.2) | 306 / 364 |
| `scale_25k` | 4 | 3 | 76.9 (76.0-77.9) | 337 / 373 |
| `scale_25k` | 8 | 3 | 40.9 (40.4-40.9) | 392 / 415 |
| `scale_25k` | 16 | 3 | 21.9 (21.9-22.9) | 543 / 543 |
| `scale_25k` | 48 | 3 | 20.0 (19.5-21.4) | 704 / 704 |
| `scale_200k` | 1 | 1 | 3083 | 3027 / 3080 |
| `scale_200k` | 4 | 1 | 758.9 | 3369 / 3410 |
| `scale_200k` | 8 | 3 | 386.6 (383.1-389.4) | 3651 / 3693 |
| `scale_200k` | 16 | 3 | 206.6 (205.6-207.0) | 4356 / 4375 |
| `scale_200k` | 48 | 3 | 190.8 (176.9-192.8) | 5610 / 5618 |

- "Parent" is `child_peak_rss_mb` minus `rss_before_mb`; "in-child" is `peak_rss_mb`. They agree at 200k. Quote the
  parent's, since the in-child sampler can miss memory allocated under the GIL.
- The 30% peak-reduction target (Acceptance) means at most about 3050 MB at 200k cells and 16 threads.
- 48 threads gain only 8-9% over 16, because there are 29 k levels and 24 cores (P5.B3).
- To reproduce, reuse the cached inputs: `perf_baseline.py --steps run_action --prep-dir
  /data/actionet_p4_linux_check/scratch/perf_cache_p4`. Raw results:
  `/data/actionet_p4_linux_check/results/run_action_baseline/`.

---

## P5.1 SPA once at `k_max`, and the rank-exhaustion crash (T0 for full-rank input; fixes a crash)

**Evidence (Verified):**
- `src/libactionet/src/action/spa.cpp:22-68`: SPA's loop over `i = 1..k` does not depend on `k`, apart
  from buffer sizes. **SPA at k is therefore exactly the first k picks of SPA at `k_max`**, with the
  same floating-point operations in the same order.
- `action_decomp.cpp:38-52` reruns SPA for every k inside the parallel loop. The SPA work is
  `sum(k) ≈ k_max^2/2` column-selections instead of `k_max`.
- `spa.cpp:28-34, 70-75`: once the residual is exhausted, `a = 0`, so `(a - normM)/a` is NaN, `b` is
  empty, SPA breaks, and `selected_cols` shrinks below k.
- The input is `d x n_cells` (internal orientation), so its rank is at most d = `n_components`. **Any
  `k_max > d` (for example `k_max=50` on a 30-component reduction) triggers the early break.**
- Then `W` has fewer than k columns, AA returns fewer than k columns, and
  `trace.C_stacked.cols(off, off + k - 1) = AA_res(0)` (`action_decomp.cpp:48-49`) throws a dimension
  mismatch inside the OpenMP region, which calls `std::terminate`. P3 turns that into an exception, but
  the behavior is still wrong.
- (Verified 2026-12-08: `spa.cpp`, `action_decomp.cpp`, and the R check in
  `linux_mkl/P3_LINUX_RESULTS.md`.) This qualifies the bold claim above: the early break needs exact
  zeros, and the existing clamp uses the wrong dimension.
  - SPA breaks only when `a = 0`, that is, when every residual norm is exactly 0 after the clamp at 0
    (`spa.cpp:26-34, 64-65`). With generic input, roundoff almost always leaves some residuals positive
    (from reading the code; not run). SPA then keeps picking columns from roundoff-level residuals past
    d, and `selected_cols` keeps k entries.
  - So the crash needs a constructed input. The P3 test (`test_decomp_action_rank_exhaustion_raises`)
    and the R check use cells that are positive multiples of the d basis vectors; the R check also
    rounds the values to multiples of 1/16. On that input, P3 gives an R error and the session
    survives; the pre-P3 builds abort R (exit 134).
  - `decompACTION` already clamps `k_max = std::min(k_max, (int)S_r.n_cols)` (`action_decomp.cpp:14`,
    and `k_max == -1` maps to the same value at line 11). In the internal orientation that is the number
    of cells, not d.
  - Clamp `k_max` to d first, and then to SPA's count. SPA's count alone misses generic input with
    `k_max > d`, which the planned `run_action(k_max=n_components+20)` test will likely get from a real
    reduction. Until P5.1, `actionet-r`'s `runACTION` could cap `k_max` at `ncol(S_r)`
    (`src/libactionet/TODO.md`).

**Change:**
- Compute `ResSPA spa = runSPA(S_r, k_max)` once, before the loop.
- `k_max_eff = min(k_max, spa.selected_cols.n_elem)`. If `k_max_eff < k_max`:
  - clamp;
  - record `k_max_effective` in the result struct;
  - Python warns: "reduction rank exhausted at k=…; k_max clamped".

  Compute T and the offsets *after* clamping.
- If `k_max_eff < k_min`, throw `std::invalid_argument`, which surfaces as `ValueError`.
- Inside the loop, `selected_cols[k] = spa.selected_cols.head(k)`.

**Tests (`tests/test_action_contract.py`, new):**
- `selected_cols` for every k equals the k-prefix of SPA at `k_max` (expose it through
  `decomp_action`, which already returns per-k results);
- `run_action(k_max=n_components+20)` completes with a warning, and `uns` records `k_max_effective`;
- P0 `run_action` golden is T0.

## P5.2 Exceptions and explicit checks (T0)

**Evidence (Reported):**
- The capacity checks in the active-set solver are `assert`s (`utils_active_set.cpp:193, 445`). They
  are compiled out under `NDEBUG`, which gives out-of-bounds writes on violation.
- Armadillo bounds checks are the only other guard (see P2.15).
- (Verified 2026-12-08, Linux check: `linux_mkl/P3_LINUX_RESULTS.md` Finding 1.) `ProgressMonitor`
  (`include/utils_internal/utils_parallel.hpp:29-70`; its only user is `decompACTION`) sleeps in whole
  500 ms slices, and `stop()` joins it. So `decompACTION` returns only at the first tick after the k-loop
  exits, normally or through `Cancelled`.
  - Ctrl-C stops `decomp_action` and `run_action` 0.2-0.7 s after the signal, against 0.05-0.2 s for
    `build_network`. The test's 0.3 s interrupt always gets the best case, 0.2 s.
  - Every `decomp_action` and `run_action` call takes at least 0.5 s, however small: 0.50 s on a 40 x 5
    input, the same at the P2 tip. R's smoke `runACTION` takes 0.51 s.

**Change:**
- Replace the asserts with `throw_if(...)` (P3.6) and a message that names the solver and the sizes.
- Check that the k-loop uses `parallel_for_safe` (P3 pilot) with `schedule(dynamic,1)` and descending k
  (P1.10).
- Wake the progress monitor on `stop()`, for example with a condition variable and `wait_for` instead of
  `sleep_for`. That removes the 0.5 s floor and brings ACTION's Ctrl-C latency to the cancellation poll's
  (at most 200 ms). Output is unchanged (T0). `utils_parallel.hpp` is outside the file-ownership table;
  `decompACTION` is its only user.

## P5.3 Input validation and NaN safety (T0 on valid input; fixes degenerate cases)

**Evidence (Verified):**
- `action_post.cpp:19-21`: `backbone = arma::cor(trans(H_stacked))`. An archetype with a constant H row
  gives a NaN row and column. The clamp `val < 0 ? 0 : val` keeps NaN, so `s = sum(backbone, 1)` is
  NaN for **every** row. Then `denom > 0` is false, every transitivity is 0, `zscore` is NaN, and
  `transitivity_z < spec_th` is false. **Specificity pruning silently switches off for the whole run.**
- `action_post.cpp:108-111`: if every archetype is pruned, `mergeArchetypes` gets zero columns.
  `arch_no = round(0/0)` is undefined behavior, and so is `candidates(span(0, arch_no-1))`.
- `action_post.cpp:117-150`: `mergeArchetypes(..., int thread_no)` never uses `thread_no`, and
  `runSimplexRegression(W_r_merged, S_r, false)` runs with default threading. The `n_threads` passed by
  the user is ignored for this step.
- `utils_small_dense.hpp:86-94` `gemv` transpose branch: `y[col] = alpha*sum + beta*y[col]` reads `y`
  when `beta == 0`. BLAS semantics say `y` need not be initialized then, so NaN garbage propagates.
- Python `run_action.py` does no validation of the k range, finiteness or `min_observations`.
- (P3.7 audit) `mergeArchetypes` normalizes its `H_stacked` argument in place, and its header doesn't say
  so. Document the in-place contract, or copy internally and make the parameter const.

**Change:**
- `collectArchetypes`: run `backbone.replace(arma::datum::nan, 0.0)` right after `cor`. When
  `stddev(transitivity) == 0`, mark no archetype non-specific, which matches today's effective behavior
  on non-degenerate input.
- Empty retained set: throw `std::invalid_argument("ACTION: all archetypes were pruned; lower specificity_threshold or min_observations")`.
- `mergeArchetypes` takes `const ExecutionPolicy&` (a legacy `int` shim stays for R) and passes the
  thread count to `runSimplexRegression`.
- `gemv`: `y[col] = (beta == 0.0) ? alpha*sum : alpha*sum + beta*y[col]`. This is T0 for finite `y`.
- Python validation:
  - `2 <= k_min <= k_max`;
  - `np.isfinite(S_r).all()`;
  - `min_observations >= 0`;
  - `specificity_threshold` is finite.

**Tests:**
- C++ `src/libactionet/tests/test_action_post.cpp`: an H with one constant row still prunes the other
  non-specific rows; an all-pruned input throws.
- Python: NaN input raises `ValueError`; `n_threads=1` versus `n_threads=8` is T1 (existing contract).

## P5.4 Zero-copy ACTION I/O (T0)

**Evidence:**
- (Verified) `run_action.py:95-101`:
  - `tools.l1_norm_scale(S_r, axis=1)` makes copy 1;
  - `np.ascontiguousarray(S_r)` may make copy 2;
  - the binding `numpy_to_arma_mat` makes a C-order to Armadillo transposed copy (copy 3);
  - `runACTION` makes `S_r_internal = S_r.t()` (`action_main.cpp:12`), copy 4, which is a transpose
    back to `k x cells`.
- **A C-order `cells x k` numpy buffer is already the internal column-major `k x cells` layout**, so
  every one of those copies can go.
- (Verified) Output: `action_main.cpp:35, 41` build `H_stacked_t = pruned.H_stacked.t()` and
  `H_merged_t = merged.H_merged.t()`, then the binding copies again with memcpy. An Armadillo `T x cells`
  column-major buffer **is** a C-order `cells x T` numpy array. At 1M cells and T=465 that is about
  3.7 GB per copy.
- (P3 Results) `run_action` still returns `H_stacked`, `H_merged`, `C_stacked` and `C_merged` through
  `arma_mat_to_numpy_c` (`wp_action.cpp:70-74`). `move_to_numpy_transposed` exists for H but has no
  caller yet.

**Change:**
- New internal entry: `runACTION_internal(const arma::mat& S_r_kxn, const ACTIONOptions&, const ExecutionPolicy&)`.
  The current `runACTION(const arma::mat& S_r /*cells x k*/, ...)` stays as an R shim and is logged in
  `src/libactionet/TODO.md`.
- Binding:
  - `held_dense(S_r)`. C-order f64 is aliased as `k x cells` with zero copies.
  - When `prenormalize=True`, the binding makes **one** owned copy with L1 row normalization applied
    in the same pass. Move the prenormalization into C++, and keep the Python flag and semantics.
  - Any other dtype or layout gets one `materialize`.
- Return `H_stacked` and `H_merged` (Armadillo `T x cells`, column-major) through P3's
  `move_to_numpy_transposed` (P3.5): a C-order `cells x T` numpy view over the same buffer, with no copy
  and no transpose.
- `C_stacked` and `C_merged` (`cells x T`, column-major) go through P3's `move_to_numpy` as F-order
  arrays. anndata and h5py accept these.
- Clear the result-struct slots as each one is converted, so peak memory drops progressively.
- Remove `np.ascontiguousarray` and the Python-side prenormalization in `run_action.py`, but keep the
  public arguments.

**Tests:**
- `_core._debug.marshal_stats()`: 0 input copies for C-order f64 with `prenormalize=False`; 1 copy with
  `prenormalize=True`.
- Outputs are T0 against P0 goldens. That includes `np.asarray` layout-insensitive equality; layout
  flags may differ.
- Peak RSS on `scale_200k` drops, and the drop is recorded.

## P5.5 AA buffer hygiene: workspace reuse, same arithmetic (T0 required; gated)

**Evidence:**
- (Verified) `aa.cpp:28-75`. Per AA iteration:
  - `H = runSimplexRegression(W, A, true)` allocates a new `k x n` H;
  - `arma::mat R = small_dense::residual_product(A, W, H)` allocates a new `d x n` R;
  - `arma::mat Ht = arma::trans(H)` allocates an `n x k` copy.

  Per archetype i: `w`, `h`, `b`, `w_new` and `delta` are new vectors.
- (Verified) `action_decomp.cpp:23-24` allocates the stacked buffers with the default (zero) fill, a
  full write pass over about 2 x 3.7 GB at 1M cells. Then `:48-49` copies each `AA_res` into its slice.

**Change (arithmetic order must not change):**
- An `AAWorkspace` holding persistent R, H and per-i vectors, sized once per k. The residual product
  writes into R in place.
- Drop `Ht`. Read row i of H with stride k. This needs a strided-x variant of `small_dense::gemv` and
  `dot` (slice B adds `incx`).
- `runSimplexRegression` gains an output-buffer overload (slice B) and updates H in place.
- `runAA` writes C and H directly into the caller's stacked slices (subview pointers plus leading
  dimension), with no `AA_res` copy.
- `arma::mat(n, T, arma::fill::none)` for the stacked buffers. Every element is written by exactly one
  k.

**Gate:**
- bitwise T0 on P0 `run_action` goldens at `n_threads ∈ {1, 4, 8}`;
- `tests/test_action_small_dense_kernels.py` passes;
- `tests/benchmark_action_blas_backends.py` shows no regression.

Record the time and allocation-count deltas, using `MallocStackLogging` / `heaptrack` if available.
Then add the `DECISIONS.md` note (workspace reuse landed, T0 evidence).

## P5.6 Active-set solver workspace (T0 required; gated)

**Evidence (Reported):** `simplex_regression.cpp:25-29` and `utils_active_set.cpp:301-349` allocate
solver scratch on every call. Simplex regression solves one small problem per cell column per AA
iteration, so that is millions of allocations per run.

**Change:**
- An `ActiveSetWorkspace {m, L, buffers...}` that grows monotonically and is owned by the AA workspace,
  one per k job, so no sharing between threads.
- Both solvers (`utils_active_set.cpp:17` and `:273` variants) take `ActiveSetWorkspace&`. The legacy
  signatures allocate a local workspace and forward to the new ones.

**Gate:** the same as P5.5.

## P5.7 `collectArchetypes` in one pass (T0)

**Evidence (Verified):**
- `action_post.cpp:94-98`: `conv_to<umat>::from(C_stacked > tol)` materializes a `cells x T` 64-bit
  matrix (about 3.7 GB at 1M x 465) just to count supports.
- The landmark loop (`:76-92`) already visits each column.
- (P3.7 audit) `collectArchetypes(arma::mat& C_stacked, arma::mat& H_stacked, ...)` only reads its inputs.
  Make them const in this pass.

**Change:**
- One parallel loop over archetype columns computes the support count and the landmark intersection
  together. Use the same predicate (`> simplex_coefficient_support_tolerance`) and the same
  `landmark_proximity_tolerance`.
- Counting order doesn't affect integers, so this is T0.
- Keep the `stdout_printf` summaries, behind `verbose` once P6 standardizes logging.

**Test:** P0 golden is T0, and peak RSS is recorded.

## P5.8 Python API hygiene (T0, metadata additions)

**Evidence (Verified):** `run_action.py:108-120` writes `C_stacked`/`C_merged` only when
`return_c_matrices=True`, and never removes stale keys from an earlier run. `uns` gets no record of the
parameters.

**Change:**
- With `return_c_matrices=False`, remove `obsm["C_stacked"]` and `obsm["C_merged"]` if present.
  - In memory: `pop`.
  - Backed: pass a deletion through the persist layer if it supports one. If not, document the
    limitation and track it in P9.5 (replace-not-merge semantics).
- Add `uns["action_params"]`:
  - `k_min`, `k_max`, `k_max_effective`;
  - `max_iter`, `tolerance`, `specificity_threshold`, `min_observations`;
  - `prenormalize`, `reduction_key`;
  - `n_stacked`, `n_merged`.
- Docstrings:
  - `tolerance=1e-100` effectively disables early stopping;
  - give the real low-level defaults;
  - `assigned_archetype` labels are 0-based;
  - describe the `k_max` clamping (P5.1).

**Test:** a second run with `return_c_matrices=False` leaves no `C_*` keys, and `uns` has the params.

## P5.9 AA job seam for later accelerator batching (T0)

**Change:** route the per-k body through
`AAJob { const arma::mat& S_r_kxn; arma::uvec init_cols; int max_it; double tol; double* C_out; arma::uword ldc; double* H_out; arma::uword ldh; }`
and `run_aa_job(const AAJob&, AAWorkspace&, const ExecutionPolicy&)`.
- No behavior change.
- It gives a future batched or device implementation one function to replace.
- Document it in `src/libactionet/plans/GPU_BACKEND_PLAN.md` as a non-v1 candidate. GPU v1 scope is
  SVD-first, per `DECISIONS.md` "GPU backend scope and platform".

---

## P5.B Evidence-gated sub-phase (separate PRs; each needs benchmark evidence plus a `DECISIONS.md` entry)

These change the iteration path or the parallelism model. Each must report T1 (identical decisions,
C/H within the contract) across thread counts and BLAS backends, plus time and memory, before it
lands. Items marked T2 change the arithmetic, so they also need explicit approval: they are not on the
README's approved T3 list. Record each as a pending decision in `X_decisions_docs_r_coordination.md`.

| ID | Change | Expected win | Tier | Notes |
|---|---|---|---|---|
| P5.B1 | C-update warm start: seed the active set from the previous iteration's support. Lazy `Gplus`. | Fewer active-set iterations | T1 | Unique optimum when W has full column rank |
| P5.B2 | AA without a stored residual: compute `R h = A h − W (H h)` on the fly | About 240 MB per thread (d=30, 1M cells), about 11.6 GB at 48 threads | T2 | Changes arithmetic |
| P5.B3 | Inner threads for the tail (the last k jobs when fewer jobs than threads remain) | Shorter tail at high thread counts | T1 | **Changes "BLAS policy for ACTION"**, so needs explicit approval |
| P5.B4 | Gram-based merge regression | Less merge time | T1 | |
| P5.B5 | Chunked `cor` without `trans(H_stacked)` | About 3.7 GB transient at 1M x 465 | T2 | Centered Gram in row blocks |

**P5.B3 evidence (Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`):**
- `decompACTION` parallelizes only across k levels (`action_decomp.cpp:46`). It caps the thread count
  at the number of levels (`:23`, `get_num_threads(k_tot, thread_no)`).
- With k = 2..30 (29 levels) and 48 threads, 19 threads are idle for the whole run, not just the tail.
- On `scale_200k`, P1's `run_action` time ratio against P0 is 0.69 at 4 threads but 0.99 at 48.
- So P5.B3 should also cover `thread_no > k_tot` from the start, for example by giving each level
  `thread_no / k_tot` inner threads. Measure it at 48 threads on `scale_200k`.

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/test_action_contract.py tests/test_action_small_dense_kernels.py tests/test_spa_early_break.py -q
pytest tests/core_cleanup -q -k "run_action"
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/benchmark_action_blas_backends.py
python tests/core_cleanup/perf_baseline.py --steps run_action --datasets scale_25k,scale_200k --threads 1,8,16
```

## Acceptance

- `k_max > rank` no longer crashes.
- A constant H row no longer disables pruning.
- An all-pruned run raises `ValueError`.
- `n_threads` is honored in merge.
- Zero-copy I/O confirmed by `marshal_stats`.
- Peak RSS and wall-time deltas recorded on `scale_200k`, with the 1M-cell extrapolation in
  `RESULTS.md`. Target: at least 30% peak reduction from P5.4 plus P5.5 plus P5.7.
- Every P5.1-P5.9 item is T0 on goldens (or T1 where noted), at 1, 4 and 8 threads.

## Docs and `DECISIONS.md`

- "BLAS policy for ACTION", Deferred list: record workspace reuse as landed (P5.5/P5.6) with its
  evidence.
- "ACTION numerical decision stability": add the rank-exhaustion clamping rule and the NaN-safe
  backbone.
- `docs/` ACTION page: `k_max_effective`, the new `uns["action_params"]`, the removal of stale C keys.

## Risks

- Zero-copy aliasing requires the const-correct `runACTION_internal` (P3.7). Never alias into a
  mutating path.
- In-place SR output and strided gemv must keep the exact operation order, or T0 fails. Land P5.5 and
  P5.6 as separate commits so a failure can be bisected.
