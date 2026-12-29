# P5 - ACTION

**Status (2026-12-28):** complete, P5.B and the audit included; checked on Linux and in R, in `dev`. A later fix, the SPA rank tolerance ("Rank
tolerance", at the end), is not in `dev` yet. It is confirmed in a `-march=native` build on Linux
(2026-12-29, [linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md)).

**Repos:** both.
**Depends on:**
- P3: `parallel_for_safe` (already piloted on the k-loop), `ExecutionPolicy`, views and capsule
  returns, `throw_if`;
- P1.1, P1.2, P1.5, P1.10: overflows, offsets, schedule.

**Unblocks:** nothing structurally. It improves `run_actionet` wall time and peak memory.
**Suggested topic branch:** `core-cleanup/p5-action`, in both repos, from the `dev-core-cleanup` tip
(P4 audit follow-ups included).

**Reviewed 2026-12-25** against the P0-P4 results and the code at parent `2fff250`, libactionet
`6361427`. Line numbers below are from that commit.

## Goal

1. Remove the remaining ACTION crash and undefined-behavior paths.
2. Make ACTION input and output zero-copy.
3. Cut allocation churn and transient memory in the AA and simplex-regression hot loops, without
   changing arithmetic order.
4. Add a small seam so per-k AA jobs can later be batched on an accelerator.

Algorithmic changes that alter the iteration path are kept in a separate, evidence-gated sub-phase
(P5.B).

## Decisions (user, 2026-12-25)

- **`uns["action_params"]` belongs to `run_action`.** The reduction's parameters move to
  `uns[f"{key}_reduction_params"]` (P5.0).
- **`k_max` is clamped to the reduction dimension d** (T3, README item 13; P5.1).
- **L1 prenormalization moves to C++** (P5.4). Breaking T0 is accepted there, because it is faster and
  gives Python and R one implementation. Target tier: T1.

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
| A (decomposition loop + AA) | `src/libactionet/src/action/action_decomp.cpp`, `src/libactionet/include/action/action_decomp.hpp`, `src/libactionet/src/action/aa.cpp`, `src/libactionet/include/action/aa.hpp`, `src/libactionet/include/utils_internal/utils_parallel.hpp` (`ProgressMonitor` only) |
| B (solvers + small kernels) | `src/libactionet/src/action/simplex_regression.cpp`, `src/libactionet/include/action/simplex_regression.hpp`, `src/libactionet/src/utils_internal/utils_active_set.cpp`, `src/libactionet/include/utils_internal/utils_active_set.hpp`, `src/libactionet/include/utils_internal/utils_small_dense.hpp` |
| C (post-processing) | `src/libactionet/src/action/action_post.cpp`, `src/libactionet/include/action/action_post.hpp` |
| D (I/O + Python) | `src/libactionet/src/action/action_main.cpp`, `src/libactionet/include/action/action_main.hpp`, `src/actionet/bindings/wp_action.cpp`, `src/actionet/bindings/wp_utils.{h,cpp}` (one oriented-input helper), `src/actionet/bindings/wp_to_dict.hpp` (ACTION converters), `src/actionet/action/run_action.py`, `src/actionet/action/archetypes.py`, `src/actionet/pipeline.py` (docstring only) |
| E (P5.0 rename) | `src/actionet/decomposition/kernel.py`, `src/actionet/tools/batch_correction.py` (params key only), and the tests and docs listed in P5.0 |

## Order

1. P5.0, on its own.
2. P5.2 and P5.3. The `gemv` fix must precede P5.6, and the loop guards must precede any new `throw_if`.
3. P5.1, which introduces the result struct.
4. P5.6 (slice B's solver workspace), then P5.5, as separate commits. P5.7 is independent.
5. P5.4 zero-copy I/O.
6. P5.4 L1 prenormalization, in its own commit with recaptured goldens. It comes after the T0 items so
   that they are gated against the current goldens.
7. P5.8 and P5.9.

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
- Still valid at the reviewed commit: the ACTION solver code is unchanged since, and the inputs come from IRLB, which
  the P4 audit left bitwise unchanged.
- 48 threads gain only 8-9% over 16, because there are 29 k levels and 24 cores (P5.B3).
- To reproduce, reuse the cached inputs: `perf_baseline.py --steps run_action --prep-dir
  /data/actionet_p4_linux_check/scratch/perf_cache_p4`. Raw results:
  `/data/actionet_p4_linux_check/results/run_action_baseline/`.

**Where the peak comes from.** One stacked matrix (T = 464 columns for k = 2..30) is 708 MiB at 200k cells.
- *Pruning:* `collectArchetypes` ends with the full C and H plus their pruned copies, up to 4 such matrices
  (about 2.8 GiB). This sets the peak at low thread counts. Measured at 50k cells, 1 thread and `max_it=1`:
  4.6 matrices, the same with and without returned C.
- *Decomposition:* the 2 stacked matrices plus each thread's AA buffers. This sets it at 16 threads and above.

So the target needs both P5.5 (decomposition) and P5.7 (pruning).

---

## P5.0 Rename the reduction's parameter slot (T0 for arrays; metadata key change)

**Evidence (Verified):**
- `reduce_kernel` writes `uns[f"{key_added}_params"]`, which is `uns["action_params"]` by default: sigma,
  layer and solver diagnostics. P5.8's record for `run_action` would replace it.
- `correct_batch_effect`, `correct_basal_expression` (`_load_reduction_state`) and `smooth_kernel` read
  `sigma` from that slot, and both corrections write `uns[f"{corrected_key}_params"]`.
- Backed persist deletes and rewrites a whole `uns` key, so the replacement would also lose `sigma` on disk.
- `actionet-r` reads and writes `<slot>_params$sigma` too (`r_reduction.R:100, 128`, `batch_correct.R:120, 176`,
  `utils_anndata_adapter.R:134-135, 584, 601-614`).

**Change:**
- New key: `uns[f"{key}_reduction_params"]`, for example `action_reduction_params` and
  `action_corrected_reduction_params`. It stays per reduction, because several can coexist, and it says
  "reduction" because corrected reductions use it too.
- One pair of helpers owns the name, `reduction_params_key(key)` and `load_reduction_params(adata, key)`. Every
  reader and writer uses them.
- **Existing files:** the loader falls back to `uns[f"{key}_params"]` when the new key is missing and the old
  entry contains `sigma`. That also covers files written by R.
- **Migration in `run_action`:** if `uns["action_params"]` contains `sigma`, it is an old reduction record. Move it to
  `action_reduction_params` (unless that key exists) in the same `persist_updates` call that writes the new
  `action_params`. Without this, running ACTION on an old file destroys `sigma`.
- `uns[f"{key_added}_params"]` from clustering is unrelated and keeps its name.

**Also update:** `README.md:442`, `docs/api/batch_correction.md`,
`src/libactionet/docs/batch_orthogonalization_algorithm.md:184`, the key names in `context/DECISIONS.md` (three
places), and the tests, benchmarks and `tests/core_cleanup/harness.py` that use the old key
(`rg '_params"\]' tests`). Leave historical results as written.

**Tests:**
- reduce, run ACTION, correct, smooth: all succeed, in memory and backed;
- an object and a backed file with only the old key: correction and smoothing work, and still work after
  `run_action` (sigma migrated, also on disk);
- goldens T0.

## P5.1 SPA once at `k_max`, and the clamp to d (T0 for `k_max <= d`; T3 above it, approved)

**Evidence (Verified):**
- `src/libactionet/src/action/spa.cpp:22-68`: SPA's loop over `i = 1..k` does not depend on `k`, apart
  from buffer sizes. **SPA at k is therefore exactly the first k picks of SPA at `k_max`** (confirmed for
  k = 2..25 on a 1500 x 30 input).
- `action_decomp.cpp:48-52` reruns SPA for every k inside the parallel loop. The SPA work is
  `sum(k) ≈ k_max^2/2` column-selections instead of `k_max`.
- The input is `d x n_cells` (internal orientation), so its rank is at most d = `n_components`.
  `decompACTION` clamps `k_max` to the number of cells (`action_decomp.cpp:14`), not to d.
- **Exactly exhausted residual:** `a = 0`, SPA breaks early, and AA returns fewer than k columns. The copy into the
  stacked slice (`action_decomp.cpp:59-60`) then throws a dimension mismatch, which P3 turned from an abort into
  `RuntimeError`. This needs constructed input (`test_decomp_action_rank_exhaustion_raises`, and the R check in
  `linux_mkl/P3_LINUX_RESULTS.md`).
- **Ordinary input with `k_max > d` runs today.** Past d, SPA picks columns from residuals around 1e-16, that is, from
  rounding noise, so the extra levels start from arbitrary cells and aren't reproducible across platforms. With d = 10,
  `k_max` 10 and 15 gave 44 and 83 stacked archetypes, and 8 and 10 merged.
- The clamp therefore changes the output of working calls. That includes the `run_actionet` docstring example
  (`k_max=50`, with 30 components by default).

**Change:**
- Clamp `k_max` to `min(k_max, d, n_cells)`, with `-1` meaning `min(d, n_cells)`. Then compute
  `ResSPA spa = runSPA(S_r, k_max)` once, before the loop, and clamp again to `spa.selected_cols.n_elem`.
- Compute T and the offsets *after* clamping. `ResACTION::k_max` holds the effective value, as since P1.5.
- `runACTION_internal` (P5.4) returns a typed struct that carries it: the `arma::field` of `runACTION` has no slot for it.
- If the effective `k_max < k_min`, throw `std::invalid_argument`, which surfaces as `ValueError`.
- Python warns when an explicit `k_max` was lowered, naming the requested and effective values and
  `n_components`. No warning for `-1`.
- Inside the loop, `selected_cols[k] = spa.selected_cols.head(k)`.
- The clamp belongs to `decompACTION` only. `runSPA` itself and the SPA inside `mergeArchetypes` are unchanged.
- Fix the `run_actionet` docstring example, and the `k_max` text in `decompose_action`.

SPA now runs outside the parallel region, so its `u.t() * A` may use threaded BLAS. Only the picks are used, and the
tests below check them at several thread counts.

**Tests (`tests/test_action_contract.py`, new):**
- `selected_cols` for every k equals the k-prefix of SPA at `k_max`, at 1, 4 and 8 threads. Return `selected_cols` from
  `decomp_action`, and update the exact key list in `tests/test_marshalling.py::test_action_trace_layout`;
- `run_action(k_max=n_components+20)` equals `k_max=n_components` bitwise, warns, and records `k_max_effective`;
- change `tests/test_parallel_safety.py::test_decomp_action_rank_exhaustion_raises` to expect a clamped result;
- P0 `run_action` golden is T0.

## P5.2 Exceptions and explicit checks (T0)

**Evidence (Verified):**
- The capacity checks in the active-set solver are `assert`s (`utils_active_set.cpp:198, 457`). They
  are compiled out under `NDEBUG`. They also run *after* the writes: `NASet[na]`, `xRed[na]` and `cRed[na]` are
  out of bounds as soon as `na == L` on entry.
- **`simplex_regression.cpp:25, 31` are unguarded `omp parallel for` loops.** Any exception inside them, including a
  new `throw_if`, calls `std::terminate`, even with one thread and even under the guarded k-loop.
- (Linux check: `linux_mkl/P3_LINUX_RESULTS.md` Finding 1.) `ProgressMonitor`
  (`include/utils_internal/utils_parallel.hpp:29-75`; its only user is `decompACTION`) sleeps in whole
  500 ms slices, and `stop()` joins it. So `decompACTION` returns only at the first tick after the k-loop
  exits, normally or through `Cancelled`.
  - Ctrl-C stops `decomp_action` and `run_action` 0.2-0.7 s after the signal, against 0.05-0.2 s for
    `build_network`.
  - Every `decomp_action` and `run_action` call takes at least 0.5 s, however small.

**Already done:** the k-loop uses `parallel_for_safe` with `Dynamic(1)` and descending k (P1.10, P3). Keep it.

**Change, in this order:**
1. `runSimplexRegression`: with one thread, use a plain loop, so exceptions reach the caller's guard. Otherwise use
   `parallel_for_safe` with a static schedule. This also makes the merge regression interruptible.
2. Replace the asserts with `throw_if(na >= L, ...)` (`core/checks.hpp`) *before* the constraint is added, with a
   message that names the solver and the sizes.
3. Wake the progress monitor on `stop()` with a condition variable and `wait_for`. That removes the 0.5 s floor and
   brings ACTION's Ctrl-C latency to the cancellation poll's (at most 200 ms).

**Tests:** an exception thrown inside the regression loop surfaces in Python, at 1 and 4 threads (subprocess); a small
`run_action` takes well under 0.5 s.

## P5.3 Input validation and NaN safety (T0 on valid input; fixes degenerate cases)

**Evidence (Verified):**
- `action_post.cpp:19-21`: `backbone = arma::cor(trans(H_stacked))`. An archetype with a constant H row
  gives a NaN row and column. The clamp `val < 0 ? 0 : val` keeps NaN, so `s = sum(backbone, 1)` is
  NaN for **every** row. Then `denom > 0` is false and every transitivity is 0, so no z-score is below
  `spec_th`. **Specificity pruning silently switches off for the whole run.**
- `action_post.cpp:110-113`: if every archetype is pruned, `mergeArchetypes` gets zero columns.
  `arch_no = round(0/0)` (`:141`) is undefined behavior, and so is `candidates(span(0, arch_no-1))`.
- `action_post.cpp:119-149`: `mergeArchetypes(..., int thread_no)` never uses `thread_no`, and
  `runSimplexRegression(W_r_merged, S_r, false)` runs with default threading. The `n_threads` passed by
  the user is ignored for this step.
- `utils_small_dense.hpp:91-99` `gemv` transpose branch: `y[col] = alpha*sum + beta*y[col]` reads `y`
  when `beta == 0`. BLAS semantics say `y` need not be initialized then, so NaN garbage propagates. P5.6's reused
  buffers would make that reachable.
- Python `run_action.py` does no validation of the k range, finiteness or `min_observations`.
- `mergeArchetypes` normalizes its `H_stacked` argument in place, undocumented. **`run_action` returns that normalized
  matrix** (cell sums are 1), so the side effect is part of the output.

**Change:**
- `collectArchetypes`: run `backbone.replace(arma::datum::nan, 0.0)` right after `cor`. When
  `stddev(transitivity) == 0`, mark no archetype non-specific, which matches today's effective behavior.
- Empty retained set: throw `std::invalid_argument("ACTION: all archetypes were pruned; lower specificity_threshold or min_observations")`.
- `mergeArchetypes` takes `const ExecutionPolicy&` (a legacy `int` shim stays for R) and passes it to
  `runSimplexRegression`, which gains a policy argument.
- **Keep the in-place normalization of `H_stacked`** and document it in the header. An internal copy would change
  `run_action`'s returned `H_stacked` and add a full-size matrix.
- `gemv`: `y[col] = (beta == 0.0) ? alpha*sum : alpha*sum + beta*y[col]`. This is T0 for finite `y`, up to the sign of
  a zero.
- Python validation, matching `decompose_action`:
  - `2 <= k_min <= k_max`, or `k_max == -1`. `k_min < 2` used to be raised to 2 silently and is now a `ValueError`
    (changelog);
  - `np.isfinite(S_r).all()`;
  - `min_observations >= 0`;
  - `specificity_threshold` is finite.

**Tests:**
- C++ `src/libactionet/tests/test_action_post.cpp`: an H with one constant row still prunes the other
  non-specific rows; an all-pruned input throws.
- Python: NaN input raises `ValueError`; `n_threads=1` versus `n_threads=8` is T1 (existing contract).

## P5.4 Zero-copy ACTION I/O (T0), then L1 prenormalization in C++ (T1)

**Evidence (Verified):**
- `run_action.py:95-101` and below:
  - `tools.l1_norm_scale(S_r, axis=1)` makes copy 1, plus a temporary of the same size for `np.abs`;
  - `np.ascontiguousarray(S_r)` may make copy 2;
  - the binding's `numpy_to_arma_mat` makes copy 3;
  - `runACTION` makes `S_r_internal = S_r.t()` (`action_main.cpp:12`), copy 4.
- **A C-order `cells x d` numpy buffer is already the internal column-major `d x cells` layout**, so
  every one of those copies can go. Reductions are stored C-order (P4 kept that).
- `held_dense` materializes float32 or strided input as F-order `cells x d`, which would then need a second copy to
  transpose. F-order float64 is aliased, and needs one.
- Output: `action_main.cpp:35, 41` transpose `H_stacked` and `H_merged`, then the binding copies again
  (`wp_action.cpp:70-74`). An Armadillo `T x cells` column-major buffer **is** a C-order `cells x T` numpy array. At 1M
  cells and T = 464 that is about 3.7 GB per copy.

**Change, part 1 (T0):**
- New internal entry `runACTION_internal(const arma::mat& S_r_dxn, const ACTIONOptions&, const ExecutionPolicy&)`,
  returning a typed struct (matrices, assignments, effective k range). `runACTION(const arma::mat& S_r /*cells x d*/, ...)`
  stays as an R shim, logged in `src/libactionet/TODO.md`.
- The binding builds the policy, and passes the cancellation token through `ExecutionPolicy::cancel` instead of the
  thread-local bridge (P3's per-entry-point rule). `decompACTION` must copy the caller's policy when it caps the thread
  count: today it builds a new one, which would drop the token.
- Add one binding helper for the internal orientation: C-order float64 is aliased, and anything else is materialized
  once *from the transposed view* (swap rows/cols and strides). No input takes more than one copy.
- Return `H_stacked` and `H_merged` through `move_to_numpy_transposed`: C-order `cells x T`, as today, with no copy and
  no transpose.
- `C_stacked` and `C_merged` are F-order in the core. In memory, return them through `move_to_numpy`. On backed persist
  that moves the transpose into the h5py write (P3), and P4 kept its results C-order for that reason. Measure the backed
  write with `return_c_matrices=True` before switching, and keep C-order there if time or peak gets worse.
  `run_actionet` doesn't request C, so it is unaffected.
- Clear the result-struct slots as each one is converted, so peak memory drops progressively.

**Change, part 2 (T1; own commit):**
- Add `prenormalize` to `ACTIONOptions`. One core function reads any `cells x d` view and writes the L1-normalized
  `d x cells` matrix in one parallel pass. Python and R both use it, and it is the only copy of the input.
- **Fixed arithmetic, so results don't depend on the platform or thread count:** sum `|x|` over a cell's components in
  increasing order in a plain loop (no `omp simd reduction`), treat a zero norm as 1, and divide (don't multiply by the
  reciprocal).
- Remove the Python-side normalization and `np.ascontiguousarray` from `run_action.py`, and keep the public
  arguments. `tools.l1_norm_scale` stays as a public function.
- R: `runACTION` passes `prenormalize` instead of calling `normalize.matrix` (X.2). The shim's default is
  `prenormalize = false`, so R is unchanged until it switches.

**Evidence for part 2 (macOS, scratch code, d = 30, median of 7):**

| Cells | numpy | C++, 1 thread | C++, 8 threads |
|---|---|---|---|
| 200k | 4.2 ms | 1.5 ms | 0.4 ms |
| 1M | 21.6 ms | 7.3 ms | 2.3 ms |

- The time saved is negligible next to AA. The gains are one shared implementation and one less copy.
- numpy sums pairwise, so the last bits differ: 57% of row norms on a 20k x 30 input, at most 9e-16 relative. On a
  1500 x 30 run, assignments were identical and H moved by at most 8e-11.

**Gate for part 2:**
- T1 against the pre-change build on `synthetic_small` and `scale_25k`: identical retained archetypes, merge selection
  and assignments, and C/H at the contract tolerance. An old rounding difference of 7e-16 once flipped an archetype
  (`DECISIONS.md` "ACTION numerical decision stability"), so check this rather than assume it.
- If a discrete decision changes, stop and report it: the change is then T3.
- Bitwise identical at 1, 4 and 8 threads.
- Recapture the `run_action` golden and the steps fed from it in this commit.

**Tests:**
- `_core._debug.marshal_stats()`: 0 input copies for C-order f64 with `prenormalize=False`; 1 for float32, F-order and
  strided input, and 1 with `prenormalize=True` for any input (count the core's pass too);
- C-order, F-order and strided input with the same values give identical results;
- zero rows stay zero; the input array is unchanged (`tests/test_const_inputs.py`);
- part 1 is T0 against goldens, ignoring layout flags.

## P5.5 AA buffer hygiene: workspace reuse, same arithmetic (T0 required; gated)

**Evidence (Verified):**
- `aa.cpp:29-80`. Per AA iteration:
  - `H = runSimplexRegression(W, A, true)` allocates a new `k x n` H;
  - `arma::mat R = small_dense::residual_product(A, W, H)` allocates a new `d x n` R;
  - `arma::mat Ht = arma::trans(H)` allocates an `n x k` copy.

  Per archetype i: `w`, `h`, `b`, `w_new` and `delta` are new vectors.
- `action_decomp.cpp:28-29` allocates the stacked buffers with the default (zero) fill, a
  full write pass over about 2 x 3.7 GB at 1M cells. Then `:59-60` copies each `AA_res` into its slice.

**Change (arithmetic order must not change):**
- An `AAWorkspace` holding persistent R, H and per-i vectors, sized once per k. The residual product
  writes into R in place.
- Drop `Ht`. **Copy row i of H into one reusable length-n vector** and pass that to the existing contiguous kernels.
  Don't read H with a stride: the compiler vectorizes a strided sum differently, and strided and contiguous `dot`
  differed in 196 of 200 trials (Clang `-O3`).
- `runSimplexRegression` gains an output-buffer overload (slice B) and updates H in place.
- C is written directly into its stacked columns, which are contiguous.
- **H stays in the workspace (`k x n`) and is copied into the stacked matrix once, after the last iteration.** Its
  stacked slice has a stride of T, so working there would scatter each row read, and neighboring levels would share
  cache lines between threads (reasoned, not measured).
- `arma::mat(n, T, arma::fill::none)` for the stacked buffers. Every element is written by exactly one
  k.

**Gate:**
- bitwise T0 on P0 `run_action` goldens at `n_threads ∈ {1, 4, 8}` (see Validation for how to force T0);
- `test_action_decomp` (each level equals a standalone SPA + AA run, bitwise) and
  `tests/test_action_small_dense_kernels.py` pass;
- `tests/benchmark_action_blas_backends.py` shows no regression.

Record the time and allocation-count deltas, using `MallocStackLogging` / `heaptrack` if available.
Then add the `DECISIONS.md` note (workspace reuse landed, T0 evidence).

## P5.6 Active-set solver workspace (T0 required; gated; after P5.3's `gemv` fix)

**Evidence (Verified):** `simplex_regression.cpp:27-28, 33-34` and `utils_active_set.cpp:22-93, 292-357` allocate
solver scratch on every call. Simplex regression solves one small problem per cell column per AA
iteration, so that is millions of allocations per run.

**Change:**
- An `ActiveSetWorkspace {m, L, buffers...}` that grows monotonically and is owned by the AA workspace,
  one per k job, so no sharing between threads. The parallel path of `runSimplexRegression` needs one per thread.
- Both solvers (`utils_active_set.cpp:16` and `:280`) take `ActiveSetWorkspace&`. The legacy
  signatures allocate a local workspace and forward to the new ones.
- Reset exactly what each call relies on (`x`, `NASet`, `NAMask`), since today's buffers start fresh. Drop the
  dead buffers (`MRedxRed`; `GRed` only ever holds one value).

**Gate:** the same as P5.5, plus a test that solves with a workspace pre-filled with NaN and matches a fresh one bitwise.

## P5.7 `collectArchetypes`: one pass, and no double copy (T0)

**Evidence (Verified):**
- `action_post.cpp:110-113` copies the retained C and H while the full matrices are still alive: up to 4 full-size
  matrices, the peak of the whole run at low thread counts (Baseline). Neither P5.4 nor P5.5 lowers it.
- `action_post.cpp:99-103`: `conv_to<umat>::from(C_stacked > tol)` materializes a `cells x T` 64-bit
  matrix (about 3.7 GB at 1M x 464) just to count supports.
- The landmark loop (`:76-94`) already visits each column.
- `collectArchetypes(arma::mat& C_stacked, arma::mat& H_stacked, ...)` only reads its inputs.

**Change:**
- One parallel loop over archetype columns computes the support count and the landmark intersection
  together. Use the same predicate (`> simplex_coefficient_support_tolerance`) and the same
  `landmark_proximity_tolerance`. Counting order doesn't affect integers, so this is T0.
- **Consuming overload** `collectArchetypes(arma::mat&& C, arma::mat&& H, ...)`, used by `runACTION_internal`: copy the
  retained C, free the full C, then copy the retained H and free the full H. If nothing is pruned, move both. The peak
  falls from 4 matrices to 3, the same as the `cor` step's.
- A `const&` overload for the binding, which takes an `ExecutionPolicy` like the consuming one.
- Keep the `stdout_printf` summaries, behind `verbose` once P6 standardizes logging.

**Test:** P0 golden is T0; both overloads agree bitwise; peak RSS is recorded.

## P5.8 Python API hygiene (T0, metadata additions; after P5.0)

**Evidence (Verified):** `run_action.py` writes `C_stacked`/`C_merged` only when
`return_c_matrices=True`, and never removes stale keys from an earlier run. `uns` gets no record of the
parameters.

**Change:**
- With `return_c_matrices=False`, remove `obsm["C_stacked"]` and `obsm["C_merged"]` if present.
  - In memory: `pop`.
  - Backed: pass a deletion through the persist layer if it supports one. If not, document the
    limitation and track it in P9.5 (replace-not-merge semantics). A plain `pop` doesn't last there: the rewrite keeps
    the key on disk, and the refresh loads it back.
- Add `uns["action_params"]`. The name is fixed, like `H_stacked` and the other outputs, whatever `reduction_key` is:
  - `k_min`, `k_max`, `k_max_effective`;
  - `max_iter`, `tolerance`, `specificity_threshold`, `min_observations`;
  - `prenormalize`, `reduction_key`;
  - `n_stacked`, `n_merged`.

  Migrate an old reduction record first (P5.0).
- Docstrings:
  - `tolerance=1e-100` effectively disables early stopping;
  - give the real low-level defaults;
  - `assigned_archetype` labels are 0-based;
  - describe the `k_max` clamping (P5.1).

**Test:** a second run with `return_c_matrices=False` leaves no `C_*` keys (in memory), `uns` has the params, and the
reduction's `sigma` is still there.

## P5.9 AA job seam for later accelerator batching (T0)

**Change:** route the per-k body through
`AAJob { const arma::mat& S_r_dxn; arma::uvec init_cols; int max_it; double tol; double* C_out; arma::uword ldc; double* H_out; arma::uword ldh; }`
and `run_aa_job(const AAJob&, AAWorkspace&, const ExecutionPolicy&)`.
- No behavior change. `H_out` is written once, at the end of the job (P5.5).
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
| P5.B2 | AA without a stored residual: compute `R h = A h − W (H h)` on the fly | About 240 MB per thread (d=30, 1M cells), about 7 GB at 29 or more threads (one job per k level) | T2 | Changes arithmetic |
| P5.B3 | Inner threads for the tail (the last k jobs when fewer jobs than threads remain) | Shorter tail at high thread counts | T1 | **Changes "BLAS policy for ACTION"**, so needs explicit approval |
| P5.B4 | Gram-based merge regression | Less merge time | T1 | |
| P5.B5 | Chunked `cor` | About 3.7 GB transient at 1M x 464 | T2 | Centered Gram in row blocks. The transient is Armadillo's centered copy of H; its `cor(trans(H))` overload doesn't materialize the transpose |

**P5.B3 evidence (Linux, 2026-12-03; `linux_mkl/P1_LINUX_RESULTS.md`):**
- `decompACTION` parallelizes only across k levels (`action_decomp.cpp:48`). It caps the thread count
  at the number of levels (`:24`, `get_num_threads(k_tot, thread_no)`).
- With k = 2..30 (29 levels) and 48 threads, 19 threads are idle for the whole run, not just the tail.
- On `scale_200k`, P1's `run_action` time ratio against P0 is 0.69 at 4 threads but 0.99 at 48.
- So P5.B3 should also cover `thread_no > k_tot` from the start, for example by giving each level
  `thread_no / k_tot` inner threads. Measure it at 48 threads on `scale_200k`.

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/test_action_contract.py tests/test_action_small_dense_kernels.py tests/test_spa_early_break.py \
  tests/test_decomp_action_ranges.py tests/test_parallel_safety.py tests/test_marshalling.py -q
ACTIONET_GOLDEN_TIER=T0 pytest tests/core_cleanup -q -k "run_action"   # macOS, the capture platform
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/benchmark_action_blas_backends.py
python tests/core_cleanup/perf_baseline.py --steps run_action --datasets scale_25k,scale_200k --threads 1,4,8,16
```

- **A plain `pytest tests/core_cleanup` does not enforce T0.** It runs in portable mode, where `run_action` is `soft:T1`
  (P3 Results). Force T0 as above, or use `capture_goldens.py --classify`.
- On Linux, forced T0 fails against the macOS goldens for reasons unrelated to P5. Compare captures of the pre- and
  post-change builds on the same machine with `--classify`.
- `run_action` was T1 across platforms on every Linux build checked so far. Promote it from `soft:T1` to `T1` in
  `tolerances.yaml` if the P5 Linux check agrees.

## Acceptance

- `k_max > d` is clamped with a warning, and exhausted input no longer raises.
- Batch correction and smoothing work after `run_action`, including on files with the old params key.
- A constant H row no longer disables pruning.
- An all-pruned run raises `ValueError`.
- `n_threads` is honored in merge, and an exception in the regression loop never terminates the process.
- Zero-copy I/O confirmed by `marshal_stats`.
- Peak RSS and wall-time deltas recorded on `scale_200k`, with the 1M-cell extrapolation in `RESULTS.md`.
  - Target: at least 30% peak reduction at 4, 8 and 16 threads, from P5.4, P5.5 and P5.7 together (at 16 threads, at
    most about 3050 MB).
  - Estimates from buffer sizes: about 2.2 GB up to 8 threads, where pruning sets the peak, and 2.9 GB at 16, where
    decomposition does. So 16 threads is tight, and 1 thread gains slightly less than 30%.
- P5.0-P5.9 are T0 on goldens at 1, 4 and 8 threads, except the approved clamp for `k_max > d` (T3) and the L1
  prenormalization (T1).

## Docs and `DECISIONS.md`

- "BLAS policy for ACTION", Deferred list: record workspace reuse as landed (P5.5/P5.6) with its
  evidence.
- "ACTION numerical decision stability": add the `k_max` clamp (T3), the NaN-safe backbone, and the fixed summation
  order of the L1 prenormalization.
- New entry, "Parameter records in `uns`": `action_params` for `run_action`, `<key>_reduction_params` for reductions and
  corrections, with the fallback and the migration. Update the three existing mentions of the old key.
- `docs/api/action.md`: `k_max_effective`, the new `uns["action_params"]`, the removal of stale C keys.
- Changelog: the renamed key, the clamp, and `ValueError` for `k_min < 2`.
- R follow-ups: `X_decisions_docs_r_coordination.md` X.2, then `src/libactionet/TODO.md` with the code.

## Risks

- **Lost `sigma` on old files** if the P5.0 migration is missed. The tests cover it in memory and backed.
- **R and Python files.** Until R adopts the new key, R can't find `sigma` in files that Python writes. Python reads R's.
- Zero-copy aliasing requires the const-correct `runACTION_internal` (P3.7). Never alias into a
  mutating path.
- In-place SR output and workspace reuse must keep the exact operation order, or T0 fails. Land P5.5 and
  P5.6 as separate commits so a failure can be bisected.

---

## Results (2026-12-25)

Branch `core-cleanup/p5-action` in both repos, from parent `2fff250` and libactionet `6361427`. P5.0-P5.9 are
implemented. P5.B is not started: each item needs its own evidence and approval. The numbers in this section are from
macOS (M-series, 14 cores, Accelerate); Linux is in "Linux check" below.

| Item | Tier | Evidence |
|---|---|---|
| P5.0 Parameter slot | T0 | Reduce, ACTION, correct and smooth work in memory and backed, also on files with only the old key, before and after `run_action` |
| P5.1 SPA once, `k_max` clamp | T0; T3 above the number of components | Picks equal the SPA prefixes at 1, 4 and 8 threads; `k_max = d + 20` equals `k_max = d` bitwise |
| P5.2 Exceptions, capacity, monitor | T0 | Solver failures reach Python at 1 and 4 threads, from the regression and from the k-loop |
| P5.3 Validation, NaN safety | T0 on valid input | The constant-row case keeps the outlier on the old build and prunes it now |
| P5.4 Zero-copy I/O | T0 | `marshal_stats`: 0 copies for C-order float64, 1 for other layouts |
| P5.4 L1 normalization in C++ | T1 | Same archetypes and assignments on `synthetic_small`, 25k and 200k cells; C and H within 3.2e-11; same bits at 1, 4 and 8 threads |
| P5.5, P5.6, P5.9 Workspaces, job seam | T0 | Goldens at 1, 4 and 8 threads; bitwise equal on 25k cells; NaN-filled workspaces change nothing |
| P5.7 One pruning pass | T0 | As above |
| P5.8 Parameter record, stale C | T0 | `tests/test_action_contract.py` |

Suites: 1090 passed, 1 skipped; ctest 12/12; native-engine backed suite 383 passed, 9 xfailed (known layer gap).
Goldens for `run_action`, `diffusion` and `imputation` were re-captured (T1, at most 5e-13); the graph, layout,
colors and centrality did not change. R's entry points (`runACTION`, `mergeArchetypes`, `runAA`) give 384 bitwise
identical outputs on the old and new core, and R's wrappers pass a syntax check. R itself was not rebuilt.

**Time and peak memory**, `run_action`, 200k cells, k = 2..30, C returned, one run each:

| Threads | Wall s | Peak dRSS MB | Peak, allocator cache off |
|---|---|---|---|
| 1 | | | 2975 -> 2174 (-27%) |
| 4 | 341.0 -> 302.0 (-11%) | 3828 -> 2602 (-32%) | 3009 -> 2188 (-27%) |
| 8 | 224.8 -> 200.5 (-11%) | 3778 -> 2963 (-22%) | 3053 -> 2207 (-28%) |
| 14 | 219.0 -> 194.9 (-11%) | 4241 -> 3122 (-26%) | 3593 -> 2541 (-29%) |

- macOS's allocator keeps freed large blocks resident, so the AA buffers (about 100 MB per thread) still count during
  pruning. The last column repeats the runs with `MallocLargeCache=0` and `max_iter=2`.
- **The 30% target is met only at 4 threads here.** It was set against the Linux baseline, where the old build peaks
  higher (3.4-4.4 GB at 4-16 threads) and glibc returns blocks this large at once.
- 1M cells, from buffer sizes: pruning needs 3 stacked matrices, about 10.6 GiB, and decomposition 2 plus about
  0.5 GiB per thread, about 11 GiB at 8 threads and 14-15 GiB at 16.
- 25k cells, 8 threads: 22.9 -> 18.3 s (median of 3), 570 -> 367 MB.
- Ctrl-C stops ACTION 0.10 s after the signal (was 0.20 s). A call on 60 cells takes 1 ms (was 0.51 s).

**Findings and deviations**

- **Active-set overflow is reachable.** Entries of about 100 or more fill the active set, and the old build then wrote
  past its buffers. Normalized input is safe, and so was a raw 25k-cell reduction (entries up to 34). It now raises
  `ValueError` with advice to rescale.
- **Misaligned numpy arrays were read as 0 x 0 matrices** by every dense binding since P3. pybind11 does not ask numpy
  for alignment. Fixed in `wp_utils.cpp`, with tests for dense and sparse input.
- `runACTION_internal` takes a `DenseView` (cells x d, any layout) instead of a d x cells `arma::mat`. One entry point
  then covers aliasing, the single copy and the normalization.
- C is returned F-order for backed data too: writing it takes 0.66-0.70 s against 0.70-0.75 s, with the same peak.
- Big-endian and misaligned input takes two copies with `prenormalize=True`, because a view cannot describe it.
- `cRed` was as dead as the buffers the plan lists, and went with them.
- Allocation counts were not recorded.

**Open**

- Backed objects keep stale `C_stacked` / `C_merged` after a run without them (P9.5).
- R: adopt the new parameter slot (`src/libactionet/TODO.md`).
- P5.B1-P5.B5.

### Linux check (2026-12-26)

Machine as in the Baseline: Xeon 8581C, 24 cores / 48 threads. P5 at `cfce581` / `ce89085`; pre-P5 at `2fff250` /
`6361427`, which is also the P4 audit tip that had not run on Linux. Raw results and scripts:
`/data/actionet_p5_linux_check/results/`.

- **Builds:** GCC 13 with OpenBLAS, GCC 13 with MKL and Intel OpenMP, conda-forge GCC 15, and pre-P5. No warnings.
- **Tests:** 1070 passed, 1 skipped in each of the three P5 builds. The `native` engine has the 9 known xfails, and the
  `python` engine the 3 known D13 failures. Pre-P5: 1008 passed. ctest 12/12 on GCC 13 and conda-forge (11/11 without
  HDF5).
- **Parity with pre-P5, same machine:** given the same normalized input, `run_action` is **bitwise identical** on 25k and
  200k cells. With each build's own normalization it is T1 (C and H within 2.4e-11, same assignments). All other golden
  steps are T0, except `build_network` at more than one thread.
- **Parity with the macOS goldens:** `run_action` is T1 on all three toolchains at 1, 4 and 16 threads, so it is now a
  hard T1 in `tolerances.yaml`.
- **BLAS backends** (`benchmark_action_blas_backends.py`, 6000 cells): OpenBLAS and MKL agree at the contract tolerance,
  and take 46.9 / 43.6 s at 1 thread and 3.1 / 3.2 s at 48.
- **R:** `actionet-r` `bfaf1e8` rebuilt against the P5 and the pre-P5 core (R 4.6.1, MKL), no warnings. testthat passes
  (24 tests, 94 expectations). All 16 smoke outputs are identical. `k_max` above the number of components, an all-pruned
  run and very large entries now behave as documented, and the session survives.

Against the Baseline table, `run_action`, 200k cells, one run each (25k: median of 3):

| Dataset | Threads | Wall s | Peak dRSS MB (parent) |
|---|---|---|---|
| `scale_200k` | 4 | 758.9 -> 680.9 (-10%) | 3369 -> 2403 (-29%) |
| `scale_200k` | 8 | 386.6 -> 353.9 (-8%) | 3651 -> 2427 (-34%) |
| `scale_200k` | 16 | 206.6 -> 183.1 (-11%) | 4356 -> 2846 (-35%) |
| `scale_200k` | 48 | 190.8 -> 159.2 (-17%) | 5610 -> 3762 (-33%) |
| `scale_25k` | 8 | 40.9 -> 35.5 (-13%) | 392 -> 342 (-13%) |
| `scale_25k` | 48 | 20.0 -> 17.1 (-15%) | 704 -> 466 (-34%) |

- The 30% target is met at 8 and 16 threads, and missed by one point at 4. The 200k case was not rerun at 1 thread.
- Drift: pre-P5 took 214.1 s at 16 threads on the day, against 206.6 s in the Baseline.

**Finding outside P5:** on a machine with many cores, corrections of tiny data are about 100 times slower than they need to
be. Four tests in `test_batch_correction_parity.py` take 65 s with 48 threads, 0.3 s with 8, and 0.6 s with 48 OpenMP
threads and one OpenBLAS thread. Pre-P5 does the same. OpenBLAS's own thread pool competes with OpenMP. Tracked in P7.1.

---

## P5.B results (2026-12-26)

Linux, same machine and inputs as the Linux check. Everything below except B4 is on `core-cleanup/p5b-action`. The user
approved B2, B3, B5 and the stopping rule on 2026-12-26, after the measurements, and asked for B6.

| Item | Outcome | Tier measured |
|---|---|---|
| B1 C update | **Done, by another method.** Lazy gradient plus certified candidate scans. The warm start fails the gate | T1 |
| B2 No stored residual | **Done.** Uses `R H'` and `H H'`, formed once per iteration, with R one cell at a time | T1 with the stopping rule |
| B3 Inner threads | **Done.** Idle threads take blocks of the running levels; no nested teams | T0 against B2 |
| B4 Gram-based merge regression | **Rejected.** Not T1 (3.3e-8; the two solvers regularize differently), and the step takes 0.02 s of 17 s | - |
| B5 Chunked `cor` | **Done** | T1 |
| Stopping rule (new, D18) | **Done**; B2 needs it | T1 |
| B6 Sparse C (new, D19) | **Done.** C is sparse from the decomposition to the output; dense only if returned | C is T0, the rest T1 |

`run_action`, 200k cells, k = 2..30, C returned. Wall s / peak dRSS MB:

| Build | 8 threads | 16 threads | 48 threads |
|---|---|---|---|
| Baseline (before P5) | 387 / 3651 | 207 / 4356 | 191 / 5610 |
| P5 | 354 / 2427 | 183 / 2846 | 159 / 3762 |
| + B1 | 182 / 2469 | 99 / 2932 | 75 / 3921 |
| + B2 | 134 / 2551 | 76 / 2713 | 55 / 2715 |
| + B3 | 131 / 2529 | 67 / 2714 | 36 / 2728 |
| + B5 | 136 / 2220 | 69 / 2291 | 39 / 2525 |
| + B6 (final) | 134 / 1490 | 69 / 1664 | 36 / 1829 |

- Final against the Baseline: 2.9x, 3.0x and 5.3x faster, with 59%, 62% and 67% less peak memory. At 4 threads: 759 ->
  258 s and 3369 -> 1449 MB. `return_c_matrices=False`, as in `run_actionet`, has the same peak.
- 1M cells, scaled linearly: about 7.5 GB at 8 threads and 9 GB at 48.
- One run each; B3, B5 and B6 at 16 and 48 threads are medians of 3. B2 and B3 were timed before B1's candidate lists were
  shortened, which costs 2-3% once everything else is fast. That explains B5's times: its own step is faster (0.9 against
  1.1 s).
- 25k cells at 48 threads: 17.1 s (P5), 8.1 s (B1), 4.4 s (B1-B3). At 4 threads, 200k cells: 681 s (P5), 258 s (final).

**Where the time went (P5, one level, one thread).** Two thirds in the C update, 17-21% in the H update. A C update made
15-20 passes over all cells. With B1 it makes about 3.

**Why not a warm start.** It needs 1.5-2 passes, but on 25k cells it changed the archetype of 2-6 cells per level and the
support of C. The solver accepts any point within 1e-5 of optimal, so the result depends on where it starts.

**The stopping rule.** B2 first looked like a T2 change: one archetype of 403 moved by 4e-8. The arithmetic was not the
cause: extended precision agrees with every variant. Level k = 2 stopped at iteration 46 instead of 50, because two
residual norms were equal in the last bit. `tolerance=1e-100` is documented as "never stop early".

**Sparse C.** An archetype mixes about 12 cells. At 200k cells the retained C took 523 MB dense, and takes 0.05 MB as rows
and values. `H C` and `S_r C` in the merge are now short sums instead of BLAS products.

**Checks**, on the final code (libactionet `80fdc23`):
- 25k cells at 1, 3 and 16 threads and 200k at 48: same assignments, C and H within 1.1e-12, on OpenBLAS and MKL (25k also
  on conda-forge).
- 1073 tests pass on OpenBLAS, MKL and conda-forge; ctest 12/12, also with Clang and LLVM OpenMP.
- R: rebuilt, testthat 94/94, `runACTION` within T1. Networks keep their edges; 14 of 114,532 weights differ in the last
  float32 digit, and layouts amplify that.
- Ctrl-C stops ACTION within 0.2 s, also while threads share a level.
- `benchmark_action_blas_backends.py` at 48 threads: 3.1 -> 1.2 s (OpenBLAS), 3.2 -> 1.2 s (MKL).

**Found by CI after the first push (2026-12-26).** Both C++ jobs failed at `0f489c4`: "shared blocks are cancelled on 8
threads" took 210 s. `share_blocks` used an OpenMP `taskloop`, which libgomp runs on one thread once more than 64 tasks per
thread are queued. Large inputs were then not shared, and Ctrl-C could wait for the call to end. The local checks missed it:
after B3, the C++ tests ran with GCC 13 and Clang, but not with CI's conda-forge GCC 15. The task loop is replaced by an
explicit list of shared blocks.
- Results are bitwise those of the first version (goldens, 25k and 200k cells, and 1M synthetic cells).
- ctest 12/12 with CI's toolchain, on 4 and 48 CPUs; 60 repeats of the parallel tests; ThreadSanitizer is clean.
- 200k cells, one run each: 138 / 70 / 38 s at 8 / 16 / 48 threads (134 / 69 / 36 s before).
- 1M cells: peak 6.3 GB at 8 threads and 8.4 GB at 48 (10 iterations, C not returned).

**Open:** the peak is now set by H: the stacked matrix plus the levels' own copies. Keeping H per level until after
pruning would save part of that.

### macOS check (2026-12-26)

M4 Pro (14 cores), Accelerate, libomp, at `c852166` / `9a0d9f6`. Scripts and logs: `data/_p5b_macos/` (local).

- **Tests:** 1093 passed, 1 skipped; native-engine backed suite 374 passed, 9 xfailed (known layer gap); ctest 12/12.
- **Parity with the pre-P5 build:** same assignments on 25k and 200k cells, C and H within 3.2e-11, at 4, 8 and 14 threads.
- **Goldens re-captured:** `run_action` (T1, C and H within 1.8e-12), and `diffusion` and `imputation`, which are fed from it
  (T1, within 4e-14). `build_network`, `centrality`, `layout` and `colors` did not change. `run_action` gives the same bits at
  1, 4 and 8 threads, and a second capture is identical. The golden step passes on Linux too (CI at `ba0b363`).

`run_action`, 200k cells, k = 2..30, C returned. Wall s / peak dRSS MB; the last row is the median of 3 runs, the others are
one run each, from the P5 table above:

| Build | 4 threads | 8 threads | 14 threads |
|---|---|---|---|
| Before P5 | 341 / 3828 | 225 / 3778 | 219 / 4241 |
| P5 | 302 / 2602 | 201 / 2963 | 195 / 3122 |
| P5.B (final) | 137 / 1548 | 82 / 1709 | 63 / 1892 |

- 2.5x, 2.8x and 3.5x faster than before P5, with 55-60% less peak memory. The pre-P5 build took 226 s at 8 threads on the
  day, so drift is under 1%.
- With the allocator cache off (`MallocLargeCache=0`, `max_iter=2`), the peak is 1201 / 1246 / 1252 / 1313 MB at 1 / 4 / 8 / 14
  threads, against 2975 / 3009 / 3053 / 3593 before P5 (-59% to -63%).
- 25k cells at 8 threads: 22.9 s before P5, 18.3 s with P5, 8.0 s now (median of 3); peak 570, 367 and 241 MB.

**Finding (tests only):** the Ctrl-C tests never end when SIGINT is ignored at launch, as for a script started with `nohup ... &`.
Python then installs no handler, so `_thread.interrupt_main()` does nothing, and the call runs its 100,000 iterations. Fixed in
the audit below.

### Audit (2026-12-26)

Branch `core-cleanup/p5-audit` in both repos, from `ba0b363` / `9a0d9f6`; checked at `6834bc3` / `a876abc` on macOS. T0 for valid
input.

| Finding | Change |
|---|---|
| `decompose_action`, `run_archetypal_analysis`, `collect_archetypes`, `merge_archetypes` and `run_spa` accepted NaN silently | `ValueError` that names the argument. `run_simplex_regression` stays unchecked: a bad column affects only itself |
| `max_iter < 1` gave all-zero matrices or advice about pruning; a NaN `tolerance` was accepted | `ValueError`, in the core too, so also for `_core` and R |
| Ctrl-C tests could hang | They install Python's SIGINT handler (`sigint_handler` in `tests/conftest.py`) |
| The `specificity_threshold`, `tolerance` and `compute_XtX` docs were wrong or outdated | Corrected, also in the C++ headers |
| `collect_archetypes` had no thread setting and ignored Ctrl-C | `n_threads`, `interruptible`, and the token reaches the correlations |
| The H update repeated the loop of `runSimplexRegression` | One loop, in blocks (`for_each_block` in `core/parallel.hpp`) |
| Unused code | `residual_product` and `ProgressMonitor::get_count` removed |

- **Tests:** 1103 passed, 1 skipped; native-engine backed suite 374 passed, 9 xfailed; ctest 12/12. `run_action` goldens are T0 at
  1, 4 and 8 threads.
- **Parity:** bitwise equal to the previous build on 25k cells (1, 8 and 14 threads) and 200k cells (8 and 14 threads), and for 24
  regressions and 5 AA runs of other shapes.
- **Time**, 200k cells, 5 pairs with the previous build in both orders: ratio 1.02 at 8 threads (slower in every pair) and 1.00 at
  14. Both builds were up to 18% slower than in the table above, because of other load on the machine. Peak memory is unchanged.
- `runAA` called on its own is up to 2x faster on 300 to 3000 cells, since small inputs now use every thread. At 48 cells it takes
  1.7 ms instead of 0.9 ms.

- **Linux (CI at `d417a8f`):** the C++ tests and the golden step pass in every job. The test suite passes except for the 3 known
  D13 failures in the two `python`-engine jobs.
- Merged into `dev-core-cleanup` in both repos (libactionet `961d8d2`).

`actionet-r` was rebuilt against the audited core on macOS (2026-12-26) and Linux (2026-12-27): no warnings, testthat 94/94.

## Rank tolerance (2026-12-28, macOS)

The P6 Linux check found that `test_decomp_action_rank_exhaustion_is_clamped[8]` fails in `-march=native` builds on x86-64: with fused
multiply-adds, SPA's residual on that input is rounding noise instead of 0. An x86-64 build with FMA under Rosetta reproduces it.

- **Cause, in every build:** `runSPA` stops only at a residual of exactly 0, which rounding rarely leaves. On 136 generic low-rank inputs, the
  default build never found the rank.
- **Fix:** `decomposeLevels` counts the picks whose squared residual exceeds `1e-12` of the first one's (`spa_relative_rank_tolerance`). `runSPA` and
  the merge are unchanged. Approved by the user.
- **Margins:** noise past the rank is at most 1.6e-15, the smallest real residual 3.6e-9 on those inputs and 2.3e-3 on 25k cells (k = 30, 50). The rule
  finds the rank of all 136, with and without FMA.
- **Tier:** T3 for low-rank reductions with `k_max` above the rank; T0 otherwise (all golden steps, and `run_action` on 25k cells).
- **Tests:** generic low-rank input in `test_action_decomp.cpp` and `test_action_contract.py`. Suites: 1304 passed, 1 skipped; native backed 374 passed,
  9 xfailed; ctest 17/17.

**Open:** a real `-march=native` build on Linux, and `actionet-r`.
