# P1 - Critical hotfixes

**Status (2026-12-28):** complete, checked on Linux, in `dev`. The provisional threshold of P1.12 was replaced in P7.8 (D21).
Results: [RESULTS.md](RESULTS.md) ("P1").

**Repos:** both (submodule `src/libactionet` and the parent).
**Depends on:** P0.1 goldens, so each fix's tier can be verified.
**Unblocks:** P3 and P9. Most items are independent of each other and can be split into one PR per item.
**Suggested topic branch:** `core-cleanup/p1-hotfixes`, in both repos.

## Goal

Fix confirmed crashes, hangs, silent wrong results, and out-of-memory failures that need no new
infrastructure. Each item is small, local, and nearly always T0. Land these before the larger
refactors so that users get the fixes regardless of what happens in later phases.

## File ownership

Each delegation slice owns these files, so slices can run in parallel without conflicts:

| Slice | Files |
|---|---|
| A (ACTION ints + schedule) | `src/libactionet/src/utils_internal/utils_active_set.cpp`, `src/libactionet/include/utils_internal/utils_small_dense.hpp`, `src/libactionet/include/utils_internal/utils_action_numeric_policy.hpp`, `src/libactionet/src/action/action_decomp.cpp`, `src/libactionet/include/action/action_decomp.hpp` |
| B (IRLB ints) | `src/libactionet/src/decomposition/svd_irbla.cpp` |
| C (binding readers + decomp offsets) | `src/actionet/bindings/wp_utils.h`, `wp_io.cpp`, `wp_visualization.cpp`, `wp_tools.cpp`, `wp_network.cpp`, `wp_action.cpp` |
| D (centrality) | `src/libactionet/src/network/network_measures.cpp`, `src/actionet/network/centrality.py`, `src/actionet/action/archetypes.py` (centrality only) |
| E (backed chunking) | `src/libactionet/src/io/backed_h5ad/backed_sparse_matrix_operator.cpp` (constructor only), `src/libactionet/src/annotation/specificity.cpp` (walker only) |
| F (diagonal fill) | `src/libactionet/src/tools/matrix_transform.cpp`, `src/libactionet/src/network/label_propagation.cpp` |
| G (pipeline persist) | `src/actionet/pipeline.py` |
| H (batch frac, T3) | `src/actionet/tools/batch_correction.py`, `context/DECISIONS.md` (batch section), `docs/api/batch_correction.md` |
| I (test health, added after P0) | `tests/backed/test_backed_parity.py` (one test double), `tests/benchmark_support.py` (data-dir resolution) |

Slices A and C both touch `decompACTION`'s result: A owns the C++ struct, C owns the binding. Land A's
struct change first, or coordinate the order.

---

## P1.1 ACTION active-set iteration cap overflows `int` (T0)

**Evidence (Verified):**
- `src/libactionet/src/utils_internal/utils_active_set.cpp:17-19` and `:273-275` declare
  `int m = M.n_rows; int p = M.n_cols; int L = std::min(m, p) + 1;`.
- Line 97: `while (iter <= 100 * p)`.
- In the C update, `p = n_cells`. For 21,474,837 < n < 42,949,673, `100 * p` overflows to a negative
  value. That is undefined behaviour; in practice it wraps, the loop never runs, and the solution stays
  at its initial value `x[0] = 1`. Every archetype's C column then silently becomes cell 0.
- The second solver has the same loop at line 352; fix it the same way.

**Change:**
- Add `ACTIVE_SET_MAX_ITER_FACTOR = 100` to `utils_action_numeric_policy.hpp`, to keep CPU/GPU policy
  in one header.
- Compute the cap as `const long long max_iter = static_cast<long long>(ACTIVE_SET_MAX_ITER_FACTOR) * p;`
  and make `iter` a `long long`.
- Also promote `m`, `p` and `L` to `arma::uword` or `std::ptrdiff_t` wherever they feed pointer
  arithmetic (P1.2). They can stay `int` where they are passed straight to BLAS, since each dimension
  individually fits in an `int`.

**Test:** a unit test that cannot allocate 21M columns can instead factor the cap computation into a
`constexpr`/inline helper and test the helper with `p = 30'000'000`. Add a comment that references
this item.

## P1.2 Inline small-dense kernel offsets overflow `int` (T0)

**Evidence (Verified):**
- `src/libactionet/include/utils_internal/utils_small_dense.hpp:87`
  `const double* matrix_col = matrix + col * leading_dimension;`, `:99`, and `:135-136` multiply two
  `int`s.
- In `utils_active_set.cpp:165-169`, `pr_M + indexMin * m` multiplies two `int`s. The second solver
  (from `:273`) uses differently named variables, so audit it with the regex below.
- Once `n_cells * m >= 2^31` (n >= 42.95M at m=50), the pointer arithmetic overflows and reads out of
  bounds.

**Change:**
- Cast to `std::ptrdiff_t` before multiplying:
  `matrix + static_cast<std::ptrdiff_t>(col) * leading_dimension`.
- Audit every `ptr + a * b` expression in both files with
  `rg -n '\+ *[a-zA-Z_]+ *\* *[a-zA-Z_]+' utils_small_dense.hpp utils_active_set.cpp`.

**Test:** the existing `tests/test_action_small_dense_kernels.py` stays T0. Add a C++ static test that
calls the helper offset function with large values.

## P1.3 IRLB buffer sizes and offsets overflow `int` (T0)

**Evidence (Verified):**
- `src/libactionet/src/decomposition/svd_irbla.cpp:140-149`: `int work = dim + 7;`, then
  `std::vector<double> U_buf(m * work)`, `V_buf(n * work)`, and so on.
- `m * work` overflows above about 37.7M rows at dim=50.
- Reported: offsets like `W + j * m` at `:208, 219, 245, 254`, and `memmove(... n*k*sizeof(double))`
  at `:306-328`.

**Change:**
- Compute every buffer size and pointer offset in `size_t` / `std::ptrdiff_t`.
- Keep the BLAS `int` arguments. `check_svd_axis_dimensions` (`utils_decomp.cpp:178-191`) already
  guarantees each axis is at most `INT_MAX`.
- Add an explicit guard that throws a clear error if `size_t(m) * work` exceeds addressable memory.

**Test:** the existing IRLB parity tests (`tests/test_irlb_svd_parity.py`) stay T0.

## P1.4 Centrality hangs forever, uninterruptibly, on missing labels (T0 for valid input)

**Evidence (Verified):**
- `src/actionet/network/centrality.py:66` passes `pd.Categorical(raw_labels).codes.astype(np.int32)`.
  A NaN label gets code `-1`.
- `src/actionet/bindings/wp_network.cpp:104-112` copies the codes into an `arma::uvec` with no sign
  check, so `-1` becomes `2^64-1`.
- `src/libactionet/src/network/network_measures.cpp:88-100`:
  `for (arma::uword i = 0; i <= max_assign; i++)` therefore never terminates. The GIL is released and
  nothing checks for signals, so only SIGKILL stops it.
- There is no length check either; a short label array reads out of bounds at `mask[it.row()]`.
- The duplicate API `src/actionet/action/archetypes.py:353-383` (`compute_archetype_centrality`) has
  the same problem, writes `adata.obs` without `persist_updates`, and mutates the input even when the
  caller expected otherwise.

**Change:**
- *Binding:*
  - Replace the manual loop with `int_array_to_uvec`, which rejects negative values (after P1.6
    makes it stride-safe).
  - Check that the length equals `G.n_rows`.
- *Python* (`centrality.py`):
  - Cells with a missing label get centrality 0 and are excluded from every induced subgraph, with a
    `UserWarning` giving the count.
  - Implement this by remapping `-1` codes to a sentinel label `n_labels`. Compute, then zero the
    sentinel cells. Alternatively, pass a boolean mask to the binding.
  - Keep `assigned_archetype` behavior identical, since it never has NaN values.
- *C++ guard* in `computeArchetypeCentrality`:
  - throw if `sample_assignments.n_elem != G.n_rows`;
  - throw if `max_assign >= G.n_rows`, which catches garbage labels and also bounds the loop.
- *`archetypes.py`*: route `compute_archetype_centrality` through `network.centrality` with
  `labels=assignments`, or delete it if nothing uses it (check `__init__` exports and docs). Make sure it
  persists through `persist_updates`.

**Tests (new, `tests/test_centrality.py`):**
- labels with NaN complete and give 0 for the NaN cells, with a warning;
- a wrong label length raises;
- `assigned_archetype` centrality equals the P0 golden (T0).

## P1.5 `decomp_action` slices per-k results with unclamped offsets (T0 for valid ranges)

**Evidence (Verified):**
- `src/libactionet/src/action/action_decomp.cpp:9-13` clamps the range:
  - `k_max == -1` becomes `S_r.n_cols`;
  - `k_min = max(k_min, 2)`;
  - `k_max = min(k_max, n_cols)`.
- `src/actionet/bindings/wp_action.cpp:58-67` recomputes `off = (k - k_min) * (k_min + k - 1) / 2`
  from the raw arguments. When `k_min < 2`, `k_max > n_cols`, or `k_max = -1`, the slices are wrong or
  Armadillo throws.

**Change:**
- Add `int k_min, k_max; std::vector<size_t> col_offset;` to `ResACTION`
  (`include/action/action_decomp.hpp`), populated by `decompACTION`.
- The binding iterates `trace.k_min .. trace.k_max` with `trace.col_offset[k]`.
- Python (`archetypes.py:87`, `decomp_action` wrapper): validate `2 <= k_min <= k_max`, and note the
  clamping in the docstring.
- Check that the R wrapper (`actionet-r/src/wr_action.cpp`) still compiles; it only reads the existing
  fields.

**Tests:**
- `decomp_action(k_min=1, k_max=n+5)` returns k = 2..n with correct per-k shapes;
- the per-k slices equal the corresponding stacked blocks (T0).

## P1.6 Raw-pointer readers ignore numpy strides (T0)

**Evidence (Verified unless noted):**
- These functions take `py::array_t<T, py::array::forcecast>` without `c_style`, then index `buf.ptr`
  linearly. A non-contiguous view (`x[::2]`, `df.values[:, 0]`, negative strides) passes through
  pybind11 unchanged, and is read wrong or causes a segfault:
  - `src/actionet/bindings/wp_io.cpp:32-46` (`optional_row_scale`);
  - `src/actionet/bindings/wp_visualization.cpp:15-34` (`optional_float_vector`);
  - `src/actionet/bindings/wp_tools.cpp:83-95` (`status` reader);
  - `src/actionet/bindings/wp_utils.h:146-157` (`parse_sigma`);
  - `src/actionet/bindings/wp_utils.h:78-100` (`int_array_to_uvec`), whose callers pass
    `forcecast`-only arrays.
- `wp_network.cpp:104-112` is fixed by P1.4.

**Change:**
- Prefer stride-aware access over adding copies: `auto r = arr.template unchecked<1>(); r(i)` in
  `int_array_to_uvec`, `optional_row_scale`, `optional_float_vector` and the status reader.
- For `parse_sigma`, which accepts 1-D or 2-D Nx1/1xN input, use
  `py::array_t<double, py::array::c_style | py::array::forcecast>`.
- Then audit with `rg -n 'buf\.ptr|\.data\(\)|mutable_data' src/actionet/bindings`. Every raw pointer
  read must come from a `c_style` (or `f_style`) array, or use `unchecked`/`mutable_unchecked`. Record
  the audit result in this file.

**Tests (new, `tests/test_binding_strides.py`):**
- pass reversed and step-2 views for `row_scale_factors` (via `create_backed_operator`), for layout
  `a`/`b`/weights options, for `sigma` in `perturbed_svd`, and for an index array in `backed_take_columns`;
- compare against the contiguous-copy result (T0).

## P1.7 Auto chunk target for CSC backed operators grows with cell count (T0 CSR, T2 CSC)

**Evidence (Verified):**
- `src/libactionet/src/io/backed_h5ad/backed_sparse_matrix_operator.cpp:186-197`:
  `axis_len = is_csr_ ? n_obs_ : n_var_; mean_nnz_per_axis_entry = total_nnz / axis_len;
  estimated_full_chunk_nnz = chunk_size_ * mean_nnz_per_axis_entry`.
- For CSC, the axis unit is a gene column. On an atlas-shaped CSC (1.58M cells, mean about 195k nnz per
  gene), the default target is about 8e8 nnz: roughly a 12.8 GB cache and a 38 GB transient peak.
  The same data stored as CSR gets about 14.6M nnz per block.

**Change:**
- Make the auto target orientation-independent and express it in row-equivalents:
  `estimated_full_chunk_nnz = chunk_size_ * (total_nnz / n_obs_)` for both orientations. This is
  identical to today for CSR.
- Additionally cap it at a byte budget (default 256 MiB, matching the dense default at
  `src/libactionet/src/io/backed_h5ad/create_backed_operator.cpp:51-53`).
- Leave `io_target_chunk_bytes > 0` behavior unchanged.

**Tier:** T0 for CSR. T2 for CSC, because a different block partition changes cross-block accumulation
order in `rmatmat`.
**Outcome (P1):** T0 for both. Every kernel fills a zeroed slot once per major entry or adds in
ascending order, so block boundaries never reorder additions; Halko, IRLB, kernel reduction and column
extraction were bitwise equal across four partitions in both orientations at 1 and 4 threads.

**Tests:**
- `tests/backed/test_memory_regression.py`: add a CSC case asserting that `op.target_chunk_nnz()`
  (expose a read-only property if missing) stays within the budget;
- `tests/backed/test_backed_operator_parity.py` CSC cases at T2.

## P1.8 Specificity walker ignores the NNZ cap (T0 expected; T2 allowed)

**Evidence (Verified):**
- `src/libactionet/src/annotation/specificity.cpp:310-325`:
  `const arma::uword cs = op.chunk_size_; for (outer_start ...; outer_start += cs)`, followed by
  `op.load_chunk_cached_(nnz_start, nnz_count, ...)`.
- The walker loads 8192 major-axis entries at a time no matter how dense they are. On the atlas CSC that
  is about 1.6e9 nnz per block (about 25.6 GB cache, about 77 GB peak), which runs out of memory.
- Reported: the support passes (`:518-633`) use only the indices but load the data too.

**Change:**
- Use `outer_end = op.next_block_end_(outer_start, axis_len)` (the operator already implements this
  cap), and advance with `outer_start = outer_end`.
- The index-only load for support passes is deferred to P8.

**Tests:**
- `tests/backed/test_specificity_regressions.py` stays at T0 with sequential per-feature accumulation;
  if the implementation reveals block-order-dependent accumulation, accept T2 and document it here;
- add a memory-bound case using a small `io_target_chunk_bytes`.

**Outcome (P1):** T0. Scans and support passes accumulate sequentially per feature and the minimum is
order-independent; the new tests compare exactly. The tests can't distinguish the old walker from the
new one (results are identical by construction); the cap itself is evidenced by the code path.

## P1.9 Diagonal fill copies the whole graph into a `std::map` (T0)

**Evidence (Verified):**
- `src/libactionet/src/tools/matrix_transform.cpp:47-52`: `X(k, k) = fill_val;` for each node with no
  edges.
- On an Armadillo `sp_mat`, inserting an element that doesn't exist yet forces a cache sync into a
  `std::map<uword, eT>` (MapMat). That costs about 48-64 bytes per nnz plus a serial node allocation per
  nnz, and the map stays alive for later accesses.
- Nodes with no edges are common under `mutual_edges_only=True`. Diffusion (`normalizeGraph`) runs this
  on every call.
- Reported, verify before changing: `src/libactionet/src/network/label_propagation.cpp:36-37`
  (`H.diag().ones(); H.diag() *= lambda;`) may trigger the same path when diagonal entries are missing.

**Change:**
- Collect the missing indices `zidx`. Build `arma::sp_mat D(locations(2, z), values(z), n, n)` with the
  batch constructor, then `X += D`. A sparse add merges the CSC arrays in O(nnz). The values are
  identical, because those positions were exactly zero.
- LPA: build `H = G - spdiag(G.diag()) + lambda * speye(n, n)` using sparse arithmetic, or the same
  batch-insert technique. The result is identical.

**Tests:**
- extend `tests/test_normalize_graph_fused.py` with a graph that has isolated nodes; the output equals
  the old path exactly (T0);
- the P0 diffusion golden stays T0.
- Optional benchmark: 1M nodes / 50M nnz with 5% isolated nodes. Expect the RSS bump to disappear.

## P1.10 ACTION k-loop scheduling (T0)

**Evidence (Verified):**
- `src/libactionet/src/action/action_decomp.cpp:39`:
  `#pragma omp parallel for num_threads(threads_use)` over `k = k_min..k_max` in ascending order with
  the default static schedule.
- Cost grows between k and k^2, so the threads that get the largest k values finish last. The
  estimated wall-time inflation is 1.4-2x at 8-28 threads.

**Change:** iterate in descending order with dynamic scheduling.

```cpp
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads_use)
for (int kk = 0; kk < k_tot; ++kk) {
    const int k = k_max - kk;
    ...
}
```

Writes already go to disjoint `col_offset[k]` slices, and `trace.selected_cols[k]` is per-k.

**Tests:** P0 `run_action` golden at T0 with n_threads in {1, 4, 8}; the existing thread-parity tests.

## P1.11 `run_actionet` rewrites a backed file after every step (T0)

**Evidence (Verified):**
- Every step in `src/actionet/pipeline.py` calls `persist_updates`. With auto-persist on (the default,
  `src/actionet/io/persist.py:173-179`), each call is a full-file rewrite (`append_to_anndata`).
- `run_action` (step 1), the network, centrality and diffusion steps, both layouts and the colors step
  each persist, giving up to 7 full rewrites.

**Change:**

```python
backed = is_backed_adata(adata) and is_writable_backed(adata)
prev = get_auto_persist(adata) if backed else None
if backed:
    set_auto_persist(adata, False)
try:
    ...  # steps 1-6 unchanged
finally:
    if backed:
        set_auto_persist(adata, prev)
if backed and prev:
    checkpoint_backed(adata)   # single flush
```

- Only flush if auto-persist was originally on. If the user had turned it off, leave the pending
  updates for them.
- On an exception, still restore the flag, but do not flush partial results unless that was the
  previous behavior. Document the choice in the docstring.
- Fix the docstring's backed caveat for `inplace=False`: anndata's backed `copy()` raises without a
  filename (Reported). Fail early with an actionable message. The full fix is in P6.

**Tests:** extend `tests/backed/test_persist_preserves_inmemory.py`, or add a new test that runs
`run_actionet` on synthetic backed data. Monkeypatch `append_to_anndata` to count calls (expect 1), and
check that the reopened file has every key.

## P1.12 `max_batch_frac` default rejects 2-3 batches (T3, approved)

**Evidence (Verified):**
- `src/actionet/tools/batch_correction.py:222-231` raises when `max_batch_frac <= 1.0 / n_batches`
  for every grouped call, before `groups` is resolved. With the default 0.3, any call with 2 or 3
  batches raises, including `strata_key`-only calls and `decorrelate_from_reduction=True` calls where no
  merging happens.
- Merging only runs when `max_batch_frac is not None and n_clusters > 1` (`:280`).
- Reported: the diagnostic (`:254-277`) uses 0.3 when `max_batch_frac` is None. A balanced 2-batch
  group has a top share of 0.5 > 0.3, so `dominated_cell_frac` = 1.0 and the warning always fires for
  2 batches.
- (Confirmed in P0.1) The golden harness's 3-batch synthetic dataset raises with the default. The
  harness therefore passes `max_batch_frac=0.5` for the grouped mode (`tests/core_cleanup/harness.py`).
  That explicit value gives the same effective threshold after this fix (`max(0.5, 1.5/3)`), so the
  existing golden must stay T0. Also add a golden case that uses the default, which raises today.

**Change:**
1. Move the `<= 1/n_batches` validation inside the merge branch (`n_clusters > 1`). Keep the range check
   `(0, 1]` up front.
2. Diagnostic threshold:
   `effective = max(max_batch_frac if max_batch_frac is not None else 0.3, min(0.95, 1.5 / n_batches))`.
   The constant 1.5 is a proposal (open question below). Record `effective_max_batch_frac` in
   `grouped_design["batch_confounding"]`.
3. Merging uses the same effective threshold. The `kept.size == 0` error message reports both the
   effective and the requested value.

**Open question for the implementer:** confirm the 1.5 factor against the regimes in
`plans/BATCH_CORRECTION_CROSS_DATASET_EVAL.md`:
- MSN: 64% dominated, entropy ratio 0.38;
- atlas: 1.2%, 0.94;
- Scn4b: 0.4%, 0.98.

These all have many batches, so `1.5 / n_batches` is small and their classification is unchanged.
Also add a synthetic 2- and 3-batch case. If the evaluation data isn't available, implement it,
document it as provisional, and flag it in `RESULTS.md`.

**Docs:**
- `context/DECISIONS.md` "Batch correction": update the confounding-threshold bullet.
- `docs/api/batch_correction.md`: update the `max_batch_frac` description.

**Tests (`tests/test_batch_correction_grouped.py`):**
- 2 and 3 batches with `strata_key` only: no error, no spurious warning;
- 2 batches with `groups` and a dominated cluster: merged as expected;
- the existing reference fixture (`tests/fixtures/batch_correction_grouped_reference.npz`) is unchanged
  for its batch count. Verify; if it changes, regenerate it under T3 with a note.

## P1.13 Test-suite health found by P0.3 (T0; slice I, tests only; added after P0)

**Evidence (Verified, all three engine legs):**
- `tests/backed/test_backed_parity.py::test_annotate_cells_backed_handles_retryable_open_conflict`
  fails. Its fake operator is a bare `object()` with no `close()`. Since commit `b7756a3`,
  `_close_backed_operator` (`src/actionet/io/operator.py:127-137`) passes such objects to the C++
  `_core.close_backed_operator`, which raises `TypeError`. The test double is stale; the library is
  correct.
- Importing `tests/benchmark_support.py` tries to create `/data/actionet_benchmark` when
  `ACTIONET_BENCHMARK_DATA_DIR` is unset. The P0 perf runner works around this by setting the variable.

**Change:**
- Give the fake operator a no-op `close()`, or have the test monkeypatch `_close_backed_operator`.
  Don't change library code.
- Make `benchmark_support` resolve its data directory lazily, falling back to `data/actionet_benchmark`
  as documented, and never create directories at import time.

**Acceptance:** with this item landed, the default and native legs have zero failures. The three
remaining python-leg failures are handled in P9.9 under D13 (decided).

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j \
  && ./build/tests/test_xicor_enrichment && ./build/tests/test_h5ad_matrix_io)
python tests/core_cleanup/perf_baseline.py --steps run_action,diffusion,run_actionet_backed --datasets scale_200k
```

## Acceptance

- Every new test passes. P0 goldens hold at the stated tiers: T0 everywhere except P1.7 CSC (T2),
  possibly P1.8 (T2), and P1.12 (T3, golden updated).
- Perf deltas recorded in `RESULTS.md`:
  - `run_action` wall time at 8-16 threads (P1.10);
  - backed `run_actionet` rewrite count and wall time (P1.11);
  - diffusion peak RSS on a graph with isolated nodes (P1.9).

## Docs and `DECISIONS.md`

- `DECISIONS.md` batch-correction bullet (P1.12).
- `src/libactionet/TODO.md` "Done": the overflow fixes, and the `decompACTION` result now carrying
  offsets (an R-side opportunity).

## Out of scope (handled later)

- Exception capture inside OpenMP regions: P3.
- Zero-copy marshalling: P3.
- A full `n_threads` policy: P3.
- Prefetch, decode rewrite and index-only loads: P8.
