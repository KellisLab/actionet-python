# P8 - Backed compute operators

**Status (2026-12-28):** not started. All dependencies are merged into `dev-core-cleanup`. The Linux checks ran on 2026-12-29
([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md)), except check 7. They include this phase's "before" timings.
**Take over from Finding 1 there:** with libgomp, a region must use one thread or the whole team. The in-memory code follows this; the backed operators still choose
teams of their own size.

**Repos:** both. The operators, HDF5 helpers and the specificity walker are in the submodule; the
Python operator wrapper, annotation and bindings are in the parent.
**Depends on:**
- P3: kernels, views, `normal_matmat`, `parallel_for_safe`, `ExecutionPolicy`;
- P4: the unified Halko driver with `fused_power`;
- PI: block Lanczos, the shared `CpuOperatorBackend`, and operators with block products only;
- P1.7 and P1.8: chunk target and walker cap;
- P2.8: the single-libhdf5 detection.

**Updated 2026-12-28, after the PI audit.** PI changed what this phase starts from:
- Operators have only `matmat` and `rmatmat`. `matvec` and `rmatvec` are one-column wrappers, so P8.9 has no
  single-vector kernels to write.
- Backed Lanczos works in blocks of 8 columns, and today's products run one thread per column. It cannot use more than
  8 threads (P8.9).
- Two decisions are deferred to this phase: the default solver for backed input, and the Lanczos block size (P8.15).

Line numbers in P8.1, P8.6 and P8.8-P8.10 were refreshed at libactionet `df5108d`. Re-check the others.

**Unblocks:** the CUDA disk-backed path. It reuses the block planner and decode pipeline, and replaces
only the product step.
**Suggested topic branch:** `core-cleanup/p8-backed-ops`, in both repos.

## Goal

Make backed (HDF5-streamed) compute:
- *correct*: exact transforms, view and shape guards, a narrow lock-retry rule, a safe lifecycle;
- *safe*: serialized HDF5 calls;
- *fast*: one-copy decode, row-parallel kernels, fewer passes, prefetch and an optional resident mode;
- *maintainable*: RAII, one reader layer, a pure block planner, a public block visitor.

The block planner and decode pipeline are the streaming boundary that the GPU plan requires
(`src/libactionet/plans/GPU_BACKEND_PLAN.md`, "Disk-backed GPU principle").

## Safety boundaries (must be preserved; `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md` section 6)

- Atomic publication of rewrites. Mostly not relevant here, since operators are read-only.
- Exact dtypes. Narrowing only after a range check.
- Ordered and duplicate selectors preserved in column and row takes.
- No `hid_t` crossing into Python.
- No concurrent HDF5 calls (P8.4 enforces this).

## File ownership

| Slice | Files |
|---|---|
| A (correctness + lifecycle) | `src/libactionet/include/io/backed_h5ad/backed_sparse_matrix_operator.hpp` (`transform_value_` + docs), `src/libactionet/src/io/backed_h5ad/backed_dense_matrix_operator.cpp` (`apply_transforms_` only), `src/libactionet/include/io/backed_h5ad/backed_dense_matrix_operator.hpp` (docs), `src/actionet/io/operator.py`, `src/actionet/annotation/annotation.py` (`feature_subset` call only), `src/actionet/bindings/wp_io.cpp` (operator class bindings only) |
| B (HDF5 infrastructure) | `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp`, `src/libactionet/src/io/backed_h5ad/h5ad_matrix_io.cpp` (duplicate readers only), new `src/libactionet/include/io/h5_guard.hpp` |
| C (decode + kernels + planner) | `src/libactionet/src/io/backed_h5ad/backed_sparse_matrix_operator.cpp`, `src/libactionet/include/io/backed_h5ad/backed_sparse_matrix_operator.hpp` (non-transform parts), new `src/libactionet/include/io/backed_h5ad/block_planner.hpp`, `src/libactionet/src/annotation/specificity.cpp` (walker to visitor) |
| D (fused passes + prefetch + resident) | the sparse and dense operator `normal_matmat` overrides, `src/libactionet/src/action/reduce_kernel.cpp` (first-pass extras), `src/libactionet/include/decomposition/halko_driver.hpp` (backed default), `src/actionet/decomposition/kernel.py` and `svd.py` (options) |
| E (dense operator) | `src/libactionet/src/io/backed_h5ad/backed_dense_matrix_operator.cpp` (non-transform parts) |
| F (column takes) | `src/libactionet/src/io/backed_h5ad/backed_sparse_matrix_operator.cpp` (`takeColumnsSparse` only; coordinate with C) |
| G (solver defaults, P8.15) | `tests/benchmark_backed_svd_algorithm.py`, new `src/libactionet/tests/bench_lanczos_block_size.cpp`, `docs/svd_algorithm_benchmark.md`; only if a default changes: `_select_svd_algorithm_backed` in `src/actionet/decomposition/svd.py`, `LanczosOptions` in `src/libactionet/include/decomposition/lanczos_driver.hpp` |

**Order:**
1. A, then B.
2. C (needs B's guard).
3. D and E (need C).
4. F any time after C.
5. G last: it measures the result of C, D and E.

The backed C++ sources are all under `src/libactionet/src/io/backed_h5ad/`, and the public headers
under `src/libactionet/include/io/backed_h5ad/`.

---

## P8.1 Exact `log1p` in lazy transforms (T3, approved)

**Evidence (Verified):**
- Sparse: `backed_sparse_matrix_operator.hpp:160-178`
  `transform_value_` and `transform_scaled_` compute `fastlog(1.0f + float(value))`.
- Dense: `backed_dense_matrix_operator.cpp:162-198`, the same, applied to **every element**, including
  stored zeros.
- The header docs (`backed_*_operator.hpp:25-39`) state about 0.3% peak relative error and
  `fastlog(1+0) ≈ -1.65e-6` (not 0) on dense zeros.
- Persisted transforms (`normalize.py`) use exact `np.log1p`, so lazy and persisted results differ.
- `DECISIONS.md` has no entry for this approximation.

**Change:**
- `std::log1p(double)` in both operators.
- Dense: zero-preserving. `v == 0` stays 0 exactly; `std::log1p(0)` is 0 anyway, so no branch is needed
  unless profiling says otherwise.
- Vectorize the dense pass with `#pragma omp simd`. Measure the cost against `fastlog` on
  `tests/benchmark_backed_parallel_stage1.py`; the I/O-bound pipeline should hide it.
- Update the header docs. Remove `fastapprox/fastlog.h` from these headers.
- Nothing else includes fastapprox (checked 2026-12-28), so delete `include/extern/fastapprox/` and its entry in
  `vendor/vendored.toml`. Keep its BSD-3 notice: `src/network/_hnsw_jensen_shannon.hpp` uses its `fasterlog2` formula.
- This matches a future device `log1p`/`log1pf` exactly (GPU parity).

**Tests:**
- new `tests/backed/test_lazy_transform_exact.py`: a lazy-transform backed operator equals the
  persisted `np.log1p` result to 1e-12 (f64);
- dense zeros stay exactly 0;
- regenerate the affected backed goldens (T3) and record them in `RESULTS.md`.

## P8.2 Pass `lazy_transform` to `annotate_cells(method="actionet")` (bug fix; T3 for affected calls)

**Evidence (Verified):** `annotation.py:395` validates `lazy_transform`, but the backed branch at
`:534-538` calls `source.feature_subset(required_idx, chunk_size=..., prefer_sparse=True)` *without*
it, so annotation runs on raw counts.

**Change:** pass `lazy_transform=lazy_transform`.

**Test:** `tests/backed/test_backed_parity.py` gets a case where backed plus lazy transform equals
in-memory plus persisted transform for `method="actionet"`.

## P8.3 View and shape guard (T0)

**Evidence (Reported):** `operator.py:233-299` `open_backed_operator_for` opens `/X` (or the layer) of
the *file*. An AnnData **view** of a backed object gets a full-file operator whose shape differs from
`adata.shape`, which gives silently wrong results.

**Change:**
- If `adata.is_view`, raise `ValueError`, pointing to `subset_anndata` / `to_memory()`. Composing view
  selectors into operator row and column selections is a possible later feature, not part of this
  phase.
- After opening, assert that `op.shape == adata.shape` (taking the layer into account). Raise on a
  mismatch.

**Test:** `tests/backed/test_backed_open_operator.py`: a view raises; a mismatched shape raises.

## P8.4 Serialize HDF5 calls (T0)

**Evidence:**
- (Reported) There is no process-wide serialization of native HDF5 calls.
- After P3, bindings release the GIL, so two Python threads (or Dask threads) can enter libhdf5
  concurrently. A non-threadsafe libhdf5 build can then crash.
- If `_core` and h5py share one libhdf5 (P2.8's recommended setup), h5py's own lock (`h5py._objects.phil`)
  does **not** cover our calls.

**Change:**
- `include/io/h5_guard.hpp`: `std::recursive_mutex& h5_global_mutex();` plus an `H5Guard` RAII type.
  Use it around **every** `H5*` call sequence in libactionet: operator open, chunk reads, and
  `h5ad_matrix_io.cpp`. Decode and compute run outside the lock.
- Python: when P2.8 detects a shared libhdf5, the operator wrapper and the native I/O entry points
  hold `h5py._objects.phil` for the duration of the native HDF5 section. Implement this through a small
  context manager in `operator.py` / `native_h5ad.py`.

  **Decision point:** recommended as above. The alternative, keeping the GIL held during HDF5 calls,
  is simpler but blocks all Python threads. Record the choice in `DECISIONS.md`.
- Correct the thread-safety statements in the operator headers.

**Test:** a stress test with 4 Python threads using 2 operators on the same file plus h5py reads runs
for 30 s without a crash. Mark it slow, opt-in.

## P8.5 Narrow lock-retry matcher (T0)

**Evidence (Verified):** `operator.py:14-24` `_LOCK_OPEN_ERROR_FRAGMENTS` includes
`"createbackedoperator"` and `"failed to open h5ad file"`. Those match *every* open failure (wrong
path, missing group, bad layer), which is then retried 3 times with backoff, delaying and obscuring
configuration errors.

**Change:**
- C++ throws a distinct `actionet::h5::FileLockError` (exposed as `actionet.io.BackedFileLockError`, a
  `RuntimeError` subclass) when `H5Fopen` fails with lock or EAGAIN errno conditions.
- Python retries **only** on that type.
- Keep the message-fragment fallback for EAGAIN/errno-11/"unable to lock file", for older builds.

**Test:** unit tests in `tests/backed/test_backed_open_operator.py`: a missing layer fails immediately
with no retry (check timing or the attempt count); a simulated lock error retries.

## P8.6 Lifecycle (T0)

**Evidence:**
- (Verified) `close()` (`close_handles_`, `backed_sparse_matrix_operator.cpp:219-225`) closes only the HDF5 handles.
  It keeps the decode buffers and the cache alive.
- (Verified) The direct constructors are exposed to Python (`wp_io.cpp:218, 239`, `py::init<...>`).

**Change:**
- `close()` frees the buffers, the cache and the HDF5 handles. Methods called after `close()` throw
  "operator closed", which surfaces as `ValueError`.
- Remove the `py::init` bindings. Construction goes only through `create_backed_operator` /
  `open_backed_operator_for`. Check `rg -n "BackedSparseMatrixOperator\(" src/actionet tests` first.

**Test:** a product after close raises, for example `_core.run_svd` on the closed operator; RSS drops after close
(memory regression test).

## P8.7 Non-canonical CSR handled the same way everywhere (T0)

**Evidence (Reported):** kernels differ in how they treat unsorted or duplicate minor indices within a
major-axis entry.

**Change:**
- Decide on scipy semantics: duplicates are **summed**.
- Detect non-canonical structure during decode (cheap sortedness check per row) and canonicalize the
  chunk in place when needed.
- Every kernel then sees canonical chunks.

**Test:** a fixture with duplicates and unsorted indices gives the same results for every operator
method as `scipy.sparse.csr_matrix.sum_duplicates()`.

## P8.8 Decode rewrite (T0)

**Evidence (Reported):**
- `backed_sparse_matrix_operator.cpp:303-377` and `_h5_utils.hpp:235-281`: serial decode with 5-7
  copies per chunk:
  - `H5Dread` with type conversion into temporaries;
  - int64 index narrowing;
  - a validation pass;
  - the transform;
  - Armadillo `sp_mat` construction.

**Change:**
- **Persistent buffers.** Raw `indptr`, `indices` and `data` read buffers sized by the planner budget
  and reused across chunks.
- **File-native width.** `H5Dread` with the dataset's native type, so HDF5 does no conversion.
- **One OpenMP pass** over the chunk:
  - validate the indices against bounds;
  - narrow them to `u32` when `n_minor < 2^32`;
  - apply the transform (P8.1);
  - canonicalize if needed (P8.7);

  writing kernel-ready `SparseView` buffers. No `arma::sp_mat`.
- **The budget counts raw plus decoded bytes** (`BlockPlanner`, P8.14).
- **Index-only loads** for the specificity support passes (`specificity.cpp:518-633`, Reported): read
  `indptr` and `indices` only, with `SparseView.values = nullptr`.

**Tests:**
- `tests/backed/test_backed_operator_parity.py`, `test_sparse_backed_threads.py` and
  `test_specificity_regressions.py` are T0 (T2 where accumulation order changes, P8.9);
- `test_memory_regression.py` peak RSS is no higher than before.

## P8.9 Row-parallel products on decoded chunks (T2)

**Evidence (Verified, 2026-12-28):**
- `matmat` and `rmatmat` parallelize over X's columns and re-walk each chunk per thread
  (`backed_sparse_matrix_operator.cpp:497-653`). The team is at most the number of columns (`threads_use` at `:500`,
  `:535`, `:587`, `:623`).
- Halko multiplies 40 columns at the defaults, Lanczos 8 (`LanczosOptions::block_size`). Lanczos therefore stops
  scaling at 8 threads, on any machine. One-column products, such as the column means in `reduce_kernel`, are serial.
- `run_svd` on `scale_25k` (raw counts, `k = 30`, seed 0, default chunk size, M4 Pro with 14 threads; median of 2 runs,
  one run at 1 thread):

  | `backed_n_threads` | Lanczos (s) | Halko (s) |
  |---:|---:|---:|
  | 1 | 16.41 | 26.41 |
  | 4 | 7.98 | 8.58 |
  | 8 | 6.52 | 5.33 |
  | 14 | 6.37 | 5.28 |

  Lanczos made 28 products of 8 columns, Halko 12 products of 40. Lanczos is faster up to 4 threads.

**Change:**
- Every product on a decoded chunk calls the P3 kernels, which are gathers (P3.4). They divide rows or tiles, not
  columns, so the team no longer depends on the block width:
  - CSR files: `A X` is a row-parallel gather; `A^T X` uses column tiles with per-tile row cursors.
  - CSC files: `A^T X` is a column-parallel gather; `A X` uses row tiles with per-tile column cursors.
- Every kernel is deterministic for every thread count. Chunk contributions are added in chunk order,
  so backed products don't depend on the thread count either.

- (P4 Linux check, 2026-12-25) The kernels run fastest when the block width is a multiple of 8. In-memory Halko
  costs 25-35% less per column at 25k cells and up to 20% less at 200k (`docs/svd_algorithm_benchmark.md`).
  Look at the remainder columns here, or round Halko's sketch width up to a multiple of 8 (T3). At the
  defaults the width is already 40 (`k = 30`, oversampling 10).

- (P4 audit, 2026-12-25) SVD, reduction and correction bindings run through `interruptible()`, and the solvers
  check for cancellation before every product. A backed solve therefore stops only after its current pass, which
  takes seconds on large files. Call `cancellation_point()` once per chunk in the block loop, outside any OpenMP
  region, to stop within a pass.

**Test:** Ctrl-C during a pass stops the solve within one chunk. Parity at T2 against the current backed products. Results bitwise identical across thread
counts (T0). Repeat the thread sweep above: Lanczos must be faster at 14 threads than at 8, unless I/O and decoding
dominate by then (record their share).

## P8.10 Fused backed Halko: fewer passes (T3, approved)

**Evidence:**
- (Verified) `DECISIONS.md` "Backed operator path": "Halko's matvec count is fixed at `2*(iters+1)`
  passes".
- (Verified) `reduce_kernel.cpp:89-118`: the kernel perturbation terms add 2 more passes (column means
  and a projection).
- (Reported) Total: 14 passes for `reduce_kernel` at the defaults.
- (P4.9) Corrections are full solves too, 14 passes each. `RightFilteredOperator` forwards
  `normal_matmat`, so a fused override serves both.
- (PI) Fused passes help only Halko. Lanczos orthonormalizes `A V` before it multiplies by `A'`, so each step still
  reads the file twice.

**Change:**
- Backed `normal_matmat(P, Y, Z)` in one pass per chunk:
  - CSR: for each row block, `Y_blk = A_blk P`, then immediately `Z += A_blk^T Y_blk`;
  - CSC: the mirror.

  Each power iteration then costs one read instead of two.
- Fold the perturbation terms into Halko's first pass as side outputs: row sums or means, and the
  projection of `[1, a1]`. Expose them through an optional `FirstPassExtras` on the driver call.
- Driver (P4.5): `fused_power=true` for backed inputs by default **only after** the evidence below.
  In-memory inputs stay unfused.
- Target: 14 passes down to 7 for `reduce_kernel` at the defaults: one pass for the column means, then
  `iters + 1` fused passes. A correction is the same: one pass for `S' D`, then `iters + 1`. (Revised
  2026-12-24.)
  - `a1` needs the column means of the whole matrix, so `S a1` can't be a side output of the pass that
    computes them. It rides on the first fused pass instead, as extra columns, and so does `S Z`.
  - Six passes are possible by starting from a sketch of `S'` in the first pass, but that gives up half
    a power iteration: the worst 25k kernel sigma error goes from 5-9% to 9-10% (measured at oversampling 2).
  - Recover `T' Q = W R^-1` from `Y = Q R` (P4.5's `fused_power`), so that fused and unfused agree.

**Iteration count (from D6, 2026-12-25).** Oversampling is 10, with 5 iterations. 10 iterations bring every component
within 1% (`docs/svd_algorithm_benchmark.md`). Fused, that is 12 passes for `reduce_kernel` (`iters + 2`), fewer than
today's 14. Measure it here and propose the default to the user (T3).

**Evidence required before changing the default:**
- `tests/benchmark_backed_svd_algorithm.py` sigma parity across tiers: sigma relative error at most
  1e-6 on the top k, subspace angles at most 1e-4 compared with unfused;
- downstream `run_action` on the P0 synthetic is T1, or record which decisions changed;
- wall time recorded.

**Docs:** update the `DECISIONS.md` wording to a "fixed `iters + 2` passes (fused, including the setup pass)" I/O model, with
the evidence.

## P8.11 Prefetch ring and resident mode (T0)

**Evidence (Reported):** I/O and compute are serialized per chunk.

**Change:**
- **Prefetch:** a 2-slot ring. One I/O thread reads and decodes chunk i+1, holding `H5Guard` only for
  the HDF5 calls, while the compute threads process chunk i. Deterministic block order and identical
  arithmetic, so T0.
- **Resident mode:** `resident="auto" | True | False`.
  - "auto" caches decoded chunks after the first pass when the total decoded size is at most a budget
    (default 25% of physical RAM, overridable).
  - Later passes read no I/O. Halko's 6 passes become 1 read plus 5 in-memory passes. Lanczos gains more: 1 read
    instead of about 28.
  - Integrate with the existing chunk cache (`load_chunk_cached_`) and its "partial cache" semantics
    (fixed per follow-ups section 1).
- Expose both through `open_backed_operator_for(..., prefetch=True, resident="auto")` and the
  `reduce_kernel` / `run_svd` backed options.

**Tests:** results with and without prefetch and resident mode are T0. A memory test checks that the
resident budget is honored.

## P8.12 Selective `takeColumnsSparse` for CSR files (T0)

**Evidence (Reported):** `backed_sparse_matrix_operator.cpp:1240-1309`: taking a few columns from a CSR
file scans all `indices` and **all `data`**.

**Change:**
- An index-only scan to find the hits, then gathered `data` reads for the hit positions. Coalesce them
  into runs; use an HDF5 point or hyperslab union selection per run batch.
- Choose between full scan and gather with a measured cost model (follow-up 4.10). Preserve selector
  order and duplicates (safety boundary).

**Benchmark:** `tests/benchmark_backed_take_columns.py` for {1, 10, 100, 1000} columns on CSR and CSC.

**Tests:** `tests/backed/test_backed_take_columns.py` is T0.

## P8.13 Dense operator fixes (T0 / T2)

**Evidence (Reported):** `backed_dense_matrix_operator.cpp:132-198`:
- `matmat` and `rmatmat` make a transpose copy of each slab;
- row scaling is strided;
- column takes read full slabs;
- slab heights are not chunk-aligned, and the HDF5 chunk cache is the default.

**Change:**
- Keep the slab buffer `tmp` and call BLAS `gemm` with transpose flags. No transpose copy.
- Contiguous parallel row scaling.
- Column-selective hyperslabs for takes.
- Slab height aligned to the dataset chunk height, and `H5Pset_chunk_cache` sized to the slab.

**Tests:** `tests/backed/test_dense_backed.py` at T0, or T2 where gemm changes the summation order.

## P8.14 Structure: RAII, one reader layer, a pure block planner, a public visitor (T0)

**Evidence (Reported):**
- No RAII members (follow-up 4.3).
- Duplicate readers in `h5ad_matrix_io.cpp:211-240, 948-991` (follow-up 4.2).
- `take_columns_dense_csr_` is about 315 lines.
- The specificity walker is a `friend` of the operator (`specificity.cpp:310-325` uses
  `op.chunk_size_` and `op.load_chunk_cached_`).
- (Reported) Opening an operator calls `H5Fopen` 3 times.

**Change:**
- `Handle<H5Fclose>`, `Handle<H5Dclose>` and similar RAII members. Constructors cannot leak on
  exceptions.
- Every read helper lives in `_h5_utils.hpp`. `h5ad_matrix_io.cpp` uses them.
- One `H5Fopen` per operator; the internal handle is shared and never exposed to Python.
- `BlockPlanner`: a **pure** function from (orientation, `indptr` or shape, dtype widths, byte budget,
  fraction-of-cap) to a block list. No HDF5. Unit tested. It absorbs the P1.7 and P1.8 logic.
- `for_each_block(const BlockVisitor&, const ExecutionPolicy&)`: a public visitor API over decoded
  `SparseView` blocks. The specificity walker and any other consumer (P7's backed
  `rmatmat_indicator`, and future CUDA streaming) use it. Remove the `friend`.
- Split `take_columns_dense_csr_` into a planner, a reader and a scatter.

**Tests:**
- C++ `BlockPlanner` unit tests: CSR and CSC budgets, empty rows, a single huge row;
- the whole backed suite is T0.

## P8.15 Solver defaults after the rewrite (measurement; T3 only if a default changes)

Deferred from the PI audit (2026-12-28). P8.8-P8.11 change the cost of a pass, a product and a thread, so both
questions are decided once, on the final code.

**Evidence:**
- (Verified) `auto` selects Halko for backed input. The reasons recorded in `DECISIONS.md` ("Backed operator path: Halko
  as default") are its wall time and its fixed number of passes. The first holds only above 4 threads (table in P8.9).
- (Verified) At the defaults, Halko's weakest singular values are a few percent off. Those of Lanczos are within 1e-6
  (`scale_25k`, `k = 30` and 50).
- (Verified) PI planned a sweep of the Lanczos block size over {1, 4, 8, 16} but recorded no results. The default of 8
  matches the kernel width in memory; nothing was measured on backed input.

**Measure**, after slices C, D and E:
1. *Block size* {1, 4, 8, 16, 24}, on `scale_25k` and `scale_200k`, in memory (CSR and CSC) and backed. Record wall
   time, peak RSS, restarts, products and the sigma error against ARPACK. `block_size` is a C++ option only, so use a
   small benchmark program next to `bench_sparse_kernels.cpp`.
2. *Backed solver*: Lanczos at the best block size against fused Halko at the iteration count chosen in P8.10. Use 1, 4,
   8 and all threads, with resident mode on and off, for `run_svd` and `reduce_kernel`.

**Decide:**
- Change a default only if it is at least 10% faster at equal or better accuracy, or removes an accuracy problem at
  similar cost. This is the threshold `DECISIONS.md` already uses.
- Changing either default is T3 and needs the user's approval. Present the tables first.
- If the defaults stay, record the numbers and correct the wall-time argument in `DECISIONS.md`.

**Tests:** none if the defaults stay. Otherwise update `tests/test_svd_robustness.py`,
`tests/test_lanczos_svd_parity.py` and the affected goldens.

---

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests/backed -q
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
pytest tests -q -m "not benchmark"
pytest tests/core_cleanup -q -k backed
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/benchmark_backed_svd_algorithm.py
python tests/benchmark_backed_parallel_stage1.py
python tests/benchmark_backed_take_columns.py
python tests/benchmark_backed_annotation.py
python tests/core_cleanup/perf_baseline.py --steps reduce_kernel_backed,run_actionet_backed --datasets synthetic_backed,scale_200k
```

## Acceptance

- Lazy transforms match persisted ones exactly. Annotation honors `lazy_transform`.
- Views and shape mismatches are rejected. Lock retries happen only on lock errors.
- Closed operators free memory and reject calls.
- HDF5 calls are serialized; the stress test passes.
- Backed `reduce_kernel` pass count and wall time recorded (target 14 to 7 passes, with the default
  changed only after the P8.10 evidence).
- Prefetch and resident speedups recorded. Peak RSS is within budget.
- Backed Lanczos scales past 8 threads (P8.9). The block-size and backed-solver tables are recorded, and both defaults
  are confirmed or changed with the user's approval (P8.15).
- Goldens: T0, except the P8.1 transform (T3), P8.9 and P8.13 accumulation order (T2), and P8.10
  fused Halko (T3).

## Docs and `DECISIONS.md`

- New entries: exact `log1p` lazy transform; HDF5 serialization policy (P8.4 decision); fused backed
  Halko pass model (P8.10, replacing the "`2*(iters+1)` passes" wording); the backed solver default and the Lanczos
  block size, with their evidence (P8.15).
- `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`: mark 4.2, 4.3 and 4.10 as addressed. Record the
  RAII and reader consolidation.
- `src/libactionet/plans/GPU_BACKEND_PLAN.md`: name `BlockPlanner` and `for_each_block` as the
  streaming boundary for CUDA.

## Risks

- **Exact `log1p` cost.** If it's measurable on dense inputs, a vectorized `log1p` (`libmvec` or
  SLEEF) may be needed. Keep `fastlog` only behind an explicit opt-in flag if maintainers insist; the
  default is exact.
- **Prefetch threading** with HDF5 must hold the global guard on the I/O thread only. Never call HDF5
  from OpenMP worker threads.
- **Fused Halko accuracy** on ill-conditioned data. The evidence gate protects the default.
