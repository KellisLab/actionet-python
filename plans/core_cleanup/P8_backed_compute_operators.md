# P8 - Backed compute operators

**Status (2026-12-31):** done on Linux, except P8.13 (dense files, slice E), which is left out by decision; audited
([RESULTS.md](RESULTS.md), "Audit after P8"). Lines marked "As built" say where the code differs from this spec. Acceptance:
[linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md). Reviewed on 2026-12-29 against the code at `113020e` / libactionet `d4a30cf` (see "Review" below).
Steps, commits and gates: [P8_IMPLEMENTATION_PLAN.md](P8_IMPLEMENTATION_PLAN.md). All dependencies are merged into
`dev-core-cleanup`. The Linux checks ran on 2026-12-29
([linux_mkl/PRE_P8_LINUX_RESULTS.md](linux_mkl/PRE_P8_LINUX_RESULTS.md)), except check 7, which passed on GitHub. They include this phase's "before" timings.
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
  8 threads (P8.9). The review below found that this is not what limits a pass.
- Two decisions are deferred to this phase: the default solver for backed input, and the Lanczos block size (P8.15).

Line numbers were checked at libactionet `d4a30cf` on 2026-12-29.

## Review (2026-12-29)

Every item was checked against the code. Measured on the Linux server (Xeon 8581C, 48 threads, GCC 13 with OpenBLAS and
libgomp, build of the tip, warm page cache), `scale_25k`: 25,000 x 31,728, 65.0M nonzeros, CSR, float64 values and
int32 indices, chunked and uncompressed.

| One `S'D` pass | 1 column | 8 columns | 40 columns |
|---|---:|---:|---:|
| backed, 48 threads (s) | 1.64 | 1.67 | 1.68 |
| backed, 8 threads (s) | 1.65 | 1.62 | 1.96 |
| backed, 1 thread (s) | 1.61 | 2.35 | 5.49 |
| in memory, 48 threads (s) | 0.02 | 0.02 | 0.05 |

- Reading `data` and `indices` of the whole file with h5py takes 0.35 s (0.43 s when converted to float64 and int64).
- Each backed pass has about 1.0 s of system time and about 500,000 page faults (2 GB). That is the size of the buffers
  the decode allocates and zero-fills anew for every chunk: 32 bytes per nonzero.
- So a pass is limited by the serial read and decode, not by the products. This agrees with the recorded baseline:
  12 Halko passes in 20 s and 28 Lanczos passes in 45 s. Row-parallel products alone (P8.9) would gain little here.
- The backed result is bitwise equal to the in-memory kernel's in all nine cases.

What changed in this file:

| Item | Change |
|---|---|
| Order | The decode rewrite (P8.8) and resident mode (P8.11) come first among the speedups. Prefetch is measured last and kept only if it pays. |
| P8.1 | The transform runs on the team; `omp simd` is dropped. The native persisted transform uses `log(x + pseudocount)`, not `log1p`, and backed normalization writes float32 by default, so the comparison is defined more precisely (decision 2). |
| P8.2 | Already fixed in `59e4271`. Only the test remains. New: the `vision` path does not pass `n_threads`. |
| P8.3 | Verified by a run. The guard stays in `open_backed_operator_for`: `read_columns` resolves a view to its parent before it opens the operator. |
| P8.5 | The C++ open error has no HDF5 reason today; three test files simulate lock errors with the message that will stop matching. |
| P8.7, P8.8 | Evidence corrected (no `sp_mat`; 48 bytes per nonzero at the peak against 16 budgeted). Indices are int32, not uint32. Duplicates are summed before the transform. |
| P8.9 | T0 instead of T2, through an "add to the output" mode of the kernels. The libgomp team rule and `interruptible()` bindings are added. |
| P8.10 | CSC files cannot fuse. The side products ride on the first forward product through a wrapper, for both solvers. The comparison with unfused holds only when cells >= genes. |
| P8.11 | The budget follows the job's memory limit. The I/O thread runs no OpenMP. |
| P8.12 | The dense path already has the index-only scan and the read-cost rule; the sparse path reuses them. |
| P8.14 | RAII handle types exist already; only the operators hold raw handles. Several consumers were missing from the ownership table. |

Not checked in this review: the case where h5py and `_core` share one libhdf5 (P8.4). The builds on the server use
pip's h5py, which brings its own copy. Slice B needs a conda-forge environment (under `/data`, as in the P2 check) or CI
for it.

**Unblocks:** the CUDA disk-backed path. It reuses the block planner and decode pipeline, and replaces
only the product step.
**Suggested topic branch:** `core-cleanup/p8-backed-ops`, in both repos.

## Goal

Make backed (HDF5-streamed) compute:
- *correct*: exact transforms, view and shape guards, a narrow lock-retry rule, a safe lifecycle;
- *safe*: serialized HDF5 calls;
- *fast*: one-copy decode, a resident mode, fewer passes, the shared kernels, and prefetch if it pays;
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
| A (correctness + lifecycle) | new `src/libactionet/include/io/backed_h5ad/lazy_transform.hpp` (the one transform function), `src/libactionet/include/io/backed_h5ad/backed_sparse_matrix_operator.hpp` (`transform_value_` + docs), `src/libactionet/src/io/backed_h5ad/backed_dense_matrix_operator.cpp` (`apply_transforms_` only), `src/libactionet/include/io/backed_h5ad/backed_dense_matrix_operator.hpp` (docs), `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp` (`open_h5_readonly` error only), `src/libactionet/src/io/backed_h5ad/h5ad_matrix_io.cpp` (`transform_value` only, decision 2), `src/libactionet/vendor/vendored.toml`, `src/actionet/io/operator.py`, `src/actionet/io/__init__.py` (export of `BackedFileLockError`), `src/actionet/annotation/annotation.py` (`vision` `n_threads` only), `src/actionet/bindings/wp_io.cpp` (operator class bindings, exception registration) |
| B (HDF5 infrastructure) | `src/libactionet/src/io/backed_h5ad/_h5_utils.hpp`, `src/libactionet/src/io/backed_h5ad/h5ad_matrix_io.cpp` (duplicate readers and guard only), `src/libactionet/src/io/backed_h5ad/create_backed_operator.cpp`, new `src/libactionet/include/io/h5_guard.hpp`, new private `src/libactionet/src/io/backed_h5ad/chunk_reader.hpp`, both operator headers (handles move out), `src/actionet/bindings/wp_io.cpp` (outer lock), `src/actionet/io/_hdf5_runtime.py` (installs it) |
| C (decode + kernels + planner) | `src/libactionet/src/io/backed_h5ad/backed_sparse_matrix_operator.cpp`, `src/libactionet/include/io/backed_h5ad/backed_sparse_matrix_operator.hpp` (non-transform parts), new `src/libactionet/include/io/backed_h5ad/block_planner.hpp`, `src/libactionet/include/kernels/sparse_kernels.hpp` and `src/libactionet/src/kernels/sparse_kernels.cpp` (add mode only), `src/libactionet/src/annotation/specificity.cpp` (walker to visitor), `src/libactionet/src/annotation/marker_stats.cpp` and `src/libactionet/src/tools/guide_calling.cpp` (only if a signature changes), `src/actionet/bindings/wp_annotation.cpp`, `wp_tools.cpp` and `wp_io.cpp` (`interruptible()` for backed entries) |
| D (resident + fused passes + prefetch) | the sparse and dense operators (resident store, `normal_matmat` overrides), new `src/libactionet/include/decomposition/side_product_operator.hpp`, `src/libactionet/src/action/reduce_kernel.cpp` and `src/libactionet/src/decomposition/orthogonalization.cpp` (side products), `src/libactionet/src/decomposition/svd_halko.cpp` and `svd_main.cpp` (`fused_power` for backed operators), `src/actionet/io/operator.py`, `src/actionet/decomposition/kernel.py` and `svd.py`, `src/actionet/tools/batch_correction.py` (options) |
| E (dense operator) | `src/libactionet/src/io/backed_h5ad/backed_dense_matrix_operator.cpp` (non-transform parts) |
| F (column takes) | `src/libactionet/src/io/backed_h5ad/backed_sparse_matrix_operator.cpp` (`take_columns_dense_csr_` and `takeColumnsSparse` only; coordinate with C) |
| G (solver defaults, P8.15) | `tests/benchmark_backed_svd_algorithm.py`, new `src/libactionet/tests/bench_lanczos_block_size.cpp`, `docs/svd_algorithm_benchmark.md`; only if a default changes: `_select_svd_algorithm_backed` in `src/actionet/decomposition/svd.py`, `LanczosOptions` in `src/libactionet/include/decomposition/lanczos_driver.hpp` |

Consumers of the operators outside these slices, to re-run after every slice (added 2026-12-29):
`src/libactionet/src/tools/guide_calling.cpp` (`takeColumnsSparse`), `src/libactionet/src/annotation/marker_stats.cpp`
(`rowStats`), `src/actionet/bindings/wp_tools.cpp`, `wp_annotation.cpp` and `wp_utils.h` (`dispatch_backed_op`),
`src/actionet/tools/guide_calling.py`, `src/actionet/annotation/specificity.py`, `src/actionet/io/matrix_source.py`.

**Order** (revised 2026-12-29; reasons in "Review"):
1. A, then B.
2. C (needs B's guard and reader). It ends with the bitwise gate of P8.9.
3. D in three parts: resident mode, then the fused pass, then the prefetch measurement. E any time after C.
4. F any time after C.
5. G last: it measures the result of C and D.

Slice E was left out on 2026-12-30 (P8.13). G measures sparse files only, so it does not wait for it.

The backed C++ sources are all under `src/libactionet/src/io/backed_h5ad/`, and the public headers
under `src/libactionet/include/io/backed_h5ad/`.

---

## P8.1 Exact `log1p` in lazy transforms (T3, approved)

**Evidence (Verified, 2026-12-29):**
- Sparse: `backed_sparse_matrix_operator.hpp:160-178`
  `transform_value_` and `transform_scaled_` compute `fastlog(1.0f + float(value))`.
- Dense: `backed_dense_matrix_operator.cpp:162-198`, the same, applied to **every element**, including
  stored zeros.
- The header docs (`backed_*_operator.hpp:25-39`) state about 0.3% peak relative error and
  `fastlog(1+0) ≈ -1.65e-6` (not 0) on dense zeros.
- Persisted transforms differ by engine. In memory and with the Python engine, `normalize.py:252-262` uses `np.log1p`
  when the pseudocount is 1. The native engine computes `std::log(x + pseudocount)`
  (`h5ad_matrix_io.cpp`, `transform_value`). Backed normalization writes float32 by default (`dtype_out`). So lazy results differ from
  persisted ones by up to 0.3%, and the two persisted engines differ from each other in the last digits.
- `DECISIONS.md` has no entry for this approximation.
- The sparse transform is serial (`ensure_chunk_transformed_csr_` and `_csc_`, `backed_sparse_matrix_operator.cpp:352-377`).
- Three tests allow for the approximation: `tests/backed/test_backed_operator_parity.py` (`_LOG_TOL` and `:342`),
  `tests/test_backed_rowstats_parity.py:183`, `tests/test_marshalling.py:492`.

**Change:**
- One function in a new `lazy_transform.hpp`: `std::log1p(row_scale * v) * log_scale` in double. Both operators call it.
- Dense: zero-preserving. `std::log1p(0)` is 0, so no branch is needed.
- Run the transform on the team, over rows (revised 2026-12-29). An exact `log1p` costs several times `fastlog`,
  and the sparse transform is serial today: 65M values per pass at 25k. `#pragma omp simd` is dropped: compilers
  vectorize `log1p` only with `-ffast-math`, which this build does not use (Reported). From slice C on, the transform is
  part of the parallel decode pass (P8.8).
- **Decision 2 (confirmed):** the native persisted transform calls the same function when the pseudocount is 1. Persisted values
  from the two engines then agree, and lazy equals persisted. Stored values can change in the last digit (T3).
- Update the header docs. Remove `fastapprox/fastlog.h` from these headers.
- Nothing else includes fastapprox (checked again 2026-12-29), so delete `include/extern/fastapprox/` and its entry in
  `vendor/vendored.toml`. Keep its BSD-3 notice: `src/network/_hnsw_jensen_shannon.hpp` uses its `fasterlog2` formula.
- This matches a future device `log1p`/`log1pf` exactly (GPU parity).

**Tests:**
- new `tests/backed/test_lazy_transform_exact.py`: products, row statistics and column takes of a lazy-transform
  operator equal those of the in-memory matrix `np.log1p(scale * X) * log_scale` (float64) to 1e-12. Not bitwise:
  numpy's `log1p` and the C library's can differ in the last bit;
- the same against a persisted float64 `normalize`, with both engines (decision 2);
- dense zeros stay exactly 0;
- tighten the three tolerances above to 1e-12;
- the goldens use no lazy transform. With decision 2, the persisted backed goldens can change in the last digit:
  regenerate them (T3) and record it in `RESULTS.md`;
- record the time of one transformed pass before and after, at 1 and 48 threads.

## P8.2 `lazy_transform` in `annotate_cells(method="actionet")` (test only)

**Evidence (Verified, 2026-12-29):** fixed in `59e4271`. `annotation.py:542-550` passes `lazy_transform` and
`n_threads` to `read_columns`. No test covers it.

**New (Verified):** the `method="vision"` backed branch (`annotation.py:435-442`) opens its operator without
`n_threads`, so it ignores the caller's thread count.

**Change:** pass `n_threads` in the `vision` branch (T0).

**Test:** `tests/backed/test_backed_parity.py` gets a case where backed plus lazy transform equals
in-memory plus persisted transform for `method="actionet"` and for `method="vision"`.

## P8.3 View and shape guard (T0)

**Evidence (Verified by a run, 2026-12-29):** `open_backed_operator_for` (`operator.py:238`) opens `/X` (or the layer)
of the *file*. `run_svd` on a 100-cell view of a backed 400-cell object returned `u` with 400 rows, without an error.
The callers that can pass a view: `svd.py:242` (`run_svd`, `reduce_kernel`, the corrections), `specificity.py:40, 68`,
`annotation.py:435`, `guide_calling.py:99`. `read_columns` is not affected: it resolves a view to its parent and
passes the parent (`matrix_source.py:107-143`).

**Change:**
- If `adata.is_view`, raise `ValueError`, pointing to `subset_anndata` / `to_memory()`. Composing view
  selectors into operator row and column selections is a possible later feature, not part of this
  phase.
- After opening, check that `op.shape == adata.shape`. Raise on a mismatch and close the operator. This also holds
  when `file_path` is a decompressed temporary copy.

**Test:** `tests/backed/test_backed_open_operator.py`: a view raises for each caller above; a mismatched shape
raises. The fake operators and AnnData objects in `tests/backed/test_backed_open_operator.py` and
`tests/backed/test_backed_parity.py` need a `shape`.

## P8.4 Serialize HDF5 calls (T0)

**Evidence:**
- (Verified) There is no process-wide serialization of native HDF5 calls.
- After P3, bindings release the GIL, so two Python threads (or Dask threads) can enter libhdf5
  concurrently. A non-threadsafe libhdf5 build can then crash.
- If `_core` and h5py share one libhdf5 (P2.8's recommended setup), h5py's own lock (`h5py._objects.phil`)
  does **not** cover our calls.
- (Verified) No HDF5 call runs inside an OpenMP region today. The parallel column scan reads first and scans after.

**Change:**
- `include/io/h5_guard.hpp`: `std::recursive_mutex& h5_global_mutex();` plus an `H5Guard` RAII type.
  Use it around **every** `H5*` call sequence in libactionet: operator open and close, chunk reads, and
  `h5ad_matrix_io.cpp`. Decode and compute run outside the lock.
- The guard has an optional outer lock: two function pointers, called before the mutex is taken and after it is
  released. libactionet knows nothing about Python.
- **Decision 4 (revised and confirmed 2026-12-29).** When P2.8 detects that h5py and `_core` share one libhdf5, `check_hdf5_runtime`
  installs, through a binding, an outer lock that takes `h5py._objects.phil`. The order is always `phil`, then the mutex. h5py is then blocked for
  one chunk read at a time. This replaces the context manager of the earlier draft, which would have to wrap every
  Python entry point that reaches a product (solves, column takes, specificity, guide calling) and would hold `phil`
  for a whole solve.

  The alternative, keeping the GIL held during HDF5 calls, is simpler but blocks all Python threads. Record the
  choice in `DECISIONS.md`.
- Correct the thread-safety statements in the operator headers.

**Test:**
- a stress test with 4 Python threads using 2 operators on the same file plus h5py reads runs
  for 30 s without a crash. Mark it slow, opt-in;
- a unit test with a fake outer lock checks the order and that it is released when a read throws;
- run both in an environment where h5py and `_core` share one libhdf5 (conda-forge, or CI), and in one with two
  copies (pip's h5py).

## P8.5 Narrow lock-retry matcher (T0)

**Evidence (Verified, 2026-12-29):**
- `operator.py:16-26` `_LOCK_OPEN_ERROR_FRAGMENTS` includes `"createbackedoperator"` and
  `"failed to open h5ad file"`. Those match *every* open failure (wrong path, missing group, bad layer), which is
  then retried 3 times with backoff, delaying and obscuring configuration errors.
- `open_h5_readonly` (`_h5_utils.hpp`) throws `"<context>: failed to open h5ad file: <path>"`, without HDF5's reason.
- Tests simulate a lock error with that message: `tests/backed/test_backed_parity.py:155`,
  `tests/backed/test_backed_open_operator.py:102, 130`, `tests/test_guide_calling.py:311`.

**Change:**
- C++ throws a distinct `actionet::h5::FileLockError` (exposed as `actionet.io.BackedFileLockError`, a
  `RuntimeError` subclass) when `H5Fopen` fails with lock or EAGAIN errno conditions. It reads them from the HDF5
  error stack of the failed open. Other open failures carry the first HDF5 message of that stack.
- Python retries **only** on that type.
- Keep the message-fragment fallback for EAGAIN/errno-11/"unable to lock file", for older builds.

**Test:** unit tests in `tests/backed/test_backed_open_operator.py`: a missing layer fails immediately
with no retry (check the attempt count); a simulated lock error retries. Update the four simulated errors above.

## P8.6 Lifecycle (T0)

**Evidence:**
- (Verified) `close()` (`close_handles_`) closes only the HDF5 handles.
  It keeps the decode buffers and the cache alive.
- (Verified) The direct constructors are exposed to Python (`wp_io.cpp:218, 239`, `py::init<...>`).

**Change:**
- `close()` frees the buffers, the cache, the resident store (P8.11) and the HDF5 handles. Methods called after
  `close()` throw "operator closed", which surfaces as `ValueError`.
- Remove the `py::init` bindings. Construction goes only through `create_backed_operator` /
  `open_backed_operator_for`. Check `rg -n "BackedSparseMatrixOperator\(" src/actionet tests` first.

**Test:** a product after close raises, for example `_core.run_svd` on the closed operator; RSS drops after close
(memory regression test).

## P8.7 Non-canonical CSR handled the same way everywhere (T0; T2 for non-canonical files)

**Evidence (Verified, 2026-12-29):** the backed products walk the stored entries in stored order, so they accept
unsorted and duplicate indices. The cross-format kernels of P3 require canonical input
(`DECISIONS.md`, "Non-canonical sparse input is canonicalized").

**Change:**
- Decide on scipy semantics, as for in-memory input: indices sorted, duplicates **summed** in stored order, explicit
  zeros kept.
- Detect non-canonical structure during decode (a sortedness check per row, part of the bounds pass) and canonicalize
  the chunk in place when needed.
- Sum duplicates **before** the transform (corrected 2026-12-29): `log1p(a + b)`, not `log1p(a) + log1p(b)`. This is
  what a persisted transform of the canonical matrix gives.
- Every kernel then sees canonical chunks, with `SparseView.canonical = true`.

**Test:** a fixture with duplicates and unsorted indices gives the same results for every operator
method, with and without a lazy transform, as the in-memory path on `scipy.sparse.csr_matrix.sum_duplicates()`.
Results for such files are T2 against earlier releases, as in memory.

## P8.8 Decode rewrite (T0)

**Evidence (Verified, 2026-12-29):**
- `read_data_indices_slice_` (`backed_sparse_matrix_operator.cpp:303-329`) and `read_indices_slice`
  (`_h5_utils.hpp:278-313`), per chunk and serial:
  - `H5Dread` of `data` with conversion to double, into a new zero-filled vector;
  - `H5Dread` of `indices` with conversion to 64 bits, into a new vector;
  - a copy into a `uint64_t` vector with a sign check;
  - a copy into the cache's `unsigned long long` vector with a bounds check;
  - the transform, in place.
- That is 32 bytes per nonzero allocated per chunk. With the previous chunk still cached, the peak is 48 bytes per
  nonzero. The planner budgets 16 (`bytes_per_nnz`).
- No `arma::sp_mat` is built; the products walk the two vectors.
- Measured: see "Review". 1.65 s per pass at 25k, against 0.35 s for the read itself.

**Change:**
- **Persistent buffers.** Raw `indices` and `data` read buffers sized by the planner budget
  and reused across chunks. `indptr` is in memory already.
- **File-native width.** `H5Dread` with the dataset's native type, so HDF5 does no conversion.
- **One OpenMP pass** over the chunk, in rows (columns for CSC files), on the whole team:
  - validate the indices against bounds and the sign;
  - check sortedness, and canonicalize if needed (P8.7);
  - convert indices to `int32` when `n_minor < 2^31`, otherwise to `int64`. The kernels accept `int32`, `int64` and
    `uint64` and require `indptr` and `indices` of one type (`check_sparse_input`), so the chunk-local `indptr` is
    written in the same type (corrected 2026-12-29: not `u32`);
  - apply the transform (P8.1);

  writing kernel-ready `SparseView` buffers. In place when the file already has the target widths.
- Values decode to float64. A float32 file with no transform stays float32, which the kernels accept.
- **The budget counts raw plus decoded bytes** (`BlockPlanner`, P8.14), at the file's widths.
- **Index-only loads** for the specificity support passes (`specificity.cpp:521-635`, Verified: they load `data` and
  don't use it): read `indptr` and `indices` only, with `SparseView.values = nullptr`.

**Tests:**
- `tests/backed/test_backed_operator_parity.py`, `test_sparse_backed_threads.py` and
  `test_specificity_regressions.py` are T0;
- files with int32, int64 and uint32 indices and float32, float64 and integer values give the same products as before;
- a file with an out-of-range or negative index raises, as today;
- `test_memory_regression.py` peak RSS is no higher than before;
- record the time of one pass, system time and page faults against the "Review" table. Target: a pass with a
  one-column product takes at most 1.5 times the raw read of `data` and `indices`.

## P8.9 Products on decoded chunks through the shared kernels (T0)

**Evidence (Verified, 2026-12-29):**
- `matmat` and `rmatmat` parallelize over X's columns and re-walk each chunk per thread
  (`backed_sparse_matrix_operator.cpp:497-653`). The team is at most the number of columns (`threads_use` at `:500`,
  `:535`, `:587`, `:623`).
- Halko multiplies 40 columns at the defaults, Lanczos 8 (`LanczosOptions::block_size`). One-column products, such as
  the column means in `reduce_kernel`, are serial.
- `run_svd` on `scale_25k` (raw counts, `k = 30`, seed 0, default chunk size, M4 Pro with 14 threads; median of 2 runs,
  one run at 1 thread):

  | `backed_n_threads` | Lanczos (s) | Halko (s) |
  |---:|---:|---:|
  | 1 | 16.41 | 26.41 |
  | 4 | 7.98 | 8.58 |
  | 8 | 6.52 | 5.33 |
  | 14 | 6.37 | 5.28 |

  Lanczos made 28 products of 8 columns, Halko 12 products of 40. Lanczos is faster up to 4 threads.
- On the Linux server the products are a small part of a pass ("Review"): the time per pass is the same for 1, 8 and
  40 columns at 8 threads and more. The table above levels off at 8 threads for the same reason, not because of the
  team size.
- Today's backed products are bitwise equal to the in-memory kernels' (`S'D` on a CSR file; 1, 8 and 40 columns;
  1, 8 and 48 threads).
- The P3 kernels set the output size, zero-fill their tiles and overwrite (`sparse_kernels.cpp`, `product`,
  `inner_gather`, `store_tile`). They can't add to an output or write into a range of its rows.
- These backed regions size their own teams, against the libgomp rule: the four products, `rmatmat_indicator` (`:433`),
  the column scan (at most 8 threads, `:784-788`), the dense transform (`backed_dense_matrix_operator.cpp:186`), and
  the backed specificity scans (`specificity.cpp:356, 447, 530, 588`).

**Change:**
- Every product on a decoded chunk calls the P3 kernels, which are gathers (P3.4). They divide rows or tiles, not
  columns, so the team no longer depends on the block width:
  - CSR files: `A X` is a row-parallel gather; `A^T X` uses column tiles with per-tile row cursors.
  - CSC files: `A^T X` is a column-parallel gather; `A X` uses row tiles with per-tile column cursors.
- **The kernels get an output mode** (added 2026-12-29), for `spmm`, `spmm_t` and `group_sum`:
  - write into rows `[r0, r1)` of an existing matrix, for the products whose chunks own disjoint output rows;
  - add to an existing matrix: each output entry starts from its stored value and adds the chunk's terms in index
    order. The tile is loaded instead of zero-filled.

  X is passed as a `DenseView` of its rows, with no copy. The in-memory entry points keep their behavior (T0).
- Chunks are processed in file order. Each output entry then receives exactly the additions of the in-memory product,
  in the same order. Backed products are therefore bitwise equal to the in-memory ones, for every chunk size and
  thread count. This is why the tier is T0 and not T2: adding up per-chunk results instead would make the output
  depend on the chunk size.
- `rowStats` and `rmatmat_indicator` move to `row_sums`, `row_sum_sq` and `group_sum` the same way where the result
  stays bitwise equal. Otherwise they keep their loops and only follow the team rule below.
- Every remaining parallel region in the backed code follows the libgomp rule: one thread or the whole team, through
  `parallel_for_safe` or the kernels' policy. Remove the 8-thread cap of the column scan.

- (P4 Linux check, 2026-12-25) The kernels run fastest when the block width is a multiple of 8. In-memory Halko
  costs 25-35% less per column at 25k cells and up to 20% less at 200k (`docs/svd_algorithm_benchmark.md`).
  Look at the remainder columns here, or round Halko's sketch width up to a multiple of 8 (T3). At the
  defaults the width is already 40 (`k = 30`, oversampling 10).

- (P4 audit, 2026-12-25) SVD, reduction and correction bindings run through `interruptible()`, and the solvers
  check for cancellation before every product. A backed solve therefore stops only after its current pass, which
  takes seconds on large files. Call `cancellation_point()` once per chunk in the block loop, outside any OpenMP
  region, to stop within a pass.
- (Verified, 2026-12-29) The backed specificity, `vision`, marker-statistics, guide-calling and column-take bindings
  release the GIL without `interruptible()` (`wp_annotation.cpp`, `wp_tools.cpp:491, 614`, `wp_io.cpp`
  `backed_take_columns`), so the per-chunk check would do nothing there. Move them to `interruptible()`.

**Gate (before slice D starts):** for CSR and CSC files, 1, 8 and 40 columns, chunk sizes of 1 row, 1000 rows and
the whole file, at 1, 8 and 48 threads: `matmat`, `rmatmat`, `rmatmat_indicator` and `rowStats` are bitwise equal to
the build before this slice and to the in-memory kernels. If a case can't be made bitwise equal, stop and report it;
T2 needs the user's approval.

**Test:** the gate, as a permanent test on a small fixture. Ctrl-C during a pass stops the solve within one chunk.
Repeat the thread sweep above on the Mac and the Linux server, and record the share of reading, decoding and products
in a pass.

## P8.10 Fused backed Halko: fewer passes (T3, approved)

**As built:** only CSR files with cells >= genes fuse. CSR files with fewer cells than genes, CSC files and dense files do not, and
dense files keep 14 passes for `reduce_kernel` and a correction. Halko's iterations stay at 5.

**Evidence:**
- (Verified) `DECISIONS.md` "Backed operator path": "Halko's matvec count is fixed at `2*(iters+1)`
  passes".
- (Verified) `reduce_kernel.cpp:89-118`: the kernel perturbation terms add 2 more passes (column means
  and a projection).
- (Verified) Total: 14 passes for `reduce_kernel` at the defaults.
- (P4.9) Corrections are full solves too, 14 passes each. `RightFilteredOperator` forwards
  `normal_matmat`, so a fused override serves both.
- (PI) Fused passes help only Halko. Lanczos orthonormalizes `A V` before it multiplies by `A'`, so each step still
  reads the file twice.
- (Verified, 2026-12-29) `fused_power` is an option of the driver only. `svdHalko` (`svd_halko.cpp`) never sets it.
- (Verified, 2026-12-29) `Y = A P` followed by `Z = A' Y` in one pass needs row blocks. A CSC file is read in column
  blocks, and `Y` is complete only after the last one. A CSC file can fuse `A A'` instead, which needs a new operator
  method, a transposed fused path in the driver, and the products `S C` and `S A` inside `RightFilteredOperator`.
- (Verified, 2026-12-29) With `fused_power` the sketch is always `A * Omega`
  (`halko_driver.hpp:106`, `transposed = !fused_power && m < n`). Without it, input with fewer cells than genes
  sketches `A' * Omega`. `scale_25k` has 25,000 cells and 31,728 genes.
- (Measured, 2026-12-29; numpy model of the two driver paths, same sketch) `scale_25k`, log-normalized, `k = 30`, 40
  columns:

  | Matrix | Iterations | Fused against separate, sigma | Worst sigma error against ARPACK |
  |---|---:|---:|---:|
  | uncentered | 5 | 2e-15 | 2.1% |
  | uncentered | 10 | 3e-15 | 0.04% |
  | column-centered | 5 | 3e-15 | 1.8% |
  | column-centered | 10 | 3e-15 | 0.05% |

  The condition number of `R` in the recovery `W R^-1` was 20 to 50.

**Change:**
- Backed `normal_matmat(P, Y, Z)` in one pass per chunk, for **CSR and dense files**: for each row block,
  `Y_blk = A_blk P`, then immediately `Z += A_blk^T Y_blk` (both on the decoded chunk, with the P8.9 kernels).

  Each power iteration then costs one read instead of two.
- **Decision 3 (confirmed):** CSC files keep the default `normal_matmat` (two passes). Resident mode (P8.11) removes the reads for
  the CSC files that fit. The `A A'` path is not part of this phase.
- **Side products** (revised 2026-12-29). The projection `S [a1, 1]` of `reduce_kernel`, and `S [Z, C w]` of a
  correction, ride on the first forward product of the solve as extra columns. A small wrapper operator
  (`SideProductOperator`) appends them to the first `matmat` or `normal_matmat` block and hands them back. The drivers
  are unchanged, and Lanczos saves the pass too. This replaces `FirstPassExtras` on the driver call.
  - The history check of a correction then runs after the first pass of the solve instead of before it.
  - Each output entry of a gather is its own sum, so the extra columns should be bitwise equal to a separate product.
    Test it (T0); otherwise T2.
- Driver (P4.5): `fused_power=true` when the operator reports a single-pass `normal_matmat`, **only after** the
  evidence below. The operator reports it from its storage format alone, never from resident mode, so that results
  don't depend on the memory budget. In-memory inputs stay unfused.
- Target: 14 passes down to 7 for `reduce_kernel` at the defaults: one pass for the column means, then
  `iters + 1` fused passes. A correction is the same: one pass for `S' D`, then `iters + 1`. (Revised
  2026-12-24.) Unfused (CSC files, Lanczos): 14 down to 13.
  - `a1` needs the column means of the whole matrix, so `S a1` can't be a side output of the pass that
    computes them.
  - Six passes are possible by starting from a sketch of `S'` in the first pass, but that gives up half
    a power iteration: the worst 25k kernel sigma error goes from 5-9% to 9-10% (measured at oversampling 2).
  - Recover `T' Q = W R^-1` from `Y = Q R` (P4.5's `fused_power`), so that fused and unfused agree.

**Iteration count (from D6, 2026-12-25).** Oversampling is 10, with 5 iterations. 10 iterations bring every component
within 1% (`docs/svd_algorithm_benchmark.md`; 0.05% in the table above). Fused, that is 12 passes for `reduce_kernel`
(`iters + 2`), fewer than today's 14. Measure it here and propose the default to the user (T3).

**Evidence required before changing the default** (revised 2026-12-29):
- cells >= genes (`scale_200k`, and a synthetic): sigma relative error at most 1e-6 on the top k and subspace angles
  at most 1e-4 compared with unfused, from `tests/benchmark_backed_svd_algorithm.py`;
- cells < genes (`scale_25k`): fused and unfused start from different sides, so they agree only at Halko's own error
  level. Show instead that the fused sigma error against Lanczos is no larger than the unfused one, for every
  component;
- CSR and CSC files of the same matrix then differ at that level too (CSC stays unfused). Record it;
- downstream `run_action` on the P0 synthetic is T1, or record which decisions changed;
- wall time recorded.

**Docs:** update the `DECISIONS.md` wording to a "fixed `iters + 2` passes (fused, including the setup pass)" I/O model, with
the evidence and the CSC exception.

## P8.11 Resident mode and prefetch (T0)

**As built:** `open_backed_operator_for` has `resident=False` as its default; the solves pass `"auto"`. Dense files are never kept.
Prefetch saved more than 10% and is on by default.

**Evidence:**
- (Verified) I/O, decode and compute are serialized per chunk, and every pass reads the file again.
- (Measured, "Review") An in-memory product is 30 to 80 times faster than a backed pass at 25k.
- Decoded size at 12 bytes per nonzero: 0.8 GB at 25k (65M nonzeros), 6.2 GB at 200k (519M).

**Change:**
- **Resident mode:** `resident="auto" | True | False`.
  - The first pass keeps its decoded chunks (P8.8) instead of reusing the buffers. Later passes run the same kernels
    on the kept chunks, in the same order, and read nothing. Results are bitwise equal to streaming.
  - "auto" keeps them when the total decoded size is at most a budget. The size is known from `nnz` and the widths
    before the first read.
  - **Budget (decision 1, confirmed):** 25% of the memory limit by default, overridable. The limit is the smaller of physical RAM
    and the job's cgroup limit, and the budget is never more than half of the memory available now. Python computes
    it and passes bytes; C++ has no policy. 25% of physical RAM alone can exceed a SLURM job's limit.
  - "auto" applies to solves (`run_svd`, `reduce_kernel`, the corrections). One-pass consumers (column takes,
    specificity, row statistics) don't keep chunks.
  - It replaces the one-chunk cache (`load_chunk_cached_`) and its "partial cache" semantics
    (follow-ups section 1).
  - Halko's 7 fused passes become 1 read plus 6 in-memory passes. Lanczos gains more: 1 read instead of about 28.
- **Prefetch** (measured last, revised 2026-12-29): a 2-slot ring. One I/O thread reads chunk i+1, holding `H5Guard`
  only for the HDF5 calls, while the team decodes and multiplies chunk i. The I/O thread runs no OpenMP region: a
  second team would compete with the first (D22, and Finding 1 of the Linux checks). Deterministic block order and
  identical arithmetic, so T0. Keep it only if it saves at least 10% of a streamed `scale_200k` solve; otherwise
  record the numbers and leave it out.
- Expose them through `open_backed_operator_for(..., resident="auto", resident_budget_bytes=None)` and the
  `backed_resident` option of `run_svd`, `reduce_kernel` and the corrections.

**Tests:** results with and without resident mode (and prefetch) are T0. A memory test checks that the
resident budget is honored: over budget, "auto" streams and peak RSS stays at the streaming level. `close()` frees
the store (P8.6). The budget function is unit tested with fake limits.

## P8.12 Selective `takeColumnsSparse` for CSR files (T0)

**Evidence (Verified, 2026-12-29):**
- `takeColumnsSparse` on a CSR file (`backed_sparse_matrix_operator.cpp:1183-1233`) loads all `indices` and
  **all `data`** of every chunk through `load_chunk_cached_`.
- The dense-output path (`take_columns_dense_csr_`, `:737-1052`) already scans `indices` alone at the file's width,
  then reads the matched `data` by points or by slice (`kPointReadMaxBlockFraction = 0.05`,
  `kDirectSelectedRowLimit = 4096`).

**Change:**
- Split `take_columns_dense_csr_` into a scan, a read and a scatter (P8.14), and give the scatter a sparse output.
  `takeColumnsSparse` then uses the same scan and the same read rule.
- Re-measure the point-read threshold (not follow-up 4.10, which is about the subset reads of `h5ad_matrix_io.cpp`) once the decode rewrite has changed the cost of a full read.
  Preserve selector order and duplicates (safety boundary).

**Benchmark:** `tests/benchmark_backed_take_columns.py` for {1, 10, 100, 1000} columns on CSR and CSC, dense and
sparse output.

**Tests:** `tests/backed/test_backed_take_columns.py` is T0. `tests/test_guide_calling.py` passes unchanged
(`guide_calling.cpp:462, 506` use `takeColumnsSparse`).

## P8.13 Dense operator fixes (T0 / T2) - left out

**Left out of P8 on 2026-12-30 (user): a dense backed matrix is a rare case.** The limitation is documented
(`docs/api/io.md`, "Dense backed matrices are slow"; `context/DECISIONS.md`, "Dense backed matrices stay slow"). The
text below is kept for the case that it is needed after all.

**Evidence (Verified, 2026-12-29):** `backed_dense_matrix_operator.cpp`:
- `read_slab_` (`:132-160`) reads a slab row-major with conversion to double, then copies its transpose;
- row scaling is strided, and the transform runs by column after the transpose (`:162-198`);
- column takes read full slabs, and sparse output is built from the dense result;
- slab heights are not chunk-aligned, and the HDF5 chunk cache is the default;
- the header describes a slab cache that does not exist.

**Change:**
- Keep the row-major slab buffer and call BLAS `gemm` with transpose flags. No transpose copy.
- Read at the file's width; convert, scale and transform in one contiguous parallel pass by rows.
- Column-selective hyperslabs for takes.
- Slab height aligned to the dataset chunk height, and `H5Pset_chunk_cache` sized to the slab.
- Fused `normal_matmat` per slab (P8.10) and resident mode (P8.11), as for sparse files.
- `readSlab` (used by the dense specificity path, `specificity.cpp:716, 744`) stays, behind the same visitor.

**Tests:** `tests/backed/test_dense_backed.py` at T0, or T2 where gemm changes the summation order.

## P8.14 Structure: RAII, one reader layer, a pure block planner, a public visitor (T0)

**As built:** the visitor is `for_each_block(visitor, content)`. It takes a `BlockContent` (with values, or the pattern only) and no
`ExecutionPolicy`; the operator's own policy applies. There are two private readers, `SparseChunkReader` and `DenseSlabReader`.

**Evidence (Verified, 2026-12-29):**
- RAII handle types exist (`Handle<Closer>` in `_h5_utils.hpp`: `File`, `Group`, `Dataset`, `Space`, `Type`,
  `Attribute`, `Property`) and `h5ad_matrix_io.cpp` uses them. Only the two operators hold raw `hid_t` members, with
  hand-written move code and a `try`/`catch` in the constructor (follow-up 4.3). The public operator headers include
  `<hdf5.h>`.
- Duplicate readers in `h5ad_matrix_io.cpp` (`read_integer_1d` at `:203-234`, `read_1d_raw` and `read_1d_indices`
  near `:940-985`; follow-up 4.2).
- `take_columns_dense_csr_` is about 315 lines.
- The specificity walker is a `friend` of the operator (`specificity.cpp:310-341` uses `op.is_csr_`, `op.indptr_`,
  `op.next_block_end_`, `op.load_chunk_cached_` and `ensure_chunk_transformed_*`).
- Opening an operator calls `H5Fopen` 3 times: the probe in `createBackedOperator`, `inspect_matrix`, and the
  constructor.

**Change:**
- A private `ChunkReader` owns the file and dataset handles as RAII members and does every read under `H5Guard`.
  The operators hold it by pointer, so `<hdf5.h>` leaves the public headers and constructors cannot leak on
  exceptions.
- Every read helper lives in `_h5_utils.hpp`. `h5ad_matrix_io.cpp` uses them.
- One `H5Fopen` per operator; the internal handle is shared and never exposed to Python.
- `BlockPlanner`: a **pure** function from (orientation, `indptr` or shape, dtype widths, byte budget,
  fraction-of-cap) to a block list. No HDF5. Unit tested. It absorbs the P1.7 and P1.8 logic, and keeps a chunk below
  2^31 nonzeros when the decoded indices are `int32`. With the default settings it returns today's blocks.
- `for_each_block(const BlockVisitor&, const ExecutionPolicy&)`: a public visitor API over decoded
  `SparseView` blocks, with an index-only variant. The specificity walker and any other consumer (P7's backed
  `rmatmat_indicator`, and future CUDA streaming) use it. Remove the `friend`.
- Split `take_columns_dense_csr_` into a planner, a reader and a scatter (shared with P8.12).

**Tests:**
- C++ `BlockPlanner` unit tests: CSR and CSC budgets, empty rows, a single huge row, the 2^31 limit;
- the whole backed suite is T0;
- the build without HDF5 still compiles and passes.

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
- (2026-12-29) With resident mode, the number of passes no longer decides the wall time of a file that fits the
  budget. Halko's remaining argument there is the fixed cost, and Lanczos is the more accurate of the two. Measure
  both modes, since the default must also serve files that don't fit.

**Measure**, after slices C and D (E was left out, P8.13):
1. *Block size* {1, 4, 8, 16, 24}, on `scale_25k` and `scale_200k`, in memory (CSR and CSC) and backed. Record wall
   time, peak RSS, restarts, products and the sigma error against ARPACK. `block_size` is a C++ option only, so use a
   small benchmark program next to `bench_sparse_kernels.cpp`.
2. *Backed solver*: Lanczos at the best block size against fused Halko at 5 and 10 iterations (P8.10). Use 1, 4,
   8 and all threads, with resident mode on and off, for `run_svd` and `reduce_kernel`, on CSR and CSC files.

**Decide:**
- Change a default only if it is at least 10% faster at equal or better accuracy, or removes an accuracy problem at
  similar cost. This is the threshold `DECISIONS.md` already uses.
- Changing either default is T3 and needs the user's approval. Present the tables first.
- If the defaults stay, record the numbers and correct the wall-time argument in `DECISIONS.md`.

**Tests:** none if the defaults stay. Otherwise update `tests/test_svd_robustness.py`,
`tests/test_lanczos_svd_parity.py` and the affected goldens.

---

## Decisions (confirmed by the user, 2026-12-29)

The user chose the recommended option in all four. Each gets its `DECISIONS.md` entry in the slice where it lands.

| # | Decision | Chosen | Alternative (not chosen) |
|---|---|---|---|
| 1 | Resident mode for solves (P8.11) | On by default ("auto"), budget 25% of the memory limit and at most half of the available memory. A 200k-cell file then takes about 6 GB instead of a few hundred MB. | Opt-in: memory use stays as today, and so does most of the wall time. |
| 2 | Native persisted transform (P8.1) | `log1p` when the pseudocount is 1, as in memory. Stored values can change in the last digit (T3). | Leave it. The native engine then differs from the others by rounding (about 1e-14 relative for typical values, more for very small ones), and the new test covers the Python engine only. |
| 3 | CSC files and the fused pass (P8.10) | Unfused. Resident mode covers the files that fit. | Add the `A A'` path: a new operator method and a second fused driver path. |
| 4 | h5py's lock with a shared libhdf5 (P8.4) | A hook in the guard, taken per HDF5 section. | Hold `phil` in Python for the whole native call; or keep the GIL during HDF5 calls. |

Approved already: exact `log1p` (P8.1) and the fused pass (P8.10), both T3.
Come back to the user with tables before changing: Halko's iteration count (P8.10), the backed solver default and the
Lanczos block size (P8.15), and any result of the P8.9 gate that is not bitwise equal.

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

On the Linux server, build and write results under `/data` (`/` has 11 GB free). The "before" build is
`/data/actionet_pre_p8_check/work/venv_fix`.

## Acceptance

- Lazy transforms match persisted ones to 1e-12. Annotation honors `lazy_transform` (tested).
- Views and shape mismatches are rejected. Lock retries happen only on lock errors.
- Closed operators free memory and reject calls.
- HDF5 calls are serialized; the stress test passes.
- Backed products are bitwise equal to the in-memory kernels for every chunk size and thread count (P8.9 gate).
- The time of a streamed pass is recorded against the raw read and the "Review" table.
- Backed `reduce_kernel` pass count and wall time recorded (target 14 to 7 passes for CSR files with cells >= genes and 13 for other
  sparse files, with the default changed only after the P8.10 evidence). Dense files were part of the target and keep 14: P8.13 is left out.
- Resident speedups recorded, and prefetch kept or dropped with its numbers. Peak RSS is within budget.
- No backed region sizes its own team (libgomp rule). The block-size and backed-solver tables are recorded, and both
  defaults are confirmed or changed with the user's approval (P8.15).
- Goldens: T0, except the P8.1 transform (T3), non-canonical files (P8.7, T2), P8.13 where gemm changes the
  summation order (T2), and P8.10 fused Halko (T3).

## Docs and `DECISIONS.md`

- New entries: exact `log1p` lazy transform (and the native persisted one, decision 2); HDF5 serialization policy
  (decision 4); non-canonical backed files; resident mode and its budget (decision 1); fused backed
  Halko pass model (P8.10, replacing the "`2*(iters+1)` passes" wording, with the CSC exception); the backed solver
  default and the Lanczos block size, with their evidence (P8.15).
- `src/libactionet/context/DECISIONS.md`: the same entries where they concern the core.
- `plans/NATIVE_HDF5_BACKED_IO_CLEANUP_FOLLOWUPS.md`: mark 4.2 and 4.3 as addressed (4.10 stays open for P9). Record the
  RAII and reader consolidation.
- `src/libactionet/plans/GPU_BACKEND_PLAN.md`: name `BlockPlanner` and `for_each_block` as the
  streaming boundary for CUDA.
- User docs: the new `backed_resident` option, `BackedFileLockError`, and that views are rejected.
- `RESULTS.md`: one section per slice, with Verified and Reported labels.

## Risks

- **Exact `log1p` cost.** It runs on the team and, with resident mode, once per solve. If it's still measurable on
  dense inputs, a vectorized `log1p` (`libmvec` or SLEEF) may be needed. Keep `fastlog` only behind an explicit
  opt-in flag if maintainers insist; the default is exact.
- **The kernels' output mode** touches code that every in-memory product uses. The in-memory goldens and
  `test_sparse_kernels.cpp` must stay T0, and `bench_sparse_kernels.cpp` must show no slowdown.
- **Resident memory.** The budget must hold on shared machines. "auto" never exceeds it, and a failed allocation
  falls back to streaming.
- **Prefetch threading** with HDF5 must hold the global guard on the I/O thread only. Never call HDF5
  from OpenMP worker threads.
- **The outer lock** (decision 4) takes the GIL for a moment on each HDF5 section. Keep the order `phil`, then the
  mutex, everywhere, and never hold the mutex while waiting for the GIL.
- **Fused Halko accuracy** on ill-conditioned data. The evidence gate protects the default.
