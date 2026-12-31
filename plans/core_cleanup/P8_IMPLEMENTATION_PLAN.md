# P8 implementation plan: backed compute operators

**Status (2026-12-30):** slices A, B, C, D (D1, D2, D3) and F (column takes) are done and committed; results in
[RESULTS.md](RESULTS.md). Slice E is left out. G (solver defaults) is measured and decided: no default changes. The closing Linux checks ran:
[linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md). Afterwards: faster backed
normalization ([P8_NORMALIZE_SPEEDUP_PLAN.md](P8_NORMALIZE_SPEEDUP_PLAN.md), slices 1 to 3), and tests with Clang, MKL, `-march=native` and
`actionet-r`, and an audit with fixes ([RESULTS.md](RESULTS.md), "Audit after P8"). Checked on macOS ([P8_MACOS_RESULTS.md](P8_MACOS_RESULTS.md)). Merged into `dev-core-cleanup` on 2026-12-31. CI: [linux_mkl/P8_LINUX_RESULTS.md](linux_mkl/P8_LINUX_RESULTS.md), "Still open".
**Spec:** [P8_backed_compute_operators.md](P8_backed_compute_operators.md), reviewed on 2026-12-29. This file gives the
order of work, the commits, the gates and the points where the work stops for the user. The spec holds the evidence and
the details of each item.
**Base:** `dev-core-cleanup` at `113020e`, libactionet `d4a30cf`.

## Rules

- Topic branch `core-cleanup/p8-backed-ops` in both repos. No push, and no merge into `dev-core-cleanup`, without the
  user's approval.
- C++ changes go into the submodule. Each slice is one libactionet commit and one parent commit that bumps the pointer.
- Nothing under `extern/` is edited. `fastapprox` is removed as a whole, through `vendor/vendored.toml`.
- A T3 change lands together with its `DECISIONS.md` entry. A result outside its tier stops the slice.
- On the Linux server, builds and results go under `/data/actionet_p8_check/` (`/` has 11 GB free).

## Decisions (confirmed by the user, 2026-12-29)

Details and the alternatives are in the spec, "Decisions".

| # | Decision | Chosen | Used in |
|---|---|---|---|
| 1 | Resident mode for solves | On by default ("auto") within a memory budget | slice D1 |
| 2 | Native persisted transform uses `log1p` at pseudocount 1 | Yes (T3, last digit) | slice A |
| 3 | CSC files and the fused pass | Unfused | slice D2 |
| 4 | h5py's lock when libhdf5 is shared | A hook in the guard, per HDF5 section | slice B |

## Step 0: setup

1. Create the topic branches. Build the base in `/data/actionet_p8_check/work` (pip environment, as `venv_fix`), and a
   second, conda-forge environment where h5py and `_core` share one libhdf5.
2. Write `tests/backed/reference_products.py`: for small CSR, CSC and dense files and for `scale_25k`, it stores the
   SHA-256 of `matmat`, `rmatmat`, `rmatmat_indicator`, `rowStats` and column takes, for 1, 8 and 40 columns, several
   chunk sizes and 1, 8 and 48 threads. Run it on the base build.
3. Record the "before" numbers that the pre-P8 check lacks: one pass (time, system time, page faults), a transformed
   pass, column takes, peak RSS.

## Slices

### A. Correctness and lifecycle (P8.1, P8.2, P8.3, P8.5, P8.6)

Work:
- `lazy_transform.hpp` with the exact transform; both operators call it, on the team. With decision 2, the native
  `transform_value` calls it too.
- Remove `fastapprox` (directory, `vendored.toml` entry, header includes). Its notice is in
  `src/libactionet/vendor/notices/fastapprox.txt`; `_hnsw_jensen_shannon.hpp`, which uses its `fasterlog2` formula, names it.
- `operator.py`: reject views; check `op.shape == adata.shape`; retry only on `BackedFileLockError` (and the EAGAIN
  fragments).
- C++: `FileLockError` from the HDF5 error stack of the failed open; other failures carry HDF5's message.
- `close()` frees everything; calls on a closed operator raise `ValueError`. Remove both `py::init` bindings.
- `annotate_cells(method="vision")` passes `n_threads`.

Tests: new `tests/backed/test_lazy_transform_exact.py`; view, shape and retry cases in
`test_backed_open_operator.py`; the annotation parity cases; closed-operator and RSS cases; the four simulated lock
errors and the fake operators updated; the three `fastlog` tolerances tightened to 1e-12.

Exit: the full suite passes. Untransformed reference hashes are unchanged (T0). Transformed results changed as
expected (T3): record the largest change. `DECISIONS.md` entry for exact `log1p`. Re-run step 0.2 for the transformed
cases; they are the reference for slice C.

### B. HDF5 layer (P8.4, P8.14 in part)

Work:
- `h5_guard.hpp`: the recursive mutex, `H5Guard`, and the optional outer lock. Every HDF5 section of libactionet takes
  the guard.
- `ChunkReader` (private) owns the handles as RAII members. `<hdf5.h>` leaves the public operator headers. One
  `H5Fopen` per operator.
- One set of 1-D readers in `_h5_utils.hpp`; `h5ad_matrix_io.cpp` uses them.
- Binding and `_hdf5_runtime.py`: install the outer lock on `h5py._objects.phil` when one libhdf5 is shared.

Tests: the opt-in stress test (4 threads, 2 operators, h5py reads, 30 s) in both environments; the lock-order unit
test; a constructor that throws leaks no handle (open-object count); the build without HDF5.

Exit: reference hashes unchanged (T0). `DECISIONS.md` entry for the serialization policy. Follow-ups 4.2 and 4.3
marked.

### C. Decode, planner, kernels (P8.7, P8.8, P8.9, P8.14)

Work, in this order, with the suite passing after each:
1. `BlockPlanner` (pure) with C++ unit tests. It returns today's blocks at the default settings.
2. Kernel output mode for `spmm`, `spmm_t` and `group_sum`: write into a row range, or add to the output in index
   order. C++ tests against the plain kernels; `bench_sparse_kernels` shows no slowdown in memory.
3. Decode: reused buffers, native-width reads, one parallel pass (bounds, sortedness, canonicalization, `int32`
   indices, transform). Index-only loads.
4. Products, `rmatmat_indicator` and `rowStats` on the decoded chunks through the kernels.
5. `for_each_block`; the specificity walker uses it and the `friend` goes.
6. Team rule in every remaining backed region. `cancellation_point()` per chunk. Backed specificity, `vision`,
   marker statistics, guide calling and column takes run through `interruptible()`.

Tests: the bitwise gate as a permanent test; non-canonical fixtures; index and value dtype fixtures; corrupt-index
errors; Ctrl-C within one chunk; `test_memory_regression.py`.

**Gate:** every reference hash of step 0.2 is unchanged, and backed products equal the in-memory kernels bitwise, for
every chunk size and thread count. If a case is not bitwise equal, stop and report it.

Exit: pass time, system time and page faults recorded at 25k and 200k, at 1, 8 and 48 threads, with the share of
reading, decoding and products. Target: a pass with a one-column product takes at most 1.5 times the raw read
(0.35 s at 25k, against 1.65 s today).

### D. Fewer reads (P8.10, P8.11)

**D1. Resident mode.** The chunk store, the budget function in Python, the `backed_resident` option of `run_svd`,
`reduce_kernel` and the corrections. Tests: bitwise equal to streaming; the budget is honored; `close()` frees the
store. Record the wall time and peak RSS of Halko and Lanczos at 25k and 200k, resident on and off.

**D2. Fused pass and side products.** `normal_matmat` in one pass for CSR and dense files; `SideProductOperator` in
`reduce_kernel` and the corrections; `fused_power` when the operator reports a single-pass `normal_matmat`. Tests:
pass counts (7 fused, 13 unfused for `reduce_kernel` at the defaults); side columns bitwise equal to a separate
product.

**Gate (P8.10 evidence):** fused against unfused at 1e-6 where cells >= genes; fused error against Lanczos no larger
than unfused where cells < genes; `run_action` on the P0 synthetic at T1. If it passes, the fused default lands with
its `DECISIONS.md` entry and regenerated goldens (T3, approved). If not, `fused_power` stays off and the numbers go
to the user. The iteration count (5 or 10) is **not** changed here: the table goes to the user with slice G.

**D3. Prefetch.** Implement the 2-slot ring on a streamed solve and measure `scale_200k`. Keep it at a saving of 10%
or more; otherwise remove it and record the numbers.

### E. Dense operator (P8.13) - left out

**Left out on 2026-12-30 (user): dense backed matrices are rare; the limitation is documented instead.** The plan was:

No transposed copy, native-width reads, one contiguous parallel pass for scaling and transform, chunk-aligned slabs
with a sized chunk cache, column-only reads for takes, fused pass and resident mode as for sparse files. Tests:
`test_dense_backed.py` at T0, or T2 where `gemm` changes the summation order (list the cases). It can run in parallel
with D.

### F. Column takes (P8.12)

Split `take_columns_dense_csr_` into scan, read and scatter; sparse output uses the same scan. Re-measure the
point-read threshold. Tests: `test_backed_take_columns.py` and `test_guide_calling.py` at T0; the benchmark for 1, 10,
100 and 1000 columns, dense and sparse output.

**Status (2026-12-30):** done. The 5% limit for point reads stays for contiguous data and is 50% of the chunks, with a limit
on the number of points, for chunked data; tables in `RESULTS.md`, "Slice F".

### G. Solver defaults (P8.15, and the iteration count of P8.10)

Measure the Lanczos block sizes {1, 4, 8, 16, 24} and Lanczos against fused Halko at 5 and 10 iterations, at 1, 4, 8
and 48 threads, resident on and off, CSR and CSC, 25k and 200k. **Stop:** bring the tables to the user. A default
changes only with approval (T3); otherwise record the numbers and correct the wall-time argument in `DECISIONS.md`.

**Status (2026-12-30):** done. The user decided to keep all three defaults (backed Halko, Lanczos `b = 8`, Halko with 5
iterations); tables in `RESULTS.md`, "Slice G".

## After every slice

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
ACTIONET_BACKED_IO_ENGINE=native pytest tests/backed -q
ACTIONET_BACKED_IO_ENGINE=python pytest tests/backed -q
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure)
python tests/backed/reference_products.py --compare REFERENCE.json   # written before the change with --write, on the same machine
```

Plus the build without HDF5, and a section in `RESULTS.md` with Verified and Reported labels.

## At the end

- Benchmarks of the spec's "Validation" on the Linux server; results in `linux_mkl/P8_LINUX_RESULTS.md`.
- The same timings on the Mac (M4 Pro), and CI on both engines. These need the user's machine or a push.
- Docs: both `DECISIONS.md` files, the I/O user docs (`backed_resident`, `BackedFileLockError`, views), the follow-ups
  file, the GPU plan, `X_decisions_docs_r_coordination.md`, `README.md` status, and the spec's status line.

## Where the work stops for the user

1. Before slice A: approval of this plan (decisions 1 to 4 are confirmed).
2. Slice C gate, if a product is not bitwise equal.
3. Slice D2 gate, if the fused evidence fails.
4. Slice G: the tables, before any default changes (Halko's iteration count, the backed solver, the Lanczos block
   size).
5. Before any push or merge.

## What to expect

From the review's measurements; estimates, not results.

| | Today | After C | After D |
|---|---:|---:|---:|
| One streamed pass at 25k, 48 threads | 1.65 s | about 0.5 s | the same |
| A later pass of a solve, file within the budget | 1.65 s | about 0.5 s | 0.02-0.05 s (in memory) |
| Reads per `reduce_kernel`, Halko, CSR | 14 | 14 | 7 streamed, 1 resident |
| Reads per `reduce_kernel`, Lanczos | about 30 | about 30 | about 29 streamed, 1 resident |
| Peak decode memory per nonzero | 48 bytes | 24 bytes or less | 12 bytes kept when resident |

## Not in this phase

- View selectors composed into operators (P8.3 rejects views).
- The `A A'` fused path for CSC files (decision 3).
- Backed subset, read and persist (P9), the GPU backend, and the merge into `dev`.
