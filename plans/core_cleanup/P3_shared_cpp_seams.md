# P3 - Shared C++ seams

**Repos:** both. New core headers, kernels and operators are in the submodule; marshalling and debug
bindings are in the parent.
**Depends on:**
- P1: the ACTION and network files are touched again here;
- P2: OpenMP and Armadillo configuration must be consistent in every TU, and the
  `actionet::get_max_threads()` helper must exist.

**Unblocks:** P4, P5, P6, P7, P8, and the later CUDA backend.
**Suggested topic branch:** `core-cleanup/p3-seams`, in both repos.

## Goal

Build the shared infrastructure that the module phases (P4-P8) all need, so that each of them does not
re-solve it:

1. one execution-policy object;
2. OpenMP loops that do not kill the interpreter on an exception and can be interrupted with Ctrl-C;
3. zero-copy views of numpy and scipy buffers;
4. a parallel sparse kernel library, which becomes the CPU *product backend*;
5. single-pass, low-copy marshalling across the Python/C++ boundary;
6. const-correct core entry points, so that aliasing numpy memory is safe.

This phase adds infrastructure and converts a small number of pilot call sites. The module phases
migrate their own call sites.

## Naming alignment with the GPU plans

`src/libactionet/plans/GPU_BACKEND_PLAN.md` ("Disk-backed GPU principle") and
`plans/GPU_BACKED_SVD_AGENT_LAUNCHPAD.md` ("Architecture target") define the randomized SVD driver over
a **product backend** (`Y = A X`, `Y = A^T X`, bounded chunk iteration, explicit host/device ownership).
They also state that GPU must *not* be built by wrapping CPU `MatrixOperator::matmat` and copying the
results.

In P3, `MatrixOperator` stays the **CPU** product-backend interface. The CUDA backend will be a sibling
interface with device-resident buffers. P3 only reserves the `ExecutionPolicy::backend` field and
documents the extension point.

## File ownership

| Slice | Files |
|---|---|
| A (policy + safe loops) | new `src/libactionet/include/core/execution_policy.hpp`, new `src/libactionet/include/core/parallel.hpp`, `src/libactionet/include/utils_internal/utils_parallel.hpp` (forwarders only), `src/libactionet/src/action/action_decomp.cpp` (loop wrapper only), `src/libactionet/src/network/build_network.cpp` (region wrappers only), new `src/actionet/bindings/wp_debug.cpp`, `src/actionet/bindings/_core.cpp` (exception translators) |
| B (views + marshalling) | new `src/libactionet/include/core/views.hpp`, new `src/libactionet/include/core/views_arma.hpp`, `src/actionet/bindings/wp_utils.h`, `src/actionet/bindings/wp_utils.cpp`, `src/actionet/bindings/wp_io.cpp` (`axis_selection_from_python` only), new `src/actionet/bindings/wp_to_dict.hpp` |
| C (kernels + operators) | new `src/libactionet/include/kernels/sparse_kernels.hpp`, new `src/libactionet/src/kernels/sparse_kernels.cpp`, `src/libactionet/include/decomposition/matrix_operator.hpp`, new `src/libactionet/src/decomposition/matrix_operator.cpp` (if needed), `src/libactionet/CMakeLists.txt` (source list), new `src/libactionet/tests/test_sparse_kernels.cpp`, new `src/libactionet/tests/bench_sparse_kernels.cpp` |
| D (const-correctness) | headers and sources of the functions listed in P3.7 (signature-level edits) |

Slices A, B and C can start in parallel. D can start in parallel too, but **B's aliasing path must not
be used by any consumer until D's signature for that consumer has landed**.

---

## P3.1 `ExecutionPolicy` (T0)

**Problem:**
- Thread count is passed as `int thread_no` with mixed semantics (0 = all, 1 = serial, >1 = cap), via
  `get_num_threads` (`utils_parallel.hpp:85-102`).
- Some functions ignore it (Reported: `mergeArchetypes`, `action_post.cpp:119,149`; local coreness is
  serial).
- There is no place to carry the deterministic mode, seed, memory budget, cancellation, or a future
  backend selection.

**Change:** add a dependency-free header, `include/core/execution_policy.hpp` (no Armadillo, so CUDA
TUs can include it later):

```cpp
namespace actionet {
enum class Backend : uint8_t { Cpu = 0 /* Cuda reserved */ };
class CancellationToken;  // core/parallel.hpp
struct ExecutionPolicy {
    int n_threads = 0;                 // 0 = all available (actionet::get_max_threads())
    Backend backend = Backend::Cpu;
    bool deterministic = false;        // results independent of n_threads where the kernel supports it
    uint64_t seed = 0;
    size_t memory_budget_bytes = 0;    // 0 = kernel default
    const CancellationToken* cancel = nullptr;
    int resolved_threads() const;      // nested-safe; replaces get_num_threads(_nested_safe)
};
ExecutionPolicy policy_from_thread_no(int thread_no);  // legacy shim
}
```

- `resolved_threads()` implements the current `get_num_threads_nested_safe` semantics, including the
  `OuterParallelRegionScope` guard.
- Existing `int thread_no` entry points stay as shims. New or migrated internal APIs take
  `const ExecutionPolicy&`.
- Python API: unchanged in P3. Bindings build the policy from `n_threads` / `thread_no`.

**Test (C++):** `resolved_threads()` matches `get_num_threads_nested_safe` for {0, 1, 2, hw+5} inside and
outside a parallel region.

## P3.2 Safe OpenMP loops and cooperative cancellation (T0)

**Problem:**
- An exception that escapes an OpenMP structured block calls `std::terminate`, which kills the Python
  process.
- Throwing sites inside regions (Reported):
  - `action_decomp.cpp:39` k-loop, through Armadillo bounds checks, LAPACK failures and `bad_alloc`;
  - `build_network.cpp:579-587, 616-680, 800-827` (hnswlib `addPoint`/`searchKnn` throw
    `std::runtime_error`).
- Long loops release the GIL and never check signals, so Ctrl-C does nothing.

**Change:** add `include/core/parallel.hpp`:

```cpp
class CancellationToken {
  public:
    explicit CancellationToken(std::function<bool()> poll = {}, std::chrono::milliseconds every = 200ms);
    bool requested() const noexcept;            // relaxed atomic load
    void poll_from_master() const;              // called only by omp thread 0; rate-limited
  private: mutable std::atomic<bool> flag_; ...
};
struct Cancelled : std::runtime_error { using runtime_error::runtime_error; };

template <class Body>  // Body: void(std::ptrdiff_t i)
void parallel_for_safe(std::ptrdiff_t begin, std::ptrdiff_t end, const ExecutionPolicy& pol,
                       Schedule sched, Body&& body);
```

**Semantics:**
- The first exception is captured in a `std::exception_ptr` under a `std::once_flag`. A shared atomic
  `stop` flag makes the remaining iterations skip their body. The exception is rethrown after the
  region.
- Cancellation:
  - thread 0 calls `poll_from_master()` at most every `every` ms;
  - if `poll()` returns true, `stop` is set and `Cancelled` is thrown after the region.
- `Schedule` is `{Static, Dynamic1, Guided}`, mapped to `schedule(runtime)` plus `omp_set_schedule`, or
  to three explicit pragma branches. Preserve P1.10's `dynamic,1` for ACTION.
- The core has no Python dependency. The *bindings* supply the poll function:
  ```cpp
  [] { py::gil_scoped_acquire g; return PyErr_CheckSignals() != 0; }
  ```
  - This is valid because the binding's calling thread is the OpenMP master thread, and the calling
    thread is normally Python's main thread, where signal handlers run.
  - On `Cancelled`, the binding re-raises the pending Python exception (`throw py::error_already_set()`),
    which surfaces as `KeyboardInterrupt`.
- Register a pybind11 exception translator for `actionet::Cancelled` in `_core.cpp`, as a fallback when
  there is no pending Python error.

**Pilot conversions in P3:**
- `action_decomp.cpp` k-loop (keep `schedule(dynamic,1)` and the descending order from P1.10);
- the three `build_network.cpp` regions.

Other regions move in their module phases.

**Tests:**
- C++ (`src/libactionet/tests/test_parallel_safe.cpp`): a body that throws at i=37 of 10,000 rethrows,
  and the process survives; a poll that returns true after N ms raises `Cancelled` within 2x the poll
  interval.
- Python (`tests/test_parallel_safety.py`, using `wp_debug.cpp` bindings in an always-built
  `_core._debug` submodule):
  - `_core._debug.throw_in_parallel(n_threads=8)` raises `RuntimeError`;
  - `_core._debug.spin_parallel(seconds=10)` plus a `threading.Timer(0.3, signal.raise_signal, (SIGINT,))`
    raises `KeyboardInterrupt` in under 1 s.

## P3.3 Zero-copy view types (T0)

**Change:** add `include/core/views.hpp` (dependency-free):

```cpp
enum class DType : uint8_t { F32, F64, I32, I64, U32, U64 };
struct DenseView  { void* data; DType dtype; int64_t rows, cols; int64_t rs, cs; /* strides in elements */ bool writable; };
enum class SparseFormat : uint8_t { CSR, CSC };
struct SparseView { SparseFormat fmt; int64_t rows, cols, nnz;
                    const void* indptr;  DType indptr_t;
                    const void* indices; DType index_t;
                    const void* values;  DType value_t;   // nullptr => implicit ones (index-only)
                    bool canonical; };   // sorted, no duplicates
```

Add `include/core/views_arma.hpp`, which includes Armadillo:
- `const arma::mat alias_const(const DenseView&)`: F-order f64 only, using
  `arma::mat(ptr, r, c, /*copy_aux_mem=*/false, /*strict=*/true)`.
- `OrientedDense alias_oriented(const DenseView&)`: C-order f64 is aliased as the transposed `c x r`
  matrix with `transposed=true`.
- `arma::mat materialize(const DenseView&, const ExecutionPolicy&)`: a single parallel conversion for
  other dtypes or strides.
- `SparseView view_of(const arma::sp_mat&)`: aliases Armadillo's CSC arrays (`col_ptrs`,
  `row_indices`, `values`, `uword`/`double`) with no copy. The `sp_mat` must stay alive and unmodified.
- `arma::sp_mat to_sp_mat(const SparseView&, const ExecutionPolicy&)`: see P3.5.

**Lifetime rule** (document it in the header and in `wp_utils.h`):
- the binding creates views *before* releasing the GIL;
- it holds `py::object` owners in a `Held<View>` struct for the duration of the call;
- inputs must not be mutated concurrently from other Python threads (the same rule as numpy and
  scipy C APIs).

Armadillo `SpMat` cannot alias external memory, so any consumer that needs `arma::sp_mat` pays exactly
one conversion. The long-term direction is that consumers take `SparseView` or `MatrixOperator`.

## P3.4 Parallel sparse kernel library: the CPU product backend (T2; T0 in deterministic mode across thread counts)

**Problem (Reported, consistent across three audits):**
- Armadillo's `sp_mat * mat` and `sp_mat.t() * mat` are serial for the shapes used here.
- They dominate in-memory sparse Halko/IRLB (`svd_halko.cpp`, `svd_irbla.cpp`), batch orthogonalization
  (`orthogonalization.cpp`, `S.t()*design`), and diffusion (`utils_matrix.cpp:11-28` does d SpMVs).
- The in-memory sparse operators in `include/decomposition/matrix_operator.hpp:97-108` just forward to
  Armadillo. They are **not dead**: `orthogonalization.cpp:164-165, 230` uses them.

**Change:** add `include/kernels/sparse_kernels.hpp` and `src/kernels/sparse_kernels.cpp`. The kernels
are templated over index type {i32, i64}, value type {f32, f64} and format {CSR, CSC}, with explicit
instantiations. Inputs are `SparseView` and `DenseView` (or `arma::mat`). Accumulation is always in f64.

| Op | Meaning | Strategy |
|---|---|---|
| `spmm(A, X, Y)` | `Y = A X` | CSR: row-parallel gather (deterministic). CSC: scatter (see `spmm_t` for CSR). |
| `spmm_t(A, X, Y)` | `Y = A^T X` | CSR: scatter with per-thread accumulators (`cols x k` doubles each), reduced in fixed thread order. If `threads * cols * k * 8 > memory_budget`, fall back to column tiles of X. In deterministic mode, use a cached transposed index (one `nnz` int array plus a permutation) and gather. CSC: column-parallel gather. |
| `spmv`, `spmv_t` | k = 1 | Specializations. |
| `group_sum(A, labels, n_levels, axis)` | per-group sums | Feeds P7 `rmatmat_indicator` and grouped stats. |
| `row_sums`, `col_sums`, `row_sum_sq`, `col_sum_sq` | | Unify with the existing row-sum-sq kernel (`tests/test_sparse_row_sum_sq.py`). |
| Optional value transform | `f(v)` applied on load | Hook for lazy-transform chunks (P8). Defaults to identity. |

`MatrixOperator` changes (`matrix_operator.hpp`):
- Add a virtual, default-implemented
  `normal_matmat(const arma::mat& P, arma::mat& Y, arma::mat& Z)`, with `Y = A P` and `Z = A^T Y`. The
  default calls `matmat` then `rmatmat`. Backed operators override it with a fused single pass (P8).
  The Halko driver uses it (P4).
- Re-implement `SparseMatrixOperator` on the kernels:
  - constructors from `const arma::sp_mat&` (aliased through `view_of`, keeping R and orthogonalization
    working) and from `SparseView` (CSR or CSC, no conversion);
  - it carries an `ExecutionPolicy`.
- `DenseMatrixOperator`:
  - accept an `OrientedDense` and call BLAS `gemm` with the right transpose flags, so C-order input is
    never transposed into a copy;
  - BLAS threading stays as configured (P2.7).
- Update the header comment at `matrix_operator.hpp:6-22` (the "threaded matvec would require careful
  coordination with the GIL" note): kernels run with the GIL released, on views whose owners are held.

**Tests:**
- `src/libactionet/tests/test_sparse_kernels.cpp`: every type and format combination against Armadillo
  at `rtol=1e-12` (f64) or `1e-5` (f32 values with f64 accumulation); empty rows and columns; nnz = 0;
  k ∈ {1, 2, 31, 128}; deterministic mode bitwise identical for n_threads ∈ {1, 2, 7, 16}; the
  memory-budget fallback path.
- `tests/core_cleanup`: the operator-based goldens (`reduce_kernel`, batch orthogonalization) stay
  within T2.

**Benchmark** (`src/libactionet/tests/bench_sparse_kernels.cpp`, plus a row in `RESULTS.md`):
- shapes 200k x 30k with 1e8 nnz, and 1M x 30k with 5e8 nnz if memory allows; k ∈ {1, 30, 60, 128};
- targets: at least 0.6 x threads speedup over Armadillo for k ≥ 30 at 16 threads, and at least 50% of
  measured STREAM bandwidth for `spmm`.

## P3.5 Boundary marshalling (T0)

**Evidence:**
- (Verified) `wp_utils.cpp:150-165` `numpy_to_arma_mat`: `py::array_t<double, c_style|forcecast>`
  forces a C-order copy for F-order input, then aliases it and calls `tmp.t()`, which is a second copy
  and a transpose.
- (Verified) `wp_utils.cpp:168-224` `scipy_to_arma_sparse`:
  - calls `tocsc()`, a scipy copy, even though AnnData usually stores CSR;
  - uses `forcecast` to `ssize_t` for the index arrays, a copy for int32 input;
  - copies element by element into the Armadillo arrays;
  - calls `sp_mat(..., /*sort_locations=*/false)`, whose sixth parameter is actually `check_for_zeros`
    (`armadillo_bits/SpMat_bones.hpp:104`);
  - the comment says AnnData is "typically CSC", which is wrong.

  That is 4-5 copies per sparse input, while holding the GIL.
- (Reported) `svd.py:322-324` calls `tocsr()` just before the binding calls `tocsc()`.
- (Verified) `wp_utils.cpp:226-242` `arma_mat_to_numpy` copies with memcpy; `:255-280`
  `arma_mat_to_numpy_c` does a tiled transpose copy.
- (Verified) `wp_utils.cpp:337-347` `pack_reduction_field` copies.
- (Reported) `csr_graph_to_scipy` (`:116-148`, `:301-314`) widens float32 graph weights to float64.

**Change:**
1. **Dense ingest.** `held_dense(py::handle, const char* name)` returns `Held<DenseView>`:
   - F-contiguous f64: alias;
   - C-contiguous f64: oriented alias;
   - anything else: one `materialize`.

   Callers needing `const arma::mat&` use `alias_const` or `alias_oriented`. Callers needing an owned,
   mutable `arma::mat` call `materialize`. **Aliasing is allowed only into const-taking functions**
   (P3.7).
2. **Sparse ingest.** `held_sparse(py::handle)` returns `Held<SparseView>` with native dtypes and no
   copy.
   - When scipy's `has_canonical_format` is false (or unknown for the input), canonicalize in C++ into
     an owned buffer: parallel per-row sort, then a duplicate-sum. That matches what scipy does, so
     duplicate handling is unchanged.
   - When a consumer still needs `arma::sp_mat`, `to_sp_mat(view)` makes exactly one pass with the GIL
     released:
     - CSR to CSC is a parallel two-pass counting transpose: per-thread column histograms, prefix sum,
       scatter;
     - CSC to CSC is a parallel widening copy straight into the `sp_mat` storage, via
       `mem_resize`/`access::rw`, or `sp_mat(rowind, colptr, values, n_rows, n_cols, false)` with
       pre-widened `uvec`s if direct storage access proves fragile.
   - Fix the two wrong comments.
3. **Returns.**
   - Large outputs are moved into a heap `arma::mat` owned by a `py::capsule`, and returned as an
     F-order `py::array` view with no copy.
   - Audit every caller of `arma_mat_to_numpy_c` (`rg -n arma_mat_to_numpy_c src/actionet/bindings`).
     Where Python only needs an array, return F-order. Where C-order is required downstream (a binding
     that takes `c_style`), switch that binding to `held_dense` instead.
   - `pack_reduction_field` moves its contents instead of copying.
   - `csr_graph_to_scipy` takes a `value_dtype` parameter (default float64, the current behavior). P6
     decides whether to switch to float32 (T3).
4. **`to_dict` traits.** Add `wp_to_dict.hpp` with `template <class T> struct ToDict` specializations for
   `KernelReductionResult`, `SVDResult`, `ResACTION`, the specificity results, the grouped-stats results
   and the orthogonalization results. These replace the duplicated dict builders (Reported: specificity
   x8, SVD x3, orthogonalize x6, grouped stats x9; recount with `rg -n 'py::dict' src/actionet/bindings`).
   Key names and dtypes must stay identical (T0), checked against P0 goldens and the existing tests.
5. **One integer converter.** Merge `axis_selection_from_python` (`wp_io.cpp:142`) and
   `int_array_to_uvec` (`wp_utils.h:78-100`) into
   `index_array(py::handle, name, bound, IndexOpts{allow_negative=false, require_sorted=false, allow_duplicates=true})`.
   It must be stride-safe (it builds on P1.6) and preserve order, which is the ordered-selector
   safety boundary.
6. **GIL rule.**
   - Build every view and convert every Python object first.
   - Then `py::gil_scoped_release` around the compute.
   - Then reacquire to build the outputs.

   Document this at the top of `wp_utils.h`, and list any binding that still computes while holding
   the GIL in this file's Results section.

**Instrumentation:** add a debug-only counter of bytes copied by the marshalling helpers, exposed as
`_core._debug.marshal_stats()` and reset per call. Tests use it to assert the copy budget.

**Tests (`tests/test_marshalling.py`):**
- round trips through `_core._debug.echo_dense` and `echo_sparse` for F/C order, f32/f64, i32/i64
  indices, non-canonical CSR/CSC (duplicates, unsorted), strided dense, empty shapes, and nnz = 0;
- copy-budget assertions: F-order f64 means 0 copies; canonical CSR into `to_sp_mat` means one pass;
- dict-key parity for every `ToDict` result type against the current outputs.

## P3.6 Exception translation and diagnostics (T0)

- Map `actionet::Cancelled` to `KeyboardInterrupt` (fallback), `std::invalid_argument` to `ValueError`
  (the pybind11 default), and `std::bad_alloc` to `MemoryError` (the pybind11 default).
- Add one helper, `throw_if(cond, fmt, ...)`, for argument validation in the core, so validation is not
  done with `assert` (Reported: `utils_active_set.cpp:193, 445`; that fix belongs to P5).

## P3.7 Const-correct core entry points (T0)

**Evidence (Verified): entry points that take non-const references to inputs they don't mutate, or
whose mutation isn't documented:**
- `visualization/layout_network.hpp:39, 54`: `layoutNetwork(arma::sp_mat& G, arma::mat& initial_coordinates, ...)`
- `visualization/uwot_actionet.hpp:20`: `optimize_layout_uwot(arma::sp_mat& G, arma::mat& initial_coordinates, ...)`
  (glue only)
- `network/network_measures.hpp:13, 20`: `computeCoreness(arma::sp_mat& G)`,
  `computeArchetypeCentrality(arma::sp_mat& G, ...)`
- `annotation/marker_stats.hpp:26, 42`:
  `computeFeatureStats(const arma::sp_mat& G, arma::sp_mat& S, arma::sp_mat& X, ...)`,
  `computeFeatureStatsVision(...)`
- `decomposition/orthogonalization.hpp:34, 47`:
  `orthogonalizeBatchEffect(T& S, arma::field<arma::mat>& reduction_results, ...)`,
  `orthogonalizeBasal(T& S, ...)`
- `action/reduce_kernel.hpp:132`: `reduceKernel(T& S, int k, ...)`
- `tools/mwm.hpp:13`: `MWM_hungarian(arma::mat& G)`
- `tools/matrix_transform.hpp:31, 55`: `normalizeGraph(arma::sp_mat& G, ...)` mutates in place by design.
  Keep it, and add `normalizedGraph(const arma::sp_mat&, ...)`, which returns a new matrix, for callers
  that alias.

**Change:**
- Make the parameters `const` wherever the body doesn't write to them.
- Where the body does write (check each with the compiler: make it const and see what fails), either
  copy internally or document the in-place contract and make the binding pass an owned copy.
- R shims are unaffected, since non-const arguments bind to const references.
- Record each function's final contract in this file's Results section.

**Test:** compiles. Goldens are T0. Add a regression check that a numpy input is unchanged after the
call, using `np.shares_memory` plus a checksum, for the aliased consumers.

---

## Pilot consumers in P3 (no others)

- `parallel_for_safe` in `action_decomp.cpp` and `build_network.cpp` (P3.2).
- The in-memory `SparseMatrixOperator` on the kernels, used through the existing operator call sites in
  `orthogonalization.cpp`, with no API change (P3.4).
- Marshalling helpers used by the *existing* conversion functions. `scipy_to_arma_sparse` becomes
  `to_sp_mat(held_sparse(obj))`, so every current binding benefits without a call-site change (P3.5).

Everything else is migrated by its module phase: P4 SVD/Halko, P5 ACTION I/O, P6 graph consumers, P7
orthogonalization core, P8 backed operators.

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"
pytest tests/test_marshalling.py tests/test_parallel_safety.py -q
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j \
  && ctest --test-dir build --output-on-failure)
./src/libactionet/build/tests/bench_sparse_kernels --threads 1,4,8,16
python tests/core_cleanup/perf_baseline.py --steps reduce_kernel,batch_correction --datasets scale_200k
```

## Acceptance

- All existing tests pass. Goldens are T0, except operator-based steps, which are T2 (summation order
  in the new kernels).
- An exception in a pilot parallel region surfaces as a Python exception, and Ctrl-C interrupts
  `run_action` and `build_network` within about 1 s.
- Copy budget: F-order f64 dense input has 0 copies; canonical CSR into `sp_mat` takes one pass, down
  from 4-5.
- Kernel speedups recorded. `reduce_kernel` and batch orthogonalization in-memory wall-time deltas
  recorded in `RESULTS.md`.

## Docs and `DECISIONS.md`

- `DECISIONS.md`:
  - a new "Execution policy and parallel safety" entry: one policy object, exception capture, the
    cancellation contract, and the deterministic-mode meaning;
  - record the boundary rule (views plus held owners, the GIL rule, alias only into const consumers).
- `context/PROJECT_CONTEXT.md` architecture section: add the kernels/views/policy layer.
- `src/libactionet/plans/GPU_BACKEND_PLAN.md`: add a short "Seams available" note pointing at
  `ExecutionPolicy::backend`, `normal_matmat`, the views, and the kernel library's role as the CPU
  product backend.

## Risks

- **Direct `sp_mat` storage writes.** Armadillo's internal layout can change between versions. Wrap them
  in one function and test them against the batch constructor. If they prove fragile, use the batch
  constructor path.
- **Per-thread accumulators in `spmm_t`** use `threads * cols * k * 8` bytes. The budget fallback must
  be tested. The default budget is 25% of `memory_budget_bytes`, or 1 GiB.
- **Cancellation polling** reacquires the GIL from thread 0. If a caller invoked the binding from a
  non-main Python thread, `PyErr_CheckSignals` is a no-op. Document this; it's acceptable.
- **Scope creep.** Do not migrate module call sites here, beyond the pilots.
