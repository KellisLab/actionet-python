# P3 - Shared C++ seams

**Status (2026-12-28):** complete, checked on Linux and in R, in `dev`.

**Repos:** both. New core headers, kernels and operators are in the submodule; marshalling and debug
bindings are in the parent.
**Depends on:**
- P1: the ACTION and network files are touched again here;
- P2: OpenMP and Armadillo configuration must be consistent in every TU, and the
  `actionet::get_max_threads()` helper must exist.

**Unblocks:** P4, P5, P6, P7, P8, and the later CUDA backend.
**Suggested topic branch:** `core-cleanup/p3-seams`, in both repos.

## Decisions (2026-12-07)

- **Hybrid cancellation.** `ExecutionPolicy::cancel` is the primary path. A thread-local bridge,
  installed by the bindings, covers entry points that don't take a policy yet (P3.2). The bridge is
  temporary: explicit policy passing replaces it, one entry point at a time.
- **hnswlib runtime SIMD dispatch** (the P2.11 candidate) moved to P6 (P6.13). P3 does not touch the
  distance kernels.
- **Gather kernels are the primary strategy** for all four sparse-dense products (P3.4). Scatter with
  per-thread accumulators is only a fallback.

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
| A (policy + safe loops) | new `src/libactionet/include/core/execution_policy.hpp`, new `src/libactionet/include/core/parallel.hpp`, `src/libactionet/include/utils_internal/utils_parallel.hpp` (forwarders only), `src/libactionet/src/action/action_decomp.cpp` (loop wrapper only), `src/libactionet/src/action/aa.cpp` (one cancellation point only), `src/libactionet/src/network/build_network.cpp` (region guards only), `src/actionet/bindings/wp_utils.h` (`interruptible()` only), `src/actionet/bindings/wp_action.cpp` and `wp_network.cpp` (`decomp_action`, `run_action`, `build_network` wrappers only), new `src/actionet/bindings/wp_debug.cpp`, `src/actionet/bindings/_core.cpp` (exception translators), new `src/libactionet/tests/test_parallel_safe.cpp`, new `tests/test_parallel_safety.py` |
| B (views + marshalling) | new `src/libactionet/include/core/views.hpp`, new `src/libactionet/include/core/views_arma.hpp`, `src/actionet/bindings/wp_utils.h`, `src/actionet/bindings/wp_utils.cpp`, `src/actionet/bindings/wp_io.cpp` (`axis_selection_from_python` only), new `src/actionet/bindings/wp_to_dict.hpp`, the dict-builder regions of the other `wp_*.cpp` files, new `tests/test_marshalling.py` |
| C (kernels + operators) | new `src/libactionet/include/kernels/sparse_kernels.hpp`, new `src/libactionet/src/kernels/sparse_kernels.cpp`, `src/libactionet/include/decomposition/matrix_operator.hpp`, new `src/libactionet/src/decomposition/matrix_operator.cpp` (if needed), `src/libactionet/CMakeLists.txt` (source list or glob; R builds through it too), new `src/libactionet/tests/test_sparse_kernels.cpp`, new `src/libactionet/tests/bench_sparse_kernels.cpp` |
| D (const-correctness) | headers and sources of the functions listed in P3.7 (signature-level edits) |

Slices A, B and C can start in parallel. D can start in parallel too, but **B's aliasing path must not
be used by any consumer until D's signature for that consumer has landed**.

---

## P3.1 `ExecutionPolicy` (T0)

**Problem:**
- Thread count is passed as `int thread_no` with mixed semantics (0 = all, 1 = serial, >1 = cap), via
  `get_num_threads(max_threads, thread_no)` and `get_num_threads_nested_safe` (`utils_parallel.hpp:48-78`).
- Some functions ignore it (Verified: `mergeArchetypes`, `action_post.cpp:119, 149`; local coreness
  is serial). Those fixes belong to P5.3 and P6.4. P3 only provides the policy.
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
    const CancellationToken* cancel = nullptr;  // explicit token; wins over the thread-local bridge (P3.2)
    int resolved_threads() const;          // nested-safe; replaces get_num_threads_nested_safe
    int resolved_threads(int cap) const;   // also capped at `cap` (for example k_tot)
};
ExecutionPolicy policy_from_thread_no(int thread_no);  // legacy shim
}
```

- `resolved_threads()` implements the current `get_num_threads_nested_safe` semantics, including the
  `OuterParallelRegionScope` guard. `resolved_threads(cap)` covers today's
  `get_num_threads(k_tot, thread_no)` calls.
- Existing `int thread_no` entry points stay as shims. New or migrated internal APIs take
  `const ExecutionPolicy&`.
- Python API: unchanged in P3. Bindings build the policy from `n_threads` / `thread_no`.

**Test (C++):** `resolved_threads()` and `resolved_threads(cap)` match `get_num_threads_nested_safe` for
n_threads {0, 1, 2, hw+5} and caps {1, 3, hw+5}, inside and outside a parallel region.

## P3.2 Safe OpenMP loops and cooperative cancellation (T0)

**Problem:**
- An exception that escapes an OpenMP structured block calls `std::terminate`, which kills the Python
  process.
- Throwing sites inside regions (Reported; lines re-checked on 2026-12-07):
  - `action_decomp.cpp:46` k-loop, through Armadillo bounds checks, LAPACK failures and `bad_alloc`;
  - `build_network.cpp` has four regions, at about lines 578 and 610 (k*nn build and query) and 770 and
    795 (kNN build and query). hnswlib `addPoint`/`searchKnn` throw `std::runtime_error`.
- Long loops release the GIL and never check signals, so Ctrl-C does nothing.

**Change:** add `include/core/parallel.hpp`:

```cpp
class CancellationToken {
  public:
    explicit CancellationToken(std::function<bool()> poll = {}, std::chrono::milliseconds every = 200ms);
    bool requested() const noexcept;     // relaxed atomic load
    void poll_if_owner() const;          // no-op unless called on the owner thread; rate-limited
  private: std::thread::id owner_; mutable std::atomic<bool> flag_; ...  // owner_ captured at construction
};
struct Cancelled : std::runtime_error { using runtime_error::runtime_error; };
class CancellationScope;    // RAII; installs a thread-local token for entry points without a policy

class ParallelGuard {       // used inside an existing `omp parallel` region
  public:
    explicit ParallelGuard(const ExecutionPolicy& pol);   // explicit pol.cancel wins over the scope
    struct Worker { explicit Worker(ParallelGuard&); ~Worker(); };  // RAII thread-local install/restore
    template <class F> void run(F&& f) noexcept;  // skips f once stopped; captures the first exception
    void owner_wait();      // the owner polls until every other thread has left the loop
    void rethrow();         // after the region: the captured exception, else Cancelled if requested
};

struct Schedule { enum Kind : uint8_t { Static, Dynamic } kind = Static; int chunk = 1; };
template <class Body>  // Body: void(std::ptrdiff_t i); built on ParallelGuard
void parallel_for_safe(std::ptrdiff_t begin, std::ptrdiff_t end, const ExecutionPolicy& pol,
                       Schedule sched, Body&& body);
void cancellation_point();  // throws Cancelled if requested, only where that is safe (below)
```

**Semantics:**
- Exceptions: the first is captured in a `std::exception_ptr`. A shared atomic `stop` flag makes the
  remaining iterations skip their body. The exception is rethrown after the region.
- Polling: only the owner thread polls, at most every `every` ms. The owner is the `std::thread::id`
  captured when the token is built; `omp_get_thread_num() == 0` is not usable, because it is true in
  every serialized nested team. The loop is `nowait`, and after its share the owner keeps polling in
  `owner_wait()` until the other threads leave. If `poll()` returns true, `stop` is set and `Cancelled`
  is thrown after the region.
- Token lookup (hybrid): `pol.cancel` if set, otherwise the thread-local token installed by a
  `CancellationScope`. `Worker` installs it in each worker's thread-local slot and restores the
  previous value on exit, so pooled OpenMP threads never keep a stale pointer. Each module phase that
  adds a policy overload removes the bridge at that entry point; the bridge is deleted once no binding
  needs it.
- `cancellation_point()` throws only outside any OpenMP region, or directly in a guarded body at the
  guard's level, where the guard captures it. Elsewhere it does nothing; the guard sees `stop` next.
- `ParallelGuard` is for regions with per-thread setup (scratch buffers). `parallel_for_safe` wraps it
  with two explicit pragma branches, `schedule(static)` and `schedule(dynamic, chunk)`. No
  `schedule(runtime)`.
- The core has no Python dependency. The bindings use one helper, `interruptible(f)` in `wp_utils.h`,
  which builds the token with this poll, installs the scope, releases the GIL and runs `f`:
  ```cpp
  [] { py::gil_scoped_acquire g; return PyErr_CheckSignals() != 0; }
  ```
  - The owner is the binding's calling thread, normally Python's main thread, where signal handlers run.
  - On `Cancelled`, it re-raises the pending Python exception (`throw py::error_already_set()`), which
    surfaces as `KeyboardInterrupt`.
- Register a pybind11 exception translator for `actionet::Cancelled` in `_core.cpp`, as a fallback when
  there is no pending Python error.

**Pilot conversions in P3:**
- `action_decomp.cpp:46` k-loop: `parallel_for_safe` with `Dynamic(1)`, keeping the descending order
  from P1.10;
- the four `build_network.cpp` regions: `ParallelGuard` plus `Worker` inside the existing pragmas,
  keeping their scratch and `schedule(static)`;
- `aa.cpp`: one `cancellation_point()` at the top of the AA iteration loop (`:28`), for about 1 s
  latency in ACTION. It is the only P5-owned line touched;
- bindings: `decomp_action`, `run_action` and `build_network` run through `interruptible`.

Other regions move in their module phases.

**Tests:**
- C++ (`src/libactionet/tests/test_parallel_safe.cpp`): a body that throws at i=37 of 10,000 rethrows,
  and the process survives; a poll that returns true after N ms raises `Cancelled` within 2x the poll
  interval; an explicit token wins over the scope; a later region on pooled threads sees no stale
  token; `cancellation_point()` in an unguarded nested region does nothing.
- Python (`tests/test_parallel_safety.py`, using `wp_debug.cpp` bindings in an always-built
  `_core._debug` submodule). Cases that would abort the interpreter on a regression run in a
  subprocess.
  - `_core._debug.throw_in_parallel(n_threads=8)` raises `RuntimeError`;
  - `_core._debug.spin_parallel(seconds=10)` plus a `threading.Timer(0.3, signal.raise_signal, (SIGINT,))`
    raises `KeyboardInterrupt` in under 1 s;
  - `decomp_action` with `k_max` above the rank raises `RuntimeError` instead of aborting;
  - Ctrl-C interrupts `decomp_action` and `build_network`.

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
- `SparseView view_of(const arma::sp_mat&)`: calls `sync()` first (P1.9 hit stale CSC arrays), then
  aliases Armadillo's CSC arrays (`col_ptrs`, `row_indices`, `values`, `uword`/`double`) with no copy.
  The `sp_mat` must stay alive and unmodified.
- `arma::sp_mat to_sp_mat(const SparseView&, const ExecutionPolicy&)`: see P3.5.

**Lifetime rule** (document it in the header and in `wp_utils.h`):
- the binding creates views *before* releasing the GIL;
- it holds `py::object` owners in a `Held<View>` struct for the duration of the call (see the GIL rule,
  P3.5);
- inputs must not be mutated concurrently from other Python threads (the same rule as numpy and
  scipy C APIs).

Armadillo `SpMat` cannot alias external memory, so any consumer that needs `arma::sp_mat` pays exactly
one conversion. The long-term direction is that consumers take `SparseView` or `MatrixOperator`.

## P3.4 Parallel sparse kernel library: the CPU product backend (T0 target against Armadillo; T2 where recorded)

**Problem (Reported, consistent across three audits):**
- Armadillo's `sp_mat * mat` and `sp_mat.t() * mat` are serial for the shapes used here. In Armadillo
  15.2.3 these sparse-dense products accumulate each output in increasing inner index.
- They dominate in-memory sparse Halko/IRLB (`svd_halko.cpp`, `svd_irbla.cpp`), batch orthogonalization
  (`orthogonalization.cpp`, `S.t()*design`), and diffusion (`utils_matrix.cpp:11-28` does d SpMVs).
- The in-memory sparse operators in `include/decomposition/matrix_operator.hpp:97-108` just forward to
  Armadillo. They are **not dead**: `orthogonalization.cpp:164-165, 230` uses them.

**Change:** add `include/kernels/sparse_kernels.hpp` and `src/kernels/sparse_kernels.cpp`. The kernels
are templated over index type {i32, i64, u64} (u64 is Armadillo's `uword`, reached through `view_of`),
value type {f32, f64} and format {CSR, CSC}, with explicit instantiations. Inputs are `SparseView` and
`DenseView` (or `arma::mat`). Accumulation is always in f64.

**Strategy: gathers in Armadillo's order.** Every output row is owned by one thread and accumulated in
increasing inner index, as Armadillo's serial products do. The results are therefore identical for every
thread count, need no per-thread accumulators or memory budget, and target T0 against today's
Armadillo products. T2 is accepted where FMA contraction or Armadillo's wide-`X` transpose path differs;
the tests record which cases those are.

| Op | Meaning | Strategy |
|---|---|---|
| `spmm(A, X, Y)` | `Y = A X` | CSR: row-parallel gather. CSC: row tiles; each tile keeps per-column cursors (binary search for its first row) and walks columns in increasing order. |
| `spmm_t(A, X, Y)` | `Y = A^T X` | CSC: column-parallel gather. CSR: column tiles; each tile keeps per-row cursors into its column range and walks rows in increasing order. |
| `spmv`, `spmv_t` | k = 1 | Specializations. |
| `group_sum(A, labels, n_levels, axis)` | per-group sums | Same tiling as the products. Feeds P7 `rmatmat_indicator` and grouped stats. |
| `row_sums`, `col_sums`, `row_sum_sq`, `col_sum_sq` | | Unify with the existing row-sum-sq kernel (`tests/test_sparse_row_sum_sq.py`). |

- **Fallback, only if the gathers miss the speed target** (most likely the cross-format tiles at small
  k): scatter with per-thread accumulators (`cols x k` doubles each), reduced in fixed thread order,
  with column tiles of X when `threads * cols * k * 8` exceeds the budget. It is T2, and depends on the
  thread count unless `deterministic` is set. Record the reason in Results if it is built.
- No value-transform hook. P8 applies lazy transforms while decoding a chunk (P8.8), so the kernels see
  transformed values.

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
- `src/libactionet/tests/test_sparse_kernels.cpp`:
  - every index, value and format combination against Armadillo: f64 bitwise (T0), except the recorded
    T2 cases at `rtol=1e-12`; f32 values with f64 accumulation at `rtol=1e-5`;
  - empty rows and columns; nnz = 0; tiles with no nonzeros; one dense row or column;
    k ∈ {1, 2, 31, 128};
  - bitwise identical results for n_threads ∈ {1, 2, 7, 16};
  - the scatter fallback and its budget path, only if it is built.
- `tests/core_cleanup`: goldens T0. `batch_correction` (through the orthogonalization pilot) is T0 or
  T2. If T2, classify it with `capture_goldens.py --classify`, record the deltas, and recapture that
  step only.

**Benchmark** (`src/libactionet/tests/bench_sparse_kernels.cpp`, plus a row in `RESULTS.md`):
- all four products; shapes 200k x 30k with 1e8 nnz, and 1M x 30k with 5e8 nnz if memory allows;
  k ∈ {1, 30, 60, 128};
- 1, 4, 8 and 14 threads on the local machine. The 16-thread target is checked on the Linux server;
- a STREAM triad built into the benchmark, so bandwidth is measured on the same machine and threads;
- targets: at least 0.6 x threads speedup over Armadillo for k ≥ 30 at 16 threads, and at least 50% of
  the measured STREAM triad bandwidth for `spmm`.

## P3.5 Boundary marshalling (T0; T2 for non-canonical sparse input)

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
  - the comment says AnnData is "typically CSC", which is wrong;
  - nothing canonicalizes, so non-canonical input reaches Armadillo with duplicate or unsorted entries.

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
   (P3.7). The existing owned-copy helper becomes `numpy_to_arma_mat(const py::array&)`: one pass for
   any layout, instead of a C-order copy plus a transpose (T0).
2. **Sparse ingest.** `held_sparse(py::handle)` returns `Held<SparseView>` with native dtypes and no
   copy, for CSR and CSC with f32/f64 values and i32/i64 indices. Other formats and unsupported dtypes
   keep one numpy/scipy conversion, then take the same path.
   - Canonical input (`has_canonical_format` true) is T0.
   - Non-canonical input (false, or unknown for the input) is canonicalized in C++ to scipy's form
     (sorted, duplicates summed) into an owned buffer, with a parallel per-row sort. Explicit zeros are
     kept, as today. Today such input reaches Armadillo unchanged, so its products are T2.
   - When a consumer still needs `arma::sp_mat`, `to_sp_mat(view)` makes exactly one pass with the GIL
     released:
     - CSR to CSC is a parallel two-pass counting transpose: per-thread column histograms, prefix sum,
       scatter;
     - CSC to CSC is a parallel widening copy straight into the `sp_mat` storage, via
       `mem_resize`/`access::rw`, or `sp_mat(rowind, colptr, values, n_rows, n_cols, false)` with
       pre-widened `uvec`s if direct storage access proves fragile.
   - Fix the two wrong comments.
3. **Returns.** Return layouts are unchanged in P3. Two move helpers hand an `arma::mat` to a
   `py::capsule` and return a numpy view over its buffer with no copy:
   - `move_to_numpy(arma::mat&&)`: an `r x c` result as an F-order `r x c` array. Use it where the result
     is already F-order (`arma_mat_to_numpy` on an expiring local).
   - `move_to_numpy_transposed(arma::mat&&)`: an `r x c` column-major result as a C-order `c x r` array,
     for cores that already build the transpose. P5.4 uses it for H; no P3 caller switches to it.
   - `arma_mat_to_numpy_c` results stay C-order. List each caller
     (`rg -n arma_mat_to_numpy_c src/actionet/bindings`) in Results as a C-to-F candidate for P4 (SVD)
     or P5 (ACTION). P3 does not flip them, because on backed persist a flip moves the transpose into the
     h5py write.
   - `pack_reduction_field` takes its inputs by value and moves them instead of copying.
   - `csr_graph_to_scipy` takes a `value_dtype` parameter (default float64, the current behavior). P6
     decides whether to switch to float32 (T3).
4. **Dict converters.** Add `wp_to_dict.hpp` with named rvalue converters for `KernelReductionResult`,
   `SVDResult`, `ResACTION`, the specificity results, the grouped-stats results and the
   orthogonalization results. They are named functions, not a `ToDict<T>` trait, because the
   specificity results are `arma::field<arma::mat>`, not distinct types. They replace the duplicated
   dict builders (Verified: specificity x8; Reported: SVD x3, orthogonalize x6, grouped stats x9;
   recount with `rg -n 'py::dict' src/actionet/bindings`). Key names and dtypes must stay identical
   (T0), checked against P0 goldens and the existing tests.
5. **One integer converter.** Merge `axis_selection_from_python` (`wp_io.cpp:142`) and
   `int_array_to_uvec` (`wp_utils.h:78-100`) into
   `index_array(py::handle, name, bound, IndexOpts{allow_negative=false, require_sorted=false, allow_duplicates=true})`.
   It must be stride-safe (it builds on P1.6) and preserve order, which is the ordered-selector
   safety boundary. `int_array_to_uvec` and `axis_selection_from_python` stay as thin wrappers with
   their current messages.
6. **GIL rule.**
   - Build every view and convert every Python object first.
   - Then `py::gil_scoped_release` around the compute. The `Held<>` owners are `py::object`s, so they
     are created before this block and destroyed after it.
   - Then reacquire to build the outputs.

   Document this at the top of `wp_utils.h`, and list any binding that still computes while holding
   the GIL in this file's Results section.

**Instrumentation:** an always-compiled counter of bytes copied by the marshalling helpers (one relaxed
atomic add per helper call; tests run Release builds), exposed as `_core._debug.marshal_stats()` and
reset per call. Tests use it to assert the copy budget.

**Tests (`tests/test_marshalling.py`):**
- round trips through `_core._debug.echo_dense` and `echo_sparse` for F/C order, f32/f64, i32/i64
  indices, strided dense, empty shapes, and nnz = 0;
- non-canonical CSR/CSC (duplicates, unsorted) come back in scipy's canonical form, explicit zeros kept;
  COO input takes one conversion;
- copy-budget assertions: F-order f64 means 0 copies; C-order f64 into `numpy_to_arma_mat` means one
  pass; canonical CSR into `to_sp_mat` means one pass;
- dict-key parity for every converter against the current outputs.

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
  Keep it. A copying `normalizedGraph(const arma::sp_mat&, ...)` is deferred to P6 (view-based
  normalization, P6.3), since no P3 consumer aliases a sparse graph.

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

- `parallel_for_safe` on the `action_decomp.cpp` k-loop, `ParallelGuard` in the four `build_network.cpp`
  regions, one `cancellation_point()` in `aa.cpp`, and `interruptible` in the `decomp_action`,
  `run_action` and `build_network` bindings (P3.2).
- The in-memory `SparseMatrixOperator` on the kernels, used through the existing operator call sites in
  `orthogonalization.cpp`, with no API change (P3.4).
- Marshalling helpers used by the *existing* conversion functions. `scipy_to_arma_sparse` becomes
  `to_sp_mat(held_sparse(obj))`, so every current binding benefits without a call-site change (P3.5).

Everything else is migrated by its module phase: P4 SVD/Halko, P5 ACTION I/O, P6 graph consumers, P7
orthogonalization core, P8 backed operators.

## Validation

```bash
pip install -e ".[dev]" -v
pytest tests -q -m "not benchmark"     # default, ACTIONET_BACKED_IO_ENGINE=native and =python legs
pytest tests/test_marshalling.py tests/test_parallel_safety.py -q
pytest tests/core_cleanup -q
(cd src/libactionet && cmake -B build -DLIBACTIONET_BUILD_TESTS=ON && cmake --build build -j \
  && ctest --test-dir build --output-on-failure)
./src/libactionet/build/tests/bench_sparse_kernels --threads 1,4,8,14   # --threads 16 on the Linux server
python tests/core_cleanup/perf_baseline.py --steps reduce_kernel,batch_correction \
  --datasets scale_25k,scale_200k --threads 4,14 --trials 3
```

## Acceptance

- All existing tests pass, with the P2 suite counts on each leg. Goldens are T0, except
  `batch_correction`, which may be T2 through the orthogonalization pilot (classified and recorded).
- An exception in a pilot parallel region surfaces as a Python exception, and Ctrl-C interrupts
  `decomp_action`, `run_action` and `build_network` within about 1 s.
- Copy budget: F-order f64 dense input has 0 copies; canonical CSR into `sp_mat` takes one pass, down
  from 4-5.
- Kernels are bitwise identical across thread counts and T0 against Armadillo, except the recorded T2
  cases.
- Kernel speedups recorded (1/4/8/14 threads locally, 16 on Linux). `reduce_kernel` and batch
  orthogonalization in-memory wall-time deltas recorded in `RESULTS.md`.

## Docs and `DECISIONS.md`

- `DECISIONS.md` (both repos):
  - a new "Execution policy and parallel safety" entry: one policy object, exception capture, hybrid
    cancellation and its replacement by explicit policy passing, and the deterministic gather kernels;
  - record the boundary rule (views plus held owners, the GIL rule, alias only into const consumers).
- `src/libactionet/TODO.md`: the R shims, the per-entry-point bridge removal, and the const signatures.
- `context/PROJECT_CONTEXT.md` architecture section: add the kernels/views/policy layer.
- `src/libactionet/plans/GPU_BACKEND_PLAN.md`: add a short "Seams available" note pointing at
  `ExecutionPolicy::backend`, `normal_matmat`, the views, and the kernel library's role as the CPU
  product backend.

## Risks

- **Direct `sp_mat` storage writes.** Armadillo's internal layout can change between versions. Wrap them
  in one function and test them against the batch constructor. If they prove fragile, use the batch
  constructor path.
- **Cross-format gathers** (CSC `A X`, CSR `A^T X`) re-scan the outer index once per tile. With many
  tiles and small k they can miss the target. Tune the tile count on the benchmark first. Only then
  build the scatter fallback; its accumulators use `threads * cols * k * 8` bytes, and its default
  budget is 25% of `memory_budget_bytes`, or 1 GiB.
- **Thread-local bridge.** A leaked token would cancel unrelated calls. The mitigation is RAII install
  and restore on every worker, checked by the stale-token test. The bridge is temporary (see Decisions).
- **Cancellation polling** reacquires the GIL from the owner thread. If a caller invoked the binding from
  a non-main Python thread, `PyErr_CheckSignals` is a no-op. Document this; it's acceptable.
- **Scope creep.** Do not migrate module call sites here, beyond the pilots.

## Results

Implemented on `core-cleanup/p3-seams` in both repos, from parent `ba168ad` and libactionet `e72616c`
(`dev-core-cleanup` after P2), then fast-forwarded into `dev-core-cleanup` and pushed on 2026-12-08.
Every item P3.1-P3.7 is done, with the pilot consumers listed above and no others. Status: complete and
the gate passed (below); in `dev` (both repos) since 2026-12-09. GitHub CI matches the P2 runs: green
except the 3 D13 failures in the `python`-engine legs (RESULTS.md, "Pending verification"). Ledger
entry: [RESULTS.md](RESULTS.md) ("P3 - Shared C++ seams").

Commits:
- libactionet: `7e8f732` slice A; `fa31598` slices B1 and C; `b134b6e` slice B2 (`to_sp_mat`); `ac56fc5`
  slice D.
- Parent: `8794e27` plan refinements (hnswlib SIMD dispatch moved to P6.13); `b93286d` slice A bindings;
  `eb84091` plan cross-references (P5-P8, X); `a7c9ddc` slices B1 and C (submodule bump); `09bca33` slice
  B2; `e930ef7` slice D.

| Item | Tier | Evidence |
|---|---|---|
| P3.1 `ExecutionPolicy` | T0 | `core/execution_policy.hpp`, dependency-free: `Backend` (`Cpu`; `Cuda` reserved), `ExecutionPolicy{n_threads, backend, deterministic, seed, memory_budget_bytes, cancel}`, `resolved_threads(cap)` (equal to `get_num_threads_nested_safe(cap, n_threads)`, checked in `test_parallel_safe`), `policy_from_thread_no`. `core/threads.hpp` holds `get_max_threads` and `OuterParallelRegionScope`; `utils_parallel.hpp` forwards to it and keeps the deprecated global `get_max_threads` alias for R |
| P3.2 Safe loops and cancellation | T0 | `core/parallel.hpp` (below, and `DECISIONS.md` "Execution policy and parallel safety"). Pilots: the `decompACTION` k-loop on `parallel_for_safe` (`Dynamic(1)`, same thread count), the four `build_network` HNSW regions under `ParallelGuard`, one `cancellation_point()` in `runAA`'s iteration loop, and `interruptible()` on `decomp_action`, `run_action` and `build_network`. Exceptions in the pilot regions surface as Python exceptions. Ctrl-C stops `build_network` about 0.05-0.2 s after the signal and ACTION 0.2-0.7 s, bounded by `ProgressMonitor`'s 500 ms tick; all within the 1 s acceptance (8-13 s uninterrupted). (Corrected 2026-12-08 by the Linux check, `linux_mkl/P3_LINUX_RESULTS.md` Finding 1: this said 0.1-0.2 s for all three.) `decomp_action` with `k_max` above the reduction rank raises `RuntimeError` (it aborted with exit code 134 before). `test_parallel_safe`, `tests/test_parallel_safety.py` |
| P3.3 Views | T0 | `core/views.hpp` (`DType`, `DenseView`, `SparseFormat`, `SparseView` with a `canonical` flag; `values == nullptr` means implicit ones) and `core/views_arma.hpp` (`alias_const`, `OrientedDense` and `alias_oriented`, `materialize`, `view_of(mat)`, `view_of(sp_mat)` after `sync()`, `to_sp_mat`). `test_views` (23 checks) |
| P3.4 Sparse kernels and operators | T0 against Armadillo; T2 in the recorded cases | Kernels, tiers and benchmark below. `MatrixOperator::normal_matmat` (default `matmat` then `rmatmat`); `SparseMatrixOperator` on the kernels; `DenseMatrixOperator` takes an `OrientedDense` (BLAS transpose flags, no copy). Only production consumer switched: orthogonalization; `batch_correction` goldens stayed T0. `test_sparse_kernels` (160 checks); `bench_sparse_kernels` (not a ctest) |
| P3.5 Marshalling | T0; T2 for non-canonical sparse input | Helpers, copy budget and C-order returns below. `tests/test_marshalling.py` |
| P3.6 Exception translation | T0 | `Cancelled` -> `KeyboardInterrupt` translator in `_core.cpp` (fallback when no Python error is pending); `std::invalid_argument` -> `ValueError` and `std::bad_alloc` -> `MemoryError` stay pybind11 defaults. `throw_if` in `core/checks.hpp`. `_core._debug` submodule: `throw_in_parallel`, `spin_parallel`, `cancel_in_parallel` |
| P3.7 Const-correct entry points | T0 | Contracts below. The `actionet-r` wrappers (`src/wr_*.cpp`, six files) compile against the new headers; no overload was removed. `tests/test_const_inputs.py` (29 cases; SHA-256 and `np.shares_memory` checks) |

Gate (tested at parent `e930ef7` and libactionet `ac56fc5`; a clean editable rebuild with P2's
toolchain; details and the perf table in the RESULTS.md entry):
- Full suite: default 925 passed, 1 skipped; native 919 passed, 1 skipped, 6 `native_gap` xfails;
  python 920 passed, 1 skipped, 2 xfails (report-only golden drift from the Python I/O engine itself)
  and the same 3 D13 failures as P2.
- Goldens: 20 passed in portable mode. All 11 steps are T0, including `batch_correction`, both with
  `ACTIONET_GOLDEN_TIER=T0` (20/20) and with `capture_goldens.py --classify`. Exact mode can't trigger
  against the committed P0 manifests (follow-ups).
- C++: ctest 8/8; the `bench_sparse_kernels` smoke run passes.
- pybind11 2.13.6: the three P3 test files (116 passed) and the full default suite (927 passed,
  1 skipped).
- Perf: the one-pass sparse marshalling cuts the in-memory `reduce_kernel` and `batch_correction` peaks
  to about a third at `scale_25k` (IRLB 3451 -> 1112 MB). The kernel-backed `SparseMatrixOperator` makes
  vanilla batch correction 3.7-4.7x faster at 25k and about 8x at 200k. `run_action` and
  `build_network` are unchanged in a same-session A/B against P2 (ratios 0.99-1.05).
- Not covered by this gate: the 16-thread kernel target (Linux server) and the R CMake build (not run;
  the R wrappers compile against the new headers).

### Cancellation behavior (P3.2)

- `CancellationToken`: the owner is the `std::thread::id` that constructed it. Only the owner runs the
  poll, at most every 200 ms. After its share of a loop, the owner keeps polling until the rest of the
  team is done (it spins for 1 ms, then sleeps 50 us between polls).
- `CancellationScope` is the thread-local bridge; `current_cancellation_token()` reads it, and
  `effective_token(pol)` returns `pol.cancel` when set, otherwise the bridge's token.
- `cancellation_point()` throws `Cancelled` only outside any OpenMP region, or directly in a guarded body.
  Elsewhere it polls without throwing, and the guard stops at its next check.
- `ParallelGuard` and `Worker` sit inside the existing pragmas. They capture the first exception, set a
  stop flag that skips the remaining bodies, and restore the thread-local token on pooled threads
  (RAII). `parallel_for_safe` wraps them with `Schedule::Static()` or `Schedule::Dynamic(chunk)`.
- `interruptible(f)` (`wp_utils.h`): its poll reacquires the GIL and calls `PyErr_CheckSignals`. It is
  only effective when the binding is called from Python's main thread. It also raises a
  `KeyboardInterrupt` that arrives after `f()` has finished.

### Sparse kernels (P3.4)

- Entry points (`actionet::kernels`): `spmm`, `spmm_t`, `spmv`, `spmv_t`, `group_sum`, `row_sums`,
  `col_sums`, `row_sum_sq`, `col_sum_sq`. Index dtypes int32, int64 and uint64; values float32, float64 or
  implicit ones; CSR or CSC; float64 accumulation.
- Same-format products (CSR `A X`, CSC `A^T X`) gather over the outer slices. Cross-format products (CSC
  `A X`, CSR `A^T X`) use contiguous tiles of output rows (1 MiB each) with per-slice cursors, and need
  canonical input (`std::invalid_argument` otherwise).
- Every output is owned by one thread and accumulated in increasing inner index, so results are
  identical for every thread count (tested at 1, 2, 7 and 16).
- Tiers against Armadillo 15.2.3, whose float64 sparse-dense products accumulate each output in
  increasing inner index:
  - products are T0, except where Armadillo takes its BLAS `gemv` branch (k >= 2 and k equal to the inner
    dimension / 100, outside a parallel region). Those cases are T2 at `rtol=1e-12`: 54 test cases hit the
    branch, 42 are still bitwise equal, and 12 differ by at most 1e-12;
  - `row_sums` and `row_sum_sq` are T0 against `sum(S, 1)` and `sum(square(S), 1)`;
  - `col_sums` and `col_sum_sq` equal `spmv_t` with a vector of ones. They are T2 against `sum(S, 0)`,
    which uses two interleaved accumulators.
- `SparseMatrixOperator` has `sp_mat` and `SparseView` constructors (its rvalue constructors are
  deleted) and carries an `ExecutionPolicy`. The default uses all available threads, nested-safe.

Benchmark (`bench_sparse_kernels`, this Mac, 200k x 30k with 1e8 nnz). The built-in STREAM triad
measured 120 GB/s at 1 thread and about 216 GB/s at 4-14 threads. The Armadillo baseline is serial.
Speedups over Armadillo at 14 threads:

| Product | Formats | k = 1 | k = 1 bandwidth (% of STREAM) | k = 30 | k = 60 | k = 128 |
|---|---|---|---|---|---|---|
| CSR `A X` | same | 1.19x | 189 GB/s (88%) | 83x | 140x | 100x |
| CSR `A^T X` | cross | 3.05x | 58 GB/s (27%) | 33x | 37x | 79x |
| CSC `A X` | cross | 3.18x | 52 GB/s (24%) | 91x | 159x | 193x |
| CSC `A^T X` | same | 1.26x | 186 GB/s (87%) | 56x | 76x | 90x |

- The speedup target (at least 0.6 x threads for k >= 30) is met in every case. The lowest is 33x, or
  2.4 x threads.
- The bandwidth target (at least 50% of STREAM) is met only by the same-format products at k = 1, from 8
  threads up. Cross-format k = 1 stops scaling after about 8 threads: every chunk rescans all outer
  slices, and the 4 efficiency cores finish last.
- **Decision: the scatter fallback was not built.** No production consumer uses a cross-format k = 1
  product until P4 migrates the SVD matvecs. P4 chooses between a cached transposed copy (T0,
  deterministic, twice the memory) and the scatter fallback (T2, thread-count dependent unless
  `deterministic` is set).
- On the Linux server (2026-12-08; `linux_mkl/P3_LINUX_RESULTS.md`, Performance), the 16-thread targets
  hold for k >= 30 (lowest 52.9x, or 3.3 x threads) and for same-format k = 1 (54-63% of the triad).
  Cross-format k = 1 reaches 19-32%. It keeps scaling past 8 threads there, so macOS's stop was partly
  its efficiency cores, but the per-chunk rescan of every outer slice caps it.

### Marshalling (P3.5)

- The GIL and lifetime rule is documented at the top of `wp_utils.h`. `Held<>` keeps the `py::object`
  owners of the viewed buffers.
- `held_dense`: F- or C-order float64 is aliased (C-order as the transposed matrix); anything else takes
  one `materialize`.
- `held_sparse`: scipy CSR or CSC with float32/float64 values and int32/int64 indices, no copy. Other
  formats and dtypes take one conversion. Non-canonical input is canonicalized in C++ to scipy's form:
  indices sorted, duplicates summed in stored order, explicit zeros kept. Such input is T2.
- `to_sp_mat`: one pass into Armadillo's storage through its reserve constructor; CSR goes through a
  parallel counting transpose. It matches the batch constructor for every dtype combination at 1, 2, 7
  and 16 threads. `scipy_to_arma_sparse` is now `to_sp_mat(held_sparse(obj))` with the GIL released.
- `numpy_to_arma_mat`: one pass for any layout.
- `move_to_numpy`, `move_to_numpy_1d` and `move_to_numpy_transposed` hand an `arma` result to a capsule
  with no copy. About 30 expiring F-order results are now moved instead of copied.
  `move_to_numpy_transposed` has no caller yet (P5.4).
- `pack_reduction_field` takes its inputs by value. `csr_graph_to_scipy` takes `value_dtype` (default
  float64).
- `index_array` merges `axis_selection_from_python` and `int_array_to_uvec`; both stay as thin wrappers
  with their current messages.
- `wp_to_dict.hpp`: 15 dict builders (11 inline, 4 helpers) became 8 named converters, and the 9
  grouped-stat returns go through named helpers.
- Always-compiled copy counter `_core._debug.marshal_stats()`, plus `echo_dense` and `echo_sparse`.
- `svd.py`: the redundant `tocsr()` is removed.

Copy budget (`marshal_stats`; dense 2000 x 500; sparse 20000 x 2000 with 400k nnz):

| Input | Helper | Bytes copied | Passes |
|---|---|---|---|
| F- or C-order float64 dense | `held_dense` | 0 | 0 |
| C-order float64 dense | `numpy_to_arma_mat` | 8,000,000 | 1 |
| Canonical CSR or CSC | `held_sparse` | 0 | 0 |
| Canonical CSR or CSC | `to_sp_mat` | 6,416,008 | 1 (4-5 copies before) |

COO input takes 2 passes.

C-order returns. `arma_mat_to_numpy_c` results stay C-order in P3, because on backed persist a flip moves
the transpose into the h5py write. C-to-F candidates:

| Caller | Arrays | Phase |
|---|---|---|
| `wp_to_dict.hpp` `reduction_field_to_dict`, `kernel_reduction_to_dict` | `S_r`, `U`, `A`, `B` | P4 (`reduction_field_to_dict` also returns the orthogonalization results: P7) |
| `wp_to_dict.hpp` `svd_to_dict`, `svd_field_to_dict` | `u`, `v` | P4 |
| `wp_to_dict.hpp` `perturbed_svd_to_dict` | `u`, `v`, `A`, `B` | P4 |
| `wp_action.cpp:70-74` `run_action` | `H_stacked`, `H_merged`, `C_stacked`, `C_merged` | P5 |
| `wp_network.cpp:85` `compute_network_diffusion` | the diffused matrix | P6 |

Bindings that still compute with the GIL held: none listed. The bindings were not audited beyond the
migrated helpers and the three `interruptible` pilots.

### Const contracts (P3.7)

Read-only: these take their inputs by const reference, with no body writes and no internal copies.
- `layoutNetwork` (both overloads) and the uwot glue `optimize_layout_uwot` (`getCoords`,
  `buildEdgeVectors`): `G`, `initial_coordinates`.
- `computeCoreness`, `computeArchetypeCentrality`: `G`.
- `computeFeatureStats`, `computeFeatureStatsVision`: `S`, `X`; the backed overloads' `X`; and
  `computeFeatureStatsVisionFromStats`.
- `orthogonalizeBatchEffect`, `orthogonalizeBasal` (4 instantiations, including the `_sparse_labels`
  path): `S`, `reduction_results`.
- `reduceKernel` (2 instantiations): `S`.
- `MWM_hungarian`: `G`.

In place by design: `normalizeGraph` (both overloads) writes `G`. The header documents it, and the
bindings pass owned copies. The copying `normalizedGraph` stays deferred to P6.3.

Candidates left for the module phases:
- `collectArchetypes`: inputs are read-only but not const (P5).
- `mergeArchetypes`: normalizes `H_stacked` in place, undocumented (P5).
- `computeNetworkDiffusion`: `X0` is read-only but not const (P6).
- `getCoords`: makes three intermediate copies, and computes an unused `Ht` in non-batch mode (P6.8,
  now PL, which deletes the file).
- `normalizeMatrix` and `scaleMatrix` overwrite `X` in place and return it, undocumented (`scaleMatrix`'s
  `v` is read-only). `zscore`, `robust_zscore` and `tzscoret` work in place, undocumented. No phase is
  assigned yet.

### Deviations

- **`resolved_threads(cap = 0)` (P3.1).** One function with a default cap replaces the planned pair of
  overloads; the behavior is the same.
- **Guards inside raw OpenMP regions (P3.2).** A `ParallelGuard` created inside a raw OpenMP region
  ignores cancellation and rethrows only real exceptions, because unwinding there is unsafe. The guarded
  level is set only while a run body executes.
- **No scatter fallback (P3.4).** Cross-format k = 1 misses the 50%-of-STREAM target (above); the choice
  moves to P4.
- **`to_sp_mat` through Armadillo's reserve constructor (P3.5).** It replaces the planned
  `mem_resize`/`access::rw` writes, and is tested against the batch constructor.
- **Python-visible marshalling changes (P3.5).**
  - Bad indices in canonical sparse input raise `ValueError`, where they raised `RuntimeError`
    ("Negative index...").
  - Moved result arrays have `OWNDATA` false, with a capsule as their base.
  - uint64 axis indices of 2^63 and above are now accepted, and bounds-checked later.
  - COO input with duplicates picks the SVD algorithm from the nnz before duplicates are summed.
- **R build (P3.7).** The R wrappers were compiled against the new headers; the R CMake build was not
  run. The Linux check ran it on 2026-12-08, and it passes (Pending verification, below).

### Follow-ups

- P4:
  - choose the cross-format k = 1 strategy (cached transposed copy or scatter fallback) when the SVD
    matvecs move to the kernels;
  - cross-format calls allocate their cursor array on every call (up to about 90 MB transient);
    `SparseMatrixOperator` could cache it;
  - the reduction and SVD C-to-F candidates above.
- P5:
  - P5.1 clamps `k_max` to the reduction rank (P3 only turned the abort into `RuntimeError`);
  - `ProgressMonitor`'s 500 ms tick sets ACTION's Ctrl-C latency and a 0.5 s floor under small ACTION
    calls (Linux check; P5.2);
  - `collectArchetypes` const inputs, `mergeArchetypes`' in-place `H_stacked`;
  - the `run_action` C-to-F candidates; `move_to_numpy_transposed` for H (P5.4).
- P6:
  - `computeNetworkDiffusion` `X0` const; `getCoords` copies (P6.8, now PL: `getCoords` is deleted
    in PL.2);
  - `build_network` is interruptible only in the HNSW build and query loops, not in the sort and
    symmetrize steps;
  - the `compute_network_diffusion` C-to-F candidate; `csr_graph_to_scipy` float32 (P6.7).
- P7: the orthogonalization returns through `reduction_field_to_dict` (C-to-F candidate).
- Module phases: production bindings still take owned copies. Each phase switches its consumers to
  aliases once they take const inputs. Each phase also removes the cancellation bridge for the entry
  points it gives `ExecutionPolicy` overloads.
- `held_sparse` reads `has_canonical_format`, which makes scipy run an O(nnz) check under the GIL when the
  flag is not cached.
- P2.15 (`ARMA_NO_DEBUG`): its prerequisite, `parallel_for_safe`, now exists. Its adoption in P5/P6 and a
  hot-loop audit remain.
- Golden harness (P0.1): make exact mode usable, by recording `core_build_info` in the committed
  manifests or by comparing a fingerprint without the git SHA. Until then, golden runs at a later commit
  use portable mode, and T0 has to be shown with `ACTIONET_GOLDEN_TIER=T0` or `--classify`.
- Perf harness (P0.2): `perf_baseline.py`'s dRSS (`peak_rss_mb`) comes from a Python sampling thread,
  which needs the GIL, so it misses memory that a binding allocates while holding it.
  - On Linux it reads 1.1-1.3 GB for P2's in-memory reductions and batch correction at 25k, where the
    parent's poll reads 3.2-3.4 GB (`linux_mkl/P3_LINUX_RESULTS.md`, Performance). The macOS tables
    come from the same column but did show those copies.
  - Measure dRSS with `ru_maxrss` or the parent's poll, and don't compare Linux `peak_rss_mb` with the
    macOS tables for such steps (`tests/core_cleanup/README.md`).
- Pending verification (Linux check of 2026-12-08: `linux_mkl/P3_LINUX_RESULTS.md`):
  - the Linux suites: done. OpenBLAS, MKL and conda-forge pass with P2's failing, xfailed and skipped
    tests, ctest passes, and P3 against P2 is T0 on all 11 golden steps;
  - the R CMake build: done, and it passes (`actionet-r` `bfaf1e8`, Armadillo 15.6.2; testthat 24 tests
    and 94 expectations; smoke outputs bitwise identical to the pre-P3 tip). R CI
    (`src/libactionet/TODO.md`) can't run: `actionet-r` has no workflows (2026-12-28), so R is checked by hand;
  - the Ctrl-C tests, calibrated at `thread_no=2` on this Mac: they hold on Linux, where the uninterrupted
    calls are 7.7-17.7x longer than the test needs;
  - the 16-thread kernel target, on the Linux server: done. It is met for k >= 30 (lowest 52.9x, or
    3.3 x threads) and for same-format k = 1 (CSR `A X` 63% and CSC `A^T X` 54% of the STREAM triad).
    Cross-format k = 1 reaches 19-21% (CSR `A^T X`) and 30-32% (CSC `A X`), as on macOS. All 96 rows are
    bitwise equal to Armadillo. A P2-versus-P3 A/B finds no step slower (batch correction 2.1-8.3x faster).
