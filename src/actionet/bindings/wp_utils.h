// Pybind11 interface utilities for ACTIONet
// Conversion functions between Python and C++ data structures
//
// GIL and lifetime rule for every binding that reads numpy or scipy buffers:
//   1. With the GIL held, build every view and convert every Python object
//      (held_dense, held_sparse, numpy_to_arma_mat, scipy_to_arma_sparse, ...).
//      A Held<> keeps the py::object owners of the buffers its view reads, so
//      declare it before the release block: it is then destroyed after the GIL
//      is reacquired.
//   2. Compute inside py::gil_scoped_release (or interruptible()), touching no
//      Python object.
//   3. Build the outputs after the block, with the GIL held again.
// Inputs must not be mutated from other Python threads during the call (the rule
// of the numpy and scipy C APIs).  An alias of a Python buffer (alias_const,
// alias_oriented of a held view) may only be passed to functions that take it
// by const reference.

#ifndef WP_UTILS_H
#define WP_UTILS_H

#if !defined(_OPENMP)
#error "actionet bindings must be compiled with OpenMP (see ConfigureOpenMP.cmake)"
#endif

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

// libactionet's Armadillo configuration, then Armadillo itself
#include "libactionet_config.hpp"
#include "action/reduce_kernel.hpp"
#include "decomposition/svd_main.hpp"
#include "decomposition/matrix_operator.hpp"
#include "io/backed_h5ad/backed_dense_matrix_operator.hpp"
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "network/build_network_core.hpp"
#include "core/parallel.hpp"
#include "core/views.hpp"
#include "core/views_arma.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace py = pybind11;

/// @brief Bytes written and conversion passes made by the marshalling helpers
/// since the last reset (relaxed counters, always compiled; read through
/// ``_core._debug.marshal_stats``).
struct MarshalCounts {
    std::uint64_t bytes_copied = 0;
    std::uint64_t passes = 0;
};

/// @brief Count one conversion pass that wrote ``bytes``.
void record_marshal_copy(std::size_t bytes) noexcept;

/// @brief Current counts; ``reset`` zeroes them.
MarshalCounts marshal_counts(bool reset);

/// @brief A view plus whatever keeps its buffers alive.
///
/// ``owners`` are the Python objects whose buffers ``view`` reads; ``owned``
/// holds C++ buffers when a conversion or canonicalization was needed.
/// ``aliased`` is true when ``view`` reads the caller's buffers with no copy.
/// See the GIL rule at the top of this file.
template <class View>
struct Held {
    View view{};
    std::vector<py::object> owners;
    std::shared_ptr<void> owned;
    bool aliased = false;
};

/// @brief View of a 2-D numpy array (or array-like).
///
/// F-contiguous float64 is aliased; C-contiguous float64 is aliased as is, for
/// ``alias_oriented``.  Anything else (float32, integers, strided, misaligned)
/// is materialized once into an owned F-order float64 matrix.
Held<actionet::DenseView> held_dense(py::handle obj, const char* name);

/// @brief View of a 2-D numpy array (or array-like) in its own dtype and strides.
///
/// Copies only what a view cannot describe (other dtypes, misaligned data), as float64.
Held<actionet::DenseView> held_dense_any(py::handle obj, const char* name);

/// @brief Materialize any ``DenseView`` into an owned F-contiguous float64 buffer.
Held<actionet::DenseView> hold_materialized(const actionet::DenseView& v);

/// @brief F-contiguous float64 view of ``obj``, or of its transpose, for ``alias_const``.
///
/// Aliases an array that already has that layout (F-order, or C-order for the
/// transpose). Any other numpy array is copied once, straight into it.
Held<actionet::DenseView> held_dense_f(py::handle obj, const char* name, bool transposed = false);

/// @brief Canonical view of a scipy sparse matrix or array.
///
/// CSR and CSC with float32/float64 values and int32/int64 indices are viewed
/// with no copy (if indptr and indices differ in width, the narrower is
/// widened).  Other formats take one ``tocsc()``, other dtypes or non-contiguous
/// arrays one numpy conversion.  Input that is not in canonical format (or does
/// not say) is sorted and its duplicates summed, keeping explicit zeros, into
/// owned buffers.
Held<actionet::SparseView> held_sparse(py::handle obj, const char* name = "sparse matrix");

/// @brief Cancellation poll of ``interruptible``: true once a signal handler has raised.
inline bool check_python_signals() {
    py::gil_scoped_acquire gil;
    return PyErr_CheckSignals() != 0;
}

/// @brief Run ``f()`` with the GIL released; raise the pending Python exception if ``token``
/// was cancelled by it.
template <class F>
auto run_interruptible(const actionet::CancellationToken& token, F&& f) -> decltype(f()) {
    const auto raise_if_signalled = [&token] {
        if (token.requested() && PyErr_Occurred()) throw py::error_already_set();
    };
    try {
        if constexpr (std::is_void_v<decltype(f())>) {
            {
                py::gil_scoped_release release;
                f();
            }
            raise_if_signalled();
        } else {
            auto result = [&] {
                py::gil_scoped_release release;
                return f();
            }();
            raise_if_signalled();
            return result;
        }
    } catch (const actionet::Cancelled&) {
        if (PyErr_Occurred()) throw py::error_already_set();
        throw;
    }
}

/// @brief Run ``f()`` with the GIL released and Ctrl-C as cooperative cancellation.
///
/// Installs a ``CancellationScope`` whose token reacquires the GIL on the
/// calling thread, at most every 200 ms, to run ``PyErr_CheckSignals``. Once a
/// signal handler raises, the core stops at its next cancellation check, and
/// the pending Python exception (normally ``KeyboardInterrupt``) is raised. A
/// handler that raises after ``f()`` finished still discards the result.
///
/// Python runs signal handlers only on the main thread: called from any other
/// Python thread, the poll is a no-op and the call cannot be interrupted.
/// ``f`` must not touch Python objects.
template <class F>
auto interruptible(F&& f) -> decltype(f()) {
    actionet::CancellationToken token(check_python_signals);
    actionet::CancellationScope scope(&token);
    return run_interruptible(token, std::forward<F>(f));
}

/// @brief ``interruptible`` for entry points that take an ``ExecutionPolicy``.
///
/// Runs ``f(policy)`` with the token in ``policy.cancel``, without the thread-local
/// ``CancellationScope``.
template <class F>
auto interruptible(actionet::ExecutionPolicy policy, F&& f)
    -> decltype(f(std::declval<const actionet::ExecutionPolicy&>())) {
    actionet::CancellationToken token(check_python_signals);
    policy.cancel = &token;
    return run_interruptible(token, [&] { return f(policy); });
}

/// @brief ``interruptible`` with a default policy for ``thread_no`` threads.
template <class F>
auto interruptible(int thread_no, F&& f) -> decltype(f(std::declval<const actionet::ExecutionPolicy&>())) {
    return interruptible(actionet::policy_from_thread_no(thread_no), std::forward<F>(f));
}

/// @brief Policy of a binding that takes ``thread_no`` and ``verbose``.
inline actionet::ExecutionPolicy make_policy(int thread_no, bool verbose) {
    actionet::ExecutionPolicy policy = actionet::policy_from_thread_no(thread_no);
    policy.verbose = verbose;
    return policy;
}

/// @brief Run ``f(op)`` on a zero-copy operator over a dense array or scipy sparse matrix.
///
/// Runs through ``interruptible``: the GIL is released and Ctrl-C stops the solve at its next
/// cancellation point.  For sparse input, ``cache_transpose`` first builds the
/// operator's copy in the other format, which repays its cost in IRLB
/// (``caches_transpose``).
template <class F>
auto with_dense_operator(py::handle S, F&& f) {
    const Held<actionet::DenseView> held = held_dense(S, "S");
    const actionet::OrientedDense oriented = actionet::alias_oriented(held.view);
    return interruptible([&] { return f(actionet::DenseMatrixOperator(oriented)); });
}

/// @brief Whether a solve repays the operator's copy in the other format.
///
/// IRLB does, with 150 or more single-vector products (1.7x faster at 25k and 200k cells). Halko
/// multiplies 12 blocks: the copy saves 0.1 s at 25k cells, but costs 4 s and the size of the
/// input at 200k.
inline bool caches_transpose(int svd_algorithm) { return svd_algorithm == actionet::ALG_IRLB; }

template <class F>
auto with_sparse_operator(py::handle S, bool cache_transpose, F&& f) {
    const Held<actionet::SparseView> held = held_sparse(S);
    return interruptible([&] {
        actionet::SparseMatrixOperator op(held.view);
        if (cache_transpose) op.cache_transpose();
        return f(op);
    });
}

/// @brief Whether ``obj`` is a scipy sparse matrix or array.
bool is_scipy_sparse(py::handle obj);

/// @brief Run ``f(op)`` on whatever holds the matrix: a backed operator as it is, else
/// ``with_sparse_operator`` or ``with_dense_operator``. Runs through ``interruptible``.
template <class F>
auto with_operator(py::handle S, bool cache_transpose, F&& f)
    -> decltype(f(std::declval<const actionet::MatrixOperator&>())) {
    if (py::isinstance<actionet::MatrixOperator>(S)) {
        const auto op = S.cast<std::shared_ptr<actionet::MatrixOperator>>();
        if (!op) throw std::runtime_error("with_operator: operator is null");
        return interruptible([&] { return f(*op); });
    }
    if (is_scipy_sparse(S)) return with_sparse_operator(S, cache_transpose, f);
    return with_dense_operator(S, f);
}

/// @brief Validate SVD algorithm IDs accepted by the Python extension.
///
/// The Python API exposes only IRLB and Halko. Keep this guard in pybind
/// entry points so private ``actionet._core`` calls cannot bypass the public
/// Python wrapper's string validation.
inline void validate_python_svd_algorithm(int algorithm, const char* context) {
    if (algorithm == actionet::ALG_IRLB || algorithm == actionet::ALG_HALKO) {
        return;
    }
    throw std::runtime_error(
        std::string(context) + ": unsupported SVD algorithm id " +
        std::to_string(algorithm) + "; valid IDs: 0 (IRLB), 1 (Halko)");
}

// Owned float64 copy of a 2-D NumPy array, in one pass for any dtype and layout.
// Callers may modify the result.
arma::mat numpy_to_arma_mat(const py::array& arr);

// Owned sp_mat of a SciPy sparse matrix: held_sparse, then one to_sp_mat pass
// with the GIL released.
arma::sp_mat scipy_to_arma_sparse(py::handle scipy_sparse);

// Convert Armadillo dense matrix to NumPy array (Fortran-order, single memcpy)
py::array_t<double> arma_mat_to_numpy(const arma::mat& mat);

// r x c F-order array that takes over m's buffer (no copy).
py::array_t<double> move_to_numpy(arma::mat&& m);

// m (r x c, column-major) as a C-order c x r array that takes over its buffer
// (no copy), for cores that build the transpose of the result.
py::array_t<double> move_to_numpy_transposed(arma::mat&& m);

// 1-D array of m's n_elem values that takes over its buffer (no copy).
py::array_t<double> move_to_numpy_1d(arma::mat&& m);

// A vec becomes a 1-D array, never an n x 1 one.
inline py::array_t<double> move_to_numpy(arma::vec&& v) { return move_to_numpy_1d(std::move(v)); }

// Convert Armadillo dense matrix to C-contiguous NumPy array.
// Uses a cache-blocked (32x32) tiled transpose so both reads and writes hit
// L1; peak memory is unchanged vs a raw copy.  Optimal for downstream
// h5py/HDF5 writes which expect row-major data.
py::array_t<double> arma_mat_to_numpy_c(const arma::mat& mat);

// Convert Armadillo sparse matrix to SciPy CSC sparse matrix (direct internal copy)
py::object arma_sparse_to_scipy(const arma::sp_mat& sp_mat);

// SciPy CSR matrix (float32) that takes over the buffers of a graph. Only the row
// pointers are converted, or the indices if there are 2^31 edges or more.
// Marks has_sorted_indices and has_canonical_format true (the contract of assembleGraph).
py::object csr_graph_to_scipy(actionet::CSRGraph&& graph);

// Convert NumPy vector to Armadillo vector
arma::vec numpy_to_arma_vec(py::array_t<double, py::array::c_style | py::array::forcecast> arr);

// Convert Armadillo vector to NumPy array
py::array_t<double> arma_vec_to_numpy(const arma::vec& vec);

/// @brief Options of ``index_array``.
struct IndexOpts {
    bool allow_negative = false;    ///< -bound <= v < 0 counts from the end, as in numpy
    bool require_sorted = false;    ///< non-decreasing (increasing if duplicates are not allowed)
    bool allow_duplicates = true;
};

/// @brief ``index_array`` bound meaning "no upper bound".
constexpr std::uint64_t kNoIndexBound = std::numeric_limits<std::uint64_t>::max();

/// @brief The failure ``index_array`` reports, for callers that keep their own messages.
struct IndexArrayError : std::runtime_error {
    enum class Kind { NotOneD, Negative, OutOfBounds, Unsorted, Duplicate };
    IndexArrayError(Kind k, const std::string& what) : std::runtime_error(what), kind(k) {}
    Kind kind;
};

/// @brief Read a 1-D integer index array (any strides, order kept) into an ``arma::uvec``.
///
/// Integer arrays are read in their own dtype; anything else is converted
/// with ``forcecast`` to int64 first.  Values must lie in ``[0, bound)`` (in
/// ``[-bound, bound)`` with ``allow_negative``).  Throws ``IndexArrayError``.
arma::uvec index_array(py::handle obj, const char* name, std::uint64_t bound = kNoIndexBound,
                       IndexOpts opts = {});

/// @brief Copy a 1-D signed integer NumPy array into an ``arma::uvec``.
///
/// Thin wrapper over ``index_array`` with no bound, shared by
/// ``wp_annotation.cpp``, ``wp_io.cpp`` and ``wp_network.cpp``.
///
/// @tparam T  Element type of the source array (``int``, ``int64_t``, ...).
/// @param arr Source NumPy array (must be 1-D).
/// @param name Human-readable label used in error messages.
template <typename T>
arma::uvec int_array_to_uvec(const py::array_t<T>& arr, const char* name = "index array") {
    static_assert(std::is_integral<T>::value, "int_array_to_uvec requires an integer element type");
    return index_array(arr, name);
}

/// @brief Copy an Armadillo integer index vector (uword) into a NumPy array of
/// dtype ``T``.  Each call site picks the Python-visible dtype (typically
/// ``int`` for compactness or ``int64_t`` for full-range indices); the loop
/// body is trivially the same.  Kept in the header so all wrapper TUs share
/// a single implementation.
template <typename T>
py::array_t<T> arma_uvec_to_numpy(const arma::uvec& vec) {
    py::array_t<T> arr(vec.n_elem);
    auto buf = arr.request();
    auto* ptr = static_cast<T*>(buf.ptr);
    for (arma::uword i = 0; i < vec.n_elem; ++i) {
        ptr[i] = static_cast<T>(vec(i));
    }
    return arr;
}

/// @brief Copy an Armadillo signed integer vector (sword / ivec) into a NumPy
/// array of dtype ``T``.  Companion to ``arma_uvec_to_numpy``.
template <typename T>
py::array_t<T> arma_ivec_to_numpy(const arma::ivec& vec) {
    py::array_t<T> arr(vec.n_elem);
    auto buf = arr.request();
    auto* ptr = static_cast<T*>(buf.ptr);
    for (arma::uword i = 0; i < vec.n_elem; ++i) {
        ptr[i] = static_cast<T>(vec(i));
    }
    return arr;
}

/// @brief Parse a flexible singular-value argument (1D, Nx1, or 1xN) into arma::vec.
inline arma::vec parse_sigma(py::object d) {
    using sigma_array = py::array_t<double, py::array::c_style | py::array::forcecast>;
    sigma_array d_arr = d.cast<sigma_array>();
    py::buffer_info d_buf = d_arr.request();
    arma::uword n = 0;
    if (d_buf.ndim == 1) {
        n = static_cast<arma::uword>(d_buf.shape[0]);
    } else if (d_buf.ndim == 2 && (d_buf.shape[0] == 1 || d_buf.shape[1] == 1)) {
        n = static_cast<arma::uword>(d_buf.shape[0] * d_buf.shape[1]);
    } else {
        throw std::runtime_error("Expected singular values `d` to be a 1D vector or Nx1/1xN array");
    }
    arma::vec out(n);
    if (n > 0) {
        std::memcpy(out.memptr(), d_buf.ptr, static_cast<size_t>(n) * sizeof(double));
    }
    return out;
}

/// @brief Dispatch a callable to the concrete backed operator subtype.
///
/// ``op_base`` must be a ``std::shared_ptr<actionet::MatrixOperator>`` that
/// actually points to a ``BackedSparseMatrixOperator`` or
/// ``BackedDenseMatrixOperator``.  ``fn`` is invoked as ``fn(*concrete_op)``
/// with the appropriately-typed reference; use a generic (auto&) lambda so the
/// same body compiles against both sparse and dense operators.  Throws with a
/// ``context``-prefixed message if the pointer is null or the concrete type is
/// neither of the two supported backed operator classes.
template <typename F>
auto dispatch_backed_op(const std::shared_ptr<actionet::MatrixOperator>& op_base,
                        const char* context, F&& fn) {
    if (!op_base) {
        throw std::runtime_error(std::string(context) + ": operator is null");
    }
    if (auto* sparse_op = dynamic_cast<actionet::BackedSparseMatrixOperator*>(op_base.get())) {
        return fn(*sparse_op);
    }
    if (auto* dense_op = dynamic_cast<actionet::BackedDenseMatrixOperator*>(op_base.get())) {
        return fn(*dense_op);
    }
    throw std::runtime_error(std::string(context) + ": unsupported operator type");
}

#endif // WP_UTILS_H
