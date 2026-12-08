// Pybind11 interface utilities for ACTIONet
// Conversion functions between Python and C++ data structures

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

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace py = pybind11;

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
    actionet::CancellationToken token([] {
        py::gil_scoped_acquire gil;
        return PyErr_CheckSignals() != 0;
    });
    actionet::CancellationScope scope(&token);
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

// Convert NumPy array to Armadillo dense matrix
arma::mat numpy_to_arma_mat(py::array_t<double, py::array::c_style | py::array::forcecast> arr);

// Convert SciPy sparse matrix to Armadillo sparse matrix
arma::sp_mat scipy_to_arma_sparse(py::object scipy_sparse);

// Convert Armadillo dense matrix to NumPy array (Fortran-order, single memcpy)
py::array_t<double> arma_mat_to_numpy(const arma::mat& mat);

// Convert Armadillo dense matrix to C-contiguous NumPy array.
// Uses a cache-blocked (32x32) tiled transpose so both reads and writes hit
// L1; peak memory is unchanged vs a raw copy.  Optimal for downstream
// h5py/HDF5 writes which expect row-major data.
py::array_t<double> arma_mat_to_numpy_c(const arma::mat& mat);

// Convert Armadillo sparse matrix to SciPy CSC sparse matrix (direct internal copy)
py::object arma_sparse_to_scipy(const arma::sp_mat& sp_mat);

// Convert libactionet CSRGraph to SciPy CSR sparse matrix.
py::object csr_graph_to_scipy(const actionet::CSRGraph& graph);

// Convert NumPy vector to Armadillo vector
arma::vec numpy_to_arma_vec(py::array_t<double, py::array::c_style | py::array::forcecast> arr);

// Convert Armadillo vector to NumPy array
py::array_t<double> arma_vec_to_numpy(const arma::vec& vec);

/// @brief Copy a 1-D signed integer NumPy array into an ``arma::uvec``.
///
/// Consolidates the label / index unpacking loops that were previously
/// duplicated across ``wp_annotation.cpp``, ``wp_io.cpp``, and
/// ``wp_network.cpp``.  Enforces the same non-negative index invariant that
/// the original loops assumed but did not always check.
///
/// @tparam T  Element type of the source array (``int``, ``int64_t``, ...).
/// @param arr Source NumPy array (must be 1-D).
/// @param name Human-readable label used in error messages.
template <typename T>
arma::uvec int_array_to_uvec(const py::array_t<T>& arr, const char* name = "index array") {
    static_assert(std::is_integral<T>::value, "int_array_to_uvec requires an integer element type");

    if (arr.ndim() != 1) {
        throw std::runtime_error(
            std::string("Expected a 1D array for ") + name);
    }
    const auto view = arr.template unchecked<1>();
    const auto n = static_cast<arma::uword>(view.shape(0));
    arma::uvec out(n);
    for (arma::uword i = 0; i < n; ++i) {
        const T val = view(static_cast<py::ssize_t>(i));
        if (val < 0) {
            throw std::runtime_error(
                std::string(name) + " values must be non-negative; got " +
                std::to_string(val));
        }
        out(i) = static_cast<arma::uword>(val);
    }
    return out;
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

/// @brief Pack (S_r, sigma, U, A, B) into an arma::field<arma::mat> in Plan-02
/// public layout: {S_r (cells x k), sigma, U (genes x k), A, B}.
arma::field<arma::mat> pack_reduction_field(const arma::mat& S_r, const arma::vec& sigma,
                                            const arma::mat& U, const arma::mat& A,
                                            const arma::mat& B);

/// @brief Unpack a 5-element arma::field<arma::mat> in the Plan-02 layout
/// to a Python dict with keys ("S_r","sigma","U","A","B").
py::dict kernel_field_to_dict(const arma::field<arma::mat>& reduction);

/// @brief Convert a KernelReductionResult struct to a Python dict with keys
/// ("S_r","sigma","U","A","B"). Used by reduce_kernel / orthogonalize APIs.
py::dict kernel_result_to_dict(const actionet::KernelReductionResult& res);

/// @brief Parse a flexible singular-value argument (1D, Nx1, or 1xN) into arma::vec.
inline arma::vec parse_sigma(py::object d) {
    using sigma_array = py::array_t<double, py::array::c_style | py::array::forcecast>;
    sigma_array d_arr = d.cast<sigma_array>();
    py::buffer_info d_buf = d_arr.request();
    auto* ptr = static_cast<double*>(d_buf.ptr);
    if (d_buf.ndim == 1) {
        return arma::vec(ptr, static_cast<arma::uword>(d_buf.shape[0]), true, true);
    }
    if (d_buf.ndim == 2 && (d_buf.shape[0] == 1 || d_buf.shape[1] == 1)) {
        return arma::vec(ptr, static_cast<arma::uword>(d_buf.shape[0] * d_buf.shape[1]), true, true);
    }
    throw std::runtime_error("Expected singular values `d` to be a 1D vector or Nx1/1xN array");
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
