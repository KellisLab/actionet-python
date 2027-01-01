// Pybind11 interface utilities for ACTIONet
// Conversion functions between Python and C++ data structures

#include "wp_utils.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::atomic<std::uint64_t> g_bytes_copied{0};
std::atomic<std::uint64_t> g_passes{0};

template <typename SizeT>
py::ssize_t checked_py_size(SizeT value, const char* name) {
    if (value > static_cast<SizeT>(std::numeric_limits<py::ssize_t>::max())) {
        throw std::runtime_error(std::string(name) + " exceeds Python array limits");
    }
    return static_cast<py::ssize_t>(value);
}

template <typename IndexT>
bool fits_sparse_index_type(const arma::sp_mat& sp_mat) {
    constexpr arma::uword index_max = static_cast<arma::uword>(std::numeric_limits<IndexT>::max());
    return sp_mat.n_rows <= index_max && sp_mat.n_cols <= index_max && sp_mat.n_nonzero <= index_max;
}

template <typename IndexT>
bool fits_sparse_index_type(const actionet::CSRGraph& graph) {
    constexpr actionet::CSROffset index_max =
        static_cast<actionet::CSROffset>(std::numeric_limits<IndexT>::max());
    return graph.n <= index_max && graph.nnz() <= index_max;
}

template <typename IndexT>
py::object arma_sparse_to_scipy_csr_impl(const arma::sp_mat& sp_mat) {
    py::module_ scipy_sparse = py::module_::import("scipy.sparse");

    const py::ssize_t n_rows = checked_py_size(sp_mat.n_rows, "Sparse matrix row count");
    const py::ssize_t n_cols = checked_py_size(sp_mat.n_cols, "Sparse matrix column count");
    const py::ssize_t nnz = checked_py_size(sp_mat.n_nonzero, "Sparse matrix nnz");

    py::array_t<double> data(nnz);
    py::array_t<IndexT> indices(nnz);
    py::array_t<IndexT> indptr(n_rows + 1);

    double* data_ptr = data.mutable_data();
    IndexT* indices_ptr = indices.mutable_data();
    IndexT* indptr_ptr = indptr.mutable_data();

    std::fill(indptr_ptr, indptr_ptr + n_rows + 1, IndexT{0});

    for (arma::sp_mat::const_iterator it = sp_mat.begin(); it != sp_mat.end(); ++it) {
        ++indptr_ptr[static_cast<py::ssize_t>(it.row()) + 1];
    }

    for (py::ssize_t row = 0; row < n_rows; ++row) {
        indptr_ptr[row + 1] += indptr_ptr[row];
    }

    std::vector<IndexT> next_offset(static_cast<size_t>(n_rows));
    std::copy(indptr_ptr, indptr_ptr + n_rows, next_offset.begin());

    for (arma::sp_mat::const_iterator it = sp_mat.begin(); it != sp_mat.end(); ++it) {
        const size_t row = static_cast<size_t>(it.row());
        const IndexT dest = next_offset[row]++;
        indices_ptr[dest] = static_cast<IndexT>(it.col());
        data_ptr[dest] = *it;
    }

    record_marshal_copy(data.nbytes() + indices.nbytes() + indptr.nbytes());
    return scipy_sparse.attr("csr_matrix")(
        py::make_tuple(data, indices, indptr),
        py::make_tuple(n_rows, n_cols)
    );
}

// Directly export Armadillo sp_mat as scipy CSC by reading its internal CSC storage.
// Armadillo stores sp_mat in CSC format internally, so this avoids any conversion.
template <typename IndexT>
py::object arma_sparse_to_scipy_csc_impl(const arma::sp_mat& sp_mat) {
    py::module_ scipy_sparse = py::module_::import("scipy.sparse");

    const py::ssize_t n_rows = checked_py_size(sp_mat.n_rows, "Sparse matrix row count");
    const py::ssize_t n_cols = checked_py_size(sp_mat.n_cols, "Sparse matrix column count");
    const py::ssize_t nnz    = checked_py_size(sp_mat.n_nonzero, "Sparse matrix nnz");

    py::array_t<double>  data(nnz);
    py::array_t<IndexT>  indices(nnz);            // row indices
    py::array_t<IndexT>  indptr(n_cols + 1);      // column pointers

    double* data_ptr    = data.mutable_data();
    IndexT* indices_ptr = indices.mutable_data();
    IndexT* indptr_ptr  = indptr.mutable_data();

    // Armadillo sp_mat internals are accessible via col_ptrs and row_indices.
    const arma::uword* arma_col_ptrs   = sp_mat.col_ptrs;
    const arma::uword* arma_row_ind    = sp_mat.row_indices;
    const double*      arma_vals       = sp_mat.values;

    for (py::ssize_t j = 0; j <= n_cols; ++j) {
        indptr_ptr[j] = static_cast<IndexT>(arma_col_ptrs[j]);
    }
    for (py::ssize_t i = 0; i < nnz; ++i) {
        indices_ptr[i] = static_cast<IndexT>(arma_row_ind[i]);
        data_ptr[i]    = arma_vals[i];
    }

    record_marshal_copy(data.nbytes() + indices.nbytes() + indptr.nbytes());
    return scipy_sparse.attr("csc_matrix")(
        py::make_tuple(data, indices, indptr),
        py::make_tuple(n_rows, n_cols)
    );
}

// 1-D array of As over v's buffer (Ts of the same size), owned by a capsule; no copy.
template <class As, class T>
py::array_t<As> adopt_vector(std::vector<T>&& v) {
    static_assert(sizeof(As) == sizeof(T), "adopt_vector reinterprets the elements");
    if (v.empty()) return py::array_t<As>(0);
    auto owner = std::make_unique<std::vector<T>>(std::move(v));
    const py::ssize_t size = checked_py_size(owner->size(), "Sparse matrix array length");
    const As* data = reinterpret_cast<const As*>(owner->data());
    py::capsule base(owner.get(), [](void* p) { delete static_cast<std::vector<T>*>(p); });
    owner.release();
    return py::array_t<As>({size}, {static_cast<py::ssize_t>(sizeof(As))}, data, base);
}

template <class To, class T>
py::array_t<To> convert_vector(const std::vector<T>& v) {
    py::array_t<To> out(checked_py_size(v.size(), "Sparse matrix array length"));
    std::transform(v.begin(), v.end(), out.mutable_data(), [](T x) { return static_cast<To>(x); });
    record_marshal_copy(static_cast<std::size_t>(out.nbytes()));
    return out;
}

// numpy -> views ======================================================================================================

// arr's dtype as a view dtype, if it is one (native byte order).
bool view_dtype(const py::array& arr, actionet::DType& out) {
    using actionet::DType;
    if (py::isinstance<py::array_t<double>>(arr)) {
        out = DType::F64;
    } else if (py::isinstance<py::array_t<float>>(arr)) {
        out = DType::F32;
    } else if (py::isinstance<py::array_t<std::int32_t>>(arr)) {
        out = DType::I32;
    } else if (py::isinstance<py::array_t<std::int64_t>>(arr)) {
        out = DType::I64;
    } else if (py::isinstance<py::array_t<std::uint32_t>>(arr)) {
        out = DType::U32;
    } else if (py::isinstance<py::array_t<std::uint64_t>>(arr)) {
        out = DType::U64;
    } else {
        return false;
    }
    return true;
}

// Every element is aligned for its type (views read elements through typed pointers).
// Empty arrays dereference nothing, and length-1 axes never step their stride, matching NumPy.
bool elements_aligned(const py::array& arr) {
    if (arr.size() == 0) return true;
    const auto itemsize = static_cast<std::uintptr_t>(arr.itemsize());
    if (reinterpret_cast<std::uintptr_t>(arr.data()) % itemsize != 0) return false;
    for (py::ssize_t d = 0; d < arr.ndim(); ++d) {
        if (arr.shape(d) <= 1) continue;
        if (static_cast<std::uintptr_t>(arr.strides(d)) % itemsize != 0) return false;
    }
    return true;
}

// arr (2-D) as a DenseView, if its dtype and strides allow one.
bool dense_view_of(const py::array& arr, actionet::DenseView& out) {
    actionet::DType dtype;
    if (!view_dtype(arr, dtype) || !elements_aligned(arr)) return false;
    const auto itemsize = static_cast<py::ssize_t>(arr.itemsize());
    out.dtype = dtype;
    out.rows = static_cast<int64_t>(arr.shape(0));
    out.cols = static_cast<int64_t>(arr.shape(1));
    out.writable = arr.writeable();
    if (arr.size() == 0) {
        out.data = nullptr;
        out.rs = 1;
        out.cs = out.rows;
        return true;
    }
    out.data = const_cast<void*>(arr.data());
    out.rs = out.rows <= 1 ? 1 : static_cast<int64_t>(arr.strides(0) / itemsize);
    out.cs = out.cols <= 1 ? out.rows : static_cast<int64_t>(arr.strides(1) / itemsize);
    return true;
}

// NPY_ARRAY_ALIGNED. Without it, numpy hands a misaligned array of the right dtype back
// as it is.
constexpr int kAligned = 0x0100;

// arr as float64 (one numpy conversion), for dtypes and strides views do not cover.
// Order: 0 keeps arr's, or py::array::c_style / f_style.
template <int Order = 0>
py::array as_float64(const py::array& arr) {
    py::array out = py::array_t<double, Order | kAligned | py::array::forcecast>(arr);
    record_marshal_copy(static_cast<std::size_t>(out.nbytes()));
    return out;
}

// obj as a 2-D array; converted is set if it was not a numpy array.
py::array as_array_2d(py::handle obj, const char* name, bool& converted) {
    py::array arr;
    if (py::isinstance<py::array>(obj)) {
        arr = py::reinterpret_borrow<py::array>(obj);
    } else {
        arr = py::array::ensure(obj);
        if (!arr) {
            throw std::invalid_argument(std::string(name) + ": expected an array");
        }
        record_marshal_copy(static_cast<std::size_t>(arr.nbytes()));
        converted = true;
    }
    if (arr.ndim() != 2) {
        throw std::invalid_argument(std::string(name) + ": expected a 2D array, got " + std::to_string(arr.ndim()) + "D");
    }
    return arr;
}

Held<actionet::DenseView> hold_view(const actionet::DenseView& v, py::array arr, bool aliased) {
    Held<actionet::DenseView> held;
    held.view = v;
    held.owners.push_back(std::move(arr));
    held.aliased = aliased;
    return held;
}

// materialize() with the GIL released, counted as one pass.
arma::mat materialize_counted(const actionet::DenseView& v) {
    arma::mat out = [&] {
        py::gil_scoped_release release;
        return actionet::materialize(v);
    }();
    record_marshal_copy(out.n_elem * sizeof(double));
    return out;
}

// Convert a 2-D array that dense_view_of() rejected into an aligned float64 array
// with a populated DenseView, falling back to an explicit np.copyto if needed.
py::array ensure_float64_view(const py::array& arr, const char* context, actionet::DenseView& v) {
    py::array out = as_float64(arr);
    if (!dense_view_of(out, v)) {
        out = py::array(py::dtype::of<double>(), {arr.shape(0), arr.shape(1)});
        py::module_::import("numpy").attr("copyto")(out, arr);
        record_marshal_copy(static_cast<std::size_t>(out.nbytes()));
        actionet::throw_if(!dense_view_of(out, v), context, ": failed to build dense view");
    }
    return out;
}

// scipy -> views ======================================================================================================

std::string scipy_format(const py::module_& scipy_sparse, const py::handle& obj) {
    if (!scipy_sparse.attr("issparse")(obj).cast<bool>()) return {};
    return obj.attr("format").cast<std::string>();
}

std::size_t sparse_nbytes(const py::handle& m) {
    std::size_t total = 0;
    for (const char* name : {"data", "indices", "indptr"}) {
        total += static_cast<std::size_t>(m.attr(name).attr("nbytes").cast<py::ssize_t>());
    }
    return total;
}

// arr as a 1-D C-contiguous aligned T array: arr itself if it already is one,
// else one numpy conversion.
template <class T>
py::array as_contiguous(const py::array& arr, bool& converted) {
    if (py::isinstance<py::array_t<T>>(arr) && (arr.flags() & py::array::c_style) && elements_aligned(arr)) {
        return arr;
    }
    py::array out = py::array_t<T, py::array::c_style | kAligned | py::array::forcecast>(arr);
    record_marshal_copy(static_cast<std::size_t>(out.nbytes()));
    converted = true;
    return out;
}

template <class I, class V>
struct OwnedSparse {
    std::vector<I> indptr;
    std::vector<I> indices;
    std::vector<V> values;
};

// Sorts each slice (ties in stored order) and sums its duplicates in that
// order, in the value dtype as scipy's sum_duplicates does; explicit zeros stay.
// Checks indptr and index ranges, which the sort reads anyway.
template <class I, class V>
std::shared_ptr<OwnedSparse<I, V>> canonicalize(const actionet::SparseView& v) {
    const I* indptr = static_cast<const I*>(v.indptr);
    const I* indices = static_cast<const I*>(v.indices);
    const V* values = static_cast<const V*>(v.values);
    const int64_t outer = v.outer();
    const int64_t inner = v.inner();
    const int64_t nnz = v.nnz;

    auto out = std::make_shared<OwnedSparse<I, V>>();
    out->indptr.resize(static_cast<std::size_t>(outer) + 1);
    out->indices.reserve(static_cast<std::size_t>(std::max<int64_t>(nnz, 1)));
    out->values.reserve(static_cast<std::size_t>(std::max<int64_t>(nnz, 1)));
    out->indices.resize(static_cast<std::size_t>(nnz));
    out->values.resize(static_cast<std::size_t>(nnz));
    I* out_indices = out->indices.data();
    V* out_values = out->values.data();
    I* counts = out->indptr.data() + 1;

    const int64_t first = static_cast<int64_t>(indptr[0]);
    actionet::throw_if(first != 0, "sparse matrix: indptr[0] must be 0, got ", first);
    constexpr int64_t kSlicesPerTask = 256;
    const int64_t n_tasks = (outer + kSlicesPerTask - 1) / kSlicesPerTask;
    actionet::parallel_for_safe(0, n_tasks, actionet::ExecutionPolicy{}, actionet::Schedule::Dynamic(1),
                                [&](std::ptrdiff_t t) {
        std::vector<int64_t> order;
        const int64_t q_end = std::min(outer, (t + 1) * kSlicesPerTask);
        for (int64_t q = t * kSlicesPerTask; q < q_end; ++q) {
            const auto p0 = static_cast<int64_t>(indptr[q]);
            const auto p1 = static_cast<int64_t>(indptr[q + 1]);
            actionet::throw_if(p0 < 0 || p1 < p0 || p1 > nnz,
                               "sparse matrix: indptr must be non-decreasing within [0, nnz]");
            bool sorted = true;
            for (int64_t p = p0; p < p1; ++p) {
                actionet::throw_if(indices[p] < 0 || static_cast<int64_t>(indices[p]) >= inner,
                                   "sparse matrix: index ", indices[p], " out of range [0, ", inner, ")");
                sorted = sorted && (p == p0 || indices[p - 1] <= indices[p]);
            }
            const auto emit = [&](auto position) {
                int64_t w = p0;
                for (int64_t k = 0; k < p1 - p0;) {
                    const I index = indices[position(k)];
                    V sum = values[position(k)];
                    for (++k; k < p1 - p0 && indices[position(k)] == index; ++k) sum += values[position(k)];
                    out_indices[w] = index;
                    out_values[w] = sum;
                    ++w;
                }
                counts[q] = static_cast<I>(w - p0);
            };
            if (sorted) {
                emit([p0](int64_t k) { return p0 + k; });
            } else {
                order.resize(static_cast<std::size_t>(p1 - p0));
                std::iota(order.begin(), order.end(), p0);
                std::sort(order.begin(), order.end(), [indices](int64_t a, int64_t b) {
                    return indices[a] < indices[b] || (indices[a] == indices[b] && a < b);
                });
                emit([&order](int64_t k) { return order[static_cast<std::size_t>(k)]; });
            }
        }
    });

    // Prefix-sum the counts; with duplicates removed, slide each slice left
    // from its old offset to its new one.
    out->indptr[0] = 0;
    std::partial_sum(out->indptr.begin(), out->indptr.end(), out->indptr.begin());
    const auto new_nnz = static_cast<int64_t>(out->indptr[static_cast<std::size_t>(outer)]);
    if (new_nnz != nnz) {
        for (int64_t q = 0; q < outer; ++q) {
            const auto src = static_cast<std::size_t>(indptr[q]);
            const auto dst = static_cast<std::size_t>(out->indptr[static_cast<std::size_t>(q)]);
            const auto len = static_cast<std::size_t>(out->indptr[static_cast<std::size_t>(q) + 1]) - dst;
            if (src == dst) continue;
            std::copy(out_indices + src, out_indices + src + len, out_indices + dst);
            std::copy(out_values + src, out_values + src + len, out_values + dst);
        }
        out->indices.resize(static_cast<std::size_t>(new_nnz));
        out->values.resize(static_cast<std::size_t>(new_nnz));
    }
    return out;
}

// Points held.view at canonical owned buffers built from held.view.
template <class I, class V>
void canonicalize_into(Held<actionet::SparseView>& held) {
    auto owned = [&] {
        py::gil_scoped_release release;
        return canonicalize<I, V>(held.view);
    }();
    actionet::SparseView& v = held.view;
    v.nnz = static_cast<int64_t>(owned->indices.size());
    v.indptr = owned->indptr.data();
    v.indices = owned->indices.data();
    v.values = owned->values.data();
    v.canonical = true;
    record_marshal_copy(owned->indptr.size() * sizeof(I) + owned->indices.size() * sizeof(I) +
                        owned->values.size() * sizeof(V));
    held.owned = std::move(owned);
    held.owners.clear();
    held.aliased = false;
}

// Verifies indptr and index bounds on a view marked canonical, and returns false if any
// slice is unsorted or contains duplicate indices so held_sparse can canonicalize it.
template <class I>
bool verify_canonical_sparse(const actionet::SparseView& v) {
    const I* indptr = static_cast<const I*>(v.indptr);
    const I* indices = static_cast<const I*>(v.indices);
    const int64_t outer = v.outer();
    const int64_t inner = v.inner();
    const int64_t nnz = v.nnz;
    const int64_t first = static_cast<int64_t>(indptr[0]);
    actionet::throw_if(first != 0, "sparse matrix: indptr[0] must be 0, got ", first);

    // Each slice's bounds are checked against [0, nnz] before its entries are read, so tasks can
    // take the slices in any order.
    constexpr int64_t kEntriesPerTask = int64_t(1) << 18;
    const int64_t n_tasks = std::min(outer, (nnz + outer) / kEntriesPerTask + 1);
    const auto first_slice = [&](int64_t task) {
        return outer / n_tasks * task + outer % n_tasks * task / n_tasks;
    };
    // On libgomp, num_threads(k) with 1 < k < max_threads shrinks the cached thread pool;
    // keep the full team for multi-task scans on GNU/unknown runtimes.
    actionet::ExecutionPolicy pol;
    if (n_tasks <= 1) {
        pol.n_threads = 1;
    } else {
#if defined(ACTIONET_OPENMP_RUNTIME_LLVM) || defined(ACTIONET_OPENMP_RUNTIME_INTEL)
        pol.n_threads = pol.resolved_threads(n_tasks);
#endif
    }
    std::atomic<bool> strictly_sorted{true};
    actionet::parallel_for_safe(0, n_tasks, pol, actionet::Schedule::Dynamic(1), [&](std::ptrdiff_t task) {
        bool sorted = true;
        const int64_t q_end = first_slice(task + 1);
        for (int64_t q = first_slice(task); q < q_end; ++q) {
            const int64_t p0 = static_cast<int64_t>(indptr[q]);
            const int64_t p1 = static_cast<int64_t>(indptr[q + 1]);
            actionet::throw_if(p0 < 0 || p1 < p0 || p1 > nnz,
                               "sparse matrix: indptr must be non-decreasing within [0, nnz]");
            int64_t prev_idx = -1;
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t idx = static_cast<int64_t>(indices[p]);
                actionet::throw_if(idx < 0 || idx >= inner,
                                   "sparse matrix: index ", idx, " out of range [0, ", inner, ")");
                if (idx <= prev_idx) sorted = false;
                prev_idx = idx;
            }
        }
        if (!sorted) strictly_sorted.store(false, std::memory_order_relaxed);
    });
    return strictly_sorted.load();
}

// index arrays ========================================================================================================

template <class T>
void read_index_array(const py::array& arr, const char* name, std::uint64_t bound, const IndexOpts& opts,
                      arma::uvec& out) {
    const auto view = py::reinterpret_borrow<py::array_t<T>>(arr).template unchecked<1>();
    const py::ssize_t n = view.shape(0);
    out.set_size(static_cast<arma::uword>(n));
    const auto out_of_bounds = [&](T val) {
        return IndexArrayError(IndexArrayError::Kind::OutOfBounds, std::string(name) + " index " + std::to_string(val) +
                                                                       " is out of bounds for size " +
                                                                       std::to_string(bound));
    };
    for (py::ssize_t i = 0; i < n; ++i) {
        const T val = view(i);
        std::uint64_t index = static_cast<std::uint64_t>(val);
        if constexpr (std::is_signed<T>::value) {
            if (val < 0) {
                if (!opts.allow_negative) {
                    throw IndexArrayError(IndexArrayError::Kind::Negative,
                                          std::string(name) + " values must be non-negative; got " + std::to_string(val));
                }
                const std::uint64_t magnitude = std::uint64_t{0} - static_cast<std::uint64_t>(val);
                if (magnitude > bound) throw out_of_bounds(val);
                index = bound - magnitude;
            }
        }
        if (index >= bound) throw out_of_bounds(val);
        out[static_cast<arma::uword>(i)] = index;
    }
}

void check_index_order(const arma::uvec& idx, const char* name, std::uint64_t bound, const IndexOpts& opts) {
    if (opts.require_sorted) {
        for (arma::uword i = 1; i < idx.n_elem; ++i) {
            if (idx[i] < idx[i - 1] || (!opts.allow_duplicates && idx[i] == idx[i - 1])) {
                throw IndexArrayError(IndexArrayError::Kind::Unsorted,
                                      std::string(name) + (opts.allow_duplicates ? " must be sorted (non-decreasing)"
                                                                                 : " must be strictly increasing"));
            }
        }
        return;
    }
    if (opts.allow_duplicates || idx.n_elem < 2) return;
    const auto duplicate = [&](std::uint64_t value) {
        return IndexArrayError(IndexArrayError::Kind::Duplicate,
                               std::string(name) + " contains duplicate index " + std::to_string(value));
    };
    if (bound != kNoIndexBound && bound <= 8 * static_cast<std::uint64_t>(idx.n_elem) + 64) {
        std::vector<bool> seen(static_cast<std::size_t>(bound), false);
        for (const arma::uword value : idx) {
            if (seen[static_cast<std::size_t>(value)]) throw duplicate(value);
            seen[static_cast<std::size_t>(value)] = true;
        }
        return;
    }
    std::vector<std::uint64_t> sorted(idx.begin(), idx.end());
    std::sort(sorted.begin(), sorted.end());
    const auto it = std::adjacent_find(sorted.begin(), sorted.end());
    if (it != sorted.end()) throw duplicate(*it);
}

} // namespace

// marshalling counters ================================================================================================

void record_marshal_copy(std::size_t bytes) noexcept {
    g_bytes_copied.fetch_add(bytes, std::memory_order_relaxed);
    g_passes.fetch_add(1, std::memory_order_relaxed);
}

MarshalCounts marshal_counts(bool reset) {
    MarshalCounts counts;
    if (reset) {
        counts.bytes_copied = g_bytes_copied.exchange(0, std::memory_order_relaxed);
        counts.passes = g_passes.exchange(0, std::memory_order_relaxed);
    } else {
        counts.bytes_copied = g_bytes_copied.load(std::memory_order_relaxed);
        counts.passes = g_passes.load(std::memory_order_relaxed);
    }
    return counts;
}

// views ===============================================================================================================

Held<actionet::DenseView> hold_materialized(const actionet::DenseView& v) {
    Held<actionet::DenseView> held;
    auto owned = std::make_shared<arma::mat>(materialize_counted(v));
    held.view = actionet::view_of(*owned);
    held.owned = std::move(owned);
    return held;
}

Held<actionet::DenseView> held_dense_any(py::handle obj, const char* name) {
    bool converted = false;
    py::array arr = as_array_2d(obj, name, converted);
    actionet::DenseView v;
    if (!dense_view_of(arr, v)) {
        arr = ensure_float64_view(arr, name, v);
        converted = true;
    }
    return hold_view(v, std::move(arr), !converted);
}

Held<actionet::DenseView> held_dense(py::handle obj, const char* name) {
    Held<actionet::DenseView> held = held_dense_any(obj, name);
    const actionet::DenseView& v = held.view;
    if (v.dtype == actionet::DType::F64 && (v.f_contiguous() || v.c_contiguous())) return held;
    return hold_materialized(v);
}

Held<actionet::DenseView> held_dense_f(py::handle obj, const char* name, bool transposed) {
    bool converted = false;
    py::array arr = as_array_2d(obj, name, converted);
    actionet::DenseView v;
    if (!dense_view_of(arr, v)) {
        // Straight into the wanted order, so this is the only copy.
        arr = transposed ? as_float64<py::array::c_style>(arr) : as_float64<py::array::f_style>(arr);
        converted = true;
        actionet::throw_if(!dense_view_of(arr, v), name, ": failed to build dense view");
    }
    if (transposed) v = v.t();
    if (v.dtype == actionet::DType::F64 && v.f_contiguous()) return hold_view(v, std::move(arr), !converted);
    return hold_materialized(v);
}

bool is_scipy_sparse(py::handle obj) {
    return py::module_::import("scipy.sparse").attr("issparse")(obj).cast<bool>();
}

Held<actionet::SparseView> held_sparse(py::handle obj, const char* name) {
    using actionet::DType;
    Held<actionet::SparseView> held;
    py::module_ scipy_sparse = py::module_::import("scipy.sparse");
    py::object m = py::reinterpret_borrow<py::object>(obj);
    bool converted = false;

    std::string format = scipy_format(scipy_sparse, m);
    if (format != "csr" && format != "csc") {
        m = m.attr("tocsc")();
        format = scipy_format(scipy_sparse, m);
        if (format != "csc") {
            throw std::runtime_error(std::string(name) + ": tocsc() did not return a scipy CSC matrix");
        }
        record_marshal_copy(sparse_nbytes(m));
        converted = true;
    }
    const bool csr = format == "csr";
    const char* label = csr ? "CSR" : "CSC";

    const auto shape = m.attr("shape").cast<std::pair<py::ssize_t, py::ssize_t>>();
    if (shape.first < 0 || shape.second < 0) {
        throw std::runtime_error("Sparse matrix shape must be non-negative");
    }
    py::array data = py::array::ensure(m.attr("data"));
    py::array indices = py::array::ensure(m.attr("indices"));
    py::array indptr = py::array::ensure(m.attr("indptr"));
    if (!data || !indices || !indptr || data.ndim() != 1 || indices.ndim() != 1 || indptr.ndim() != 1) {
        throw std::runtime_error(std::string(name) + ": data, indices and indptr must be 1-D arrays");
    }

    const bool f32 = py::isinstance<py::array_t<float>>(data);
    data = f32 ? as_contiguous<float>(data, converted) : as_contiguous<double>(data, converted);
    const bool i32 = py::isinstance<py::array_t<std::int32_t>>(indices) &&
                     py::isinstance<py::array_t<std::int32_t>>(indptr);
    if (i32) {
        indices = as_contiguous<std::int32_t>(indices, converted);
        indptr = as_contiguous<std::int32_t>(indptr, converted);
    } else {
        indices = as_contiguous<std::int64_t>(indices, converted);
        indptr = as_contiguous<std::int64_t>(indptr, converted);
    }

    actionet::SparseView& v = held.view;
    v.fmt = csr ? actionet::SparseFormat::CSR : actionet::SparseFormat::CSC;
    v.rows = static_cast<int64_t>(shape.first);
    v.cols = static_cast<int64_t>(shape.second);
    v.indptr = indptr.data();
    v.indptr_t = i32 ? DType::I32 : DType::I64;
    v.indices = indices.data();
    v.index_t = v.indptr_t;
    v.values = data.data();
    v.value_t = f32 ? DType::F32 : DType::F64;

    if (static_cast<int64_t>(indptr.shape(0)) != v.outer() + 1) {
        throw std::runtime_error(std::string("Invalid ") + label + " indptr length");
    }
    const int64_t first = i32 ? static_cast<const std::int32_t*>(v.indptr)[0]
                              : static_cast<const std::int64_t*>(v.indptr)[0];
    const int64_t last = i32 ? static_cast<const std::int32_t*>(v.indptr)[v.outer()]
                             : static_cast<const std::int64_t*>(v.indptr)[v.outer()];
    if (first != 0) {
        throw std::invalid_argument(std::string("sparse matrix: ") + label + " indptr[0] must be 0, got " +
                                    std::to_string(first));
    }
    const auto data_len = static_cast<int64_t>(data.shape(0));
    const auto idx_len = static_cast<int64_t>(indices.shape(0));
    if (last < 0 || last > data_len || last > idx_len) {
        if (idx_len != data_len) {
            throw std::runtime_error(std::string(label) + " indices and data lengths differ");
        }
        throw std::runtime_error(std::string(label) + " indptr does not match data length");
    }
    v.nnz = last;

    const py::object canonical = py::getattr(m, "has_canonical_format", py::none());
    v.canonical = !canonical.is_none() && canonical.cast<bool>();
    if (v.canonical) {
        const bool verified = [&] {
            py::gil_scoped_release release;
            return i32 ? verify_canonical_sparse<std::int32_t>(v) : verify_canonical_sparse<std::int64_t>(v);
        }();
        v.canonical = verified;
    }
    held.owners = {m, data, indices, indptr};
    held.aliased = !converted;
    if (!v.canonical) {
        if (i32) {
            f32 ? canonicalize_into<std::int32_t, float>(held) : canonicalize_into<std::int32_t, double>(held);
        } else {
            f32 ? canonicalize_into<std::int64_t, float>(held) : canonicalize_into<std::int64_t, double>(held);
        }
    }
    return held;
}

// numpy / scipy -> Armadillo ==========================================================================================

arma::mat numpy_to_arma_mat(const py::array& arr) {
    if (arr.ndim() != 2) {
        throw std::invalid_argument("Expected a 2D array, got " + std::to_string(arr.ndim()) + "D");
    }
    actionet::DenseView v;
    py::array converted;
    if (!dense_view_of(arr, v)) {
        converted = ensure_float64_view(arr, "numpy_to_arma_mat", v);
    }
    return materialize_counted(v);
}

arma::sp_mat scipy_to_arma_sparse(py::handle scipy_sparse) {
    const Held<actionet::SparseView> held = held_sparse(scipy_sparse);
    arma::sp_mat out = [&] {
        py::gil_scoped_release release;
        return actionet::to_sp_mat(held.view);
    }();
    record_marshal_copy(out.n_nonzero * (sizeof(arma::uword) + sizeof(double)) + (out.n_cols + 1) * sizeof(arma::uword));
    return out;
}

// Armadillo -> numpy / scipy ==========================================================================================

// Convert Armadillo dense matrix to NumPy array (Fortran-order, single memcpy)
py::array_t<double> arma_mat_to_numpy(const arma::mat& mat) {
    // Armadillo is column-major (Fortran order).  Return a Fortran-order NumPy
    // array with matching strides so the data can be copied with a single memcpy
    // rather than an element-by-element loop.
    const py::ssize_t n_rows = static_cast<py::ssize_t>(mat.n_rows);
    const py::ssize_t n_cols = static_cast<py::ssize_t>(mat.n_cols);
    const py::ssize_t elem   = static_cast<py::ssize_t>(sizeof(double));

    // Fortran-order strides: stride[0]=1 element, stride[1]=n_rows elements
    std::vector<py::ssize_t> shape   = {n_rows, n_cols};
    std::vector<py::ssize_t> strides = {elem, n_rows * elem};

    py::array_t<double> arr(shape, strides);
    if (mat.n_elem > 0) {
        std::memcpy(arr.mutable_data(), mat.memptr(), mat.n_elem * sizeof(double));
    }
    record_marshal_copy(mat.n_elem * sizeof(double));
    return arr;
}

namespace {
// shape x strides (in bytes) array over m's buffer, owned by a capsule; no copy
// unless m does not own its memory.
py::array_t<double> adopt_mat(arma::mat&& m, std::vector<py::ssize_t> shape, std::vector<py::ssize_t> strides) {
    if (m.n_elem == 0) {
        return py::array_t<double>(std::move(shape), std::move(strides));
    }
    std::unique_ptr<arma::mat> owner;
    if (m.mem_state == 0) {
        owner = std::make_unique<arma::mat>(std::move(m));
    } else {
        owner = std::make_unique<arma::mat>(m);
        record_marshal_copy(owner->n_elem * sizeof(double));
    }
    const double* data = owner->memptr();
    py::capsule base(owner.get(), [](void* p) { delete static_cast<arma::mat*>(p); });
    owner.release();
    return py::array_t<double>(std::move(shape), std::move(strides), data, base);
}
} // namespace

py::array_t<double> move_to_numpy(arma::mat&& m) {
    const auto n_rows = static_cast<py::ssize_t>(m.n_rows);
    const auto n_cols = static_cast<py::ssize_t>(m.n_cols);
    const auto elem = static_cast<py::ssize_t>(sizeof(double));
    return adopt_mat(std::move(m), {n_rows, n_cols}, {elem, n_rows * elem});
}

py::array_t<double> move_to_numpy_transposed(arma::mat&& m) {
    const auto n_rows = static_cast<py::ssize_t>(m.n_rows);
    const auto n_cols = static_cast<py::ssize_t>(m.n_cols);
    const auto elem = static_cast<py::ssize_t>(sizeof(double));
    return adopt_mat(std::move(m), {n_cols, n_rows}, {n_rows * elem, elem});
}

py::array_t<double> move_to_numpy_1d(arma::mat&& m) {
    const auto n = static_cast<py::ssize_t>(m.n_elem);
    return adopt_mat(std::move(m), {n}, {static_cast<py::ssize_t>(sizeof(double))});
}

// Convert Armadillo dense matrix to C-contiguous (row-major) NumPy array.
// Performs a column-major -> row-major transpose during the copy.  Uses a
// cache-blocked (32x32 double) tiled traversal so both source reads and
// destination writes hit L1 within each tile; no extra allocation beyond the
// returned NumPy array.  Selected empirically from a four-variant bench
// (scalar / mat.t()+memcpy / tiled / OpenMP tiled) sweeping shapes from
// 20kx30 up to 464x1M: tiled wins on every non-tiny shape and reaches ~4.3x
// on tall-skinny atlas outputs (464x1M).  OpenMP added no benefit on the
// tested hardware (Apple Silicon, unified memory); a `#pragma omp parallel
// for` on the outer loop is a one-line follow-up if cluster hardware
// justifies it.
py::array_t<double> arma_mat_to_numpy_c(const arma::mat& mat) {
    const py::ssize_t n_rows = static_cast<py::ssize_t>(mat.n_rows);
    const py::ssize_t n_cols = static_cast<py::ssize_t>(mat.n_cols);
    const py::ssize_t elem   = static_cast<py::ssize_t>(sizeof(double));

    std::vector<py::ssize_t> shape   = {n_rows, n_cols};
    std::vector<py::ssize_t> strides = {n_cols * elem, elem};  // C-order

    py::array_t<double> arr(shape, strides);
    double* dst       = arr.mutable_data();
    const double* src = mat.memptr();

    constexpr py::ssize_t TS = 32;  // 32x32 doubles = 8 KB, fits L1
    for (py::ssize_t ii = 0; ii < n_rows; ii += TS) {
        const py::ssize_t r_end = std::min<py::ssize_t>(ii + TS, n_rows);
        for (py::ssize_t jj = 0; jj < n_cols; jj += TS) {
            const py::ssize_t c_end = std::min<py::ssize_t>(jj + TS, n_cols);
            for (py::ssize_t r = ii; r < r_end; ++r) {
                for (py::ssize_t c = jj; c < c_end; ++c) {
                    dst[r * n_cols + c] = src[c * n_rows + r];
                }
            }
        }
    }
    record_marshal_copy(mat.n_elem * sizeof(double));
    return arr;
}

// Convert Armadillo sparse matrix to SciPy sparse matrix (CSC — matches Armadillo's internal layout)
py::object arma_sparse_to_scipy(const arma::sp_mat& sp_mat) {
    // Element-wise writes live in Armadillo's cache until sync(); the CSC
    // path reads col_ptrs/row_indices/values directly.
    sp_mat.sync();
    try {
        if (fits_sparse_index_type<std::int32_t>(sp_mat)) {
            return arma_sparse_to_scipy_csc_impl<std::int32_t>(sp_mat);
        }
        return arma_sparse_to_scipy_csc_impl<std::int64_t>(sp_mat);
    } catch (const py::error_already_set&) {
        throw;
    } catch (const std::exception&) {
        // Fall back to the iterator-based CSR path if direct CSC extraction fails
        // (e.g. on an unexpected Armadillo build where internal arrays differ).
        if (fits_sparse_index_type<std::int32_t>(sp_mat)) {
            return arma_sparse_to_scipy_csr_impl<std::int32_t>(sp_mat);
        }
        return arma_sparse_to_scipy_csr_impl<std::int64_t>(sp_mat);
    }
}

py::object csr_graph_to_scipy(actionet::CSRGraph&& graph) {
    if (graph.indptr.size() != static_cast<size_t>(graph.n) + 1) {
        throw std::runtime_error("CSRGraph indptr length does not match row count");
    }
    if (graph.indices.size() != graph.data.size()) {
        throw std::runtime_error("CSRGraph indices/data lengths do not match");
    }
    const py::ssize_t n = checked_py_size(graph.n, "Sparse matrix row count");
    // scipy wants one signed index type for both arrays. The values fit, so the unsigned
    // array of that width is reinterpreted, and the other one converted.
    py::array indices, indptr;
    if (fits_sparse_index_type<std::int32_t>(graph)) {
        indptr = convert_vector<std::int32_t>(graph.indptr);
        std::vector<actionet::CSROffset>().swap(graph.indptr);
        indices = adopt_vector<std::int32_t>(std::move(graph.indices));
    } else {
        indices = convert_vector<std::int64_t>(graph.indices);
        std::vector<actionet::CSRVertexIndex>().swap(graph.indices);
        indptr = adopt_vector<std::int64_t>(std::move(graph.indptr));
    }
    py::object out = py::module_::import("scipy.sparse").attr("csr_matrix")(
        py::make_tuple(adopt_vector<float>(std::move(graph.data)), indices, indptr), py::make_tuple(n, n));
    // Known from the assembly; scipy would scan the matrix to find out.
    out.attr("has_sorted_indices") = true;
    out.attr("has_canonical_format") = true;
    return out;
}

// Convert NumPy vector to Armadillo vector
arma::vec numpy_to_arma_vec(py::array_t<double, py::array::c_style | py::array::forcecast> arr) {
    py::buffer_info buf = arr.request();
    if (buf.ndim != 1) {
        throw std::invalid_argument("Expected a 1D array, got " + std::to_string(buf.ndim) + "D");
    }

    arma::vec vec(static_cast<arma::uword>(buf.shape[0]));
    if (vec.n_elem > 0) {
        std::memcpy(vec.memptr(), buf.ptr, static_cast<size_t>(buf.shape[0]) * sizeof(double));
    }
    record_marshal_copy(vec.n_elem * sizeof(double));
    return vec;
}

// Convert Armadillo vector to NumPy array
py::array_t<double> arma_vec_to_numpy(const arma::vec& vec) {
    py::array_t<double> arr(vec.n_elem);
    auto buf = arr.request();
    double* ptr = static_cast<double*>(buf.ptr);
    if (vec.n_elem > 0) {
        std::memcpy(ptr, vec.memptr(), vec.n_elem * sizeof(double));
    }
    record_marshal_copy(vec.n_elem * sizeof(double));
    return arr;
}

// index arrays ========================================================================================================

arma::uvec index_array(py::handle obj, const char* name, std::uint64_t bound, IndexOpts opts) {
    if (opts.allow_negative && bound == kNoIndexBound) {
        throw std::invalid_argument(std::string("index_array(") + name + "): allow_negative needs a bound");
    }
    py::array arr;
    if (py::isinstance<py::array>(obj)) {
        arr = py::reinterpret_borrow<py::array>(obj);
    }
    const auto read = [&](arma::uvec& out) -> bool {
        if (!arr || !elements_aligned(arr)) return false;
        if (py::isinstance<py::array_t<std::int8_t>>(arr)) {
            read_index_array<std::int8_t>(arr, name, bound, opts, out);
        } else if (py::isinstance<py::array_t<std::int16_t>>(arr)) {
            read_index_array<std::int16_t>(arr, name, bound, opts, out);
        } else if (py::isinstance<py::array_t<std::int32_t>>(arr)) {
            read_index_array<std::int32_t>(arr, name, bound, opts, out);
        } else if (py::isinstance<py::array_t<std::int64_t>>(arr)) {
            read_index_array<std::int64_t>(arr, name, bound, opts, out);
        } else if (py::isinstance<py::array_t<std::uint8_t>>(arr)) {
            read_index_array<std::uint8_t>(arr, name, bound, opts, out);
        } else if (py::isinstance<py::array_t<std::uint16_t>>(arr)) {
            read_index_array<std::uint16_t>(arr, name, bound, opts, out);
        } else if (py::isinstance<py::array_t<std::uint32_t>>(arr)) {
            read_index_array<std::uint32_t>(arr, name, bound, opts, out);
        } else if (py::isinstance<py::array_t<std::uint64_t>>(arr)) {
            read_index_array<std::uint64_t>(arr, name, bound, opts, out);
        } else {
            return false;
        }
        return true;
    };

    arma::uvec out;
    const bool integer = arr && (arr.dtype().kind() == 'i' || arr.dtype().kind() == 'u');
    if (!integer) {
        arr = py::array_t<std::int64_t, kAligned | py::array::forcecast>(py::reinterpret_borrow<py::object>(obj));
    }
    if (arr.ndim() != 1) {
        throw IndexArrayError(IndexArrayError::Kind::NotOneD, std::string("Expected a 1D array for ") + name);
    }
    if (!read(out)) {
        arr = py::array_t<std::int64_t, kAligned | py::array::forcecast>(arr);
        read(out);
    }
    check_index_order(out, name, bound, opts);
    return out;
}
