// Pybind11 interface for `_core._debug`: test hooks for the binding seams.
// Always built; not part of the public API.

#include "wp_utils.h"
#ifndef LIBACTIONET_NO_HDF5
#include "io/h5_guard.hpp"
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

// marshalling =========================================================================================================

py::dict marshal_stats(bool reset) {
    const MarshalCounts counts = marshal_counts(reset);
    py::dict out;
    out["bytes_copied"] = counts.bytes_copied;
    out["passes"] = counts.passes;
    return out;
}

// Array over `data` (no copy) that keeps `keep` alive.
py::array wrap_buffer(const py::dtype& dtype, std::vector<py::ssize_t> shape, std::vector<py::ssize_t> strides,
                      const void* data, std::shared_ptr<void> keep, bool writable = true) {
    if (data == nullptr) {
        py::array empty(dtype, std::move(shape), std::move(strides));
        if (!writable) {
            py::detail::array_proxy(empty.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
        }
        return empty;
    }
    auto holder = std::make_unique<std::shared_ptr<void>>(std::move(keep));
    py::capsule base(holder.get(), [](void* p) { delete static_cast<std::shared_ptr<void>*>(p); });
    holder.release();
    py::array arr(dtype, std::move(shape), std::move(strides), data, base);
    if (!writable) {
        py::detail::array_proxy(arr.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    }
    return arr;
}

py::dtype view_numpy_dtype(actionet::DType t) {
    switch (t) {
        case actionet::DType::F32: return py::dtype::of<float>();
        case actionet::DType::F64: return py::dtype::of<double>();
        case actionet::DType::I32: return py::dtype::of<std::int32_t>();
        case actionet::DType::I64: return py::dtype::of<std::int64_t>();
        case actionet::DType::U32: return py::dtype::of<std::uint32_t>();
        case actionet::DType::U64: return py::dtype::of<std::uint64_t>();
    }
    throw std::logic_error("view_numpy_dtype: unknown dtype");
}

// Returns (array, aliased).  owned=False echoes held_dense's view without a
// copy on the way out, so marshal_stats counts only the ingest;
// owned=True goes through numpy_to_arma_mat.
py::tuple echo_dense(py::object a, bool owned) {
    if (owned) {
        py::array arr = py::array::ensure(a);
        if (!arr) {
            throw std::runtime_error("echo_dense: expected an array");
        }
        return py::make_tuple(move_to_numpy(numpy_to_arma_mat(arr)), false);
    }
    auto held = std::make_shared<Held<actionet::DenseView>>(held_dense(a, "echo_dense"));
    const actionet::DenseView& v = held->view;
    const auto item = static_cast<py::ssize_t>(actionet::dtype_size(v.dtype));
    const bool aliased = held->aliased;
    py::array out = wrap_buffer(view_numpy_dtype(v.dtype), {v.rows, v.cols}, {v.rs * item, v.cs * item}, v.data,
                                held, v.writable);
    return py::make_tuple(out, aliased);
}

// to_sp_mat=False returns held_sparse's view as a scipy matrix of the same
// format; to_sp_mat=True returns to_sp_mat's storage as CSC with int64
// indices.  Neither copies on the way out, so marshal_stats counts only the ingest.
py::object echo_sparse(py::object m, bool to_sp_mat) {
    py::module_ scipy_sparse = py::module_::import("scipy.sparse");
    py::object out;
    py::array data;
    py::array indices;
    py::array indptr;
    if (to_sp_mat) {
        auto sp = std::make_shared<arma::sp_mat>(scipy_to_arma_sparse(m));
        const auto nnz = static_cast<py::ssize_t>(sp->n_nonzero);
        const auto cols = static_cast<py::ssize_t>(sp->n_cols);
        static_assert(sizeof(arma::uword) == sizeof(std::int64_t), "uword storage is read as int64");
        data = wrap_buffer(py::dtype::of<double>(), {nnz}, {sizeof(double)}, sp->values, sp, true);
        indices = wrap_buffer(py::dtype::of<std::int64_t>(), {nnz}, {sizeof(std::int64_t)}, sp->row_indices, sp, false);
        indptr = wrap_buffer(py::dtype::of<std::int64_t>(), {cols + 1}, {sizeof(std::int64_t)}, sp->col_ptrs, sp, false);
        out = scipy_sparse.attr("csc_matrix")(py::make_tuple(static_cast<py::ssize_t>(sp->n_rows), cols));
    } else {
        auto held = std::make_shared<Held<actionet::SparseView>>(held_sparse(m, "echo_sparse"));
        const actionet::SparseView& v = held->view;
        const auto index_item = static_cast<py::ssize_t>(actionet::dtype_size(v.index_t));
        const auto value_item = static_cast<py::ssize_t>(actionet::dtype_size(v.value_t));
        const auto buf_writable = [&](std::size_t owner_idx) {
            if (!held->aliased || held->owners.size() <= owner_idx) return true;
            return py::reinterpret_borrow<py::array>(held->owners[owner_idx]).writeable();
        };
        data = wrap_buffer(view_numpy_dtype(v.value_t), {v.nnz}, {value_item}, v.values, held, buf_writable(1));
        indices = wrap_buffer(view_numpy_dtype(v.index_t), {v.nnz}, {index_item}, v.indices, held, buf_writable(2));
        indptr = wrap_buffer(view_numpy_dtype(v.indptr_t), {v.outer() + 1}, {index_item}, v.indptr, held, buf_writable(3));
        const char* cls = v.fmt == actionet::SparseFormat::CSR ? "csr_matrix" : "csc_matrix";
        out = scipy_sparse.attr(cls)(py::make_tuple(v.rows, v.cols));
    }
    // Attribute assignment keeps the arrays as they are; the constructor may
    // narrow the index dtype or copy.
    out.attr("data") = data;
    out.attr("indices") = indices;
    out.attr("indptr") = indptr;
    return out;
}

// parallel safety =====================================================================================================

void throw_in_parallel(int n_threads, std::ptrdiff_t n, std::ptrdiff_t throw_at) {
    const actionet::ExecutionPolicy policy = actionet::policy_from_thread_no(n_threads);
    py::gil_scoped_release release;
    actionet::parallel_for_safe(0, n, policy, actionet::Schedule::Static(), [throw_at](std::ptrdiff_t i) {
        if (i == throw_at) {
            throw std::runtime_error("throw_in_parallel: body threw at i = " + std::to_string(i));
        }
    });
}

// Cancellation without a pending Python error, so the exception translator maps it.
void cancel_in_parallel(int n_threads) {
    actionet::CancellationToken token;
    token.request();
    actionet::ExecutionPolicy policy = actionet::policy_from_thread_no(n_threads);
    policy.cancel = &token;
    py::gil_scoped_release release;
    actionet::parallel_for_safe(0, 1000, policy, actionet::Schedule::Static(), [](std::ptrdiff_t) {});
}

double spin_parallel(double seconds, int n_threads) {
    if (!std::isfinite(seconds) || seconds < 0.0) {
        throw std::invalid_argument("spin_parallel: seconds must be finite and non-negative");
    }
    const actionet::ExecutionPolicy policy = actionet::policy_from_thread_no(n_threads);
    return interruptible([&] {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        // About 1 ms per iteration, so the loop takes `seconds` on any thread count.
        const double raw_n = std::ceil(seconds * 1000.0 * policy.resolved_threads());
        if (!(raw_n <= static_cast<double>(std::numeric_limits<std::ptrdiff_t>::max() / 2))) {
            throw std::invalid_argument("spin_parallel: seconds is too large");
        }
        const auto n = static_cast<std::ptrdiff_t>(raw_n);
        actionet::parallel_for_safe(0, n, policy, actionet::Schedule::Dynamic(1), [](std::ptrdiff_t) {
            const auto until = Clock::now() + std::chrono::milliseconds(1);
            while (Clock::now() < until) {
            }
            actionet::cancellation_point();
        });
        return std::chrono::duration<double>(Clock::now() - t0).count();
    });

}

// operators ====================================================================================================

// One product with S, for tests and benchmarks of operators: "forward" is S X, "transpose" is
// S' X, and "normal" returns (S X, S' S X) from a single normal_matmat call.
py::object operator_product(py::object S, py::object X, const std::string& kind) {
    const Held<actionet::DenseView> held = held_dense_f(X, "X");
    if (kind == "normal") {
        auto result = with_operator(S, [&](const actionet::MatrixOperator& op) {
            const arma::mat P = actionet::alias_const(held.view);
            actionet::throw_if(P.n_rows != op.cols(), "operator_product: ", P.n_rows, " rows for ", op.cols(),
                               " columns of S");
            std::pair<arma::mat, arma::mat> out;
            op.normal_matmat(P, out.first, out.second);
            return out;
        });
        return py::make_tuple(move_to_numpy(std::move(result.first)), move_to_numpy(std::move(result.second)));
    }
    if (kind != "forward" && kind != "transpose") {
        throw std::invalid_argument("operator_product: kind must be 'forward', 'transpose' or 'normal'");
    }
    const bool transpose = kind == "transpose";
    return move_to_numpy(with_operator(S, [&](const actionet::MatrixOperator& op) {
        const arma::mat P = actionet::alias_const(held.view);
        const arma::uword expected = transpose ? op.rows() : op.cols();
        actionet::throw_if(P.n_rows != expected, "operator_product: ", P.n_rows, " rows, expected ", expected);
        arma::mat Y;
        if (transpose) {
            op.rmatmat(P, Y);
        } else {
            op.matmat(P, Y);
        }
        return Y;
    }));
}

} // namespace

// =====================================================================================================================

void init_debug(py::module_ &m) {
    py::module_ d = m.def_submodule("_debug", "Test hooks for the C++ seams (not public API)");

    // marshalling
    d.def("marshal_stats", &marshal_stats,
          "Bytes copied and conversion passes made by the marshalling helpers since the last reset",
          py::arg("reset") = true);

    d.def("echo_dense", &echo_dense,
          "Return (a as seen by held_dense, aliased), or (numpy_to_arma_mat(a), False) with owned=True",
          py::arg("a"), py::arg("owned") = false);

    d.def("echo_sparse", &echo_sparse,
          "Return m as seen by held_sparse, or by to_sp_mat (as CSC) with to_sp_mat=True",
          py::arg("m"), py::arg("to_sp_mat") = false);

    // parallel safety
    d.def("throw_in_parallel", &throw_in_parallel,
          "Run parallel_for_safe with a body that throws std::runtime_error at i == throw_at",
          py::arg("n_threads") = 8, py::arg("n") = 10000, py::arg("throw_at") = 37);

    d.def("cancel_in_parallel", &cancel_in_parallel,
          "Run parallel_for_safe with an already-cancelled token and no pending Python error",
          py::arg("n_threads") = 4);

    d.def("spin_parallel", &spin_parallel,
          "Spin about 1 ms per iteration for `seconds` under interruptible(); returns the elapsed seconds",
          py::arg("seconds") = 10.0, py::arg("n_threads") = 4);

    // operators
    d.def("operator_product", &operator_product,
          "One product with S (scipy sparse matrix, array or backed operator), for tests: S X ('forward'), "
          "S' X ('transpose'), or the pair (S X, S' S X) of one normal product ('normal').",
          py::arg("S"), py::arg("X"), py::arg("kind") = "forward");

#ifndef LIBACTIONET_NO_HDF5
    d.attr("BACKED_PREFETCH_MIN_BYTES") = actionet::backed::kPrefetchMinBytes;

    d.def("set_backed_prefetch_min_bytes",
          [](std::shared_ptr<actionet::MatrixOperator> op, std::size_t bytes) {
              auto* sparse = dynamic_cast<actionet::BackedSparseMatrixOperator*>(op.get());
              if (sparse == nullptr) {
                  throw std::runtime_error("set_backed_prefetch_min_bytes: not a backed sparse operator");
              }
              sparse->setPrefetchMinBytes(bytes);
          },
          "Raw bytes from which a block is read ahead (BACKED_PREFETCH_MIN_BYTES by default), for tests and "
          "measurements: 0 reads every block ahead",
          py::arg("op"), py::arg("bytes"));

    d.def("hdf5_guard_counters",
          []() {
              const actionet::h5::GuardCounters counters = actionet::h5::guard_counters();
              py::dict out;
              out["guarded_sections"] = counters.guarded_sections;
              out["outer_lock_sections"] = counters.outer_lock_sections;
              out["readonly_opens"] = counters.readonly_opens;
              return out;
          },
          "Counters of the core's HDF5 sections since the start of the process, for tests: guarded sections "
          "entered, those that took the outer lock, and files opened read-only");

    d.def("backed_row_stats",
          [](std::shared_ptr<actionet::MatrixOperator> op) -> py::tuple {
              arma::vec row_sum, row_sum_sq, nnz;
              interruptible([&] {
                  dispatch_backed_op(op, "backed_row_stats", [&](auto& concrete_op) {
                      concrete_op.rowStats(row_sum, row_sum_sq, nnz);
                  });
              });
              return py::make_tuple(move_to_numpy(std::move(row_sum)), move_to_numpy(std::move(row_sum_sq)),
                                    move_to_numpy(std::move(nnz)));
          },
          "Sum, sum of squares and stored-entry count of a backed matrix operator's rowStats, for tests",
          py::arg("op"));

    d.def("backed_pattern_counts",
          [](std::shared_ptr<actionet::MatrixOperator> op) -> py::array_t<double> {
              auto* sparse = dynamic_cast<actionet::BackedSparseMatrixOperator*>(op.get());
              if (sparse == nullptr) {
                  throw std::runtime_error("backed_pattern_counts: not a backed sparse operator");
              }
              arma::vec counts(sparse->cols(), arma::fill::zeros);
              interruptible([&] {
                  const bool csr = sparse->isCSR();
                  sparse->for_each_block(
                      [&](const actionet::backed::DecodedBlock& block) {
                          const actionet::SparseView view = block.pattern();
                          actionet::backed::visit_typed(view, [&](const auto* indptr, const auto* indices, const auto*) {
                              for (std::int64_t o = 0; o < view.outer(); ++o) {
                                  if (!csr) {
                                      counts(block.outer_begin() + static_cast<arma::uword>(o)) +=
                                          static_cast<double>(indptr[o + 1] - indptr[o]);
                                      continue;
                                  }
                                  for (auto p = indptr[o]; p < indptr[o + 1]; ++p) {
                                      counts(static_cast<arma::uword>(indices[p])) += 1.0;
                                  }
                              }
                          });
                      },
                      actionet::backed::BlockContent::Indices);
              });
              return move_to_numpy(std::move(counts));
          },
          "Stored entries per column of a backed sparse operator, from one pass that asks for the pattern "
          "only (for_each_block with BlockContent::Indices; `data` is not read), for tests",
          py::arg("op"));

    d.def("backed_block_profile",
          [](std::shared_ptr<actionet::MatrixOperator> op, bool reset) -> py::dict {
              auto* sparse = dynamic_cast<actionet::BackedSparseMatrixOperator*>(op.get());
              if (sparse == nullptr) {
                  throw std::runtime_error("backed_block_profile: not a backed sparse operator");
              }
              const actionet::BackedSparseMatrixOperator::BlockProfile profile = sparse->blockProfile();
              if (reset) {
                  sparse->resetBlockProfile();
              }
              py::dict out;
              out["n_blocks"] = sparse->blocks().size();
              out["blocks_loaded"] = profile.blocks_loaded;
              out["blocks_read"] = profile.blocks_read;
              out["blocks_from_store"] = profile.blocks_from_store;
              out["value_reads"] = profile.value_reads;
              out["nnz_read"] = profile.nnz_read;
              out["bytes_read"] = profile.bytes_read;
              out["blocks_canonicalized"] = profile.blocks_canonicalized;
              out["read_seconds"] = profile.read_seconds;
              out["decode_seconds"] = profile.decode_seconds;
              out["visit_seconds"] = profile.visit_seconds;
              out["blocks_prefetched"] = profile.blocks_prefetched;
              out["prefetch_read_seconds"] = profile.prefetch_read_seconds;
              out["prefetch_wait_seconds"] = profile.prefetch_wait_seconds;
              out["resident_capable"] = profile.resident_capable;
              out["resident_blocks"] = profile.resident_blocks;
              out["resident_value_blocks"] = profile.resident_value_blocks;
              out["resident_bytes"] = profile.resident_bytes;
              out["resident_decoded_bytes"] = profile.resident_decoded_bytes;
              return out;
          },
          "Accumulated counts and times of the block source of a backed sparse operator, for tests and "
          "measurements: blocks handed out, blocks read, blocks that came from the resident store, reads that "
          "included `data`, nonzeros and bytes read, blocks that were canonicalized, and seconds in reads, decodes "
          "and consumers; the blocks that were read ahead (`prefetch`), the seconds of those reads (part of "
          "`read_seconds`) and the seconds the calling thread waited for them. `reset` zeroes them. The `resident_*` entries are the state of the resident store now: "
          "whether blocks are kept, the blocks kept (and those with values), their bytes, and the bytes of the "
          "whole matrix when every block is kept",
          py::arg("op"), py::arg("reset") = false);
#endif
}
