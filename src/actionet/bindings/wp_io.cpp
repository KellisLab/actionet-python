// Pybind11 interface for backed HDF5 matrix operators.
//
// GIL and HDF5 (context/DECISIONS.md, "HDF5 calls are serialized"):
//   - every binding here that reaches HDF5 releases the GIL around the native call. The core
//     serializes its HDF5 calls itself, in guarded sections (io/h5_guard.hpp);
//   - an operator that the garbage collector destroys closes its file with the GIL held. That is
//     allowed: a guarded section never waits for the GIL;
//   - when h5py shares the libhdf5 of this extension, Python installs h5py's lock as the outer
//     lock of the guarded sections (set_hdf5_outer_lock below). Order: h5py's lock, then the
//     core's mutex.

#include "wp_utils.h"
#include "wp_to_dict.hpp"
#include "libactionet.hpp"
#ifndef LIBACTIONET_NO_HDF5
#include "io/backed_h5ad/backed_sparse_matrix_operator.hpp"
#include "io/backed_h5ad/backed_dense_matrix_operator.hpp"
#include "io/backed_h5ad/create_backed_operator.hpp"
#include "io/backed_h5ad/file_lock_error.hpp"
#include "io/backed_h5ad/h5ad_matrix_io.hpp"
#include "io/h5_guard.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

#ifndef LIBACTIONET_NO_HDF5

namespace {
    std::vector<double> optional_row_scale(py::object row_scale_factors) {
        if (row_scale_factors.is_none()) {
            return {};
        }

        py::array_t<double, py::array::forcecast> arr =
            row_scale_factors.cast<py::array_t<double, py::array::forcecast>>();
        if (arr.ndim() != 1) {
            throw std::runtime_error("row_scale_factors must be a 1D array");
        }

        const auto view = arr.unchecked<1>();
        std::vector<double> out(static_cast<size_t>(view.shape(0)));
        for (py::ssize_t i = 0; i < view.shape(0); ++i) {
            out[static_cast<size_t>(i)] = view(i);
        }
        return out;
    }

    const char* matrix_encoding_name(actionet::h5ad::MatrixEncoding encoding) {
        switch (encoding) {
            case actionet::h5ad::MatrixEncoding::Dense:
                return "dense";
            case actionet::h5ad::MatrixEncoding::CSR:
                return "csr";
            case actionet::h5ad::MatrixEncoding::CSC:
                return "csc";
        }
        throw std::runtime_error("unknown native H5AD matrix encoding");
    }

    py::dict dataset_info_to_dict(const actionet::h5ad::DatasetInfo& info) {
        py::dict out;
        out["name"] = info.name;
        out["dtype"] = info.dtype;
        out["shape"] = info.shape;
        out["logical_bytes"] = info.logical_bytes;
        out["stored_bytes"] = info.stored_bytes;
        out["layout"] = info.layout;
        out["chunks"] = info.chunks;

        py::list filters;
        for (const auto& filter : info.filters) {
            py::dict item;
            item["id"] = filter.id;
            item["flags"] = filter.flags;
            item["name"] = filter.name;
            item["client_data"] = filter.client_data;
            item["decode_available"] = filter.decode_available;
            item["encode_available"] = filter.encode_available;
            filters.append(std::move(item));
        }
        out["filters"] = std::move(filters);
        return out;
    }

    py::dict matrix_info_to_dict(const actionet::h5ad::MatrixInfo& info) {
        py::dict out;
        out["encoding"] = matrix_encoding_name(info.encoding);
        out["encoding_type"] = info.encoding_type;
        out["encoding_version"] = info.encoding_version;
        out["shape"] = py::make_tuple(info.rows, info.cols);
        out["nnz"] = info.nnz;
        out["data_item_size"] = info.data_item_size;
        out["indices_item_size"] = info.indices_item_size;
        out["indptr_item_size"] = info.indptr_item_size;
        out["chunked"] = info.chunked;
        out["filtered"] = info.filtered;
        out["logical_bytes"] = info.logical_bytes;
        out["stored_bytes"] = info.stored_bytes;
        py::list datasets;
        for (const auto& dataset : info.datasets) {
            datasets.append(dataset_info_to_dict(dataset));
        }
        out["datasets"] = std::move(datasets);
        return out;
    }

    py::dict transfer_stats_to_dict(const actionet::h5ad::TransferStats& stats) {
        py::dict out;
        out["source"] = matrix_info_to_dict(stats.source);
        out["destination"] = matrix_info_to_dict(stats.destination);
        out["selected_source_bytes"] = stats.selected_source_bytes;
        out["source_bytes_read"] = stats.source_bytes_read;
        out["gap_bytes_read"] = stats.gap_bytes_read;
        out["destination_bytes_written"] = stats.destination_bytes_written;
        out["hdf5_read_calls"] = stats.hdf5_read_calls;
        out["hdf5_write_calls"] = stats.hdf5_write_calls;
        out["span_count"] = stats.span_count;
        out["peak_buffer_bytes"] = stats.peak_buffer_bytes;
        out["planning_seconds"] = stats.planning_seconds;
        out["source_read_seconds"] = stats.source_read_seconds;
        out["packing_seconds"] = stats.packing_seconds;
        out["destination_write_seconds"] = stats.destination_write_seconds;
        out["flush_seconds"] = stats.flush_seconds;
        out["destination_fsync_seconds"] = stats.destination_fsync_seconds;

        py::list spans;
        for (const auto& span : stats.spans) {
            py::dict item;
            item["major_start"] = span.major_start;
            item["major_end"] = span.major_end;
            item["selected_major_entries"] = span.selected_major_entries;
            item["source_elements"] = span.source_elements;
            item["source_bytes"] = span.source_bytes;
            item["source_read_seconds"] = span.source_read_seconds;
            item["packing_seconds"] = span.packing_seconds;
            spans.append(std::move(item));
        }
        out["spans"] = std::move(spans);
        return out;
    }

    actionet::h5ad::AxisSelection axis_selection_from_python(
        const py::object& value,
        const char* argument_name) {
        if (value.is_none()) {
            return actionet::h5ad::AxisSelection::all();
        }

        arma::uvec indices;
        try {
            indices = index_array(value, argument_name);
        } catch (const IndexArrayError& e) {
            if (e.kind == IndexArrayError::Kind::NotOneD) {
                throw std::runtime_error(std::string(argument_name) + " must be a 1D integer array or None");
            }
            if (e.kind == IndexArrayError::Kind::Negative) {
                throw std::runtime_error(std::string(argument_name) + " cannot contain negative indices");
            }
            throw;
        }
        return actionet::h5ad::AxisSelection::from_indices(std::vector<std::uint64_t>(indices.begin(), indices.end()));
    }

    actionet::h5ad::TransferOptions transfer_options_from_python(
        std::size_t max_buffer_bytes,
        std::size_t gap_merge_bytes,
        std::size_t max_rows_per_batch,
        bool preserve_layout,
        bool collect_span_stats) {
        actionet::h5ad::TransferOptions options;
        options.max_buffer_bytes = max_buffer_bytes;
        options.gap_merge_bytes = gap_merge_bytes;
        options.max_rows_per_batch = max_rows_per_batch;
        options.layout_policy = preserve_layout
            ? actionet::h5ad::LayoutPolicy::Preserve
            : actionet::h5ad::LayoutPolicy::Uncompressed;
        options.collect_span_stats = collect_span_stats;
        return options;
    }

    // ---- The outer lock of the core's HDF5 sections: a Python lock object ----------------------
    //
    // acquire runs before the core takes its mutex and release after it has released it, once per
    // guarded section, on the section's thread (io/h5_guard.hpp). Each takes the GIL for the call
    // of the lock's method: h5py's lock must be taken and released with the GIL held, and it
    // releases the GIL while it waits. The thread holds the core's mutex at neither call, so it
    // never waits for the GIL with the mutex held.

    // One installed lock. Never freed and its references never dropped: a section of another
    // thread may still use it, and nothing may run at interpreter shutdown.
    struct PythonOuterLock {
        PyObject* lock;
        PyObject* acquire;  // bound method
        PyObject* release;  // bound method
    };

    // Whether this thread holds the outer lock. Only the outermost section of a thread takes it.
    thread_local bool t_outer_lock_held = false;

    // The lock object installed last, or null (read and written with the GIL held).
    PyObject* g_installed_outer_lock = nullptr;

    // False once the interpreter is shutting down: taking the GIL then blocks or ends the thread.
    bool interpreter_usable() noexcept {
        if (!Py_IsInitialized()) {
            return false;
        }
#if PY_VERSION_HEX >= 0x030D0000
        return !Py_IsFinalizing();
#else
        return !_Py_IsFinalizing();
#endif
    }

    // Call a bound method without arguments; an exception it raises is reported as unraisable.
    // A Python exception that is already set (a destructor can run while one propagates) is kept.
    bool call_lock_method(PyObject* method) noexcept {
        PyObject *type = nullptr, *value = nullptr, *trace = nullptr;
        PyErr_Fetch(&type, &value, &trace);
        PyObject* result = PyObject_CallNoArgs(method);
        const bool ok = result != nullptr;
        if (ok) {
            Py_DECREF(result);
        } else {
            PyErr_WriteUnraisable(method);
        }
        PyErr_Restore(type, value, trace);
        return ok;
    }

    void outer_lock_acquire(void* context) noexcept {
        if (!interpreter_usable()) {
            return;  // the section runs under the core's mutex alone
        }
        try {
            py::gil_scoped_acquire gil;
            t_outer_lock_held = call_lock_method(static_cast<PythonOuterLock*>(context)->acquire);
        } catch (...) {
            t_outer_lock_held = false;
        }
    }

    void outer_lock_release(void* context) noexcept {
        if (!t_outer_lock_held) {
            return;
        }
        t_outer_lock_held = false;
        if (!interpreter_usable()) {
            return;  // the process is ending; the lock dies with it
        }
        try {
            py::gil_scoped_acquire gil;
            call_lock_method(static_cast<PythonOuterLock*>(context)->release);
        } catch (...) {
        }
    }

    void set_hdf5_outer_lock(py::object lock) {
        py::object acquire = lock.attr("acquire");
        py::object release = lock.attr("release");
        if (!PyCallable_Check(acquire.ptr()) || !PyCallable_Check(release.ptr())) {
            throw py::type_error("set_hdf5_outer_lock: the lock needs callable acquire() and release()");
        }
        auto* record = new PythonOuterLock{lock.ptr(), acquire.ptr(), release.ptr()};
        actionet::h5::set_outer_lock(actionet::h5::OuterLock{&outer_lock_acquire, &outer_lock_release, record});
        // The record owns the three references from here on, for the life of the process.
        g_installed_outer_lock = lock.release().ptr();
        acquire.release();
        release.release();
    }

    void clear_hdf5_outer_lock() {
        actionet::h5::clear_outer_lock();
        g_installed_outer_lock = nullptr;
    }
} // namespace

std::shared_ptr<actionet::MatrixOperator> create_backed_operator(
    const std::string& file_path,
    const std::string& group_path,
    int chunk_size,
    py::object row_scale_factors,
    bool apply_log1p,
    double log_scale,
    size_t io_target_chunk_bytes,
    double io_target_chunk_fraction_of_cap,
    int n_threads,
    size_t resident_budget_bytes,
    bool fuse_normal,
    bool prefetch) {
    // ``optional_row_scale`` touches Python objects and must run under the
    // GIL; the actual HDF5 open+inspect below can execute without it.
    auto row_scale = optional_row_scale(std::move(row_scale_factors));
    py::gil_scoped_release release;
    return actionet::createBackedOperator(
        file_path,
        group_path,
        static_cast<arma::uword>(std::max(1, chunk_size)),
        std::move(row_scale),
        apply_log1p,
        log_scale,
        io_target_chunk_bytes,
        io_target_chunk_fraction_of_cap,
        n_threads,
        resident_budget_bytes,
        fuse_normal,
        prefetch
    );
}

void close_backed_operator(const std::shared_ptr<actionet::MatrixOperator>& op) {
    // Closing releases HDF5 identifiers: a guarded section, taken without the GIL.
    py::gil_scoped_release release;
    dispatch_backed_op(
        op,
        "close_backed_operator",
        [](auto& concrete_op) { concrete_op.close(); }
    );
}

void init_io(py::module_ &m) {
    // A read-only open that failed because another handle holds the file. A RuntimeError
    // subclass, so callers that catch RuntimeError keep working; the opener retries only on it.
    py::register_local_exception<actionet::h5::FileLockError>(m, "BackedFileLockError", PyExc_RuntimeError);

    py::class_<actionet::MatrixOperator, std::shared_ptr<actionet::MatrixOperator>>(m, "MatrixOperator")
        // Whether a normal product (S P, S' S P) is one pass over the data: a sparse operator on a
        // CSR file with cells >= genes, unless it was created with fuse_normal=False. Halko then
        // runs its fused variant on the operator.
        .def_property_readonly("normal_matmat_is_fused", &actionet::MatrixOperator::normal_matmat_is_fused);

    // The concrete classes have no Python constructor: create_backed_operator is the only
    // way to make one. They stay registered for isinstance and their read-only properties.
    py::class_<actionet::BackedSparseMatrixOperator, actionet::MatrixOperator,
               std::shared_ptr<actionet::BackedSparseMatrixOperator>>(m, "BackedSparseMatrixOperator")
        .def_property_readonly("shape", [](const actionet::BackedSparseMatrixOperator& op) {
            return py::make_tuple(op.rows(), op.cols());
        })
        .def_property_readonly("is_csr", &actionet::BackedSparseMatrixOperator::isCSR)
        .def_property_readonly("file_path", &actionet::BackedSparseMatrixOperator::filePath)
        .def_property_readonly("group_path", &actionet::BackedSparseMatrixOperator::groupPath)
        .def_property_readonly("prefetch", &actionet::BackedSparseMatrixOperator::prefetch)
        .def_property_readonly("target_chunk_nnz", &actionet::BackedSparseMatrixOperator::targetChunkNnz)
        // The resident store (kept decoded blocks): whether blocks are kept, the bytes kept
        // now, and the bytes of the whole matrix when every block is kept.
        .def_property_readonly("resident_capable", &actionet::BackedSparseMatrixOperator::residentCapable)
        .def_property_readonly("resident_bytes", &actionet::BackedSparseMatrixOperator::residentBytes)
        .def_property_readonly("resident_decoded_bytes", &actionet::BackedSparseMatrixOperator::residentDecodedBytes);

    py::class_<actionet::BackedDenseMatrixOperator, actionet::MatrixOperator,
               std::shared_ptr<actionet::BackedDenseMatrixOperator>>(m, "BackedDenseMatrixOperator")
        .def_property_readonly("shape", [](const actionet::BackedDenseMatrixOperator& op) {
            return py::make_tuple(op.rows(), op.cols());
        })
        .def_property_readonly("file_path", &actionet::BackedDenseMatrixOperator::filePath)
        .def_property_readonly("group_path", &actionet::BackedDenseMatrixOperator::groupPath)
        .def_property_readonly("effective_chunk_size", &actionet::BackedDenseMatrixOperator::effectiveChunkSize);

    m.def("create_backed_operator", &create_backed_operator,
          "Create an HDF5-backed matrix operator (auto-detects sparse vs dense). resident_budget_bytes: bytes of "
          "decoded blocks a sparse operator may keep in memory; it keeps them when the whole matrix fits "
          "(resident_decoded_bytes <= resident_budget_bytes), and later passes then read nothing. 0 keeps nothing. "
          "Results do not depend on it. Ignored for a dense matrix. fuse_normal (on by default): a sparse operator "
          "on a CSR file with at least as many cells as genes computes a normal product (S P, S' S P) in one pass, "
          "with the bits of the two products, and reports normal_matmat_is_fused, so that Halko runs its fused "
          "variant on it: half the passes, and results that equal the unfused ones up to rounding. A CSR file with "
          "fewer cells than genes, a CSC file and a dense matrix never fuse, also with fuse_normal=True. "
          "fuse_normal=False: nothing fuses, and results are bitwise those of the separate products. "
          "prefetch: a pass of a sparse operator reads the next block on a thread of its own while the current one is "
          "decoded and used; results do not depend on it, and a pass holds one more block of raw data",
          py::arg("file_path"),
          py::arg("group_path") = "/X",
          py::arg("chunk_size") = 4096,
          py::arg("row_scale_factors") = py::none(),
          py::arg("apply_log1p") = false,
          py::arg("log_scale") = 1.0,
          py::arg("io_target_chunk_bytes") = 0,
          py::arg("io_target_chunk_fraction_of_cap") = 0.5,
          py::arg("n_threads") = 0,
          py::arg("resident_budget_bytes") = 0,
          py::arg("fuse_normal") = actionet::backed::kFuseNormalDefault,
          py::arg("prefetch") = actionet::backed::kPrefetchDefault);

    m.attr("BACKED_FUSE_NORMAL_DEFAULT") = actionet::backed::kFuseNormalDefault;
    m.attr("BACKED_PREFETCH_DEFAULT") = actionet::backed::kPrefetchDefault;
    m.attr("BACKED_PREFETCH_MIN_BYTES") = actionet::backed::kPrefetchMinBytes;

    m.def("set_backed_prefetch_min_bytes",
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

    m.def("close_backed_operator", &close_backed_operator,
          "Release the HDF5 handles and buffers of a backed matrix operator. Later calls that read the "
          "matrix raise ValueError; closing twice is allowed",
          py::arg("op"));

    m.def("set_hdf5_outer_lock", &set_hdf5_outer_lock,
          "Install a lock object (acquire()/release(), reentrant or never taken by the calling thread) that the "
          "core holds around each of its HDF5 sections, outside its own mutex. Private: "
          "actionet.io._hdf5_runtime installs h5py._objects.phil when h5py shares the libhdf5 of this extension",
          py::arg("lock"));

    m.def("clear_hdf5_outer_lock", &clear_hdf5_outer_lock,
          "Remove the lock installed by set_hdf5_outer_lock; sections that are running keep it until they end");

    m.def("hdf5_outer_lock",
          []() -> py::object {
              if (g_installed_outer_lock == nullptr || !actionet::h5::has_outer_lock()) {
                  return py::none();
              }
              return py::reinterpret_borrow<py::object>(g_installed_outer_lock);
          },
          "The lock object installed by set_hdf5_outer_lock, or None");

    m.def("hdf5_guard_counters",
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

    m.def("backed_row_stats",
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

    m.def("backed_pattern_counts",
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

    m.def("backed_block_profile",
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

    m.def("backed_take_columns",
          [](std::shared_ptr<actionet::MatrixOperator> op,
             py::array_t<int64_t> col_indices_arr,
             py::object row_indices_obj,
             bool prefer_sparse) -> py::object {
              if (!op) {
                  throw std::runtime_error("backed_take_columns: operator is null");
              }

              arma::uvec col_indices = int_array_to_uvec(col_indices_arr, "backed index array");

              arma::uvec row_indices;
              if (!row_indices_obj.is_none()) {
                  py::array_t<int64_t> row_arr = row_indices_obj.cast<py::array_t<int64_t>>();
                  row_indices = int_array_to_uvec(row_arr, "backed index array");
              }

              // interruptible: the takes check for Ctrl-C once per block (or slab).
              if (prefer_sparse) {
                  arma::sp_mat result = interruptible([&] {
                      return dispatch_backed_op(
                          op,
                          "backed_take_columns",
                          [&](auto& concrete_op) {
                              return concrete_op.takeColumnsSparse(col_indices, row_indices);
                          });
                  });
                  return arma_sparse_to_scipy(result);
              } else {
                  arma::mat result = interruptible([&] {
                      return dispatch_backed_op(
                          op,
                          "backed_take_columns",
                          [&](auto& concrete_op) {
                              return concrete_op.takeColumnsDense(col_indices, row_indices);
                          });
                  });
                  return py::cast<py::object>(move_to_numpy(std::move(result)));
              }
          },
          "Extract columns from a backed matrix operator",
          py::arg("op"),
          py::arg("col_indices"),
          py::arg("row_indices") = py::none(),
          py::arg("prefer_sparse") = false);

    m.def("h5ad_inspect_matrix",
          [](const std::string& file_path, const std::string& group_path) {
              actionet::h5ad::MatrixInfo info;
              {
                  py::gil_scoped_release release;
                  info = actionet::h5ad::inspect_matrix(file_path, group_path);
              }
              return matrix_info_to_dict(info);
          },
          "Inspect a version-checked H5AD dense/CSR/CSC matrix",
          py::arg("file_path"), py::arg("group_path"));

    m.def("h5ad_validate_matrix",
          [](const std::string& file_path,
             const std::string& group_path,
             bool full) {
              actionet::h5ad::ValidationReport report;
              {
                  py::gil_scoped_release release;
                  report = actionet::h5ad::validate_matrix(
                      file_path,
                      group_path,
                      full ? actionet::h5ad::ValidationLevel::Full
                           : actionet::h5ad::ValidationLevel::Structural);
              }
              py::dict out;
              out["valid"] = report.valid;
              out["info"] = matrix_info_to_dict(report.info);
              out["indices_scanned"] = report.indices_scanned;
              out["error"] = report.error;
              return out;
          },
          "Validate a version-checked H5AD dense/CSR/CSC matrix",
          py::arg("file_path"), py::arg("group_path"), py::arg("full") = false);

    m.def("h5ad_subset_matrix",
          [](const std::string& source_file_path,
             const std::string& source_group_path,
             const std::string& destination_file_path,
             const std::string& destination_group_path,
             py::object row_indices,
             py::object column_indices,
             std::size_t max_buffer_bytes,
             std::size_t gap_merge_bytes,
             std::size_t max_rows_per_batch,
             bool preserve_layout,
             bool collect_span_stats) {
              const auto rows = axis_selection_from_python(row_indices, "row_indices");
              const auto columns = axis_selection_from_python(column_indices, "column_indices");
              const auto options = transfer_options_from_python(
                  max_buffer_bytes,
                  gap_merge_bytes,
                  max_rows_per_batch,
                  preserve_layout,
                  collect_span_stats);
              actionet::h5ad::TransferStats stats;
              {
                  py::gil_scoped_release release;
                  stats = actionet::h5ad::subset_matrix(
                      source_file_path,
                      source_group_path,
                      destination_file_path,
                      destination_group_path,
                      rows,
                      columns,
                      options);
              }
              return transfer_stats_to_dict(stats);
          },
          "Subset a supported H5AD matrix with the native transfer engine",
          py::arg("source_file_path"),
          py::arg("source_group_path"),
          py::arg("destination_file_path"),
          py::arg("destination_group_path"),
          py::arg("row_indices") = py::none(),
          py::arg("column_indices") = py::none(),
          py::arg("max_buffer_bytes") = 128ULL * 1024ULL * 1024ULL,
          py::arg("gap_merge_bytes") = 64ULL * 1024ULL,
          py::arg("max_rows_per_batch") = 16384,
          py::arg("preserve_layout") = true,
          py::arg("collect_span_stats") = false);

    m.def("h5ad_copy_matrix",
          [](const std::string& source_file_path,
             const std::string& source_group_path,
             const std::string& destination_file_path,
             const std::string& destination_group_path,
             std::size_t max_buffer_bytes,
             std::size_t max_rows_per_batch,
             bool preserve_layout,
             bool collect_span_stats) {
              const auto options = transfer_options_from_python(
                  max_buffer_bytes,
                  64ULL * 1024ULL,
                  max_rows_per_batch,
                  preserve_layout,
                  collect_span_stats);
              actionet::h5ad::TransferStats stats;
              {
                  py::gil_scoped_release release;
                  stats = actionet::h5ad::copy_matrix(
                      source_file_path,
                      source_group_path,
                      destination_file_path,
                      destination_group_path,
                      options);
              }
              return transfer_stats_to_dict(stats);
          },
          "Copy a supported H5AD matrix with the native transfer engine",
          py::arg("source_file_path"),
          py::arg("source_group_path"),
          py::arg("destination_file_path"),
          py::arg("destination_group_path"),
          py::arg("max_buffer_bytes") = 128ULL * 1024ULL * 1024ULL,
          py::arg("max_rows_per_batch") = 16384,
          py::arg("preserve_layout") = true,
          py::arg("collect_span_stats") = false);

    m.def("h5ad_transform_matrix",
          [](const std::string& source_file_path,
             const std::string& source_group_path,
             const std::string& destination_file_path,
             const std::string& destination_group_path,
             py::object row_scale,
             bool apply_log,
             double pseudocount,
             double log_scale,
             const std::string& output_dtype,
             std::size_t max_buffer_bytes,
             std::size_t max_rows_per_batch,
             bool preserve_layout,
             py::object destination_structure_path,
             bool destination_structure_is_exact_copy) {
              actionet::h5ad::TransformOptions options;
              options.row_scale = optional_row_scale(std::move(row_scale));
              options.apply_log = apply_log;
              options.pseudocount = pseudocount;
              options.log_scale = log_scale;
              if (output_dtype == "float32") {
                  options.output_dtype = actionet::h5ad::TransformDType::Float32;
              } else if (output_dtype == "float64") {
                  options.output_dtype = actionet::h5ad::TransformDType::Float64;
              } else {
                  throw std::invalid_argument(
                      "output_dtype must be 'float32' or 'float64'");
              }
              options.transfer = transfer_options_from_python(
                  max_buffer_bytes,
                  64ULL * 1024ULL,
                  max_rows_per_batch,
                  preserve_layout,
                  false);
              if (!destination_structure_path.is_none()) {
                  options.destination_structure_path =
                      destination_structure_path.cast<std::string>();
              }
              options.destination_structure_is_exact_copy =
                  destination_structure_is_exact_copy;
              actionet::h5ad::TransferStats stats;
              {
                  py::gil_scoped_release release;
                  stats = actionet::h5ad::transform_matrix(
                      source_file_path,
                      source_group_path,
                      destination_file_path,
                      destination_group_path,
                      options);
              }
              return transfer_stats_to_dict(stats);
          },
          "Persist a row-scaled/log-transformed H5AD matrix natively",
          py::arg("source_file_path"),
          py::arg("source_group_path"),
          py::arg("destination_file_path"),
          py::arg("destination_group_path"),
          py::arg("row_scale"),
          py::arg("apply_log") = false,
          py::arg("pseudocount") = 1.0,
          py::arg("log_scale") = 1.0,
          py::arg("output_dtype") = "float32",
          py::arg("max_buffer_bytes") = 128ULL * 1024ULL * 1024ULL,
          py::arg("max_rows_per_batch") = 16384,
          py::arg("preserve_layout") = true,
          py::arg("destination_structure_path") = py::none(),
          py::arg("destination_structure_is_exact_copy") = false);
}

#else

void init_io(py::module_&) {}

#endif
