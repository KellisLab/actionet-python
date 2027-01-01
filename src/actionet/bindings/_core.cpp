// Pybind11 interface for ACTIONet
// Main module definition that includes all submodules

#include <pybind11/pybind11.h>

#include "core/parallel.hpp"

#include <exception>

namespace py = pybind11;

// Forward declarations for initialization functions
void configure_mkl_layers() noexcept;
void init_action(py::module_ &m);
void init_network(py::module_ &m);
void init_annotation(py::module_ &m);
void init_decomposition(py::module_ &m);
void init_io(py::module_ &m);
void init_tools(py::module_ &m);
void init_visualization(py::module_ &m);
void init_layout_umap(py::module_ &m);
#ifndef LIBACTIONET_NO_UWOT
void init_layout_uwot(py::module_ &m);
#endif
void init_build_info(py::module_ &m);
void init_debug(py::module_ &m);

PYBIND11_MODULE(_core, m) {
    // MKL fixes its threading and interface layers at its first call.
    configure_mkl_layers();

    m.doc() = "ACTIONet C++ core bindings";

    // interruptible() re-raises the pending signal exception itself; this
    // covers cancellation without one.
    py::register_local_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const actionet::Cancelled& e) {
            PyErr_SetString(PyExc_KeyboardInterrupt, e.what());
        }
    });

    // Initialize all submodules
    init_action(m);
    init_network(m);
    init_annotation(m);
    init_decomposition(m);
    init_io(m);
    init_tools(m);
    init_visualization(m);
    init_layout_umap(m);
#ifndef LIBACTIONET_NO_UWOT
    init_layout_uwot(m);
#endif
    init_build_info(m);
    init_debug(m);
}
