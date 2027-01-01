// Pybind11 interface for `visualization` module
// Organized by module header in the order imported. The uwot layout binding is in wp_layout_uwot.cpp.

#include "wp_utils.h"
#include "libactionet.hpp"

#include <utility>

namespace py = pybind11;

py::array_t<double> compute_node_colors(py::array_t<double> coordinates, int thread_no = 1, bool verbose = true) {
    arma::mat coords_mat = numpy_to_arma_mat(coordinates);
    arma::mat colors;
    {
        py::gil_scoped_release release;
        colors = actionet::computeNodeColors(coords_mat, thread_no, verbose);
    }
    return move_to_numpy(std::move(colors));
}

// =====================================================================================================================

void init_visualization(py::module_ &m) {
    m.def("compute_node_colors", &compute_node_colors, "Compute node colors from coordinates",
          py::arg("coordinates"), py::arg("thread_no") = 1, py::arg("verbose") = true);
}
