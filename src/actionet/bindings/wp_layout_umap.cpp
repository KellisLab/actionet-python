// Pybind11 interface of the network layout (libactionet's layoutUmap), used by layout_network in
// actionet/visualization/layout.py, and of its parameter check, which run_actionet also uses.

#include "wp_utils.h"
#include "core/execution_policy.hpp"
#include "core/views.hpp"
#include "visualization/umap_layout.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace py = pybind11;

namespace {

actionet::UmapMethod parse_method(const std::string& method) {
    if (method == "umap") return actionet::UmapMethod::Umap;
    if (method == "tumap") return actionet::UmapMethod::Tumap;
    if (method == "largevis") return actionet::UmapMethod::LargeVis;
    throw std::invalid_argument("layout_umap: method must be 'umap', 'tumap' or 'largevis', got '" + method + "'");
}

// Batch mode steps with Adam and the in-place mode with SGD, so there is no optimizer argument. The
// attraction weight of batch mode is UmapLayoutParams' default, 2.
actionet::UmapLayoutParams make_params(const std::string& method, int n_components, double spread, double min_dist,
                                       double a, double b, int n_epochs, double learning_rate,
                                       double repulsion_strength, double negative_sample_rate, bool batch,
                                       double alpha, double beta1, double beta2, double eps) {
    actionet::UmapLayoutParams params;
    params.method = parse_method(method);
    params.n_components = n_components;
    params.spread = spread;
    params.min_dist = min_dist;
    params.a = a;
    params.b = b;
    params.n_epochs = n_epochs;
    params.learning_rate = learning_rate;
    params.repulsion_strength = repulsion_strength;
    params.negative_sample_rate = negative_sample_rate;
    params.batch = batch;
    params.alpha = alpha;
    params.beta1 = beta1;
    params.beta2 = beta2;
    params.eps = eps;
    return params;
}

py::dict resolved_values(const actionet::UmapLayoutResolved& resolved) {
    py::dict values;
    values["n_epochs"] = resolved.n_epochs;
    values["alpha"] = resolved.alpha;
    values["a"] = resolved.a;
    values["b"] = resolved.b;
    return values;
}

// The engine's own parameter check, without a graph, so that callers can run it before expensive steps.
py::dict resolve_umap_layout(std::int64_t n_vertices, const std::string& method, int n_components, double spread,
                             double min_dist, double a, double b, int n_epochs, double learning_rate,
                             double repulsion_strength, double negative_sample_rate, bool batch, double alpha,
                             double beta1, double beta2, double eps) {
    return resolved_values(actionet::resolveUmapLayout(
        make_params(method, n_components, spread, min_dist, a, b, n_epochs, learning_rate, repulsion_strength,
                    negative_sample_rate, batch, alpha, beta1, beta2, eps),
        n_vertices));
}

py::tuple layout_umap(py::object G, py::object initial_coords, const std::string& method, int n_components,
                      double spread, double min_dist, double a, double b, int n_epochs, double learning_rate,
                      double repulsion_strength, double negative_sample_rate, bool batch, double alpha, double beta1,
                      double beta2, double eps, std::uint64_t seed, int thread_no, bool verbose) {
    const Held<actionet::SparseView> graph = held_sparse(G, "G");
    // float32 and float64 are read in their own dtype and strides; other dtypes become float64.
    Held<actionet::DenseView> init = held_dense_any(initial_coords, "initial_coords");
    if (!actionet::is_floating(init.view.dtype)) init = hold_materialized(init.view);

    actionet::UmapLayoutParams params =
        make_params(method, n_components, spread, min_dist, a, b, n_epochs, learning_rate, repulsion_strength,
                    negative_sample_rate, batch, alpha, beta1, beta2, eps);
    params.seed = seed;
    params.verbose = verbose;

    const actionet::UmapLayoutResolved resolved = actionet::resolveUmapLayout(params, graph.view.rows);

    const py::ssize_t n = graph.view.rows;
    const py::ssize_t d = n_components;
    py::array_t<double, py::array::c_style> coords({n, d});
    const actionet::DenseView out = actionet::dense_view_c(coords.mutable_data(), static_cast<std::int64_t>(n),
                                                           static_cast<std::int64_t>(d));
    interruptible(make_policy(thread_no, verbose), [&](const actionet::ExecutionPolicy& pol) {
        actionet::layoutUmap(graph.view, init.view, out, params, pol);
    });

    return py::make_tuple(std::move(coords), resolved_values(resolved));
}

} // namespace

void init_layout_umap(py::module_& m) {
    m.def("layout_umap", &layout_umap,
          "Lay out a graph with libactionet's UMAP engine (layoutUmap). Returns (coords, resolved): the "
          "float64 C-order n x n_components coordinates, and the n_epochs, alpha, a and b it used.",
          py::arg("G"), py::arg("initial_coords"), py::arg("method"), py::arg("n_components"), py::arg("spread"),
          py::arg("min_dist"), py::arg("a"), py::arg("b"), py::arg("n_epochs"), py::arg("learning_rate"),
          py::arg("repulsion_strength"), py::arg("negative_sample_rate"), py::arg("batch"), py::arg("alpha"),
          py::arg("beta1"), py::arg("beta2"), py::arg("eps"), py::arg("seed"), py::arg("thread_no"),
          py::arg("verbose"));

    const actionet::UmapLayoutParams defaults;
    m.def("resolve_umap_layout", &resolve_umap_layout,
          "Check the parameters of layout_umap for a graph of n_vertices vertices, without laying anything out. "
          "Returns the n_epochs, alpha, a and b it would use; raises ValueError for an invalid parameter.",
          py::arg("n_vertices"), py::kw_only(), py::arg("method") = "umap",
          py::arg("n_components") = defaults.n_components, py::arg("spread") = defaults.spread,
          py::arg("min_dist") = defaults.min_dist, py::arg("a") = defaults.a, py::arg("b") = defaults.b,
          py::arg("n_epochs") = defaults.n_epochs, py::arg("learning_rate") = defaults.learning_rate,
          py::arg("repulsion_strength") = defaults.repulsion_strength,
          py::arg("negative_sample_rate") = defaults.negative_sample_rate, py::arg("batch") = defaults.batch,
          py::arg("alpha") = defaults.alpha, py::arg("beta1") = defaults.beta1, py::arg("beta2") = defaults.beta2,
          py::arg("eps") = defaults.eps);
}
