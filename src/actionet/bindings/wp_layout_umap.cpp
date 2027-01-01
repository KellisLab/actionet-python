// Pybind11 interface of the independent layout engine (libactionet's layoutUmap), used by
// layout_network(engine="actionet") through actionet/visualization/_layout_actionet.py. Always compiled.

#include "wp_utils.h"
// The engine's own header, not libactionet.hpp: a build with uwot then pulls none of its headers in here.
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

actionet::UmapOptimizer parse_optimizer(const std::string& opt_method) {
    if (opt_method == "adam") return actionet::UmapOptimizer::Adam;
    if (opt_method == "sgd") return actionet::UmapOptimizer::Sgd;
    throw std::invalid_argument("layout_umap: opt_method must be 'adam' or 'sgd', got '" + opt_method + "'");
}

py::tuple layout_umap(py::object G, py::object initial_coords, const std::string& method, int n_components,
                      double spread, double min_dist, double a, double b, int n_epochs, double learning_rate,
                      double repulsion_strength, double negative_sample_rate, bool approx_pow, bool batch,
                      const std::string& opt_method, double alpha, double beta1, double beta2, double eps,
                      double batch_attraction_scale, std::uint64_t seed, int thread_no, bool verbose) {
    const Held<actionet::SparseView> graph = held_sparse(G, "G");
    // float32 and float64 are read in their own dtype and strides; other dtypes become float64.
    Held<actionet::DenseView> init = held_dense_any(initial_coords, "initial_coords");
    if (!actionet::is_floating(init.view.dtype)) init = hold_materialized(init.view);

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
    params.approx_pow = approx_pow;
    params.batch = batch;
    params.optimizer = parse_optimizer(opt_method);
    params.alpha = alpha;
    params.beta1 = beta1;
    params.beta2 = beta2;
    params.eps = eps;
    params.batch_attraction_scale = batch_attraction_scale;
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

    py::dict values;
    values["n_epochs"] = resolved.n_epochs;
    values["alpha"] = resolved.alpha;
    values["a"] = resolved.a;
    values["b"] = resolved.b;
    return py::make_tuple(std::move(coords), std::move(values));
}

} // namespace

void init_layout_umap(py::module_& m) {
    m.def("layout_umap", &layout_umap,
          "Lay out a graph with libactionet's UMAP engine (layoutUmap). Returns (coords, resolved): the "
          "float64 C-order n x n_components coordinates, and the n_epochs, alpha, a and b it used.",
          py::arg("G"), py::arg("initial_coords"), py::arg("method"), py::arg("n_components"), py::arg("spread"),
          py::arg("min_dist"), py::arg("a"), py::arg("b"), py::arg("n_epochs"), py::arg("learning_rate"),
          py::arg("repulsion_strength"), py::arg("negative_sample_rate"), py::arg("approx_pow"), py::arg("batch"),
          py::arg("opt_method"), py::arg("alpha"), py::arg("beta1"), py::arg("beta2"), py::arg("eps"),
          py::arg("batch_attraction_scale"), py::arg("seed"), py::arg("thread_no"), py::arg("verbose"));
}
