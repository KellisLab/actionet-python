// Pybind11 interface for `network` module
// Organized by module header in the order imported.

#include "wp_utils.h"
#include "libactionet.hpp"

namespace py = pybind11;

// build_network =======================================================================================================

py::object build_network(py::object X,
                         std::string algorithm = "k*nn",
                         std::string distance_metric = "jsd", double density = 1.0,
                         int thread_no = 0, std::optional<double> M = std::nullopt,
                         std::optional<double> ef_construction = std::nullopt,
                         std::optional<double> ef = std::nullopt, bool mutual_edges_only = true, int k = 10,
                         bool deterministic = false, bool verbose = true) {
    // float32 and float64 are read row by row where they are; other dtypes become float64.
    Held<actionet::DenseView> input = held_dense_any(X, "H");
    if (!actionet::is_floating(input.view.dtype)) input = hold_materialized(input.view);

    actionet::BuildNetworkParams params;
    params.algorithm = std::move(algorithm);
    params.distance_metric = std::move(distance_metric);
    params.density = density;
    // None maps to the core's 0 = auto sentinel.
    params.M = M.value_or(0.0);
    params.ef_construction = ef_construction.value_or(0.0);
    params.ef = ef.value_or(0.0);
    params.mutual_edges_only = mutual_edges_only;
    params.k = k;

    actionet::ExecutionPolicy policy = make_policy(thread_no, verbose);
    policy.deterministic = deterministic;
    return csr_graph_to_scipy(interruptible(policy, [&](const actionet::ExecutionPolicy& pol) {
        return actionet::buildNetworkCore(input.view, params, pol);
    }));
}

// label_propagation ===================================================================================================

py::array_t<double> run_lpa(py::object G, py::array_t<double> labels, double lambda_param = 1.0, int iters = 3,
                             double sig_threshold = 3.0, py::object fixed_labels = py::none(), int thread_no = 0,
                             bool verbose = true) {
    arma::sp_mat G_sp = scipy_to_arma_sparse(G);
    actionet::throw_if(G_sp.n_rows != G_sp.n_cols,
                       "run_lpa: the graph must be square, got ", G_sp.n_rows, " x ", G_sp.n_cols);
    arma::vec labels_vec = numpy_to_arma_vec(labels);
    actionet::throw_if(labels_vec.n_elem != G_sp.n_rows,
                       "run_lpa: labels length (", labels_vec.n_elem, ") must equal the number of graph nodes (",
                       G_sp.n_rows, ")");

    arma::uvec fixed_labels_vec;
    if (!fixed_labels.is_none()) {
        fixed_labels_vec = index_array(fixed_labels, "fixed_labels", G_sp.n_rows);
    }

    return move_to_numpy(interruptible(make_policy(thread_no, verbose), [&](const actionet::ExecutionPolicy& pol) {
        return actionet::runLPA(G_sp, labels_vec, lambda_param, iters, sig_threshold, fixed_labels_vec, pol);
    }));
}

// network_diffusion ===================================================================================================

py::array_t<double> compute_network_diffusion(py::object G, py::object X0,
                                               double alpha = 0.85, int max_it = 5,
                                               int thread_no = 0, bool approx = false,
                                               int norm_method = 0, double tol = 1e-8) {
    const Held<actionet::SparseView> graph = held_sparse(G, "G");
    const Held<actionet::DenseView> scores = held_dense_any(X0, "X0");
    // The result comes out by cell, which is C order for a cells x features array.
    return move_to_numpy_transposed(interruptible(thread_no, [&](const actionet::ExecutionPolicy& pol) {
        const actionet::PreparedGraph prepared = actionet::prepareGraph(graph.view, norm_method, pol);
        return actionet::diffuse(prepared, scores.view, {alpha, max_it, approx, tol}, pol);
    }));
}

// network_measures ====================================================================================================

py::array_t<int> compute_coreness(py::object G, int thread_no = 0) {
    const Held<actionet::SparseView> graph = held_sparse(G, "G");
    return arma_uvec_to_numpy<int>(interruptible(thread_no, [&](const actionet::ExecutionPolicy& pol) {
        return actionet::computeCoreness(graph.view, pol);
    }));
}

py::array_t<double> compute_archetype_centrality(py::object G, py::object sample_assignments,
                                                 int thread_no = 0) {
    const Held<actionet::SparseView> graph = held_sparse(G, "G");
    actionet::throw_if(graph.view.rows != graph.view.cols,
                       "compute_archetype_centrality: the graph must be square, got ", graph.view.rows, " x ",
                       graph.view.cols);
    const arma::uvec assignments = index_array(sample_assignments, "sample_assignments");
    if (static_cast<int64_t>(assignments.n_elem) != graph.view.rows) {
        throw std::runtime_error(
            "sample_assignments length (" + std::to_string(assignments.n_elem) +
            ") must equal the number of graph nodes (" + std::to_string(graph.view.rows) + ")");
    }
    return move_to_numpy(interruptible(thread_no, [&](const actionet::ExecutionPolicy& pol) {
        return actionet::computeArchetypeCentrality(graph.view, assignments, pol);
    }));
}

// =====================================================================================================================

void init_network(py::module_ &m) {
    // build_network
    m.def("build_network", &build_network, "Build cell-cell network",
          py::arg("H"), py::arg("algorithm") = "k*nn", py::arg("distance_metric") = "jsd",
          py::arg("density") = 1.0, py::arg("thread_no") = 0, py::arg("M") = py::none(),
          py::arg("ef_construction") = py::none(), py::arg("ef") = py::none(),
          py::arg("mutual_edges_only") = true, py::arg("k") = 10, py::arg("deterministic") = false,
          py::arg("verbose") = true);

    // label_propagation
    m.def("run_lpa", &run_lpa, "Run label propagation algorithm",
          py::arg("G"), py::arg("labels"), py::arg("lambda_param") = 1.0, py::arg("iters") = 3,
          py::arg("sig_threshold") = 3.0, py::arg("fixed_labels") = py::none(), py::arg("thread_no") = 0,
          py::arg("verbose") = true);

    // network_diffusion
    m.def("compute_network_diffusion", &compute_network_diffusion,
          "Compute network diffusion",
          py::arg("G"), py::arg("X0"), py::arg("alpha") = 0.85, py::arg("max_it") = 5,
          py::arg("thread_no") = 0, py::arg("approx") = false,
          py::arg("norm_method") = 0, py::arg("tol") = 1e-8);

    // network_measures
    m.def("compute_coreness", &compute_coreness, "Compute graph coreness",
          py::arg("G"), py::arg("thread_no") = 0);

    m.def("compute_archetype_centrality", &compute_archetype_centrality,
          "Compute archetype centrality",
          py::arg("G"), py::arg("sample_assignments"), py::arg("thread_no") = 0);
}
