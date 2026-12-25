// Pybind11 interface for `decomposition` module
// Organized by module header in the order imported.

#include "wp_utils.h"
#include "wp_to_dict.hpp"
#include "libactionet.hpp"

namespace py = pybind11;

// orthogonalization ===================================================================================================

namespace {
    // Reduction in the Plan 02 public layout: {S_r (cells x k), sigma, U (genes x k), A, B}.
    actionet::KernelReductionResult reduction_from_python(const py::array& S_r, const py::array& U, const py::array& A,
                                                          const py::array& B, py::array_t<double> sigma) {
        actionet::KernelReductionResult reduction;
        reduction.S_r   = numpy_to_arma_mat(S_r);
        reduction.sigma = numpy_to_arma_vec(sigma);
        reduction.U     = numpy_to_arma_mat(U);
        reduction.A     = numpy_to_arma_mat(A);
        reduction.B     = numpy_to_arma_mat(B);
        return reduction;
    }
} // namespace

py::dict orthogonalize_batch_effect_sparse(py::object S, py::array_t<double> old_S_r,
                                             py::array_t<double> old_U, py::array_t<double> old_A,
                                             py::array_t<double> old_B, py::array_t<double> old_sigma,
                                             py::array_t<double> design,
                                             int svd_alg, int max_it, int seed) {
    validate_python_svd_algorithm(svd_alg, "orthogonalize_batch_effect_sparse");
    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    const arma::mat design_mat = numpy_to_arma_mat(design);
    return kernel_reduction_with_svd_to_dict(with_sparse_operator(S, caches_transpose(svd_alg), [&](const actionet::MatrixOperator& op) {
        return actionet::orthogonalizeBatchEffect_Operator(op, reduction, design_mat, svd_alg, max_it, seed);
    }));
}

py::dict orthogonalize_batch_effect_sparse_labels(
    py::object S,
    py::array_t<double> old_S_r,
    py::array_t<double> old_U, py::array_t<double> old_A,
    py::array_t<double> old_B, py::array_t<double> old_sigma,
    py::array_t<long long, py::array::c_style | py::array::forcecast> batch_labels,
    long long n_batches,
    int svd_alg, int max_it, int seed) {

    validate_python_svd_algorithm(svd_alg, "orthogonalize_batch_effect_sparse_labels");
    if (n_batches <= 0) {
        throw std::runtime_error(
            "orthogonalize_batch_effect_sparse_labels: n_batches must be positive");
    }
    if (batch_labels.ndim() != 1) {
        throw std::runtime_error(
            "orthogonalize_batch_effect_sparse_labels: batch_labels must be 1D");
    }
    const auto label_view = batch_labels.unchecked<1>();
    arma::Col<arma::sword> labels(static_cast<arma::uword>(label_view.shape(0)));
    for (arma::uword i = 0; i < labels.n_elem; ++i) {
        labels(i) = static_cast<arma::sword>(label_view(static_cast<py::ssize_t>(i)));
    }

    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    return kernel_reduction_with_svd_to_dict(
        with_sparse_operator(S, caches_transpose(svd_alg), [&](const actionet::SparseMatrixOperator& op) {
            return actionet::orthogonalizeBatchEffect_Labels(
                op, reduction, labels, static_cast<arma::uword>(n_batches), svd_alg, max_it, seed);
        }));
}

py::dict orthogonalize_batch_effect_dense(py::object S, py::array_t<double> old_S_r,
                                            py::array_t<double> old_U, py::array_t<double> old_A,
                                            py::array_t<double> old_B, py::array_t<double> old_sigma,
                                            py::array_t<double> design,
                                            int svd_alg, int max_it, int seed) {
    validate_python_svd_algorithm(svd_alg, "orthogonalize_batch_effect_dense");
    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    const arma::mat design_mat = numpy_to_arma_mat(design);
    return kernel_reduction_with_svd_to_dict(with_dense_operator(S, [&](const actionet::MatrixOperator& op) {
        return actionet::orthogonalizeBatchEffect_Operator(op, reduction, design_mat, svd_alg, max_it, seed);
    }));
}

py::dict orthogonalize_basal_sparse(py::object S, py::array_t<double> old_S_r,
                                      py::array_t<double> old_U, py::array_t<double> old_A,
                                      py::array_t<double> old_B, py::array_t<double> old_sigma,
                                      py::array_t<double> basal,
                                      int svd_alg, int max_it, int seed) {
    validate_python_svd_algorithm(svd_alg, "orthogonalize_basal_sparse");
    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    const arma::mat basal_mat = numpy_to_arma_mat(basal);
    return kernel_reduction_with_svd_to_dict(with_sparse_operator(S, caches_transpose(svd_alg), [&](const actionet::MatrixOperator& op) {
        return actionet::orthogonalizeBasal_Operator(op, reduction, basal_mat, svd_alg, max_it, seed);
    }));
}

py::dict orthogonalize_basal_dense(py::object S, py::array_t<double> old_S_r,
                                     py::array_t<double> old_U, py::array_t<double> old_A,
                                     py::array_t<double> old_B, py::array_t<double> old_sigma,
                                     py::array_t<double> basal,
                                     int svd_alg, int max_it, int seed) {
    validate_python_svd_algorithm(svd_alg, "orthogonalize_basal_dense");
    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    const arma::mat basal_mat = numpy_to_arma_mat(basal);
    return kernel_reduction_with_svd_to_dict(with_dense_operator(S, [&](const actionet::MatrixOperator& op) {
        return actionet::orthogonalizeBasal_Operator(op, reduction, basal_mat, svd_alg, max_it, seed);
    }));
}

py::dict orthogonalize_batch_effect_operator(
    std::shared_ptr<actionet::MatrixOperator> op,
    py::array_t<double> old_S_r,
    py::array_t<double> old_U, py::array_t<double> old_A,
    py::array_t<double> old_B, py::array_t<double> old_sigma,
    py::array_t<double> design,
    int svd_alg, int max_it, int seed) {

    if (!op) {
        throw std::runtime_error("orthogonalize_batch_effect_operator: operator is null");
    }
    validate_python_svd_algorithm(svd_alg, "orthogonalize_batch_effect_operator");
    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    const arma::mat design_mat = numpy_to_arma_mat(design);

    actionet::KernelReductionResult result = interruptible([&] {
        return actionet::orthogonalizeBatchEffect_Operator(*op, reduction, design_mat, svd_alg, max_it, seed);
    });
    return kernel_reduction_with_svd_to_dict(std::move(result));
}

py::dict orthogonalize_basal_operator(
    std::shared_ptr<actionet::MatrixOperator> op,
    py::array_t<double> old_S_r,
    py::array_t<double> old_U, py::array_t<double> old_A,
    py::array_t<double> old_B, py::array_t<double> old_sigma,
    py::array_t<double> basal,
    int svd_alg, int max_it, int seed) {

    if (!op) {
        throw std::runtime_error("orthogonalize_basal_operator: operator is null");
    }
    validate_python_svd_algorithm(svd_alg, "orthogonalize_basal_operator");
    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    const arma::mat basal_mat = numpy_to_arma_mat(basal);

    actionet::KernelReductionResult result = interruptible([&] {
        return actionet::orthogonalizeBasal_Operator(*op, reduction, basal_mat, svd_alg, max_it, seed);
    });
    return kernel_reduction_with_svd_to_dict(std::move(result));
}

// perturbed_svd ============================================================================================================

py::dict perturbed_svd(py::array_t<double> u, py::array_t<double> d, py::array_t<double> v,
                       py::array_t<double> A, py::array_t<double> B) {
    actionet::SVDResult svd;
    svd.U     = numpy_to_arma_mat(u);
    svd.sigma = numpy_to_arma_vec(d);
    svd.V     = numpy_to_arma_mat(v);

    arma::mat A_mat = numpy_to_arma_mat(A);
    arma::mat B_mat = numpy_to_arma_mat(B);

    actionet::PerturbedSVDResult perturbed;
    {
        py::gil_scoped_release release;
        perturbed = actionet::perturbedSVD(svd, A_mat, B_mat);
    }
    return perturbed_svd_to_dict(std::move(perturbed));
}

// svd_main ============================================================================================================

py::dict run_svd_sparse(py::object A, int k = 30, int max_it = 0, int seed = 0,
                        int algorithm = 0, bool verbose = true) {
    validate_python_svd_algorithm(algorithm, "run_svd_sparse");
    return svd_to_dict(with_sparse_operator(A, caches_transpose(algorithm), [&](const actionet::MatrixOperator& op) {
        return actionet::runSVD_Operator(op, k, max_it, seed, algorithm, verbose);
    }));
}

py::dict run_svd_dense(py::object A, int k = 30, int max_it = 0, int seed = 0,
                       int algorithm = 0, bool verbose = true) {
    validate_python_svd_algorithm(algorithm, "run_svd_dense");
    return svd_to_dict(with_dense_operator(A, [&](const actionet::MatrixOperator& op) {
        return actionet::runSVD_Operator(op, k, max_it, seed, algorithm, verbose);
    }));
}

// =====================================================================================================================

void init_decomposition(py::module_ &m) {
    // orthogonalization
    m.def("orthogonalize_batch_effect_sparse", &orthogonalize_batch_effect_sparse,
          "Orthogonalize batch effects (sparse)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("design"),
          py::arg("svd_alg") = 0, py::arg("max_it") = 0, py::arg("seed") = 0);

    m.def("orthogonalize_batch_effect_sparse_labels", &orthogonalize_batch_effect_sparse_labels,
          "Orthogonalize batch effects (sparse, one-hot labels fast path)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"),
          py::arg("batch_labels"), py::arg("n_batches"),
          py::arg("svd_alg") = 0, py::arg("max_it") = 0, py::arg("seed") = 0);

    m.def("orthogonalize_batch_effect_dense", &orthogonalize_batch_effect_dense,
          "Orthogonalize batch effects (dense)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("design"),
          py::arg("svd_alg") = 1, py::arg("max_it") = 0, py::arg("seed") = 0);

    m.def("orthogonalize_basal_sparse", &orthogonalize_basal_sparse,
          "Orthogonalize basal expression (sparse)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("basal"),
          py::arg("svd_alg") = 0, py::arg("max_it") = 0, py::arg("seed") = 0);

    m.def("orthogonalize_basal_dense", &orthogonalize_basal_dense,
          "Orthogonalize basal expression (dense)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("basal"),
          py::arg("svd_alg") = 1, py::arg("max_it") = 0, py::arg("seed") = 0);

    m.def("orthogonalize_batch_effect_operator", &orthogonalize_batch_effect_operator,
          "Orthogonalize batch effects (operator-backed)",
          py::arg("op"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("design"),
          py::arg("svd_alg") = 1, py::arg("max_it") = 0, py::arg("seed") = 0);

    m.def("orthogonalize_basal_operator", &orthogonalize_basal_operator,
          "Orthogonalize basal expression (operator-backed)",
          py::arg("op"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("basal"),
          py::arg("svd_alg") = 1, py::arg("max_it") = 0, py::arg("seed") = 0);

    // svd_main
    m.def("perturbed_svd", &perturbed_svd, "Compute perturbed SVD",
          py::arg("u"), py::arg("d"), py::arg("v"), py::arg("A"), py::arg("B"));

    m.def("run_svd_sparse", &run_svd_sparse, "Run SVD (sparse)",
          py::arg("A"), py::arg("k") = 30, py::arg("max_it") = 0, py::arg("seed") = 0,
          py::arg("algorithm") = 0, py::arg("verbose") = true);

    m.def("run_svd_dense", &run_svd_dense, "Run SVD (dense)",
          py::arg("A"), py::arg("k") = 30, py::arg("max_it") = 0, py::arg("seed") = 0,
          py::arg("algorithm") = 0, py::arg("verbose") = true);
}
