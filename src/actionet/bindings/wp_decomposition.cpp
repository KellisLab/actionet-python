// Pybind11 interface for `decomposition` module
// Organized by module header in the order imported.

#include "wp_utils.h"
#include "wp_to_dict.hpp"
#include "libactionet.hpp"

namespace py = pybind11;

// orthogonalization ===================================================================================================

py::dict orthogonalize_batch_effect_sparse(py::object S, py::array_t<double> old_S_r,
                                             py::array_t<double> old_U, py::array_t<double> old_A,
                                             py::array_t<double> old_B, py::array_t<double> old_sigma,
                                             py::array_t<double> design) {
    arma::sp_mat S_sp = scipy_to_arma_sparse(S);
    arma::mat S_r_mat = numpy_to_arma_mat(old_S_r);
    arma::mat U_mat = numpy_to_arma_mat(old_U);
    arma::mat A_mat = numpy_to_arma_mat(old_A);
    arma::mat B_mat = numpy_to_arma_mat(old_B);
    arma::vec sigma_vec = numpy_to_arma_vec(old_sigma);
    arma::mat design_mat = numpy_to_arma_mat(design);

    // Plan 02 public layout: {S_r (cells x k), sigma, U (genes x k), A, B}
    arma::field<arma::mat> SVD_results = pack_reduction_field(std::move(S_r_mat), std::move(sigma_vec), std::move(U_mat),
                                                              std::move(A_mat), std::move(B_mat));

    arma::field<arma::mat> orth_reduction;
    {
        py::gil_scoped_release release;
        orth_reduction = actionet::orthogonalizeBatchEffect(S_sp, SVD_results, design_mat);
    }

    return reduction_field_to_dict(std::move(orth_reduction));
}

py::dict orthogonalize_batch_effect_sparse_labels(
    py::object S,
    py::array_t<double> old_S_r,
    py::array_t<double> old_U, py::array_t<double> old_A,
    py::array_t<double> old_B, py::array_t<double> old_sigma,
    py::array_t<long long, py::array::c_style | py::array::forcecast> batch_labels,
    long long n_batches) {

    if (n_batches <= 0) {
        throw std::runtime_error(
            "orthogonalize_batch_effect_sparse_labels: n_batches must be positive");
    }

    arma::sp_mat S_sp = scipy_to_arma_sparse(S);
    arma::mat S_r_mat = numpy_to_arma_mat(old_S_r);
    arma::mat U_mat = numpy_to_arma_mat(old_U);
    arma::mat A_mat = numpy_to_arma_mat(old_A);
    arma::mat B_mat = numpy_to_arma_mat(old_B);
    arma::vec sigma_vec = numpy_to_arma_vec(old_sigma);

    py::buffer_info buf = batch_labels.request();
    if (buf.ndim != 1) {
        throw std::runtime_error(
            "orthogonalize_batch_effect_sparse_labels: batch_labels must be 1D");
    }
    const auto* lbl_ptr = static_cast<const long long*>(buf.ptr);
    const arma::uword n_cells = static_cast<arma::uword>(buf.shape[0]);
    arma::Col<arma::sword> labels(n_cells);
    for (arma::uword i = 0; i < n_cells; ++i) {
        labels(i) = static_cast<arma::sword>(lbl_ptr[i]);
    }

    arma::field<arma::mat> SVD_results = pack_reduction_field(std::move(S_r_mat), std::move(sigma_vec), std::move(U_mat),
                                                              std::move(A_mat), std::move(B_mat));

    arma::field<arma::mat> orth_reduction;
    {
        py::gil_scoped_release release;
        orth_reduction = actionet::orthogonalizeBatchEffect_sparse_labels(
            S_sp, SVD_results, labels, static_cast<arma::uword>(n_batches));
    }

    return reduction_field_to_dict(std::move(orth_reduction));
}

py::dict orthogonalize_batch_effect_dense(py::array_t<double> S, py::array_t<double> old_S_r,
                                            py::array_t<double> old_U, py::array_t<double> old_A,
                                            py::array_t<double> old_B, py::array_t<double> old_sigma,
                                            py::array_t<double> design) {
    arma::mat S_mat = numpy_to_arma_mat(S);
    arma::mat S_r_mat = numpy_to_arma_mat(old_S_r);
    arma::mat U_mat = numpy_to_arma_mat(old_U);
    arma::mat A_mat = numpy_to_arma_mat(old_A);
    arma::mat B_mat = numpy_to_arma_mat(old_B);
    arma::vec sigma_vec = numpy_to_arma_vec(old_sigma);
    arma::mat design_mat = numpy_to_arma_mat(design);

    // Plan 02 public layout: {S_r (cells x k), sigma, U (genes x k), A, B}
    arma::field<arma::mat> SVD_results = pack_reduction_field(std::move(S_r_mat), std::move(sigma_vec), std::move(U_mat),
                                                              std::move(A_mat), std::move(B_mat));

    arma::field<arma::mat> orth_reduction;
    {
        py::gil_scoped_release release;
        orth_reduction = actionet::orthogonalizeBatchEffect(S_mat, SVD_results, design_mat);
    }

    return reduction_field_to_dict(std::move(orth_reduction));
}

py::dict orthogonalize_basal_sparse(py::object S, py::array_t<double> old_S_r,
                                      py::array_t<double> old_U, py::array_t<double> old_A,
                                      py::array_t<double> old_B, py::array_t<double> old_sigma,
                                      py::array_t<double> basal) {
    arma::sp_mat S_sp = scipy_to_arma_sparse(S);
    arma::mat S_r_mat = numpy_to_arma_mat(old_S_r);
    arma::mat U_mat = numpy_to_arma_mat(old_U);
    arma::mat A_mat = numpy_to_arma_mat(old_A);
    arma::mat B_mat = numpy_to_arma_mat(old_B);
    arma::vec sigma_vec = numpy_to_arma_vec(old_sigma);
    arma::mat basal_mat = numpy_to_arma_mat(basal);

    // Plan 02 public layout: {S_r (cells x k), sigma, U (genes x k), A, B}
    arma::field<arma::mat> SVD_results = pack_reduction_field(std::move(S_r_mat), std::move(sigma_vec), std::move(U_mat),
                                                              std::move(A_mat), std::move(B_mat));

    arma::field<arma::mat> orth_reduction;
    {
        py::gil_scoped_release release;
        orth_reduction = actionet::orthogonalizeBasal(S_sp, SVD_results, basal_mat);
    }

    return reduction_field_to_dict(std::move(orth_reduction));
}

py::dict orthogonalize_basal_dense(py::array_t<double> S, py::array_t<double> old_S_r,
                                     py::array_t<double> old_U, py::array_t<double> old_A,
                                     py::array_t<double> old_B, py::array_t<double> old_sigma,
                                     py::array_t<double> basal) {
    arma::mat S_mat = numpy_to_arma_mat(S);
    arma::mat S_r_mat = numpy_to_arma_mat(old_S_r);
    arma::mat U_mat = numpy_to_arma_mat(old_U);
    arma::mat A_mat = numpy_to_arma_mat(old_A);
    arma::mat B_mat = numpy_to_arma_mat(old_B);
    arma::vec sigma_vec = numpy_to_arma_vec(old_sigma);
    arma::mat basal_mat = numpy_to_arma_mat(basal);

    // Plan 02 public layout: {S_r (cells x k), sigma, U (genes x k), A, B}
    arma::field<arma::mat> SVD_results = pack_reduction_field(std::move(S_r_mat), std::move(sigma_vec), std::move(U_mat),
                                                              std::move(A_mat), std::move(B_mat));

    arma::field<arma::mat> orth_reduction;
    {
        py::gil_scoped_release release;
        orth_reduction = actionet::orthogonalizeBasal(S_mat, SVD_results, basal_mat);
    }

    return reduction_field_to_dict(std::move(orth_reduction));
}

py::dict orthogonalize_batch_effect_operator(
    std::shared_ptr<actionet::MatrixOperator> op,
    py::array_t<double> old_S_r,
    py::array_t<double> old_U, py::array_t<double> old_A,
    py::array_t<double> old_B, py::array_t<double> old_sigma,
    py::array_t<double> design) {

    if (!op) {
        throw std::runtime_error("orthogonalize_batch_effect_operator: operator is null");
    }

    arma::mat S_r_mat = numpy_to_arma_mat(old_S_r);
    arma::mat U_mat = numpy_to_arma_mat(old_U);
    arma::mat A_mat = numpy_to_arma_mat(old_A);
    arma::mat B_mat = numpy_to_arma_mat(old_B);
    arma::vec sigma_vec = numpy_to_arma_vec(old_sigma);
    arma::mat design_mat = numpy_to_arma_mat(design);

    actionet::KernelReductionResult reduction;
    reduction.S_r   = std::move(S_r_mat);
    reduction.sigma = std::move(sigma_vec);
    reduction.U     = std::move(U_mat);
    reduction.A     = std::move(A_mat);
    reduction.B     = std::move(B_mat);

    actionet::KernelReductionResult result;
    {
        py::gil_scoped_release release;
        result = actionet::orthogonalizeBatchEffect_Operator(
            *op, reduction, design_mat);
    }

    return kernel_reduction_to_dict(std::move(result));
}

py::dict orthogonalize_basal_operator(
    std::shared_ptr<actionet::MatrixOperator> op,
    py::array_t<double> old_S_r,
    py::array_t<double> old_U, py::array_t<double> old_A,
    py::array_t<double> old_B, py::array_t<double> old_sigma,
    py::array_t<double> basal) {

    if (!op) {
        throw std::runtime_error("orthogonalize_basal_operator: operator is null");
    }

    arma::mat S_r_mat = numpy_to_arma_mat(old_S_r);
    arma::mat U_mat = numpy_to_arma_mat(old_U);
    arma::mat A_mat = numpy_to_arma_mat(old_A);
    arma::mat B_mat = numpy_to_arma_mat(old_B);
    arma::vec sigma_vec = numpy_to_arma_vec(old_sigma);
    arma::mat basal_mat = numpy_to_arma_mat(basal);

    actionet::KernelReductionResult reduction;
    reduction.S_r   = std::move(S_r_mat);
    reduction.sigma = std::move(sigma_vec);
    reduction.U     = std::move(U_mat);
    reduction.A     = std::move(A_mat);
    reduction.B     = std::move(B_mat);

    actionet::KernelReductionResult result;
    {
        py::gil_scoped_release release;
        result = actionet::orthogonalizeBasal_Operator(
            *op, reduction, basal_mat);
    }

    return kernel_reduction_to_dict(std::move(result));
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
    arma::sp_mat A_sp = scipy_to_arma_sparse(A);
    arma::field<arma::mat> res;
    {
        py::gil_scoped_release release;
        res = actionet::runSVD(A_sp, k, max_it, seed, algorithm, verbose);
    }

    return svd_field_to_dict(std::move(res));
}

py::dict run_svd_dense(py::object A, int k = 30, int max_it = 0, int seed = 0,
                       int algorithm = 0, bool verbose = true) {
    validate_python_svd_algorithm(algorithm, "run_svd_dense");
    arma::mat A_mat = numpy_to_arma_mat(A);
    arma::field<arma::mat> res;
    {
        py::gil_scoped_release release;
        res = actionet::runSVD(A_mat, k, max_it, seed, algorithm, verbose);
    }

    return svd_field_to_dict(std::move(res));
}

// =====================================================================================================================

void init_decomposition(py::module_ &m) {
    // orthogonalization
    m.def("orthogonalize_batch_effect_sparse", &orthogonalize_batch_effect_sparse,
          "Orthogonalize batch effects (sparse)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("design"));

    m.def("orthogonalize_batch_effect_sparse_labels", &orthogonalize_batch_effect_sparse_labels,
          "Orthogonalize batch effects (sparse, one-hot labels fast path)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"),
          py::arg("batch_labels"), py::arg("n_batches"));

    m.def("orthogonalize_batch_effect_dense", &orthogonalize_batch_effect_dense,
          "Orthogonalize batch effects (dense)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("design"));

    m.def("orthogonalize_basal_sparse", &orthogonalize_basal_sparse,
          "Orthogonalize basal expression (sparse)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("basal"));

    m.def("orthogonalize_basal_dense", &orthogonalize_basal_dense,
          "Orthogonalize basal expression (dense)",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("basal"));

    m.def("orthogonalize_batch_effect_operator", &orthogonalize_batch_effect_operator,
          "Orthogonalize batch effects (operator-backed)",
          py::arg("op"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("design"));

    m.def("orthogonalize_basal_operator", &orthogonalize_basal_operator,
          "Orthogonalize basal expression (operator-backed)",
          py::arg("op"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"),
          py::arg("old_B"), py::arg("old_sigma"), py::arg("basal"));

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
