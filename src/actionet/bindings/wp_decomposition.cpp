// Pybind11 interface for `decomposition` module
// Organized by module header in the order imported.

#include "wp_utils.h"
#include "wp_to_dict.hpp"
#include "libactionet.hpp"

#include <cstdint>
#include <optional>
#include <vector>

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

using LabelArray = py::array_t<std::int64_t, py::array::forcecast>;

py::array_t<double> design_product(py::object S, std::optional<LabelArray> labels, std::vector<arma::uword> n_levels,
                                   py::object dense) {
    const bool has_dense = !dense.is_none();
    if (!labels && !has_dense) {
        throw std::invalid_argument("design_product: pass labels, dense columns, or both");
    }
    arma::imat codes;
    if (labels) {
        if (labels->ndim() != 2) throw std::invalid_argument("design_product: labels must be 2-D (cells x factors)");
        const auto view = labels->unchecked<2>();
        const py::ssize_t n_rows = view.shape(0);
        const py::ssize_t n_cols = view.shape(1);
        codes.set_size(static_cast<arma::uword>(n_rows), static_cast<arma::uword>(n_cols));
        if (n_rows > 0) {
            for (py::ssize_t j = 0; j < n_cols; ++j) {
                arma::sword* dst = codes.colptr(static_cast<arma::uword>(j));
                for (py::ssize_t i = 0; i < n_rows; ++i) {
                    dst[i] = static_cast<arma::sword>(view(i, j));
                }
            }
        }
    }
    const arma::uvec levels(n_levels);
    Held<actionet::DenseView> held;
    if (has_dense) held = held_dense_f(dense, "dense");

    return move_to_numpy(with_operator(S, [&](const actionet::MatrixOperator& op) {
        arma::mat Z;
        if (labels) op.rmatmat_indicator(codes, levels, Z);
        if (has_dense) {
            const arma::mat D = actionet::alias_const(held.view);
            actionet::throw_if(D.n_rows != op.rows(), "design_product: ", D.n_rows, " design rows for ", op.rows(),
                               " cells");
            arma::mat Z_dense;
            op.rmatmat(D, Z_dense);
            Z = labels ? arma::mat(arma::join_rows(Z, Z_dense)) : std::move(Z_dense);
        }
        return Z;
    }));
}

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

py::dict orthogonalize(py::object S, py::array_t<double> old_S_r, py::array_t<double> old_U, py::array_t<double> old_A,
                       py::array_t<double> old_B, py::array_t<double> old_sigma, py::array_t<double> Z, int svd_alg,
                       int max_it, int seed) {
    validate_python_svd_algorithm(svd_alg, "orthogonalize");
    const auto reduction = reduction_from_python(old_S_r, old_U, old_A, old_B, old_sigma);
    const arma::mat Z_raw = numpy_to_arma_mat(Z);
    return kernel_reduction_with_svd_to_dict(
        with_operator(S, [&](const actionet::MatrixOperator& op) {
            return actionet::orthogonalize(op, reduction, Z_raw, svd_alg, max_it, seed);
        }));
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

py::dict run_svd(py::object A, int k = 30, int max_it = 0, int seed = 0,
                 int algorithm = actionet::ALG_LANCZOS, bool verbose = true) {
    validate_python_svd_algorithm(algorithm, "run_svd");
    return svd_to_dict(with_operator(A, [&](const actionet::MatrixOperator& op) {
        return actionet::runSVD_Operator(op, k, max_it, seed, algorithm, verbose);
    }));
}

// =====================================================================================================================

void init_decomposition(py::module_ &m) {
    // orthogonalization
    m.def("design_product", &design_product,
          "Gene-space directions S' D (genes x columns) of a cell design D. S is a scipy sparse matrix, an "
          "array or a backed operator. D has the one-hot columns of each factor in labels (cells x factors, "
          "negative = none), then the dense columns.",
          py::arg("S"), py::arg("labels") = py::none(), py::arg("n_levels") = std::vector<arma::uword>{},
          py::arg("dense") = py::none());

    m.def("operator_product", &operator_product,
          "One product with S (scipy sparse matrix, array or backed operator), for tests: S X ('forward'), "
          "S' X ('transpose'), or the pair (S X, S' S X) of one normal product ('normal').",
          py::arg("S"), py::arg("X"), py::arg("kind") = "forward");

    m.def("orthogonalize", &orthogonalize,
          "Remove the gene-space directions Z (genes x q) from a reduction of S",
          py::arg("S"), py::arg("old_S_r"), py::arg("old_U"), py::arg("old_A"), py::arg("old_B"),
          py::arg("old_sigma"), py::arg("Z"), py::arg("svd_alg"), py::arg("max_it") = 0, py::arg("seed") = 0);

    // svd_main
    m.def("perturbed_svd", &perturbed_svd, "Compute perturbed SVD",
          py::arg("u"), py::arg("d"), py::arg("v"), py::arg("A"), py::arg("B"));

    m.def("run_svd", &run_svd,
          "Run truncated SVD on a scipy sparse matrix, dense array, or backed operator",
          py::arg("A"), py::arg("k") = 30, py::arg("max_it") = 0, py::arg("seed") = 0,
          py::arg("algorithm") = actionet::ALG_LANCZOS, py::arg("verbose") = true);
}
