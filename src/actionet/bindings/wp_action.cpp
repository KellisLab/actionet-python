// Pybind11 interface for `action` module
// Organized by module header in the order imported.

#include "wp_utils.h"
#include "wp_to_dict.hpp"
#include "libactionet.hpp"

namespace py = pybind11;

// aa ==================================================================================================================

py::dict run_aa(py::object A, py::object W0, int max_it = 100, double tol = 1e-6) {
    const auto A_held = held_dense_f(A, "A");
    const auto W0_held = held_dense_f(W0, "W0");
    const arma::mat A_mat = actionet::alias_const(A_held.view);
    const arma::mat W0_mat = actionet::alias_const(W0_held.view);

    arma::mat W;
    arma::field<arma::mat> res = interruptible([&] {
        arma::field<arma::mat> aa = actionet::runAA(A_mat, W0_mat, max_it, tol);
        W = A_mat * aa(0);
        return aa;
    });

    py::dict out;
    out["C"] = move_to_numpy(std::move(res(0)));
    out["H"] = move_to_numpy(std::move(res(1)));
    out["W"] = move_to_numpy(std::move(W));

    return out;
}

// action_decomp =======================================================================================================
//
// ACTION ``tol`` defaults intentionally diverge across the three front ends:
//   * C++ core (``runACTION`` in action_main.hpp):     1e-6   (default for R and direct C++ callers).
//   * pybind11 binding (``decomp_action`` / ``run_action``): 1e-16
//     — kept as a stricter fallback in case a caller invokes ``actionet._core``
//       directly without going through the Python wrapper.
//   * Python wrapper (``actionet.action.run_action``): 1e-100
//     — documented in ``src/actionet/action/run_action.py`` docstring.
// Below machine epsilon a tolerance never stops early, so the last two both run
// ``max_it`` iterations.
// The Python-facing calls always pass an explicit ``tolerance``, so the
// pybind default here is effectively used only by ``actionet._core`` power
// users who bypass the Python wrapper.  See also ``context/DECISIONS.md``.

py::dict decomp_action(py::object S_r, int k_min = 2, int k_max = 30,
                       int max_it = 100, double tol = 1e-16, int thread_no = 0, bool verbose = true) {
    const auto held = held_dense_f(S_r, "S_r", /*transposed=*/true);  // cells x d -> d x cells
    const arma::mat S_r_dxn = actionet::alias_const(held.view);

    actionet::ResACTION trace = interruptible(make_policy(thread_no, verbose), [&](const actionet::ExecutionPolicy& pol) {
        return actionet::decompACTION(S_r_dxn, k_min, k_max, max_it, tol, pol);
    });

    return action_trace_to_dict(std::move(trace));
}

py::dict run_action(py::object S_r, int k_min = 2, int k_max = 30,
                    int max_it = 100, double tol = 1e-16,
                    double spec_th = -3.0, int min_obs = 3, int thread_no = 0,
                    bool return_c_matrices = true, bool prenormalize = false, bool verbose = true) {
    // cells x d. The core reads any layout when it normalizes, which is then the only copy.
    const auto held = prenormalize ? held_dense_any(S_r, "S_r") : held_dense_f(S_r, "S_r", /*transposed=*/true);
    const actionet::DenseView cells = prenormalize ? held.view : held.view.t();
    if (prenormalize) record_marshal_copy(static_cast<std::size_t>(cells.size()) * sizeof(double));

    actionet::ACTIONOptions opt;
    opt.k_min = k_min;
    opt.k_max = k_max;
    opt.max_it = max_it;
    opt.tol = tol;
    opt.spec_th = spec_th;
    opt.min_obs = min_obs;
    opt.return_c_matrices = return_c_matrices;
    opt.prenormalize = prenormalize;

    actionet::ACTIONResult res = interruptible(make_policy(thread_no, verbose), [&](const actionet::ExecutionPolicy& pol) {
        return actionet::runACTION_internal(cells, opt, pol);
    });
    return action_result_to_dict(std::move(res), return_c_matrices);
}

// action_post =========================================================================================================

py::dict collect_archetypes(py::object C_stacked, py::object H_stacked,
                            double spec_th = -3.0, int min_obs = 3, int thread_no = 0, bool verbose = true) {
    const auto C_held = held_dense_f(C_stacked, "C_stacked");
    const auto H_held = held_dense_f(H_stacked, "H_stacked");
    const arma::mat C_mat = actionet::alias_const(C_held.view);
    const arma::mat H_mat = actionet::alias_const(H_held.view);

    actionet::ResCollectArch results = interruptible(make_policy(thread_no, verbose), [&](const actionet::ExecutionPolicy& pol) {
        return actionet::collectArchetypes(C_mat, H_mat, spec_th, min_obs, pol);
    });

    py::dict out;
    // Return 0-indexed for Python
    py::list selected_archs_list;
    for (size_t i = 0; i < results.selected_archs.n_elem; i++) {
        selected_archs_list.append(results.selected_archs(i));
    }
    out["selected_archs"] = selected_archs_list;
    out["C_stacked"] = move_to_numpy(std::move(results.C_stacked));
    out["H_stacked"] = move_to_numpy(std::move(results.H_stacked));

    return out;
}

py::dict merge_archetypes(py::object S_r, py::object C_stacked,
                          py::array_t<double> H_stacked, int thread_no = 0, bool verbose = true) {
    const auto S_r_held = held_dense_f(S_r, "S_r", /*transposed=*/true);  // cells x d -> d x cells
    const auto C_held = held_dense_f(C_stacked, "C_stacked");
    const arma::mat S_r_dxn = actionet::alias_const(S_r_held.view);
    const arma::mat C_mat = actionet::alias_const(C_held.view);
    arma::mat H_mat = numpy_to_arma_mat(H_stacked);  // normalized in place, so an owned copy

    actionet::ResMergeArch results = interruptible(make_policy(thread_no, verbose), [&](const actionet::ExecutionPolicy& pol) {
        return actionet::mergeArchetypes(S_r_dxn, C_mat, H_mat, pol);
    });

    py::dict out;
    // Return 0-indexed for Python
    out["selected_archetypes"] = arma_uvec_to_numpy<int>(results.selected_archetypes);

    out["C_merged"] = move_to_numpy(std::move(results.C_merged));
    out["H_merged"] = move_to_numpy(std::move(results.H_merged));

    out["assigned_archetypes"] = arma_uvec_to_numpy<int>(results.assigned_archetypes);

    return out;
}

// reduce_kernel =======================================================================================================

py::dict reduce_kernel_sparse(py::object S, int k = 50, int svd_alg = 0,
                               int max_it = 0, int seed = 0, bool verbose = true) {
    validate_python_svd_algorithm(svd_alg, "reduce_kernel_sparse");
    return kernel_reduction_with_svd_to_dict(with_sparse_operator(S, caches_transpose(svd_alg), [&](const actionet::MatrixOperator& op) {
        return actionet::reduceKernel_Operator(op, k, svd_alg, max_it, seed, verbose);
    }));
}

py::dict reduce_kernel_dense(py::object S, int k = 50, int svd_alg = 0,
                              int max_it = 0, int seed = 0, bool verbose = true) {
    validate_python_svd_algorithm(svd_alg, "reduce_kernel_dense");
    return kernel_reduction_with_svd_to_dict(with_dense_operator(S, [&](const actionet::MatrixOperator& op) {
        return actionet::reduceKernel_Operator(op, k, svd_alg, max_it, seed, verbose);
    }));
}

namespace {
    actionet::SVDResult svd_from_python(const py::array_t<double>& u, const py::object& d,
                                        const py::array_t<double>& v) {
        actionet::SVDResult svd;
        svd.U     = numpy_to_arma_mat(u);
        svd.V     = numpy_to_arma_mat(v);
        svd.sigma = parse_sigma(d);
        return svd;
    }
} // namespace

py::dict reduce_kernel_from_svd_sparse(py::object S, py::array_t<double> u, py::object d,
                                       py::array_t<double> v, bool verbose = true) {
    const actionet::SVDResult svd = svd_from_python(u, d, v);
    return kernel_reduction_to_dict(with_sparse_operator(S, false, [&](const actionet::MatrixOperator& op) {
        return actionet::reduceKernelFromSVD_Operator(op, svd, verbose);
    }));
}

py::dict reduce_kernel_from_svd_dense(py::object S, py::array_t<double> u, py::object d,
                                      py::array_t<double> v, bool verbose = true) {
    const actionet::SVDResult svd = svd_from_python(u, d, v);
    return kernel_reduction_to_dict(with_dense_operator(S, [&](const actionet::MatrixOperator& op) {
        return actionet::reduceKernelFromSVD_Operator(op, svd, verbose);
    }));
}

// simplex_regression ==================================================================================================

py::array_t<double> run_simplex_regression(py::object A, py::object B, bool computeXtX = false) {
    const auto A_held = held_dense_f(A, "A");
    const auto B_held = held_dense_f(B, "B");
    const arma::mat A_mat = actionet::alias_const(A_held.view);
    const arma::mat B_mat = actionet::alias_const(B_held.view);

    return move_to_numpy(interruptible(0, [&](const actionet::ExecutionPolicy& pol) {
        return actionet::runSimplexRegression(A_mat, B_mat, computeXtX, pol);
    }));
}

// spa =================================================================================================================

py::dict run_spa(py::object A, int k) {
    const auto held = held_dense_f(A, "A");
    const arma::mat A_mat = actionet::alias_const(held.view);

    actionet::ResSPA res;
    {
        py::gil_scoped_release release;
        res = actionet::runSPA(A_mat, k);
    }

    py::dict out;
    // Return 0-indexed for Python
    out["selected_cols"] = arma_uvec_to_numpy<int>(res.selected_cols);
    out["norms"] = move_to_numpy(std::move(res.column_norms));

    return out;
}

// =====================================================================================================================

void init_action(py::module_ &m) {
    // aa
    m.def("run_aa", &run_aa, "Run archetypal analysis",
          py::arg("A"), py::arg("W0"), py::arg("max_it") = 100, py::arg("tol") = 1e-6);

    // action_decomp
    m.def("decomp_action", &decomp_action, "Decompose ACTION (returns trace)",
          py::arg("S_r"), py::arg("k_min") = 2, py::arg("k_max") = 30,
          py::arg("max_it") = 100, py::arg("tol") = 1e-16, py::arg("thread_no") = 0,
          py::arg("verbose") = true);

    m.def("run_action", &run_action, "Run ACTION decomposition",
          py::arg("S_r"), py::arg("k_min") = 2, py::arg("k_max") = 30,
          py::arg("max_it") = 100, py::arg("tol") = 1e-16,
          py::arg("spec_th") = -3.0, py::arg("min_obs") = 3, py::arg("thread_no") = 0,
          py::arg("return_c_matrices") = true, py::arg("prenormalize") = false, py::arg("verbose") = true);

    // action_post
    m.def("collect_archetypes", &collect_archetypes, "Collect and filter archetypes",
          py::arg("C_stacked"), py::arg("H_stacked"), py::arg("spec_th") = -3.0, py::arg("min_obs") = 3,
          py::arg("thread_no") = 0, py::arg("verbose") = true);

    m.def("merge_archetypes", &merge_archetypes, "Merge redundant archetypes",
          py::arg("S_r"), py::arg("C_stacked"), py::arg("H_stacked"), py::arg("thread_no") = 0,
          py::arg("verbose") = true);

    // reduce_kernel
    m.def("reduce_kernel_sparse", &reduce_kernel_sparse, "Reduce kernel (sparse)",
          py::arg("S"), py::arg("k") = 50, py::arg("svd_alg") = 0,
          py::arg("max_it") = 0, py::arg("seed") = 0, py::arg("verbose") = true);

    m.def("reduce_kernel_dense", &reduce_kernel_dense, "Reduce kernel (dense)",
          py::arg("S"), py::arg("k") = 50, py::arg("svd_alg") = 0,
          py::arg("max_it") = 0, py::arg("seed") = 0, py::arg("verbose") = true);

    m.def("reduce_kernel_from_svd_sparse", &reduce_kernel_from_svd_sparse,
          "Reduce kernel from precomputed SVD (in-memory sparse)",
          py::arg("S"), py::arg("u"), py::arg("d"), py::arg("v"), py::arg("verbose") = true);

    m.def("reduce_kernel_from_svd_dense", &reduce_kernel_from_svd_dense,
          "Reduce kernel from precomputed SVD (in-memory dense)",
          py::arg("S"), py::arg("u"), py::arg("d"), py::arg("v"), py::arg("verbose") = true);

    // simplex_regression
    m.def("run_simplex_regression", &run_simplex_regression, "Simplex-constrained regression",
          py::arg("A"), py::arg("B"), py::arg("computeXtX") = false);

    // spa
    m.def("run_spa", &run_spa, "Run successive projections algorithm",
          py::arg("A"), py::arg("k"));
}
