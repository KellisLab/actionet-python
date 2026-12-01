// Pybind11 interface for `action` module
// Organized by module header in the order imported.

#include "wp_utils.h"
#include "libactionet.hpp"

namespace py = pybind11;

// aa ==================================================================================================================

py::dict run_aa(py::array_t<double> A, py::array_t<double> W0, int max_it = 100, double tol = 1e-6) {
    arma::mat A_mat = numpy_to_arma_mat(A);
    arma::mat W0_mat = numpy_to_arma_mat(W0);

    arma::field<arma::mat> res;
    {
        py::gil_scoped_release release;
        res = actionet::runAA(A_mat, W0_mat, max_it, tol);
    }

    py::dict out;
    out["C"] = arma_mat_to_numpy(res(0));
    out["H"] = arma_mat_to_numpy(res(1));
    out["W"] = arma_mat_to_numpy(A_mat * res(0));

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
//     — documented in ``src/actionet/action/run_action.py`` docstring; chosen
//       to prioritize convergence speed / sensitivity in interactive workflows.
// The Python-facing calls always pass an explicit ``tolerance``, so the
// pybind default here is effectively used only by ``actionet._core`` power
// users who bypass the Python wrapper.  See also ``context/DECISIONS.md``.

py::dict decomp_action(py::array_t<double> S_r, int k_min = 2, int k_max = 30,
                       int max_it = 100, double tol = 1e-16, int thread_no = 0) {
    arma::mat S_r_mat = numpy_to_arma_mat(S_r);
    arma::mat S_r_internal = S_r_mat.t();  // cells x k -> k x cells for internal API

    actionet::ResACTION trace;
    {
        py::gil_scoped_release release;
        trace = actionet::decompACTION(S_r_internal, k_min, k_max, max_it, tol, thread_no);
    }

    py::dict res;
    py::list C_list;
    py::list H_list;

    // Extract per-k slices from the pre-stacked buffers over the clamped range
    // the core actually ran, not the requested one.
    // C_stacked is n_cells x T (columns); H_stacked is T x n_cells (rows).
    for (int k = trace.k_min; k <= trace.k_max; k++) {
        const size_t off = trace.col_offset[static_cast<size_t>(k)];
        arma::mat cur_C = trace.C_stacked.cols(off, off + k - 1);
        arma::mat cur_H = trace.H_stacked.rows(off, off + k - 1);
        C_list.append(arma_mat_to_numpy(cur_C));
        H_list.append(arma_mat_to_numpy(cur_H));
    }

    res["k_min"] = trace.k_min;
    res["k_max"] = trace.k_max;
    res["C"] = C_list;
    res["H"] = H_list;
    res["C_stacked"] = arma_mat_to_numpy(trace.C_stacked);
    res["H_stacked"] = arma_mat_to_numpy(trace.H_stacked);

    return res;
}

py::dict run_action(py::array_t<double> S_r, int k_min = 2, int k_max = 30,
                    int max_it = 100, double tol = 1e-16,
                    double spec_th = -3.0, int min_obs = 3, int thread_no = 0,
                    bool return_c_matrices = true) {
    arma::mat S_r_mat = numpy_to_arma_mat(S_r);

    arma::field<arma::mat> res;
    {
        py::gil_scoped_release release;
        res = actionet::runACTION(
            S_r_mat, k_min, k_max, max_it, tol, spec_th, min_obs, thread_no, return_c_matrices
        );
    }

    py::dict out;
    out["H_stacked"] = arma_mat_to_numpy_c(res(0));
    out["H_merged"] = arma_mat_to_numpy_c(res(2));
    if (return_c_matrices) {
        out["C_stacked"] = arma_mat_to_numpy_c(res(1));
        out["C_merged"] = arma_mat_to_numpy_c(res(3));
    }

    // Convert assigned_archetypes
    arma::mat assigned_mat = res(4);
    auto assigned_arr = py::array_t<int>(assigned_mat.n_elem);
    auto assigned_buf = assigned_arr.request();
    int* assigned_ptr = static_cast<int*>(assigned_buf.ptr);
    for (size_t i = 0; i < assigned_mat.n_elem; ++i) {
        assigned_ptr[i] = static_cast<int>(assigned_mat(i));
    }
    out["assigned_archetypes"] = assigned_arr;

    return out;
}

// action_post =========================================================================================================

py::dict collect_archetypes(py::array_t<double> C_stacked, py::array_t<double> H_stacked,
                            double spec_th = -3.0, int min_obs = 3) {
    arma::mat C_mat = numpy_to_arma_mat(C_stacked);
    arma::mat H_mat = numpy_to_arma_mat(H_stacked);

    actionet::ResCollectArch results;
    {
        py::gil_scoped_release release;
        results = actionet::collectArchetypes(C_mat, H_mat, spec_th, min_obs);
    }

    py::dict out;
    // Return 0-indexed for Python
    py::list selected_archs_list;
    for (size_t i = 0; i < results.selected_archs.n_elem; i++) {
        selected_archs_list.append(results.selected_archs(i));
    }
    out["selected_archs"] = selected_archs_list;
    out["C_stacked"] = arma_mat_to_numpy(results.C_stacked);
    out["H_stacked"] = arma_mat_to_numpy(results.H_stacked);

    return out;
}

py::dict merge_archetypes(py::array_t<double> S_r, py::array_t<double> C_stacked,
                          py::array_t<double> H_stacked, int thread_no = 0) {
    arma::mat S_r_mat = numpy_to_arma_mat(S_r);
    arma::mat S_r_internal = S_r_mat.t();  // cells x k -> k x cells for internal API
    arma::mat C_stacked_mat = numpy_to_arma_mat(C_stacked);
    arma::mat H_stacked_mat = numpy_to_arma_mat(H_stacked);

    actionet::ResMergeArch results;
    {
        py::gil_scoped_release release;
        results = actionet::mergeArchetypes(S_r_internal, C_stacked_mat, H_stacked_mat, thread_no);
    }

    py::dict out;
    // Return 0-indexed for Python
    out["selected_archetypes"] = arma_uvec_to_numpy<int>(results.selected_archetypes);

    out["C_merged"] = arma_mat_to_numpy(results.C_merged);
    out["H_merged"] = arma_mat_to_numpy(results.H_merged);

    out["assigned_archetypes"] = arma_uvec_to_numpy<int>(results.assigned_archetypes);

    return out;
}

// reduce_kernel =======================================================================================================

py::dict reduce_kernel_sparse(py::object S, int k = 50, int svd_alg = 0,
                               int max_it = 0, int seed = 0, bool verbose = true) {
    validate_python_svd_algorithm(svd_alg, "reduce_kernel_sparse");
    arma::sp_mat S_sp = scipy_to_arma_sparse(S);
    arma::field<arma::mat> res;
    {
        py::gil_scoped_release release;
        res = actionet::reduceKernel(S_sp, k, svd_alg, max_it, seed, verbose);
    }
    return kernel_field_to_dict(res);
}

py::dict reduce_kernel_dense(py::array_t<double> S, int k = 50, int svd_alg = 0,
                              int max_it = 0, int seed = 0, bool verbose = true) {
    validate_python_svd_algorithm(svd_alg, "reduce_kernel_dense");
    arma::mat S_mat = numpy_to_arma_mat(S);
    arma::field<arma::mat> res;
    {
        py::gil_scoped_release release;
        res = actionet::reduceKernel(S_mat, k, svd_alg, max_it, seed, verbose);
    }
    return kernel_field_to_dict(res);
}

py::dict reduce_kernel_from_svd_sparse(py::object S, py::array_t<double> u, py::object d,
                                       py::array_t<double> v, bool verbose = true) {
    arma::sp_mat S_sp = scipy_to_arma_sparse(S);

    actionet::SVDResult svd;
    svd.U     = numpy_to_arma_mat(u);
    svd.V     = numpy_to_arma_mat(v);
    svd.sigma = parse_sigma(d);

    actionet::KernelReductionResult res;
    {
        py::gil_scoped_release release;
        res = actionet::reduceKernelFromSVD_InMemory(S_sp, svd, verbose);
    }
    return kernel_result_to_dict(res);
}

py::dict reduce_kernel_from_svd_dense(py::array_t<double> S, py::array_t<double> u, py::object d,
                                      py::array_t<double> v, bool verbose = true) {
    arma::mat S_mat = numpy_to_arma_mat(S);

    actionet::SVDResult svd;
    svd.U     = numpy_to_arma_mat(u);
    svd.V     = numpy_to_arma_mat(v);
    svd.sigma = parse_sigma(d);

    actionet::KernelReductionResult res;
    {
        py::gil_scoped_release release;
        res = actionet::reduceKernelFromSVD_InMemory(S_mat, svd, verbose);
    }
    return kernel_result_to_dict(res);
}

// simplex_regression ==================================================================================================

py::array_t<double> run_simplex_regression(py::array_t<double> A, py::array_t<double> B, bool computeXtX = false) {
    arma::mat A_mat = numpy_to_arma_mat(A);
    arma::mat B_mat = numpy_to_arma_mat(B);

    arma::mat X;
    {
        py::gil_scoped_release release;
        X = actionet::runSimplexRegression(A_mat, B_mat, computeXtX);
    }

    return arma_mat_to_numpy(X);
}

// spa =================================================================================================================

py::dict run_spa(py::array_t<double> A, int k) {
    arma::mat A_mat = numpy_to_arma_mat(A);

    actionet::ResSPA res;
    {
        py::gil_scoped_release release;
        res = actionet::runSPA(A_mat, k);
    }

    py::dict out;
    // Return 0-indexed for Python
    out["selected_cols"] = arma_uvec_to_numpy<int>(res.selected_cols);
    out["norms"] = arma_vec_to_numpy(res.column_norms);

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
          py::arg("max_it") = 100, py::arg("tol") = 1e-16, py::arg("thread_no") = 0);

    m.def("run_action", &run_action, "Run ACTION decomposition",
          py::arg("S_r"), py::arg("k_min") = 2, py::arg("k_max") = 30,
          py::arg("max_it") = 100, py::arg("tol") = 1e-16,
          py::arg("spec_th") = -3.0, py::arg("min_obs") = 3, py::arg("thread_no") = 0,
          py::arg("return_c_matrices") = true);

    // action_post
    m.def("collect_archetypes", &collect_archetypes, "Collect and filter archetypes",
          py::arg("C_stacked"), py::arg("H_stacked"), py::arg("spec_th") = -3.0, py::arg("min_obs") = 3);

    m.def("merge_archetypes", &merge_archetypes, "Merge redundant archetypes",
          py::arg("S_r"), py::arg("C_stacked"), py::arg("H_stacked"), py::arg("thread_no") = 0);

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
