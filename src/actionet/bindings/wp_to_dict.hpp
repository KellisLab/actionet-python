// Named converters from libactionet results to the dicts the bindings return.
// Key names, dtypes, shapes and memory layouts are part of the Python API.
// Each converter takes its result as an rvalue: F-order matrices and 1-D
// vectors are moved into numpy (no copy); C-order matrices are still written
// transposed into new arrays.

#ifndef WP_TO_DICT_HPP
#define WP_TO_DICT_HPP

#include "wp_utils.h"
#include "action/action_decomp.hpp"
#include "action/reduce_kernel.hpp"
#include "decomposition/svd_main.hpp"

#include <cstddef>
#include <utility>

/// Plan-02 reduction field {S_r, sigma, U, A, B} -> {"S_r", "sigma", "U", "A", "B"}:
/// S_r, U, A, B C-order, sigma 1-D.
inline py::dict reduction_field_to_dict(arma::field<arma::mat>&& reduction) {
    py::dict out;
    out["S_r"]   = arma_mat_to_numpy_c(reduction(0));
    out["sigma"] = move_to_numpy_1d(std::move(reduction(1)));
    out["U"]     = arma_mat_to_numpy_c(reduction(2));
    out["A"]     = arma_mat_to_numpy_c(reduction(3));
    out["B"]     = arma_mat_to_numpy_c(reduction(4));
    return out;
}

/// KernelReductionResult -> the keys and layouts of reduction_field_to_dict.
inline py::dict kernel_reduction_to_dict(actionet::KernelReductionResult&& res) {
    py::dict out;
    out["S_r"]   = arma_mat_to_numpy_c(res.S_r);
    out["sigma"] = move_to_numpy(std::move(res.sigma));
    out["U"]     = arma_mat_to_numpy_c(res.U);
    out["A"]     = arma_mat_to_numpy_c(res.A);
    out["B"]     = arma_mat_to_numpy_c(res.B);
    return out;
}

/// SVDDiagnostics -> "svd_converged" (bool), "svd_n_restarts", "svd_n_matvec" (int) in @p out.
inline void add_svd_diagnostics(py::dict& out, const actionet::SVDDiagnostics& diag) {
    out["svd_converged"]  = diag.converged;
    out["svd_n_restarts"] = diag.n_restarts;
    out["svd_n_matvec"]   = diag.n_matvec;
}

/// SVDResult -> {"u", "d", "v"} plus the add_svd_diagnostics keys: u, v C-order, d 1-D.
inline py::dict svd_to_dict(actionet::SVDResult&& res) {
    py::dict out;
    out["u"] = arma_mat_to_numpy_c(res.U);
    out["d"] = move_to_numpy(std::move(res.sigma));
    out["v"] = arma_mat_to_numpy_c(res.V);
    add_svd_diagnostics(out, res.diagnostics);
    return out;
}

/// KernelReductionResult computed by an in-house SVD -> kernel_reduction_to_dict plus the
/// add_svd_diagnostics keys.
inline py::dict kernel_reduction_with_svd_to_dict(actionet::KernelReductionResult&& res) {
    const actionet::SVDDiagnostics diag = res.svd_diagnostics;
    py::dict out = kernel_reduction_to_dict(std::move(res));
    add_svd_diagnostics(out, diag);
    return out;
}

/// PerturbedSVDResult -> {"u", "d", "v", "A", "B"}: d 1-D, the rest C-order.
inline py::dict perturbed_svd_to_dict(actionet::PerturbedSVDResult&& res) {
    py::dict out;
    out["u"] = arma_mat_to_numpy_c(res.U);
    out["d"] = move_to_numpy(std::move(res.sigma));
    out["v"] = arma_mat_to_numpy_c(res.V);
    out["A"] = arma_mat_to_numpy_c(res.A);
    out["B"] = arma_mat_to_numpy_c(res.B);
    return out;
}

/// ResACTION -> {"k_min", "k_max", "C", "H", "C_stacked", "H_stacked"}, over the
/// clamped k range the core ran: "C" lists the n_cells x k slices of C_stacked
/// and "H" the k x n_cells slices of H_stacked.  All matrices F-order.
inline py::dict action_trace_to_dict(actionet::ResACTION&& trace) {
    py::list C_list;
    py::list H_list;
    for (int k = trace.k_min; k <= trace.k_max; k++) {
        const std::size_t off = trace.col_offset[static_cast<std::size_t>(k)];
        C_list.append(move_to_numpy(arma::mat(trace.C_stacked.cols(off, off + k - 1))));
        H_list.append(move_to_numpy(arma::mat(trace.H_stacked.rows(off, off + k - 1))));
    }

    py::dict res;
    res["k_min"] = trace.k_min;
    res["k_max"] = trace.k_max;
    res["C"] = C_list;
    res["H"] = H_list;
    res["C_stacked"] = move_to_numpy(std::move(trace.C_stacked));
    res["H_stacked"] = move_to_numpy(std::move(trace.H_stacked));
    return res;
}

/// computeFeatureSpecificity against archetypes ->
/// {"archetypes", "upper_significance", "lower_significance"}, F-order.
inline py::dict archetype_specificity_to_dict(arma::field<arma::mat>&& res) {
    py::dict out;
    out["archetypes"]         = move_to_numpy(std::move(res(0)));
    out["upper_significance"] = move_to_numpy(std::move(res(1)));
    out["lower_significance"] = move_to_numpy(std::move(res(2)));
    return out;
}

/// computeFeatureSpecificity against labels ->
/// {"average_profile", "upper_significance", "lower_significance"}, F-order.
inline py::dict label_specificity_to_dict(arma::field<arma::mat>&& res) {
    py::dict out;
    out["average_profile"]    = move_to_numpy(std::move(res(0)));
    out["upper_significance"] = move_to_numpy(std::move(res(1)));
    out["lower_significance"] = move_to_numpy(std::move(res(2)));
    return out;
}

/// computeGrouped{Sums,Means,Vars} with a dense result -> F-order array.
inline py::array_t<double> grouped_stat_to_numpy(arma::mat&& pb) {
    return move_to_numpy(std::move(pb));
}

/// computeGrouped{Sums,Means,Vars} with a sparse result -> scipy CSC, int32
/// indices when they fit (a copy: Armadillo's indices are uword).
inline py::object grouped_stat_to_scipy(const arma::sp_mat& pb) {
    return arma_sparse_to_scipy(pb);
}

#endif // WP_TO_DICT_HPP
