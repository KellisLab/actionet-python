// Pybind11 interface for `_core._debug`: test hooks for the binding seams.
// Always built; not part of the public API.

#include "wp_utils.h"

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {

// parallel safety =====================================================================================================

void throw_in_parallel(int n_threads, std::ptrdiff_t n, std::ptrdiff_t throw_at) {
    const actionet::ExecutionPolicy policy = actionet::policy_from_thread_no(n_threads);
    py::gil_scoped_release release;
    actionet::parallel_for_safe(0, n, policy, actionet::Schedule::Static(), [throw_at](std::ptrdiff_t i) {
        if (i == throw_at) {
            throw std::runtime_error("throw_in_parallel: body threw at i = " + std::to_string(i));
        }
    });
}

// Cancellation without a pending Python error, so the exception translator maps it.
void cancel_in_parallel(int n_threads) {
    actionet::CancellationToken token;
    token.request();
    actionet::ExecutionPolicy policy = actionet::policy_from_thread_no(n_threads);
    policy.cancel = &token;
    py::gil_scoped_release release;
    actionet::parallel_for_safe(0, 1000, policy, actionet::Schedule::Static(), [](std::ptrdiff_t) {});
}

double spin_parallel(double seconds, int n_threads) {
    if (!(seconds >= 0.0)) {
        throw std::invalid_argument("spin_parallel: seconds must be non-negative");
    }
    const actionet::ExecutionPolicy policy = actionet::policy_from_thread_no(n_threads);
    return interruptible([&] {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        // About 1 ms per iteration, so the loop takes `seconds` on any thread count.
        const auto n = static_cast<std::ptrdiff_t>(std::ceil(seconds * 1000.0 * policy.resolved_threads()));
        actionet::parallel_for_safe(0, n, policy, actionet::Schedule::Dynamic(1), [](std::ptrdiff_t) {
            const auto until = Clock::now() + std::chrono::milliseconds(1);
            while (Clock::now() < until) {
            }
            actionet::cancellation_point();
        });
        return std::chrono::duration<double>(Clock::now() - t0).count();
    });
}

} // namespace

// =====================================================================================================================

void init_debug(py::module_ &m) {
    py::module_ d = m.def_submodule("_debug", "Test hooks for the C++ seams (not public API)");

    // parallel safety
    d.def("throw_in_parallel", &throw_in_parallel,
          "Run parallel_for_safe with a body that throws std::runtime_error at i == throw_at",
          py::arg("n_threads") = 8, py::arg("n") = 10000, py::arg("throw_at") = 37);

    d.def("cancel_in_parallel", &cancel_in_parallel,
          "Run parallel_for_safe with an already-cancelled token and no pending Python error",
          py::arg("n_threads") = 4);

    d.def("spin_parallel", &spin_parallel,
          "Spin about 1 ms per iteration for `seconds` under interruptible(); returns the elapsed seconds",
          py::arg("seconds") = 10.0, py::arg("n_threads") = 4);
}
