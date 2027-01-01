// Step-size observation of the PL engine (spec §16.3, "Step-size observation").
//
// Replays layoutUmap's epoch loop (src/libactionet/src/visualization/umap_layout.cpp, layoutUmap) with
// the engine's own stages (prepare_edges, batch_gradient, adam_pass / sgd_pass, inplace_epoch), and
// records per epoch the maximum and the 99th percentile of |y_after - y_before| per coordinate,
// divided by the per-axis standard deviation of the layout before the step. It then runs layoutUmap
// itself on the same inputs and checks that the replay gives the same bytes.
//
// Input directory (written by tests/benchmark_layout_quality.py --step-size-inputs): meta.txt ("n d nnz"),
// indptr.i32, indices.i32, data.f32 (CSR graph) and init.f64 (n x d, row-major).
// Usage: step_size_observer <input dir> <adam|sgd|inplace> <n_epochs> <seed> <threads> <alpha or -1> <out.json>

#include "visualization/umap_layout.hpp"
#include "visualization/_umap_engine.hpp"
#include "visualization/_umap_rng.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace actionet;
using namespace actionet::umap_internal;

template <class T>
static std::vector<T> read_raw(const std::string& path, std::size_t count) {
    std::vector<T> v(count);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) throw std::runtime_error("short read " + path);
    return v;
}

struct EpochStats {
    double max_rel;
    double p99_rel;
    double max_abs;
    double sd[3];
};

static EpochStats step_stats(const std::vector<float>& before, const std::vector<float>& after, std::int64_t n, int d) {
    EpochStats s{};
    std::vector<double> rel(static_cast<std::size_t>(n) * d);
    for (int c = 0; c < d; ++c) {
        double mean = 0.0, m2 = 0.0;
        for (std::int64_t i = 0; i < n; ++i) mean += before[i * d + c];
        mean /= static_cast<double>(n);
        for (std::int64_t i = 0; i < n; ++i) {
            const double x = before[i * d + c] - mean;
            m2 += x * x;
        }
        const double sd = std::sqrt(m2 / static_cast<double>(n - 1));
        if (c < 3) s.sd[c] = sd;
        for (std::int64_t i = 0; i < n; ++i) {
            const double a = std::fabs(static_cast<double>(after[i * d + c]) - static_cast<double>(before[i * d + c]));
            s.max_abs = std::max(s.max_abs, a);
            rel[i * d + c] = a / sd;
        }
    }
    const std::size_t k = static_cast<std::size_t>(std::floor(0.99 * static_cast<double>(rel.size() - 1)));
    std::nth_element(rel.begin(), rel.begin() + static_cast<std::ptrdiff_t>(k), rel.end());
    s.p99_rel = rel[k];
    s.max_rel = *std::max_element(rel.begin(), rel.end());
    return s;
}

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "usage: %s <dir> <adam|sgd|inplace> <n_epochs> <seed> <threads> <alpha> <out.json>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1], mode = argv[2];
    const int n_epochs = std::atoi(argv[3]);
    const std::uint64_t seed = std::strtoull(argv[4], nullptr, 10);
    const int threads = std::atoi(argv[5]);
    const double alpha = std::atof(argv[6]);
    const std::string out_path = argv[7];

    std::int64_t n = 0, nnz = 0;
    int d = 0;
    {
        std::ifstream m(dir + "/meta.txt");
        m >> n >> d >> nnz;
    }
    auto indptr = read_raw<std::int32_t>(dir + "/indptr.i32", static_cast<std::size_t>(n + 1));
    auto indices = read_raw<std::int32_t>(dir + "/indices.i32", static_cast<std::size_t>(nnz));
    auto data = read_raw<float>(dir + "/data.f32", static_cast<std::size_t>(nnz));
    auto init = read_raw<double>(dir + "/init.f64", static_cast<std::size_t>(n) * d);
    const SparseView G = sparse_view(SparseFormat::CSR, n, n, nnz, indptr.data(), indices.data(), data.data(), true);

    UmapLayoutParams params;  // the layout_network defaults of the pipeline's layout (method umap, min_dist = spread = 1)
    params.n_components = d;
    params.spread = 1.0;
    params.min_dist = 1.0;
    params.n_epochs = n_epochs;
    params.learning_rate = 1.0;
    params.repulsion_strength = 1.0;
    params.negative_sample_rate = 3.0;
    params.approx_pow = true;
    params.batch = mode != "inplace";
    params.optimizer = mode == "sgd" ? UmapOptimizer::Sgd : UmapOptimizer::Adam;
    params.alpha = alpha;
    params.beta1 = 0.5;
    params.beta2 = 0.9;
    params.eps = 1e-7;
    params.seed = seed;
    params.verbose = false;
    ExecutionPolicy pol;
    pol.n_threads = threads;
    pol.verbose = false;

    // The replay of layoutUmap's loop, with a copy of Y before every step.
    const UmapLayoutResolved R = resolveUmapLayout(params, n);
    PreparedEdges E = prepare_edges(G, R.n_epochs, params.negative_sample_rate, pol);
    const auto count = static_cast<std::int64_t>(n) * d;
    std::vector<float> Y(static_cast<std::size_t>(count));
    for (std::int64_t x = 0; x < count; ++x) Y[x] = static_cast<float>(init[x]);
    EpochContext ctx;
    ctx.rate = static_cast<float>(params.negative_sample_rate);
    ctx.key = stream_key(params.seed);
    ctx.terms = make_term_constants(params.method, R.a, R.b, params.repulsion_strength, params.approx_pow);
    const bool adam = params.batch && params.optimizer == UmapOptimizer::Adam;
    const auto eta = static_cast<float>(params.batch_attraction_scale);
    std::vector<float> grad, m1, m2, before;
    if (params.batch) grad.assign(static_cast<std::size_t>(count), 0.0f);
    if (adam) {
        m1.assign(static_cast<std::size_t>(count), 0.0f);
        m2.assign(static_cast<std::size_t>(count), 0.0f);
    }
    AdamSchedule moments(params.beta1, params.beta2, params.eps);
    const int N = R.n_epochs;
    std::vector<EpochStats> stats;
    for (int e = 0; e < N; ++e) {
        before = Y;
        ctx.epoch = static_cast<std::uint64_t>(e);
        ctx.time = static_cast<float>(e + 1);
        const auto alpha_e = static_cast<float>(R.alpha * (1.0 - static_cast<double>(e) / N));
        if (params.batch) {
            batch_gradient(E, Y.data(), d, ctx, eta, grad.data(), pol);
            if (adam) {
                adam_pass(Y.data(), grad.data(), m1.data(), m2.data(), count, alpha_e, moments.next(), pol);
            } else {
                sgd_pass(Y.data(), grad.data(), count, alpha_e, pol);
            }
        } else {
            inplace_epoch(E, Y.data(), d, ctx, alpha_e, pol);
        }
        stats.push_back(step_stats(before, Y, n, d));
    }
    bool finite = true;
    for (float v : Y) finite = finite && std::isfinite(v);

    // layoutUmap itself, for the byte comparison (meaningful for the deterministic modes).
    std::vector<double> out(static_cast<std::size_t>(count), 0.0);
    bool engine_ok = true;
    std::string engine_error;
    try {
        layoutUmap(G, dense_view_c(init.data(), n, d), dense_view_c(out.data(), n, d), params, pol);
    } catch (const std::exception& ex) {
        engine_ok = false;
        engine_error = ex.what();
    }
    std::int64_t mismatches = 0;
    for (std::int64_t x = 0; x < count; ++x) {
        if (!(static_cast<double>(Y[x]) == out[x])) ++mismatches;
    }

    std::FILE* f = std::fopen(out_path.c_str(), "w");
    std::fprintf(f, "{\n  \"mode\": \"%s\", \"n\": %lld, \"d\": %d, \"n_epochs\": %d, \"seed\": %llu, \"threads\": %d,\n",
                 mode.c_str(), static_cast<long long>(n), d, N, static_cast<unsigned long long>(seed), threads);
    std::fprintf(f, "  \"alpha0\": %.9g, \"a\": %.9g, \"b\": %.9g, \"kept_edges\": %llu, \"replay_finite\": %s,\n", R.alpha, R.a,
                 R.b, static_cast<unsigned long long>(E.m), finite ? "true" : "false");
    std::fprintf(f, "  \"engine_ok\": %s, \"engine_error\": \"%s\", \"replay_vs_engine_mismatches\": %lld,\n",
                 engine_ok ? "true" : "false", engine_error.c_str(), static_cast<long long>(mismatches));
    std::fprintf(f, "  \"epochs\": [\n");
    for (int e = 0; e < N; ++e) {
        const EpochStats& s = stats[static_cast<std::size_t>(e)];
        std::fprintf(f, "    {\"epoch\": %d, \"max_rel\": %.6g, \"p99_rel\": %.6g, \"max_abs\": %.6g, \"sd\": [%.6g, %.6g%s]}%s\n", e,
                     s.max_rel, s.p99_rel, s.max_abs, s.sd[0], s.sd[1],
                     d > 2 ? (", " + std::to_string(s.sd[2])).c_str() : "", e + 1 < N ? "," : "");
    }
    std::fprintf(f, "  ]\n}\n");
    std::fclose(f);
    std::printf("%s: %d epochs, replay vs engine mismatches %lld, finite %d\n", mode.c_str(), N,
                static_cast<long long>(mismatches), finite ? 1 : 0);
    return 0;
}
