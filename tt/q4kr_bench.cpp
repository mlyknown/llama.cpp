// CPU mul_mat Q4_K (8x8 repack) vs Q4_R (4x4 repack): time, GOPS and error vs f32. args: [threads] [n,nc,nr ...]
//   cmake -B build -DGGML_METAL=OFF && cmake --build build --target ggml
//   c++ -std=c++17 -O2 -Iggml/include tt/q4kr_bench.cpp -Lbuild/bin -lggml -lggml-base -lggml-cpu -o q4kr_bench
// mul_mat Q4_K vs Q4_R, both with weights in the CPU_REPACK buffer, same shapes and activations
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

static std::vector<uint8_t> quantize_mt(ggml_type t, const std::vector<float> & w, int n, int nc) {
    std::vector<uint8_t> q(ggml_row_size(t, n) * nc);
    ggml_quantize_init(t);
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back([&, i] {
        const int r0 = nc * i / nt, r1 = nc * (i + 1) / nt;
        ggml_quantize_chunk(t, w.data(), q.data(), (int64_t) r0 * n, r1 - r0, n, nullptr);
    });
    for (auto & x : th) x.join();
    return q;
}

// returns the best-of-reps time in ms and the output
static double run(ggml_backend_t be, ggml_backend_buffer_type_t wbuft, ggml_type t, const std::vector<uint8_t> & q,
                  const std::vector<float> & x, int n, int nc, int nr, int reps, std::vector<float> & y) {
    ggml_init_params ip = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_context * cx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(cw, t, n, nc);
    ggml_tensor * X = ggml_new_tensor_2d(cx, GGML_TYPE_F32, n, nr);
    ggml_tensor * Y = ggml_mul_mat(cx, W, X);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, wbuft);
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, be);
    ggml_backend_tensor_set(W, q.data(), 0, q.size());
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));

    ggml_cgraph * g = ggml_new_graph(cx);
    ggml_build_forward_expand(g, Y);
    ggml_backend_graph_compute(be, g);
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, g);
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    y.resize((size_t) nc * nr);
    ggml_backend_tensor_get(Y, y.data(), 0, y.size() * sizeof(float));
    ggml_backend_buffer_free(bw);
    ggml_backend_buffer_free(bx);
    ggml_free(cw);
    ggml_free(cx);
    return best;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int nthreads = argc > 1 ? atoi(argv[1]) : 1;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, nthreads);
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * p = get_extra(dev); p && *p; p++) {
        if (std::string(ggml_backend_buft_name(*p)) == "CPU_REPACK") repack = *p;
    }
    if (!repack) { printf("no CPU_REPACK buffer type\n"); return 1; }

    printf("threads=%d  (time = best of reps, err = rel. RMS vs f32 weights x f32 activations, first 16 rows)\n", nthreads);
    printf("%-18s | %10s %8s %9s | %10s %8s %9s | %s\n", "shape n,nc,nr", "Q4_K ms", "GOPS", "err", "Q4_R ms", "GOPS", "err", "R/K speed");

    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct cfg { int n, nc, nr; };
    std::vector<cfg> cfgs = { cfg{4096, 1024, 1}, cfg{4096, 1024, 7}, cfg{4096, 1024, 64}, cfg{4096, 1024, 512}, cfg{11008, 1024, 128}, cfg{4096, 2816, 512} };
    if (argc > 2) { // optional shapes "n,nc,nr" ...
        cfgs.clear();
        for (int i = 2; i < argc; i++) { cfg c; if (sscanf(argv[i], "%d,%d,%d", &c.n, &c.nc, &c.nr) == 3) cfgs.push_back(c); }
    }
    for (cfg c : cfgs) {
        std::vector<float> w((size_t) c.n * c.nc), x((size_t) c.n * c.nr);
        for (auto & v : w) v = nd(rng) * 0.02f;
        for (size_t i = 0; i < w.size(); i += 97) w[i] *= 8.f; // a few outliers
        for (auto & v : x) v = nd(rng);

        const int nchk = std::min(c.nr, 16);
        std::vector<double> ref((size_t) nchk * c.nc);
        for (int r = 0; r < nchk; r++) for (int o = 0; o < c.nc; o++) {
            double s = 0;
            for (int k = 0; k < c.n; k++) s += (double) w[(size_t) o * c.n + k] * x[(size_t) r * c.n + k];
            ref[(size_t) r * c.nc + o] = s;
        }
        auto err = [&](const std::vector<float> & y) {
            double num = 0, den = 0;
            for (size_t i = 0; i < ref.size(); i++) { const double d = y[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; }
            return std::sqrt(num / den);
        };

        const int reps = c.nr >= 128 ? 5 : 30;
        const double ops = 2.0 * c.n * c.nc * c.nr;
        std::vector<float> yk, yr;
        const auto qk = quantize_mt(GGML_TYPE_Q4_K, w, c.n, c.nc);
        const double tk = run(be, repack, GGML_TYPE_Q4_K, qk, x, c.n, c.nc, c.nr, reps, yk);
        const auto qr = quantize_mt(GGML_TYPE_Q4_R, w, c.n, c.nc);
        const double tr = run(be, repack, GGML_TYPE_Q4_R, qr, x, c.n, c.nc, c.nr, reps, yr);

        char shape[32];
        snprintf(shape, sizeof(shape), "%d,%d,%d", c.n, c.nc, c.nr);
        printf("%-18s | %10.3f %8.1f %9.2e | %10.3f %8.1f %9.2e | x%.2f\n", shape,
               tk, ops / tk / 1e6, err(yk), tr, ops / tr / 1e6, err(yr), tk / tr);
    }
    ggml_backend_free(be);
    return 0;
}
