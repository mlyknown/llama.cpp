// mul_mat Q4_R: CPU_REPACK buffer vs plain CPU buffer, error vs an f32 reference and timing.
//   cmake -B build -DGGML_METAL=OFF && cmake --build build --target ggml
//   c++ -std=c++17 -O2 -Iggml/include tt/q4r_graph.cpp -Lbuild/bin -lggml -lggml-base -lggml-cpu -o q4r_graph
// end-to-end: mul_mat with Q4_R weights in the CPU repack buffer vs a plain CPU buffer, multi-threaded
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

static std::vector<uint8_t> quantize_mt(const std::vector<float> & w, int n, int nc) {
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q4_R, n) * nc);
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++) th.emplace_back([&, t] {
        const int r0 = nc * t / nt, r1 = nc * (t + 1) / nt;
        ggml_quantize_chunk(GGML_TYPE_Q4_R, w.data(), q.data(), (int64_t) r0 * n, r1 - r0, n, nullptr);
    });
    for (auto & x : th) x.join();
    return q;
}

static std::vector<float> run(ggml_backend_t be, ggml_backend_buffer_type_t wbuft, const std::vector<uint8_t> & q, const std::vector<float> & x,
                              int n, int nc, int nr, int reps, double * ms) {
    ggml_init_params ip = { 4 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_context * cx = ggml_init(ip);
    ggml_tensor * W = ggml_new_tensor_2d(cw, GGML_TYPE_Q4_R, n, nc);
    ggml_tensor * X = ggml_new_tensor_2d(cx, GGML_TYPE_F32, n, nr);
    ggml_tensor * Y = ggml_mul_mat(cx, W, X);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, wbuft);
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, be);

    ggml_backend_tensor_set(W, q.data(), 0, q.size());
    ggml_backend_tensor_set(X, x.data(), 0, x.size() * sizeof(float));

    ggml_cgraph * g = ggml_new_graph(cx);
    ggml_build_forward_expand(g, Y);
    ggml_backend_graph_compute(be, g);
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, g);
    *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;

    std::vector<float> y((size_t) nc * nr);
    ggml_backend_tensor_get(Y, y.data(), 0, y.size() * sizeof(float));
    ggml_backend_buffer_free(bw);
    ggml_backend_buffer_free(bx);
    ggml_free(cw);
    ggml_free(cx);
    return y;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, std::max(1u, std::thread::hardware_concurrency()));
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * p = get_extra(dev); p && *p; p++) {
        if (std::string(ggml_backend_buft_name(*p)) == "CPU_REPACK") repack = *p;
    }
    if (!repack) { printf("no CPU_REPACK buffer type\n"); return 1; }

    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    bool ok = true;
    struct cfg { int n, nc, nr; };
    for (cfg c : { cfg{4096, 1024, 1}, cfg{4096, 1024, 7}, cfg{4096, 1024, 512}, cfg{11008, 1024, 128}, cfg{4096, 2816, 512} }) {
        std::vector<float> w((size_t) c.n * c.nc), x((size_t) c.n * c.nr);
        for (auto & v : w) v = nd(rng) * 0.02f;
        for (auto & v : x) v = nd(rng);
        double ms_plain, ms_repack;
        const int reps = c.nr >= 128 ? 5 : 20;
        const auto q = quantize_mt(w, c.n, c.nc);
        auto y0 = run(be, ggml_backend_cpu_buffer_type(), q, x, c.n, c.nc, c.nr, reps, &ms_plain);
        auto y1 = run(be, repack, q, x, c.n, c.nc, c.nr, reps, &ms_repack);
        // f32 reference: dequantized weights x unquantized activations
        std::vector<float> wd((size_t) c.n * c.nc);
        ggml_get_type_traits(GGML_TYPE_Q4_R)->to_float(q.data(), wd.data(), (int64_t) c.n * c.nc);
        auto err = [&](const std::vector<float> & y) {
            double num = 0, den = 0;
            for (int r = 0; r < c.nr; r++) for (int o = 0; o < c.nc; o++) {
                double ref = 0;
                for (int k = 0; k < c.n; k++) ref += (double) wd[(size_t) o * c.n + k] * x[(size_t) r * c.n + k];
                const double d = y[(size_t) r * c.nc + o] - ref;
                num += d * d; den += ref * ref;
            }
            return std::sqrt(num / den);
        };
        const int nr_chk = std::min(c.nr, 16);
        const int nr_save = c.nr; c.nr = nr_chk;
        const double e0 = err(y0), e1 = err(y1);
        c.nr = nr_save;
        const bool good = e1 < 1.5 * e0 && e1 < 2e-2;
        ok &= good;
        printf("n=%5d nc=%5d nr=%4d  err vs f32: plain %.2e repack %.2e %s  plain %8.2f ms  repack %8.2f ms  (x%.2f)\n",
               c.n, c.nc, c.nr, e0, e1, good ? "OK" : "FAIL", ms_plain, ms_repack, ms_plain / ms_repack);
    }
    ggml_backend_free(be);
    printf("%s\n", ok ? "ALL OK" : "SOME FAILED");
    return ok ? 0 : 1;
}
