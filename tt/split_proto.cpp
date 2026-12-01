// prototype: n=1 mat-vec with weight rows split between the Metal GPU and the CPU (CPU_REPACK). args: [cpu threads] [mat-vecs per sync]
//   cmake -B build-metal -DGGML_METAL=ON && cmake --build build-metal --target ggml
//   c++ -std=c++17 -O2 -Iggml/include tt/split_proto.cpp -Lbuild-metal/bin -lggml -lggml-base -lggml-cpu -lggml-metal -o split_proto
// M5 (2026-12): ~1.2-1.25x at a 40-50% CPU share with 7 mat-vecs per sync; with a sync per mat-vec (~150 us) it loses
// prototype: mat-vec (n=1) with the weight rows split between the Metal GPU and the CPU.
// GPU rows are submitted async, the CPU rows run on the calling thread's CPU backend, then the GPU is awaited.
// K independent mat-vecs share one sync, to model per-op vs per-layer synchronization.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct part {
    ggml_context * ctx = nullptr;
    ggml_context * ctx_w = nullptr;
    ggml_backend_buffer_t bw = nullptr, bx = nullptr;
    ggml_cgraph * g = nullptr;
    ggml_tensor * x = nullptr;
    std::vector<ggml_tensor *> y;
};

// K mat-vecs of rows [r0, r0 + nr) of the quantized matrix, weights in wbuft, x/y in the backend's buffer
static part make_part(ggml_backend_t be, ggml_backend_buffer_type_t wbuft, ggml_type t, const std::vector<uint8_t> & q,
                      int n, int r0, int nr, int K) {
    part p;
    if (nr == 0) return p;
    ggml_init_params ip = { (size_t) (2*K + 8) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    p.ctx_w = cw;
    p.ctx = ggml_init(ip);
    std::vector<ggml_tensor *> W(K);
    for (int i = 0; i < K; i++) W[i] = ggml_new_tensor_2d(cw, t, n, nr);
    p.x = ggml_new_tensor_2d(p.ctx, GGML_TYPE_F32, n, 1);
    p.g = ggml_new_graph(p.ctx);
    for (int i = 0; i < K; i++) {
        p.y.push_back(ggml_mul_mat(p.ctx, W[i], p.x));
        ggml_build_forward_expand(p.g, p.y.back());
    }
    p.bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, wbuft);
    p.bx = ggml_backend_alloc_ctx_tensors(p.ctx, be);
    const size_t rs = ggml_row_size(t, n);
    for (int i = 0; i < K; i++) ggml_backend_tensor_set(W[i], q.data() + (size_t) r0 * rs, 0, (size_t) nr * rs);
    return p;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int nthreads = argc > 1 ? atoi(argv[1]) : 10;
    const int K        = argc > 2 ? atoi(argv[2]) : 7;
    const int reps     = 30;

    ggml_backend_t gpu = ggml_backend_metal_init();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, nthreads);
    ggml_backend_dev_t cdev = ggml_backend_get_device(cpu);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cdev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (ggml_backend_buffer_type_t * b = get_extra(cdev); b && *b; b++) {
        if (std::string(ggml_backend_buft_name(*b)) == "CPU_REPACK") repack = *b;
    }

    printf("cpu threads=%d, %d mat-vecs per sync, us per mat-vec (best of %d), split = fraction of rows on the CPU\n", nthreads, K, reps);

    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.f, 1.f);
    struct shape { int m, k; };
    for (ggml_type t : {GGML_TYPE_Q4_K, GGML_TYPE_Q4_R}) {
        for (shape sh : {shape{4096, 14336}, shape{14336, 4096}}) {
            std::vector<float> w((size_t) sh.m * sh.k), x(sh.k);
            for (auto & v : w) v = nd(rng) * 0.02f;
            for (auto & v : x) v = nd(rng);
            const auto q = quantize_mt(t, w, sh.k, sh.m);
            const double mbytes = (double) q.size();

            // reference: all rows on the GPU
            std::vector<float> yref;
            printf("%s m=%d k=%d (%.1f MB per matrix)\n", ggml_type_name(t), sh.m, sh.k, mbytes / 1e6);
            for (double frac : {0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0}) {
                const int align = 64;
                int mc = (int) std::lround(sh.m * frac / align) * align;
                mc = std::min(mc, sh.m);
                const int mg = sh.m - mc;
                part pg = make_part(gpu, ggml_backend_get_default_buffer_type(gpu), t, q, sh.k, 0, mg, K);
                part pc = make_part(cpu, repack, t, q, sh.k, mg, mc, K);
                if (pg.x) ggml_backend_tensor_set(pg.x, x.data(), 0, x.size() * sizeof(float));
                if (pc.x) ggml_backend_tensor_set(pc.x, x.data(), 0, x.size() * sizeof(float));

                auto step = [&] {
                    if (pg.g) ggml_backend_graph_compute_async(gpu, pg.g);
                    if (pc.g) ggml_backend_graph_compute(cpu, pc.g);
                    if (pg.g) ggml_backend_synchronize(gpu);
                };
                for (int r = 0; r < 3; r++) step();
                double best = 1e30;
                for (int r = 0; r < reps; r++) {
                    auto t0 = std::chrono::steady_clock::now();
                    step();
                    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
                // gather y of the first mat-vec and compare to the all-GPU result
                std::vector<float> y(sh.m);
                if (mg) ggml_backend_tensor_get(pg.y[0], y.data(), 0, (size_t) mg * sizeof(float));
                if (mc) ggml_backend_tensor_get(pc.y[0], y.data() + mg, 0, (size_t) mc * sizeof(float));
                double rel = 0;
                if (frac == 0.0) {
                    yref = y;
                } else {
                    double num = 0, den = 0;
                    for (int i = 0; i < sh.m; i++) { num += (y[i] - yref[i]) * (y[i] - yref[i]); den += yref[i] * yref[i]; }
                    rel = std::sqrt(num / den);
                }
                const double us = best / K;
                printf("  split %.2f (cpu rows %5d): %7.1f us  %6.1f GB/s  rel diff vs gpu-only %.1e\n", frac, mc, us, mbytes / us / 1e3, rel);

                for (part * p : {&pg, &pc}) {
                    if (!p->ctx) continue;
                    ggml_backend_buffer_free(p->bw);
                    ggml_backend_buffer_free(p->bx);
                    ggml_free(p->ctx);
                    ggml_free(p->ctx_w);
                }
            }
        }
    }
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return 0;
}
