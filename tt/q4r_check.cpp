// Q4_R 4x4 repack gemm/gemv: SIMD (NEON / AVX2 / AVX512-VNNI) kernels vs the _generic ones, plus single-thread timing.
// links against the ggml-cpu objects so the *_generic symbols are visible, e.g.:
//   c++ -std=c++17 -O3 -march=native tt/q4r_check.cpp <ggml-base + ggml-cpu objects> -o q4r_check -lpthread -lm -ldl
// compare NEON q4_R gemm/gemv against the generic implementation, plus a small timing run
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define QK_R 128
struct block_q4_R { uint8_t scale; uint8_t window[8]; uint8_t qs[64]; };
struct block_q4_R_4 { uint8_t scale[4]; uint8_t window[4][8]; uint8_t qs[4][64]; };
struct block_q8_R { int32_t bsum; uint16_t d; uint8_t pad[2]; int8_t qs[128]; };
struct block_q8_Rx4 { uint16_t d[4]; int32_t bsum[4]; uint8_t pad[8]; int8_t qs[4][128]; };
static_assert(sizeof(block_q4_R) == 73, "");
static_assert(sizeof(block_q8_Rx4) == 4 * 136, "");

extern "C" {
void quantize_row_q4_R_ref(const float * x, block_q4_R * y, int64_t k);
void quantize_row_q8_R(const float * x, void * vy, int64_t k);
void ggml_quantize_mat_q8_R_4x4(const float * x, void * vy, int64_t k);
typedef void (*kern_t)(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_q4_R_4x4_q8_R(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemm_q4_R_4x4_q8_R_generic(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_q4_R_4x4_q8_R(int, float *, size_t, const void *, const void *, int, int);
void ggml_gemv_q4_R_4x4_q8_R_generic(int, float *, size_t, const void *, const void *, int, int);
}

static std::vector<block_q4_R_4> make_weights(int n, int nc, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    const int nb = n / QK_R;
    std::vector<float> w((size_t) n * nc);
    for (auto & v : w) v = nd(rng) * 0.02f;
    // some outliers so wide windows get used
    for (size_t i = 0; i < w.size(); i += 97) w[i] *= 8.f;
    std::vector<block_q4_R> q((size_t) nb * nc);
    for (int r = 0; r < nc; r++) quantize_row_q4_R_ref(w.data() + (size_t) r * n, q.data() + (size_t) r * nb, n);
    std::vector<block_q4_R_4> t((size_t) nb * nc / 4);
    block_q4_R_4 * dst = t.data();
    for (int b = 0; b < nc; b += 4) {
        for (int x = 0; x < nb; x++) {
            for (int i = 0; i < 4; i++) {
                const block_q4_R & blk = q[(size_t) (b + i) * nb + x];
                dst->scale[i] = blk.scale;
                memcpy(dst->window[i], blk.window, 8);
                memcpy(dst->qs[i], blk.qs, 64);
            }
            dst++;
        }
    }
    return t;
}

static bool compare(const char * tag, const std::vector<float> & a, const std::vector<float> & b) {
    double maxd = 0, maxv = 0;
    size_t exact = 0;
    for (size_t i = 0; i < a.size(); i++) {
        maxd = std::max(maxd, (double) std::fabs(a[i] - b[i]));
        maxv = std::max(maxv, (double) std::fabs(b[i]));
        exact += a[i] == b[i];
    }
    const bool ok = maxd <= 1e-6 * maxv;
    printf("%-34s max|diff| %.3e  max|ref| %.3e  exact %zu/%zu  %s\n", tag, maxd, maxv, exact, a.size(), ok ? "OK" : "FAIL");
    return ok;
}

extern "C" void ggml_cpu_init(void);

int main() {
    ggml_cpu_init();
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    bool all_ok = true;

    struct cfg { int n, nc, nr; };
    const cfg cfgs[] = { {128, 4, 4}, {384, 12, 8}, {4096, 64, 16}, {4096, 520, 8}, {2048, 4100, 4} };
    for (const cfg & c : cfgs) {
        const int nb = c.n / QK_R;
        auto wt = make_weights(c.n, c.nc, rng);

        std::vector<float> act((size_t) c.nr * c.n);
        for (auto & v : act) v = nd(rng);
        std::vector<block_q8_Rx4> aq((size_t) nb * c.nr / 4);
        for (int g = 0; g < c.nr / 4; g++) ggml_quantize_mat_q8_R_4x4(act.data() + (size_t) g * 4 * c.n, aq.data() + (size_t) g * nb, c.n);

        std::vector<float> s0((size_t) c.nr * c.nc), s1((size_t) c.nr * c.nc);
        ggml_gemm_q4_R_4x4_q8_R_generic(c.n, s0.data(), c.nc, wt.data(), aq.data(), c.nr, c.nc);
        ggml_gemm_q4_R_4x4_q8_R(c.n, s1.data(), c.nc, wt.data(), aq.data(), c.nr, c.nc);
        char tag[64];
        snprintf(tag, sizeof(tag), "gemm n=%d nc=%d nr=%d", c.n, c.nc, c.nr);
        all_ok &= compare(tag, s1, s0);

        std::vector<block_q8_R> av(nb);
        quantize_row_q8_R(act.data(), av.data(), c.n);
        std::vector<float> v0(c.nc), v1(c.nc);
        ggml_gemv_q4_R_4x4_q8_R_generic(c.n, v0.data(), c.nc, wt.data(), av.data(), 1, c.nc);
        ggml_gemv_q4_R_4x4_q8_R(c.n, v1.data(), c.nc, wt.data(), av.data(), 1, c.nc);
        snprintf(tag, sizeof(tag), "gemv n=%d nc=%d", c.n, c.nc);
        all_ok &= compare(tag, v1, v0);
    }

    // single-thread timing
    {
        const int n = 4096, nc = 1024, nr = 64, nb = n / QK_R;
        auto wt = make_weights(n, nc, rng);
        std::vector<float> act((size_t) nr * n);
        for (auto & v : act) v = nd(rng);
        std::vector<block_q8_Rx4> aq((size_t) nb * nr / 4);
        for (int g = 0; g < nr / 4; g++) ggml_quantize_mat_q8_R_4x4(act.data() + (size_t) g * 4 * n, aq.data() + (size_t) g * nb, n);
        std::vector<float> s((size_t) nr * nc);
        std::vector<block_q8_R> av(nb);
        quantize_row_q8_R(act.data(), av.data(), n);

        auto bench = [&](const char * name, kern_t k, int rows, const void * a, int reps) {
            k(n, s.data(), nc, wt.data(), a, rows, nc);
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; r++) k(n, s.data(), nc, wt.data(), a, rows, nc);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
            printf("%-24s %9.3f ms  %8.2f GOPS\n", name, sec * 1e3, 2.0 * n * nc * rows / sec / 1e9);
        };
        printf("\nsingle thread, n=%d nc=%d\n", n, nc);
        bench("gemm generic nr=64", ggml_gemm_q4_R_4x4_q8_R_generic, nr, aq.data(), 2);
        bench("gemm simd    nr=64", ggml_gemm_q4_R_4x4_q8_R, nr, aq.data(), 50);
        bench("gemv generic", ggml_gemv_q4_R_4x4_q8_R_generic, 1, av.data(), 20);
        bench("gemv simd", ggml_gemv_q4_R_4x4_q8_R, 1, av.data(), 500);
    }

    printf("\n%s\n", all_ok ? "ALL OK" : "SOME FAILED");
    return all_ok ? 0 : 1;
}
