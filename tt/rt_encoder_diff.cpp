// RT encoder differential test: run the production q_R quantize + dequant
// roundtrip on the same tensor sample as rt_scale_probe.cpp and compare the
// relSSE against the ablation predictions (rt_scale_ablation.md, config C4W:
// learned table + widened below-grid). Also cross-checks the NEON
// ggml_vec_dot_qX_R_q8_0 kernels (dlopen from libggml-cpu) against a scalar
// reference of the same blocks, so a stale window LUT shows up as a large
// relative error.
//
// Note: production Q5/Q6 round the scale with ceil (P >= 5), the probe used
// RNE for all widths, so Q5 is expected to land about 1% above its prediction.
// Q6 has no ablation prediction; it is covered by the roundtrip + kernel checks.
// The repack path is cross-checked end to end: hand-built 4-row tiles in the
// repack_*_R_to_*_4 layout, activations via quantize_row_q8_R /
// ggml_quantize_mat_q8_R_4x4, run through the exported ggml_gemv/gemm_qX_R_4x4_q8_R
// kernels, compared against a scalar dot of the dequantized values.
//
// Build (native):
//   clang++ -O2 -std=c++17 -I ggml/include -I ggml/src -I ggml/src/ggml-cpu tt/rt_encoder_diff.cpp \
//     -o build-native/bin/rt-encoder-diff -L build-native/bin -lggml-base \
//     -Wl,-rpath,$PWD/build-native/bin
// Run:
//   ./build-native/bin/rt-encoder-diff /path/to/Qwen3-4B-bf16.gguf

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#include "ggml-quants.h"
#include "repack.h"

// E5M3 scale decode, same semantics as q4_R_scale_decode in ggml-common.h
static inline float e5m3_decode(uint8_t s) {
    union { uint32_t u; float f; } v;
    v.u = (((uint32_t)(s >> 3) + 111) << 23) | ((uint32_t)(s & 7) << 20);
    return v.f;
}

static inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t man  = h & 0x3FF;
    if (exp == 0) {
        if (man == 0) { union { uint32_t u; float f; } z; z.u = sign; return z.f; }
        const float v = std::ldexp((float) man, -24);
        return sign ? -v : v;
    }
    union { uint32_t u; float f; } r;
    r.u = sign | ((exp + 112) << 23) | (man << 13);
    return r.f;
}

// build nb 4-row tiles from 4 rows x nb row-major block_qX_R, same layout as repack_*_R_to_*_4
static void tiles_q3_R(const uint8_t * rows4, size_t rowstride, int nb, uint8_t * dst) {
    block_q3_R_4 * d = (block_q3_R_4 *) dst;
    for (int x = 0; x < nb; x++) {
        for (int i = 0; i < 4; i++) {
            const block_q3_R * b = (const block_q3_R *) (rows4 + i * rowstride) + x;
            d[x].scale[i] = b->scale;
            memcpy(d[x].window[i], b->window, sizeof(b->window));
            memcpy(d[x].q2[i], b->q2, sizeof(b->q2));
            memcpy(d[x].q1[i], b->q1, sizeof(b->q1));
        }
    }
}

static void tiles_q4_R(const uint8_t * rows4, size_t rowstride, int nb, uint8_t * dst) {
    block_q4_R_4 * d = (block_q4_R_4 *) dst;
    for (int x = 0; x < nb; x++) {
        for (int i = 0; i < 4; i++) {
            const block_q4_R * b = (const block_q4_R *) (rows4 + i * rowstride) + x;
            d[x].scale[i] = b->scale;
            memcpy(d[x].window[i], b->window, sizeof(b->window));
            memcpy(d[x].qs[i], b->qs, sizeof(b->qs));
        }
    }
}

static void tiles_q5_R(const uint8_t * rows4, size_t rowstride, int nb, uint8_t * dst) {
    block_q5_R_4 * d = (block_q5_R_4 *) dst;
    for (int x = 0; x < nb; x++) {
        for (int i = 0; i < 4; i++) {
            const block_q5_R * b = (const block_q5_R *) (rows4 + i * rowstride) + x;
            d[x].scale[i] = b->scale;
            memcpy(d[x].window[i], b->window, sizeof(b->window));
            memcpy(d[x].qs[i], b->qs, sizeof(b->qs));
            memcpy(d[x].qh[i], b->qh, sizeof(b->qh));
        }
    }
}

static void tiles_q6_R(const uint8_t * rows4, size_t rowstride, int nb, uint8_t * dst) {
    block_q6_R_4 * d = (block_q6_R_4 *) dst;
    for (int x = 0; x < nb; x++) {
        for (int i = 0; i < 4; i++) {
            const block_q6_R * b = (const block_q6_R *) (rows4 + i * rowstride) + x;
            d[x].scale[i] = b->scale;
            memcpy(d[x].window[i], b->window, sizeof(b->window));
            memcpy(d[x].qs[i], b->qs, sizeof(b->qs));
            memcpy(d[x].qh[i], b->qh, sizeof(b->qh));
        }
    }
}

// ===================== minimal GGUF directory parser (read-only, no ggml dependency) =====================

struct gtensor {
    std::string name;
    uint32_t type;
    int64_t ne[4];
    uint64_t offset; // relative to the data section
};

struct gdir {
    FILE * f = nullptr;
    std::vector<gtensor> tensors;
    long data_start = 0; // absolute file offset of the data section
};

static bool u32read(FILE * f, uint32_t & v) { return fread(&v, 4, 1, f) == 1; }
static bool u64read(FILE * f, uint64_t & v) { return fread(&v, 8, 1, f) == 1; }
static bool strread(FILE * f, std::string & s) {
    uint64_t n;
    if (!u64read(f, n) || n > (1u << 20)) return false;
    s.resize(n);
    return n == 0 || fread(&s[0], 1, n, f) == n;
}

static int gguf_val_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;            // UINT8, INT8, BOOL
        case 2: case 3: return 2;                    // UINT16, INT16
        case 4: case 5: case 6: return 4;            // UINT32, INT32, FLOAT32
        case 10: case 11: case 12: return 8;         // UINT64, INT64, FLOAT64
    }
    return -1;
}

static bool skip_val(FILE * f, uint32_t t, uint64_t * u32_out = nullptr) {
    const int sz = gguf_val_size(t);
    if (sz > 0) {
        if (u32_out) { uint64_t v = 0; if (fread(&v, 1, sz, f) != (size_t) sz) return false; *u32_out = v; return true; }
        return fseek(f, sz, SEEK_CUR) == 0;
    }
    if (t == 8) { std::string s; return strread(f, s); }              // STRING
    if (t == 9) {                                                       // ARRAY
        uint32_t et; uint64_t n;
        if (!u32read(f, et) || !u64read(f, n)) return false;
        const int esz = gguf_val_size(et);
        if (esz < 0) { for (uint64_t i = 0; i < n; i++) { std::string s; if (!strread(f, s)) return false; } return true; }
        return fseek(f, (long) (n * esz), SEEK_CUR) == 0;
    }
    return false;
}

static bool gdir_open(gdir & d, const char * path) {
    d.f = fopen(path, "rb");
    if (!d.f) return false;
    char magic[4];
    if (fread(magic, 1, 4, d.f) != 4 || memcmp(magic, "GGUF", 4) != 0) return false;
    uint32_t version;
    if (!u32read(d.f, version) || version < 2) return false;
    uint64_t n_tensors, n_kv;
    if (!u64read(d.f, n_tensors) || !u64read(d.f, n_kv)) return false;

    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key;
        uint32_t t;
        if (!strread(d.f, key) || !u32read(d.f, t)) return false;
        uint64_t v = 0;
        if (!skip_val(d.f, t, &v)) return false;
        if (key == "general.alignment") align = v;
    }

    long dir_end = 0;
    for (uint64_t i = 0; i < n_tensors; i++) {
        gtensor t;
        uint32_t n_dims;
        if (!strread(d.f, t.name) || !u32read(d.f, n_dims) || n_dims == 0 || n_dims > 4) return false;
        for (uint32_t k = 0; k < 4; k++) t.ne[k] = 1;
        for (uint32_t k = 0; k < n_dims; k++) { uint64_t v; if (!u64read(d.f, v)) return false; t.ne[k] = (int64_t) v; }
        if (!u32read(d.f, t.type) || !u64read(d.f, t.offset)) return false;
        d.tensors.push_back(t);
    }
    dir_end = ftell(d.f);
    d.data_start = (dir_end + (long) align - 1) & ~((long) align - 1);
    return true;
}

static std::vector<float> read_bf16_rows(gdir & d, const gtensor & t, const std::vector<int64_t> & rows) {
    const size_t row_elems = (size_t) t.ne[0];
    std::vector<float> out(rows.size() * row_elems);
    for (size_t r = 0; r < rows.size(); r++) {
        fseek(d.f, d.data_start + (long) t.offset + (long) ((size_t) rows[r] * row_elems * 2), SEEK_SET);
        std::vector<uint16_t> raw(row_elems);
        if (fread(raw.data(), 2, row_elems, d.f) != row_elems) continue;
        float * dst = out.data() + r * row_elems;
        for (size_t i = 0; i < row_elems; i++) {
            uint32_t u = (uint32_t) raw[i] << 16;
            memcpy(&dst[i], &u, 4);
        }
    }
    return out;
}

// ===================== main =====================

typedef void (*vec_dot_fn)(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
typedef void (*gemv_fn)(int n, float * s, size_t bs, const void * vx, const void * vy, int nr, int nc);
typedef void (*tile_fn)(const uint8_t *, size_t, int, uint8_t *);

struct level_cfg {
    const char * name;
    int U;
    void (*qfn)(const float *, void *, int64_t);
    void (*dfn)(const void *, float *, int64_t);
    const char * vdot_name;
    const char * gemv_name;
    const char * gemm_name;
    tile_fn tilefn;
    size_t tile_size;
    vec_dot_fn vdot;
    gemv_fn gemv;
    gemv_fn gemm;
    double probe_c4w;   // rt_scale_probe.cpp prediction for the shipped config, relSSE x 10^-6 (0 = none)
    double probe_rprod; // old production encoder baseline
    double probe_oracle;
};

struct acc {
    double sse = 0.0, energy = 0.0;
    long blocks = 0, below_edge = 0;
    double vd_max_rel = 0.0;
    long vd_n = 0, vd_fail = 0;
    double gv_max_rel = 0.0, gm_max_rel = 0.0;
    long gv_n = 0, gv_fail = 0, gm_n = 0, gm_fail = 0;
};

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "/Users/limin.yang/Desktop/projects/rq4-models/Qwen3-4B-bf16.gguf";

    gdir d;
    if (!gdir_open(d, path)) {
        fprintf(stderr, "failed to parse %s\n", path);
        return 1;
    }

    // tensor selection: same spread as rt_scale_probe.cpp (type 30 = BF16)
    const char * want[] = {
        "blk.0.attn_q", "blk.0.attn_v", "blk.0.ffn_down", "blk.0.ffn_gate",
        "blk.17.attn_k", "blk.17.ffn_gate", "blk.35.attn_output", "blk.35.ffn_up", "blk.35.ffn_down",
    };
    std::vector<const gtensor *> sel;
    for (const char * w : want) {
        for (const gtensor & t : d.tensors) {
            if (strncmp(t.name.c_str(), w, strlen(w)) == 0 && t.name.size() >= strlen(w) &&
                (t.name.size() == strlen(w) || t.name == std::string(w) + ".weight") &&
                t.type == 30 && t.ne[0] % 128 == 0) {
                sel.push_back(&t);
                break;
            }
        }
    }
    if (sel.empty()) {
        fprintf(stderr, "no matching bf16 tensors\n");
        return 1;
    }

    void * cpu = dlopen("libggml-cpu.dylib", RTLD_NOW);
    if (!cpu) cpu = dlopen("libggml-cpu.so", RTLD_NOW);
    if (!cpu) cpu = dlopen("build/bin/libggml-cpu.so", RTLD_NOW);
    if (!cpu) cpu = dlopen("build-native/bin/libggml-cpu.dylib", RTLD_NOW);
    if (!cpu) fprintf(stderr, "note: libggml-cpu not loadable, skipping kernel cross-checks\n");
    if (cpu) {
        // the x86 kernels decode fp16 activation scales through ggml_table_f32_f16,
        // which ggml_cpu_init() fills; without it every kernel output is zero
        typedef void (*init_fn)(void);
        const init_fn cpu_init = (init_fn) dlsym(cpu, "ggml_cpu_init");
        if (cpu_init) cpu_init();
        const float * tbl = (const float *) dlsym(cpu, "ggml_table_f32_f16");
        fprintf(stderr, "debug: cpu_init=%p table=%p table[0x3C00]=%f\n",
                (void *) (intptr_t) cpu_init, (void *) tbl, tbl ? tbl[0x3C00] : -1.0f);
    }

    level_cfg lv[4] = {
        {"Q3",  7, (void (*)(const float *, void *, int64_t)) quantize_row_q3_R_ref, (void (*)(const void *, float *, int64_t)) dequantize_row_q3_R, "ggml_vec_dot_q3_R_q8_0", "ggml_gemv_q3_R_4x4_q8_R", "ggml_gemm_q3_R_4x4_q8_R", tiles_q3_R, sizeof(block_q3_R_4), nullptr, nullptr, nullptr, 14274.59, 14789.40, 13987.87},
        {"Q4", 15, (void (*)(const float *, void *, int64_t)) quantize_row_q4_R_ref, (void (*)(const void *, float *, int64_t)) dequantize_row_q4_R, "ggml_vec_dot_q4_R_q8_0", "ggml_gemv_q4_R_4x4_q8_R", "ggml_gemm_q4_R_4x4_q8_R", tiles_q4_R, sizeof(block_q4_R_4), nullptr, nullptr, nullptr,  3540.89,  3786.43,  3525.11},
        {"Q5", 31, (void (*)(const float *, void *, int64_t)) quantize_row_q5_R_ref, (void (*)(const void *, float *, int64_t)) dequantize_row_q5_R, "ggml_vec_dot_q5_R_q8_0", "ggml_gemv_q5_R_4x4_q8_R", "ggml_gemm_q5_R_4x4_q8_R", tiles_q5_R, sizeof(block_q5_R_4), nullptr, nullptr, nullptr,   900.78,   954.15,   900.62},
        {"Q6", 63, (void (*)(const float *, void *, int64_t)) quantize_row_q6_R_ref, (void (*)(const void *, float *, int64_t)) dequantize_row_q6_R, "ggml_vec_dot_q6_R_q8_0", "ggml_gemv_q6_R_4x4_q8_R", "ggml_gemm_q6_R_4x4_q8_R", tiles_q6_R, sizeof(block_q6_R_4), nullptr, nullptr, nullptr,       0.0,       0.0,       0.0},
    };
    typedef void (*q8r_fn)(const float *, void *, int64_t);
    q8r_fn f_quantize_row_q8_R = nullptr;
    q8r_fn f_quantize_mat_q8_R = nullptr;
    if (cpu) {
        for (auto & L : lv) {
            L.vdot = (vec_dot_fn) dlsym(cpu, L.vdot_name);
            L.gemv = (gemv_fn) dlsym(cpu, L.gemv_name);
            L.gemm = (gemv_fn) dlsym(cpu, L.gemm_name);
            if (!L.vdot) fprintf(stderr, "note: %s not found\n", L.vdot_name);
            if (!L.gemv || !L.gemm) fprintf(stderr, "note: %s / %s not found\n", L.gemv_name, L.gemm_name);
        }
        f_quantize_row_q8_R = (q8r_fn) dlsym(cpu, "quantize_row_q8_R");
        f_quantize_mat_q8_R = (q8r_fn) dlsym(cpu, "ggml_quantize_mat_q8_R_4x4");
    }

    acc a[4];

    for (const gtensor * tp : sel) {
        const gtensor & t = *tp;
        const int64_t ne0 = t.ne[0], ne1 = t.ne[1];
        if (ne0 % 128 != 0 || ne1 < 16) continue;

        int nrows = (int) std::min<int64_t>(ne1, 2400 / (ne0 / 128));
        if (nrows < 8) nrows = (int) std::min<int64_t>(ne1, 8);
        std::vector<int64_t> rows;
        for (int r = 0; r < nrows; r++) {
            rows.push_back((int64_t) ((double) r * ne1 / nrows));
        }
        const std::vector<float> data = read_bf16_rows(d, t, rows);
        const int nb = (int) (ne0 / 128);

        std::vector<double> xb(128);
        std::vector<float> xf(128);
        for (size_t r = 0; r < rows.size(); r++) {
            for (int b = 0; b < nb; b++) {
                double amax = 0.0, energy = 0.0;
                for (int j = 0; j < 128; j++) {
                    const double x = data[r * ne0 + b * 128 + j];
                    xb[j] = x;
                    xf[j] = (float) x;
                    amax = std::max(amax, std::fabs(x));
                    energy += x * x;
                }
                if (amax == 0.0) continue;

                for (int li = 0; li < 4; li++) {
                    const level_cfg & L = lv[li];
                    acc & A = a[li];

                    alignas(16) uint8_t blk[128];
                    float deq[QK_R];
                    L.qfn(xf.data(), blk, QK_R);
                    L.dfn(blk, deq, QK_R);

                    double sse = 0.0;
                    for (int j = 0; j < QK_R; j++) {
                        const double e = (double) deq[j] - xb[j];
                        sse += e * e;
                    }
                    A.sse += sse;
                    A.energy += energy;
                    A.blocks++;
                    const double d04 = amax / (4.0 * L.U);
                    if ((double) e5m3_decode(blk[0]) < 0.875 * d04) A.below_edge++;

                    if (L.vdot) {
                        block_q8_0 y8[QK_R / QK8_0];
                        quantize_row_q8_0_ref(xf.data(), y8, QK_R);
                        float s = 0.0f;
                        L.vdot(QK_R, &s, 0, blk, 0, y8, 0, 1);
                        float y8d[QK_R];
                        dequantize_row_q8_0(y8, y8d, QK_R);
                        double ref = 0.0;
                        for (int j = 0; j < QK_R; j++) ref += (double) deq[j] * y8d[j];
                        const double rel = std::fabs((double) s - ref) / std::max(1e-9, std::fabs(ref));
                        A.vd_n++;
                        A.vd_max_rel = std::max(A.vd_max_rel, rel);
                        if (rel > 1e-3) A.vd_fail++;
                    }
                }
            }
        }
        fflush(stdout);
    }

    // repack gemv/gemm cross-check on the first tensor: hand-built 4-row tiles, 16-row groups
    if (cpu && f_quantize_row_q8_R && f_quantize_mat_q8_R) {
        const gtensor & t = *sel[0];
        const int64_t ne0r = t.ne[0], ne1r = t.ne[1];
        const int n = 512, nb = n / QK_R;
        const int ngrp = (int) std::min<int64_t>(32, ne1r / 16);
        if (ne0r < n || ngrp == 0) {
            printf("repack cross-check: skipped (first tensor too small)\n");
        } else {
            std::vector<int64_t> rows_idx;
            for (int r = 0; r < ngrp * 16; r++) rows_idx.push_back(r);
            const std::vector<float> trows = read_bf16_rows(d, t, rows_idx);

            for (int li = 0; li < 4; li++) {
                const level_cfg & L = lv[li];
                acc & A = a[li];
                if (!L.gemv || !L.gemm) continue;

                for (int g = 0; g < ngrp; g++) {
                    const int base = g * 16;
                    alignas(32) uint8_t wblk[8 * 512];      // 8 rows x nb blocks, 512-byte row slots
                    alignas(32) uint8_t tiles[2 * 4 * sizeof(block_q6_R_4)];
                    float deq_w[8 * 512];

                    for (int r = 0; r < 8; r++) {
                        const float * wr = trows.data() + (size_t)(base + r) * ne0r;
                        L.qfn(wr, wblk + (size_t) r * 512, n);
                        L.dfn(wblk + (size_t) r * 512, deq_w + r * 512, n);
                    }
                    L.tilefn(wblk, 512, nb, tiles);
                    L.tilefn(wblk + 4 * 512, 512, nb, tiles + (size_t) nb * L.tile_size);

                    // gemv: one activation row vs 8 weight rows
                    {
                        alignas(32) uint8_t aq[4 * sizeof(block_q8_R)];
                        f_quantize_row_q8_R(trows.data() + (size_t)(base + 8) * ne0r, aq, n);
                        float adeq[512];
                        const block_q8_R * q8 = (const block_q8_R *) aq;
                        for (int l = 0; l < nb; l++) {
                            const float da = fp16_to_fp32(q8[l].d);
                            for (int v = 0; v < 128; v++) adeq[l * 128 + v] = q8[l].qs[v] * da;
                        }
                        float sg[8];
                        L.gemv(n, sg, 0, tiles, aq, 1, 8);
                        for (int j = 0; j < 8; j++) {
                            double ref = 0.0;
                            for (int i = 0; i < 512; i++) ref += (double) deq_w[j * 512 + i] * adeq[i];
                            const double rel = std::fabs(sg[j] - ref) / std::max(1e-6, std::fabs(ref));
                            A.gv_n++;
                            A.gv_max_rel = std::max(A.gv_max_rel, rel);
                            if (rel > 2e-3) A.gv_fail++;
                        }
                    }

                    // gemm: 8 activation rows vs 8 weight rows
                    {
                        alignas(32) uint8_t aq4[2 * 4 * sizeof(block_q8_Rx4)];
                        f_quantize_mat_q8_R(trows.data() + (size_t)(base + 8) * ne0r, aq4, n);
                        f_quantize_mat_q8_R(trows.data() + (size_t)(base + 12) * ne0r, aq4 + 4 * sizeof(block_q8_Rx4), n);
                        float adeq[8 * 512];
                        for (int t2 = 0; t2 < 2; t2++) {
                            const block_q8_Rx4 * q4 = (const block_q8_Rx4 *) (aq4 + (size_t) t2 * 4 * sizeof(block_q8_Rx4));
                            for (int l = 0; l < nb; l++) {
                                for (int a2 = 0; a2 < 4; a2++) {
                                    const float da = fp16_to_fp32(q4[l].d[a2]);
                                    float * dst = adeq + (t2 * 4 + a2) * 512 + l * 128;
                                    for (int v = 0; v < 128; v++) dst[v] = q4[l].qs[a2][v] * da;
                                }
                            }
                        }
                        float sm[64];
                        L.gemm(n, sm, 8, tiles, aq4, 8, 8);
                        for (int y = 0; y < 8; y++) {
                            for (int x2 = 0; x2 < 8; x2++) {
                                double ref = 0.0;
                                for (int i = 0; i < 512; i++) ref += (double) deq_w[x2 * 512 + i] * adeq[y * 512 + i];
                                const double rel = std::fabs(sm[y * 8 + x2] - ref) / std::max(1e-6, std::fabs(ref));
                                A.gm_n++;
                                A.gm_max_rel = std::max(A.gm_max_rel, rel);
                                if (rel > 2e-3) A.gm_fail++;
                            }
                        }
                    }
                }
            }
        }
    }

    printf("\n===== production RT encoder (learned table + grid [0.5, 1.25]) =====\n");
    for (int li = 0; li < 4; li++) {
        const level_cfg & L = lv[li];
        const acc & A = a[li];
        const double rel = 1e6 * A.sse / A.energy;
        printf("%s (U=%2d) blocks %ld  relSSE %8.2f  %%belowEdge %5.1f\n", L.name, L.U, A.blocks, rel, 100.0 * A.below_edge / A.blocks);
        if (L.probe_c4w > 0.0) {
            printf("   probe prediction %8.0f  (R-prod %8.0f, RT-oracle %8.0f)  ->  delta %+6.2f%%\n",
                   L.probe_c4w, L.probe_rprod, L.probe_oracle, 100.0 * (rel / L.probe_c4w - 1.0));
        } else {
            printf("   probe prediction: n/a (Q6 was not part of the ablation)\n");
        }
        if (A.vd_n > 0) {
            printf("   vec_dot cross-check: n=%ld  max rel err %.3e  fails(>1e-3) %ld\n", A.vd_n, A.vd_max_rel, A.vd_fail);
        } else {
            printf("   vec_dot cross-check: skipped\n");
        }
        if (A.gv_n > 0) {
            printf("   repack gemv cross-check: n=%ld  max rel err %.3e  fails(>2e-3) %ld\n", A.gv_n, A.gv_max_rel, A.gv_fail);
            printf("   repack gemm cross-check: n=%ld  max rel err %.3e  fails(>2e-3) %ld\n", A.gm_n, A.gm_max_rel, A.gm_fail);
        } else {
            printf("   repack cross-check: skipped\n");
        }
    }

    return 0;
}
