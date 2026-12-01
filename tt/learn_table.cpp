// Learn the 16-entry window table for R-family quantization from a model's weights.
// Two learning modes (--learn-mode), free to explore in this tool:
//   vmax  production convention: err matrix at E5M3 (bias 15) scale codes
//         nearest(amax/120) - 4 .. + 8, no LS rounds; with an imatrix, weights
//         w = imatrix * sqrt(sigma2 + x^2) with sigma2 = 2 * mean(x^2) per 128 values,
//         else w = av + |x| (av = sqrt(sigma2) of the window)
//   enc   legacy experiment: err matrix at the old production-grid scales (bias-16 E5M3,
//         all bytes of d0 * mult(j) plus LS rounds); weights per the old production path
// Shared: clamped SSE per 8-value subblock over all 64 (pw,nw) in [1,8]^2, greedy
// facility location + best-single-swap p-median, one table per model (every sample-th
// block of every matrix, errors normalized by the matrix's weighted energy).
//
// --eval-table scores a fixed table with the production encode (scale code window,
// best-of-table per subblock, same weight convention as vmax): the deployment relSSE.
//
// Build:
//   clang++ -O3 -std=c++17 tt/learn_table.cpp -o build-native/bin/learn-table
// Run:
//   ./build-native/bin/learn-table model-bf16.gguf [imatrix.gguf] [--sample 128] [--width Q4]

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

static int g_U = 15;
static bool g_ceil = false;
static int64_t g_sample = 128;
static int g_nth = 10;
static int  g_learn_mode = 1;   // 0 = enc (production-grid scales + LS), 1 = vmax (RT code window, default)
static bool g_eval_mode = false;
static int  g_eval_table[16];
static int  g_eval_bytes[16];
// ===================== GGUF parsing =====================

struct gtensor {
    std::string name;
    uint32_t type;
    int64_t ne[4];
    uint64_t offset;
};

struct gdir {
    FILE * f = nullptr;
    std::vector<gtensor> tensors;
    long data_start = 0;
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
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return -1;
}

static bool skip_val(FILE * f, uint32_t t, uint64_t * u32_out = nullptr) {
    const int sz = gguf_val_size(t);
    if (sz > 0) {
        if (u32_out) { uint64_t v = 0; if (fread(&v, 1, sz, f) != (size_t) sz) return false; *u32_out = v; return true; }
        return fseek(f, sz, SEEK_CUR) == 0;
    }
    if (t == 8) { std::string s; return strread(f, s); }
    if (t == 9) {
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
        std::string key; uint32_t t;
        if (!strread(d.f, key) || !u32read(d.f, t)) return false;
        uint64_t v = 0;
        if (!skip_val(d.f, t, &v)) return false;
        if (key == "general.alignment") align = v;
    }
    for (uint64_t i = 0; i < n_tensors; i++) {
        gtensor t;
        uint32_t n_dims;
        if (!strread(d.f, t.name) || !u32read(d.f, n_dims) || n_dims == 0 || n_dims > 4) return false;
        for (uint32_t k = 0; k < 4; k++) t.ne[k] = 1;
        for (uint32_t k = 0; k < n_dims; k++) { uint64_t v; if (!u64read(d.f, v)) return false; t.ne[k] = (int64_t) v; }
        if (!u32read(d.f, t.type) || !u64read(d.f, t.offset)) return false;
        d.tensors.push_back(t);
    }
    long dir_end = ftell(d.f);
    d.data_start = (dir_end + (long) align - 1) & ~((long) align - 1);
    return true;
}

static bool read_f32_tensor(gdir & d, const gtensor & t, std::vector<float> & out) {
    const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    if (t.type != 0) return false;
    out.resize(n);
    fseek(d.f, d.data_start + (long) t.offset, SEEK_SET);
    return fread(out.data(), 4, n, d.f) == (size_t) n;
}

// imatrix GGUF (llama-imatrix): per weight tensor W, entries W.in_sum2 (F32, ne0 x nmat,
// raw sums of x^2) and W.counts (F32, nmat). values[i] = in_sum2[i] / counts[0] (nmat == 1).
static bool load_imatrix(const char * path, std::unordered_map<std::string, std::vector<float>> & values) {
    gdir d;
    if (!gdir_open(d, path)) return false;
    std::unordered_map<std::string, std::vector<float>> sums, counts;
    for (const gtensor & t : d.tensors) {
        const std::string suf2 = ".in_sum2", sufc = ".counts";
        if (t.name.size() > suf2.size() && t.name.compare(t.name.size() - suf2.size(), suf2.size(), suf2) == 0) {
            read_f32_tensor(d, t, sums[t.name.substr(0, t.name.size() - suf2.size())]);
        } else if (t.name.size() > sufc.size() && t.name.compare(t.name.size() - sufc.size(), sufc.size(), sufc) == 0) {
            read_f32_tensor(d, t, counts[t.name.substr(0, t.name.size() - sufc.size())]);
        }
    }
    for (auto & [name, s] : sums) {
        const auto it = counts.find(name);
        if (it == counts.end() || it->second.empty()) continue;
        const int64_t nmat = (int64_t) it->second.size();
        if ((int64_t) s.size() % nmat != 0) {
            fprintf(stderr, "imatrix: %s has %zu sums, not divisible by %lld counts, skipping\n", name.c_str(), s.size(), (long long) nmat);
            continue;
        }
        const int64_t ne0 = (int64_t) s.size() / nmat;
        std::vector<float> & v = values[name];
        v.assign(ne0, 0.0f);
        int64_t nm_live = 0;
        for (int64_t j = 0; j < nmat; j++) {
            const float c = it->second[j];
            if (c <= 0.0f) continue;
            nm_live++;
            for (int64_t i = 0; i < ne0; i++) v[i] += s[j * ne0 + i] / c;
        }
        if (nm_live == 0) v.assign(ne0, 1.0f);
        else for (int64_t i = 0; i < ne0; i++) v[i] /= (float) nm_live;
    }
    return !values.empty();
}

// ===================== E5M3 scale (copied from ggml-quants.c) =====================

static float e5m3_table[256];

static void e5m3_init(void) {
    static bool done = false;
    if (done) return;
    for (int e = 0; e < 32; e++) {
        for (int m = 0; m < 8; m++) {
            e5m3_table[e * 8 + m] = (float) ldexp(1.0 + m / 8.0, e - 16);
        }
    }
    done = true;
}

static int e5m3_encode_rne(double v) {
    int best = 0;
    double best_err = INFINITY;
    for (int i = 0; i < 256; i++) {
        double err = fabs((double) e5m3_table[i] - v);
        if (err < best_err || (err == best_err && (i & 1) == 0)) {
            best_err = err;
            best = i;
        }
    }
    return best;
}

static int e5m3_encode_ceil(double v) {
    for (int i = 0; i < 256; i++) {
        if ((double) e5m3_table[i] >= v) return i;
    }
    return 255;
}

// scale search grid: 129 multipliers, j = 64 is 1.0, range [0.5, 1.25]
static inline double q_R_mult(int j) {
    return j < 64 ? 1.0 - (64 - j) / 128.0 : 1.0 + (j - 64) / 256.0;
}

// round to nearest, ties to even
static inline double rne(double v) {
    const double fl = floor(v);
    if (v - fl == 0.5) {
        const long long k = (long long) fl;
        return (k % 2 == 0) ? fl : fl + 1.0;
    }
    return round(v);
}

// ===================== block scale search (RT convention) =====================
// E5M3 with bias 15 (the production scale grid uses bias 16); scale candidates are the
// codes nearest(amax/120) - 4 .. + 8, scanned in full, no least-squares rounds.

static inline double vmax_e5m3_val(int c) { return ldexp(1.0 + (c & 7) / 8.0, (c >> 3) - 15); }

static int vmax_nearest_code(double v) {
    int best = 0;
    double best_err = INFINITY;
    for (int i = 0; i <= 0xFE; i++) {
        double err = fabs(vmax_e5m3_val(i) - v);
        if (err < best_err) { best_err = err; best = i; }
    }
    return best;
}

// ===================== block scoring =====================
// 64 candidates: c -> (pw, nw) = (1 + (c & 7), 1 + (c >> 3))
// err of one 8-value subblock at scale d with weights w (original domain), clamped SSE

static void eval_sub_all(const double * sub, const double * w8, int U, double * err_out) {
    for (int c = 0; c < 64; c++) {
        const double pw = 1 + (c & 7), nw = 1 + (c >> 3);
        const double lo = -(double) U * nw;
        const double step = pw + nw;
        double sse = 0.0;
        for (int j = 0; j < 8; j++) {
            double u = rne((sub[j] - lo) / step);
            if (u < 0.0) u = 0.0;
            if (u > (double) U) u = U;
            const double e = sub[j] - (lo + u * step);
            sse += w8[j] * e * e;
        }
        err_out[c] = sse;
    }
}

// evaluate the block at one scale byte: fills err[16][64] and the per-subblock argmin code
// returns the block SSE in the original domain
static double eval_block(const double * xb, const double * wb, double d, int U, double (*err)[64], int * codes) {
    double total = 0.0;
    double tmp[16][64];
    double (*e)[64] = err ? err : tmp;
    const double d2 = d * d;
    for (int is = 0; is < 16; is++) {
        double sub[8], w8[8];
        for (int j = 0; j < 8; j++) {
            sub[j] = xb[is * 8 + j] / d;
            w8[j] = wb[is * 8 + j];
        }
        eval_sub_all(sub, w8, U, e[is]);
        // scale err to the original domain: eval_sub_all works on x/d, so the
        // p-median objective would otherwise be SSE/d², biasing against large-scale blocks
        for (int c = 0; c < 64; c++) e[is][c] *= d2;
        if (codes) {
            int bc = 0;
            for (int c = 1; c < 64; c++) if (e[is][c] < e[is][bc]) bc = c;
            codes[is] = bc;
        }
        double best = e[is][0];
        for (int c = 1; c < 64; c++) if (e[is][c] < best) best = e[is][c];
        total += best;
    }
    return total;
}

// scale search for the err matrix, per the learning mode; fills err[16][64] at the chosen scale
static uint8_t search_scale(const double * xb, const double * wb, int U, bool ceil_round, double (*err)[64]) {
    double amax = 0.0;
    for (int j = 0; j < 128; j++) amax = std::max(amax, fabs(xb[j]));
    if (amax == 0.0) return 0;

    int codes[16];

    if (g_learn_mode == 1) {
        // vmax mode: codes nearest(amax / (8*U)) - 4 .. + 8 of the bias-15 E5M3, no LS rounds
        // the anchor matches the production RT encoder's code-window search for every width
        const int c0 = vmax_nearest_code(amax / (8.0 * U));
        const int lo = std::max(0, c0 - 4), hi = std::min(0xFE, c0 + 8);
        uint8_t best_b = (uint8_t) lo;
        double best_sse = INFINITY;
        for (int c = lo; c <= hi; c++) {
            const double s = eval_block(xb, wb, vmax_e5m3_val(c), U, nullptr, codes);
            if (s < best_sse) { best_sse = s; best_b = (uint8_t) c; }
        }
        eval_block(xb, wb, vmax_e5m3_val(best_b), U, err, codes);
        return best_b;
    }

    // enc mode: all E5M3 bytes of the production grid d0 * mult(j), plus the LS rescale rounds
    const double d0 = amax / (4.0 * U);
    bool seen[256] = {};
    uint8_t bytes[256];
    int nsc = 0;
    for (int j = 0; j <= 128; j++) {
        const uint8_t b = (uint8_t)(ceil_round ? e5m3_encode_ceil(d0 * q_R_mult(j)) : e5m3_encode_rne(d0 * q_R_mult(j)));
        if (!seen[b]) { seen[b] = true; bytes[nsc++] = b; }
    }
    std::sort(bytes, bytes + nsc);

    uint8_t best_b = bytes[0];
    double best_sse = INFINITY;
    for (int i = 0; i < nsc; i++) {
        const double s = eval_block(xb, wb, (double) e5m3_table[bytes[i]], U, nullptr, codes);
        if (s < best_sse) { best_sse = s; best_b = bytes[i]; }
    }

    // least-squares rescale, up to 3 rounds (production stage 3)
    {
        uint8_t cur_b = best_b;
        int cur_codes[16];
        eval_block(xb, wb, (double) e5m3_table[cur_b], U, nullptr, cur_codes);
        for (int round = 0; round < 3; round++) {
            const double cur_d = (double) e5m3_table[cur_b];
            double zz = 0.0, xz = 0.0;
            for (int is = 0; is < 16; is++) {
                const double lo = -(double) U * (1 + (cur_codes[is] >> 3));
                const double step = (double)((1 + (cur_codes[is] & 7)) + (1 + (cur_codes[is] >> 3)));
                for (int j = 0; j < 8; j++) {
                    double u = rne((xb[is * 8 + j] / cur_d - lo) / step);
                    if (u < 0.0) u = 0.0;
                    if (u > (double) U) u = U;
                    const double z = (u * step + lo) * cur_d;
                    zz += wb[is * 8 + j] * z * z;
                    xz += wb[is * 8 + j] * xb[is * 8 + j] * z;
                }
            }
            double dstar = zz > 0.0 ? xz / zz : cur_d;
            if (dstar < (double) e5m3_table[0]) dstar = (double) e5m3_table[0];
            if (dstar > (double) e5m3_table[255]) dstar = (double) e5m3_table[255];
            const uint8_t new_b = (uint8_t)(ceil_round ? e5m3_encode_ceil(dstar) : e5m3_encode_rne(dstar));
            if (new_b == cur_b) break;
            int new_codes[16];
            const double new_sse = eval_block(xb, wb, (double) e5m3_table[new_b], U, nullptr, new_codes);
            if (new_sse < best_sse) {
                best_sse = new_sse;
                best_b = new_b;
            }
            cur_b = new_b;
            memcpy(cur_codes, new_codes, sizeof(cur_codes));
        }
    }

    eval_block(xb, wb, (double) e5m3_table[best_b], U, err, codes);
    return best_b;
}

// ---- fixed-table encode evaluation (--eval-table) ----
// production-mirror encode of one block with a given 16-entry table: the scale search and
// the LS rounds are scored with best-of-table per subblock, exactly what the encoder deploys

static inline double sub_err_one(const double * sub, const double * w8, int U, int c) {
    const double lo = -(double) U * (1 + (c >> 3));
    const double step = (double)((1 + (c & 7)) + (1 + (c >> 3)));
    double sse = 0.0;
    for (int j = 0; j < 8; j++) {
        double u = rne((sub[j] - lo) / step);
        if (u < 0.0) u = 0.0;
        if (u > (double) U) u = U;
        const double e = sub[j] - (lo + u * step);
        sse += w8[j] * e * e;
    }
    return sse;
}

static double eval_block_t(const double * xb, const double * wb, double d, int U, const int * tab, int * codes) {
    double total = 0.0;
    for (int is = 0; is < 16; is++) {
        double sub[8], w8[8];
        for (int j = 0; j < 8; j++) { sub[j] = xb[is * 8 + j] / d; w8[j] = wb[is * 8 + j]; }
        double best = INFINITY;
        int bk = 0;
        for (int k = 0; k < 16; k++) {
            const double e = sub_err_one(sub, w8, U, tab[k]);
            if (e < best) { best = e; bk = k; }
        }
        total += best;
        if (codes) codes[is] = tab[bk];
    }
    return total * d * d;
}

// returns the block SSE the production encode (RT convention) achieves
// with g_eval_table: scale codes nearest(amax/(8U)) - 4 .. + 8, best-of-table per group
static double encode_block_t(const double * xb, const double * wb, int U) {
    double amax = 0.0;
    for (int j = 0; j < 128; j++) amax = std::max(amax, fabs(xb[j]));
    if (amax == 0.0) return 0.0;

    int codes[16];
    const int c0 = vmax_nearest_code(amax / (8.0 * U));
    const int lo = std::max(0, c0 - 4), hi = std::min(0xFE, c0 + 8);
    double best_sse = INFINITY;
    for (int c = lo; c <= hi; c++) {
        const double s = eval_block_t(xb, wb, vmax_e5m3_val(c), U, g_eval_table, codes);
        if (s < best_sse) best_sse = s;
    }
    return best_sse;
}

// ===================== model pass =====================

struct Slice {
    std::string name;
    int64_t sub0 = 0, nsub = 0;
    double ref = 0.0;
    double eval_sse = 0.0;
};

static void parallel_for(int64_t n, const std::function<void(int, int64_t, int64_t)> & fn) {
    std::vector<std::thread> th;
    const int64_t chunk = (n + g_nth - 1) / g_nth;
    for (int t = 0; t < g_nth; t++) {
        const int64_t a = t * chunk, b = std::min(n, a + chunk);
        if (a >= b) break;
        th.emplace_back(fn, t, a, b);
    }
    for (auto & x : th) x.join();
}

// process one tensor: accumulate ref, append err rows of sampled blocks
static void process_tensor(const char * path, long data_start, const gtensor & t,
                           const std::vector<float> * imx,
                           std::vector<float> & err_rows, Slice & slice) {
    const int64_t ne0 = t.ne[0], ne1 = t.ne[1];
    const int64_t nb = ne0 / 128;

    std::vector<std::vector<float>> local(g_nth);
    std::vector<double> local_ref(g_nth, 0.0);
    std::vector<double> local_sse(g_nth, 0.0);

    parallel_for(ne1, [&](int tid, int64_t r0, int64_t r1) {
        FILE * f = fopen(path, "rb");
        std::vector<uint16_t> raw(ne0);
        std::vector<float> xf(ne0);
        std::vector<double> ws2;
        double err[16][64];
        double xb[128], wb[128];
        for (int64_t r = r0; r < r1; r++) {
            fseek(f, data_start + (long) t.offset + (long) ((size_t) r * ne0 * 2), SEEK_SET);
            if (fread(raw.data(), 2, ne0, f) != (size_t) ne0) continue;
            for (int64_t i = 0; i < ne0; i++) {
                uint32_t u = (uint32_t) raw[i] << 16;
                memcpy(&xf[i], &u, 4);
            }
            if (g_learn_mode == 1 || g_eval_mode) {
                // vmax mode / eval weights: sigma2 = 2 * mean(x^2) over 256-value windows (kui.wang q4rt convention)
                const int64_t nwin = (ne0 + 255) / 256;
                ws2.assign(nwin > 0 ? nwin : 1, 0.0);
                for (int64_t w = 0; w < nwin; w++) {
                    const int64_t a = w * 256, b2 = std::min(ne0, a + 256);
                    double s = 0.0;
                    int64_t n = 0;
                    for (int64_t i = a; i < b2; i++) { s += (double) xf[i] * xf[i]; n++; }
                    ws2[w] = n > 0 ? 2.0 * s / n : 0.0;
                }
            }
            for (int64_t b = 0; b < nb; b++) {
                double sumx2 = 0.0;
                for (int j = 0; j < 128; j++) {
                    xb[j] = xf[b * 128 + j];
                    sumx2 += xb[j] * xb[j];
                }
                const bool enc_w = (g_learn_mode == 1) || g_eval_mode;
                const double sigma2 = enc_w ? ws2[(b * 128) / 256] : sumx2 / 128.0;
                double ref_blk = 0.0;
                for (int j = 0; j < 128; j++) {
                    // vmax/eval: his weight convention (av + |x| without an imatrix);
                    // enc mode without an imatrix: uniform, as the old production path did
                    const double wv = imx ? (double) (*imx)[b * 128 + j] * sqrt(sigma2 + xb[j] * xb[j])
                                          : (enc_w ? sqrt(sigma2) + fabs(xb[j]) : 1.0);
                    wb[j] = wv;
                    ref_blk += wv * xb[j] * xb[j];
                }
                local_ref[tid] += ref_blk;
                if (ref_blk == 0.0) continue;
                if ((r * nb + b) % g_sample != 0) continue;
                if (g_eval_mode) {
                    local_sse[tid] += encode_block_t(xb, wb, g_U);
                } else {
                    search_scale(xb, wb, g_U, g_ceil, err);
                    for (int is = 0; is < 16; is++) {
                        for (int c = 0; c < 64; c++) local[tid].push_back((float) err[is][c]);
                    }
                }
            }
        }
        fclose(f);
    });

    slice.ref = 0.0;
    for (double v : local_ref) slice.ref += v;
    slice.eval_sse = 0.0;
    for (double v : local_sse) slice.eval_sse += v;
    slice.nsub = 0;
    for (auto & v : local) slice.nsub += (int64_t) v.size() / 64;
    slice.sub0 = (int64_t) err_rows.size() / 64;
    for (auto & v : local) err_rows.insert(err_rows.end(), v.begin(), v.end());
}

// ===================== p-median (greedy facility location + best-single-swap) =====================

// total objective of a candidate set
static double total_err(const std::vector<float> & E, const std::vector<int> & T) {
    const int64_t nsub = (int64_t) E.size() / 64;
    std::vector<double> part(g_nth, 0.0);
    parallel_for(nsub, [&](int tid, int64_t a, int64_t b) {
        for (int64_t s = a; s < b; s++) {
            const float * e = &E[s * 64];
            double best = INFINITY;
            for (int k = 0; k < (int) T.size(); k++) best = std::min(best, (double) e[T[k]]);
            part[tid] += best;
        }
    });
    double tot = 0.0;
    for (double v : part) tot += v;
    return tot;
}

static std::vector<int> table_greedy(const std::vector<float> & E) {
    const int64_t nsub = (int64_t) E.size() / 64;
    std::vector<int> T;
    std::vector<float> cur(nsub, INFINITY);
    for (int k = 0; k < 16; k++) {
        std::vector<std::vector<double>> part(g_nth, std::vector<double>(64, 0.0));
        parallel_for(nsub, [&](int tid, int64_t a, int64_t b) {
            auto & p = part[tid];
            for (int64_t s = a; s < b; s++) {
                const float * e = &E[s * 64];
                for (int c = 0; c < 64; c++) p[c] += std::min((double) cur[s], (double) e[c]);
            }
        });
        int bc = -1;
        double bv = INFINITY;
        for (int c = 0; c < 64; c++) {
            if (std::find(T.begin(), T.end(), c) != T.end()) continue;
            double tot = 0.0;
            for (auto & p : part) tot += p[c];
            if (tot < bv) { bv = tot; bc = c; }
        }
        T.push_back(bc);
        parallel_for(nsub, [&](int tid, int64_t a, int64_t b) {
            (void) tid;
            for (int64_t s = a; s < b; s++) cur[s] = std::min(cur[s], E[s * 64 + bc]);
        });
    }
    return T;
}

static void table_swap(const std::vector<float> & E, std::vector<int> & T, int max_iter) {
    const int64_t nsub = (int64_t) E.size() / 64;
    for (int it = 0; it < max_iter; it++) {
        std::vector<std::vector<double>> part(g_nth, std::vector<double>(16 * 64, 0.0));
        std::vector<double> base(g_nth, 0.0);
        parallel_for(nsub, [&](int tid, int64_t a, int64_t b) {
            auto & p = part[tid];
            for (int64_t s = a; s < b; s++) {
                const float * e = &E[s * 64];
                float b1 = INFINITY, b2 = INFINITY;
                int i1 = -1;
                for (int k = 0; k < 16; k++) {
                    const float v = e[T[k]];
                    if (v < b1) { b2 = b1; b1 = v; i1 = k; }
                    else if (v < b2) { b2 = v; }
                }
                base[tid] += b1;
                for (int k = 0; k < 16; k++) {
                    const float m = (k == i1) ? b2 : b1;
                    double * pk = &p[k * 64];
                    for (int c = 0; c < 64; c++) pk[c] += std::min((double) m, (double) e[c]);
                }
            }
        });
        double cur_tot = 0.0;
        for (double v : base) cur_tot += v;
        double bv = cur_tot;
        int bk = -1, bc = -1;
        for (int k = 0; k < 16; k++) {
            for (int c = 0; c < 64; c++) {
                if (std::find(T.begin(), T.end(), c) != T.end()) continue;
                double tot = 0.0;
                for (auto & p : part) tot += p[k * 64 + c];
                if (tot < bv * (1 - 1e-7)) { bv = tot; bk = k; bc = c; }
            }
        }
        if (bk < 0) break;
        T[bk] = bc;
    }
}

// ===================== main =====================

static void print_table(const char * label, const std::vector<int> & T) {
    std::vector<int> S(T);
    std::sort(S.begin(), S.end());
    printf("%s\n", label);
    printf("  pw: ");
    for (int k = 0; k < 16; k++) printf("%2d ", 1 + (S[k] & 7));
    printf("\n  nw: ");
    for (int k = 0; k < 16; k++) printf("%2d ", 1 + (S[k] >> 3));
    printf("\n  bytes (pw<<4)|nw: ");
    for (int k = 0; k < 16; k++) printf("0x%02X ", ((1 + (S[k] & 7)) << 4) | (1 + (S[k] >> 3)));
    printf("\n\n");
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s model.gguf [imatrix.gguf] [--sample N] [--width Q3|Q4|Q5|Q6] [--threads T]\n"
                        "       [--learn-mode enc|vmax] [--eval-table \"16 hex bytes (pw<<4)|nw, comma or space sep\"]\n", argv[0]);
        return 1;
    }
    const char * path = argv[1];
    const char * imatrix_path = nullptr;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--sample") == 0 && i + 1 < argc) g_sample = atoll(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) g_nth = atoi(argv[++i]);
        else if (strcmp(argv[i], "--learn-mode") == 0 && i + 1 < argc) {
            g_learn_mode = strcmp(argv[++i], "vmax") == 0 ? 1 : 0;
        }        else if (strcmp(argv[i], "--eval-table") == 0 && i + 1 < argc) {
            std::string s = argv[++i];
            std::replace(s.begin(), s.end(), ',', ' ');
            std::istringstream iss(s);
            int n = 0;
            unsigned v;
            while (n < 16 && iss >> std::hex >> v) {
                if ((v >> 4) < 1 || (v >> 4) > 8 || (v & 0xF) < 1 || (v & 0xF) > 8) {
                    fprintf(stderr, "--eval-table byte %02X out of [1,8]^2\n", v);
                    return 1;
                }
                g_eval_bytes[n] = (int) v;
                g_eval_table[n++] = ((v >> 4) - 1) | (((v & 0xF) - 1) << 3);
            }
            if (n != 16) {
                fprintf(stderr, "--eval-table needs 16 bytes, got %d\n", n);
                return 1;
            }
            g_eval_mode = true;
        }
        else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            const char * w = argv[++i];
            if (strcmp(w, "Q3") == 0) { g_U = 7;  g_ceil = false; }
            else if (strcmp(w, "Q4") == 0) { g_U = 15; g_ceil = false; }
            else if (strcmp(w, "Q5") == 0) { g_U = 31; g_ceil = true; }
            else if (strcmp(w, "Q6") == 0) { g_U = 63; g_ceil = true; }
        } else if (argv[i][0] != '-') imatrix_path = argv[i];
    }
    e5m3_init();
    if (g_nth <= 0) g_nth = (int) std::thread::hardware_concurrency();
    if (g_nth > 256) g_nth = 256;

    std::unordered_map<std::string, std::vector<float>> imx;
    bool have_imx = false;
    if (imatrix_path) {
        if (!load_imatrix(imatrix_path, imx)) {
            fprintf(stderr, "failed to load imatrix %s\n", imatrix_path);
            return 1;
        }
        have_imx = true;
        fprintf(stderr, "imatrix: %zu entries\n", imx.size());
    }

    gdir d;
    if (!gdir_open(d, path)) {
        fprintf(stderr, "failed to parse %s\n", path);
        return 1;
    }

    // bf16 2-D weights covered by the imatrix (the set llama-quantize would quantize with weights)
    std::vector<const gtensor *> sel;
    for (const gtensor & t : d.tensors) {
        if (t.type != 30 || t.ne[0] % 128 != 0 || t.ne[1] < 1) continue;
        if (have_imx) {
            const auto it = imx.find(t.name);
            if (it == imx.end() || (int64_t) it->second.size() != t.ne[0]) continue;
        }
        sel.push_back(&t);
    }
    if (sel.empty()) {
        fprintf(stderr, "no bf16 weight tensors\n");
        return 1;
    }

    int64_t total_blocks = 0;
    for (const gtensor * t : sel) total_blocks += t->ne[0] * t->ne[1] / 128;
    fprintf(stderr, "%zu tensors, %lld blocks, sample 1/%lld, U=%d%s\n",
            sel.size(), (long long) total_blocks, (long long) g_sample, g_U, have_imx ? ", imatrix" : ", unweighted");

    std::vector<float> E;
    E.reserve((size_t) (total_blocks / g_sample * 16 * 64));
    std::vector<Slice> slices;
    int64_t blocks_done = 0;
    for (const gtensor * tp : sel) {
        Slice s;
        s.name = tp->name;
        const std::vector<float> * ip = nullptr;
        if (have_imx) ip = &imx[tp->name];
        process_tensor(path, d.data_start, *tp, ip, E, s);
        slices.push_back(s);
        blocks_done += tp->ne[0] * tp->ne[1] / 128;
        fprintf(stderr, "  %-40s ref=%.4e  %s\n", s.name.c_str(), s.ref,
                g_eval_mode ? "encoded" : "sampled");
        fflush(stderr);
    }

    if (g_eval_mode) {
        printf("===== encode eval (U=%d%s, production-mirror scale search + LS, table-restricted) =====\n",
               g_U, have_imx ? ", imatrix" : "");
        printf("table bytes:");
        for (int k = 0; k < 16; k++) printf(" %02X", g_eval_bytes[k]);
        printf("\n\n");
        printf("%-42s %14s\n", "tensor", "encode relSSE");
        double total = 0.0;
        for (const Slice & s : slices) {
            if (s.ref <= 0.0) continue;
            const double rel = s.eval_sse * (double) g_sample / s.ref;
            total += rel;
            printf("%-42s %14.6f\n", s.name.c_str(), rel);
        }
        printf("%-42s %14.6f   (sampled 1/%lld, extrapolated x%lld)\n",
               "TOTAL", total, (long long) g_sample, (long long) g_sample);
        return 0;
    }

    // per-matrix normalization: each matrix counts by its relative error
    int64_t live = 0;
    for (Slice & s : slices) {
        if (s.ref > 0.0) {
            const float inv = (float) (1.0 / s.ref);
            for (int64_t i = s.sub0 * 64; i < (s.sub0 + s.nsub) * 64; i++) E[i] *= inv;
            live += s.nsub;
        } else {
            s.nsub = 0;
        }
    }
    const int64_t nsub = (int64_t) E.size() / 64;
    fprintf(stderr, "\n%lld subblocks x 64 candidates (%lld live)\n", (long long) nsub, (long long) live);

    // table learning
    fprintf(stderr, "greedy...\n");
    std::vector<int> T = table_greedy(E);
    fprintf(stderr, "swap (<= 50)...\n");
    table_swap(E, T, 50);

    // baseline table (T-base), the default shipped in ggml-common.h
    const int cur_bytes[16] = {0x11, 0x22, 0x33, 0x43, 0x83, 0x24, 0x54, 0x74,
                               0x35, 0x45, 0x65, 0x56, 0x47, 0x87, 0x48, 0x68};
    std::vector<int> T_cur;
    for (int b : cur_bytes) T_cur.push_back(((b >> 4) - 1) | (((b & 0xF) - 1) << 3));

    std::vector<int> all;
    for (int c = 0; c < 64; c++) all.push_back(c);

    const double obj_learned = total_err(E, T);
    const double obj_cur = total_err(E, T_cur);
    const double obj_oracle = total_err(E, all);

    printf("===== learned table (U=%d%s, mode=%s) =====\n\n", g_U, have_imx ? ", imatrix" : "",
           g_learn_mode == 1 ? "vmax" : "enc");
    print_table("learned:", T);
    print_table("baseline (T-base):", T_cur);

    // usage histogram of the learned table
    {
        std::vector<std::vector<int64_t>> part(g_nth, std::vector<int64_t>(64, 0));
        parallel_for(nsub, [&](int tid, int64_t a, int64_t b) {
            for (int64_t s = a; s < b; s++) {
                const float * e = &E[s * 64];
                int bc = T[0];
                for (int k = 1; k < 16; k++) if (e[T[k]] < e[bc]) bc = T[k];
                part[tid][bc]++;
            }
        });
        std::vector<int> S(T);
        std::sort(S.begin(), S.end());
        printf("usage histogram:\n");
        for (int k = 0; k < 16; k++) {
            int64_t n = 0;
            for (auto & p : part) n += p[S[k]];
            printf("  (pw=%d, nw=%d)  %8lld  (%5.2f%%)\n", 1 + (S[k] & 7), 1 + (S[k] >> 3),
                   (long long) n, 100.0 * n / (double) nsub);
        }
        printf("\n");
    }

    // per-matrix comparison
    printf("%-42s %12s %12s %8s\n", "tensor", "cur relSSE", "new relSSE", "delta");
    double per_cur = 0.0, per_new = 0.0;
    for (const Slice & s : slices) {
        if (s.nsub == 0) continue;
        std::vector<float> sub_e(E.begin() + s.sub0 * 64, E.begin() + (s.sub0 + s.nsub) * 64);
        const double oc = total_err(sub_e, T_cur);
        const double on = total_err(sub_e, T);
        per_cur += oc;
        per_new += on;
        printf("%-42s %12.6f %12.6f %+7.2f%%\n", s.name.c_str(), oc, on, 100.0 * (on / oc - 1.0));
    }

    printf("\nobjective (sum of per-matrix relSSE over sampled subblocks):\n");
    printf("  baseline (T-base)  : %.6f\n", obj_cur);
    printf("  learned            : %.6f  (%+.2f%% vs current)\n", obj_learned, 100.0 * (obj_learned / obj_cur - 1.0));
    printf("  oracle (all 64)    : %.6f  (learned is %.2fx oracle)\n", obj_oracle, obj_learned / obj_oracle);
    (void) per_cur; (void) per_new; (void) live; (void) blocks_done;

    return 0;
}
