// RT scale search probe: does the RT optimum move below the production grid,
// and does grid widening recover what a center shift would?
//
// On real bf16 tensors, compares:
//   - fixed R table (pw,nw in [1,4]) vs learned RT table (pw,nw in [1,8], kui.wang's global table)
//   - oracle exhaustive E5M3 scan vs the production 3-stage search, 4 knob combos:
//     center amax/(4U) vs amax/(8U)  x  narrow grid [0.875,1.25] vs wide grid
//
// Metric: unweighted relative SSE (proxy for quality; KLD needs the full perplexity pipeline).
//
// Build (native, scalar only, no SIMD):
//   clang++ -O2 -std=c++17 -I ggml/include tt/rt_scale_probe.cpp \
//     -o build-native/bin/rt-scale-probe -L build-native/bin -lggml-base \
//     -Wl,-rpath,$PWD/build-native/bin
// Run:
//   ./build-native/bin/rt-scale-probe /path/to/Qwen3-4B-BF16.gguf

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// ===================== E5M3 (production semantics: all 256 codes valid, no NaN reserved) =====================

static float e5m3_tab[256];

static void e5m3_init(void) {
    for (int e = 0; e < 32; e++) {
        for (int m = 0; m < 8; m++) {
            e5m3_tab[e * 8 + m] = (float) ldexp(1.0 + m / 8.0, e - 16);
        }
    }
}

// nearest grid point, ties to the even mantissa (RNE, same as q_R_e5m3_encode_rne)
static int e5m3_encode_rne(double v) {
    int best = 0;
    double best_err = INFINITY;
    for (int i = 0; i < 256; i++) {
        const double err = std::fabs((double) e5m3_tab[i] - v);
        if (err < best_err || (err == best_err && (i & 1) == 0)) {
            best_err = err;
            best = i;
        }
    }
    return best;
}

static inline double round_half_even(double v) {
    const double fl = std::floor(v);
    if (v - fl == 0.5) {
        const long long k = (long long) fl;
        return (k % 2 == 0) ? fl : fl + 1.0;
    }
    return std::round(v);
}

// ===================== window tables =====================

// production R table: pw,nw in [1,4], code = 4*(pw-1) + (nw-1) nibble layout
static const int T_R_pw[16]  = {1, 1, 2, 2, 1, 3, 2, 3, 1, 4, 2, 4, 3, 3, 4, 4};
static const int T_R_nw[16]  = {1, 2, 1, 2, 3, 1, 3, 2, 4, 1, 4, 2, 3, 4, 3, 4};

// kui.wang's learned global table (two-digit = (pw,nw)), same nibble encoding
static const int T_RT_pw[16] = {1, 2, 3, 4, 8, 2, 5, 7, 3, 4, 6, 5, 4, 8, 4, 6};
static const int T_RT_nw[16] = {1, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 7, 7, 8, 8};

// ===================== block evaluation (faithful copy of q_R_eval_block, table-parameterized) =====================

// returns block SSE at scale d (original domain), fills winning code per subblock
static double eval_block(const double * xb, double d, int U, const int * pw, const int * nw, uint8_t * codes) {
    double sse_blk = 0.0;

    for (int is = 0; is < 16; is++) {
        double sub[8];
        double gmax = -INFINITY, gmin = INFINITY;
        for (int j = 0; j < 8; j++) {
            sub[j] = xb[is * 8 + j] / d;
            if (sub[j] > gmax) gmax = sub[j];
            if (sub[j] < gmin) gmin = sub[j];
        }
        const double mid = 0.5 * (gmax + gmin);

        double width[16], dist[16];
        bool usable[16];
        for (int c = 0; c < 16; c++) {
            const double hi =  (double) U * pw[c];
            const double lo = -(double) U * nw[c];
            width[c] = pw[c] + nw[c];
            const double tol = 0.5 * width[c];
            usable[c] = gmax <= hi + tol && gmin >= lo - tol;
            dist[c] = std::fabs(0.5 * (hi + lo) - mid);
        }
        int order[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        for (int r = 1; r < 16; r++) {
            const int c = order[r];
            int p = r - 1;
            while (p >= 0) {
                const int pc = order[p];
                const bool better =
                    (usable[c] && !usable[pc]) ||
                    (usable[c] == usable[pc] &&
                     (width[c] < width[pc] ||
                      (width[c] == width[pc] && dist[c] < dist[pc])));
                if (!better) break;
                order[p + 1] = order[p];
                p--;
            }
            order[p + 1] = c;
        }

        int best_code = order[0];
        double best_sse = INFINITY;
        for (int r = 0; r < 16; r++) {
            const int c = order[r];
            const double lo = -(double) U * nw[c];
            const double step = (double) (pw[c] + nw[c]);
            double sse = 0.0;
            for (int j = 0; j < 8; j++) {
                double u = round_half_even((sub[j] - lo) / step);
                if (u < 0.0) u = 0.0;
                if (u > (double) U) u = U;
                const double e = sub[j] - (lo + u * step);
                sse += e * e;
            }
            if (sse < best_sse) {
                best_sse = sse;
                best_code = c;
            }
        }

        codes[is] = (uint8_t) best_code;
        sse_blk += best_sse;
    }

    return sse_blk * d * d;
}

// ===================== oracle: exhaustive E5M3 scan over [amax/(16U), amax/U] =====================

struct search_result {
    double sse;
    double scale;
};

static search_result oracle_search(const double * xb, int U, const int * pw, const int * nw, double amax) {
    const double lo = amax / (16.0 * U);
    const double hi = amax / (1.0 * U);
    search_result best = {INFINITY, 0.0};
    uint8_t codes[16];
    for (int s = 0; s < 256; s++) {
        const double d = (double) e5m3_tab[s];
        if (d < lo || d > hi) continue;
        const double sse = eval_block(xb, d, U, pw, nw, codes);
        if (sse < best.sse) {
            best.sse = sse;
            best.scale = d;
        }
    }
    return best;
}

// ===================== production 3-stage search with knobs =====================

// grid: center d0, below multiplier 1 - k/below_step (k <= 64), above 1 + k/above_step (k <= 64)
struct grid_cfg {
    bool   center8;   // d0 = amax/(8U) instead of amax/(4U)
    double below_step; // 512 = production narrow (down to 0.875), 128 = wide (down to 0.5)
    double above_step; // 256 = production (up to 1.25), 64 = wide (up to 2.5)
};

static inline double mult_of(int j, const grid_cfg & g) {
    return j < 64 ? 1.0 - (64 - j) / g.below_step : 1.0 + (j - 64) / g.above_step;
}

static search_result staged_search(const double * xb, int U, const int * pw, const int * nw,
                                   double amax, const grid_cfg & g) {
    const double d0 = amax / (g.center8 ? 8.0 : 4.0) / (double) U * (double) U; // amax/(4U) or amax/(8U)
    const double base = amax / (g.center8 ? 8.0 * U : 4.0 * U);

    uint8_t scratch[16];
    uint8_t best_codes[16];
    double best_sse = INFINITY;
    double best_d = 0.0;

    auto eval_j = [&](int j) {
        const int s = e5m3_encode_rne(base * mult_of(j, g));
        return eval_block(xb, (double) e5m3_tab[s], U, pw, nw, scratch);
    };

    // stage 1: coarse j = 0, 4, ..., 128
    double coarse_sse[33];
    for (int ci = 0; ci < 33; ci++) {
        coarse_sse[ci] = eval_j(4 * ci);
    }
    int cpos = 0;
    for (int ci = 1; ci < 33; ci++) {
        if (coarse_sse[ci] < coarse_sse[cpos]) cpos = ci;
    }
    double masked[33];
    for (int ci = 0; ci < 33; ci++) masked[ci] = coarse_sse[ci];
    for (int off = -1; off <= 1; off++) {
        const int ci = cpos + off;
        if (ci >= 0 && ci < 33) masked[ci] = INFINITY;
    }
    int cpos2 = 0;
    for (int ci = 1; ci < 33; ci++) {
        if (masked[ci] < masked[cpos2]) cpos2 = ci;
    }

    // stage 2: two-track refine, radius 2 then 1
    int tj[2]  = {4 * cpos, 4 * cpos2};
    double ts[2] = {coarse_sse[cpos], coarse_sse[cpos2]};
    for (int t = 0; t < 2; t++) {
        for (int rad = 2; rad >= 1; rad--) {
            const int jl = tj[t] - rad < 0 ? 0 : tj[t] - rad;
            const int ju = tj[t] + rad > 128 ? 128 : tj[t] + rad;
            const double s_l = eval_j(jl);
            if (s_l < ts[t]) { ts[t] = s_l; tj[t] = jl; }
            const double s_u = eval_j(ju);
            if (s_u < ts[t]) { ts[t] = s_u; tj[t] = ju; }
        }
    }
    int bj = tj[0];
    double bsse = ts[0];
    if (ts[1] < ts[0]) { bj = tj[1]; bsse = ts[1]; }

    int cur_s = e5m3_encode_rne(base * mult_of(bj, g));
    double cur_d = (double) e5m3_tab[cur_s];
    best_sse = bsse;
    best_d = cur_d;
    eval_block(xb, cur_d, U, pw, nw, best_codes);

    // stage 3: LS rescale, up to 3 rounds
    for (int round = 0; round < 3; round++) {
        uint8_t cur_codes[16];
        eval_block(xb, cur_d, U, pw, nw, cur_codes);

        double zz = 0.0, xz = 0.0;
        for (int is = 0; is < 16; is++) {
            const int c = cur_codes[is];
            const double lo = -(double) U * nw[c];
            const double step = (double) (pw[c] + nw[c]);
            for (int j = 0; j < 8; j++) {
                double u = round_half_even((xb[is * 8 + j] / cur_d - lo) / step);
                if (u < 0.0) u = 0.0;
                if (u > (double) U) u = U;
                const double z = (u * step + lo) * cur_d;
                zz += z * z;
                xz += xb[is * 8 + j] * z;
            }
        }
        double dstar = zz > 0.0 ? xz / zz : cur_d;
        if (dstar < 1.0 / 65536.0) dstar = 1.0 / 65536.0;
        if (dstar > 61440.0) dstar = 61440.0;
        const int new_s = e5m3_encode_rne(dstar);
        if (new_s == cur_s) break;
        const double new_d = (double) e5m3_tab[new_s];
        uint8_t new_codes[16];
        const double new_sse = eval_block(xb, new_d, U, pw, nw, new_codes);
        if (new_sse < best_sse) {
            best_sse = new_sse;
            best_d = new_d;
            memcpy(best_codes, new_codes, sizeof(best_codes));
        }
        cur_s = new_s;
        cur_d = new_d;
    }

    return {best_sse, best_d};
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

// scalar sizes by GGUF type (values stored at natural size)
static int gguf_val_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;            // UINT8, INT8, BOOL
        case 2: case 3: return 2;                    // UINT16, INT16
        case 4: case 5: case 6: return 4;            // UINT32, INT32, FLOAT32
        case 10: case 11: case 12: return 8;         // UINT64, INT64, FLOAT64
    }
    return -1;
}

// skips a GGUF metadata value of the given type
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

struct cfg_row {
    const char * name;
    const int * pw;
    const int * nw;
    bool oracle;
    grid_cfg g;
};

int main(int argc, char ** argv) {
    const char * path = argc > 1 ? argv[1] : "/Users/limin.yang/Desktop/projects/rq4-models/Qwen3-4B-bf16.gguf";
    e5m3_init();

    gdir d;
    if (!gdir_open(d, path)) {
        fprintf(stderr, "failed to parse %s\n", path);
        return 1;
    }

    // select tensors: a spread of attention/ffn matrices across depths (type 1 = BF16)
    // match with .weight suffix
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
        fprintf(stderr, "no matching bf16 tensors, first 30 names:\n");
        for (size_t i = 0; i < d.tensors.size() && i < 30; i++) {
            fprintf(stderr, "  %s type=%u\n", d.tensors[i].name.c_str(), d.tensors[i].type);
        }
        return 1;
    }

    const grid_cfg N = {false, 512.0, 256.0}; // production: center 4U, [0.875, 1.25]
    const grid_cfg W4 = {false, 128.0, 256.0}; // center 4U, [0.5, 1.25]
    const grid_cfg N8 = {true, 512.0, 256.0};  // center 8U, [0.875, 1.25] of d8
    const grid_cfg W8 = {true, 512.0, 64.0};   // center 8U, [0.875, 2.5] of d8

    // aggregate stats per config
    struct acc {
        double sse = 0.0, energy = 0.0;
        long blocks = 0, below_edge = 0; // scale < 0.875 * d0_4U (old narrow grid lower edge)
        long hist[13] = {0}; // log2(scale/d0_4U) in [-3, 3] binned to 0.5 steps, index 0..12
    };

    auto record = [](acc & a, double sse, double scale, double d04) {
        a.sse += sse;
        a.blocks++;
        const double ratio = scale / d04;
        if (ratio < 0.875) a.below_edge++;
        const int bin = (int) std::lround(2.0 * std::log2(std::max(ratio, 1e-9)));
        const int idx = bin + 6; // log2 in [-3, 3] -> [0, 12]
        if (idx >= 0 && idx < 13) a.hist[idx]++;
        else if (idx < 0) a.hist[0]++;
        else a.hist[12]++;
    };

    // Q3 (U=7), Q4 (U=15), Q5 (U=31)
    const int Us[3] = {7, 15, 31};
    const char * Unames[3] = {"Q3", "Q4", "Q5"};
    acc a_R_oracle, a_R_prod, a_RT_oracle, a_RT_C4N, a_RT_C4W, a_RT_C8N, a_RT_C8W;
    for (int ui = 0; ui < 3; ui++) {
    const int U = Us[ui];
    acc u_R_oracle, u_R_prod, u_RT_oracle, u_RT_C4N, u_RT_C4W, u_RT_C8N, u_RT_C8W;

    for (const gtensor * tp : sel) {
        const gtensor & t = *tp;
        const char * name = t.name.c_str();
        const int64_t ne0 = t.ne[0], ne1 = t.ne[1];
        if (ne0 % 128 != 0 || ne1 < 16) continue;

        // sample rows, cap total blocks at 2400 per tensor
        int nrows = (int) std::min<int64_t>(ne1, 2400 / (ne0 / 128));
        if (nrows < 8) nrows = (int) std::min<int64_t>(ne1, 8);
        std::vector<int64_t> rows;
        for (int r = 0; r < nrows; r++) {
            rows.push_back((int64_t) ((double) r * ne1 / nrows));
        }
        const std::vector<float> data = read_bf16_rows(d, t, rows);
        const int nb = (int) (ne0 / 128);

        std::vector<double> xb(128);
        for (size_t r = 0; r < rows.size(); r++) {
            for (int b = 0; b < nb; b++) {
                double amax = 0.0, energy = 0.0;
                for (int j = 0; j < 128; j++) {
                    const double x = data[r * ne0 + b * 128 + j];
                    xb[j] = x;
                    amax = std::max(amax, std::fabs(x));
                    energy += x * x;
                }
                const double d04 = amax / (4.0 * U);
                if (amax == 0.0) continue;

                for (acc * a : {&u_R_oracle}) {
                    const search_result s = oracle_search(xb.data(), U, T_R_pw, T_R_nw, amax);
                    a->energy += energy; record(*a, s.sse, s.scale, d04);
                }
                for (acc * a : {&u_R_prod}) {
                    const search_result s = staged_search(xb.data(), U, T_R_pw, T_R_nw, amax, N);
                    a->energy += energy; record(*a, s.sse, s.scale, d04);
                }
                for (acc * a : {&u_RT_oracle}) {
                    const search_result s = oracle_search(xb.data(), U, T_RT_pw, T_RT_nw, amax);
                    a->energy += energy; record(*a, s.sse, s.scale, d04);
                }
                for (acc * a : {&u_RT_C4N}) {
                    const search_result s = staged_search(xb.data(), U, T_RT_pw, T_RT_nw, amax, N);
                    a->energy += energy; record(*a, s.sse, s.scale, d04);
                }
                for (acc * a : {&u_RT_C4W}) {
                    const search_result s = staged_search(xb.data(), U, T_RT_pw, T_RT_nw, amax, W4);
                    a->energy += energy; record(*a, s.sse, s.scale, d04);
                }
                for (acc * a : {&u_RT_C8N}) {
                    const search_result s = staged_search(xb.data(), U, T_RT_pw, T_RT_nw, amax, N8);
                    a->energy += energy; record(*a, s.sse, s.scale, d04);
                }
                for (acc * a : {&u_RT_C8W}) {
                    const search_result s = staged_search(xb.data(), U, T_RT_pw, T_RT_nw, amax, W8);
                    a->energy += energy; record(*a, s.sse, s.scale, d04);
                }
            }
        }

        fflush(stdout);
    }

    printf("\n===== %s aggregate over %ld blocks =====\n", Unames[ui], u_R_oracle.blocks);
    auto agg = [&](const char * tag, const acc & a) {
        printf("%-10s relSSE %8.2f  %%belowEdge %5.1f  scale hist:", tag, 1e6 * a.sse / a.energy, 100.0 * a.below_edge / a.blocks);
        for (int i = 0; i < 13; i++) {
            if (a.hist[i] == 0) continue;
            printf(" %+.1f:%4.1f%%", (i - 6) * 0.5, 100.0 * a.hist[i] / a.blocks);
        }
        printf("\n");
    };
    agg("R-oracle", u_R_oracle);
    agg("R-prod", u_R_prod);
    agg("RT-oracle", u_RT_oracle);
    agg("RT-C4N", u_RT_C4N);
    agg("RT-C4W", u_RT_C4W);
    agg("RT-C8N", u_RT_C8N);
    agg("RT-C8W", u_RT_C8W);
    fflush(stdout);

    a_R_oracle.sse += u_R_oracle.sse; a_R_oracle.energy += u_R_oracle.energy; a_R_oracle.blocks += u_R_oracle.blocks; a_R_oracle.below_edge += u_R_oracle.below_edge;
    a_R_prod.sse += u_R_prod.sse; a_R_prod.energy += u_R_prod.energy; a_R_prod.blocks += u_R_prod.blocks; a_R_prod.below_edge += u_R_prod.below_edge;
    a_RT_oracle.sse += u_RT_oracle.sse; a_RT_oracle.energy += u_RT_oracle.energy; a_RT_oracle.blocks += u_RT_oracle.blocks; a_RT_oracle.below_edge += u_RT_oracle.below_edge;
    a_RT_C4N.sse += u_RT_C4N.sse; a_RT_C4N.energy += u_RT_C4N.energy; a_RT_C4N.blocks += u_RT_C4N.blocks; a_RT_C4N.below_edge += u_RT_C4N.below_edge;
    a_RT_C4W.sse += u_RT_C4W.sse; a_RT_C4W.energy += u_RT_C4W.energy; a_RT_C4W.blocks += u_RT_C4W.blocks; a_RT_C4W.below_edge += u_RT_C4W.below_edge;
    a_RT_C8N.sse += u_RT_C8N.sse; a_RT_C8N.energy += u_RT_C8N.energy; a_RT_C8N.blocks += u_RT_C8N.blocks; a_RT_C8N.below_edge += u_RT_C8N.below_edge;
    a_RT_C8W.sse += u_RT_C8W.sse; a_RT_C8W.energy += u_RT_C8W.energy; a_RT_C8W.blocks += u_RT_C8W.blocks; a_RT_C8W.below_edge += u_RT_C8W.below_edge;
    }

    printf("\n===== all-level grand total over %ld blocks =====\n", a_R_oracle.blocks);
    auto aggt = [&](const char * tag, const acc & a) {
        printf("%-10s relSSE %8.2f  %%belowEdge %5.1f\n", tag, 1e6 * a.sse / a.energy, 100.0 * a.below_edge / a.blocks);
    };
    aggt("R-oracle", a_R_oracle);
    aggt("R-prod", a_R_prod);
    aggt("RT-oracle", a_RT_oracle);
    aggt("RT-C4N", a_RT_C4N);
    aggt("RT-C4W", a_RT_C4W);
    aggt("RT-C8N", a_RT_C8N);
    aggt("RT-C8W", a_RT_C8W);

    return 0;
}
