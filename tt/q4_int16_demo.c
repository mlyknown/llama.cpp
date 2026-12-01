// Demo: why the learned table (pw up to 8) forces Q4_R's x86 gemm off the
// u8-biased maddubs path and onto int16 pmaddwd.
//
// The gemm path pre-decodes quantized weights into integer tiles:
//     v = q*step - 15*nw      q in [0,15], step = pw+nw
// Old table (pw,nw <= 4) gives v in [-60, +60].
// Learned table (pw up to 8) gives v in [-120, +120].
//
// Three candidate encodings for the tile bytes:
//   A) u8, bias +64:  byte = v + 64   (the old v4b trick)
//   B) u8, bias +128: byte = v + 128
//   C) int16, no bias (the only survivor)
//
// Build & run (x86_64; AVX2 section requires it, scalar facts are portable):
//   clang -O2 -arch x86_64 -o /tmp/q4demo tt/q4_int16_demo.c
//   arch -x86_64 /tmp/q4demo          # on Apple Silicon, via Rosetta

#include <immintrin.h>
#include <stdio.h>
#include <stdint.h>

static int16_t sat16(int32_t x) { // pmaddubsw saturates the pair sum to int16
    return x > 32767 ? 32767 : (x < -32768 ? -32768 : (int16_t) x);
}

int main(void) {
    puts("=== Q4_R tile encoding: old table [-60,+60] vs learned table [-120,+120] ===\n");

    // --- Path A: u8 tile with +64 bias (the v4b trick) ---
    puts("A) u8 + 64 bias (old v4b path)");
    int v_old_min = -60, v_old_max = 60;
    printf("   old table:    byte range [%d, %d]  -> fits u8, no clipping\n",
           v_old_min + 64, v_old_max + 64);
    printf("   maddubs pair worst case: 124*127*2 = %d <= 32767 -> no saturation\n\n",
           124 * 127 * 2);

    int v_new_min = -120, v_new_max = 120;
    int b_new_min = v_new_min + 64, b_new_max = v_new_max + 64;
    printf("   learned:      byte range [%d, %d]\n", b_new_min, b_new_max);
    if (b_new_min < 0) {
        uint8_t clipped = (uint8_t) (b_new_min < 0 ? 0 : b_new_min); // packus
        printf("   -> v = -120 encodes as %d + 64 = %d, packus clips to byte %u\n",
               v_new_min, b_new_min, clipped);
        printf("   -> decodes back to %d - 64 = %d  (ERROR = %d)\n",
               clipped, clipped - 64, (clipped - 64) - v_new_min);
    }

    // --- Path B: u8 tile with +128 bias ---
    puts("\nB) u8 + 128 bias");
    b_new_min = v_new_min + 128; b_new_max = v_new_max + 128;
    printf("   learned:      byte range [%d, %d] -> fits u8, no clipping\n",
           b_new_min, b_new_max);
    int pair = sat16(248 * 127 + 248 * 127); // worst-case maddubs pair sum
    printf("   maddubs pair worst case: 248*127*2 = %d -> saturates to %d (ERROR = %d)\n",
           248 * 127 * 2, pair, 248 * 127 * 2 - pair);
    puts("   -> both u8 paths mathematically dead for +-120");

    // --- Path C: int16, no bias ---
    puts("\nC) int16 tile, pmaddwd");
    puts("   range [-120, +120] fits trivially, pair sums in int32 -> exact");
    puts("   cost: 2 bytes per value (tile bandwidth x2)");

    // --- AVX2 section: show the actual instructions corrupting the data ---
#if defined(__AVX2__)
    puts("\n=== AVX2 proof: same numbers through the real instructions ===");
    // tile bytes from a -120..0 subblock, bias 64: [-56, ...] goes negative
    int16_t vals[16] = {-120,-105,-90,-75,-60,-45,-30,-15, 0, 15, 30, 45, 60, 75, 90, 105};
    uint8_t bytes[16];
    for (int i = 0; i < 16; i++) {
        int b = vals[i] + 64;
        bytes[i] = (uint8_t) (b < 0 ? 0 : b);   // emulated packus
    }
    __m128i v8 = _mm_loadu_si128((const __m128i *) bytes);
    __m128i fixed = _mm_set1_epi16(-64);        // decode = byte + (-64)
    // decode = byte - 64
    __m128i dec = _mm_add_epi16(_mm_cvtepu8_epi16(v8), fixed);
    int16_t out[16];
    _mm_storeu_si128((__m128i *) out, dec);
    printf("   input : ");
    for (int i = 0; i < 8; i++) printf("%6d", vals[i]);
    printf("\n   decoded: ");
    for (int i = 0; i < 8; i++) printf("%6d", out[i]);
    printf("\n   -> first value %d became %d (packus clipped %d to 0)\n",
           vals[0], out[0], vals[0] + 64);

    // maddubs saturation with +128 bias, worst-case activations
    uint8_t w8[32]; int8_t a8[32];
    for (int i = 0; i < 32; i++) { w8[i] = 248; a8[i] = 127; }
    __m256i acc = _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *) w8),
                                       _mm256_loadu_si256((const __m256i *) a8));
    int16_t p[16];
    _mm256_storeu_si256((__m256i *) p, acc);
    printf("   maddubs(248, 127, 127) -> %d, exact would be %d\n", p[0], 248 * 127 * 2);

    // int16 path: exact
    int16_t w16[16] = {0}, a16[16] = {0};
    for (int i = 0; i < 16; i++) { w16[i] = 120; a16[i] = 127; }
    __m256i t = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) w16),
                                  _mm256_loadu_si256((const __m256i *) a16));
    int32_t q[8];
    _mm256_storeu_si256((__m256i *) q, t);
    printf("   pmaddwd(120, 127, 127) -> %d, exact %d\n", q[0], 120 * 127 + 120 * 127);
#endif

    puts("\n=== Empirical consequence (EPYC 7T83, Qwen3-4B Q4_R, pp512) ===");
    puts("   R-last (u8 maddubs):    ~456 t/s");
    puts("   RT     (int16 pmaddwd): ~357 t/s   -> -21%");
    puts("   tg128/gemv unaffected: no predecoded tiles on that path");
    return 0;
}
