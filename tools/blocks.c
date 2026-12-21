/* Writes random blocks of every weight format and colibri's decoding of them, for tests/kernels.rs:
 *   cc -O2 -w -I<colibri>/c tools/blocks.c -lm -o blocks && ./blocks > tests/golden/blocks.bin
 * Per type: u32 type, 4096 values in blocks, then their floats. */
#include <stdio.h>
#include <stdlib.h>
#include "ggml_quants.h"

/* where a block has fp16 scales; no infinite ones: an exponent bit is cleared */
static int scales(int t, int *at) {
    switch (t) {
    case GQ_Q2_K: at[0] = 81; at[1] = 83; return 2;
    case GQ_Q3_K: at[0] = 109; return 1;
    case GQ_Q6_K: at[0] = 209; return 1;
    case GQ_Q4_K: case GQ_Q5_K: case GQ_Q4_1: case GQ_Q5_1: at[0] = 1; at[1] = 3; return 2;
    case GQ_IQ1_M: at[0] = 55; return 1;
    case GQ_TQ1_0: at[0] = 53; return 1;
    case GQ_TQ2_0: at[0] = 65; return 1;
    case GQ_F16: at[0] = 1; return 1;
    case GQ_F32: case GQ_BF16: case GQ_MXFP4: case GQ_NVFP4: return 0;
    default: at[0] = 1; return 1;
    }
}

int main(void) {
    static const int types[] = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 34, 35, 39, 40, 41, 42};
    uint32_t x = 2463534242u;
    for (int t = 0; t < 28; t++) {
        static uint8_t src[4096 * 4]; static float out[4096];
        const int bytes = GQ_TYPES[types[t]].bytes, n = 4096 / GQ_TYPES[types[t]].blck;
        for (int i = 0; i < n * bytes; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; src[i] = (uint8_t)(x >> 11); }
        int at[2], k = scales(types[t], at);
        for (int b = 0; b < n; b++) {
            for (int i = 0; i < k; i++) src[b * bytes + at[i]] &= 0xBF;
            if (types[t] == GQ_F32) src[b * bytes + 3] = src[b * bytes + 3] & 0x80 | 0x3E;   /* about 1 */
            if (types[t] == GQ_BF16) src[b * bytes + 1] = src[b * bytes + 1] & 0x80 | 0x3E;
            if (types[t] == GQ_MXFP4) src[b * bytes] = 100 + src[b * bytes] % 50;
        }
        if (gq_dequant_row(types[t], src, out, 4096)) return 1;
        const uint32_t ty = (uint32_t)types[t];
        fwrite(&ty, 4, 1, stdout); fwrite(src, 1, (size_t)n * bytes, stdout); fwrite(out, 4, 4096, stdout);
    }
    return 0;
}
