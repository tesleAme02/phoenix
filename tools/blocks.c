/* Writes random K-quant blocks and colibri's decoding of them, for tests/kernels.rs:
 *   cc -O2 -I<colibri>/c tools/blocks.c -lm -o blocks && ./blocks > tests/golden/blocks.bin
 * Per type: u32 type, 16 blocks, then their 4096 floats. */
#include <stdio.h>
#include <stdlib.h>
#include "ggml_quants.h"

int main(void) {
    static const int types[] = {GQ_Q2_K, GQ_Q3_K, GQ_Q4_K, GQ_Q5_K, GQ_Q6_K};
    uint32_t x = 2463534242u;
    for (int t = 0; t < 5; t++) {
        uint8_t src[16 * 256]; float out[16 * 256];
        const int bytes = GQ_TYPES[types[t]].bytes;
        for (int i = 0; i < 16 * bytes; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; src[i] = (uint8_t)(x >> 11); }
        for (int b = 0; b < 16; b++)   /* no infinite scales: clear an exponent bit of every fp16 */
            switch (types[t]) {
            case GQ_Q2_K: src[b * bytes + 81] &= 0xBF; src[b * bytes + 83] &= 0xBF; break;
            case GQ_Q3_K: src[b * bytes + 109] &= 0xBF; break;
            case GQ_Q6_K: src[b * bytes + 209] &= 0xBF; break;
            default: src[b * bytes + 1] &= 0xBF; src[b * bytes + 3] &= 0xBF;
            }
        if (gq_dequant_row(types[t], src, out, 16 * 256)) return 1;
        const uint32_t ty = (uint32_t)types[t];
        fwrite(&ty, 4, 1, stdout); fwrite(src, 1, 16 * (size_t)bytes, stdout); fwrite(out, 4, 16 * 256, stdout);
    }
    return 0;
}
