/* Writes src/grids.bin, the codebooks of ggml's i-quants, from colibri's copy of them:
 *   cc -O2 -w -I<colibri>/c tools/grids.c -o grids && ./grids > src/grids.bin */
#include <stdio.h>
#include "ggml_grids.h"
#define W(t) fwrite(t, 1, sizeof t, stdout)
int main(void) {
    W(GGML_IQ2XXS_GRID); W(GGML_IQ2XS_GRID); W(GGML_IQ2S_GRID); W(GGML_IQ3XXS_GRID); W(GGML_IQ3S_GRID);
    W(GGML_IQ1S_GRID); W(GGML_KSIGNS_IQ2XS);
    return 0;
}
