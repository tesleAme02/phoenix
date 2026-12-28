// The products of kernels.rs on the GPU of an Apple chip, to the same bits.
//
// A SIMD group of 32 threads multiplies 8 NR weight rows by 8 NS activation rows. The sum of each 32
// values' scale x code x activation is an exact integer below 2^24, so the matrix unit can add it as
// floats, in any order; after it come the fused steps of `add_32`, in its order. They round as the
// CPU's do, as long as the compiler is told not to take shortcuts with floats.
//
// The groups go along the weight rows with 8 NS activation rows, which the GPU's cache holds, and then
// with the next ones: with more of them at once it would load them again for every weight row.
//
// Each thread holds two elements, side by side, of every 8 x 8 matrix in its registers. It makes its
// own of the factors right there and takes its own of the sums from there: through threadgroup memory,
// as the language has it, it takes a third more time. Where they are is not documented, so metal.rs
// tries the products before it trusts them.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

#define UNROLL _Pragma("clang loop unroll(full)")

// Values in a row. Fixed when the program is made ready, as distances that it does not know then take
// registers, and it is a quarter slower.
constant uint COLS [[function_constant(0)]];

constant ushort NR = 3, NS = 6;
constant uint BLOCKS = COLS / 256;

// Q4_K as `eights` leaves it. b: the blocks of eight rows; col: the first of the thread's two rows.
struct Q4K {
    typedef simdgroup_half8x8 Matrix;
    typedef half2 Factors;
    enum { SPAN = 1152 };
    float2 d, dmin, dm;
    half2 scale;

    void block(device const uchar *b, ushort col) {
        d = float2(*(device const half2 *)(b + 2 * col));
        dmin = -float2(*(device const half2 *)(b + 16 + 2 * col));
    }
    // 32 values from 32 k: a scale and a min of 6 bits
    void part(device const uchar *b, ushort col, ushort k) {
        device const uchar2 *q = (device const uchar2 *)(b + 32 + col);
        const ushort2 x = ushort2(q[4 * (k & 3)]), y = ushort2(q[4 * ((k & 3) + 4)]);
        ushort2 s = x & 63, m = y & 63;
        if (k >= 4) {
            const ushort2 z = ushort2(q[4 * (k + 4)]);
            s = (z & 15) | ((x >> 6) << 4);
            m = (z >> 4) | ((y >> 6) << 4);
        }
        scale = half2(s);
        dm = dmin * float2(m);
    }
    // value i of those 32, times its scale: below 1024, which a half holds
    Factors factors(device const uchar *b, ushort col, ushort k, ushort i) const {
        const uint2 c = *(device const uint2 *)(b + 128 + 256 * (k >> 1) + 32 * (i >> 2) + 4 * col);
        return half2(ushort2(c >> (8 * (i & 3) + 4 * (k & 1))) & 15) * scale;
    }
    float2 add(float2 acc, float2 sum, float a, device const float2 *offset) const {
        const float2 o = *offset;
        return fma(dm, o.x + o.y, fma(sum, d * a, acc));
    }
};

// Q6_K: a signed scale for each 16 values, and no min. Scale x code reaches 4096, too much for a half.
struct Q6K {
    typedef simdgroup_float8x8 Matrix;
    typedef float2 Factors;
    enum { SPAN = 1680 };
    float2 d;

    void block(device const uchar *b, ushort col) { d = float2(*(device const half2 *)(b + 1664 + 2 * col)); }
    void part(device const uchar *, ushort, ushort) {}
    Factors factors(device const uchar *b, ushort col, ushort k, ushort i) const {
        const uint2 low = *(device const uint2 *)(b + 32 * (16 * (k >> 2) + 8 * (k & 1) + (i >> 2)) + 4 * col);
        const uint2 high = *(device const uint2 *)(b + 1024 + 32 * (8 * (k >> 2) + (i >> 2)) + 4 * col);
        const ushort byte = 8 * (i & 3);
        const ushort2 c = (ushort2(low >> (byte + 2 * (k & 2))) & 15) | ((ushort2(high >> (byte + 2 * (k & 3))) & 3) << 4);
        const char2 scale = *(device const char2 *)(b + 1536 + 8 * (2 * k + (i >> 4)) + col);
        return float2((short2(c) - 32) * short2(scale));
    }
    float2 add(float2 acc, float2 sum, float a, device const float2 *) const { return fma(sum, d * a, acc); }
};

// y[s][r] = weight row r . activation row s, with the outputs of activation row s from `of` s
template <typename K>
[[kernel]] void product(device const uchar *w [[buffer(0)]],
                        device const char *codes [[buffer(1)]],
                        device const float2 *scale [[buffer(2)]],
                        device const float2 *offset [[buffer(3)]],
                        device float *y [[buffer(4)]],
                        constant uint &of [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const ushort row = ((lane >> 1) & 3) + 4 * (lane >> 4), col = 2 * (lane & 1) + 4 * ((lane >> 3) & 1);
    const uint r0 = group.y * 8 * NR, s0 = group.z * 8 * NS + row, stride = BLOCKS * 256, eight = BLOCKS * K::SPAN;
    device const uchar *b = w + group.y * NR * eight;
    // the thread's part of the first eight activation rows, and how far that of the next ones is
    device const char *a = codes + s0 * stride + col;
    device const float2 *as = scale + s0 * (stride / 32), *os = offset + s0 * (stride / 32);
    const uint next = 8 * stride, nexts = stride / 4;
    K weights[NR];
    float2 acc[NS * NR];
    UNROLL for (ushort i = 0; i < NS * NR; i++) acc[i] = 0;
    for (uint n = 0; n < BLOCKS; n++, b += K::SPAN) {
        UNROLL for (ushort j = 0; j < NR; j++) weights[j].block(b + j * eight, col);
        for (ushort k = 0; k < 8; k++, a += 32, as++, os++) {
            UNROLL for (ushort j = 0; j < NR; j++) weights[j].part(b + j * eight, col, k);
            simdgroup_float8x8 sums[NS * NR];
            UNROLL for (ushort e = 0; e < 4; e++) {
                simdgroup_half8x8 x[NS];
                typename K::Matrix f[NR];
                UNROLL for (ushort i = 0; i < NS; i++)
                    *(thread half2 *)&x[i] = half2(*(device const char2 *)(a + i * next + 8 * e));
                UNROLL for (ushort j = 0; j < NR; j++)
                    *(thread typename K::Factors *)&f[j] = weights[j].factors(b + j * eight, col, k, 8 * e + row);
                UNROLL for (ushort i = 0; i < NS * NR; i++) {
                    if (e == 0) simdgroup_multiply(sums[i], x[i / NR], f[i % NR]);
                    else simdgroup_multiply_accumulate(sums[i], x[i / NR], f[i % NR], sums[i]);
                }
            }
            UNROLL for (ushort i = 0; i < NS; i++) {
                UNROLL for (ushort j = 0; j < NR; j++) {
                    const float2 sum = *(thread float2 *)&sums[NR * i + j];
                    acc[NR * i + j] = weights[j].add(acc[NR * i + j], sum, as[i * nexts].x, os + i * nexts);
                }
            }
        }
    }
    UNROLL for (ushort i = 0; i < NS; i++) {
        UNROLL for (ushort j = 0; j < NR; j++)
            *(device packed_float2 *)(y + (s0 + 8 * i) * of + r0 + 8 * j + col) = acc[NR * i + j];
    }
}

typedef decltype(product<Q4K>) Product;
template [[host_name("q4k")]] [[kernel]] Product product<Q4K>;
template [[host_name("q6k")]] [[kernel]] Product product<Q6K>;

// W4a8, which `eight_whole` lays out: the sum over a whole row is an exact integer up to 2^24, so the
// matrix unit adds all of it, and the CPU's steps come after. sums[WR i + j], of the activation rows from
// 8 i on, a thread's part of them at `a`, with the eight weight rows at w[j].
constant ushort WR = 4;

static void add_whole(thread simdgroup_float8x8 *sums, thread device const uchar *const *w, device const char *a, ushort row,
                      ushort col) {
    UNROLL for (ushort i = 0; i < NS * WR; i++) sums[i] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint n = 0; n < COLS / 32; n++, a += 32) {
        UNROLL for (ushort e = 0; e < 4; e++) {
            const ushort v = 8 * e + row;
            simdgroup_half8x8 x[NS], f[WR];
            UNROLL for (ushort i = 0; i < NS; i++)
                *(thread half2 *)&x[i] = half2(*(device const char2 *)(a + i * 8 * COLS + 8 * e));
            UNROLL for (ushort j = 0; j < WR; j++) {
                // up to the top of an int, and down with its sign
                const int2 c = *(device const int2 *)(w[j] + 64 + 128 * n + 32 * ((v >> 2) & 3) + 4 * col);
                *(thread half2 *)&f[j] = half2((c << (28 - 8 * (v & 3) - 4 * (v >> 4))) >> 28);
            }
            UNROLL for (ushort i = 0; i < NS * WR; i++)
                simdgroup_multiply_accumulate(sums[i], x[i / WR], f[i % WR], sums[i]);
        }
    }
}

// The outputs that a thread's part of a sum gives, before their scale, which is number 9 of the head at `w`.
static float2 rounded(device const uchar *w, ushort col, thread const simdgroup_float8x8 &sum) {
    return clamp(rint(*(thread const float2 *)&sum * *(device const float2 *)(w + 4 * col)), -128, 127);
}
static float scale_of(device const uchar *w) { return ((device const float *)w)[9]; }

[[kernel]] void w4a8(device const uchar *w [[buffer(0)]],
                     device const char *codes [[buffer(1)]],
                     device float *y [[buffer(4)]],
                     constant uint &of [[buffer(5)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    const ushort row = ((lane >> 1) & 3) + 4 * (lane >> 4), col = 2 * (lane & 1) + 4 * ((lane >> 3) & 1);
    const uint r0 = group.y * 8 * WR, s0 = group.z * 8 * NS + row, eight = 64 + 4 * COLS;
    device const uchar *b[WR];
    UNROLL for (ushort j = 0; j < WR; j++) b[j] = w + (group.y * WR + j) * eight;
    simdgroup_float8x8 sums[NS * WR];
    add_whole(sums, b, codes + s0 * COLS + col, row, col);
    UNROLL for (ushort i = 0; i < NS * WR; i++)
        *(device packed_float2 *)(y + (s0 + 8 * (i / WR)) * of + r0 + 8 * (i % WR) + col) =
            rounded(b[i % WR], col, sums[i]) * scale_of(b[i % WR]);
}

// `kernels::gated` up to the codes that the last weights take, for 16 rows of gate and of up. Gate's
// outputs are one of 256, so their gelu comes in a table that the CPU made.
[[kernel]] void gated(device const uchar *gate [[buffer(0)]],
                      device const char *codes [[buffer(1)]],
                      device const uchar *up [[buffer(2)]],
                      constant float *gelu [[buffer(3)]],
                      device char *inner [[buffer(4)]],
                      constant uint &of [[buffer(5)]],
                      constant float &scale [[buffer(6)]],
                      uint3 group [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const ushort row = ((lane >> 1) & 3) + 4 * (lane >> 4), col = 2 * (lane & 1) + 4 * ((lane >> 3) & 1);
    const uint r0 = group.y * 16, s0 = group.z * 8 * NS + row, eight = 64 + 4 * COLS, at = 2 * group.y * eight;
    device const uchar *b[WR] = {gate + at, gate + at + eight, up + at, up + at + eight};
    simdgroup_float8x8 sums[NS * WR];
    add_whole(sums, b, codes + s0 * COLS + col, row, col);
    UNROLL for (ushort i = 0; i < NS; i++) {
        UNROLL for (ushort j = 0; j < 2; j++) {
            const int2 g = int2(rounded(b[j], col, sums[WR * i + j])) + 128;
            const float2 u = rounded(b[2 + j], col, sums[WR * i + 2 + j]) * scale_of(b[2 + j]);
            const float2 x = clamp(rint(float2(gelu[g.x], gelu[g.y]) * u / scale), -128, 127);
            *(device packed_char2 *)(inner + (s0 + 8 * i) * of + r0 + 8 * j + col) = packed_char2(char2(x));
        }
    }
}

// The same for weights of BF16 and rows of floats as they are: `dot`, which adds the products of every
// sixteenth value together, rounding each product and each sum, and then the sixteen sums. Each half of
// the 32 threads takes FR weight rows, and each thread of it one of the sums, of FS rows at once.
constant ushort FR = 6, FS = 8;

[[kernel]] void bf16(device const ushort *w [[buffer(0)]],
                     device const float *x [[buffer(1)]],
                     device float *y [[buffer(4)]],
                     constant uint &of [[buffer(5)]],
                     uint3 group [[threadgroup_position_in_grid]],
                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sums[2 * FR * FS][16];
    const uint r0 = group.y * 2 * FR, s0 = group.z * 8 * NS + group.x * FS, part = (lane >> 4) * FR, first = lane & 15;
    device const ushort *b = w + (r0 + part) * COLS + first;
    device const float *a = x + s0 * COLS + first;
    float acc[FS * FR];
    UNROLL for (ushort i = 0; i < FS * FR; i++) acc[i] = 0;
    for (uint n = 0; n < COLS / 16; n++, a += 16, b += 16) {
        float u[FS], v[FR];
        UNROLL for (ushort i = 0; i < FS; i++) u[i] = a[i * COLS];
        UNROLL for (ushort j = 0; j < FR; j++) v[j] = as_type<float>(uint(b[j * COLS]) << 16);
        UNROLL for (ushort i = 0; i < FS; i++) {
            UNROLL for (ushort j = 0; j < FR; j++) acc[FR * i + j] += u[i] * v[j];
        }
    }
    UNROLL for (ushort i = 0; i < FS; i++) {
        UNROLL for (ushort j = 0; j < FR; j++) sums[(part + j) * FS + i][first] = acc[FR * i + j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = lane; k < 2 * FR * FS; k += 32) {
        float sum = 0;
        UNROLL for (ushort i = 0; i < 16; i++) sum += sums[k][i];
        y[(s0 + k % FS) * of + r0 + k / FS] = sum;
    }
}
