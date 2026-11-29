#include "ggml-hexagon/htp/htp-tq1-g128-matmul.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition) do { if (!(condition)) { fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; } } while (0)

int main(void) {
    CHECK(htp_tq1_g128_projection(1024, 1024, 1));
    CHECK(htp_tq1_g128_projection(1024, 2048, 64));
    CHECK(htp_tq1_g128_projection(1024, 4096, 65));
    CHECK(htp_tq1_g128_projection(4096, 1024, 64));
    CHECK(!htp_tq1_g128_projection(4096, 4096, 64));
    CHECK(!htp_tq1_g128_projection(1024, 1024, 0));
    CHECK(!htp_tq1_g128_projection(1024, 1024, UINT32_MAX));
    CHECK(htp_tq1_g128_chunk_rows(4096, 100, 37376) == 8);
    CHECK(htp_tq1_g128_chunk_rows(4096, 100, 37375) == 7);
    CHECK(htp_tq1_g128_chunk_rows(4096, 100, 4671) == 0);

    enum { K = 1024, N = 1024, M = 3, BLOCKS = K / QK_K };
    static block_tq1_g128 weights[N * BLOCKS];
    static block_q8_K q8[M * BLOCKS];
    static float input[M * K];
    static float output[M * N];
    for (unsigned m = 0; m < M; ++m) {
        for (unsigned k = 0; k < K; ++k) {
            input[m * K + k] = m == 0 ? 0.0f : (m == 1 ? 4.0f : -2.0f);
        }
        CHECK(htp_tq1_g128_quantize(input + m * K, q8 + m * BLOCKS, BLOCKS));
    }
    CHECK(q8[0].d == 0.0f);
    CHECK(q8[BLOCKS].qs[0] == -127 && q8[BLOCKS].d < 0);
    CHECK(q8[2 * BLOCKS].qs[0] == -127 && q8[2 * BLOCKS].d > 0);

    for (unsigned n = 0; n < N; ++n) {
        for (unsigned b = 0; b < BLOCKS; ++b) {
            block_tq1_g128 * w = weights + n * BLOCKS + b;
            w->d[0] = 0x3c00;
            w->d[1] = 0x3800;
            // Packed codes 242 and 240 encode all +1 trits; both fields zero encodes all -1.
            if (n % 2 == 0) {
                for (unsigned i = 0; i < sizeof(w->qs); ++i) {
                    w->qs[i] = 255;
                }
                for (unsigned i = 0; i < sizeof(w->qh); ++i) {
                    w->qh[i] = 253;
                }
            }
        }
    }
    const struct htp_tq1_g128_job job = { weights, q8, output, BLOCKS, N, M };
    for (unsigned i = 0; i < 3; ++i) {
        htp_tq1_g128_compute(&job, 3, i);
    }
    for (unsigned n = 0; n < N; ++n) {
        const float sign = n % 2 == 0 ? 1.0f : -1.0f;
        CHECK(output[n] == 0.0f);
        CHECK(output[N + n] == sign * 3072.0f);
        CHECK(output[2 * N + n] == -sign * 1536.0f);
    }
    input[0] = __builtin_bit_cast(float, UINT32_C(0x7f800000));
    CHECK(!htp_tq1_g128_quantize(input, q8, BLOCKS));
    puts("Hexagon packed runtime arithmetic, chunk bounds, and three-worker partition passed");
    return 0;
}
