#include "ggml-hexagon/htp/htp-tq1-g128-matmul.h"

#include <stdio.h>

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
    // Load the budget at runtime so a failing cap check still reaches the guest.
    static const volatile size_t scratch_for_nine_rows = 9 * 4672;
    CHECK(htp_tq1_g128_chunk_rows(4096, 9, scratch_for_nine_rows) == 8);

    enum { K = 1024, N = 1024, M = 9, CHUNK = 8, BLOCKS = K / QK_K };
    const float input_values[M] = { 127, -254, 254, -127, 63.5f, -63.5f, 508, 0, 0 };
    const float mixed_lanes[] = { 127, -64, 2.5f, -3.5f };
    const int8_t mixed_q8[] = { -127, 64, -2, 4 };
    // Each of the two scale groups contributes 512 values across the four blocks. The mixed row sums to 128 * (127 - 64 + 2 - 4).
    const float group_sums[M] = { 65024, -130048, 130048, -65024, 32512, -32512, 260096, 7808, 0 };
    const unsigned worker_endpoints[] = { 0, 320, 672, N };
    const float untouched = -1000000.0f;
    static block_tq1_g128 weights[N * BLOCKS];
    static block_q8_K q8[CHUNK * BLOCKS];
    static float input[K];
    static float output[CHUNK * N];

    for (unsigned n = 0; n < N; ++n) {
        for (unsigned b = 0; b < BLOCKS; ++b) {
            block_tq1_g128 * w = weights + n * BLOCKS + b;
            w->d[0] = 0x3c00 + n; // Each weight row has a distinct FP16 scale of 1 + n/1024.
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
    const unsigned chunk = htp_tq1_g128_chunk_rows(K, M, sizeof(q8));
    CHECK(chunk == CHUNK);
    for (unsigned first = 0; first < M; first += chunk) {
        const unsigned count = M - first < chunk ? M - first : chunk;
        for (unsigned m = 0; m < count; ++m) {
            const unsigned row = first + m;
            for (unsigned k = 0; k < K; ++k) {
                input[k] = row == CHUNK - 1 ? mixed_lanes[k % 4] : input_values[row];
            }
            CHECK(htp_tq1_g128_quantize(input, q8 + m * BLOCKS, BLOCKS));
        }
        if (first == 0) {
            CHECK(q8[0].qs[0] == -127 && q8[0].d == -1.0f);
            CHECK(q8[BLOCKS].qs[0] == -127 && q8[BLOCKS].d == 2.0f);
            for (unsigned b = 0; b < BLOCKS; ++b) {
                const block_q8_K * mixed = q8 + (CHUNK - 1) * BLOCKS + b;
                CHECK(mixed->d == -1.0f);
                for (unsigned k = 0; k < QK_K; ++k) {
                    CHECK(mixed->qs[k] == mixed_q8[k % 4]);
                }
            }
        } else {
            // The zero tail overwrites scratch previously used by a nonzero row.
            for (unsigned b = 0; b < BLOCKS; ++b) {
                CHECK(q8[b].d == 0.0f);
            }
        }
        const struct htp_tq1_g128_job job = { weights, q8, output, BLOCKS, N, count };
        for (unsigned i = 0; i < 3; ++i) {
            for (unsigned j = 0; j < CHUNK * N; ++j) {
                output[j] = untouched;
            }
            htp_tq1_g128_compute(&job, 3, i);
            for (unsigned m = 0; m < CHUNK; ++m) {
                for (unsigned n = 0; n < N; ++n) {
                    const bool owns = m < count && n >= worker_endpoints[i] && n < worker_endpoints[i + 1];
                    const float sign = n % 2 == 0 ? 1.0f : -1.0f;
                    const float expected = owns ? sign * group_sums[first + m] * (1.5f + n * 0x1p-10f) : untouched;
                    CHECK(output[m * N + n] == expected);
                }
            }
        }
    }
    input[0] = __builtin_bit_cast(float, UINT32_C(0x7f800000));
    CHECK(!htp_tq1_g128_quantize(input, q8, BLOCKS));
    puts("Hexagon packed runtime arithmetic, 8+1 activation chunks, and three-worker partition passed");
    return 0;
}
