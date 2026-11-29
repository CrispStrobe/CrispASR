// Standalone arithmetic test. Compile with Clang and include the CPU- and Hexagon-patched ggml src directory.
#include "ggml-hexagon/htp/hvx-tq1-g128.h"

#include <stdio.h>
#include <string.h>

static const float weight_scales[] = { 0x1p-1f, 0x1p2f, 0x1p-24f, 0.0f };
static const uint16_t weight_scale_bits[] = { 0x3800, 0x4400, 0x0001, 0x0000 };

static uint8_t encode(unsigned code) {
    return (code * 256u + 242u) / 243u;
}

static void make_weights(block_tq1_g128 * block, int8_t * dense, unsigned seed, unsigned scale_offset) {
    for (unsigned g = 0; g < 2; ++g) {
        int8_t * group = dense + g * QK_TQ1_G128;
        block->d[g] = weight_scale_bits[(g + scale_offset) % 4];
        for (unsigned i = 0; i < 24; ++i) {
            unsigned code = (seed + 17 * g + 13 * i) % 243;
            block->qs[g * 24 + i] = encode(code);
            for (int n = 4; n >= 0; --n) {
                const unsigned lane = i < 16 ? i + 16 * n : 80 + (i - 16) + 8 * n;
                group[lane] = (int) (code % 3) - 1;
                code /= 3;
            }
        }
        for (unsigned i = 0; i < 2; ++i) {
            unsigned code = (seed + 7 * g + 29 * i) % 81;
            block->qh[g * 2 + i] = encode(code * 3);
            for (int n = 3; n >= 0; --n) {
                group[120 + i + 2 * n] = (int) (code % 3) - 1;
                code /= 3;
            }
        }
    }
}

static int test_every_packed_digit(void) {
    _Alignas(128) block_tq1_g128 weight;
    _Alignas(128) block_q8_K activation = { .d = -0x1p-3f };
    int8_t dense[QK_K];

    for (unsigned seed = 0; seed < 243; ++seed) {
        make_weights(&weight, dense, seed, 0);
        for (unsigned lane = 0; lane < QK_K; ++lane) {
            const int8_t value = lane % 2 ? INT8_MIN : INT8_MAX;
            activation.qs[lane] = value;
            const float want = dense[lane] * value * weight_scales[lane / QK_TQ1_G128] * activation.d;
            const float got = htp_hvx_vec_dot_tq1_g128_q8_k(&weight, &activation, 1);
            if (got != want) {
                fprintf(stderr, "code seed %u, lane %u: expected %g, got %g\n", seed, lane, want, got);
                return 1;
            }
            activation.qs[lane] = 0;
        }
    }
    return 0;
}

static int test_projection_rows(void) {
    enum { MAX_BLOCKS = 4096 / QK_K };
    _Alignas(128) block_tq1_g128 weights[MAX_BLOCKS + 1];
    _Alignas(128) block_q8_K activations[MAX_BLOCKS + 1];
    const unsigned widths[] = { 1024, 4096 };

    // Second blocks have only their natural alignment. Do not assume alignment to a vector boundary.
    block_tq1_g128 * w = weights + 1;
    block_q8_K * a = activations + 1;
    memset(activations, 0, sizeof(activations));
    for (unsigned s = 0; s < 32; ++s) {
        float want = 0.0f;
        for (unsigned i = 0; i < MAX_BLOCKS; ++i) {
            int8_t dense[QK_K];
            const unsigned offset = (i + s) % 4;
            make_weights(&w[i], dense, 23 * s + 97 * i, offset);
            a[i].d = i % 3 == 0 ? 0.0f : (i % 3 == 1 ? 0.25f : -0.5f);
            for (unsigned j = 0; j < QK_K; ++j) {
                a[i].qs[j] = (int) ((181 * (i + 71 * s) + 63 * j + j * j) % 256) - 128;
            }
            float blk = 0.0f;
            for (unsigned g = 0; g < 2; ++g) {
                int sum = 0;
                for (unsigned j = 0; j < QK_TQ1_G128; ++j) {
                    const unsigned lane = g * QK_TQ1_G128 + j;
                    sum += dense[lane] * a[i].qs[lane];
                }
                blk += sum * weight_scales[(g + offset) % 4];
            }
            want += blk * a[i].d;
            for (unsigned k = 0; k < sizeof(widths) / sizeof(*widths); ++k) {
                if ((i + 1) * QK_K == widths[k]) {
                    const float got = htp_hvx_vec_dot_tq1_g128_q8_k(w, a, i + 1);
                    if (got != want) {
                        fprintf(stderr, "row seed %u, K=%u: expected %g, got %g\n", s, widths[k], want, got);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

static int test_finite_weight_scales(void) {
    block_tq1_g128 weight;
    block_q8_K activation = { .d = 1.0f };
    int8_t dense[QK_K];
    make_weights(&weight, dense, 242, 0);
    activation.qs[0] = dense[0];
    weight.d[1] = 0;
    for (unsigned bits = 0; bits <= UINT16_MAX; ++bits) {
        if ((bits & 0x7c00) == 0x7c00) {
            continue; // ggml rejects non-finite weight scales.
        }
        weight.d[0] = bits;
#ifdef __hexagon__
        // The freestanding guest has no half-conversion library. Derive the finite value from its significand and an exact power of two.
        const unsigned exponent = (bits >> 10) & 31;
        const unsigned significand = (bits & 1023) + (exponent ? 1024 : 0);
        const uint32_t factor_bits = (102u + (exponent ? exponent : 1u)) << 23;
        const float want = (bits & 0x8000 ? -(float) significand : (float) significand) *
                           __builtin_bit_cast(float, factor_bits);
#else
        const float want = (float) __builtin_bit_cast(_Float16, weight.d[0]);
#endif
        const float got = htp_hvx_vec_dot_tq1_g128_q8_k(&weight, &activation, 1);
        if (got != want) {
            fprintf(stderr, "scale 0x%04x: expected %g, got %g\n", bits, want, got);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    if (test_every_packed_digit() || test_projection_rows() || test_finite_weight_scales()) {
        return 1;
    }
    puts("Hexagon TQ1_G128/Q8_K exact oracle passed (62,208 one-hot, 64 dense rows, 63,488 finite scales)");
    return 0;
}
