// pokka_rng.h -- the Pokka runtime's per-frame noise RNG, bit-compatible with
// bgub/pokka rust/pokka-core/src/sampling.rs (MLX-keyed Threefry2x32-20 + Giles 2010 inverse erf).
//
// The upstream engine draws frame k's flow noise with SimpleRng(seed).fill_normal(noise[32], sqrt(temp))
// once per frame (default seed 470, chunk i of a long text uses seed + i). Porting it exactly makes
// a seeded CrispASR synthesis use the same noise as `pokka` / `pokka._native` for the same seed.
// Known-answer test: tests/test-pokka-rng.cpp (values from sampling.rs `matches_mlx_seed_470`).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pokka_rng {

inline uint32_t rotl32(uint32_t v, uint32_t r) {
    return (v << r) | (v >> (32u - r));
}

// Threefry2x32-20 with a key injection after every four rounds (sampling.rs `threefry`).
inline void threefry(const uint32_t key[2], uint32_t left, uint32_t right, uint32_t out[2]) {
    static const uint32_t ROT[8] = {13, 15, 26, 6, 17, 29, 16, 24};
    const uint32_t a = key[0], b = key[1];
    const uint32_t keys[3] = {a, b, a ^ b ^ 0x1bd11bdau};
    uint32_t x = left + a, y = right + b;
    for (uint32_t i = 0; i < 20; i++) {
        x = x + y;
        y = rotl32(y, ROT[i % 8]) ^ x;
        if (i % 4 == 3) {
            uint32_t step = i / 4 + 1;
            x = x + keys[step % 3];
            y = y + keys[(step + 1) % 3] + step;
        }
    }
    out[0] = x;
    out[1] = y;
}

// Uniform over (-1, 1) then the single-precision inverse-erf of Giles (2010) (sampling.rs `normal`).
inline float normal_from_bits(uint32_t bits) {
    uint32_t one_bits;
    float one = 1.0f;
    std::memcpy(&one_bits, &one, 4);
    uint32_t edge_bits = one_bits - 1;
    float edge;
    std::memcpy(&edge, &edge_bits, 4);
    float x = std::min((float)bits * (2.0f / 4294967296.0f) - edge, edge);
    float w = -std::log((1.0f - x) * (1.0f + x));
    float t;
    const float* coeffs;
    static const float C1[9] = {2.8102264e-8f, 3.4327394e-7f,  -3.5233877e-6f, -4.3915065e-6f, 0.00021858087f,
                                -0.001253725f, -0.0041776816f, 0.24664073f,    1.5014094f};
    static const float C2[9] = {-0.00020021426f, 0.00010095056f, 0.0013493432f, -0.0036734284f, 0.0057395087f,
                                -0.0076224613f,  0.009438871f,   1.001674f,     2.8329768f};
    if (w < 5.0f) {
        t = w - 2.5f;
        coeffs = C1;
    } else {
        t = std::sqrt(w) - 3.0f;
        coeffs = C2;
    }
    float p = 0.0f;
    for (int i = 0; i < 9; i++) {
        p = std::fma(p, t, coeffs[i]); // Rust f32::mul_add: one rounding
    }
    return 1.41421356237309504880f * (p * x);
}

struct SimpleRng {
    uint32_t key[2];
    explicit SimpleRng(uint64_t seed) {
        key[0] = (uint32_t)(seed >> 32);
        key[1] = (uint32_t)seed;
    }
    // dst[0..n) ~ N(0, std^2); advances the key once (one call per frame).
    void fill_normal(float* dst, size_t n, float std_) {
        uint32_t ac[2], bd[2];
        threefry(key, 0, 2, ac);
        threefry(key, 1, 3, bd);
        key[0] = ac[0];
        key[1] = bd[0];
        const uint32_t sub[2] = {ac[1], bd[1]};
        const size_t half = (n + 1) / 2;
        const size_t nright = n - half;
        for (size_t i = 0; i < half; i++) {
            uint32_t xy[2];
            threefry(sub, (uint32_t)i, i < nright ? (uint32_t)(i + half) : 0u, xy);
            dst[i] = normal_from_bits(xy[0]) * std_;
            if (i < nright) {
                dst[half + i] = normal_from_bits(xy[1]) * std_;
            }
        }
    }
};

} // namespace pokka_rng
