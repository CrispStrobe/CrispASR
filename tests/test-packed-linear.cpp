// test-packed-linear — core_packed_linear (SIMD GEMV/GEMM of the gigaam
// decoder) against the plain scalar loop it replaces: bit-identical on every
// ISA the host has, any thread count, any column count, outputs that are not
// a multiple of the lane width, and the paired LSTM-gate form.
#include "core/packed_linear.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using core_packed_linear::Isa;
using core_packed_linear::PackedLinear;

void fill(std::vector<float>& v, std::uint32_t seed) {
    std::uint32_t s = seed * 2654435761u + 12345u;
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        x = static_cast<float>((s >> 8) & 0xFFFFFFu) / 8388608.0f - 1.0f;
    }
}

// The loops gigaam ran before the kernels (gemv_bias / the LSTM gate loop).
void reference(const float* w, const float* b, const float* x, int n_out, int n_in, float* y) {
    for (int o = 0; o < n_out; ++o) {
        float s = b[o];
        const float* row = w + static_cast<std::size_t>(o) * n_in;
        for (int k = 0; k < n_in; ++k)
            s += row[k] * x[k];
        y[o] = s;
    }
}

void reference_dual(const float* wa, const float* wb, const float* b, const float* x, const float* h, int n_out,
                    int n_in, float* y) {
    for (int o = 0; o < n_out; ++o) {
        float s = b[o];
        const float* ra = wa + static_cast<std::size_t>(o) * n_in;
        const float* rb = wb + static_cast<std::size_t>(o) * n_in;
        for (int k = 0; k < n_in; ++k)
            s += ra[k] * x[k] + rb[k] * h[k];
        y[o] = s;
    }
}

std::vector<Isa> host_isas() {
    std::vector<Isa> out = {Isa::scalar};
    for (Isa isa : {Isa::neon, Isa::avx2, Isa::avx512f})
        if (core_packed_linear::isa_available(isa))
            out.push_back(isa);
    return out;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

} // namespace

TEST_CASE("packed linear equals the scalar loop bit for bit", "[unit][core][packed_linear]") {
    // gigaam shapes (joint.out 4027x320 / 1025x320, joint.enc 320x1024,
    // LSTM 1280x320) plus small odd ones that leave partial lane blocks.
    const int shapes[][2] = {{4027, 320}, {1025, 320}, {320, 1024}, {1280, 320}, {37, 19}, {5, 3}, {16, 1}};
    for (const auto& sh : shapes) {
        const int n_out = sh[0], n_in = sh[1];
        std::vector<float> w(static_cast<std::size_t>(n_out) * n_in), b(n_out);
        fill(w, 7u + n_out);
        fill(b, 11u + n_in);
        for (int n_cols : {1, 2, 3, 5, 8, 13}) {
            std::vector<float> x(static_cast<std::size_t>(n_cols) * n_in);
            fill(x, 13u + n_cols);
            // zeros, as ReLU leaves them in the joint input
            for (std::size_t i = 0; i < x.size(); i += 5)
                x[i] = 0.0f;
            std::vector<float> want(static_cast<std::size_t>(n_cols) * n_out);
            for (int c = 0; c < n_cols; ++c)
                reference(w.data(), b.data(), x.data() + static_cast<std::size_t>(c) * n_in, n_out, n_in,
                          want.data() + static_cast<std::size_t>(c) * n_out);
            for (Isa isa : host_isas()) {
                PackedLinear L;
                REQUIRE(L.reset(w.data(), b.data(), n_out, n_in, isa));
                REQUIRE(L.isa == isa);
                for (int nt : {1, 3, 16}) {
                    // poison the output so a missed store shows up
                    std::vector<float> got(want.size(), std::numeric_limits<float>::quiet_NaN());
                    core_packed_linear::run(L, x.data(), n_in, n_cols, got.data(), n_out, nt);
                    INFO("shape " << n_out << "x" << n_in << " cols " << n_cols << " isa "
                                  << core_packed_linear::isa_name(isa) << " threads " << nt);
                    CHECK(same_bits(got, want));
                }
            }
        }
    }
}

TEST_CASE("packed linear leaves the row stride padding alone", "[unit][core][packed_linear]") {
    const int n_out = 21, n_in = 9, n_cols = 3, ldy = 32;
    std::vector<float> w(static_cast<std::size_t>(n_out) * n_in), b(n_out), x(static_cast<std::size_t>(n_cols) * n_in);
    fill(w, 1u);
    fill(b, 2u);
    fill(x, 3u);
    for (Isa isa : host_isas()) {
        PackedLinear L;
        REQUIRE(L.reset(w.data(), b.data(), n_out, n_in, isa));
        std::vector<float> y(static_cast<std::size_t>(n_cols) * ldy, 42.0f);
        core_packed_linear::run(L, x.data(), n_in, n_cols, y.data(), ldy, 1);
        for (int c = 0; c < n_cols; ++c)
            for (int o = n_out; o < ldy; ++o)
                CHECK(y[static_cast<std::size_t>(c) * ldy + o] == 42.0f);
    }
}

TEST_CASE("paired LSTM gate kernel equals the scalar loop bit for bit", "[unit][core][packed_linear]") {
    const int shapes[][2] = {{1280, 320}, {68, 17}, {4, 3}};
    for (const auto& sh : shapes) {
        const int n_out = sh[0], n_in = sh[1];
        std::vector<float> wa(static_cast<std::size_t>(n_out) * n_in), wb(wa.size()), b(n_out), x(n_in), h(n_in);
        fill(wa, 3u);
        fill(wb, 5u);
        fill(b, 7u);
        fill(x, 9u);
        fill(h, 17u);
        std::vector<float> want(n_out);
        reference_dual(wa.data(), wb.data(), b.data(), x.data(), h.data(), n_out, n_in, want.data());
        for (Isa isa : host_isas()) {
            PackedLinear A, B;
            REQUIRE(A.reset(wa.data(), b.data(), n_out, n_in, isa));
            REQUIRE(B.reset(wb.data(), nullptr, n_out, n_in, isa));
            for (int nt : {1, 4}) {
                std::vector<float> got(n_out, std::numeric_limits<float>::quiet_NaN());
                core_packed_linear::run_dual(A, B, x.data(), h.data(), got.data(), nt);
                INFO("shape " << n_out << "x" << n_in << " isa " << core_packed_linear::isa_name(isa) << " threads "
                              << nt);
                CHECK(same_bits(got, want));
            }
        }
    }
}

TEST_CASE("packed linear rejects bad shapes and falls back to scalar", "[unit][core][packed_linear]") {
    PackedLinear L;
    float w = 1.0f;
    CHECK_FALSE(L.reset(nullptr, nullptr, 4, 4));
    CHECK_FALSE(L.reset(&w, nullptr, 0, 1));
    CHECK_FALSE(L.reset(&w, nullptr, 1, 0));
    REQUIRE(L.reset(&w, nullptr, 1, 1, Isa::scalar));
    CHECK(L.rows() == L.w.data());
    CHECK(L.width == 1);
}
