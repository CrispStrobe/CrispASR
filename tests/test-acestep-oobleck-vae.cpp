// test-acestep-oobleck-vae.cpp — Catch2 unit tests for ACE-Step 1.5 Turbo
// AutoencoderOobleck 1D Audio VAE decoder primitives (`core/crispasr_oobleck_vae.h`).

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/crispasr_oobleck_vae.h"

#include <cmath>
#include <vector>

using Catch::Approx;

namespace {

core_oobleck_vae::Snake1dParams make_snake(int ch, float alpha_val = 0.0f, float beta_val = 0.0f) {
    core_oobleck_vae::Snake1dParams p;
    p.alpha.assign((size_t)ch, alpha_val);
    p.beta.assign((size_t)ch, beta_val);
    p.logscale = true;
    return p;
}

core_oobleck_vae::Conv1dWeights make_conv1d(int oc, int ic, int k, float w_val, bool with_bias = true) {
    core_oobleck_vae::Conv1dWeights w;
    w.out_ch = oc;
    w.in_ch = ic;
    w.kernel = k;
    w.weight.assign((size_t)oc * (size_t)ic * (size_t)k, w_val);
    if (with_bias)
        w.bias.assign((size_t)oc, 0.0f);
    return w;
}

core_oobleck_vae::ConvTranspose1dWeights make_conv_t1d(int ic, int oc, int k, float w_val) {
    core_oobleck_vae::ConvTranspose1dWeights w;
    w.in_ch = ic;
    w.out_ch = oc;
    w.kernel = k;
    w.weight.assign((size_t)ic * (size_t)oc * (size_t)k, w_val);
    w.bias.assign((size_t)oc, 0.0f);
    return w;
}

} // namespace

TEST_CASE("ACE-Step Oobleck VAE: config hop and Snake1d logscale accuracy", "[unit][acestep-vae]") {
    core_oobleck_vae::OobleckVaeConfig full_cfg;
    REQUIRE(full_cfg.total_hop() == 1920);
    REQUIRE(full_cfg.sampling_rate == 48000);
    REQUIRE(full_cfg.upsampling_strides() == std::vector<int>({10, 6, 4, 4, 2}));

    core_oobleck_vae::Tensor1D x(2, 3);
    x.at(0, 0) = 0.0f;
    x.at(0, 1) = 0.5f;
    x.at(0, 2) = -1.0f;
    x.at(1, 0) = 1.0f;
    x.at(1, 1) = -0.25f;
    x.at(1, 2) = 0.75f;

    auto sp = make_snake(2, 0.2f, -0.3f);
    auto y = core_oobleck_vae::apply_snake1d(x, sp);
    const double a = std::exp(0.2);
    const double b = std::exp(-0.3);
    const double expected = 0.5 + (std::sin(a * 0.5) * std::sin(a * 0.5)) / (b + 1e-9);
    REQUIRE(y.at(0, 1) == Approx(expected).margin(1e-5));
    REQUIRE(y.at(0, 0) == Approx(0.0).margin(1e-6));
}

TEST_CASE("ACE-Step Oobleck VAE: mini end-to-end stereo decode, determinism, and cancellation", "[unit][acestep-vae]") {
    core_oobleck_vae::OobleckDecoderWeights dec;
    dec.cfg.audio_channels = 2;
    dec.cfg.sampling_rate = 48000;
    dec.cfg.decoder_input_channels = 4;
    dec.cfg.decoder_channels = 4;
    dec.cfg.channel_multiples = {1, 2};
    dec.cfg.downsampling_ratios = {2, 4}; // total hop = 8, upsample order = [4, 2]

    dec.conv1 = make_conv1d(8, 4, 7, 0.05f, true);

    // Block 0: stride=4, 8 -> 4
    core_oobleck_vae::DecoderBlockWeights b0;
    b0.stride = 4;
    b0.snake1 = make_snake(8);
    b0.conv_t1 = make_conv_t1d(8, 4, 8, 0.05f);
    b0.res_unit1 = {1, make_snake(4), make_conv1d(4, 4, 7, 0.02f), make_snake(4), make_conv1d(4, 4, 1, 0.02f)};
    b0.res_unit2 = {3, make_snake(4), make_conv1d(4, 4, 7, 0.02f), make_snake(4), make_conv1d(4, 4, 1, 0.02f)};
    b0.res_unit3 = {9, make_snake(4), make_conv1d(4, 4, 7, 0.02f), make_snake(4), make_conv1d(4, 4, 1, 0.02f)};
    dec.blocks.push_back(b0);

    // Block 1: stride=2, 4 -> 4
    core_oobleck_vae::DecoderBlockWeights b1;
    b1.stride = 2;
    b1.snake1 = make_snake(4);
    b1.conv_t1 = make_conv_t1d(4, 4, 4, 0.05f);
    b1.res_unit1 = {1, make_snake(4), make_conv1d(4, 4, 7, 0.02f), make_snake(4), make_conv1d(4, 4, 1, 0.02f)};
    b1.res_unit2 = {3, make_snake(4), make_conv1d(4, 4, 7, 0.02f), make_snake(4), make_conv1d(4, 4, 1, 0.02f)};
    b1.res_unit3 = {9, make_snake(4), make_conv1d(4, 4, 7, 0.02f), make_snake(4), make_conv1d(4, 4, 1, 0.02f)};
    dec.blocks.push_back(b1);

    dec.final_snake = make_snake(4);
    dec.conv2 = make_conv1d(2, 4, 7, 0.05f, false); // no bias

    core_oobleck_vae::Tensor1D lat(4, 5, 0.25f);
    auto out1 = core_oobleck_vae::decode_oobleck_latents(lat, dec);
    auto out2 = core_oobleck_vae::decode_oobleck_latents(lat, dec);

    REQUIRE(out1.channels == 2);
    REQUIRE(out1.length == 5 * 8); // T_lat * total_hop
    REQUIRE(out1.data == out2.data);
    for (float v : out1.data)
        REQUIRE(std::isfinite(v));

    auto cancelled = core_oobleck_vae::decode_oobleck_latents(lat, dec, []() { return true; });
    REQUIRE(cancelled.data.empty());
}
