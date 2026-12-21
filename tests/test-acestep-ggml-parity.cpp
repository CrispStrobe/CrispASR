// test-acestep-ggml-parity.cpp — End-to-end hermetic ggml test for
// `src/acestep_vae.{h,cpp}`:
//   1. Verifies the commercial-safe GenerativeAudio licence gate refuses
//      CC-BY-NC-4.0 and unaccepted MIT GGUFs before loading weights.
//   2. Decodes synthetic latents through the real ggml CPU backend and asserts
//      element-by-element numerical parity (< 1e-4) against the exact C++
//      reference `core_oobleck_vae::decode_oobleck_latents`.

#include <catch2/catch_test_macros.hpp>

#include "acestep_vae.h"
#include "core/crispasr_oobleck_vae.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct TensorEntry {
    std::string name;
    std::vector<uint64_t> ggml_dims; // ne0, ne1, ne2...
    std::vector<float> data;
};

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        b.push_back((uint8_t)((v >> (8 * i)) & 0xFFu));
}

void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        b.push_back((uint8_t)((v >> (8 * i)) & 0xFFu));
}

void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_u64(b, (uint64_t)s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void push_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v) {
    push_str(b, k);
    push_u32(b, 8u); // GGUF_TYPE_STRING
    push_str(b, v);
}

void push_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v) {
    push_str(b, k);
    push_u32(b, 4u); // GGUF_TYPE_UINT32
    push_u32(b, v);
}

void push_kv_u32_arr(std::vector<uint8_t>& b, const std::string& k, const std::vector<uint32_t>& vals) {
    push_str(b, k);
    push_u32(b, 9u); // GGUF_TYPE_ARRAY
    push_u32(b, 4u); // GGUF_TYPE_UINT32
    push_u64(b, (uint64_t)vals.size());
    for (uint32_t v : vals)
        push_u32(b, v);
}

bool write_mini_vae_gguf(const std::filesystem::path& path, const std::string& license_str,
                         const core_oobleck_vae::OobleckDecoderWeights& dec) {
    std::vector<TensorEntry> ts;
    auto add_1d = [&](const std::string& n, const std::vector<float>& v) {
        ts.push_back({n, {(uint64_t)v.size()}, v});
    };
    auto add_conv = [&](const std::string& p, const core_oobleck_vae::Conv1dWeights& c) {
        ts.push_back({p + ".weight", {(uint64_t)c.kernel, (uint64_t)c.in_ch, (uint64_t)c.out_ch}, c.weight});
        if (!c.bias.empty())
            add_1d(p + ".bias", c.bias);
    };
    auto add_convt = [&](const std::string& p, const core_oobleck_vae::ConvTranspose1dWeights& c) {
        ts.push_back({p + ".weight", {(uint64_t)c.kernel, (uint64_t)c.out_ch, (uint64_t)c.in_ch}, c.weight});
        if (!c.bias.empty())
            add_1d(p + ".bias", c.bias);
    };
    auto add_snake = [&](const std::string& p, const core_oobleck_vae::Snake1dParams& s) {
        ts.push_back({p + ".alpha", {1u, (uint64_t)s.alpha.size(), 1u}, s.alpha});
        ts.push_back({p + ".beta", {1u, (uint64_t)s.beta.size(), 1u}, s.beta});
    };

    add_conv("decoder.conv1", dec.conv1);
    for (size_t i = 0; i < dec.blocks.size(); ++i) {
        const auto& blk = dec.blocks[i];
        const std::string p = "decoder.block." + std::to_string(i) + ".";
        add_snake(p + "snake1", blk.snake1);
        add_convt(p + "conv_t1", blk.conv_t1);
        const core_oobleck_vae::ResidualUnitWeights* rus[3] = {&blk.res_unit1, &blk.res_unit2, &blk.res_unit3};
        for (int u = 0; u < 3; ++u) {
            const std::string rp = p + "res_unit" + std::to_string(u + 1) + ".";
            add_snake(rp + "snake1", rus[u]->snake1);
            add_conv(rp + "conv1", rus[u]->conv1);
            add_snake(rp + "snake2", rus[u]->snake2);
            add_conv(rp + "conv2", rus[u]->conv2);
        }
    }
    add_snake("decoder.snake1", dec.final_snake);
    add_conv("decoder.conv2", dec.conv2);

    std::vector<uint8_t> hdr;
    hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
    push_u32(hdr, 3u);
    push_u64(hdr, (uint64_t)ts.size());
    push_u64(hdr, 9u); // 9 KVs

    push_kv_str(hdr, "general.architecture", "acestep-vae");
    push_kv_str(hdr, "general.name", "mini-acestep-vae");
    push_kv_str(hdr, "general.license", license_str);
    push_kv_str(hdr, "general.source.repository", "ACE-Step/Ace-Step1.5");
    push_kv_u32(hdr, "acestep.vae.audio_channels", (uint32_t)dec.cfg.audio_channels);
    push_kv_u32(hdr, "acestep.vae.sampling_rate", (uint32_t)dec.cfg.sampling_rate);
    push_kv_u32(hdr, "acestep.vae.decoder_channels", (uint32_t)dec.cfg.decoder_channels);
    push_kv_u32(hdr, "acestep.vae.decoder_input_channels", (uint32_t)dec.cfg.decoder_input_channels);
    std::vector<uint32_t> ratios(dec.cfg.downsampling_ratios.begin(), dec.cfg.downsampling_ratios.end());
    push_kv_u32_arr(hdr, "acestep.vae.downsampling_ratios", ratios);

    uint64_t off = 0;
    for (const auto& t : ts) {
        push_str(hdr, t.name);
        push_u32(hdr, (uint32_t)t.ggml_dims.size());
        for (uint64_t d : t.ggml_dims)
            push_u64(hdr, d);
        push_u32(hdr, 0u); // GGML_TYPE_F32
        push_u64(hdr, off);
        const uint64_t nb = (uint64_t)t.data.size() * sizeof(float);
        const uint64_t rem = nb % 32u;
        off += nb + (rem == 0 ? 0u : (32u - rem));
    }
    const size_t pad = (32u - (hdr.size() % 32u)) % 32u;
    hdr.insert(hdr.end(), pad, 0u);

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs)
        return false;
    ofs.write((const char*)hdr.data(), (std::streamsize)hdr.size());
    for (const auto& t : ts) {
        const size_t nb = t.data.size() * sizeof(float);
        ofs.write((const char*)t.data.data(), (std::streamsize)nb);
        const size_t rem = nb % 32u;
        if (rem) {
            std::vector<char> zeros(32u - rem, 0);
            ofs.write(zeros.data(), (std::streamsize)zeros.size());
        }
    }
    return ofs.good();
}

core_oobleck_vae::OobleckDecoderWeights make_mini_decoder() {
    auto mk_snake = [](int ch, float a, float b) {
        core_oobleck_vae::Snake1dParams s;
        s.alpha.assign((size_t)ch, a);
        s.beta.assign((size_t)ch, b);
        s.logscale = true;
        return s;
    };
    auto mk_conv = [](int oc, int ic, int k, float wv, bool bias) {
        core_oobleck_vae::Conv1dWeights c;
        c.out_ch = oc;
        c.in_ch = ic;
        c.kernel = k;
        c.weight.assign((size_t)oc * (size_t)ic * (size_t)k, wv);
        if (bias)
            c.bias.assign((size_t)oc, 0.01f);
        return c;
    };
    auto mk_convt = [](int ic, int oc, int k, float wv) {
        core_oobleck_vae::ConvTranspose1dWeights c;
        c.in_ch = ic;
        c.out_ch = oc;
        c.kernel = k;
        c.weight.assign((size_t)ic * (size_t)oc * (size_t)k, wv);
        c.bias.assign((size_t)oc, 0.01f);
        return c;
    };

    core_oobleck_vae::OobleckDecoderWeights dec;
    dec.cfg.audio_channels = 2;
    dec.cfg.sampling_rate = 48000;
    dec.cfg.decoder_input_channels = 4;
    dec.cfg.decoder_channels = 4;
    dec.cfg.channel_multiples = {1};
    dec.cfg.downsampling_ratios = {2}; // 1 block, stride=2, hop=2

    dec.conv1 = mk_conv(4, 4, 7, 0.03f, true);
    core_oobleck_vae::DecoderBlockWeights b0;
    b0.stride = 2;
    b0.snake1 = mk_snake(4, 0.1f, -0.1f);
    b0.conv_t1 = mk_convt(4, 4, 4, 0.04f);
    b0.res_unit1 = {1, mk_snake(4, 0.0f, 0.0f), mk_conv(4, 4, 7, 0.02f, true), mk_snake(4, 0.0f, 0.0f),
                    mk_conv(4, 4, 1, 0.02f, true)};
    b0.res_unit2 = {3, mk_snake(4, 0.0f, 0.0f), mk_conv(4, 4, 7, 0.02f, true), mk_snake(4, 0.0f, 0.0f),
                    mk_conv(4, 4, 1, 0.02f, true)};
    b0.res_unit3 = {9, mk_snake(4, 0.0f, 0.0f), mk_conv(4, 4, 7, 0.02f, true), mk_snake(4, 0.0f, 0.0f),
                    mk_conv(4, 4, 1, 0.02f, true)};
    dec.blocks.push_back(b0);
    dec.final_snake = mk_snake(4, 0.05f, 0.05f);
    dec.conv2 = mk_conv(2, 4, 7, 0.03f, false);
    return dec;
}

} // namespace

TEST_CASE("ACE-Step ggml VAE: licence gate enforcement and CPU backend numerical parity", "[unit][acestep-vae]") {
    const auto tmp = std::filesystem::temp_directory_path();
    const auto nc_path = tmp / "test_acestep_vae_nc.gguf";
    const auto mit_path = tmp / "test_acestep_vae_mit.gguf";
    const auto dec = make_mini_decoder();

    REQUIRE(write_mini_vae_gguf(nc_path, "CC-BY-NC-4.0", dec));
    REQUIRE(write_mini_vae_gguf(mit_path, "MIT", dec));

    // 1. Non-commercial GGUF is always refused.
    auto p_nc = acestep_vae_default_params();
    p_nc.use_gpu = false;
    p_nc.accepted_gen_audio_license = "all";
    REQUIRE(acestep_vae_init_from_file(nc_path.string().c_str(), p_nc) == nullptr);

    // 2. MIT GGUF is refused without explicit GenerativeAudio acceptance.
    auto p_no_acc = acestep_vae_default_params();
    p_no_acc.use_gpu = false;
    REQUIRE(acestep_vae_init_from_file(mit_path.string().c_str(), p_no_acc) == nullptr);

    // 3. MIT GGUF loads with explicit acceptance and matches reference to < 1e-4.
    auto p_ok = acestep_vae_default_params();
    p_ok.use_gpu = false;
    p_ok.n_threads = 2;
    p_ok.accepted_gen_audio_license = "mit";
    acestep_vae_ctx* ctx = acestep_vae_init_from_file(mit_path.string().c_str(), p_ok);
    REQUIRE(ctx != nullptr);
    REQUIRE(acestep_vae_sample_rate(ctx) == 48000);
    REQUIRE(acestep_vae_total_hop(ctx) == 2);

    core_oobleck_vae::Tensor1D lat(4, 6);
    for (size_t i = 0; i < lat.data.size(); ++i)
        lat.data[i] = 0.1f * (float)((int)i - 12);

    const auto ref = core_oobleck_vae::decode_oobleck_latents(lat, dec);
    std::vector<float> hyp_interleaved;
    REQUIRE(acestep_vae_decode(ctx, lat.data.data(), lat.length, hyp_interleaved));
    REQUIRE(hyp_interleaved.size() == (size_t)(ref.length * ref.channels));

    double max_abs = 0.0;
    for (int t = 0; t < ref.length; ++t) {
        for (int c = 0; c < ref.channels; ++c) {
            const double diff =
                std::fabs((double)ref.at(c, t) - (double)hyp_interleaved[(size_t)(t * ref.channels + c)]);
            if (diff > max_abs)
                max_abs = diff;
        }
    }
    REQUIRE(max_abs < 1e-4);

    acestep_vae_free(ctx);
    std::error_code ec;
    std::filesystem::remove(nc_path, ec);
    std::filesystem::remove(mit_path, ec);
}
