// Exercise the real discrete-GPU host filter without a model or a GPU.
#include "voxcpm2_weight_policy.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using voxcpm2_weights::keep_on_host;

TEST_CASE("VoxCPM2 explicit CPU transformer paths keep their host blocks", "[unit][voxcpm2-tts]") {
    using voxcpm2_weights::can_drop_blocks;
    CHECK(can_drop_blocks(true, false, false));
    CHECK_FALSE(can_drop_blocks(false, false, false)); // USE_GRAPH=0
    CHECK_FALSE(can_drop_blocks(true, true, false));   // LEGACY_PREFILL=1
    CHECK_FALSE(can_drop_blocks(true, false, true));   // FA_CPU=1
}

TEST_CASE("VoxCPM2 keeps every reference encoder block on the host (#661)", "[unit][voxcpm2-tts]") {
    for (int b = 0; b < 4; ++b) {
        const std::string block = "vae.enc.blk." + std::to_string(b);
        auto check_host = [](const std::string& name) {
            CAPTURE(name);
            CHECK(keep_on_host(name.c_str(), nullptr));
        };
        auto check_conv = [&](const std::string& prefix) {
            for (const char* suffix : {".weight_g", ".weight_v", ".bias"})
                check_host(prefix + suffix);
        };
        for (int r = 0; r < 3; ++r) {
            const std::string residual = block + ".res." + std::to_string(r);
            check_host(residual + ".0.alpha");
            check_conv(residual + ".1");
            check_host(residual + ".2.alpha");
            check_conv(residual + ".3");
        }
        check_host(block + ".sub.3.alpha");
        check_conv(block + ".sub.4");
    }
}

TEST_CASE("VoxCPM2 packs only matrices of the transformer blocks", "[unit][voxcpm2-tts]") {
    using voxcpm2_weights::is_block_matrix;
    for (const char* name : {"tslm.blk.27.ffn_down.weight", "ralm.blk.0.attn_k.weight", "locenc.blk.0.attn_q.weight",
                             "locdit.blk.11.attn_output.weight"}) {
        CAPTURE(name);
        CHECK(is_block_matrix(name, nullptr));
    }
    // Read row by row, as plain floats, or not a matrix at all.
    for (const char* name :
         {"tslm.token_embd.weight", "tslm.blk.0.attn_norm.weight", "locdit.blk.0.ffn_norm.weight", "locdit.blk.0.bias",
          "proj.fusion.weight", "vae.enc.blk.0.res.0.1.weight_v", "other.tslm.blk.0.attn_q.weight", ".weight"}) {
        CAPTURE(name);
        CHECK_FALSE(is_block_matrix(name, nullptr));
    }
}

TEST_CASE("VoxCPM2 drops only known graph-only block prefixes", "[unit][voxcpm2-tts]") {
    for (const char* name :
         {"tslm.blk.27.ffn_down.weight", "locenc.blk.0.attn_k.weight", "locdit.blk.11.attn_norm.weight"}) {
        CAPTURE(name);
        CHECK_FALSE(keep_on_host(name, nullptr));
    }
    for (const char* name :
         {"ralm.blk.0.attn_k.weight", "tslm.token_embd.weight", "locenc.in_proj.weight", "locdit.output_norm.weight",
          "proj.enc_to_lm.bias", "vae.enc.conv0.weight_g", "vae.enc.fc_mu.weight_v", "vae.dec.layer.2.block.1.weight_v",
          "other.blk.0.weight", "nested.tslm.blk.0.weight", "tslm.blk_extra.weight"}) {
        CAPTURE(name);
        CHECK(keep_on_host(name, nullptr));
    }
}

TEST_CASE("VoxCPM2 filtered GGUF retains readable VAE weights beside transformer blocks", "[unit][voxcpm2-tts]") {
    struct Fixture {
        const char* path = "test-voxcpm2-weights.tmp.gguf";
        ggml_backend_t cpu = core_cpu_backend::init();
        core_gguf::WeightLoad weights;
        ~Fixture() {
            core_gguf::free_weights(weights);
            ggml_backend_free(cpu);
            std::remove(path);
        }
    } fixture;
    REQUIRE(fixture.cpu);

    // Interleave retained and dropped tensors and check actual payloads so
    // a wrong offset or a metadata-only "fix" cannot satisfy this test.
    const std::vector<std::string> names = {"tslm.blk.0.attn_q.weight",   "vae.enc.blk.0.res.0.1.weight_v",
                                            "locenc.blk.0.attn_q.weight", "vae.enc.blk.3.sub.3.alpha",
                                            "locdit.blk.0.attn_q.weight", "ralm.blk.0.attn_q.weight"};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({16384, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    REQUIRE(ctx);
    REQUIRE(file);
    for (size_t i = 0; i < names.size(); ++i) {
        auto* t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        ggml_set_name(t, names[i].c_str());
        *static_cast<float*>(t->data) = float(i + 1);
        gguf_add_tensor(file.get(), t);
    }
    REQUIRE(gguf_write_to_file(file.get(), fixture.path, false));
    REQUIRE(
        core_gguf::load_weights_filtered(fixture.path, fixture.cpu, keep_on_host, nullptr, "voxcpm2", fixture.weights));
    const auto& tensors = fixture.weights.tensors;
    REQUIRE(tensors.size() == 3);
    for (size_t i = 1; i < names.size(); i += 2) {
        CAPTURE(names[i]);
        REQUIRE(tensors.count(names[i]) == 1);
        const auto* t = tensors.at(names[i]);
        REQUIRE(ggml_backend_buffer_is_host(t->buffer));
        REQUIRE(*static_cast<const float*>(t->data) == float(i + 1));
    }
}
