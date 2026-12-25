// The depth transformer of MOSS-TTS-Local with its per-frame cache against the uncached path, on a small random
// model: the codes of every frame have to be the same. No download required.

#include <catch2/catch_test_macros.hpp>

#include "ggml.h"
#include "gguf.h"
#include "moss_tts_local.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHidden = 64, kHeads = 4, kKvHeads = 2, kHeadDim = 16, kFf = 96, kVocab = 300, kVq = 6, kCodes = 40;

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
#endif
}

void write_model(const std::string& path) {
    ggml_context* ctx = ggml_init({16u << 20, nullptr, false});
    gguf_context* g = gguf_init_empty();
    std::mt19937 rng(7);
    auto add = [&](const std::string& name, std::vector<int64_t> ne, float scale, float mean = 0.f) {
        ggml_tensor* t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int)ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        std::normal_distribution<float> dist(mean, scale);
        for (int64_t i = 0; i < ggml_nelements(t); i++)
            ((float*)t->data)[i] = dist(rng);
        gguf_add_tensor(g, t);
    };
    auto u32 = [&](const char* key, uint32_t v) { gguf_set_val_u32(g, key, v); };
    gguf_set_val_str(g, "general.architecture", "moss_tts_local");
    u32("moss_tts_local.llm.hidden_size", kHidden);
    u32("moss_tts_local.llm.num_layers", 2);
    u32("moss_tts_local.llm.num_heads", kHeads);
    u32("moss_tts_local.llm.num_kv_heads", kKvHeads);
    u32("moss_tts_local.llm.head_dim", kHeadDim);
    u32("moss_tts_local.llm.intermediate_size", kFf);
    u32("moss_tts_local.llm.vocab_size", kVocab);
    u32("moss_tts_local.local.num_layers", 2);
    u32("moss_tts_local.local.hidden_size", kHidden);
    u32("moss_tts_local.local.num_heads", kHeads);
    u32("moss_tts_local.local.intermediate_size", kFf);
    u32("moss.n_vq", kVq);
    u32("moss.audio_vocab_size", kCodes);
    u32("moss.audio_pad_code", kCodes);
    const char* special[] = {"audio_start", "audio_end", "audio_user_slot", "audio_gen_slot", "im_start",
                             "im_end",      "pad"};
    for (uint32_t i = 0; i < 7; i++)
        u32((std::string("moss.token.") + special[i]).c_str(), 290 + i);

    add("llm.embed.weight", {kHidden, kVocab}, 1.f);
    add("llm.lm_head.weight", {kHidden, kVocab}, 1.f);
    add("llm.final_norm.weight", {kHidden}, 0.1f, 1.f);
    for (int l = 0; l < 2; l++) {
        const std::string p = "llm.blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", {kHidden}, 0.1f, 1.f);
        add(p + "attn.q.weight", {kHidden, kHeads * kHeadDim}, 0.2f);
        add(p + "attn.k.weight", {kHidden, kKvHeads * kHeadDim}, 0.2f);
        add(p + "attn.v.weight", {kHidden, kKvHeads * kHeadDim}, 0.2f);
        add(p + "attn.o.weight", {kHeads * kHeadDim, kHidden}, 0.2f);
        add(p + "attn.q_norm.weight", {kHeadDim}, 0.1f, 1.f);
        add(p + "attn.k_norm.weight", {kHeadDim}, 0.1f, 1.f);
        add(p + "ffn_norm.weight", {kHidden}, 0.1f, 1.f);
        add(p + "ffn.gate.weight", {kHidden, kFf}, 0.2f);
        add(p + "ffn.up.weight", {kHidden, kFf}, 0.2f);
        add(p + "ffn.down.weight", {kFf, kHidden}, 0.2f);
    }
    for (int l = 0; l < 2; l++) {
        const std::string p = "local.blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", {kHidden}, 0.1f, 1.f);
        add(p + "attn_norm.bias", {kHidden}, 0.1f);
        add(p + "attn.qkv.weight", {kHidden, 3 * kHidden}, 0.2f);
        add(p + "attn.qkv.bias", {3 * kHidden}, 0.1f);
        add(p + "attn.o.weight", {kHidden, kHidden}, 0.2f);
        add(p + "attn.o.bias", {kHidden}, 0.1f);
        add(p + "ffn_norm.weight", {kHidden}, 0.1f, 1.f);
        add(p + "ffn_norm.bias", {kHidden}, 0.1f);
        add(p + "ffn.in.weight", {kHidden, kFf}, 0.2f);
        add(p + "ffn.in.bias", {kFf}, 0.1f);
        add(p + "ffn.out.weight", {kFf, kHidden}, 0.2f);
        add(p + "ffn.out.bias", {kHidden}, 0.1f);
    }
    add("local.final_norm.weight", {kHidden}, 0.1f, 1.f);
    add("local.final_norm.bias", {kHidden}, 0.1f);
    for (int k = 0; k < kVq; k++) {
        add("moss.audio_embed." + std::to_string(k) + ".weight", {kHidden, kCodes}, 1.f);
        add("moss.audio_head." + std::to_string(k) + ".weight", {kHidden, kCodes}, 0.3f);
    }
    add("moss.local_text_head.weight", {kHidden, 2}, 0.1f);
    REQUIRE(gguf_write_to_file(g, path.c_str(), false));
    gguf_free(g);
    ggml_free(ctx);
}

std::vector<int32_t> codes_of(moss_tts_local_context* ctx, float audio_temperature, const char* depth_kv) {
    set_env("CRISPASR_MOSS_TTS_LOCAL_DEPTH_KV", depth_kv);
    moss_tts_local_synth_params sp = moss_tts_local_synth_default_params();
    sp.min_audio_frames = sp.max_audio_frames = 24;
    sp.audio_temperature = audio_temperature;
    sp.seed = 11;
    int n_vq = 0, frames = 0;
    int32_t* codes = moss_tts_local_generate_codes(ctx, "", &sp, &n_vq, &frames);
    set_env("CRISPASR_MOSS_TTS_LOCAL_DEPTH_KV", nullptr);
    REQUIRE(codes != nullptr);
    CHECK(n_vq == kVq);
    CHECK(frames == 24);
    std::vector<int32_t> out(codes, codes + (size_t)n_vq * frames);
    free(codes);
    return out;
}

} // namespace

TEST_CASE("moss_tts_local: the depth cache does not change the codes", "[unit][moss-tts-local]") {
    const std::string path = "test-moss-tts-local-depth-cache.gguf";
    write_model(path);
    moss_tts_local_context_params p = moss_tts_local_context_default_params();
    p.use_gpu = false;
    p.verbosity = 0;
    p.n_threads = 2;
    moss_tts_local_context* ctx = moss_tts_local_init_from_file(path.c_str(), p);
    REQUIRE(ctx != nullptr);
    for (float temperature : {0.f, 1.7f}) {
        CAPTURE(temperature);
        const std::vector<int32_t> full = codes_of(ctx, temperature, "0");
        CHECK(codes_of(ctx, temperature, nullptr) == full);
        // A later codebook has to depend on the earlier ones, or the comparison above would prove nothing.
        bool varies = false;
        for (size_t t = 1; t < 24; t++)
            varies = varies || full[(kVq - 1) * 24 + t] != full[(kVq - 1) * 24];
        CHECK(varies);
    }
    moss_tts_local_free(ctx);
    std::remove(path.c_str());
}
