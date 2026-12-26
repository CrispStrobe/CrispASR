// src/lfm3_audio.cpp — LiquidAI LFM3-Audio ggml runtime (#743). See lfm3_audio.h.
//
// Blueprint: LiquidAI/LFM3-Audio-2B remote code (feature_extraction_lfm3_audio.py,
// modeling_lfm3_audio.py, modeling_lfm3.py) and transformers' modeling_lfm2.py for
// the encoder trunk. The facts this file depends on are listed in
// docs/lfm3-audio/PLAN.md; each graph function below names the upstream code it
// mirrors.
//
// Env:
//   CRISPASR_LFM3_AUDIO_DEBUG=1    per-stage timing / shapes on stderr
//   CRISPASR_LFM3_AUDIO_KV_F16=1   F16 KV cache instead of the default F32

#include "lfm3_audio.h"

#include "core/bpe.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

enum LayerType : int { LT_CONV = 0, LT_FULL = 1, LT_SLIDING = 2 };

struct lfm3_hparams {
    // front end
    int sample_rate = 16000;
    int n_mels = 128;
    int n_fft = 400;
    int hop = 160;
    int win = 400;
    float log_floor = -12.0f;
    float norm_offset = 4.0f;
    float norm_divisor = 4.0f;
    int enc_stride = 8;
    // encoder
    int enc_conv_channels = 256;
    int enc_hidden = 768;
    int enc_n_layers = 17;
    int enc_n_heads = 8;
    int enc_n_kv_heads = 4;
    int enc_head_dim = 96;
    int enc_conv_kernel = 3;
    int enc_window = 32;
    float enc_rope_theta = 1e6f;
    float enc_eps = 1e-5f;
    std::vector<int> enc_types;
    float proj_eps = 1e-5f;
    // backbone
    int hidden = 2048;
    int n_layers = 24;
    int n_heads = 16;
    int n_kv_heads = 4;
    int head_dim = 128;
    int conv_kernel = 7;
    int window = 256;
    int vocab_rows = 128000;
    float eps = 1e-5f;
    float full_theta = 1e6f;
    float full_partial = 0.5f;
    float sliding_theta = 1e4f;
    float sliding_partial = 1.0f;
    bool sandwich = true;
    std::vector<int> types;
    // tokens
    int bos_id = -1, im_start_id = -1, im_end_id = -1, text_end_id = -1;
    int audio_id = -1, audio_out_id = -1, audio_start_id = -1, mixed_start_id = -1;
    std::vector<int> eos_ids;
    // LFM3-Omni-2B (same audio->text weights; processing_lfm3_omni.py +
    // chat_template.jinja): audio span wrapped in <|vision_start|>..<|vision_end|>,
    // generation prompt ends with an empty <think></think>, text mode also
    // suppresses <|image|> and <|video|>. -1 on LFM3-Audio files.
    bool omni = false;
    int media_start_id = -1, media_end_id = -1, think_open_id = -1, think_close_id = -1;
    int image_id = -1, video_id = -1;
};

struct lfm3_layer {
    int type = LT_CONV;
    int slot = -1; // index into kv (attention) or conv-state (conv) arrays
    ggml_tensor *op_norm = nullptr, *post_op_norm = nullptr, *ffn_norm = nullptr, *post_ffn_norm = nullptr;
    ggml_tensor *conv_in = nullptr, *conv_out = nullptr, *conv_k = nullptr;
    ggml_tensor *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
    ggml_tensor *q_norm = nullptr, *k_norm = nullptr, *gate = nullptr;
    ggml_tensor *w1 = nullptr, *w2 = nullptr, *w3 = nullptr;
};

bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e && *e && std::strcmp(e, "0") != 0;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

struct lfm3_audio_context {
    int n_threads = 4;
    int verbosity = 1;
    bool debug = false;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;

    lfm3_hparams hp;
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_backend_buffer_t wbuf_cpu = nullptr; // default-buft partition when weights are repacked
    int n_repacked = 0;

    // One graph allocator per graph shape, kept for the life of the context
    // (playbook §2 Reference C). CRISPASR_LFM3_AUDIO_FRESH_ALLOC=1 restores a
    // fresh allocator per call for A/B.
    enum { GA_ENCODER = 0, GA_PREFILL, GA_DECODE, GA_EMBED, GA_DEPTH, GA_CODEC, GA_COUNT };
    ggml_gallocr_t ga[GA_COUNT] = {};
    bool fresh_alloc = false;
    bool split_embed = false; // CRISPASR_LFM3_AUDIO_SPLIT_EMBED=1: separate get_rows graph per decode token
    core_gguf::tensor_map tensors;

    // front end (CPU)
    std::vector<float> mel_fb; // (n_freq, n_mels) row-major
    std::vector<float> window; // (win)
    std::vector<float> dft_cos, dft_sin;

    // encoder
    ggml_tensor *ds_conv_in_w = nullptr, *ds_conv_in_b = nullptr;
    ggml_tensor *ds_conv_mid_w = nullptr, *ds_conv_mid_b = nullptr, *ds_lin_mid_w = nullptr, *ds_lin_mid_b = nullptr;
    ggml_tensor *ds_conv_end_w = nullptr, *ds_conv_end_b = nullptr, *ds_lin_end_w = nullptr, *ds_lin_end_b = nullptr;
    ggml_tensor *ds_lin_out_w = nullptr, *ds_lin_out_b = nullptr;
    std::vector<lfm3_layer> enc;
    ggml_tensor* enc_out_norm = nullptr;
    ggml_tensor *proj_ln_w = nullptr, *proj_ln_b = nullptr, *proj_fc1_w = nullptr, *proj_fc1_b = nullptr;
    ggml_tensor *proj_fc2_w = nullptr, *proj_fc2_b = nullptr;

    // backbone
    ggml_tensor* tok_embd = nullptr;
    ggml_tensor* out_norm = nullptr;
    std::vector<lfm3_layer> llm;
    int n_attn = 0, n_conv = 0;

    // tokenizer
    std::vector<std::string> vocab;
    std::vector<int32_t> token_type;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;

    // persistent decode state (own buffer, survives graph allocations)
    ggml_context* sctx = nullptr;
    ggml_backend_buffer_t sbuf = nullptr;
    std::vector<ggml_tensor*> kv_k, kv_v; // (head_dim, max_ctx, n_kv_heads) per attention layer
    std::vector<ggml_tensor*> conv_state; // (K-1, hidden) per conv layer, time-fastest
    ggml_tensor* rope_ff = nullptr;       // zero-tail partial RoPE frequency factors (head_dim/2)
    int max_ctx = 0;
    int n_past = 0;

    // ---- speech output (TTS) ----
    std::string model_path, codec_path;
    // depth decoder (main GGUF, tts.*)
    bool tts_bound = false;
    int n_cb = 12, cb_size = 2017, audio_eos = 2016;
    std::vector<int> maskgit_schedule{4, 4, 4};
    int d_hidden = 1024, d_heads = 32, d_kv = 8, d_hd = 32, d_layers = 3;
    float d_theta = 1e6f, d_eps = 1e-5f;
    ggml_tensor *codebook_embd = nullptr, *depth_lin_w = nullptr, *depth_lin_b = nullptr, *mask_embd = nullptr;
    ggml_tensor* depth_out_norm = nullptr;
    std::vector<lfm3_layer> depth;
    std::vector<ggml_tensor*> cb_embd, cb_norm;
    // LiquidCodec decoder (companion GGUF)
    ggml_context* cwctx = nullptr;
    ggml_backend_buffer_t cwbuf = nullptr;
    core_gguf::tensor_map ctensors;
    bool codec_loaded = false;
    std::vector<int> fsq_levels{8, 7, 6, 6};
    int codec_dim = 512, codec_heads = 8, codec_kv = 2, codec_hd = 64, codec_conv_k = 7, codec_window = 30;
    int frame_stack = 6, n_fft = 1280, codec_hop = 320, codec_win = 1280, codec_sr = 24000;
    float codec_theta = 1e6f, codec_eps = 1e-5f;
    std::vector<lfm3_layer> codec;
    ggml_tensor *q_out_w = nullptr, *q_out_b = nullptr, *from_q_w = nullptr, *from_q_b = nullptr;
    ggml_tensor *codec_out_norm = nullptr, *codec_lin_w = nullptr, *codec_lin_b = nullptr;
    std::vector<float> istft_window;
};

static ggml_gallocr_t get_alloc(lfm3_audio_context* c, int slot) {
    if (c->fresh_alloc)
        return ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!c->ga[slot])
        c->ga[slot] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    return c->ga[slot];
}

static void put_alloc(lfm3_audio_context* c, ggml_gallocr_t ga) {
    if (c->fresh_alloc && ga)
        put_alloc(c, ga);
}

// ===========================================================================
// Loading
// ===========================================================================

static std::vector<int> kv_int_array(gguf_context* g, const char* key) {
    std::vector<int> out;
    const int64_t k = gguf_find_key(g, key);
    if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY)
        return out;
    const enum gguf_type t = gguf_get_arr_type(g, k);
    const size_t n = gguf_get_arr_n(g, k);
    const void* d = gguf_get_arr_data(g, k);
    for (size_t i = 0; i < n; i++) {
        switch (t) {
        case GGUF_TYPE_INT32:
            out.push_back(((const int32_t*)d)[i]);
            break;
        case GGUF_TYPE_UINT32:
            out.push_back((int)((const uint32_t*)d)[i]);
            break;
        case GGUF_TYPE_INT64:
            out.push_back((int)((const int64_t*)d)[i]);
            break;
        case GGUF_TYPE_UINT64:
            out.push_back((int)((const uint64_t*)d)[i]);
            break;
        case GGUF_TYPE_INT16:
            out.push_back(((const int16_t*)d)[i]);
            break;
        case GGUF_TYPE_UINT8:
            out.push_back(((const uint8_t*)d)[i]);
            break;
        default:
            return {};
        }
    }
    return out;
}

static bool load_hparams(lfm3_audio_context* c, const char* path) {
    gguf_context* g = core_gguf::open_metadata(path);
    if (!g)
        return false;
    const std::string arch = core_gguf::kv_str(g, "general.architecture", "");
    if (arch != "lfm3audio") {
        fprintf(stderr, "lfm3-audio: '%s' has architecture '%s', expected 'lfm3audio'\n", path, arch.c_str());
        core_gguf::free_metadata(g);
        return false;
    }
    auto& hp = c->hp;
    auto U = [&](const char* k, int d) {
        return (int)core_gguf::kv_u32(g, (std::string("lfm3audio.") + k).c_str(), d);
    };
    auto F = [&](const char* k, float d) { return core_gguf::kv_f32(g, (std::string("lfm3audio.") + k).c_str(), d); };
    hp.sample_rate = U("sample_rate", hp.sample_rate);
    hp.n_mels = U("n_mels", hp.n_mels);
    hp.n_fft = U("n_fft", hp.n_fft);
    hp.hop = U("hop_length", hp.hop);
    hp.win = U("win_length", hp.win);
    hp.log_floor = F("log_floor", hp.log_floor);
    hp.norm_offset = F("norm_offset", hp.norm_offset);
    hp.norm_divisor = F("norm_divisor", hp.norm_divisor);
    hp.enc_stride = U("encoder_stride", hp.enc_stride);
    hp.enc_conv_channels = U("enc_conv_channels", hp.enc_conv_channels);
    hp.enc_hidden = U("enc_hidden", hp.enc_hidden);
    hp.enc_n_layers = U("enc_n_layers", hp.enc_n_layers);
    hp.enc_n_heads = U("enc_n_heads", hp.enc_n_heads);
    hp.enc_n_kv_heads = U("enc_n_kv_heads", hp.enc_n_kv_heads);
    hp.enc_head_dim = U("enc_head_dim", hp.enc_head_dim);
    hp.enc_conv_kernel = U("enc_conv_kernel", hp.enc_conv_kernel);
    hp.enc_window = U("enc_sliding_window", hp.enc_window);
    hp.enc_rope_theta = F("enc_rope_theta", hp.enc_rope_theta);
    hp.enc_eps = F("enc_norm_eps", hp.enc_eps);
    hp.enc_types = kv_int_array(g, "lfm3audio.enc_layer_types");
    hp.proj_eps = F("proj_ln_eps", hp.proj_eps);
    hp.hidden = U("llm_hidden", hp.hidden);
    hp.n_layers = U("llm_n_layers", hp.n_layers);
    hp.n_heads = U("llm_n_heads", hp.n_heads);
    hp.n_kv_heads = U("llm_n_kv_heads", hp.n_kv_heads);
    hp.head_dim = U("llm_head_dim", hp.head_dim);
    hp.conv_kernel = U("llm_conv_kernel", hp.conv_kernel);
    hp.window = U("llm_sliding_window", hp.window);
    hp.vocab_rows = U("llm_vocab_rows", hp.vocab_rows);
    hp.eps = F("llm_norm_eps", hp.eps);
    hp.full_theta = F("llm_full_rope_theta", hp.full_theta);
    hp.full_partial = F("llm_full_rope_partial", hp.full_partial);
    hp.sliding_theta = F("llm_sliding_rope_theta", hp.sliding_theta);
    hp.sliding_partial = F("llm_sliding_rope_partial", hp.sliding_partial);
    hp.sandwich = U("llm_sandwich_norm", 1) != 0;
    hp.types = kv_int_array(g, "lfm3audio.llm_layer_types");
    hp.bos_id = U("bos_id", -1);
    hp.im_start_id = U("im_start_id", -1);
    hp.im_end_id = U("im_end_id", -1);
    hp.text_end_id = U("text_end_id", -1);
    hp.audio_id = U("audio_id", -1);
    hp.audio_out_id = U("audio_out_id", -1);
    hp.audio_start_id = U("audio_start_id", -1);
    hp.mixed_start_id = U("mixed_start_id", -1);
    hp.eos_ids = kv_int_array(g, "lfm3audio.eos_ids");
    hp.omni = core_gguf::kv_str(g, "lfm3audio.source_model_type", "") == "lfm3_omni";
    if (hp.omni) {
        hp.media_start_id = U("media_start_id", -1);
        hp.media_end_id = U("media_end_id", -1);
        hp.think_open_id = U("think_open_id", -1);
        hp.think_close_id = U("think_close_id", -1);
        hp.image_id = U("image_id", -1);
        hp.video_id = U("video_id", -1);
        if (hp.media_start_id < 0 || hp.media_end_id < 0 || hp.think_open_id < 0 || hp.think_close_id < 0) {
            fprintf(stderr, "lfm3-audio: LFM3-Omni GGUF lacks its media/think token ids\n");
            core_gguf::free_metadata(g);
            return false;
        }
    }

    c->vocab = core_gguf::kv_str_array(g, "tokenizer.ggml.tokens");
    for (int i = 0; i < (int)c->vocab.size(); i++)
        c->token_to_id[c->vocab[i]] = i;
    const auto merges = core_gguf::kv_str_array(g, "tokenizer.ggml.merges");
    for (int i = 0; i < (int)merges.size(); i++)
        c->merge_rank[merges[i]] = i;
    {
        auto tt = kv_int_array(g, "tokenizer.ggml.token_type");
        c->token_type.assign(tt.begin(), tt.end());
    }
    core_gguf::free_metadata(g);

    if ((int)hp.enc_types.size() != hp.enc_n_layers || (int)hp.types.size() != hp.n_layers) {
        fprintf(stderr, "lfm3-audio: layer-type arrays missing or wrong length (enc %zu/%d, llm %zu/%d)\n",
                hp.enc_types.size(), hp.enc_n_layers, hp.types.size(), hp.n_layers);
        return false;
    }
    if (hp.eos_ids.empty() || hp.bos_id < 0 || hp.im_start_id < 0 || hp.im_end_id < 0 || hp.audio_id < 0) {
        fprintf(stderr, "lfm3-audio: special token ids missing from GGUF metadata\n");
        return false;
    }
    if (c->vocab.empty() || c->merge_rank.empty()) {
        fprintf(stderr, "lfm3-audio: tokenizer missing from GGUF\n");
        return false;
    }
    return true;
}

static void bind_layer(const core_gguf::tensor_map& tensors, lfm3_layer& L, const char* prefix, int il, int type,
                       bool sandwich) {
    auto T = [&](const char* suffix, bool required) -> ggml_tensor* {
        char name[160];
        snprintf(name, sizeof(name), "%s.blk.%d.%s", prefix, il, suffix);
        return required ? core_gguf::require(tensors, name, "lfm3-audio") : core_gguf::try_get(tensors, name);
    };
    L.type = type;
    L.op_norm = T("op_norm.weight", true);
    L.ffn_norm = T("ffn_norm.weight", true);
    if (sandwich) {
        L.post_op_norm = T("post_op_norm.weight", true);
        L.post_ffn_norm = T("post_ffn_norm.weight", true);
    }
    if (type == LT_CONV) {
        L.conv_in = T("conv.in_proj.weight", true);
        L.conv_out = T("conv.out_proj.weight", true);
        L.conv_k = T("conv.kernel", true);
    } else {
        L.q = T("attn.q.weight", true);
        L.k = T("attn.k.weight", true);
        L.v = T("attn.v.weight", true);
        L.o = T("attn.o.weight", true);
        L.q_norm = T("attn.q_norm.weight", true);
        L.k_norm = T("attn.k_norm.weight", true);
        L.gate = T("attn.gate.weight", false); // LFM3 only; the LFM2 encoder has none
    }
    L.w1 = T("ffn.w1.weight", true);
    L.w2 = T("ffn.w2.weight", true);
    L.w3 = T("ffn.w3.weight", true);
}

static bool load_model(lfm3_audio_context* c, const char* path) {
    if (!load_hparams(c, path))
        return false;
    // Tensors used ONLY as src[0] of a 2-D MUL_MAT (never get_rows, view, or
    // read back): the load_weights_repack() contract. llm.tok_embd is excluded
    // because it is also the embedding table (get_rows).
    auto is_matmul_weight = [](const char* name, void*) -> bool {
        static const char* suffixes[] = {
            ".conv.in_proj.weight", ".conv.out_proj.weight", ".attn.q.weight", ".attn.k.weight", ".attn.v.weight",
            ".attn.o.weight",       ".attn.gate.weight",     ".ffn.w1.weight", ".ffn.w2.weight", ".ffn.w3.weight"};
        const std::string n = name;
        if (n == "enc.ds.lin_out.weight" || n == "proj.fc1.weight" || n == "proj.fc2.weight")
            return true;
        if (n.rfind("enc.blk.", 0) != 0 && n.rfind("llm.blk.", 0) != 0)
            return false;
        for (const char* suf : suffixes) {
            const size_t l = std::strlen(suf);
            if (n.size() > l && n.compare(n.size() - l, l, suf) == 0)
                return true;
        }
        return false;
    };
    // CRISPASR_LFM3_AUDIO_REPACK=1: ggml's interleaved CPU GEMM for the matmul
    // weights (playbook §4; copies those weights out of the mmap).
    const bool repack = core_cpu_backend::is_cpu(c->backend) && env_on("CRISPASR_LFM3_AUDIO_REPACK");
    core_gguf::WeightLoad wl;
    const bool loaded = repack ? core_gguf::load_weights_repack(path, c->backend, is_matmul_weight, nullptr,
                                                                "lfm3-audio", wl, &c->n_repacked)
                               : core_gguf::load_weights(path, c->backend, "lfm3-audio", wl);
    if (!loaded)
        return false;
    if (repack && c->verbosity >= 1)
        fprintf(stderr, "lfm3-audio: %d matmul weights repacked for the CPU GEMM\n", c->n_repacked);
    c->wctx = wl.ctx;
    c->wbuf_cpu = wl.buf_cpu;
    c->wbuf = wl.buf;
    c->tensors = std::move(wl.tensors);
    auto R = [&](const char* n) { return core_gguf::require(c->tensors, n, "lfm3-audio"); };

    c->ds_conv_in_w = R("enc.ds.conv_in.weight");
    c->ds_conv_in_b = R("enc.ds.conv_in.bias");
    c->ds_conv_mid_w = R("enc.ds.conv_mid.weight");
    c->ds_conv_mid_b = R("enc.ds.conv_mid.bias");
    c->ds_lin_mid_w = R("enc.ds.lin_mid.weight");
    c->ds_lin_mid_b = R("enc.ds.lin_mid.bias");
    c->ds_conv_end_w = R("enc.ds.conv_end.weight");
    c->ds_conv_end_b = R("enc.ds.conv_end.bias");
    c->ds_lin_end_w = R("enc.ds.lin_end.weight");
    c->ds_lin_end_b = R("enc.ds.lin_end.bias");
    c->ds_lin_out_w = R("enc.ds.lin_out.weight");
    c->ds_lin_out_b = R("enc.ds.lin_out.bias");
    c->enc.resize(c->hp.enc_n_layers);
    for (int i = 0; i < c->hp.enc_n_layers; i++)
        bind_layer(c->tensors, c->enc[i], "enc", i, c->hp.enc_types[i], false);
    c->enc_out_norm = R("enc.out_norm.weight");
    c->proj_ln_w = R("proj.ln.weight");
    c->proj_ln_b = R("proj.ln.bias");
    c->proj_fc1_w = R("proj.fc1.weight");
    c->proj_fc1_b = R("proj.fc1.bias");
    c->proj_fc2_w = R("proj.fc2.weight");
    c->proj_fc2_b = R("proj.fc2.bias");

    c->tok_embd = R("llm.tok_embd.weight");
    c->out_norm = R("llm.out_norm.weight");
    c->llm.resize(c->hp.n_layers);
    for (int i = 0; i < c->hp.n_layers; i++) {
        auto& L = c->llm[i];
        bind_layer(c->tensors, L, "llm", i, c->hp.types[i], c->hp.sandwich);
        if (L.type == LT_CONV) {
            L.slot = c->n_conv++;
        } else {
            L.slot = c->n_attn++;
            if (!L.gate) {
                fprintf(stderr, "lfm3-audio: llm layer %d has no attn.gate\n", i);
                return false;
            }
        }
    }
    if (!c->ds_conv_in_w || !c->tok_embd || !c->proj_fc2_w)
        return false;

    // Front-end constants shipped by the converter (HARD RULE 2b: copy, don't rebuild).
    ggml_tensor* fb = R("mel.filters");
    ggml_tensor* win = R("mel.window");
    if (!fb || !win || fb->type != GGML_TYPE_F32 || win->type != GGML_TYPE_F32)
        return false;
    const int n_freq = c->hp.n_fft / 2 + 1;
    if (fb->ne[0] != c->hp.n_mels || fb->ne[1] != n_freq || win->ne[0] != c->hp.win) {
        fprintf(stderr, "lfm3-audio: mel.filters/window shape mismatch\n");
        return false;
    }
    c->mel_fb.resize((size_t)n_freq * c->hp.n_mels);
    c->window.resize(c->hp.win);
    ggml_backend_tensor_get(fb, c->mel_fb.data(), 0, ggml_nbytes(fb));
    ggml_backend_tensor_get(win, c->window.data(), 0, ggml_nbytes(win));
    // DFT basis for the (non-power-of-two) n_fft, built in double.
    const int N = c->hp.n_fft;
    c->dft_cos.resize((size_t)n_freq * N);
    c->dft_sin.resize((size_t)n_freq * N);
    for (int k = 0; k < n_freq; k++)
        for (int n = 0; n < N; n++) {
            const double a = 2.0 * M_PI * (double)((int64_t)k * n % N) / (double)N;
            c->dft_cos[(size_t)k * N + n] = (float)std::cos(a);
            c->dft_sin[(size_t)k * N + n] = (float)std::sin(a);
        }
    return true;
}

// Persistent decode state: KV cache per attention layer, conv window per conv
// layer, RoPE frequency factors. Reallocated when a longer context is needed.
static bool ensure_state(lfm3_audio_context* c, int need_ctx) {
    if (c->sbuf && need_ctx <= c->max_ctx)
        return true;
    if (c->sbuf)
        ggml_backend_buffer_free(c->sbuf);
    if (c->sctx)
        ggml_free(c->sctx);
    c->sbuf = nullptr;
    c->sctx = nullptr;
    c->kv_k.clear();
    c->kv_v.clear();
    c->conv_state.clear();
    const auto& hp = c->hp;
    const int max_ctx = ((need_ctx + 255) / 256) * 256;
    const ggml_type kv_type = env_on("CRISPASR_LFM3_AUDIO_KV_F16") ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_init_params ip = {(size_t)(2 * c->n_attn + c->n_conv + 4) * ggml_tensor_overhead(), nullptr, true};
    c->sctx = ggml_init(ip);
    for (int i = 0; i < c->n_attn; i++) {
        c->kv_k.push_back(ggml_new_tensor_3d(c->sctx, kv_type, hp.head_dim, max_ctx, hp.n_kv_heads));
        c->kv_v.push_back(ggml_new_tensor_3d(c->sctx, kv_type, hp.head_dim, max_ctx, hp.n_kv_heads));
    }
    for (int i = 0; i < c->n_conv; i++)
        c->conv_state.push_back(ggml_new_tensor_2d(c->sctx, GGML_TYPE_F32, hp.conv_kernel - 1, hp.hidden));
    c->rope_ff = ggml_new_tensor_1d(c->sctx, GGML_TYPE_F32, hp.head_dim / 2);
    c->sbuf = ggml_backend_alloc_ctx_tensors(c->sctx, c->backend);
    if (!c->sbuf) {
        fprintf(stderr, "lfm3-audio: failed to allocate decode state (%d ctx)\n", max_ctx);
        return false;
    }
    ggml_backend_buffer_clear(c->sbuf, 0);
    // Zero-tail partial RoPE (Lfm3RotaryEmbedding.compute_default_rope_parameters):
    // the first int(partial*head_dim)//2 frequencies keep the FULL-head-dim
    // progression, the rest are zero. With ggml NEOX over n_dims=head_dim, a
    // factor of +inf divides that angle to exactly 0 → cos 1, sin 0.
    std::vector<float> ff(hp.head_dim / 2, 1.0f);
    const int rope_angles = (int)(hp.full_partial * hp.head_dim) / 2;
    for (int i = rope_angles; i < hp.head_dim / 2; i++)
        ff[i] = std::numeric_limits<float>::infinity();
    ggml_backend_tensor_set(c->rope_ff, ff.data(), 0, ff.size() * sizeof(float));
    c->max_ctx = max_ctx;
    c->n_past = 0;
    return true;
}

static void reset_state(lfm3_audio_context* c) {
    if (c->sbuf) {
        ggml_backend_buffer_clear(c->sbuf, 0);
        // the clear wiped the RoPE factors too
        std::vector<float> ff(c->hp.head_dim / 2, 1.0f);
        const int rope_angles = (int)(c->hp.full_partial * c->hp.head_dim) / 2;
        for (int i = rope_angles; i < c->hp.head_dim / 2; i++)
            ff[i] = std::numeric_limits<float>::infinity();
        ggml_backend_tensor_set(c->rope_ff, ff.data(), 0, ff.size() * sizeof(float));
    }
    c->n_past = 0;
}

// ===========================================================================
// Front end — Lfm3AudioFeatureExtractor._log_mel (center=False, power, log10,
// clamp, affine). Output row-major (T_mel, n_mels).
// ===========================================================================

static std::vector<float> compute_mel(lfm3_audio_context* c, const float* samples, int n_samples, int* out_T) {
    const auto& hp = c->hp;
    const int N = hp.n_fft, hop = hp.hop, n_freq = N / 2 + 1, n_mels = hp.n_mels;
    // pad_length(): right-pad to whole frames, at least one window
    int64_t padded = n_samples < N ? N : (int64_t)n_samples + (((-(int64_t)(n_samples - N)) % hop) + hop) % hop;
    const int T = (int)(1 + (padded - N) / hop);
    std::vector<float> mel((size_t)T * n_mels);
    auto work = [&](int t0, int t1) {
        std::vector<double> frame(N), power(n_freq);
        for (int t = t0; t < t1; t++) {
            const int64_t off = (int64_t)t * hop;
            for (int i = 0; i < N; i++) {
                const int64_t s = off + i;
                frame[i] = (s < n_samples ? (double)samples[s] : 0.0) * (double)c->window[i];
            }
            for (int k = 0; k < n_freq; k++) {
                const float* cr = &c->dft_cos[(size_t)k * N];
                const float* ci = &c->dft_sin[(size_t)k * N];
                double re = 0.0, im = 0.0;
                for (int i = 0; i < N; i++) {
                    re += frame[i] * cr[i];
                    im -= frame[i] * ci[i];
                }
                power[k] = re * re + im * im;
            }
            for (int m = 0; m < n_mels; m++) {
                double acc = 0.0;
                for (int k = 0; k < n_freq; k++)
                    acc += (double)c->mel_fb[(size_t)k * n_mels + m] * power[k];
                double v = std::log10(acc);
                if (!(v >= hp.log_floor)) // also catches log10(0) = -inf
                    v = hp.log_floor;
                mel[(size_t)t * n_mels + m] = (float)((v + hp.norm_offset) / hp.norm_divisor);
            }
        }
    };
    const int nt = std::max(1, std::min(c->n_threads, T));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) {
        const int t0 = (int)((int64_t)T * i / nt), t1 = (int)((int64_t)T * (i + 1) / nt);
        th.emplace_back(work, t0, t1);
    }
    for (auto& x : th)
        x.join();
    *out_T = T;
    return mel;
}

// ===========================================================================
// Graph building blocks
// ===========================================================================

static ggml_tensor* rms_norm(ggml_context* g, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(g, ggml_rms_norm(g, x, eps), w);
}

// Lfm3MLP / Lfm2MLP: w2(silu(w1 x) * w3 x)
static ggml_tensor* swiglu(ggml_context* g, ggml_tensor* x, const lfm3_layer& L) {
    ggml_tensor* a = ggml_silu(g, ggml_mul_mat(g, L.w1, x));
    ggml_tensor* b = ggml_mul_mat(g, L.w3, x);
    return ggml_mul_mat(g, L.w2, ggml_mul(g, a, b));
}

// Lfm2ShortConv / Lfm3ShortConv: BCx = in_proj(x) split (B, C, x);
// y = out_proj(C * causal_depthwise_conv(B * x)).
// x: (hidden, T). state: (K-1, hidden) time-fastest history or nullptr (zeros).
// When state is given it is updated in-graph with the last K-1 Bx columns.
static ggml_tensor* short_conv(ggml_context* g, ggml_cgraph* gf, ggml_tensor* x, const lfm3_layer& L, int K,
                               ggml_tensor* state) {
    const int C = (int)x->ne[0], T = (int)x->ne[1];
    ggml_tensor* bcx = ggml_mul_mat(g, L.conv_in, x); // (3C, T)
    ggml_tensor* B = ggml_view_2d(g, bcx, C, T, bcx->nb[1], 0);
    ggml_tensor* Cg = ggml_view_2d(g, bcx, C, T, bcx->nb[1], (size_t)C * ggml_element_size(bcx));
    ggml_tensor* xx = ggml_view_2d(g, bcx, C, T, bcx->nb[1], (size_t)2 * C * ggml_element_size(bcx));
    ggml_tensor* bx = ggml_mul(g, B, xx);                   // (C, T)
    ggml_tensor* bxt = ggml_cont(g, ggml_transpose(g, bx)); // (T, C)
    ggml_tensor* sx;
    if (state) {
        sx = ggml_concat(g, state, bxt, 0); // (K-1+T, C)
        ggml_tensor* tail = ggml_view_2d(g, sx, K - 1, C, sx->nb[1], (size_t)T * ggml_element_size(sx));
        ggml_build_forward_expand(gf, ggml_cpy(g, tail, state));
    } else {
        sx = ggml_pad_ext(g, bxt, K - 1, 0, 0, 0, 0, 0, 0, 0);
    }
    ggml_tensor* conv = ggml_ssm_conv(g, ggml_reshape_3d(g, sx, K - 1 + T, C, 1), L.conv_k); // (C, T, 1)
    conv = ggml_reshape_2d(g, conv, C, T);
    return ggml_mul_mat(g, L.conv_out, ggml_mul(g, Cg, conv));
}

// Eager GQA attention core. q: (hd, n_h, T) roped, k/v: (hd, Lk, n_kv) (may be
// strided cache views). Returns (hd, n_h, T). The Q head h reads KV head
// h / (n_h/n_kv), matching repeat_kv's interleave (ggml mul_mat broadcast).
static ggml_tensor* attend(ggml_context* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                           float scale) {
    ggml_tensor* qp = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // (hd, T, n_h)
    ggml_tensor* kq = ggml_mul_mat(g, k, qp);                       // (Lk, T, n_h)
    ggml_prec_set_acc(kq, GGML_PREC_F32);
    kq = ggml_soft_max_ext(g, kq, mask, scale, 0.0f);
    ggml_tensor* vt = ggml_cont(g, ggml_permute(g, v, 1, 0, 2, 3)); // (Lk, hd, n_kv)
    ggml_tensor* o = ggml_mul_mat(g, vt, kq);                       // (hd, T, n_h)
    return ggml_cont(g, ggml_permute(g, o, 0, 2, 1, 3));            // (hd, n_h, T)
}

// ===========================================================================
// Encoder: Lfm3AudioDownsampler → Lfm2Model (no cache, sliding causal mask)
// → Lfm3AudioProjector. mel: (T_mel, n_mels) row-major.
// ===========================================================================

struct stage_out {
    std::string name;
    ggml_tensor* t;
};

static ggml_tensor* conv2d_bias_silu(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, bool dw) {
    // x: (W=time, H=mel, C, 1); torch Conv2d(k3, s2, p1) over (H, W)
    ggml_tensor* y = dw ? ggml_conv_2d_dw(g, w, x, 2, 2, 1, 1, 1, 1) : ggml_conv_2d(g, w, x, 2, 2, 1, 1, 1, 1);
    return ggml_add(g, y, ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1));
}

// 1x1 Conv2d over channels: x (W, H, C, 1) → (W, H, C_out, 1)
static ggml_tensor* pointwise(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
    const int64_t W = x->ne[0], H = x->ne[1], C = x->ne[2];
    ggml_tensor* xc = ggml_cont(g, ggml_permute(g, x, 1, 2, 0, 3)); // (C, W, H)
    xc = ggml_reshape_2d(g, xc, C, W * H);
    ggml_tensor* w2 = ggml_reshape_2d(g, w, w->ne[2], w->ne[3]); // torch (out, in, 1, 1) → (in, out)
    ggml_tensor* y = ggml_add(g, ggml_mul_mat(g, w2, xc), b);    // (C_out, W*H)
    y = ggml_reshape_3d(g, y, w->ne[3], W, H);
    return ggml_cont(g, ggml_permute(g, y, 2, 0, 1, 3)); // (W, H, C_out)
}

static bool run_encoder(lfm3_audio_context* c, const float* mel, int T_mel, std::vector<float>& audio_embeds,
                        int* out_T_enc, lfm3_audio_stage_cb cb, void* ud) {
    const auto& hp = c->hp;
    const int D = hp.enc_hidden;
    const int T = (T_mel + hp.enc_stride - 1) / hp.enc_stride;
    const int n_tensors = 4096;
    ggml_init_params ip = {n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr,
                           true};
    ggml_context* g = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 16384, false);
    std::vector<stage_out> stages;
    auto stage = [&](const char* name, ggml_tensor* t) {
        if (!cb)
            return;
        ggml_tensor* s = ggml_cont(g, t);
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        stages.push_back({name, s});
    };

    ggml_tensor* inp = ggml_new_tensor_4d(g, GGML_TYPE_F32, T_mel, hp.n_mels, 1, 1); // (W=time, H=mel)
    ggml_set_name(inp, "mel_in");
    ggml_set_input(inp);
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_input(pos);
    ggml_tensor* mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, T, T);
    ggml_set_input(mask);

    // --- Lfm3AudioDownsampler.forward ---
    ggml_tensor* x = ggml_silu(g, conv2d_bias_silu(g, inp, c->ds_conv_in_w, c->ds_conv_in_b, false));
    x = conv2d_bias_silu(g, x, c->ds_conv_mid_w, c->ds_conv_mid_b, true);
    x = ggml_silu(g, pointwise(g, x, c->ds_lin_mid_w, c->ds_lin_mid_b));
    x = conv2d_bias_silu(g, x, c->ds_conv_end_w, c->ds_conv_end_b, true);
    x = ggml_silu(g, pointwise(g, x, c->ds_lin_end_w, c->ds_lin_end_b)); // (T, mel/8, C)
    if (x->ne[0] != T) {
        fprintf(stderr, "lfm3-audio: downsampler produced %lld frames, expected %d\n", (long long)x->ne[0], T);
        ggml_free(g);
        return false;
    }
    // flatten(1, 2): feature index = c * (mel/8) + f, then lin_out (Conv1d k=1)
    ggml_tensor* xf = ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3)); // (mel/8, C, T)
    xf = ggml_reshape_2d(g, xf, xf->ne[0] * xf->ne[1], T);
    x = ggml_add(g, ggml_mul_mat(g, c->ds_lin_out_w, xf), c->ds_lin_out_b); // (D, T)
    stage("enc_downsample", x);

    // --- Lfm2Model over the audio tokens ---
    const float scale = 1.0f / std::sqrt((float)hp.enc_head_dim);
    for (int il = 0; il < hp.enc_n_layers; il++) {
        const auto& L = c->enc[il];
        ggml_tensor* h = rms_norm(g, x, L.op_norm, hp.enc_eps);
        if (L.type == LT_CONV) {
            h = short_conv(g, gf, h, L, hp.enc_conv_kernel, nullptr);
        } else {
            const int hd = hp.enc_head_dim;
            ggml_tensor* q = ggml_reshape_3d(g, ggml_mul_mat(g, L.q, h), hd, hp.enc_n_heads, T);
            ggml_tensor* k = ggml_reshape_3d(g, ggml_mul_mat(g, L.k, h), hd, hp.enc_n_kv_heads, T);
            ggml_tensor* v = ggml_reshape_3d(g, ggml_mul_mat(g, L.v, h), hd, hp.enc_n_kv_heads, T);
            q = rms_norm(g, q, L.q_norm, hp.enc_eps);
            k = rms_norm(g, k, L.k_norm, hp.enc_eps);
            q = ggml_rope_ext(g, q, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.enc_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                              0.0f);
            k = ggml_rope_ext(g, k, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.enc_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                              0.0f);
            ggml_tensor* kp = ggml_cont(g, ggml_permute(g, k, 0, 2, 1, 3)); // (hd, T, n_kv)
            ggml_tensor* vp = ggml_cont(g, ggml_permute(g, v, 0, 2, 1, 3));
            ggml_tensor* a = attend(g, q, kp, vp, mask, scale);
            h = ggml_mul_mat(g, L.o, ggml_reshape_2d(g, a, hd * hp.enc_n_heads, T));
        }
        x = ggml_add(g, x, h);
        x = ggml_add(g, x, swiglu(g, rms_norm(g, x, L.ffn_norm, hp.enc_eps), L));
        char nm[32];
        snprintf(nm, sizeof(nm), "enc_layer_%d", il);
        stage(nm, x);
    }
    x = rms_norm(g, x, c->enc_out_norm, hp.enc_eps);
    stage("enc_out", x);

    // --- Lfm3AudioProjector ---
    ggml_tensor* p = ggml_add(g, ggml_mul(g, ggml_norm(g, x, hp.proj_eps), c->proj_ln_w), c->proj_ln_b);
    p = ggml_gelu_erf(g, ggml_add(g, ggml_mul_mat(g, c->proj_fc1_w, p), c->proj_fc1_b));
    p = ggml_add(g, ggml_mul_mat(g, c->proj_fc2_w, p), c->proj_fc2_b);
    p = ggml_cont(g, p);
    ggml_set_name(p, "proj_out");
    ggml_set_output(p);
    ggml_build_forward_expand(gf, p);

    ggml_gallocr_t ga = get_alloc(c, lfm3_audio_context::GA_ENCODER);
    if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
        fprintf(stderr, "lfm3-audio: encoder graph allocation failed\n");
        if (ga)
            put_alloc(c, ga);
        ggml_free(g);
        return false;
    }
    {
        // (T_mel, n_mels) row-major → (n_mels, T_mel) row-major = ggml (T_mel, n_mels)
        std::vector<float> mt((size_t)T_mel * hp.n_mels);
        for (int t = 0; t < T_mel; t++)
            for (int m = 0; m < hp.n_mels; m++)
                mt[(size_t)m * T_mel + t] = mel[(size_t)t * hp.n_mels + m];
        ggml_backend_tensor_set(inp, mt.data(), 0, mt.size() * sizeof(float));
        std::vector<int32_t> pv(T);
        for (int i = 0; i < T; i++)
            pv[i] = i;
        ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
        // Lfm3AudioEncoder.forward: create_sliding_window_causal_mask with
        // sliding_window = enc_window → key k visible to query q iff q-W < k <= q.
        std::vector<float> mv((size_t)T * T);
        const float ninf = -std::numeric_limits<float>::infinity();
        for (int q = 0; q < T; q++)
            for (int k = 0; k < T; k++)
                mv[(size_t)q * T + k] = (k <= q && k > q - hp.enc_window) ? 0.0f : ninf;
        ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(float));
    }
    if (core_cpu_backend::is_cpu(c->backend))
        core_cpu_backend::set_n_threads(c->backend, c->n_threads);
    if (ggml_backend_graph_compute(c->backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "lfm3-audio: encoder compute failed\n");
        put_alloc(c, ga);
        ggml_free(g);
        return false;
    }
    for (const auto& s : stages) {
        std::vector<float> buf(ggml_nelements(s.t));
        ggml_backend_tensor_get(s.t, buf.data(), 0, buf.size() * sizeof(float));
        cb(s.name.c_str(), buf.data(), (int)s.t->ne[1], (int)s.t->ne[0], ud);
    }
    audio_embeds.resize((size_t)T * hp.hidden);
    if (p->ne[0] != hp.hidden || p->ne[1] != T) {
        fprintf(stderr, "lfm3-audio: projector output shape mismatch\n");
        put_alloc(c, ga);
        ggml_free(g);
        return false;
    }
    ggml_backend_tensor_get(p, audio_embeds.data(), 0, audio_embeds.size() * sizeof(float));
    if (cb)
        cb("proj_out", audio_embeds.data(), T, hp.hidden, ud);
    put_alloc(c, ga);
    ggml_free(g);
    *out_T_enc = T;
    (void)D;
    return true;
}

// ===========================================================================
// Backbone: Lfm3Model forward over T new positions with persistent KV / conv
// state. embeds: (T, hidden) row-major. Returns last-position logits.
// ===========================================================================

static bool run_backbone(lfm3_audio_context* c, const float* embeds, int32_t token, int T, std::vector<float>& logits,
                         lfm3_audio_stage_cb cb, void* ud, std::vector<float>* hidden_out = nullptr,
                         bool want_logits = true) {
    const auto& hp = c->hp;
    const int H = hp.hidden, hd = hp.head_dim;
    const int n_past = c->n_past;
    const int Lk = n_past + T;
    if (Lk > c->max_ctx) {
        fprintf(stderr, "lfm3-audio: context %d exceeds allocated %d\n", Lk, c->max_ctx);
        return false;
    }
    const double tb0 = now_ms();
    const int n_tensors = 8192;
    ggml_init_params ip = {n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(32768, false), nullptr,
                           true};
    ggml_context* g = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 32768, false);
    std::vector<stage_out> stages;
    auto stage = [&](const char* name, ggml_tensor* t) {
        if (!cb)
            return;
        ggml_tensor* s = ggml_cont(g, t);
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        stages.push_back({name, s});
    };

    // embeds == nullptr: one token id, embedded in-graph (no separate get_rows graph per step)
    ggml_tensor* inp = nullptr;
    ggml_tensor* tok = nullptr;
    ggml_tensor* x;
    if (embeds) {
        inp = ggml_new_tensor_2d(g, GGML_TYPE_F32, H, T);
        ggml_set_input(inp);
        x = inp;
    } else {
        tok = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
        ggml_set_input(tok);
        x = ggml_get_rows(g, c->tok_embd, tok);
    }
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_input(pos);
    ggml_tensor* mask_full = ggml_new_tensor_2d(g, GGML_TYPE_F32, Lk, T);
    ggml_set_input(mask_full);
    ggml_tensor* mask_slide = ggml_new_tensor_2d(g, GGML_TYPE_F32, Lk, T);
    ggml_set_input(mask_slide);

    const float scale = 1.0f / std::sqrt((float)hd);
    for (int il = 0; il < hp.n_layers; il++) {
        const auto& L = c->llm[il];
        ggml_tensor* h = rms_norm(g, x, L.op_norm, hp.eps);
        if (L.type == LT_CONV) {
            h = short_conv(g, gf, h, L, hp.conv_kernel, c->conv_state[L.slot]);
        } else {
            // Lfm3Attention.forward
            const bool full = L.type == LT_FULL;
            ggml_tensor* q = ggml_reshape_3d(g, ggml_mul_mat(g, L.q, h), hd, hp.n_heads, T);
            ggml_tensor* k = ggml_reshape_3d(g, ggml_mul_mat(g, L.k, h), hd, hp.n_kv_heads, T);
            ggml_tensor* v = ggml_reshape_3d(g, ggml_mul_mat(g, L.v, h), hd, hp.n_kv_heads, T);
            q = rms_norm(g, q, L.q_norm, hp.eps);
            k = rms_norm(g, k, L.k_norm, hp.eps);
            const float theta = full ? hp.full_theta : hp.sliding_theta;
            const float partial = full ? hp.full_partial : hp.sliding_partial;
            ggml_tensor* ff = partial < 1.0f ? c->rope_ff : nullptr;
            q = ggml_rope_ext(g, q, pos, ff, hd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(g, k, pos, ff, hd, GGML_ROPE_TYPE_NEOX, 0, theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            // write the new K/V at [n_past, n_past+T) (expanded before the read so it runs first)
            ggml_tensor* ck = c->kv_k[L.slot];
            ggml_tensor* cv = c->kv_v[L.slot];
            ggml_tensor* kdst =
                ggml_view_3d(g, ck, hd, T, hp.n_kv_heads, ck->nb[1], ck->nb[2], (size_t)n_past * ck->nb[1]);
            ggml_tensor* vdst =
                ggml_view_3d(g, cv, hd, T, hp.n_kv_heads, cv->nb[1], cv->nb[2], (size_t)n_past * cv->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(g, ggml_permute(g, k, 0, 2, 1, 3), kdst));
            ggml_build_forward_expand(gf, ggml_cpy(g, ggml_permute(g, v, 0, 2, 1, 3), vdst));
            ggml_tensor* kall = ggml_view_3d(g, ck, hd, Lk, hp.n_kv_heads, ck->nb[1], ck->nb[2], 0);
            ggml_tensor* vall = ggml_view_3d(g, cv, hd, Lk, hp.n_kv_heads, cv->nb[1], cv->nb[2], 0);
            if (ck->type != GGML_TYPE_F32) {
                kall = ggml_cast(g, kall, GGML_TYPE_F32);
                vall = ggml_cast(g, vall, GGML_TYPE_F32);
            }
            ggml_tensor* a = attend(g, q, kall, vall, full ? mask_full : mask_slide, scale); // (hd, n_h, T)
            // per-head sigmoid output gate on the normed layer input
            ggml_tensor* gate = ggml_sigmoid(g, ggml_mul_mat(g, L.gate, h)); // (n_h, T)
            a = ggml_mul(g, a, ggml_reshape_3d(g, gate, 1, hp.n_heads, T));
            h = ggml_mul_mat(g, L.o, ggml_reshape_2d(g, a, hd * hp.n_heads, T));
        }
        if (L.post_op_norm)
            h = rms_norm(g, h, L.post_op_norm, hp.eps);
        x = ggml_add(g, x, h);
        ggml_tensor* f = swiglu(g, rms_norm(g, x, L.ffn_norm, hp.eps), L);
        if (L.post_ffn_norm)
            f = rms_norm(g, f, L.post_ffn_norm, hp.eps);
        x = ggml_add(g, x, f);
        char nm[32];
        snprintf(nm, sizeof(nm), "llm_layer_%d", il);
        stage(nm, x);
    }
    x = rms_norm(g, x, c->out_norm, hp.eps);
    stage("llm_out_norm", x);
    ggml_tensor* last = ggml_view_2d(g, x, H, 1, x->nb[1], (size_t)(T - 1) * x->nb[1]);
    ggml_tensor* lg = nullptr;
    if (want_logits) {
        lg = ggml_mul_mat(g, c->tok_embd, last); // tied lm_head
        ggml_set_output(lg);
        ggml_build_forward_expand(gf, lg);
    }
    ggml_tensor* hid = nullptr; // post-norm hidden of the last position (speech generation reads it)
    if (hidden_out) {
        hid = ggml_cont(g, last);
        ggml_set_output(hid);
        ggml_build_forward_expand(gf, hid);
    }

    const double tb1 = now_ms();
    ggml_gallocr_t ga = get_alloc(c, T > 1 ? lfm3_audio_context::GA_PREFILL : lfm3_audio_context::GA_DECODE);
    if (!ga || !ggml_gallocr_alloc_graph(ga, gf)) {
        fprintf(stderr, "lfm3-audio: backbone graph allocation failed\n");
        if (ga)
            put_alloc(c, ga);
        ggml_free(g);
        return false;
    }
    if (inp)
        ggml_backend_tensor_set(inp, embeds, 0, (size_t)H * T * sizeof(float));
    else
        ggml_backend_tensor_set(tok, &token, 0, sizeof(int32_t));
    {
        std::vector<int32_t> pv(T);
        for (int i = 0; i < T; i++)
            pv[i] = n_past + i;
        ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
        // create_causal_mask / create_sliding_window_causal_mask: key k visible to
        // query position p iff k <= p (and p - window < k for sliding layers)
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> mf((size_t)Lk * T), ms((size_t)Lk * T);
        for (int t = 0; t < T; t++) {
            const int p = n_past + t;
            for (int k = 0; k < Lk; k++) {
                const bool causal = k <= p;
                mf[(size_t)t * Lk + k] = causal ? 0.0f : ninf;
                ms[(size_t)t * Lk + k] = (causal && k > p - hp.window) ? 0.0f : ninf;
            }
        }
        ggml_backend_tensor_set(mask_full, mf.data(), 0, mf.size() * sizeof(float));
        ggml_backend_tensor_set(mask_slide, ms.data(), 0, ms.size() * sizeof(float));
    }
    if (core_cpu_backend::is_cpu(c->backend))
        core_cpu_backend::set_n_threads(c->backend, c->n_threads);
    const double tb2 = now_ms();
    const bool ok = ggml_backend_graph_compute(c->backend, gf) == GGML_STATUS_SUCCESS;
    if (c->debug)
        fprintf(stderr, "lfm3-audio: backbone T=%d Lk=%d nodes=%d build %.1f ms alloc+inputs %.1f ms compute %.1f ms\n",
                T, Lk, ggml_graph_n_nodes(gf), tb1 - tb0, tb2 - tb1, now_ms() - tb2);
    if (ok) {
        for (const auto& s : stages) {
            std::vector<float> buf(ggml_nelements(s.t));
            ggml_backend_tensor_get(s.t, buf.data(), 0, buf.size() * sizeof(float));
            cb(s.name.c_str(), buf.data(), (int)s.t->ne[1], (int)s.t->ne[0], ud);
        }
        if (lg) {
            logits.resize(ggml_nelements(lg));
            ggml_backend_tensor_get(lg, logits.data(), 0, logits.size() * sizeof(float));
        }
        if (hid) {
            hidden_out->resize(H);
            ggml_backend_tensor_get(hid, hidden_out->data(), 0, (size_t)H * sizeof(float));
        }
        c->n_past = Lk;
    } else {
        fprintf(stderr, "lfm3-audio: backbone compute failed\n");
    }
    put_alloc(c, ga);
    ggml_free(g);
    return ok;
}

// Token embedding rows (get_rows on the tied table, works for every quant type).
static bool embed_tokens(lfm3_audio_context* c, const std::vector<int32_t>& ids, std::vector<float>& out) {
    const int H = c->hp.hidden, n = (int)ids.size();
    ggml_init_params ip = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    ggml_context* g = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_tensor* idx = ggml_new_tensor_1d(g, GGML_TYPE_I32, n);
    ggml_set_input(idx);
    ggml_tensor* e = ggml_get_rows(g, c->tok_embd, idx);
    ggml_set_output(e);
    ggml_build_forward_expand(gf, e);
    ggml_gallocr_t ga = get_alloc(c, lfm3_audio_context::GA_EMBED);
    bool ok = ga && ggml_gallocr_alloc_graph(ga, gf);
    if (ok) {
        ggml_backend_tensor_set(idx, ids.data(), 0, ids.size() * sizeof(int32_t));
        ok = ggml_backend_graph_compute(c->backend, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        out.resize((size_t)n * H);
        ggml_backend_tensor_get(e, out.data(), 0, out.size() * sizeof(float));
    }
    put_alloc(c, ga);
    ggml_free(g);
    return ok;
}

// ===========================================================================
// Prompt (chat_template.jinja, ASR form) and decode
// ===========================================================================

static void append_text(lfm3_audio_context* c, std::vector<int32_t>& ids, const std::string& text) {
    // Segments between special tokens are tokenized independently; the split
    // regex is the llama-3 pattern (\p{N}{1,3}).
    auto t = core_bpe::tokenize_qwen(c->token_to_id, c->merge_rank, text, 3);
    ids.insert(ids.end(), t.begin(), t.end());
}

static std::vector<int32_t> build_prompt(lfm3_audio_context* c, const std::string& system, int n_audio,
                                         int* audio_begin) {
    const auto& hp = c->hp;
    std::vector<int32_t> ids;
    ids.push_back(hp.bos_id);
    if (!system.empty()) {
        ids.push_back(hp.im_start_id);
        append_text(c, ids, "system\n" + system);
        ids.push_back(hp.im_end_id);
        append_text(c, ids, "\n");
    }
    ids.push_back(hp.im_start_id);
    append_text(c, ids, "user\n");
    if (hp.omni)
        ids.push_back(hp.media_start_id);
    *audio_begin = (int)ids.size();
    for (int i = 0; i < n_audio; i++)
        ids.push_back(hp.audio_id);
    if (hp.omni)
        ids.push_back(hp.media_end_id);
    ids.push_back(hp.im_end_id);
    append_text(c, ids, "\n");
    ids.push_back(hp.im_start_id);
    append_text(c, ids, "assistant\n");
    if (hp.omni) {
        ids.push_back(hp.think_open_id);
        ids.push_back(hp.think_close_id);
    }
    return ids;
}

static bool is_eos(const lfm3_audio_context* c, int id) {
    for (int e : c->hp.eos_ids)
        if (e == id)
            return true;
    return false;
}

static std::string detok(const lfm3_audio_context* c, const std::vector<int32_t>& ids) {
    std::vector<int32_t> keep;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int)c->vocab.size())
            continue;
        if (id < (int)c->token_type.size() && c->token_type[id] == 3) // CONTROL: skip_special_tokens
            continue;
        keep.push_back(id);
    }
    return core_bpe::detokenize(c->vocab, keep.data(), keep.size());
}

// force_ids (diagnostic, lfm3_audio_run_forced): teacher-forced decode. At step k
// the suppressed next-token logits go to cb as "step_logits" and force_ids[k] is fed
// instead of the argmax; after n_force tokens the logits of the following step are
// delivered too and decoding stops. Host-side only, the graphs are the same.
static char* transcribe_impl(lfm3_audio_context* c, const float* samples, int n_samples, const char* system_prompt,
                             const float* ref_mel, int ref_T_mel, int max_tokens, lfm3_audio_stage_cb cb, void* ud,
                             const int32_t* force_ids = nullptr, int n_force = -1) {
    if (!c || (!samples && !ref_mel))
        return nullptr;
    const auto& hp = c->hp;
    const double t0 = now_ms();
    const bool forced = force_ids != nullptr && n_force >= 0;
    if (forced)
        max_tokens = n_force + 1;
    if (max_tokens <= 0)
        max_tokens = 1024;

    int T_mel = 0;
    std::vector<float> mel;
    if (ref_mel && ref_T_mel > 0) {
        mel.assign(ref_mel, ref_mel + (size_t)ref_T_mel * hp.n_mels);
        T_mel = ref_T_mel;
        if (cb && samples) {
            int tm = 0;
            auto own = compute_mel(c, samples, n_samples, &tm);
            cb("mel", own.data(), tm, hp.n_mels, ud);
        }
    } else {
        mel = compute_mel(c, samples, n_samples, &T_mel);
        if (cb)
            cb("mel", mel.data(), T_mel, hp.n_mels, ud);
    }
    const double t_mel = now_ms();

    std::vector<float> audio;
    int T_enc = 0;
    if (!run_encoder(c, mel.data(), T_mel, audio, &T_enc, cb, ud))
        return nullptr;
    const double t_enc = now_ms();

    const std::string sys = system_prompt ? system_prompt : "Perform ASR.";
    int audio_begin = 0;
    std::vector<int32_t> prompt = build_prompt(c, sys, T_enc, &audio_begin);
    const int T_prompt = (int)prompt.size();
    if (cb) {
        std::vector<float> f(prompt.begin(), prompt.end());
        cb("prompt_token_ids", f.data(), 1, T_prompt, ud);
    }
    std::vector<float> embeds;
    if (!embed_tokens(c, prompt, embeds))
        return nullptr;
    std::memcpy(&embeds[(size_t)audio_begin * hp.hidden], audio.data(), audio.size() * sizeof(float));
    if (cb)
        cb("llm_input_embeds", embeds.data(), T_prompt, hp.hidden, ud);

    if (!ensure_state(c, T_prompt + max_tokens + 1))
        return nullptr;
    reset_state(c);

    std::vector<float> logits;
    if (!run_backbone(c, embeds.data(), -1, T_prompt, logits, cb, ud))
        return nullptr;
    if (cb)
        cb("llm_logits_last", logits.data(), 1, (int)logits.size(), ud);
    const double t_prefill = now_ms();

    const int suppress[] = {hp.audio_id,       hp.audio_out_id, hp.mixed_start_id,
                            hp.audio_start_id, hp.image_id,     hp.video_id}; // image/video: -1 unless Omni
    std::vector<int32_t> out;
    std::vector<float> e;
    for (int step = 0; step < max_tokens; step++) {
        for (int s : suppress)
            if (s >= 0 && s < (int)logits.size())
                logits[s] = -std::numeric_limits<float>::infinity();
        if (forced) {
            if (cb)
                cb("step_logits", logits.data(), 1, (int)logits.size(), ud);
            if (step == n_force)
                break;
        }
        const int next =
            forced ? force_ids[step] : (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (!forced && is_eos(c, next))
            break;
        if (next < 0 || next >= (int)logits.size())
            return nullptr;
        out.push_back(next);
        if (!forced && step + 1 == max_tokens)
            break;
        if (c->split_embed) {
            if (!embed_tokens(c, {next}, e) || !run_backbone(c, e.data(), -1, 1, logits, nullptr, nullptr))
                return nullptr;
        } else if (!run_backbone(c, nullptr, next, 1, logits, nullptr, nullptr)) {
            return nullptr;
        }
    }
    const double t_dec = now_ms();
    if (cb) {
        std::vector<float> f(out.begin(), out.end());
        cb("generated_token_ids", f.data(), 1, (int)f.size(), ud);
    }
    std::string text = detok(c, out);
    // the model emits no leading space after "assistant\n"; trim defensively
    size_t b = text.find_first_not_of(" \t\n");
    size_t en = text.find_last_not_of(" \t\n");
    text = b == std::string::npos ? std::string() : text.substr(b, en - b + 1);
    if (c->verbosity >= 2 || c->debug)
        fprintf(stderr,
                "lfm3-audio: mel %d frames %.0f ms | encoder %d tok %.0f ms | prefill %d tok %.0f ms | decode %zu "
                "tok %.0f ms\n",
                T_mel, t_mel - t0, T_enc, t_enc - t_mel, T_prompt, t_prefill - t_enc, out.size(), t_dec - t_prefill);
    return strdup(text.c_str());
}


// ===========================================================================
// Speech output (TTS): MaskGIT depth decoder + LiquidCodec decoder.
// Contract and blueprint references: docs/lfm3-audio/PLAN.md "Speech output".
// ===========================================================================

// Generic no-cache LFM3 stack (LiquidCodec decoder trunk, depth decoder trunk):
// conv layers start from zero history, attention sees `mask` (nullptr =
// bidirectional), RoPE over positions 0..T-1, optional per-head gate and
// sandwich norms (bound per layer). Mirrors Lfm3DecoderLayer.
struct lfm3_stack_cfg {
    int n_heads, n_kv, hd, conv_k;
    float theta, eps;
};

static ggml_tensor* lfm3_stack(ggml_context* g, ggml_cgraph* gf, ggml_tensor* x, const std::vector<lfm3_layer>& layers,
                               const lfm3_stack_cfg& cfg, ggml_tensor* pos, ggml_tensor* mask,
                               const std::function<void(int, ggml_tensor*)>& on_layer) {
    const int T = (int)x->ne[1], hd = cfg.hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    for (size_t il = 0; il < layers.size(); il++) {
        const auto& L = layers[il];
        ggml_tensor* h = rms_norm(g, x, L.op_norm, cfg.eps);
        if (L.type == LT_CONV) {
            h = short_conv(g, gf, h, L, cfg.conv_k, nullptr);
        } else {
            ggml_tensor* q = ggml_reshape_3d(g, ggml_mul_mat(g, L.q, h), hd, cfg.n_heads, T);
            ggml_tensor* k = ggml_reshape_3d(g, ggml_mul_mat(g, L.k, h), hd, cfg.n_kv, T);
            ggml_tensor* v = ggml_reshape_3d(g, ggml_mul_mat(g, L.v, h), hd, cfg.n_kv, T);
            q = rms_norm(g, q, L.q_norm, cfg.eps);
            k = rms_norm(g, k, L.k_norm, cfg.eps);
            q = ggml_rope_ext(g, q, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, cfg.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            k = ggml_rope_ext(g, k, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, cfg.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* kp = ggml_cont(g, ggml_permute(g, k, 0, 2, 1, 3));
            ggml_tensor* vp = ggml_cont(g, ggml_permute(g, v, 0, 2, 1, 3));
            ggml_tensor* a = attend(g, q, kp, vp, mask, scale); // (hd, n_h, T)
            if (L.gate)
                a = ggml_mul(g, a, ggml_reshape_3d(g, ggml_sigmoid(g, ggml_mul_mat(g, L.gate, h)), 1, cfg.n_heads, T));
            h = ggml_mul_mat(g, L.o, ggml_reshape_2d(g, a, hd * cfg.n_heads, T));
        }
        if (L.post_op_norm)
            h = rms_norm(g, h, L.post_op_norm, cfg.eps);
        x = ggml_add(g, x, h);
        ggml_tensor* f = swiglu(g, rms_norm(g, x, L.ffn_norm, cfg.eps), L);
        if (L.post_ffn_norm)
            f = rms_norm(g, f, L.post_ffn_norm, cfg.eps);
        x = ggml_add(g, x, f);
        if (on_layer)
            on_layer((int)il, x);
    }
    return x;
}

static bool bind_tts(lfm3_audio_context* c) {
    if (c->tts_bound)
        return true;
    if (gguf_context* g = core_gguf::open_metadata(c->model_path.c_str())) {
        auto U = [&](const char* k, int d) {
            return (int)core_gguf::kv_u32(g, (std::string("lfm3audio.") + k).c_str(), (uint32_t)d);
        };
        auto F = [&](const char* k, float d) {
            return core_gguf::kv_f32(g, (std::string("lfm3audio.") + k).c_str(), d);
        };
        c->n_cb = U("codebooks", c->n_cb);
        c->cb_size = U("codebook_size", c->cb_size);
        c->audio_eos = U("audio_eos_code", c->cb_size - 1);
        auto sched = kv_int_array(g, "lfm3audio.maskgit_schedule");
        if (!sched.empty())
            c->maskgit_schedule = sched;
        c->d_hidden = U("depth_hidden", c->d_hidden);
        c->d_layers = U("depth_n_layers", c->d_layers);
        c->d_heads = U("depth_n_heads", c->d_heads);
        c->d_kv = U("depth_n_kv_heads", c->d_kv);
        c->d_hd = U("depth_head_dim", c->d_hd);
        c->d_theta = F("depth_rope_theta", c->d_theta);
        c->d_eps = F("depth_norm_eps", c->d_eps);
        core_gguf::free_metadata(g);
    }
    int sum = 0;
    for (int v : c->maskgit_schedule)
        sum += v;
    if (sum != c->n_cb) {
        fprintf(stderr, "lfm3-audio: maskgit schedule does not cover %d codebooks\n", c->n_cb);
        return false;
    }
    auto R = [&](const std::string& n) { return core_gguf::require(c->tensors, n.c_str(), "lfm3-audio"); };
    c->codebook_embd = R("tts.codebook_embd.weight");
    c->depth_lin_w = R("tts.depth.linear.weight");
    c->depth_lin_b = R("tts.depth.linear.bias");
    c->mask_embd = R("tts.depth.mask_embd");
    c->depth_out_norm = R("tts.depth.out_norm.weight");
    c->depth.assign(c->d_layers, {});
    for (int i = 0; i < c->d_layers; i++)
        bind_layer(c->tensors, c->depth[i], "tts.depth", i, LT_FULL, false);
    c->cb_embd.assign(c->n_cb, nullptr);
    c->cb_norm.assign(c->n_cb, nullptr);
    for (int j = 0; j < c->n_cb; j++) {
        c->cb_embd[j] = R("tts.depth.cb." + std::to_string(j) + ".embd.weight");
        c->cb_norm[j] = R("tts.depth.cb." + std::to_string(j) + ".norm.weight");
    }
    for (auto* t : {c->codebook_embd, c->depth_lin_w, c->depth_lin_b, c->mask_embd, c->depth_out_norm})
        if (!t)
            return false;
    c->tts_bound = true;
    return true;
}

static bool load_codec(lfm3_audio_context* c) {
    if (c->codec_loaded)
        return true;
    std::string path = c->codec_path;
    if (path.empty()) {
        if (const char* e = std::getenv("CRISPASR_LFM3_CODEC"))
            path = e;
    }
    if (path.empty()) {
        const size_t slash = c->model_path.find_last_of("/\\");
        path = (slash == std::string::npos ? std::string() : c->model_path.substr(0, slash + 1)) +
               "lfm3-liquid-codec-f16.gguf";
    }
    gguf_context* g = core_gguf::open_metadata(path.c_str());
    if (!g) {
        fprintf(stderr,
                "lfm3-audio: speech output needs the LiquidCodec GGUF (lfm3-liquid-codec-f16.gguf) next to the model, "
                "or lfm3_audio_set_codec_path() / CRISPASR_LFM3_CODEC (tried '%s')\n",
                path.c_str());
        return false;
    }
    if (core_gguf::kv_str(g, "general.architecture", "") != "liquidcodec") {
        fprintf(stderr, "lfm3-audio: '%s' is not a LiquidCodec GGUF\n", path.c_str());
        core_gguf::free_metadata(g);
        return false;
    }
    auto U = [&](const char* k, int d) {
        return (int)core_gguf::kv_u32(g, (std::string("liquidcodec.") + k).c_str(), (uint32_t)d);
    };
    auto F = [&](const char* k, float d) { return core_gguf::kv_f32(g, (std::string("liquidcodec.") + k).c_str(), d); };
    auto lv = kv_int_array(g, "liquidcodec.fsq_levels");
    if (!lv.empty())
        c->fsq_levels = lv;
    c->codec_dim = U("encoder_dim", c->codec_dim);
    c->frame_stack = U("frame_stack", c->frame_stack);
    c->n_fft = U("n_fft", c->n_fft);
    c->codec_hop = U("hop_length", c->codec_hop);
    c->codec_win = U("win_length", c->codec_win);
    c->codec_window = U("decoder_window", c->codec_window);
    c->codec_sr = U("sample_rate", c->codec_sr);
    c->codec_heads = U("lfm_n_heads", c->codec_heads);
    c->codec_kv = U("lfm_n_kv_heads", c->codec_kv);
    c->codec_hd = U("lfm_head_dim", c->codec_hd);
    c->codec_conv_k = U("lfm_conv_kernel", c->codec_conv_k);
    c->codec_theta = F("lfm_rope_theta", c->codec_theta);
    c->codec_eps = F("lfm_norm_eps", c->codec_eps);
    const bool sandwich = U("lfm_sandwich_norm", 1) != 0;
    std::vector<int> types = kv_int_array(g, "liquidcodec.lfm_layer_types");
    core_gguf::free_metadata(g);
    if (types.empty() || (int)(c->fsq_levels.size()) * c->n_cb == 0) {
        fprintf(stderr, "lfm3-audio: LiquidCodec GGUF lacks layer types / FSQ levels\n");
        return false;
    }
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path.c_str(), c->backend, "liquid-codec", wl))
        return false;
    c->cwctx = wl.ctx;
    c->cwbuf = wl.buf;
    c->ctensors = std::move(wl.tensors);
    auto R = [&](const char* n) { return core_gguf::require(c->ctensors, n, "liquid-codec"); };
    c->q_out_w = R("codec.q_out.weight");
    c->q_out_b = R("codec.q_out.bias");
    c->from_q_w = R("codec.from_q.weight");
    c->from_q_b = R("codec.from_q.bias");
    c->codec_out_norm = R("codec.dec.out_norm.weight");
    c->codec_lin_w = R("codec.dec.lin.weight");
    c->codec_lin_b = R("codec.dec.lin.bias");
    ggml_tensor* win = R("codec.istft.window");
    c->codec.assign(types.size(), {});
    for (size_t i = 0; i < types.size(); i++)
        bind_layer(c->ctensors, c->codec[i], "codec.dec", (int)i, types[i], sandwich);
    if (!c->q_out_w || !c->from_q_w || !c->codec_lin_w || !win || win->type != GGML_TYPE_F32 ||
        win->ne[0] != c->codec_win)
        return false;
    c->istft_window.resize(c->codec_win);
    ggml_backend_tensor_get(win, c->istft_window.data(), 0, ggml_nbytes(win));
    c->codec_loaded = true;
    if (c->verbosity >= 1)
        fprintf(stderr, "lfm3-audio: LiquidCodec decoder %zu layers x %d (%s)\n", c->codec.size(), c->codec_dim,
                path.c_str());
    return true;
}

// One MaskGIT pass of Lfm3AudioDepthDecoder.forward: logits (n_cb, cb_size)
// row-major for every codebook given the hidden state, the known codes and the
// mask (1 = hidden from the decoder).
static bool depth_pass(lfm3_audio_context* c, const std::vector<float>& h, const std::vector<int32_t>& codes,
                       const std::vector<float>& masked, std::vector<float>& logits, lfm3_audio_stage_cb cb, void* ud,
                       int pass) {
    const int D = c->d_hidden, NC = c->n_cb, V = c->cb_size;
    ggml_init_params ip = {(size_t)(1024 + 64 * NC) * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false),
                           nullptr, true};
    ggml_context* g = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 4096, false);
    ggml_tensor* hin = ggml_new_tensor_2d(g, GGML_TYPE_F32, c->hp.hidden, 1);
    ggml_set_input(hin);
    ggml_tensor* ids = ggml_new_tensor_1d(g, GGML_TYPE_I32, NC);
    ggml_set_input(ids);
    ggml_tensor* m = ggml_new_tensor_2d(g, GGML_TYPE_F32, 1, NC);
    ggml_set_input(m);
    ggml_tensor* keep = ggml_new_tensor_2d(g, GGML_TYPE_F32, 1, NC);
    ggml_set_input(keep);
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, NC);
    ggml_set_input(pos);
    ggml_tensor* dl =
        ggml_reshape_2d(g, ggml_add(g, ggml_mul_mat(g, c->depth_lin_w, hin), c->depth_lin_b), D, NC); // (D, NC)
    ggml_tensor* ce = nullptr;
    for (int j = 0; j < NC; j++) {
        ggml_tensor* e = ggml_get_rows(g, c->cb_embd[j], ggml_view_1d(g, ids, 1, (size_t)j * sizeof(int32_t)));
        if (e->type != GGML_TYPE_F32)
            e = ggml_cast(g, e, GGML_TYPE_F32);
        ce = ce ? ggml_concat(g, ce, e, 1) : e;
    }
    ggml_tensor* me = ggml_repeat(g, ggml_reshape_2d(g, c->mask_embd, D, 1), ce);
    // where(masked, mask_embedding, code_embeds): exact selection with 0/1 weights
    ggml_tensor* x = ggml_add(g, dl, ggml_add(g, ggml_mul(g, ce, keep), ggml_mul(g, me, m)));
    std::vector<std::pair<std::string, ggml_tensor*>> stages;
    auto stage = [&](const std::string& name, ggml_tensor* t) {
        if (!cb)
            return;
        ggml_tensor* s = ggml_cont(g, t);
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        stages.push_back({name, s});
    };
    stage("depth_in_" + std::to_string(pass), x);
    lfm3_stack_cfg cfg{c->d_heads, c->d_kv, c->d_hd, 3, c->d_theta, c->d_eps};
    x = lfm3_stack(g, gf, x, c->depth, cfg, pos, nullptr, nullptr);
    x = rms_norm(g, x, c->depth_out_norm, c->d_eps);
    stage("depth_out_" + std::to_string(pass), x);
    ggml_tensor* lg = nullptr;
    for (int j = 0; j < NC; j++) {
        ggml_tensor* col = ggml_view_2d(g, x, D, 1, x->nb[1], (size_t)j * x->nb[1]);
        ggml_tensor* l = ggml_mul_mat(g, c->cb_embd[j], rms_norm(g, col, c->cb_norm[j], c->d_eps)); // (V, 1)
        lg = lg ? ggml_concat(g, lg, l, 1) : l;
    }
    lg = ggml_cont(g, lg);
    ggml_set_output(lg);
    ggml_build_forward_expand(gf, lg);
    ggml_gallocr_t ga = get_alloc(c, lfm3_audio_context::GA_DEPTH);
    bool ok = ga && ggml_gallocr_alloc_graph(ga, gf);
    if (ok) {
        ggml_backend_tensor_set(hin, h.data(), 0, h.size() * sizeof(float));
        ggml_backend_tensor_set(ids, codes.data(), 0, (size_t)NC * sizeof(int32_t));
        std::vector<float> kv(NC);
        for (int j = 0; j < NC; j++)
            kv[j] = 1.0f - masked[j];
        ggml_backend_tensor_set(m, masked.data(), 0, (size_t)NC * sizeof(float));
        ggml_backend_tensor_set(keep, kv.data(), 0, (size_t)NC * sizeof(float));
        std::vector<int32_t> pv(NC);
        for (int j = 0; j < NC; j++)
            pv[j] = j;
        ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
        if (core_cpu_backend::is_cpu(c->backend))
            core_cpu_backend::set_n_threads(c->backend, c->n_threads);
        ok = ggml_backend_graph_compute(c->backend, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        logits.resize((size_t)NC * V);
        ggml_backend_tensor_get(lg, logits.data(), 0, logits.size() * sizeof(float));
        for (const auto& st : stages) {
            std::vector<float> b(ggml_nelements(st.second));
            ggml_backend_tensor_get(st.second, b.data(), 0, b.size() * sizeof(float));
            cb(st.first.c_str(), b.data(), (int)st.second->ne[1], (int)st.second->ne[0], ud);
        }
        if (cb)
            cb(("depth_logits_" + std::to_string(pass)).c_str(), logits.data(), NC, V, ud);
    }
    put_alloc(c, ga);
    ggml_free(g);
    return ok;
}

// Lfm3AudioForConditionalGeneration._sample for one codebook: HF
// RepetitionPenaltyLogitsProcessor over that codebook's history, then greedy or
// temperature + top-k + multinomial.
static int sample_code(std::vector<float> scores, const std::vector<int>& history, const lfm3_audio_tts_params& p,
                       std::mt19937_64& rng) {
    if (p.repetition_penalty != 1.0f) {
        // HF gathers the history's scores, rescales them and scatters them back: a code
        // that occurs several times in the history is penalised once.
        std::vector<char> seen(scores.size(), 0);
        for (int t : history) {
            if (t < 0 || t >= (int)scores.size() || seen[t])
                continue;
            seen[t] = 1;
            float& s = scores[t];
            s = s < 0 ? s * p.repetition_penalty : s / p.repetition_penalty;
        }
    }
    if (p.temperature <= 0.0f)
        return (int)(std::max_element(scores.begin(), scores.end()) - scores.begin());
    for (auto& s : scores)
        s /= p.temperature;
    if (p.top_k > 0 && p.top_k < (int)scores.size()) {
        std::vector<float> sorted(scores);
        std::nth_element(sorted.begin(), sorted.begin() + (p.top_k - 1), sorted.end(), std::greater<float>());
        const float kth = sorted[p.top_k - 1];
        for (auto& s : scores)
            if (s < kth)
                s = -std::numeric_limits<float>::infinity();
    }
    const float mx = *std::max_element(scores.begin(), scores.end());
    double z = 0.0;
    std::vector<double> pr(scores.size());
    for (size_t i = 0; i < scores.size(); i++)
        z += (pr[i] = std::exp((double)scores[i] - mx));
    std::uniform_real_distribution<double> u(0.0, z);
    double r = u(rng), acc = 0.0;
    for (size_t i = 0; i < pr.size(); i++)
        if ((acc += pr[i]) >= r && pr[i] > 0)
            return (int)i;
    return (int)(std::max_element(scores.begin(), scores.end()) - scores.begin());
}

// Lfm3AudioForConditionalGeneration.sample_audio_frame: reveal the codebooks in
// a random order over the MaskGIT schedule; each pass scores every codebook still
// hidden. `order` (n_cb) is the permutation (reference replay) or empty (draw one).
static bool sample_frame(lfm3_audio_context* c, const std::vector<float>& h,
                         const std::vector<std::vector<int>>& history, const lfm3_audio_tts_params& p,
                         std::mt19937_64& rng, const int32_t* order_in, std::vector<int32_t>& codes,
                         lfm3_audio_stage_cb cb, void* ud) {
    const int NC = c->n_cb, V = c->cb_size;
    std::vector<int32_t> order(NC);
    if (order_in) {
        order.assign(order_in, order_in + NC);
    } else {
        for (int j = 0; j < NC; j++)
            order[j] = j;
        std::shuffle(order.begin(), order.end(), rng);
    }
    codes.assign(NC, 0);
    std::vector<float> masked(NC, 1.0f), logits;
    int at = 0;
    for (size_t pass = 0; pass < c->maskgit_schedule.size(); pass++) {
        if (!depth_pass(c, h, codes, masked, logits, cb, ud, (int)pass))
            return false;
        for (int n = 0; n < c->maskgit_schedule[pass]; n++, at++) {
            const int j = order[at];
            if (j < 0 || j >= NC)
                return false;
            std::vector<float> sc(logits.begin() + (size_t)j * V, logits.begin() + (size_t)(j + 1) * V);
            codes[j] = sample_code(std::move(sc), history[j], p, rng);
        }
        for (int n = at - c->maskgit_schedule[pass]; n < at; n++)
            masked[order[n]] = 0.0f;
    }
    return true;
}

// Lfm3AudioModel.get_audio_out_embeds: sum of the codebook embeddings of a frame.
static bool embed_frame(lfm3_audio_context* c, const std::vector<int32_t>& codes, std::vector<float>& out) {
    const int H = c->hp.hidden, NC = c->n_cb;
    std::vector<int32_t> ids(NC);
    for (int j = 0; j < NC; j++)
        ids[j] = j * c->cb_size + codes[j];
    ggml_init_params ip = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    ggml_context* g = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_tensor* idx = ggml_new_tensor_1d(g, GGML_TYPE_I32, NC);
    ggml_set_input(idx);
    ggml_tensor* e = ggml_get_rows(g, c->codebook_embd, idx); // (H, NC)
    ggml_set_output(e);
    ggml_build_forward_expand(gf, e);
    ggml_gallocr_t ga = get_alloc(c, lfm3_audio_context::GA_EMBED);
    bool ok = ga && ggml_gallocr_alloc_graph(ga, gf);
    std::vector<float> rows;
    if (ok) {
        ggml_backend_tensor_set(idx, ids.data(), 0, ids.size() * sizeof(int32_t));
        ok = ggml_backend_graph_compute(c->backend, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        rows.resize((size_t)H * NC);
        ggml_backend_tensor_get(e, rows.data(), 0, rows.size() * sizeof(float));
        out.assign(H, 0.0f);
        for (int j = 0; j < NC; j++)
            for (int i = 0; i < H; i++)
                out[i] += rows[(size_t)j * H + i];
    }
    put_alloc(c, ga);
    ggml_free(g);
    return ok;
}

// LiquidCodecModel.decode (non-streaming): FSQ decode, project_out, from_quantizer,
// x frame_stack nearest-exact upsampling, the decoder LFM3 trunk, lin, then
// polar -> irfft -> window -> overlap-add / envelope -> trim (CPU).
static bool codec_decode(lfm3_audio_context* c, const std::vector<int32_t>& frames, int n_frames,
                         std::vector<float>& audio, lfm3_audio_stage_cb cb, void* ud) {
    const int NC = c->n_cb, nd = (int)c->fsq_levels.size(), Dq = NC * nd, D = c->codec_dim;
    const int T = n_frames, TT = n_frames * c->frame_stack, nbins = c->n_fft / 2 + 1;
    if (T <= 0) {
        audio.clear();
        return true;
    }
    // LiquidCodecQuantizer.decode: per codebook, latent_d = ((i // basis_d) % L_d - L_d//2) / (L_d//2)
    std::vector<float> lat((size_t)T * Dq);
    std::vector<int> basis(nd, 1);
    for (int d = 1; d < nd; d++)
        basis[d] = basis[d - 1] * c->fsq_levels[d - 1];
    for (int t = 0; t < T; t++)
        for (int j = 0; j < NC; j++) {
            const int code = frames[(size_t)t * NC + j];
            for (int d = 0; d < nd; d++) {
                const int L = c->fsq_levels[d], half = L / 2;
                lat[(size_t)t * Dq + j * nd + d] = (float)((code / basis[d]) % L - half) / (float)half;
            }
        }
    ggml_init_params ip = {4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8192, false), nullptr, true};
    ggml_context* g = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(g, 8192, false);
    std::vector<std::pair<std::string, ggml_tensor*>> stages;
    auto stage = [&](const std::string& name, ggml_tensor* t) {
        if (!cb)
            return;
        ggml_tensor* s = ggml_cont(g, t);
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        stages.push_back({name, s});
    };
    ggml_tensor* lin = ggml_new_tensor_2d(g, GGML_TYPE_F32, Dq, T);
    ggml_set_input(lin);
    ggml_tensor* up = ggml_new_tensor_1d(g, GGML_TYPE_I32, TT);
    ggml_set_input(up);
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, TT);
    ggml_set_input(pos);
    ggml_tensor* mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, TT, TT);
    ggml_set_input(mask);
    ggml_tensor* x = ggml_add(g, ggml_mul_mat(g, c->q_out_w, lin), c->q_out_b);
    x = ggml_add(g, ggml_mul_mat(g, c->from_q_w, x), c->from_q_b); // (D, T)
    stage("codec_embed", x);
    x = ggml_get_rows(g, x, up); // (D, TT): column i <- frame i / frame_stack (nearest-exact, integer factor)
    lfm3_stack_cfg cfg{c->codec_heads, c->codec_kv, c->codec_hd, c->codec_conv_k, c->codec_theta, c->codec_eps};
    x = lfm3_stack(g, gf, x, c->codec, cfg, pos, mask,
                   [&](int il, ggml_tensor* t) { stage("codec_layer_" + std::to_string(il), t); });
    x = rms_norm(g, x, c->codec_out_norm, c->codec_eps);
    stage("codec_out_norm", x);
    ggml_tensor* y = ggml_cont(g, ggml_add(g, ggml_mul_mat(g, c->codec_lin_w, x), c->codec_lin_b)); // (2*nbins, TT)
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);
    (void)D;
    ggml_gallocr_t ga = get_alloc(c, lfm3_audio_context::GA_CODEC);
    bool ok = ga && ggml_gallocr_alloc_graph(ga, gf);
    std::vector<float> spec;
    if (ok) {
        ggml_backend_tensor_set(lin, lat.data(), 0, lat.size() * sizeof(float));
        std::vector<int32_t> uv(TT), pv(TT);
        for (int i = 0; i < TT; i++) {
            uv[i] = i / c->frame_stack;
            pv[i] = i;
        }
        ggml_backend_tensor_set(up, uv.data(), 0, uv.size() * sizeof(int32_t));
        ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> mv((size_t)TT * TT);
        for (int q = 0; q < TT; q++)
            for (int k = 0; k < TT; k++)
                mv[(size_t)q * TT + k] = (k <= q && k > q - c->codec_window) ? 0.0f : ninf;
        ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(float));
        if (core_cpu_backend::is_cpu(c->backend))
            core_cpu_backend::set_n_threads(c->backend, c->n_threads);
        ok = ggml_backend_graph_compute(c->backend, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        for (const auto& st : stages) {
            std::vector<float> b(ggml_nelements(st.second));
            ggml_backend_tensor_get(st.second, b.data(), 0, b.size() * sizeof(float));
            cb(st.first.c_str(), b.data(), (int)st.second->ne[1], (int)st.second->ne[0], ud);
        }
        spec.resize((size_t)2 * nbins * TT);
        ggml_backend_tensor_get(y, spec.data(), 0, spec.size() * sizeof(float));
        if (cb)
            cb("codec_lin", spec.data(), TT, 2 * nbins, ud);
    }
    put_alloc(c, ga);
    ggml_free(g);
    if (!ok)
        return false;

    // LiquidCodecISTFT: irfft(polar(exp(logmag), angle), n_fft, norm="backward") * window,
    // overlap-added (F.fold) and divided by the folded squared window, trimmed by
    // (win - hop) / 2 at both ends.
    const int N = c->n_fft, hop = c->codec_hop, W = c->codec_win;
    const int out_len = (TT - 1) * hop + W;
    std::vector<double> acc(out_len, 0.0), env(out_len, 0.0);
    std::vector<float> ct((size_t)nbins * N), st((size_t)nbins * N);
    for (int k = 0; k < nbins; k++)
        for (int n = 0; n < N; n++) {
            const double a = 2.0 * M_PI * (double)((int64_t)k * n % N) / (double)N;
            ct[(size_t)k * N + n] = (float)std::cos(a);
            st[(size_t)k * N + n] = (float)std::sin(a);
        }
    std::vector<std::vector<double>> frames_td(TT, std::vector<double>(W));
    auto work = [&](int f0, int f1) {
        std::vector<double> re(nbins), im(nbins);
        for (int f = f0; f < f1; f++) {
            const float* col = &spec[(size_t)f * 2 * nbins];
            for (int k = 0; k < nbins; k++) {
                const double mag = std::exp((double)col[k]), ang = col[nbins + k];
                re[k] = mag * std::cos(ang);
                im[k] = mag * std::sin(ang);
            }
            for (int n = 0; n < W; n++) {
                // C2R: the DC and Nyquist bins contribute their real parts once, the rest twice
                double v = re[0] + re[nbins - 1] * ((n & 1) ? -1.0 : 1.0);
                for (int k = 1; k < nbins - 1; k++)
                    v += 2.0 * (re[k] * ct[(size_t)k * N + n] - im[k] * st[(size_t)k * N + n]);
                frames_td[f][n] = v / N * (double)c->istft_window[n];
            }
        }
    };
    const int nt = std::max(1, std::min(c->n_threads, TT));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++)
        th.emplace_back(work, (int)((int64_t)TT * i / nt), (int)((int64_t)TT * (i + 1) / nt));
    for (auto& t : th)
        t.join();
    for (int f = 0; f < TT; f++)
        for (int n = 0; n < W; n++) {
            acc[(size_t)f * hop + n] += frames_td[f][n];
            env[(size_t)f * hop + n] += (double)c->istft_window[n] * c->istft_window[n];
        }
    const int trim = (W - hop) / 2;
    audio.clear();
    for (int i = trim; i < out_len - trim; i++)
        audio.push_back((float)(acc[i] / env[i]));
    if (cb)
        cb("codec_audio", audio.data(), 1, (int)audio.size(), ud);
    return true;
}

static std::string tts_system_prompt(const lfm3_audio_tts_params& p) {
    if (p.system_prompt && *p.system_prompt)
        return p.system_prompt;
    // The card's TTS locales name English as "American English" / "British English"
    // (README: "Perform TTS in American English using a female voice.").
    std::string lang = "American English";
    if (p.language && *p.language) {
        // the ASR prompt helper maps ISO codes / names to "Perform ASR in <Name>."
        char* ap = lfm3_audio_asr_prompt(p.language);
        std::string a = ap ? ap : "";
        free(ap);
        const std::string pre = "Perform ASR in ";
        if (a.rfind(pre, 0) == 0 && a.size() > pre.size() + 1)
            lang = a.substr(pre.size(), a.size() - pre.size() - 1);
        if (lang == "English") {
            std::string l = p.language;
            for (auto& ch : l)
                ch = (char)std::tolower((unsigned char)ch);
            const bool gb = l.find("gb") != std::string::npos || l.find("uk") != std::string::npos ||
                            l.find("brit") != std::string::npos;
            lang = gb ? "British English" : "American English";
        }
    }
    const std::string voice = (p.voice && *p.voice) ? p.voice : "female";
    return "Perform TTS in " + lang + " using a " + voice + " voice.";
}

static float* tts_impl(lfm3_audio_context* c, const char* text, const lfm3_audio_tts_params& p,
                       const int32_t* forced_orders, int n_forced_orders, const int32_t* forced_codes,
                       int n_forced_codes, lfm3_audio_stage_cb cb, void* ud, int* out_n) {
    if (out_n)
        *out_n = 0;
    if (!c || !bind_tts(c) || !load_codec(c))
        return nullptr;
    const auto& hp = c->hp;
    const double t0 = now_ms();
    std::vector<int32_t> frames;
    int n_frames = 0;
    if (forced_codes && n_forced_codes > 0) {
        frames.assign(forced_codes, forced_codes + (size_t)n_forced_codes * c->n_cb);
        n_frames = n_forced_codes;
    } else {
        if (!text)
            return nullptr;
        // chat template + the assistant prefill <|audio_start|>
        std::vector<int32_t> ids;
        ids.push_back(hp.bos_id);
        ids.push_back(hp.im_start_id);
        append_text(c, ids, "system\n" + tts_system_prompt(p));
        ids.push_back(hp.im_end_id);
        append_text(c, ids, "\n");
        ids.push_back(hp.im_start_id);
        append_text(c, ids, std::string("user\n") + text);
        ids.push_back(hp.im_end_id);
        append_text(c, ids, "\n");
        ids.push_back(hp.im_start_id);
        append_text(c, ids, "assistant\n");
        ids.push_back(hp.audio_start_id);
        if (cb) {
            std::vector<float> f(ids.begin(), ids.end());
            cb("tts_prompt_token_ids", f.data(), 1, (int)f.size(), ud);
        }
        const int max_frames = p.max_frames > 0 ? p.max_frames : 1500;
        std::vector<float> embeds, h, dummy, e;
        if (!embed_tokens(c, ids, embeds) || !ensure_state(c, (int)ids.size() + max_frames + 2))
            return nullptr;
        reset_state(c);
        if (!run_backbone(c, embeds.data(), -1, (int)ids.size(), dummy, nullptr, nullptr, &h, false))
            return nullptr;
        if (cb)
            cb("tts_hidden_0", h.data(), 1, (int)h.size(), ud);
        std::mt19937_64 rng(p.seed ? p.seed : std::random_device{}());
        std::vector<std::vector<int>> history(c->n_cb);
        const int window = p.repetition_window > 0 ? p.repetition_window : 4096;
        std::vector<int32_t> codes;
        for (int f = 0; f < max_frames; f++) {
            const int32_t* ord = (forced_orders && f < n_forced_orders) ? forced_orders + (size_t)f * c->n_cb : nullptr;
            if (!sample_frame(c, h, history, p, rng, ord, codes, f == 0 ? cb : nullptr, ud))
                return nullptr;
            bool eos = false;
            for (int v : codes)
                eos |= v == c->audio_eos;
            if (eos)
                break;
            frames.insert(frames.end(), codes.begin(), codes.end());
            n_frames++;
            for (int j = 0; j < c->n_cb; j++) {
                history[j].push_back(codes[j]);
                if ((int)history[j].size() > window)
                    history[j].erase(history[j].begin());
            }
            if (!embed_frame(c, codes, e) || !run_backbone(c, e.data(), -1, 1, dummy, nullptr, nullptr, &h, false))
                return nullptr;
        }
        if (cb) {
            std::vector<float> f(frames.begin(), frames.end());
            cb("tts_codes", f.data(), n_frames, c->n_cb, ud);
        }
    }
    const double t1 = now_ms();
    std::vector<float> audio;
    if (!codec_decode(c, frames, n_frames, audio, cb, ud))
        return nullptr;
    if (c->verbosity >= 2 || c->debug)
        fprintf(stderr, "lfm3-audio: tts %d frames (%.2f s audio) generate %.0f ms, codec %.0f ms\n", n_frames,
                audio.size() / (double)c->codec_sr, t1 - t0, now_ms() - t1);
    float* out = (float*)malloc(std::max<size_t>(1, audio.size()) * sizeof(float));
    if (!out)
        return nullptr;
    std::copy(audio.begin(), audio.end(), out);
    if (out_n)
        *out_n = (int)audio.size();
    return out;
}

// ===========================================================================
// Public API
// ===========================================================================

extern "C" struct lfm3_audio_context_params lfm3_audio_context_default_params(void) {
    lfm3_audio_context_params p{};
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = false;
    return p;
}

extern "C" struct lfm3_audio_context* lfm3_audio_init_from_file(const char* path_model,
                                                                struct lfm3_audio_context_params params) {
    if (!path_model)
        return nullptr;
    auto* c = new lfm3_audio_context();
    c->n_threads = params.n_threads > 0 ? params.n_threads : 4;
    c->verbosity = params.verbosity;
    c->debug = env_on("CRISPASR_LFM3_AUDIO_DEBUG");
    c->model_path = path_model;
    c->fresh_alloc = env_on("CRISPASR_LFM3_AUDIO_FRESH_ALLOC");
    c->split_embed = env_on("CRISPASR_LFM3_AUDIO_SPLIT_EMBED");
    c->backend = params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : nullptr;
    if (!c->backend)
        c->backend = core_cpu_backend::init();
    if (!c->backend || !load_model(c, path_model)) {
        lfm3_audio_free(c);
        return nullptr;
    }
    if (c->verbosity >= 1)
        fprintf(stderr, "lfm3-audio: encoder %dL x %d, backbone %dL x %d (%d attn / %d conv), vocab %zu\n",
                c->hp.enc_n_layers, c->hp.enc_hidden, c->hp.n_layers, c->hp.hidden, c->n_attn, c->n_conv,
                c->vocab.size());
    return c;
}

extern "C" void lfm3_audio_free(struct lfm3_audio_context* c) {
    if (!c)
        return;
    if (c->cwbuf)
        core_gguf::release_weight_buffer(c->cwbuf);
    if (c->cwctx)
        ggml_free(c->cwctx);
    if (c->sbuf)
        ggml_backend_buffer_free(c->sbuf);
    if (c->sctx)
        ggml_free(c->sctx);
    for (auto& ga : c->ga)
        if (ga)
            ggml_gallocr_free(ga);
    if (c->wbuf)
        core_gguf::release_weight_buffer(c->wbuf);
    if (c->wbuf_cpu)
        core_gguf::release_weight_buffer(c->wbuf_cpu);
    if (c->wctx)
        ggml_free(c->wctx);
    if (c->backend)
        ggml_backend_free(c->backend);
    delete c;
}

extern "C" char* lfm3_audio_transcribe(struct lfm3_audio_context* c, const float* samples, int n_samples,
                                       const char* system_prompt, int max_tokens) {
    return transcribe_impl(c, samples, n_samples, system_prompt, nullptr, 0, max_tokens, nullptr, nullptr);
}

extern "C" char* lfm3_audio_run_staged(struct lfm3_audio_context* c, const float* samples, int n_samples,
                                       const char* system_prompt, const float* ref_mel, int ref_T_mel, int max_tokens,
                                       lfm3_audio_stage_cb cb, void* userdata) {
    return transcribe_impl(c, samples, n_samples, system_prompt, ref_mel, ref_T_mel, max_tokens, cb, userdata);
}

extern "C" char* lfm3_audio_run_forced(struct lfm3_audio_context* c, const float* samples, int n_samples,
                                       const char* system_prompt, const float* ref_mel, int ref_T_mel,
                                       const int32_t* force_ids, int n_force, lfm3_audio_stage_cb cb, void* userdata) {
    if (!force_ids || n_force < 0)
        return nullptr;
    return transcribe_impl(c, samples, n_samples, system_prompt, ref_mel, ref_T_mel, 0, cb, userdata, force_ids,
                           n_force);
}

extern "C" int lfm3_audio_n_mels(struct lfm3_audio_context* c) {
    return c ? c->hp.n_mels : 0;
}

extern "C" int lfm3_audio_sample_rate(struct lfm3_audio_context* c) {
    return c ? c->hp.sample_rate : 0;
}

extern "C" int lfm3_audio_set_codec_path(struct lfm3_audio_context* c, const char* codec_gguf) {
    if (!c || c->codec_loaded)
        return -1;
    c->codec_path = codec_gguf ? codec_gguf : "";
    return 0;
}

extern "C" struct lfm3_audio_tts_params lfm3_audio_tts_default_params(void) {
    lfm3_audio_tts_params p{};
    p.temperature = 1.0f; // the model card's audio sampling settings
    p.top_k = 128;
    p.repetition_penalty = 1.1f;
    p.repetition_window = 4096;
    p.max_frames = 1500;
    return p;
}

extern "C" float* lfm3_audio_synthesize(struct lfm3_audio_context* c, const char* text,
                                        struct lfm3_audio_tts_params params, int* out_n_samples) {
    return tts_impl(c, text, params, nullptr, 0, nullptr, 0, nullptr, nullptr, out_n_samples);
}

extern "C" float* lfm3_audio_tts_run_staged(struct lfm3_audio_context* c, const char* text,
                                            struct lfm3_audio_tts_params params, const int32_t* forced_orders,
                                            int n_forced_orders, const int32_t* forced_codes, int n_forced_codes,
                                            lfm3_audio_stage_cb cb, void* userdata, int* out_n_samples) {
    return tts_impl(c, text, params, forced_orders, n_forced_orders, forced_codes, n_forced_codes, cb, userdata,
                    out_n_samples);
}
