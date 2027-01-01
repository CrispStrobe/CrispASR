// cohere_v2.cpp — Cohere Transcribe 2 / Nano runtime. See cohere_v2.h.
//
// Graph layout convention: activations are (d, T) with d the fast axis
// (ggml ne[0]). Attention is eager (mul_mat + soft_max + mul_mat, F32 scores)
// in both encoder and decoder: it is exact against the fp32 reference and the
// sequences are short (<= ~440 encoder frames per 35 s window).
//
// Reference: tools/reference_backends/cohere_v2_torch.py, which documents
// which architecture details were confirmed against the checkpoint's parity set.

#include "cohere_v2.h"
#include "cohere_v2_hotwords.h"

#include "align.h"

#include "core/attention.h"
#include "core/boundary_casing.h"
#include "core/beam_decode.h"
#include "core/fft.h"
#include "core/ffn.h"
#include "core/ggml_cpu_backend.h"
#include "core/conv_channels_first.h"
#include "core/env_gate.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"
#include "core/dither.h"
#include "core/mel.h"
#include "core/parallel_for.h"
#include "core/repetition_guard.h"
#include "core/sched_prof.h"
#include "core/step_graph_cache.h"
#include "core/spm_bpe.h"
#include "core/cpu_exact_rows.h"
#include "core/spec_decode.h"
#include "core/spec_external.h"
#include "core/spec_external_result.h"
#include "core/spec_ctc.h"
#include "core/cohere_spec_fingerprint.h"
#include "core/cohere_spec_head.h"
#include "core/asr_context_bias.h"
#include "core/unicode_categ.h"
#include "core/utf8.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char* kTag = "cohere_v2";
constexpr const char* kKP = "cohere_transcribe_v2.";
constexpr int kGraphNodes = 32768;

struct hparams {
    int vocab = 16384;
    int enc_layers = 24, enc_d = 768, enc_heads = 8, enc_ffn = 2304, conv_k = 9, sub_ch = 256;
    float enc_eps = 1e-6f, enc_rope_theta = 10000.f, ff_scale = 0.5f;
    int dec_layers = 4, dec_d = 1024, dec_heads = 8, dec_kv_heads = 4, dec_hd = 128, dec_ffn = 3072, max_ctx = 4096;
    float dec_eps = 1e-6f, dec_rope_theta = 10000.f;
    int max_length = 512, start_token = 13764, bos = 4, eos = 3;
    int ctc_vocab = 0;
    int sample_rate = 16000, n_mels = 128, n_fft = 512, hop = 160, win = 400, max_clip_s = 35;
    float preemph = 0.97f;
    float dither = 1e-5f;   // audio.dither: Gaussian noise added to each chunk before pre-emphasis
    int chunk_search_s = 5; // audio.overlap_chunk_s: where the split point is searched
    // word timestamps
    int ctc_layer = 8, wb_layer = 18, wb_window = 48, wb_min_dur = 6;
    float wb_penalty = 0.05f;
};

struct enc_layer {
    ggml_tensor *ff1_norm, *ff1_gate_w, *ff1_gate_b, *ff1_up_w, *ff1_up_b, *ff1_down_w, *ff1_down_b;
    ggml_tensor *attn_norm, *q_w, *k_w, *v_w, *q_norm, *k_norm, *o_w, *o_b;
    // fused layout (converter default): one matmul for Q/K/V and for each FFN's [gate; up]
    ggml_tensor *qkv_w = nullptr, *ff1_gu_w = nullptr, *ff1_gu_b = nullptr, *ff2_gu_w = nullptr, *ff2_gu_b = nullptr;
    ggml_tensor *conv_norm, *pw1_w, *pw1_b, *dw_w, *dw_b, *bn_w, *bn_b, *bn_mean, *bn_var, *pw2_w, *pw2_b;
    ggml_tensor *ff2_norm, *ff2_gate_w, *ff2_gate_b, *ff2_up_w, *ff2_up_b, *ff2_down_w, *ff2_down_b;
};

struct dec_layer {
    ggml_tensor *attn_norm, *q_w, *k_w, *v_w, *o_w, *q_norm, *k_norm;
    ggml_tensor *qkv_w = nullptr, *gate_up_w = nullptr; // fused layout
    ggml_tensor *cross_norm, *cq_w, *ck_w, *cv_w, *co_w, *cq_norm, *ck_norm;
    ggml_tensor *ffn_norm, *gate_w, *up_w, *down_w;
};

struct model {
    hparams hp;
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr, buf_cpu = nullptr; // buf_cpu: non-repacked part of a repack load
    int n_repacked = 0;
    core_gguf::tensor_map tensors;
    std::vector<float> mel_fb, window;
    ggml_tensor *pre_w[7] = {}, *pre_b[7] = {}, *pre_out_w = nullptr, *pre_out_b = nullptr;
    ggml_tensor *enc_out_norm = nullptr, *bridge_w = nullptr, *emb = nullptr, *dec_out_norm = nullptr;
    ggml_tensor* packed_head = nullptr; // CPU: packed copy of emb for the tied LM head, if there is one
    ggml_context* head_ctx = nullptr;
    ggml_backend_buffer_t head_buf = nullptr;
    ggml_tensor* lm_head() const { return packed_head ? packed_head : emb; }
    ggml_tensor *ctc_w = nullptr, *ctc_b = nullptr;
    std::vector<enc_layer> enc;
    std::vector<dec_layer> dec;
    std::vector<std::string> vocab;
    std::unordered_map<std::string, int> tok2id;
    std::vector<std::string> langs, modes, prompt_template;
    std::string auto_lang_token = "<|unklang|>";
    // word timestamps: CTC vocabulary (label order) + blank = size, word boundary head
    std::unordered_map<std::string, int> ctc_vocab;
    std::vector<std::string> ctc_labels; // inverse CTC vocabulary, in GGUF label order
    int ctc_blank = -1;
    std::unordered_map<uint32_t, std::string> nfkc, casefold;
    std::unordered_map<std::string, int32_t> spm_tok2id, merge_rank;
    std::vector<int> wb_dilations;
    std::vector<int64_t> spm_vocab_types;
    ggml_tensor *wb_enc_w = nullptr, *wb_enc_b = nullptr, *wb_mel_w = nullptr, *wb_mel_b = nullptr, *wb_sub = nullptr;
    ggml_tensor *wb_out_w = nullptr, *wb_out_b = nullptr;
    struct wb_block {
        ggml_tensor *norm_w, *norm_b, *conv_w, *conv_b, *pw_w, *pw_b;
    };
    std::vector<wb_block> wb_blocks;
};

} // namespace

struct cohere_v2_context {
    // Batch workers borrow the caller's loaded weights until the dispatch joins.
    explicit cohere_v2_context(model* shared = nullptr) : m(shared ? *shared : owned) {}
    cohere_v2_context_params params{};
    model owned;
    model& m;
    int batch_workers = 1;
    // Opt-in local, identity-bound CPU draft head. Batch workers never borrow it.
    std::unique_ptr<core_cohere_spec_head::Model> spec_head;
    ggml_backend_t backend = nullptr, backend_cpu = nullptr;
    // CPU only, CRISPASR_COHERE_V2_CPU_BLAS=1: the encoder's F16/F32-weight matmuls go to ggml's BLAS backend
    // (Accelerate / OpenBLAS); everything else stays on the CPU backend.
    ggml_backend_t backend_blas = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::vector<uint8_t> compute_meta;
    // decoder state
    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;
    ggml_tensor *kv_k = nullptr, *kv_v = nullptr;
    ggml_context* cross_ctx = nullptr;
    ggml_backend_buffer_t cross_buf = nullptr;
    std::vector<ggml_tensor*> cross_k, cross_vt; // per layer: K (hd, T_enc, H), V^T (T_enc, hd, H)
    int cross_T = 0;
    bool trim = false; // discard reusable scheduler arenas and self KV between transcriptions
    // options (env, read at init): decoder graph reuse, flash attention, F16 cross K/V
    bool graph_cache = false, flash = false, cross_f16 = false;
    // CRISPASR_COHERE_V2_DIRECT_CONV (default on Metal): subsampling front end with the direct conv kernels
    // instead of im2col + mul_mat (the 3x3 conv has a K=9 inner dim, the depthwise one is 256 tiny matmuls).
    bool direct_conv = false;
    // CRISPASR_COHERE_V2_CHANNELS_FIRST (default on x86 CPUs): encoder convolutions on (channels, ...) tensors. The
    // pointwise ones are then plain mat-muls and the depthwise ones vectorise over the channels; the (F, T, C) kernels
    // spend most of their time gathering and scattering channels that lie F * T values apart.
    bool channels_first = false;
    // CRISPASR_COHERE_V2_GQA_BROADCAST (default on Metal): decoder self-attention without the per-step repeat + cont of
    // the K/V history (mul_mat broadcasts the KV heads).
    bool gqa_broadcast = false;
    int verify_rows = 0; // rows per exact CPU verification tile; 0 = not checked yet
    // CRISPASR_COHERE_V2_BATCH=N (default 8 on Metal, greedy only): long audio is decoded N chunks at a time in one graph
    // (lockstep; per-chunk self KV and cross K/V, padded cross keys masked). 1 = one chunk at a time.
    int batch = 1;
    // CRISPASR_COHERE_V2_BATCH_BEAM (default on Metal): -bs N decodes all beams in one graph per step
    // (beam KV in batch slots, reordered in-graph; cross K/V shared) instead of one graph per beam.
    bool batch_beam = false;
    // CRISPASR_COHERE_V2_ENC_FLASH=1: encoder attention via flash_attn_ext on the permuted Q/K/V views
    // (no cont / F16 casts, as core fastconformer). CRISPASR_COHERE_V2_FUSED_GLU=1: conv-module GLU as one
    // ggml_siglu_swapped instead of view + sigmoid + mul.
    bool enc_flash = false, fused_glu = false;
    // CRISPASR_COHERE_V2_STEP_CACHE=1: single-token decoder steps reuse one graph per narrow KV bucket
    // (core_step_cache: persistent gallocr, computed on the backend without the scheduler).
    // CRISPASR_COHERE_V2_STEP_CACHE_WIDTH sets the bucket width (default 16).
    core_step_cache::Cache step_cache;
    // CRISPASR_COHERE_V2_KSTEP=K (default 4 on Metal; greedy, single sequence): K decode steps per graph, the next token chosen
    // by an in-graph argmax; one GPU round trip per K tokens. The host re-derives every token from the
    // returned logits and restarts the block where they disagree, so the output equals the per-step loop.
    int kstep = 0;
    // CRISPASR_COHERE_V2_KSTEP_BATCH=K (default 8 on Metal): the same for the batched long-audio decode (one argmax
    // per chunk; static-shape per-block graphs, output byte-identical to K=0; decode ~-12% on 3-5 chunks).
    int kstep_batch = 0;
    core_step_cache::Cache kstep_cache;
    // CRISPASR_COHERE_V2_KSTEP_PIPE: pipelined K-step. The next block is queued on the GPU before the host reads
    // the current one; it starts from argmax(kcarry), the device copy of the current block's last logits. Two
    // slots (separate allocations) x two variants (fresh: first token from the host; chained: from kcarry).
    bool kpipe = false, view_kv = false;
    // Opt-in, no gain measured: CRISPASR_COHERE_V2_FUSED_QKV / _FUSED_GATE_UP stack the decoder's Q/K/V (and FFN
    // gate/up) weights at load time into one matrix each (a byte concatenation of rows): 5 mat-vecs per layer
    // become 2, but the separate ones already overlap on Metal.
    bool fused_qkv = false, fused_gate_up = false;
    ggml_context* fuse_ctx = nullptr;
    ggml_backend_buffer_t fuse_buf = nullptr;
    core_step_cache::Cache kpipe_cache[2][2];
    ggml_context* kcarry_ctx = nullptr;
    ggml_backend_buffer_t kcarry_buf = nullptr;
    ggml_tensor* kcarry = nullptr; // F32 [vocab]
    ggml_backend_event_t kpipe_ev[2] = {nullptr, nullptr};
    int kstep_runs = 0, kstep_used = 0; // bench: blocks run, steps consumed
    // Contextual biasing (cohere_v2_set_hotwords), on the Parakeet trie (core/asr_context_bias.h): greedy
    // decoding adds hotword_boost to the logits of the tokens that start a hotword (unless the token has fewer
    // than two letters or numbers), twice that to the tokens that continue one already started, and a word's
    // own "^weight" to the token that completes it.
    core_context_bias::Trie hotword_trie;
    float hotword_boost = 2.0f;
    float frequency_penalty = 0.0f; // greedy: subtracted per earlier occurrence in the chunk; 0 = off
    int chunk_s = 0;                // caller's chunk length; 0 = the model's
    // CRISPASR_COHERE_V2_BOUNDARY_FIX=1 (opt-in, #746): repair the casing of the first word after an internal
    // chunk cut that falls mid-sentence, from a re-decode of [cut - lead, cut + tail] seconds
    // (CRISPASR_COHERE_V2_BOUNDARY_LEAD / _TAIL). CRISPASR_COHERE_V2_DEBUG=1 logs every candidate boundary.
    bool boundary_fix = false, debug = false;
    float boundary_lead_s = 4.0f, boundary_tail_s = 3.0f;
    // Nominal chunk overlap, extended to a nearby quiet start when possible.
    float overlap_s = 0.0f;
    struct {
        int B = 0, Tmax = 0, Bc = 0; // B self-KV slots; Bc cross K/V slots (1 = shared, broadcast)
        ggml_context* ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *kv_k = nullptr, *kv_v = nullptr; // (hd, ctx_len, n_kv, L * B), slot il * B + b
        std::vector<ggml_tensor*> ck, cvt;            // per layer: K (hd, Tmax, H, Bc), V^T (Tmax, hd, H, Bc)
        std::vector<int> T_enc;
    } bt;
    // CRISPASR_COHERE_V2_BENCH: where a decoder step's time goes (ms, summed over steps)
    struct {
        double build = 0, alloc = 0, set = 0, run = 0, get = 0;
        int steps = 0;
    } step_prof;
    struct {
        ggml_backend_sched_t sched = nullptr;
        std::vector<uint8_t> meta;
        ggml_context* g = nullptr;
        ggml_cgraph* gf = nullptr;
        int lk = 0;
    } dec_cache;
};

namespace {

ggml_tensor* req(model& m, const std::string& n) {
    return core_gguf::require(m.tensors, n.c_str(), kTag);
}

std::vector<float> to_f32(ggml_tensor* t) {
    std::vector<float> out((size_t)ggml_nelements(t));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
    } else {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        ggml_get_type_traits(t->type)->to_float(raw.data(), out.data(), (int64_t)out.size());
    }
    return out;
}

std::string key(const char* k) {
    return std::string(kKP) + k;
}

std::vector<int64_t> kv_int_array(gguf_context* g, const std::string& k) {
    std::vector<int64_t> out;
    const int64_t id = gguf_find_key(g, k.c_str());
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY)
        return out;
    const enum gguf_type t = gguf_get_arr_type(g, id);
    const size_t n = gguf_get_arr_n(g, id);
    const void* d = gguf_get_arr_data(g, id);
    for (size_t i = 0; i < n; i++) {
        switch (t) {
        case GGUF_TYPE_INT32:
            out.push_back(((const int32_t*)d)[i]);
            break;
        case GGUF_TYPE_UINT32:
            out.push_back(((const uint32_t*)d)[i]);
            break;
        case GGUF_TYPE_INT64:
            out.push_back(((const int64_t*)d)[i]);
            break;
        case GGUF_TYPE_UINT64:
            out.push_back((int64_t)((const uint64_t*)d)[i]);
            break;
        default:
            return {};
        }
    }
    return out;
}

// Fold the inference-mode BatchNorm into the depthwise conv: w *= s, b = (b - mean) * s + beta,
// s = gamma / sqrt(var + eps). PyTorch's BatchNorm1d default eps (1e-5); the GGUF stores the
// raw statistics, so the fold is exact up to that constant.
void fold_batchnorm(model& m) {
    const int d = m.hp.enc_d, k = m.hp.conv_k;
    for (auto& L : m.enc) {
        GGML_ASSERT(L.dw_w->type == GGML_TYPE_F32 && L.dw_b->type == GGML_TYPE_F32);
        auto mean = to_f32(L.bn_mean), var = to_f32(L.bn_var), g = to_f32(L.bn_w), beta = to_f32(L.bn_b);
        auto w = to_f32(L.dw_w), b = to_f32(L.dw_b);
        for (int c = 0; c < d; c++) {
            const float s = g[c] / std::sqrt(var[c] + 1e-5f);
            for (int i = 0; i < k; i++)
                w[(size_t)c * k + i] *= s;
            b[c] = (b[c] - mean[c]) * s + beta[c];
        }
        ggml_backend_tensor_set(L.dw_w, w.data(), 0, w.size() * sizeof(float));
        ggml_backend_tensor_set(L.dw_b, b.data(), 0, b.size() * sizeof(float));
    }
}

bool load(model& m, const char* path, ggml_backend_t backend) {
    gguf_context* g = core_gguf::open_metadata(path);
    if (!g)
        return false;
    const std::string arch = core_gguf::kv_str(g, "general.architecture", "");
    if (arch != "cohere-transcribe-v2") {
        fprintf(stderr, "%s: '%s' has architecture '%s', expected 'cohere-transcribe-v2'\n", kTag, path, arch.c_str());
        core_gguf::free_metadata(g);
        return false;
    }
    auto& hp = m.hp;
    auto u = [&](const char* k, int& v) { v = (int)core_gguf::kv_u32(g, key(k).c_str(), (uint32_t)v); };
    auto f = [&](const char* k, float& v) { v = core_gguf::kv_f32(g, key(k).c_str(), v); };
    u("vocab_size", hp.vocab);
    u("encoder.n_layers", hp.enc_layers);
    u("encoder.d_model", hp.enc_d);
    u("encoder.n_heads", hp.enc_heads);
    u("encoder.ffn_dim", hp.enc_ffn);
    u("encoder.conv_kernel", hp.conv_k);
    u("encoder.subsampling_channels", hp.sub_ch);
    f("encoder.rms_norm_eps", hp.enc_eps);
    f("encoder.rope_theta", hp.enc_rope_theta);
    f("encoder.ff_residual_scale", hp.ff_scale);
    u("decoder.n_layers", hp.dec_layers);
    u("decoder.d_model", hp.dec_d);
    u("decoder.n_heads", hp.dec_heads);
    u("decoder.n_kv_heads", hp.dec_kv_heads);
    u("decoder.head_dim", hp.dec_hd);
    u("decoder.ffn_dim", hp.dec_ffn);
    u("decoder.max_ctx", hp.max_ctx);
    f("decoder.rms_norm_eps", hp.dec_eps);
    f("decoder.rope_theta", hp.dec_rope_theta);
    u("decoder.start_token_id", hp.start_token);
    u("decoder.max_length", hp.max_length);
    u("ctc.vocab_size", hp.ctc_vocab);
    u("audio.sample_rate", hp.sample_rate);
    u("audio.n_mels", hp.n_mels);
    u("audio.n_fft", hp.n_fft);
    u("audio.hop_length", hp.hop);
    u("audio.win_length", hp.win);
    u("audio.max_clip_s", hp.max_clip_s);
    u("audio.overlap_chunk_s", hp.chunk_search_s);
    f("audio.preemphasis", hp.preemph);
    f("audio.dither", hp.dither);
    u("ctc.layer", hp.ctc_layer);
    u("wb.layer", hp.wb_layer);
    u("wb.window_frames", hp.wb_window);
    u("wb.min_duration_frames", hp.wb_min_dur);
    f("wb.penalty", hp.wb_penalty);
    for (int64_t v : kv_int_array(g, key("wb.dilations")))
        m.wb_dilations.push_back((int)v);
    {
        m.ctc_labels = core_gguf::kv_str_array(g, key("ctc.vocab").c_str());
        for (size_t i = 0; i < m.ctc_labels.size(); i++)
            m.ctc_vocab.emplace(m.ctc_labels[i], (int)i);
        m.ctc_blank = m.ctc_labels.empty() ? -1 : (int)m.ctc_labels.size();
        auto table = [&](const char* cps, const char* tos, std::unordered_map<uint32_t, std::string>& dst) {
            const auto cp = kv_int_array(g, key(cps));
            const auto to = core_gguf::kv_str_array(g, key(tos).c_str());
            for (size_t i = 0; i < cp.size() && i < to.size(); i++)
                dst.emplace((uint32_t)cp[i], to[i]);
        };
        table("text.nfkc_cp", "text.nfkc_to", m.nfkc);
        table("text.casefold_cp", "text.casefold_to", m.casefold);
        const auto types = kv_int_array(g, "tokenizer.ggml.token_type");
        const auto merges = core_gguf::kv_str_array(g, "tokenizer.ggml.merges");
        for (size_t i = 0; i < merges.size(); i++)
            m.merge_rank.emplace(merges[i], (int32_t)i);
        m.spm_vocab_types = types;
    }
    hp.bos = (int)core_gguf::kv_u32(g, "tokenizer.ggml.bos_token_id", (uint32_t)hp.bos);
    hp.eos = (int)core_gguf::kv_u32(g, "tokenizer.ggml.eos_token_id", (uint32_t)hp.eos);
    m.vocab = core_gguf::kv_str_array(g, "tokenizer.ggml.tokens");
    m.langs = core_gguf::kv_str_array(g, key("supported_languages").c_str());
    m.modes = core_gguf::kv_str_array(g, key("transcript_modes").c_str());
    m.prompt_template = core_gguf::kv_str_array(g, key("prompt_template").c_str());
    m.auto_lang_token = core_gguf::kv_str(g, key("auto_language_token").c_str(), "<|unklang|>");
    core_gguf::free_metadata(g);
    if ((int)m.vocab.size() != hp.vocab || m.prompt_template.empty()) {
        fprintf(stderr, "%s: bad tokenizer/prompt metadata (vocab %zu, template %zu)\n", kTag, m.vocab.size(),
                m.prompt_template.size());
        return false;
    }
    for (size_t i = 0; i < m.vocab.size(); i++) {
        m.tok2id.emplace(m.vocab[i], (int)i);
        if (i >= m.spm_vocab_types.size() || m.spm_vocab_types[i] != 3) // special tokens are never BPE output
            m.spm_tok2id.emplace(m.vocab[i], (int32_t)i);
    }

    // CPU: weights used only as src[0] of a 2-D mul_mat with an F32 activation go to ggml's repack
    // buffer type (interleaved layouts with faster GEMM kernels; on x86 for Q4_0/Q4_K). Everything
    // else - the embedding (also read by get_rows), norms, convs, the timestamp heads - stays
    // in the default buffer. CRISPASR_GGUF_REPACK=0 disables it.
    auto is_matmul_weight = [](const char* name, void*) -> bool {
        static const char* suffixes[] = {
            ".ff1.gate.weight", ".ff1.up.weight",   ".ff1.down.weight",    ".ff1.gate_up.weight", ".ff2.gate.weight",
            ".ff2.up.weight",   ".ff2.down.weight", ".ff2.gate_up.weight", ".attn.q.weight",      ".attn.k.weight",
            ".attn.v.weight",   ".attn.qkv.weight", ".attn.out.weight",    ".conv.pw1.weight",    ".conv.pw2.weight",
            ".attn_q.weight",   ".attn_k.weight",   ".attn_v.weight",      ".attn_qkv.weight",    ".attn_o.weight",
            ".cross_q.weight",  ".cross_k.weight",  ".cross_v.weight",     ".cross_o.weight",     ".ffn_gate.weight",
            ".ffn_up.weight",   ".ffn_down.weight", ".ffn_gate_up.weight"};
        const std::string n = name;
        if (n == "enc.pre.out.weight" || n == "enc.bridge.weight")
            return true;
        if (n.rfind("enc.blk.", 0) != 0 && n.rfind("dec.blk.", 0) != 0)
            return false;
        for (const char* suf : suffixes) {
            const size_t l = std::strlen(suf);
            if (n.size() > l && n.compare(n.size() - l, l, suf) == 0)
                return true;
        }
        return false;
    };
    core_gguf::WeightLoad wl;
    int n_repacked = 0;
    const bool loaded =
        core_cpu_backend::is_cpu(backend)
            ? core_gguf::load_weights_repack_if_faster(path, backend, is_matmul_weight, nullptr, kTag, wl, &n_repacked,
                                                       /*on_others=*/true)
            : core_gguf::load_weights(path, backend, kTag, wl);
    if (!loaded)
        return false;
    m.ctx = wl.ctx;
    m.buf = wl.buf;
    m.buf_cpu = wl.buf_cpu;
    m.n_repacked = n_repacked;
    m.tensors = std::move(wl.tensors);

    m.mel_fb = to_f32(req(m, "fe.mel_fb"));
    m.window = to_f32(req(m, "fe.window"));
    // The checkpoint holds both rounded to bf16; transformers computes them, so use the exact values too.
    core_mel::restore_rounded_frontend(m.window, m.mel_fb, m.hp.sample_rate, m.hp.n_fft, m.hp.n_mels);
    for (int i : {0, 2, 3, 5, 6}) {
        m.pre_w[i] = req(m, "enc.pre.conv." + std::to_string(i) + ".weight");
        m.pre_b[i] = req(m, "enc.pre.conv." + std::to_string(i) + ".bias");
    }
    m.pre_out_w = req(m, "enc.pre.out.weight");
    m.pre_out_b = req(m, "enc.pre.out.bias");
    m.enc_out_norm = req(m, "enc.out_norm.weight");
    m.bridge_w = req(m, "enc.bridge.weight");
    m.emb = req(m, "dec.emb.weight");
    // Every decoded token multiplies by the whole tied head.
    if (core_cpu_backend::is_cpu(backend) && !core_env::explicitly_off("CRISPASR_COHERE_V2_PACKED_HEAD"))
        m.packed_head = core_gguf::packed_copy(m.emb, backend, /*prefer_amx=*/true, m.head_ctx, m.head_buf);
    m.dec_out_norm = req(m, "dec.out_norm.weight");
    m.ctc_w = req(m, "ctc.weight");
    m.ctc_b = req(m, "ctc.bias");
    m.wb_enc_w = req(m, "wb.enc_proj.weight");
    m.wb_enc_b = req(m, "wb.enc_proj.bias");
    m.wb_mel_w = req(m, "wb.mel_proj.weight");
    m.wb_mel_b = req(m, "wb.mel_proj.bias");
    m.wb_sub = req(m, "wb.sub");
    m.wb_out_w = req(m, "wb.out.weight");
    m.wb_out_b = req(m, "wb.out.bias");
    for (size_t j = 0; j < m.wb_dilations.size(); j++) {
        const std::string p = "wb.blk." + std::to_string(j) + ".";
        m.wb_blocks.push_back({req(m, p + "norm.weight"), req(m, p + "norm.bias"), req(m, p + "conv.weight"),
                               req(m, p + "conv.bias"), req(m, p + "pw.weight"), req(m, p + "pw.bias")});
    }

    m.enc.resize(hp.enc_layers);
    for (int i = 0; i < hp.enc_layers; i++) {
        const std::string p = "enc.blk." + std::to_string(i) + ".";
        auto& L = m.enc[i];
        auto opt = [&](const std::string& n) { return core_gguf::try_get(m.tensors, n.c_str()); };
        L.ff1_norm = req(m, p + "ff1.norm.weight");
        L.ff1_gu_w = opt(p + "ff1.gate_up.weight");
        L.ff1_gu_b = opt(p + "ff1.gate_up.bias");
        L.ff1_gate_w = L.ff1_gu_w ? nullptr : req(m, p + "ff1.gate.weight");
        L.ff1_gate_b = L.ff1_gu_w ? nullptr : req(m, p + "ff1.gate.bias");
        L.ff1_up_w = L.ff1_gu_w ? nullptr : req(m, p + "ff1.up.weight");
        L.ff1_up_b = L.ff1_gu_w ? nullptr : req(m, p + "ff1.up.bias");
        L.ff1_down_w = req(m, p + "ff1.down.weight");
        L.ff1_down_b = req(m, p + "ff1.down.bias");
        L.attn_norm = req(m, p + "attn.norm.weight");
        L.qkv_w = opt(p + "attn.qkv.weight");
        L.q_w = L.qkv_w ? nullptr : req(m, p + "attn.q.weight");
        L.k_w = L.qkv_w ? nullptr : req(m, p + "attn.k.weight");
        L.v_w = L.qkv_w ? nullptr : req(m, p + "attn.v.weight");
        L.q_norm = req(m, p + "attn.q_norm.weight");
        L.k_norm = req(m, p + "attn.k_norm.weight");
        L.o_w = req(m, p + "attn.out.weight");
        L.o_b = req(m, p + "attn.out.bias");
        L.conv_norm = req(m, p + "conv.norm.weight");
        L.pw1_w = req(m, p + "conv.pw1.weight");
        L.pw1_b = req(m, p + "conv.pw1.bias");
        L.dw_w = req(m, p + "conv.dw.weight");
        L.dw_b = req(m, p + "conv.dw.bias");
        L.bn_w = req(m, p + "conv.bn.weight");
        L.bn_b = req(m, p + "conv.bn.bias");
        L.bn_mean = req(m, p + "conv.bn.mean");
        L.bn_var = req(m, p + "conv.bn.var");
        L.pw2_w = req(m, p + "conv.pw2.weight");
        L.pw2_b = req(m, p + "conv.pw2.bias");
        L.ff2_norm = req(m, p + "ff2.norm.weight");
        L.ff2_gu_w = opt(p + "ff2.gate_up.weight");
        L.ff2_gu_b = opt(p + "ff2.gate_up.bias");
        L.ff2_gate_w = L.ff2_gu_w ? nullptr : req(m, p + "ff2.gate.weight");
        L.ff2_gate_b = L.ff2_gu_w ? nullptr : req(m, p + "ff2.gate.bias");
        L.ff2_up_w = L.ff2_gu_w ? nullptr : req(m, p + "ff2.up.weight");
        L.ff2_up_b = L.ff2_gu_w ? nullptr : req(m, p + "ff2.up.bias");
        L.ff2_down_w = req(m, p + "ff2.down.weight");
        L.ff2_down_b = req(m, p + "ff2.down.bias");
    }
    m.dec.resize(hp.dec_layers);
    for (int i = 0; i < hp.dec_layers; i++) {
        const std::string p = "dec.blk." + std::to_string(i) + ".";
        auto& L = m.dec[i];
        L.attn_norm = req(m, p + "attn_norm.weight");
        L.qkv_w = core_gguf::try_get(m.tensors, (p + "attn_qkv.weight").c_str());
        L.q_w = L.qkv_w ? nullptr : req(m, p + "attn_q.weight");
        L.k_w = L.qkv_w ? nullptr : req(m, p + "attn_k.weight");
        L.v_w = L.qkv_w ? nullptr : req(m, p + "attn_v.weight");
        L.o_w = req(m, p + "attn_o.weight");
        L.q_norm = req(m, p + "attn_q_norm.weight");
        L.k_norm = req(m, p + "attn_k_norm.weight");
        L.cross_norm = req(m, p + "cross_norm.weight");
        L.cq_w = req(m, p + "cross_q.weight");
        L.ck_w = req(m, p + "cross_k.weight");
        L.cv_w = req(m, p + "cross_v.weight");
        L.co_w = req(m, p + "cross_o.weight");
        L.cq_norm = req(m, p + "cross_q_norm.weight");
        L.ck_norm = req(m, p + "cross_k_norm.weight");
        L.ffn_norm = req(m, p + "ffn_norm.weight");
        L.gate_up_w = core_gguf::try_get(m.tensors, (p + "ffn_gate_up.weight").c_str());
        L.gate_w = L.gate_up_w ? nullptr : req(m, p + "ffn_gate.weight");
        L.up_w = L.gate_up_w ? nullptr : req(m, p + "ffn_up.weight");
        L.down_w = req(m, p + "ffn_down.weight");
    }
    fold_batchnorm(m);
    return true;
}

// ---- graph helpers ---------------------------------------------------------

ggml_tensor* rms(ggml_context* g, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(g, ggml_rms_norm(g, x, eps), w);
}

// CRISPASR_COHERE_V2_MATMUL_F32=1 (opt-in): tag the weight matmuls (FFN, pointwise convs, projections)
// GGML_PREC_F32. Cohere's precision notes: the SwiGLU product feeding the FFN down projection peaks ~44k
// on the 2B, little f16 headroom. CPU accumulates in F32 anyway and CrispASR's CUDA cuBLAS patch already
// avoids F16 accumulation; on Metal the tag selects the slower high-precision kernels, so it stays off
// until a 2B A/B shows a quality difference.
bool g_matmul_f32 = [] {
    const char* v = std::getenv("CRISPASR_COHERE_V2_MATMUL_F32");
    return v && *v && std::strcmp(v, "0") != 0;
}();

ggml_tensor* mm32(ggml_context* g, ggml_tensor* w, ggml_tensor* x) {
    ggml_tensor* y = ggml_mul_mat(g, w, x);
    if (g_matmul_f32)
        ggml_prec_set_acc(y, GGML_PREC_F32);
    return y;
}

ggml_tensor* lin(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
    ggml_tensor* y = mm32(g, w, x);
    return b ? ggml_add(g, y, b) : y;
}

ggml_tensor* swiglu_b(ggml_context* g, ggml_tensor* x, ggml_tensor* gw, ggml_tensor* gb, ggml_tensor* uw,
                      ggml_tensor* ub, ggml_tensor* dw, ggml_tensor* db) {
    ggml_tensor* h = ggml_mul(g, ggml_silu(g, lin(g, x, gw, gb)), lin(g, x, uw, ub));
    return lin(g, h, dw, db);
}

// Eager attention. q: (hd, Tq, H), k: (hd, Tk, H), vt: (Tk, hd, H) -> (hd*H, Tq).
ggml_tensor* attend(ggml_context* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* vt, ggml_tensor* mask, float scale) {
    const int hd = (int)q->ne[0], Tq = (int)q->ne[1], H = (int)q->ne[2];
    ggml_tensor* s = ggml_mul_mat(g, k, q); // (Tk, Tq, H)
    ggml_prec_set_acc(s, GGML_PREC_F32);
    s = ggml_soft_max_ext(g, s, mask, scale, 0.0f);
    ggml_tensor* o = ggml_mul_mat(g, vt, s);          // (hd, Tq, H)
    o = ggml_cont(g, ggml_permute(g, o, 0, 2, 1, 3)); // (hd, H, Tq)
    return ggml_reshape_2d(g, o, hd * H, Tq);
}

// Flash attention (CRISPASR_COHERE_V2_FLASH=1). q: (hd, Tq, H) F32; k, v: (hd, Tk, H). K/V go to F16 for
// the kernel; accumulation stays F32. Returns (hd*H, Tq), like attend().
ggml_tensor* attend_flash(ggml_context* g, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* mask,
                          float scale) {
    const int hd = (int)q->ne[0], Tq = (int)q->ne[1], H = (int)q->ne[2];
    if (k->type != GGML_TYPE_F16)
        k = ggml_cast(g, k, GGML_TYPE_F16);
    if (v->type != GGML_TYPE_F16)
        v = ggml_cast(g, v, GGML_TYPE_F16);
    ggml_tensor* o = ggml_flash_attn_ext(g, q, k, v, mask, scale, 0.0f, 0.0f); // (hd, H, Tq)
    ggml_prec_set_acc(o, GGML_PREC_F32);
    return ggml_reshape_2d(g, o, hd * H, Tq);
}

void mark_out(ggml_context* g, ggml_cgraph* gf, ggml_tensor* t, const char* name) {
    t = ggml_cont(g, t);
    ggml_set_name(t, name);
    ggml_set_output(t);
    ggml_build_forward_expand(gf, t);
}

struct graph_ctx {
    ggml_context* g;
    ggml_cgraph* gf;
};

graph_ctx new_graph(cohere_v2_context* c) {
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), true};
    graph_ctx r;
    r.g = ggml_init(ip);
    r.gf = ggml_new_graph_custom(r.g, kGraphNodes, false);
    return r;
}

bool ensure_sched(cohere_v2_context* c) {
    if (c->sched)
        return true;
    if (c->backend_blas) { // ggml wants the CPU backend last; placement is explicit (pin_blas below)
        ggml_backend_t be[2] = {c->backend_blas, c->backend_cpu};
        c->sched = ggml_backend_sched_new(be, nullptr, 2, kGraphNodes, false, false);
        return c->sched != nullptr;
    }
    ggml_backend_t be[2] = {c->backend, c->backend_cpu};
    c->sched = ggml_backend_sched_new(be, nullptr, c->backend != c->backend_cpu ? 2 : 1, kGraphNodes, false, false);
    return c->sched != nullptr;
}

// The pinned ggml allocator updates process-wide trace counters even when tracing
// is off. Serialize allocation between batch workers, never graph execution.
bool allocate_graph(cohere_v2_context* c, ggml_backend_sched_t sched, ggml_cgraph* gf) {
    if (c->batch_workers == 1)
        return ggml_backend_sched_alloc_graph(sched, gf);
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    return ggml_backend_sched_alloc_graph(sched, gf);
}

bool compute(cohere_v2_context* c, ggml_cgraph* gf, const char* what) {
    if (!ensure_sched(c))
        return false;
    ggml_backend_sched_reset(c->sched);
    // ggml_backend_sched places graph inputs on the CPU, and a weightless op that reads only an input stays
    // there: one CPU split (copy down, sync, copy up) for the word boundary head's mel transpose.
    if (ggml_tensor* t = ggml_graph_get_tensor(gf, "mel_t");
        t && !core_cpu_backend::is_cpu(c->backend) && ggml_backend_supports_op(c->backend, t))
        ggml_backend_sched_set_tensor_backend(c->sched, t, c->backend);
    if (c->backend_blas) // BLAS only for wide matmuls over F16/F32 weights (the encoder); it would take every one
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            ggml_tensor* n = ggml_graph_node(gf, i);
            const bool wide = n->op == GGML_OP_MUL_MAT && n->src[0] &&
                              (n->src[0]->type == GGML_TYPE_F16 || n->src[0]->type == GGML_TYPE_F32) && n->src[1] &&
                              n->src[1]->ne[1] >= 32;
            ggml_backend_sched_set_tensor_backend(
                c->sched, n, wide && ggml_backend_supports_op(c->backend_blas, n) ? c->backend_blas : c->backend_cpu);
        }
    if (!allocate_graph(c, c->sched, gf)) {
        // A failed split can leave source rewrites pending. Discard the scheduler
        // before another graph overwrites this one's arena.
        ggml_backend_sched_free(c->sched);
        c->sched = nullptr;
        fprintf(stderr, "%s: %s graph alloc failed\n", kTag, what);
        return false;
    }
    return true;
}

bool run(cohere_v2_context* c, ggml_cgraph* gf, const char* what) {
    // CRISPASR_SCHED_PROFILE=1: per-node wall-clock profile of every graph (relative hotspots only).
    if (core_sched_prof::compute(c->sched, gf, what) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "%s: %s compute failed\n", kTag, what);
        return false;
    }
    return true;
}

void get(ggml_cgraph* gf, const char* name, float* dst, size_t n) {
    ggml_backend_tensor_get(ggml_graph_get_tensor(gf, name), dst, 0, n * sizeof(float));
}

// ---- front end ---------------------------------------------------------------

std::vector<float> compute_mel(const model& m, const float* samples, int n, int& T, int n_threads = 0) {
    const auto& hp = m.hp;
    // Dither as in the checkpoint's feature extractor: N(0, dither^2) noise on every sample, seeded by the chunk's
    // length so it is deterministic. Without it digital silence (all zeros) makes every mel bin the same constant,
    // the per-feature normalization turns that into an all-zero input the model never saw in training, and the
    // decoder loops on an invented sentence instead of returning nothing (#643). The noise itself differs from
    // torch's generator; at 1e-5 only its presence matters. CRISPASR_COHERE_V2_DITHER overrides the amount (0 = off).
    float dither = hp.dither;
    if (const char* v = std::getenv("CRISPASR_COHERE_V2_DITHER"); v && *v)
        dither = (float)std::atof(v);
    std::vector<float> in;
    if (dither > 0.0f && n > 0) {
        in.assign(samples, samples + n);
        core_dither::add_gaussian(in.data(), n, dither, (uint32_t)n, n_threads > 0 ? n_threads : 4);
        samples = in.data();
    }
    // Pre-emphasis as in the checkpoint's feature extractor (first sample unchanged).
    std::vector<float> pe((size_t)n);
    if (n > 0)
        pe[0] = samples[0];
    for (int i = 1; i < n; i++)
        pe[i] = samples[i] - hp.preemph * samples[i - 1];
    core_mel::Params p;
    p.n_threads = n_threads;
    p.n_fft = hp.n_fft;
    p.hop_length = hp.hop;
    p.win_length = hp.win;
    p.n_mels = hp.n_mels;
    p.log_base = core_mel::LogBase::Ln;
    p.log_guard = core_mel::LogGuard::AddEpsilon;
    p.log_eps = (float)(1.0 / (1 << 24));
    p.norm = core_mel::Normalization::PerFeatureZ;
    p.layout = core_mel::Layout::TimeMels;
    p.center_pad = true;
    // The STFT gives n / hop + 1 frames, but the feature extractor's valid length (attention
    // mask, normalization statistics, chunk offsets, the boundary head) is n / hop: the last
    // frame is masked out. Masked frames act as zero padding in the encoder, so dropping it
    // is equivalent.
    p.drop_last_frame = true;
    return core_mel::compute(pe.data(), n, m.window.data(), hp.win, m.mel_fb.data(), hp.n_fft / 2 + 1,
                             core_fft::fft_radix2_wrapper, p, T);
}

// ---- encoder -------------------------------------------------------------------

// Word boundary head graph: h (d_enc, T_enc) states of encoder block wb_layer, mel (n_mels, T_mel)
// -> logits (T_mel, 2), row-major per channel: [0..T_mel) word start, [T_mel..2T_mel) word end.
ggml_tensor* build_boundary(ggml_context* g, const model& m, ggml_tensor* e, ggml_tensor* mi, int T_enc, int T_mel) {
    const int H = (int)m.wb_enc_w->ne[1], S = (int)m.wb_sub->ne[1];
    // encoder states spread over the sub-frames: (H, S, T_enc) -> (H, S * T_enc), truncated / padded to T_mel
    ggml_tensor* x = lin(g, e, m.wb_enc_w, m.wb_enc_b); // (H, T_enc)
    x = ggml_repeat_4d(g, ggml_reshape_3d(g, x, H, 1, T_enc), H, S, T_enc, 1);
    x = ggml_add(g, x, m.wb_sub);
    x = ggml_reshape_2d(g, x, H, S * T_enc);
    if (S * T_enc >= T_mel)
        x = ggml_view_2d(g, x, H, T_mel, x->nb[1], 0);
    else
        x = ggml_pad(g, x, 0, T_mel - S * T_enc, 0, 0);
    x = ggml_cont(g, ggml_transpose(g, x)); // (T_mel, H): time is the fast axis for conv_1d

    auto bias_t = [&](ggml_tensor* b) { return ggml_reshape_2d(g, b, 1, b->ne[0]); };
    ggml_tensor* mt = ggml_cont(g, ggml_transpose(g, mi)); // (T_mel, n_mels)
    ggml_set_name(mt,
                  "mel_t"); // pinned to the main backend in compute(): weightless, it would follow the input to the CPU
    const int mk = (int)m.wb_mel_w->ne[0];
    x = ggml_add(g, x, ggml_add(g, ggml_conv_1d(g, m.wb_mel_w, mt, 1, mk / 2, 1), bias_t(m.wb_mel_b)));
    for (size_t j = 0; j < m.wb_blocks.size(); j++) {
        const auto& B = m.wb_blocks[j];
        const int dil = m.wb_dilations[j], k = (int)B.conv_w->ne[0];
        // GroupNorm(1 group): over all channels and frames
        ggml_tensor* n =
            ggml_reshape_2d(g, ggml_norm(g, ggml_reshape_1d(g, ggml_cont(g, x), (int64_t)T_mel * H), 1e-5f), T_mel, H);
        n = ggml_add(g, ggml_mul(g, n, bias_t(B.norm_w)), bias_t(B.norm_b));
        ggml_tensor* h = ggml_add(g, ggml_conv_1d(g, B.conv_w, n, 1, dil * (k / 2), dil), bias_t(B.conv_b));
        h = ggml_gelu_erf(g, h);
        h = ggml_add(g, ggml_conv_1d(g, ggml_reshape_3d(g, B.pw_w, 1, H, H), h, 1, 0, 1), bias_t(B.pw_b));
        x = ggml_add(g, x, h);
    }
    ggml_tensor* y = ggml_conv_1d(g, ggml_reshape_3d(g, m.wb_out_w, 1, H, (int)m.wb_out_w->ne[1]), x, 1, 0, 1);
    y = ggml_add(g, y, bias_t(m.wb_out_b)); // (T_mel, 2)
    y = ggml_cont(g, y);
    return y;
}

ggml_cgraph* build_encoder(cohere_v2_context* c, ggml_context* g, int T_mel, bool dump, bool want_ctc, bool want_wb,
                           int& T_out) {
    auto& m = c->m;
    const auto& hp = m.hp;
    ggml_cgraph* gf = ggml_new_graph_custom(g, kGraphNodes, false);
    const int d = hp.enc_d, H = hp.enc_heads, hd = d / H;

    ggml_tensor* mel = ggml_new_tensor_2d(g, GGML_TYPE_F32, hp.n_mels, T_mel); // (F, T): conv input W=F, H=T
    ggml_set_name(mel, "mel");
    ggml_set_input(mel);

    auto bias4 = [&](ggml_tensor* b) { return ggml_reshape_4d(g, b, 1, 1, b->ne[0], 1); };
    using core_sched_prof::section;
    const bool direct = c->direct_conv;
    auto conv = [&](ggml_tensor* w, ggml_tensor* in, int s, int p) {
        return direct ? ggml_conv_2d_direct(g, w, in, s, s, p, p, 1, 1) : ggml_conv_2d(g, w, in, s, s, p, p, 1, 1);
    };
    auto conv_dw = [&](ggml_tensor* w, ggml_tensor* in, int s, int p) {
        return direct ? ggml_conv_2d_dw_direct(g, w, in, s, s, p, p, 1, 1)
                      : ggml_conv_2d_dw(g, w, in, s, s, p, p, 1, 1);
    };
    ggml_tensor* x;
    int T;
    if (c->channels_first) {
        // One input channel: every output position is the sum of its nine inputs, each times a row of C weights.
        const int C0 = (int)m.pre_w[0]->ne[3];
        x = ggml_im2col(g, m.pre_w[0], ggml_reshape_4d(g, mel, hp.n_mels, T_mel, 1, 1), 2, 2, 1, 1, 1, 1, true,
                        GGML_TYPE_F32); // (9, F, T)
        const int F1 = (int)x->ne[1], T1 = (int)x->ne[2];
        ggml_tensor* w0 = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, m.pre_w[0], 9, C0))); // (C, 9)
        x = ggml_out_prod(g, w0, ggml_transpose(g, ggml_reshape_2d(g, x, 9, F1 * T1)));           // (C, F * T)
        x = ggml_reshape_3d(g, x, C0, F1, T1);
        x = section(ggml_silu(g, ggml_add(g, x, m.pre_b[0])), "enc.0a_conv3x3");
        x = section(ggml_add(g, core_conv_cf::depthwise(g, m.pre_w[2], x, 2, 1, 1), m.pre_b[2]), "enc.0b_dw1");
        x = section(ggml_silu(g, ggml_add(g, core_conv_cf::pointwise(g, m.pre_w[3], x), m.pre_b[3])), "enc.0c_pw1");
        x = section(ggml_add(g, core_conv_cf::depthwise(g, m.pre_w[5], x, 2, 1, 1), m.pre_b[5]), "enc.0d_dw2");
        x = section(ggml_silu(g, ggml_add(g, core_conv_cf::pointwise(g, m.pre_w[6], x), m.pre_b[6])), "enc.0e_pw2");
        T = (int)x->ne[2];
        x = ggml_cont(g, ggml_permute(g, x, 1, 0, 2, 3)); // (F', C, T'): feature index c * F' + f
        x = ggml_reshape_2d(g, x, x->ne[0] * x->ne[1], T);
    } else {
        x = conv(m.pre_w[0], mel, 2, 1);
        x = section(ggml_silu(g, ggml_add(g, x, bias4(m.pre_b[0]))), "enc.0a_conv3x3");
        x = section(ggml_add(g, conv_dw(m.pre_w[2], x, 2, 1), bias4(m.pre_b[2])), "enc.0b_dw1");
        x = section(ggml_silu(g, ggml_add(g, conv(m.pre_w[3], x, 1, 0), bias4(m.pre_b[3]))), "enc.0c_pw1");
        x = section(ggml_add(g, conv_dw(m.pre_w[5], x, 2, 1), bias4(m.pre_b[5])), "enc.0d_dw2");
        x = section(ggml_silu(g, ggml_add(g, conv(m.pre_w[6], x, 1, 0), bias4(m.pre_b[6]))), "enc.0e_pw2");
        // (F', T', C) -> torch (T', C, F') flatten: feature index c * F' + f.
        const int Fp = (int)x->ne[0], C = (int)x->ne[2];
        T = (int)x->ne[1];
        x = ggml_cont(g, ggml_permute(g, x, 0, 2, 1, 3)); // (F', C, T')
        x = ggml_reshape_2d(g, x, Fp * C, T);
    }
    x = core_sched_prof::section(lin(g, x, m.pre_out_w, m.pre_out_b), "enc.0_subsample"); // (d, T)
    if (dump)
        mark_out(g, gf, x, "d_pre");

    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);

    const float eps = hp.enc_eps, scale = 1.0f / std::sqrt((float)hd);
    const int k = hp.conv_k;
    for (int il = 0; il < hp.enc_layers; il++) {
        const auto& L = m.enc[il];
        const bool d0 = dump && il == 0;
        ggml_tensor* h = rms(g, x, L.ff1_norm, eps);
        h = L.ff1_gu_w ? lin(g, ggml_swiglu(g, lin(g, h, L.ff1_gu_w, L.ff1_gu_b)), L.ff1_down_w, L.ff1_down_b)
                       : swiglu_b(g, h, L.ff1_gate_w, L.ff1_gate_b, L.ff1_up_w, L.ff1_up_b, L.ff1_down_w, L.ff1_down_b);
        x = core_sched_prof::section(ggml_add(g, x, ggml_scale(g, h, hp.ff_scale)), "enc.1_ff1");
        if (d0)
            mark_out(g, gf, x, "d_l0_ff1");

        // RoPE + QK-norm self-attention, bidirectional.
        h = rms(g, x, L.attn_norm, eps);
        ggml_tensor *q, *kk, *v;
        if (L.qkv_w) {                                      // one matmul, then (hd, H, T) views into the [q; k; v] rows
            ggml_tensor* qkv = ggml_mul_mat(g, L.qkv_w, h); // (3d, T)
            const size_t es = ggml_element_size(qkv);
            auto part = [&](int i) { return ggml_view_3d(g, qkv, hd, H, T, hd * es, qkv->nb[1], (size_t)i * d * es); };
            q = rms(g, part(0), L.q_norm, eps);
            kk = rms(g, part(1), L.k_norm, eps);
            v = part(2);
        } else {
            q = rms(g, ggml_reshape_3d(g, ggml_mul_mat(g, L.q_w, h), hd, H, T), L.q_norm, eps);
            kk = rms(g, ggml_reshape_3d(g, ggml_mul_mat(g, L.k_w, h), hd, H, T), L.k_norm, eps);
            v = ggml_reshape_3d(g, ggml_mul_mat(g, L.v_w, h), hd, H, T);
        }
        q = ggml_rope_ext(g, q, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.enc_rope_theta, 1.f, 0.f, 1.f, 0.f, 0.f);
        kk = ggml_rope_ext(g, kk, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.enc_rope_theta, 1.f, 0.f, 1.f, 0.f, 0.f);
        ggml_tensor* att;
        if (c->enc_flash && !c->flash) { // strided (hd, T, H) views straight into the kernel
            att = ggml_flash_attn_ext(g, ggml_permute(g, q, 0, 2, 1, 3), ggml_permute(g, kk, 0, 2, 1, 3),
                                      ggml_permute(g, v, 0, 2, 1, 3), nullptr, scale, 0.0f, 0.0f); // (hd, H, T)
            att = ggml_reshape_2d(g, att, d, T);
        } else if (c->flash) {
            q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3));   // (hd, T, H)
            kk = ggml_cont(g, ggml_permute(g, kk, 0, 2, 1, 3)); // (hd, T, H)
            att = attend_flash(g, q, kk, ggml_cont(g, ggml_permute(g, v, 0, 2, 1, 3)), nullptr, scale);
        } else {
            q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3));               // (hd, T, H)
            kk = ggml_cont(g, ggml_permute(g, kk, 0, 2, 1, 3));             // (hd, T, H)
            ggml_tensor* vt = ggml_cont(g, ggml_permute(g, v, 1, 2, 0, 3)); // (T, hd, H)
            att = attend(g, q, kk, vt, nullptr, scale);
        }
        x = core_sched_prof::section(ggml_add(g, x, lin(g, att, L.o_w, L.o_b)), "enc.2_attn");
        if (d0)
            mark_out(g, gf, x, "d_l0_attn");

        // Conv module: pw1 -> GLU -> depthwise (BN folded) -> SiLU -> pw2.
        h = rms(g, x, L.conv_norm, eps);
        h = lin(g, h, L.pw1_w, L.pw1_b); // (2d, T)
        if (c->fused_glu) {
            h = ggml_siglu_swapped(g, h); // first half * sigmoid(second half)
        } else {
            ggml_tensor* gate = ggml_view_2d(g, h, d, T, h->nb[1], (size_t)d * ggml_element_size(h));
            h = ggml_mul(g, ggml_view_2d(g, h, d, T, h->nb[1], 0), ggml_sigmoid(g, gate));
        }
        ggml_tensor* dw = ggml_reshape_4d(g, L.dw_w, k, 1, 1, d);
        if (c->channels_first && T > 1) {
            h = core_conv_cf::depthwise(g, dw, ggml_reshape_3d(g, h, d, T, 1), 1, (k - 1) / 2, 0);
        } else {
            h = ggml_cont(g, ggml_transpose(g, h)); // (T, d)
            h = ggml_conv_2d_dw_direct(g, dw, ggml_reshape_4d(g, h, T, 1, d, 1), 1, 1, (k - 1) / 2, 0, 1, 1);
            h = ggml_cont(g, ggml_permute(g, h, 1, 2, 0, 3)); // (d, T)
        }
        h = ggml_reshape_2d(g, h, d, T);
        h = ggml_silu(g, ggml_add(g, h, L.dw_b));
        x = core_sched_prof::section(ggml_add(g, x, lin(g, h, L.pw2_w, L.pw2_b)), "enc.3_conv");
        if (d0)
            mark_out(g, gf, x, "d_l0_conv");

        h = rms(g, x, L.ff2_norm, eps);
        h = L.ff2_gu_w ? lin(g, ggml_swiglu(g, lin(g, h, L.ff2_gu_w, L.ff2_gu_b)), L.ff2_down_w, L.ff2_down_b)
                       : swiglu_b(g, h, L.ff2_gate_w, L.ff2_gate_b, L.ff2_up_w, L.ff2_up_b, L.ff2_down_w, L.ff2_down_b);
        x = core_sched_prof::section(ggml_add(g, x, ggml_scale(g, h, hp.ff_scale)), "enc.4_ff2");
        if (d0)
            mark_out(g, gf, x, "d_l0_ff2");
        // word timestamp heads, in the same graph: CTC logits (V_ctc, T) from block ctc_layer,
        // word boundary logits (T_mel, 2) from block wb_layer + the log-mel input
        if (want_ctc && il == hp.ctc_layer)
            mark_out(g, gf, lin(g, x, m.ctc_w, m.ctc_b), "ctc_logits");
        if (want_wb && il == hp.wb_layer)
            mark_out(g, gf, build_boundary(g, m, x, mel, T, T_mel), "wb_logits");
        if (dump) {
            char nm[32];
            snprintf(nm, sizeof(nm), "d_blk_%d", il);
            mark_out(g, gf, x, nm);
        }
    }
    x = rms(g, x, m.enc_out_norm, eps);
    ggml_set_name(x, "enc_out");
    ggml_set_output(x);
    ggml_build_forward_expand(gf, x);
    T_out = T;
    return gf;
}

bool run_encoder(cohere_v2_context* c, const float* mel, int T_mel, std::vector<float>& enc, int& T_enc, float** dumps,
                 int n_dumps, std::vector<float>* ctc_logits = nullptr, std::vector<float>* wb_logits = nullptr) {
    const auto& hp = c->m.hp;
    const bool dump = dumps && n_dumps > 0;
    graph_ctx r = new_graph(c);
    ggml_cgraph* gf = build_encoder(c, r.g, T_mel, dump, ctc_logits != nullptr, wb_logits != nullptr, T_enc);
    ggml_free(r.g);
    if (!compute(c, gf, "encoder"))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "mel"), mel, 0, (size_t)T_mel * hp.n_mels * sizeof(float));
    std::vector<int32_t> pos(T_enc);
    for (int i = 0; i < T_enc; i++)
        pos[i] = i;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pos"), pos.data(), 0, pos.size() * sizeof(int32_t));
    if (!run(c, gf, "encoder"))
        return false;
    const size_t n = (size_t)T_enc * hp.enc_d;
    enc.resize(n);
    get(gf, "enc_out", enc.data(), n);
    if (ctc_logits) {
        ctc_logits->resize((size_t)T_enc * c->m.ctc_w->ne[1]);
        get(gf, "ctc_logits", ctc_logits->data(), ctc_logits->size());
    }
    if (wb_logits) {
        wb_logits->resize((size_t)2 * T_mel);
        get(gf, "wb_logits", wb_logits->data(), wb_logits->size());
    }
    if (dump) {
        const char* fixed[5] = {"d_pre", "d_l0_ff1", "d_l0_attn", "d_l0_conv", "d_l0_ff2"};
        for (int i = 0; i < n_dumps; i++) {
            if (!dumps[i])
                continue;
            char nm[32];
            if (i < 5)
                snprintf(nm, sizeof(nm), "%s", fixed[i]);
            else if (i - 5 < hp.enc_layers)
                snprintf(nm, sizeof(nm), "d_blk_%d", i - 5);
            else
                continue;
            get(gf, nm, dumps[i], n);
        }
    }
    return true;
}

// Small single-input / single-output graphs over the encoder output.
std::vector<float> run_linear(cohere_v2_context* c, const float* enc, int T_enc, ggml_tensor* w, ggml_tensor* b,
                              const char* what) {
    graph_ctx r = new_graph(c);
    ggml_tensor* e = ggml_new_tensor_2d(r.g, GGML_TYPE_F32, c->m.hp.enc_d, T_enc);
    ggml_set_name(e, "in");
    ggml_set_input(e);
    ggml_tensor* y = lin(r.g, e, w, b);
    ggml_set_name(y, "out");
    ggml_set_output(y);
    ggml_build_forward_expand(r.gf, y);
    ggml_free(r.g);
    std::vector<float> out;
    if (!compute(c, r.gf, what))
        return out;
    ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "in"), enc, 0, (size_t)c->m.hp.enc_d * T_enc * sizeof(float));
    if (!run(c, r.gf, what))
        return out;
    out.resize((size_t)ggml_nelements(ggml_graph_get_tensor(r.gf, "out")));
    get(r.gf, "out", out.data(), out.size());
    return out;
}

// ---- decoder ---------------------------------------------------------------

void free_cross(cohere_v2_context* c) {
    // Every cached decoder graph references this chunk's cross tensors. Retire
    // them together, before freeing their storage or starting the next encoder.
    c->step_cache.clear();
    c->kstep_cache.clear();
    for (auto& row : c->kpipe_cache)
        for (auto& kc : row)
            kc.clear();
    auto& dc = c->dec_cache;
    if (dc.g) {
        ggml_free(dc.g);
        dc.g = nullptr;
        dc.gf = nullptr;
    }
    if (c->cross_buf)
        ggml_backend_buffer_free(c->cross_buf);
    if (c->cross_ctx)
        ggml_free(c->cross_ctx);
    c->cross_buf = nullptr;
    c->cross_ctx = nullptr;
    c->cross_k.clear();
    c->cross_vt.clear();
    c->cross_T = 0;
}

void free_kv(cohere_v2_context* c) {
    if (c->kv_buf)
        ggml_backend_buffer_free(c->kv_buf);
    if (c->kv_ctx)
        ggml_free(c->kv_ctx);
    c->kv_buf = nullptr;
    c->kv_ctx = nullptr;
    c->kv_k = c->kv_v = nullptr;
}

bool ensure_kv(cohere_v2_context* c) {
    if (c->kv_buf)
        return true;
    const auto& hp = c->m.hp;
    ggml_init_params ip = {2 * ggml_tensor_overhead(), nullptr, true};
    c->kv_ctx = ggml_init(ip);
    if (!c->kv_ctx)
        return false;
    const int ctx_len = std::min(hp.max_length, hp.max_ctx);
    c->kv_k = ggml_new_tensor_4d(c->kv_ctx, GGML_TYPE_F16, hp.dec_hd, ctx_len, hp.dec_kv_heads, hp.dec_layers);
    c->kv_v = ggml_new_tensor_4d(c->kv_ctx, GGML_TYPE_F16, hp.dec_hd, ctx_len, hp.dec_kv_heads, hp.dec_layers);
    c->kv_buf = ggml_backend_alloc_ctx_tensors(c->kv_ctx, c->backend);
    if (!c->kv_buf) {
        free_kv(c); // a later call must retry allocation, not reuse unbacked tensor descriptors
        return false;
    }
    ggml_backend_buffer_clear(c->kv_buf, 0);
    return true;
}

// Bridge + per-layer cross K (k_norm applied) and V^T, kept for the whole utterance.
bool prepare_cross(cohere_v2_context* c, const float* enc, int T_enc) {
    const auto& hp = c->m.hp;
    const int L = hp.dec_layers, H = hp.dec_heads, hd = hp.dec_hd;
    ggml_init_params ip = {(size_t)(2 * L + 1) * ggml_tensor_overhead(), nullptr, true};
    c->cross_ctx = ggml_init(ip);
    if (!c->cross_ctx)
        return false;
    // F32 by default; F16 halves the memory / bandwidth (CRISPASR_COHERE_V2_CROSS_F16=1). With flash
    // attention V is kept as (hd, T_enc, H) for the kernel, otherwise transposed for the eager mul_mat.
    const ggml_type ct = c->cross_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    for (int i = 0; i < L; i++) {
        c->cross_k.push_back(ggml_new_tensor_3d(c->cross_ctx, ct, hd, T_enc, H));
        c->cross_vt.push_back(c->flash ? ggml_new_tensor_3d(c->cross_ctx, ct, hd, T_enc, H)
                                       : ggml_new_tensor_3d(c->cross_ctx, ct, T_enc, hd, H));
    }
    c->cross_buf = ggml_backend_alloc_ctx_tensors(c->cross_ctx, c->backend);
    if (!c->cross_buf)
        return false;
    c->cross_T = T_enc;

    graph_ctx r = new_graph(c);
    ggml_context* g = r.g;
    ggml_tensor* e = ggml_new_tensor_2d(g, GGML_TYPE_F32, hp.enc_d, T_enc);
    ggml_set_name(e, "enc");
    ggml_set_input(e);
    ggml_tensor* mem = ggml_mul_mat(g, c->m.bridge_w, e); // (d_dec, T_enc)
    for (int i = 0; i < L; i++) {
        const auto& D = c->m.dec[i];
        ggml_tensor* k = rms(g, ggml_reshape_3d(g, ggml_mul_mat(g, D.ck_w, mem), hd, H, T_enc), D.ck_norm, hp.dec_eps);
        ggml_tensor* v = ggml_reshape_3d(g, ggml_mul_mat(g, D.cv_w, mem), hd, H, T_enc);
        ggml_build_forward_expand(
            r.gf, core_sched_prof::section(ggml_cpy(g, ggml_permute(g, k, 0, 2, 1, 3), c->cross_k[i]), "cross.k"));
        ggml_build_forward_expand(
            r.gf,
            core_sched_prof::section(
                ggml_cpy(g, c->flash ? ggml_permute(g, v, 0, 2, 1, 3) : ggml_permute(g, v, 1, 2, 0, 3), c->cross_vt[i]),
                "cross.v"));
    }
    ggml_free(g);
    if (!compute(c, r.gf, "cross-kv"))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "enc"), enc, 0, (size_t)hp.enc_d * T_enc * sizeof(float));
    return run(c, r.gf, "cross-kv");
}

ggml_tensor* cross_attend(cohere_v2_context* c, ggml_context* g, ggml_tensor* q, int il) {
    const float scale = 1.0f / std::sqrt((float)c->m.hp.dec_hd);
    return c->flash ? attend_flash(g, q, c->cross_k[il], c->cross_vt[il], nullptr, scale)
                    : attend(g, q, c->cross_k[il], c->cross_vt[il], nullptr, scale);
}

// Decoder graph over `T` tokens at positions [n_past, n_past + T). fixed_lk > 0 builds the shape-stable
// single-token graph used for reuse: K/V are written with set_rows at the runtime position (input "pos")
// and attention reads fixed_lk cache slots under a mask (input "mask") that hides the unwritten ones.
// The decoder over token ids `tid` (T) at positions `pos`; returns the last position's logits (V, 1).
ggml_tensor* decoder_forward(cohere_v2_context* c, ggml_context* g, ggml_cgraph* gf, ggml_tensor* tid, ggml_tensor* pos,
                             ggml_tensor* mask, int T, int n_past, int fixed_lk, bool all_rows = false,
                             bool exact_prefix = false) {
    const auto& hp = c->m.hp;
    const int H = hp.dec_heads, hd = hp.dec_hd, d = hp.dec_d;
    core_attn::KvSelfAttnParams sp{};
    sp.n_heads = H;
    sp.n_kv_heads = hp.dec_kv_heads;
    sp.head_dim = hd;
    sp.n_kv_grp = H / hp.dec_kv_heads;
    sp.n_ctx_orig = 0;
    sp.rope_theta = hp.dec_rope_theta;
    sp.rope_beta_fast = 0.f;
    sp.rope_beta_slow = 0.f;
    sp.attn_scale = 1.0f / std::sqrt((float)hd);
    sp.qk_norm_eps = hp.dec_eps;
    sp.gqa_mode = c->gqa_broadcast ? core_attn::GQA_BROADCAST : core_attn::GQA_MANUAL_CONT;
    sp.rope_type = GGML_ROPE_TYPE_NEOX;
    sp.eager_f32_attn = !c->flash;
    sp.eager_view_kv = c->view_kv;
    sp.rowwise = exact_prefix;

    ggml_tensor* x = core_sched_prof::section(ggml_get_rows(g, c->m.emb, tid), "dec.0_embed"); // (d, T)
    for (int il = 0; il < hp.dec_layers; il++) {
        const auto& D = c->m.dec[il];
        ggml_tensor* h = rms(g, x, D.attn_norm, hp.dec_eps);
        // Exact rows: a masked suffix of zeros can still change the SIMD reduction
        // order, so every query keeps the KV length it has in scalar greedy.
        ggml_tensor* self =
            core_attn::kv_self_attn(g, gf, h, D.q_w, D.k_w, D.v_w, D.o_w, D.q_norm, D.k_norm, pos, mask, c->kv_k,
                                    c->kv_v, il, n_past, sp, D.qkv_w, fixed_lk, fixed_lk > 0 ? pos : nullptr);
        x = ggml_add(g, x, self);
        x = core_sched_prof::section(x, "dec.1_self_attn");
        h = rms(g, x, D.cross_norm, hp.dec_eps);
        ggml_tensor* q = rms(g, ggml_reshape_3d(g, ggml_mul_mat(g, D.cq_w, h), hd, H, T), D.cq_norm, hp.dec_eps);
        ggml_tensor* cross = nullptr;
        if (c->view_kv && !c->flash && (T == 1 || exact_prefix) && ggml_is_contiguous(q)) {
            cross = core_attn::attend_rows(g, q, c->cross_k[il], c->cross_vt[il], 1.0f / std::sqrt((float)hd));
        } else {
            q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // (hd, T, H)
            for (int i = 0; exact_prefix && T > 1 && i < T; ++i) {
                // Flash attention also computes a lone query in another way than several.
                auto* qi = ggml_view_3d(g, q, hd, 1, H, q->nb[1], q->nb[2], (size_t)i * q->nb[1]);
                auto* a = cross_attend(c, g, ggml_cont(g, qi), il);
                cross = cross ? ggml_concat(g, cross, a, 1) : a;
            }
            if (!cross)
                cross = cross_attend(c, g, q, il);
        }
        x = core_sched_prof::section(ggml_add(g, x, ggml_mul_mat(g, D.co_w, cross)), "dec.2_cross_attn");
        h = rms(g, x, D.ffn_norm, hp.dec_eps);
        x = ggml_add(g, x,
                     D.gate_up_w
                         ? mm32(g, D.down_w, ggml_swiglu(g, mm32(g, D.gate_up_w, h)))
                         : mm32(g, D.down_w, ggml_mul(g, ggml_silu(g, mm32(g, D.gate_w, h)), mm32(g, D.up_w, h))));
        x = core_sched_prof::section(x, "dec.3_ffn");
    }
    if (!all_rows)
        x = ggml_view_2d(g, x, d, 1, x->nb[1], (size_t)(T - 1) * x->nb[1]);
    x = rms(g, x, c->m.dec_out_norm, hp.dec_eps);
    return ggml_mul_mat(g, c->m.lm_head(), x); // tied head, (V, 1), or (V, T) with all_rows
}

void set_decoder_inputs(ggml_cgraph* gf, const std::vector<int32_t>& ids, int n_past, int Lk);

// Most rows one CPU verification tile may hold with every row keeping the bits of a one-token step. Checked on
// the decoder's own weights once per context; CRISPASR_COHERE_V2_SPEC_ROWS=1..32 overrides it.
int verify_tile_rows(cohere_v2_context* c) {
    if (c->verify_rows == 0) {
        std::vector<ggml_tensor*> w = {c->m.lm_head()};
        if (!c->m.dec.empty()) {
            const auto& D = c->m.dec.front();
            w.insert(w.end(),
                     {D.q_w, D.k_w, D.v_w, D.qkv_w, D.o_w, D.cq_w, D.co_w, D.gate_w, D.up_w, D.gate_up_w, D.down_w});
        }
        c->verify_rows = core_cpu_exact_rows::block_rows(c->backend, w, "CRISPASR_COHERE_V2_SPEC_ROWS");
    }
    return c->verify_rows;
}

// Verify forward for speculative decoding: feeds `ids` (T) at [n_past, n_past + T) and returns the argmax after
// every position (dev[i] = the token predicted after ids[i]) and, with rows, all T logits rows.
bool decoder_verify(cohere_v2_context* c, const std::vector<int32_t>& ids, int n_past, std::vector<int32_t>& dev,
                    std::vector<std::vector<float>>* rows) {
    const int T = (int)ids.size(), V = c->m.hp.vocab;
    const bool tiled = rows && c->backend == c->backend_cpu;
    if (tiled && (T > 32 || c->m.hp.dec_layers > 8))
        return false;
    graph_ctx r = new_graph(c);
    ggml_tensor* tid = ggml_new_tensor_1d(r.g, GGML_TYPE_I32, T);
    ggml_set_name(tid, "ids");
    ggml_set_input(tid);
    ggml_tensor* pos = ggml_new_tensor_1d(r.g, GGML_TYPE_I32, T);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);
    ggml_tensor* y = nullptr;
    if (tiled) {
        const int tile_rows = verify_tile_rows(c);
        // ggml's CPU repack path switches from GEMV to GEMM at four activation
        // rows. Where the two round differently, that can perturb later
        // quantized layers enough to change a committed token's confidence, so
        // tile_rows stays below four. Keep one verification graph, tiling its
        // known inputs independently of any predicted IDs. Each tile reads all
        // earlier causal KV slots.
        const auto start = ggml_used_mem(r.g);
        const int tiles = (T + tile_rows - 1) / tile_rows;
        for (int offset = 0; offset < T; offset += tile_rows) {
            const int count = std::min(T - offset, tile_rows);
            auto* ids_tile = ggml_view_1d(r.g, tid, count, (size_t)offset * tid->nb[0]);
            auto* pos_tile = ggml_view_1d(r.g, pos, count, (size_t)offset * pos->nb[0]);
            auto* tile =
                decoder_forward(c, r.g, r.gf, ids_tile, pos_tile, nullptr, count, n_past + offset, 0, true, true);
            // Finish expanding this tile's KV writes and reads before the next
            // tile reads that prefix. No pending decoder result feeds the next tile.
            ggml_build_forward_expand(r.gf, tile);
            // The first full tile bounds the remaining (possibly shorter) ones.
            // Reserve room per tile for concatenation and the final argmax.
            if (offset == 0 && ((ggml_used_mem(r.g) - start + 8 * ggml_tensor_overhead()) * (size_t)tiles >
                                    c->compute_meta.size() - start ||
                                (ggml_graph_n_nodes(r.gf) + 8) * tiles > ggml_graph_size(r.gf))) {
                ggml_free(r.g);
                return false;
            }
            y = y ? ggml_concat(r.g, y, tile, 1) : tile;
        }
    } else {
        ggml_tensor* mask = ggml_new_tensor_2d(r.g, c->flash ? GGML_TYPE_F16 : GGML_TYPE_F32, n_past + T, T);
        ggml_set_name(mask, "mask");
        ggml_set_input(mask);
        y = decoder_forward(c, r.g, r.gf, tid, pos, mask, T, n_past, 0, true);
    }
    ggml_set_name(y, "logits");
    ggml_set_output(y);
    ggml_tensor* am = ggml_argmax(r.g, y);
    ggml_set_name(am, "argmax");
    ggml_set_output(am);
    ggml_build_forward_expand(r.gf, y);
    ggml_build_forward_expand(r.gf, am);
    ggml_free(r.g);
    if (!compute(c, r.gf, "verify"))
        return false;
    set_decoder_inputs(r.gf, ids, n_past, n_past + T);
    if (!run(c, r.gf, "verify"))
        return false;
    dev.resize(T);
    ggml_backend_tensor_get(ggml_graph_get_tensor(r.gf, "argmax"), dev.data(), 0, T * sizeof(int32_t));
    if (rows) {
        std::vector<float> all((size_t)V * T);
        get(r.gf, "logits", all.data(), all.size());
        rows->assign(T, {});
        for (int i = 0; i < T; i++)
            (*rows)[i].assign(all.begin() + (size_t)i * V, all.begin() + (size_t)(i + 1) * V);
    }
    return true;
}

void build_decoder(cohere_v2_context* c, ggml_context* g, ggml_cgraph* gf, int T, int n_past, int fixed_lk) {
    const int Lk = fixed_lk > 0 ? fixed_lk : n_past + T;
    ggml_tensor* tid = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_name(tid, "ids");
    ggml_set_input(tid);
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);
    ggml_tensor* mask = nullptr;
    if (T > 1 || fixed_lk > 0) {
        mask = ggml_new_tensor_2d(g, c->flash ? GGML_TYPE_F16 : GGML_TYPE_F32, Lk, T); // flash wants F16
        ggml_set_name(mask, "mask");
        ggml_set_input(mask);
    }
    ggml_tensor* y = decoder_forward(c, g, gf, tid, pos, mask, T, n_past, fixed_lk);
    ggml_set_name(y, "logits");
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);
}

// K chained single-token steps in one graph (CRISPASR_COHERE_V2_KSTEP): step j feeds the device argmax of step
// j-1 (step 0: input "tok0"); KV written with set_rows at "pos_j", attention over lk slots under "mask_j".
// Outputs per step: "logits_j" (V) and "tok_j" (argmax, I32).
// Stack rows of same-type matrices [ne0, ne1_i] into one [ne0, sum ne1_i] tensor (rows are contiguous, so this is a
// byte concatenation): the decoder's Q/K/V and/or gate/up when the GGUF does not ship them fused.
bool fuse_decoder_weights(cohere_v2_context* c, bool qkv, bool gate_up) {
    auto& m = c->m;
    auto want_qkv = [&](const dec_layer& L) { return qkv && !L.qkv_w && L.q_w && L.k_w && L.v_w; };
    auto want_gu = [&](const dec_layer& L) { return gate_up && !L.gate_up_w && L.gate_w && L.up_w; };
    std::vector<std::vector<ggml_tensor*>> groups;
    for (auto& L : m.dec) {
        if (want_qkv(L))
            groups.push_back({L.q_w, L.k_w, L.v_w});
        if (want_gu(L))
            groups.push_back({L.gate_w, L.up_w}); // ggml_swiglu: silu(first half) * second half
    }
    for (auto& gr : groups)
        for (auto* t : gr)
            if (t->type != gr[0]->type || t->ne[0] != gr[0]->ne[0] || !ggml_is_contiguous(t))
                return false;
    if (groups.empty())
        return true;
    ggml_init_params ip = {groups.size() * ggml_tensor_overhead(), nullptr, true};
    c->fuse_ctx = ggml_init(ip);
    std::vector<ggml_tensor*> out;
    for (auto& gr : groups) {
        int64_t rows = 0;
        for (auto* t : gr)
            rows += t->ne[1];
        out.push_back(ggml_new_tensor_2d(c->fuse_ctx, gr[0]->type, gr[0]->ne[0], rows));
        // ggml names unnamed leaves on first graph construction, possibly on several workers.
        ggml_format_name(out.back(), "fused_%zu", out.size());
    }
    c->fuse_buf = ggml_backend_alloc_ctx_tensors(c->fuse_ctx, c->backend);
    if (!c->fuse_buf)
        return false;
    std::vector<uint8_t> tmp;
    for (size_t i = 0; i < groups.size(); i++) {
        size_t off = 0;
        for (auto* t : groups[i]) {
            const size_t n = ggml_nbytes(t);
            tmp.resize(n);
            ggml_backend_tensor_get(t, tmp.data(), 0, n);
            ggml_backend_tensor_set(out[i], tmp.data(), off, n);
            off += n;
        }
    }
    size_t gi = 0;
    for (auto& L : m.dec) {
        const bool a = want_qkv(L), b = want_gu(L);
        if (a)
            L.qkv_w = out[gi++];
        if (b)
            L.gate_up_w = out[gi++];
    }
    return true;
}

// Write a float mask into an F32 or F16 (flash attention) mask tensor.
void set_mask(ggml_tensor* mt, const std::vector<float>& mk) {
    if (mt->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> mh(mk.size());
        ggml_fp32_to_fp16_row(mk.data(), mh.data(), (int64_t)mk.size());
        ggml_backend_tensor_set(mt, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));
    } else {
        ggml_backend_tensor_set(mt, mk.data(), 0, mk.size() * sizeof(float));
    }
}

// carry: 0 = plain; 1 = first token from input "tok0", last logits copied to c->kcarry; 2 = first token
// argmax(c->kcarry) (the previous block's last logits, still on the device), last logits copied to c->kcarry.
void build_decoder_kstep(cohere_v2_context* c, ggml_context* g, ggml_cgraph* gf, int K, int lk, int carry = 0) {
    ggml_tensor* tok;
    if (carry == 2) {
        tok = ggml_argmax(g, ggml_reshape_2d(g, c->kcarry, c->m.hp.vocab, 1));
    } else {
        tok = ggml_new_tensor_1d(g, GGML_TYPE_I32, 1);
        ggml_set_name(tok, "tok0");
        ggml_set_input(tok);
    }
    ggml_tensor* last = nullptr;
    for (int j = 0; j < K; j++) {
        ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, 1);
        ggml_format_name(pos, "pos_%d", j);
        ggml_set_input(pos);
        ggml_tensor* mask = ggml_new_tensor_2d(g, c->flash ? GGML_TYPE_F16 : GGML_TYPE_F32, lk, 1); // flash: F16
        ggml_format_name(mask, "mask_%d", j);
        ggml_set_input(mask);
        ggml_tensor* y = decoder_forward(c, g, gf, tok, pos, mask, 1, 0, lk);
        ggml_format_name(y, "logits_%d", j);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        tok = ggml_argmax(g, y); // (1) I32: the next step's input
        ggml_format_name(tok, "tok_%d", j);
        ggml_set_output(tok);
        ggml_build_forward_expand(gf, tok);
        last = y;
    }
    if (carry && last) // I32 copies are not a Metal op; carry the logits, the next block takes their argmax
        ggml_build_forward_expand(gf, ggml_cpy(g, last, c->kcarry));
}

void set_decoder_inputs(ggml_cgraph* gf, const std::vector<int32_t>& ids, int n_past, int Lk) {
    const int T = (int)ids.size();
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "ids"), ids.data(), 0, T * sizeof(int32_t));
    std::vector<int32_t> p(T);
    for (int i = 0; i < T; i++)
        p[i] = n_past + i;
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "pos"), p.data(), 0, T * sizeof(int32_t));
    if (ggml_tensor* mt = ggml_graph_get_tensor(gf, "mask")) {
        std::vector<float> mk((size_t)Lk * T, 0.0f);
        for (int iq = 0; iq < T; iq++)
            for (int ik = n_past + iq + 1; ik < Lk; ik++)
                mk[(size_t)iq * Lk + ik] = -INFINITY;
        if (mt->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> mh(mk.size());
            ggml_fp32_to_fp16_row(mk.data(), mh.data(), (int64_t)mk.size());
            ggml_backend_tensor_set(mt, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(mt, mk.data(), 0, mk.size() * sizeof(float));
        }
    }
}

// Graph reuse (CRISPASR_COHERE_V2_GRAPH_CACHE=1): single-token steps reuse one built + allocated graph per
// KV-length bucket on a dedicated scheduler; rebuilt when the bucket or the chunk's cross K/V change.
bool decoder_step_cached(cohere_v2_context* c, int32_t tok, int n_past, std::vector<float>& logits) {
    auto& dc = c->dec_cache;
    const int ctx_len = (int)c->kv_k->ne[1];
    int lk = 64;
    while (lk < n_past + 1)
        lk *= 2;
    lk = std::min(lk, ctx_len);
    if (!dc.sched) {
        ggml_backend_t be[2] = {c->backend, c->backend_cpu};
        dc.sched = ggml_backend_sched_new(be, nullptr, c->backend != c->backend_cpu ? 2 : 1, kGraphNodes, false, false);
        dc.meta.resize(ggml_tensor_overhead() * kGraphNodes + ggml_graph_overhead_custom(kGraphNodes, false));
    }
    if (!dc.gf || dc.lk != lk) {
        if (dc.g)
            ggml_free(dc.g);
        ggml_init_params ip = {dc.meta.size(), dc.meta.data(), true};
        dc.g = ggml_init(ip);
        dc.gf = ggml_new_graph_custom(dc.g, kGraphNodes, false);
        build_decoder(c, dc.g, dc.gf, 1, n_past, lk);
        ggml_backend_sched_reset(dc.sched);
        if (!allocate_graph(c, dc.sched, dc.gf)) {
            ggml_backend_sched_free(dc.sched);
            dc.sched = nullptr;
            fprintf(stderr, "%s: cached decoder graph alloc failed\n", kTag);
            dc.gf = nullptr;
            return false;
        }
        dc.lk = lk;
    }
    set_decoder_inputs(dc.gf, {tok}, n_past, lk);
    if (core_sched_prof::compute(dc.sched, dc.gf, "decoder-cached") != GGML_STATUS_SUCCESS)
        return false;
    logits.resize(c->m.hp.vocab);
    get(dc.gf, "logits", logits.data(), logits.size());
    return true;
}

// One decoder pass over `ids` at positions [n_past, n_past + T); returns the last position's logits.
// Single-token step on a persistent graph per KV bucket (CRISPASR_COHERE_V2_STEP_CACHE). The graphs hold the
// chunk's cross K/V tensors, so free_cross drops them. Returns false to fall back.
bool decoder_step_persistent(cohere_v2_context* c, int32_t tok, int n_past, std::vector<float>& logits) {
    auto& sc = c->step_cache;
    const auto t0 = std::chrono::steady_clock::now();
    core_step_cache::Entry* e =
        sc.get_or_build(c->backend, n_past + 1, (int)c->kv_k->ne[1], kGraphNodes, kTag, [&](ggml_context* g, int lk) {
            ggml_cgraph* gf = ggml_new_graph_custom(g, kGraphNodes, false);
            build_decoder(c, g, gf, 1, n_past, lk);
            return gf;
        });
    if (!e || !ggml_gallocr_alloc_graph(e->galloc, e->graph))
        return false;
    set_decoder_inputs(e->graph, {tok}, n_past, e->lk); // every input, every call (gallocr reuses buffers)
    if (ggml_backend_graph_compute(c->backend, e->graph) != GGML_STATUS_SUCCESS)
        return false;
    logits.resize(c->m.hp.vocab);
    get(e->graph, "logits", logits.data(), logits.size());
    auto& sp = c->step_prof;
    sp.run += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    sp.steps++;
    return true;
}

// One K-step block: feed `tok` at n_past and K-1 device-chosen tokens after it. Returns the K logits rows
// and the device tokens; false = not available (caller takes single steps).
bool decoder_kstep(cohere_v2_context* c, int32_t tok, int n_past, std::vector<std::vector<float>>& L,
                   std::vector<int32_t>& D) {
    auto& kc = c->kstep_cache;
    const int K = c->kstep, ctx_len = (int)c->kv_k->ne[1];
    if (!kc.enabled || n_past + K > ctx_len)
        return false;
    core_step_cache::Entry* e =
        kc.get_or_build(c->backend, n_past + K, ctx_len, kGraphNodes, kTag, [&](ggml_context* g, int lk) {
            ggml_cgraph* gf = ggml_new_graph_custom(g, kGraphNodes, false);
            build_decoder_kstep(c, g, gf, K, lk);
            return gf;
        });
    if (!e || !ggml_gallocr_alloc_graph(e->galloc, e->graph))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(e->graph, "tok0"), &tok, 0, sizeof(int32_t));
    std::vector<float> mk((size_t)e->lk);
    for (int j = 0; j < K; j++) { // every input, every call (gallocr reuses input buffers)
        char nm[32];
        const int32_t p = n_past + j;
        snprintf(nm, sizeof(nm), "pos_%d", j);
        ggml_backend_tensor_set(ggml_graph_get_tensor(e->graph, nm), &p, 0, sizeof(int32_t));
        for (int k = 0; k < e->lk; k++)
            mk[(size_t)k] = k <= p ? 0.0f : -INFINITY;
        snprintf(nm, sizeof(nm), "mask_%d", j);
        set_mask(ggml_graph_get_tensor(e->graph, nm), mk);
    }
    if (ggml_backend_graph_compute(c->backend, e->graph) != GGML_STATUS_SUCCESS)
        return false;
    const int V = c->m.hp.vocab;
    L.assign(K, std::vector<float>(V));
    D.assign(K, 0);
    for (int j = 0; j < K; j++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "logits_%d", j);
        get(e->graph, nm, L[j].data(), V);
        snprintf(nm, sizeof(nm), "tok_%d", j);
        ggml_backend_tensor_get(ggml_graph_get_tensor(e->graph, nm), &D[j], 0, sizeof(int32_t));
    }
    c->kstep_runs++;
    return true;
}

// Pipelined K-step (CRISPASR_COHERE_V2_KSTEP_PIPE). Submit a block without waiting: slot 0/1, chained = start
// from argmax(kcarry). Returns the entry to collect, or nullptr.
core_step_cache::Entry* kpipe_submit(cohere_v2_context* c, int slot, bool chained, int32_t tok, int n_past) {
    const int K = c->kstep, ctx_len = (int)c->kv_k->ne[1], V = c->m.hp.vocab;
    if (n_past + K > ctx_len)
        return nullptr;
    if (!c->kcarry) {
        ggml_init_params ip = {ggml_tensor_overhead() * 2, nullptr, true};
        c->kcarry_ctx = ggml_init(ip);
        c->kcarry = ggml_new_tensor_1d(c->kcarry_ctx, GGML_TYPE_F32, V);
        c->kcarry_buf = ggml_backend_alloc_ctx_tensors(c->kcarry_ctx, c->backend);
        ggml_backend_dev_t dev = ggml_backend_get_device(c->backend);
        for (auto& ev : c->kpipe_ev)
            ev = dev ? ggml_backend_event_new(dev) : nullptr;
        if (!c->kcarry_buf || !c->kpipe_ev[0] || !c->kpipe_ev[1]) {
            c->kpipe = false; // no events on this backend: stay on the plain K-step
            return nullptr;
        }
    }
    auto& kc = c->kpipe_cache[slot][chained ? 1 : 0];
    core_step_cache::Entry* e =
        kc.get_or_build(c->backend, n_past + K, ctx_len, kGraphNodes, kTag, [&](ggml_context* g, int lk) {
            ggml_cgraph* gf = ggml_new_graph_custom(g, kGraphNodes, false);
            build_decoder_kstep(c, g, gf, K, lk, chained ? 2 : 1);
            return gf;
        });
    if (!e || !ggml_gallocr_alloc_graph(e->galloc, e->graph))
        return nullptr;
    if (!chained)
        ggml_backend_tensor_set(ggml_graph_get_tensor(e->graph, "tok0"), &tok, 0, sizeof(int32_t));
    std::vector<float> mk((size_t)e->lk);
    for (int j = 0; j < K; j++) {
        char nm[32];
        const int32_t p = n_past + j;
        snprintf(nm, sizeof(nm), "pos_%d", j);
        ggml_backend_tensor_set(ggml_graph_get_tensor(e->graph, nm), &p, 0, sizeof(int32_t));
        for (int k = 0; k < e->lk; k++)
            mk[(size_t)k] = k <= p ? 0.0f : -INFINITY;
        snprintf(nm, sizeof(nm), "mask_%d", j);
        set_mask(ggml_graph_get_tensor(e->graph, nm), mk);
    }
    if (ggml_backend_graph_compute_async(c->backend, e->graph) != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(c->backend); // drain a partially submitted block before fallback
        return nullptr;
    }
    ggml_backend_event_record(c->kpipe_ev[slot], c->backend);
    return e;
}

// Wait for one submitted block (not for anything queued after it) and read its rows.
void kpipe_collect(cohere_v2_context* c, int slot, core_step_cache::Entry* e, std::vector<std::vector<float>>& L,
                   std::vector<int32_t>& D) {
    ggml_backend_event_synchronize(c->kpipe_ev[slot]);
    const int K = c->kstep, V = c->m.hp.vocab;
    L.assign(K, std::vector<float>(V));
    D.assign(K, 0);
    for (int j = 0; j < K; j++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "logits_%d", j);
        get(e->graph, nm, L[j].data(), V);
        snprintf(nm, sizeof(nm), "tok_%d", j);
        ggml_backend_tensor_get(ggml_graph_get_tensor(e->graph, nm), &D[j], 0, sizeof(int32_t));
    }
    c->kstep_runs++;
}

bool decoder_step(cohere_v2_context* c, const std::vector<int32_t>& ids, int n_past, std::vector<float>& logits) {
    if (ids.size() == 1 && c->step_cache.enabled && decoder_step_persistent(c, ids[0], n_past, logits))
        return true;
    if (ids.size() == 1 && c->graph_cache)
        return decoder_step_cached(c, ids[0], n_past, logits);
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto t0 = clk::now();
    const int T = (int)ids.size();
    graph_ctx r = new_graph(c);
    build_decoder(c, r.g, r.gf, T, n_past, 0);
    ggml_free(r.g);
    const auto t1 = clk::now();
    if (!compute(c, r.gf, "decoder"))
        return false;
    const auto t2 = clk::now();
    set_decoder_inputs(r.gf, ids, n_past, n_past + T);
    const auto t3 = clk::now();
    if (!run(c, r.gf, "decoder"))
        return false;
    const auto t4 = clk::now();
    logits.resize(c->m.hp.vocab);
    get(r.gf, "logits", logits.data(), logits.size());
    auto& sp = c->step_prof;
    sp.build += ms(t0, t1);
    sp.alloc += ms(t1, t2);
    sp.set += ms(t2, t3);
    sp.run += ms(t3, t4);
    sp.get += ms(t4, clk::now());
    sp.steps++;
    return true;
}

// ---- batched greedy decode over several chunks (CRISPASR_COHERE_V2_BATCH) -----------------

void free_batch(cohere_v2_context* c) {
    auto& bt = c->bt;
    if (bt.buf)
        ggml_backend_buffer_free(bt.buf);
    if (bt.ctx)
        ggml_free(bt.ctx);
    bt = {};
}

// Cross K/V and batch slots are rebuilt on every decode, including the
// single-chunk tail of a batch. A scope guard covers early errors as well.
struct decode_scratch {
    cohere_v2_context* c;
    ~decode_scratch() {
        free_cross(c);
        free_batch(c);
    }
};

void free_workspace(cohere_v2_context* c) {
    ggml_backend_sched_free(c->dec_cache.sched);
    c->dec_cache.sched = nullptr;
    ggml_backend_sched_free(c->sched);
    c->sched = nullptr;
    free_kv(c);
}

// Leave model weights and the backend itself warm. Backend-specific memory
// pools may outlive the ggml scheduler, so this cannot enforce a VRAM ceiling.
struct transcription_workspace {
    cohere_v2_context* c;
    ~transcription_workspace() {
        if (c->trim)
            free_workspace(c);
    }
};

// Per-chunk self KV slots and cross K/V for B chunks; cross tensors are zeroed so the padded key
// positions (masked to -inf) contribute exact zeros.
// n_slots > encs.size() (beams): one cross K/V shared by all slots (mul_mat broadcasts it).
bool prepare_batch(cohere_v2_context* c, const std::vector<const float*>& encs, const std::vector<int>& T_encs,
                   int n_slots = 0) {
    const auto& hp = c->m.hp;
    const int L = hp.dec_layers, H = hp.dec_heads, hd = hp.dec_hd, Bc = (int)encs.size();
    const int B = std::max(n_slots, Bc);
    const int Tmax = *std::max_element(T_encs.begin(), T_encs.end());
    auto& bt = c->bt;
    ggml_init_params ip = {(size_t)(2 * L + 2) * ggml_tensor_overhead(), nullptr, true};
    bt.ctx = ggml_init(ip);
    if (!bt.ctx)
        return false;
    const int ctx_len = std::min(hp.max_length, hp.max_ctx);
    bt.kv_k = ggml_new_tensor_4d(bt.ctx, GGML_TYPE_F16, hd, ctx_len, hp.dec_kv_heads, L * B);
    bt.kv_v = ggml_new_tensor_4d(bt.ctx, GGML_TYPE_F16, hd, ctx_len, hp.dec_kv_heads, L * B);
    const ggml_type ct = c->cross_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    for (int i = 0; i < L; i++) {
        bt.ck.push_back(ggml_new_tensor_4d(bt.ctx, ct, hd, Tmax, H, Bc));
        bt.cvt.push_back(ggml_new_tensor_4d(bt.ctx, ct, Tmax, hd, H, Bc));
    }
    bt.buf = ggml_backend_alloc_ctx_tensors(bt.ctx, c->backend);
    if (!bt.buf)
        return false;
    ggml_backend_buffer_clear(bt.buf, 0);
    bt.B = B;
    bt.Bc = Bc;
    bt.Tmax = Tmax;
    bt.T_enc = T_encs;
    for (int b = 0; b < Bc; b++) { // same math as prepare_cross, written into slot b
        const int T = T_encs[b];
        graph_ctx r = new_graph(c);
        ggml_context* g = r.g;
        ggml_tensor* e = ggml_new_tensor_2d(g, GGML_TYPE_F32, hp.enc_d, T);
        ggml_set_name(e, "enc");
        ggml_set_input(e);
        ggml_tensor* mem = ggml_mul_mat(g, c->m.bridge_w, e);
        for (int i = 0; i < L; i++) {
            const auto& D = c->m.dec[i];
            ggml_tensor* k = rms(g, ggml_reshape_3d(g, ggml_mul_mat(g, D.ck_w, mem), hd, H, T), D.ck_norm, hp.dec_eps);
            ggml_tensor* v = ggml_reshape_3d(g, ggml_mul_mat(g, D.cv_w, mem), hd, H, T);
            ggml_tensor* kd =
                ggml_view_3d(g, bt.ck[i], hd, T, H, bt.ck[i]->nb[1], bt.ck[i]->nb[2], (size_t)b * bt.ck[i]->nb[3]);
            ggml_tensor* vd =
                ggml_view_3d(g, bt.cvt[i], T, hd, H, bt.cvt[i]->nb[1], bt.cvt[i]->nb[2], (size_t)b * bt.cvt[i]->nb[3]);
            ggml_build_forward_expand(r.gf, ggml_cpy(g, ggml_permute(g, k, 0, 2, 1, 3), kd));
            ggml_build_forward_expand(r.gf, ggml_cpy(g, ggml_permute(g, v, 1, 2, 0, 3), vd));
        }
        ggml_free(g);
        if (!compute(c, r.gf, "cross-kv-batch"))
            return false;
        ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "enc"), encs[b], 0, (size_t)hp.enc_d * T * sizeof(float));
        if (!run(c, r.gf, "cross-kv-batch"))
            return false;
    }
    return true;
}

// Decoder over T tokens of each of the B sequences at positions [n_past, n_past + T) (all sequences in
// lockstep). Same math as build_decoder (eager attention, F32 scores; KV heads broadcast by mul_mat);
// The batched decoder over token ids `tid` (T per sequence, sequence-major) at positions [n_past, n_past + T),
// KV per layer in kdep/vdep at koff/voff; returns the last position of each sequence: logits (V, nseq), or with
// all_rows every position: (V, T * nseq), sequence-major.
ggml_tensor* batch_forward(cohere_v2_context* c, ggml_context* g, ggml_cgraph* gf, ggml_tensor* tid, ggml_tensor* pos,
                           ggml_tensor* mask, ggml_tensor* xmask, int T, int n_past, int nseq,
                           const std::vector<ggml_tensor*>& kdep, const std::vector<ggml_tensor*>& vdep,
                           const std::vector<size_t>& koff, const std::vector<size_t>& voff, bool all_rows = false) {
    const auto& hp = c->m.hp;
    const auto& bt = c->bt;
    const int H = hp.dec_heads, hd = hp.dec_hd, d = hp.dec_d, nkv = hp.dec_kv_heads, B = nseq, Lk = n_past + T;
    const float eps = hp.dec_eps, scale = 1.0f / std::sqrt((float)hd);
    ggml_tensor* x = ggml_get_rows(g, c->m.emb, tid); // (d, T*B)
    for (int il = 0; il < hp.dec_layers; il++) {
        const auto& D = c->m.dec[il];
        // self-attention (kv_self_attn's math, batched)
        ggml_tensor* h = rms(g, x, D.attn_norm, eps);
        ggml_tensor *Q, *K, *V;
        if (D.qkv_w) {
            ggml_tensor* qkv = ggml_mul_mat(g, D.qkv_w, h);
            const size_t ts = ggml_type_size(qkv->type);
            Q = ggml_cont(g, ggml_view_2d(g, qkv, H * hd, T * B, qkv->nb[1], 0));
            K = ggml_cont(g, ggml_view_2d(g, qkv, nkv * hd, T * B, qkv->nb[1], (size_t)H * hd * ts));
            V = ggml_cont(g, ggml_view_2d(g, qkv, nkv * hd, T * B, qkv->nb[1], (size_t)(H + nkv) * hd * ts));
        } else {
            Q = ggml_mul_mat(g, D.q_w, h);
            K = ggml_mul_mat(g, D.k_w, h);
            V = ggml_mul_mat(g, D.v_w, h);
        }
        Q = rms(g, ggml_reshape_4d(g, Q, hd, H, T, B), D.q_norm, eps);
        K = rms(g, ggml_reshape_4d(g, K, hd, nkv, T, B), D.k_norm, eps);
        V = ggml_reshape_4d(g, V, hd, nkv, T, B);
        Q = ggml_rope_ext(g, Q, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.dec_rope_theta, 1.f, 0.f, 1.f, 0.f, 0.f);
        K = ggml_rope_ext(g, K, pos, nullptr, hd, GGML_ROPE_TYPE_NEOX, 0, hp.dec_rope_theta, 1.f, 0.f, 1.f, 0.f, 0.f);
        ggml_tensor *kb = kdep[il], *vb = vdep[il];
        const size_t ko = koff[il], vo = voff[il];
        const size_t n1 = bt.kv_k->nb[1], n2 = bt.kv_k->nb[2], n3 = bt.kv_k->nb[3];
        ggml_tensor* kw = ggml_view_4d(g, kb, hd, T, nkv, B, n1, n2, n3, ko + (size_t)n_past * n1);
        ggml_tensor* vw = ggml_view_4d(g, vb, hd, T, nkv, B, n1, n2, n3, vo + (size_t)n_past * n1);
        ggml_build_forward_expand(gf, ggml_cpy(g, ggml_permute(g, K, 0, 2, 1, 3), kw));
        ggml_build_forward_expand(gf, ggml_cpy(g, ggml_permute(g, V, 0, 2, 1, 3), vw));
        ggml_tensor* Kc = ggml_cont(g, ggml_view_4d(g, kb, hd, Lk, nkv, B, n1, n2, n3, ko)); // (hd, Lk, nkv, B)
        ggml_tensor* Vc = ggml_view_4d(g, vb, hd, Lk, nkv, B, n1, n2, n3, vo);
        ggml_tensor* Qp = ggml_cont(g, ggml_permute(g, Q, 0, 2, 1, 3)); // (hd, T, H, B)
        ggml_tensor* sc = ggml_mul_mat(g, Kc, Qp);                      // (Lk, T, H, B)
        ggml_prec_set_acc(sc, GGML_PREC_F32);
        sc = ggml_soft_max_ext(g, sc, mask, scale, 0.0f);
        ggml_tensor* Vt = ggml_cont(g, ggml_transpose(g, Vc)); // (Lk, hd, nkv, B)
        ggml_tensor* o = ggml_mul_mat(g, Vt, sc);              // (hd, T, H, B)
        o = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, o, 0, 2, 1, 3)), hd * H, T * B);
        x = ggml_add(g, x, ggml_mul_mat(g, D.o_w, o));
        // cross-attention
        h = rms(g, x, D.cross_norm, eps);
        ggml_tensor* q = rms(g, ggml_reshape_4d(g, ggml_mul_mat(g, D.cq_w, h), hd, H, T, B), D.cq_norm, eps);
        q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // (hd, T, H, B)
        ggml_tensor* cs = ggml_mul_mat(g, bt.ck[il], q);  // (Tmax, T, H, B)
        ggml_prec_set_acc(cs, GGML_PREC_F32);
        cs = ggml_soft_max_ext(g, cs, xmask, scale, 0.0f);
        ggml_tensor* co = ggml_mul_mat(g, bt.cvt[il], cs); // (hd, T, H, B)
        co = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, co, 0, 2, 1, 3)), hd * H, T * B);
        x = ggml_add(g, x, ggml_mul_mat(g, D.co_w, co));
        // FFN
        h = rms(g, x, D.ffn_norm, eps);
        x = ggml_add(g, x,
                     D.gate_up_w
                         ? mm32(g, D.down_w, ggml_swiglu(g, mm32(g, D.gate_up_w, h)))
                         : mm32(g, D.down_w, ggml_mul(g, ggml_silu(g, mm32(g, D.gate_w, h)), mm32(g, D.up_w, h))));
    }
    if (!all_rows) {
        ggml_tensor* x3 = ggml_reshape_3d(g, x, d, T, B);
        x = ggml_cont(g, ggml_view_3d(g, x3, d, 1, B, x3->nb[1], x3->nb[2], (size_t)(T - 1) * x3->nb[1]));
        x = ggml_reshape_2d(g, x, d, B);
    }
    x = rms(g, x, c->m.dec_out_norm, eps);
    return ggml_mul_mat(g, c->m.lm_head(), x); // (V, B) or (V, T * B)
}

// ids are sequence-major. Output "logits": (V, B), the last position of each sequence.
// nseq <= bt.B sequences use slots [0, nseq). gather: first copy slot src[i] into slot i (input "gather",
// beam reordering), reading every slot before writing any. verify: logits of every position, and output "argmax".
void build_decoder_batch(cohere_v2_context* c, ggml_context* g, ggml_cgraph* gf, int T, int n_past, int nseq,
                         bool gather, bool verify = false) {
    const auto& hp = c->m.hp;
    const auto& bt = c->bt;
    const int hd = hp.dec_hd, nkv = hp.dec_kv_heads, B = nseq, Lk = n_past + T;
    const int Bc = bt.Bc;
    ggml_tensor* tid = ggml_new_tensor_1d(g, GGML_TYPE_I32, T * B);
    ggml_set_name(tid, "ids");
    ggml_set_input(tid);
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_name(pos, "pos");
    ggml_set_input(pos);
    ggml_tensor* mask = nullptr; // causal, only needed for the prompt
    if (T > 1) {
        mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, Lk, T);
        ggml_set_name(mask, "mask");
        ggml_set_input(mask);
    }
    ggml_tensor* xmask = ggml_new_tensor_4d(g, GGML_TYPE_F32, bt.Tmax, T, 1, Bc); // cross: -inf past T_enc[b]
    ggml_set_name(xmask, "xmask");
    ggml_set_input(xmask);
    // beam reordering: per layer, gather positions [0, n_past) of each source slot (per KV head: rows of
    // hd * n_past, slot stride nb3) into fresh tensors, then copy them over slots [0, nseq); the KV views
    // below hang off these copies so they run after them.
    std::vector<ggml_tensor*> kdep(hp.dec_layers, bt.kv_k), vdep(hp.dec_layers, bt.kv_v);
    std::vector<size_t> koff(hp.dec_layers), voff(hp.dec_layers);
    for (int il = 0; il < hp.dec_layers; il++)
        koff[il] = voff[il] = (size_t)il * bt.B * bt.kv_k->nb[3];
    if (gather && n_past > 0) {
        ggml_tensor* gidx = ggml_new_tensor_2d(g, GGML_TYPE_I32, B, nkv); // the slot list, once per KV head
        ggml_set_name(gidx, "gather");
        ggml_set_input(gidx);
        const int64_t row = (int64_t)hd * n_past;
        const size_t n2 = bt.kv_k->nb[2], n3 = bt.kv_k->nb[3];
        auto src = [&](ggml_tensor* kv, int il) {
            return ggml_view_3d(g, kv, row, bt.B, nkv, n3, n2, (size_t)il * bt.B * n3);
        };
        auto dst = [&](ggml_tensor* kv, int il) {
            return ggml_view_3d(g, kv, row, B, nkv, n3, n2, (size_t)il * bt.B * n3);
        };
        std::vector<ggml_tensor*> rk(hp.dec_layers), rv(hp.dec_layers);
        for (int il = 0; il < hp.dec_layers; il++) {           // all reads first
            rk[il] = ggml_get_rows(g, src(bt.kv_k, il), gidx); // (row, B, nkv) F32
            rv[il] = ggml_get_rows(g, src(bt.kv_v, il), gidx);
            ggml_build_forward_expand(gf, rk[il]);
            ggml_build_forward_expand(gf, rv[il]);
        }
        for (int il = 0; il < hp.dec_layers; il++) {
            ggml_tensor* ck = ggml_cpy(g, rk[il], dst(bt.kv_k, il));
            ggml_tensor* cv = ggml_cpy(g, rv[il], dst(bt.kv_v, il));
            ggml_build_forward_expand(gf, ck);
            ggml_build_forward_expand(gf, cv);
            // the layer's slot block, as a view that depends on the copy
            kdep[il] = ggml_view_1d(g, ck, (int64_t)bt.B * (n3 / ggml_element_size(bt.kv_k)), 0);
            vdep[il] = ggml_view_1d(g, cv, (int64_t)bt.B * (n3 / ggml_element_size(bt.kv_v)), 0);
            koff[il] = voff[il] = 0;
        }
    }
    ggml_tensor* y = batch_forward(c, g, gf, tid, pos, mask, xmask, T, n_past, nseq, kdep, vdep, koff, voff, verify);
    ggml_set_name(y, "logits");
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);
    if (verify) {
        ggml_tensor* am = ggml_argmax(g, y);
        ggml_set_name(am, "argmax");
        ggml_set_output(am);
        ggml_build_forward_expand(gf, am);
    }
}

// best: instead of `logits`, read back the argmax after every position (T per sequence, sequence-major).
bool decoder_step_batch(cohere_v2_context* c, const std::vector<int32_t>& ids, int T, int n_past,
                        std::vector<float>& logits, const std::vector<int32_t>* gather = nullptr,
                        std::vector<int32_t>* best = nullptr) {
    const auto& bt = c->bt;
    const int nseq = (int)ids.size() / T;
    graph_ctx r = new_graph(c);
    build_decoder_batch(c, r.g, r.gf, T, n_past, nseq, gather != nullptr, best != nullptr);
    ggml_free(r.g);
    if (!compute(c, r.gf, "decoder-batch"))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "ids"), ids.data(), 0, ids.size() * sizeof(int32_t));
    std::vector<int32_t> p(T);
    for (int i = 0; i < T; i++)
        p[i] = n_past + i;
    ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "pos"), p.data(), 0, T * sizeof(int32_t));
    const int Lk = n_past + T;
    if (ggml_tensor* mt = ggml_graph_get_tensor(r.gf, "mask")) {
        std::vector<float> mk((size_t)Lk * T, 0.0f);
        for (int iq = 0; iq < T; iq++)
            for (int ik = n_past + iq + 1; ik < Lk; ik++)
                mk[(size_t)iq * Lk + ik] = -INFINITY;
        ggml_backend_tensor_set(mt, mk.data(), 0, mk.size() * sizeof(float));
    }
    if (ggml_tensor* gt = ggml_graph_get_tensor(r.gf, "gather")) { // the slot list, once per KV head
        std::vector<int32_t> gi;
        for (int64_t h = 0; h < gt->ne[1]; h++)
            gi.insert(gi.end(), gather->begin(), gather->end());
        ggml_backend_tensor_set(gt, gi.data(), 0, gi.size() * sizeof(int32_t));
    }
    std::vector<float> xm((size_t)bt.Tmax * T * bt.Bc, 0.0f);
    for (int b = 0; b < bt.Bc; b++)
        for (int iq = 0; iq < T; iq++)
            for (int ik = bt.T_enc[b]; ik < bt.Tmax; ik++)
                xm[((size_t)b * T + iq) * bt.Tmax + ik] = -INFINITY;
    ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "xmask"), xm.data(), 0, xm.size() * sizeof(float));
    if (!run(c, r.gf, "decoder-batch"))
        return false;
    if (best) {
        best->resize(ids.size());
        ggml_backend_tensor_get(ggml_graph_get_tensor(r.gf, "argmax"), best->data(), 0, ids.size() * sizeof(int32_t));
        return true;
    }
    logits.resize((size_t)c->m.hp.vocab * nseq);
    get(r.gf, "logits", logits.data(), logits.size());
    return true;
}

float log_softmax_at(const std::vector<float>& l, int i) {
    const float mx = *std::max_element(l.begin(), l.end());
    double s = 0.0;
    for (float v : l)
        s += std::exp((double)(v - mx));
    return l[i] - mx - (float)std::log(s);
}

// The greedy pick from `logits` (V of them). With hotwords or a frequency penalty, the argmax of an adjusted copy
// (in `scratch`), so the log-probabilities reported stay those of the model. `counts`: how often each token was
// generated so far in this chunk, empty without a penalty. EOS is never generated, so never penalized.
int pick_token(const cohere_v2_context* c, const core_context_bias::MatchState& hw, const std::vector<int>& counts,
               const float* logits, int V, std::vector<float>& scratch) {
    if (c->hotword_trie.empty() && counts.empty())
        return (int)(std::max_element(logits, logits + V) - logits);
    scratch.assign(logits, logits + V);
    for (size_t i = 0; i < counts.size(); i++)
        scratch[i] -= c->frequency_penalty * (float)counts[i];
    // Not core_context_bias::apply_bias, which gives every step of a match the same bonus. Measured on a 74 min
    // French meeting with 29 domain terms (greedy, Nano q8_0): without hotwords 113 of them were written right;
    // apply_bias with 2 (and 2 more on the completing token, as Parakeet builds its trie) 120; 2 to start and 4
    // to continue 126, with 2 written where something else was said; apply_bias with 3 made the decoder loop
    // ("de choix de choix de choix ...").
    if (!c->hotword_trie.empty())
        core_context_bias::apply_bias_ar(c->hotword_trie, hw, scratch.data(), V, c->hotword_boost,
                                         2.0f * c->hotword_boost);
    return (int)(std::max_element(scratch.begin(), scratch.end()) - scratch.begin());
}

struct ctc_shadow_draft {
    std::vector<int> widths;
    core_spec_decode::Tokens ids;
    double draft_ms = 0;
    bool timestamps = false;
    const char* tag = "spec-ctc";
    crispasr_spec_external_result* external_result = nullptr;
};

std::vector<int> spec_widths(const char* config, int ctx_len) {
    std::vector<int> widths;
    if (!config || !*config || ctx_len <= 0)
        return widths;
    if (std::string(config) == "sweep") {
        for (int k : {2, 4, 8, 16, 32})
            if (k <= ctx_len)
                widths.push_back(k);
    } else {
        char* end = nullptr;
        const long k = std::strtol(config, &end, 10);
        if (!*end && k > 0 && k <= ctx_len)
            widths.push_back((int)k);
    }
    return widths;
}

bool greedy(cohere_v2_context* c, const float* enc, int T_enc, const std::vector<int32_t>& prompt, int max_new,
            std::vector<int32_t>& out, std::vector<float>* logprobs, std::vector<float>* all_logits,
            double* replay_ms = nullptr, const ctc_shadow_draft* ctc_draft = nullptr, int* repetition_step = nullptr) {
    if (repetition_step)
        *repetition_step = 0;
    decode_scratch scratch_guard{c};
    const auto& hp = c->m.hp;
    if (c->params.beam_size > 1 && !all_logits && c->batch_beam && !c->flash) {
        // All beams in one graph per step: slots [0, beam_size) of the batch KV, one shared cross K/V.
        const int nb = c->params.beam_size, V = hp.vocab, P = (int)prompt.size();
        if (!prepare_batch(c, {enc}, {T_enc}, nb))
            return false;
        std::vector<float> lg0;
        if (!decoder_step_batch(c, prompt, P, 0, lg0)) // the prompt into slot 0 (the seed's state)
            return false;
        core_beam_decode::Config bc;
        bc.semantics = core_beam_decode::Semantics::HF;
        bc.repetition_step = repetition_step;
        bc.max_new_tokens = std::min(hp.max_length, (int)c->bt.kv_k->ne[1]) - P;
        if (max_new > 0)
            bc.max_new_tokens = std::min(bc.max_new_tokens, max_new);
        bc.eos_id = hp.eos;
        bc.vocab_size = V;
        bc.beam_size = nb;
        bc.prompt_len = P;
        bool decode_failed = false;
        auto step = [&](const std::vector<int>& src, const std::vector<int32_t>& toks, const std::vector<char>& skip,
                        int n_past, std::vector<std::vector<float>>& out) {
            if (decode_failed)
                return false;
            std::vector<int32_t> gidx(src.begin(), src.end());
            bool identity = true;
            for (size_t i = 0; i < gidx.size(); i++)
                identity = identity && gidx[i] == (int32_t)i;
            std::vector<float> lg;
            if (!decoder_step_batch(c, toks, 1, n_past, lg, identity ? nullptr : &gidx)) {
                decode_failed = true;
                return false;
            }
            for (size_t i = 0; i < toks.size(); i++)
                if (!skip[i])
                    out[i].assign(lg.begin() + (ptrdiff_t)i * V, lg.begin() + (ptrdiff_t)(i + 1) * V);
            return true;
        };
        auto br = core_beam_decode::run_hf_batched(lg0.data(), bc, step);
        // Beam search can return an earlier finished hypothesis after a failed
        // expansion. Do not let a retry mistake that result for a successful decode.
        if (decode_failed)
            return false;
        for (size_t i = 0; i < br.tokens.size() && br.tokens[i] != hp.eos; i++) {
            out.push_back(br.tokens[i]);
            if (logprobs)
                logprobs->push_back(std::log(std::max(br.probs[i], 1e-30f)));
        }
        return true;
    }
    if (!ensure_kv(c) || !prepare_cross(c, enc, T_enc))
        return false;
    const int ctx_len = (int)c->kv_k->ne[1];
    int limit = std::min(hp.max_length, ctx_len) - (int)prompt.size();
    if (max_new > 0)
        limit = std::min(limit, max_new);
    std::vector<float> logits;
    using Clock = std::chrono::steady_clock;
    const char* oracle = std::getenv("CRISPASR_COHERE_V2_SPEC_ORACLE");
    const bool shadow = (oracle && *oracle) || ctc_draft;
    const auto prefill_start = shadow ? Clock::now() : Clock::time_point{};
    if (!decoder_step(c, prompt, 0, logits))
        return false;
    if (c->params.beam_size > 1 && !all_logits) {
        // Beam search as transformers generate(num_beams=...): only the self-attention KV is
        // per beam (snapshotted on the device); the cross-attention K/V are shared.
        core_attn::kv_snapshot_pool pool(c->kv_k, c->kv_v);
        auto save_fn = [&pool](cohere_v2_context*) { return pool.save(); };
        auto restore_fn = [&pool](cohere_v2_context*, core_attn::kv_snapshot* sn) { pool.restore(sn); };
        auto free_fn = [&pool](core_attn::kv_snapshot* sn) { pool.release(sn); };
        bool decode_failed = false;
        auto step_fn = [&decode_failed](cohere_v2_context* cc, int32_t tok, int n_past) -> float* {
            if (decode_failed)
                return nullptr;
            std::vector<float> lg;
            if (!decoder_step(cc, {tok}, n_past, lg)) {
                decode_failed = true;
                return nullptr;
            }
            float* r = (float*)std::malloc(lg.size() * sizeof(float));
            std::memcpy(r, lg.data(), lg.size() * sizeof(float));
            return r;
        };
        core_beam_decode::Config bc;
        bc.semantics = core_beam_decode::Semantics::HF;
        bc.repetition_step = repetition_step;
        bc.max_new_tokens = limit;
        bc.eos_id = hp.eos;
        bc.vocab_size = hp.vocab;
        bc.beam_size = c->params.beam_size;
        bc.prompt_len = (int)prompt.size();
        auto br =
            core_beam_decode::run_with_probs_branched(c, logits.data(), save_fn, restore_fn, free_fn, step_fn, bc);
        if (decode_failed)
            return false;
        for (size_t i = 0; i < br.tokens.size() && br.tokens[i] != hp.eos; i++) {
            out.push_back(br.tokens[i]);
            if (logprobs)
                logprobs->push_back(std::log(std::max(br.probs[i], 1e-30f)));
        }
        return true;
    }
    const auto greedy_start = shadow ? Clock::now() : Clock::time_point{};
    int n_past = (int)prompt.size();
    // K-step: pending[i] are the logits after feeding the token the device chose for pending[i-1]
    std::vector<std::vector<float>> pending;
    std::vector<int32_t> dev;
    size_t pi = 0;
    core_step_cache::Entry* spec_e = nullptr; // pipelined K-step: the block queued ahead
    int spec_slot = 1, spec_n_past = -1;
    // A biased pick can differ from the device's argmax: the K-step checks below then drop the block.
    core_context_bias::MatchState hw;
    std::vector<int> counts(c->frequency_penalty > 0.0f ? (size_t)hp.vocab : 0);
    std::vector<float> scratch;
    core_repetition::State repetition;
    for (int step = 0; step < limit; step++) {
        if (all_logits)
            all_logits->insert(all_logits->end(), logits.begin(), logits.end());
        const int t = pick_token(c, hw, counts, logits.data(), (int)logits.size(), scratch);
        if (t == hp.eos)
            break;
        out.push_back(t);
        if (!counts.empty())
            counts[(size_t)t]++;
        core_context_bias::advance(c->hotword_trie, hw, t);
        if (logprobs)
            logprobs->push_back(log_softmax_at(logits, t));
        if (step + 1 == limit)
            break;
        if (repetition_step && !shadow && !all_logits && repetition.advance(out.data(), out.size())) {
            *repetition_step = step + 1;
            break; // drain any queued K-step block below
        }
        // the block's next row is valid only if it was computed from this token
        if (pi > 0 && pi < pending.size() && dev[pi - 1] == t) {
            logits.swap(pending[pi++]);
            c->kstep_used++;
            n_past++;
            continue;
        }
        if (c->kpipe && !all_logits && c->kstep > 1) {
            // Pipelined: the speculative block continues the chain iff this token is what the device chose
            // after the previous block's last row (dev.back()), i.e. every row of that block was consumed.
            const int K = c->kstep, ctx_len = (int)c->kv_k->ne[1];
            const bool chain =
                spec_e && spec_n_past == n_past && pi == pending.size() && !dev.empty() && dev.back() == t;
            if (!chain && spec_e) { // drop the speculative block: its KV positions are rewritten below
                ggml_backend_event_synchronize(c->kpipe_ev[spec_slot]);
                spec_e = nullptr;
            }
            core_step_cache::Entry* cur = spec_e;
            int cur_slot = spec_slot;
            if (!cur) {
                cur_slot = 0;
                cur = kpipe_submit(c, cur_slot, false, t, n_past);
            }
            spec_e = nullptr;
            if (cur) {
                // queue the next block before reading this one (it starts from this block's last logits)
                if (step + 1 + K < limit && n_past + 2 * K <= ctx_len) {
                    spec_slot = 1 - cur_slot;
                    spec_n_past = n_past + K;
                    spec_e = kpipe_submit(c, spec_slot, true, 0, spec_n_past);
                }
                kpipe_collect(c, cur_slot, cur, pending, dev);
                logits.swap(pending[0]);
                pi = 1;
                c->kstep_used++;
                n_past++;
                continue;
            }
        }
        pending.clear();
        pi = 0;
        if (!all_logits && c->kstep > 1 && decoder_kstep(c, t, n_past, pending, dev)) {
            logits.swap(pending[0]);
            pi = 1;
            c->kstep_used++;
            n_past++;
            continue;
        }
        if (!decoder_step(c, {t}, n_past, logits))
            return false;
        n_past++;
    }
    if (spec_e) // a block queued past the end (EOS or limit): let it finish before anything reuses the KV
        ggml_backend_event_synchronize(c->kpipe_ev[spec_slot]);
    // Shadow replay: the original greedy result (including logprobs) remains
    // authoritative even if measurement fails. Both sweeps use prompt KV only.
    if (shadow) {
        const auto start = Clock::now();
        auto elapsed = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        bool shadow_ok = true;
        if (all_logits || !counts.empty() || !c->hotword_trie.empty()) {
            fprintf(stderr, "%s: spec shadow skipped: requires plain greedy decoding\n", kTag);
        } else {
            auto sweep = [&](const char* name, const std::vector<int>& widths, const core_spec_decode::Tokens& draft,
                             const ctc_shadow_draft* ctc) {
                for (int width : widths) {
                    try {
                        core_spec_decode::Stats stats;
                        core_spec_decode::Tokens replay;
                        auto verify = [&](const auto& ids, size_t past, auto& predictions) {
                            if (!decoder_verify(c, ids, (int)past, predictions, nullptr))
                                return false;
                            return std::all_of(predictions.begin(), predictions.end(),
                                               [&](int32_t id) { return id >= 0 && id < hp.vocab; });
                        };
                        const size_t budget = (size_t)std::max(0, limit);
                        const int32_t first = out.empty() ? hp.eos : out.front();
                        const auto t0 = Clock::now();
                        if (!core_spec_decode::run(first, hp.eos, prompt.size(), budget, (size_t)width, draft, verify,
                                                   replay, stats)) {
                            fprintf(stderr, "%s: %s K=%d failed=1\n", kTag, name, width);
                            shadow_ok = false;
                            break;
                        }
                        const double wall = elapsed(t0, Clock::now());
                        const bool exact = replay == out && stats.eos == (out.size() < budget);
                        if (ctc && ctc->external_result) {
                            auto& result = *ctc->external_result;
                            result.exact = (int)exact;
                            result.eos = (int)stats.eos;
                            result.tokens = (int)out.size();
                            result.draft_tokens = (int)draft.size();
                            result.forwards = (int)stats.passes;
                            result.proposed = (int)stats.proposed;
                            result.accepted = (int)stats.accepted;
                            result.corrections = (int)stats.corrections;
                            result.prefill_ms = elapsed(prefill_start, greedy_start);
                            result.greedy_ms = elapsed(greedy_start, start);
                            result.replay_ms = wall;
                        }
                        fprintf(stderr,
                                "%s: %s K=%d tokens=%zu forwards=%zu accepted=%zu proposed=%zu corrections=%zu "
                                "exact=%d eos=%d prefill_ms=%.3f greedy_ms=%.3f replay_ms=%.3f",
                                kTag, name, width, out.size(), stats.passes, stats.accepted, stats.proposed,
                                stats.corrections, (int)exact, (int)stats.eos, elapsed(prefill_start, greedy_start),
                                elapsed(greedy_start, start), wall);
                        if (ctc)
                            fprintf(stderr, " draft_tokens=%zu draft_ms=%.3f timestamps=%d draft_exact=%d",
                                    draft.size(), ctc->draft_ms, (int)ctc->timestamps, (int)(draft == out));
                        fputc('\n', stderr);
                    } catch (const std::exception&) {
                        fprintf(stderr, "%s: %s K=%d failed=1 (exception)\n", kTag, name, width);
                        shadow_ok = false;
                        break;
                    }
                }
            };
            sweep("spec-oracle", spec_widths(oracle, ctx_len), out, nullptr);
            if (shadow_ok && ctc_draft)
                sweep(ctc_draft->tag, ctc_draft->widths, ctc_draft->ids, ctc_draft);
        }
        if (!shadow_ok) {
            // Discard potentially poisoned scheduler and KV state; the current
            // result is already decoded and the next call will reinitialise.
            free_cross(c);
            free_workspace(c);
        }
        if (replay_ms)
            *replay_ms = elapsed(start, Clock::now());
    }
    return true;
}

// K chained single-token lockstep steps over nseq sequences in one (per-block) graph: step j embeds the per-
// sequence argmax of step j-1 (step 0: input "ids0"). Outputs "logits_j" (V, nseq) and "tok_j" (nseq, I32).
void build_decoder_batch_kstep(cohere_v2_context* c, ggml_context* g, ggml_cgraph* gf, int K, int n_past, int nseq) {
    const auto& hp = c->m.hp;
    const auto& bt = c->bt;
    ggml_tensor* tok = ggml_new_tensor_1d(g, GGML_TYPE_I32, nseq);
    ggml_set_name(tok, "ids0");
    ggml_set_input(tok);
    ggml_tensor* xmask = ggml_new_tensor_4d(g, GGML_TYPE_F32, bt.Tmax, 1, 1, bt.Bc);
    ggml_set_name(xmask, "xmask");
    ggml_set_input(xmask);
    std::vector<ggml_tensor*> kdep(hp.dec_layers, bt.kv_k), vdep(hp.dec_layers, bt.kv_v);
    std::vector<size_t> koff(hp.dec_layers), voff(hp.dec_layers);
    for (int il = 0; il < hp.dec_layers; il++)
        koff[il] = voff[il] = (size_t)il * bt.B * bt.kv_k->nb[3];
    for (int j = 0; j < K; j++) {
        ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, 1);
        ggml_format_name(pos, "pos_%d", j);
        ggml_set_input(pos);
        ggml_tensor* y = batch_forward(c, g, gf, tok, pos, nullptr, xmask, 1, n_past + j, nseq, kdep, vdep, koff, voff);
        ggml_format_name(y, "logits_%d", j);
        ggml_set_output(y);
        ggml_build_forward_expand(gf, y);
        tok = ggml_argmax(g, y); // (nseq) I32: each sequence's next input
        ggml_format_name(tok, "tok_%d", j);
        ggml_set_output(tok);
        ggml_build_forward_expand(gf, tok);
    }
}

// One batched K-step block from ids at n_past: L[j] = logits (V * nseq), D[j] = device tokens (nseq).
bool decoder_kstep_batch(cohere_v2_context* c, const std::vector<int32_t>& ids, int K, int n_past,
                         std::vector<std::vector<float>>& L, std::vector<std::vector<int32_t>>& D) {
    const auto& bt = c->bt;
    const int nseq = (int)ids.size(), V = c->m.hp.vocab;
    graph_ctx r = new_graph(c);
    build_decoder_batch_kstep(c, r.g, r.gf, K, n_past, nseq);
    ggml_free(r.g);
    if (!compute(c, r.gf, "decoder-batch-kstep"))
        return false;
    ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "ids0"), ids.data(), 0, ids.size() * sizeof(int32_t));
    for (int j = 0; j < K; j++) {
        char nm[32];
        const int32_t p = n_past + j;
        snprintf(nm, sizeof(nm), "pos_%d", j);
        ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, nm), &p, 0, sizeof(int32_t));
    }
    std::vector<float> xm((size_t)bt.Tmax * bt.Bc, 0.0f);
    for (int b = 0; b < bt.Bc; b++)
        for (int ik = bt.T_enc[b]; ik < bt.Tmax; ik++)
            xm[(size_t)b * bt.Tmax + ik] = -INFINITY;
    ggml_backend_tensor_set(ggml_graph_get_tensor(r.gf, "xmask"), xm.data(), 0, xm.size() * sizeof(float));
    if (!run(c, r.gf, "decoder-batch-kstep"))
        return false;
    L.assign(K, std::vector<float>((size_t)V * nseq));
    D.assign(K, std::vector<int32_t>(nseq));
    for (int j = 0; j < K; j++) {
        char nm[32];
        snprintf(nm, sizeof(nm), "logits_%d", j);
        get(r.gf, nm, L[j].data(), L[j].size());
        snprintf(nm, sizeof(nm), "tok_%d", j);
        ggml_backend_tensor_get(ggml_graph_get_tensor(r.gf, nm), D[j].data(), 0, nseq * sizeof(int32_t));
    }
    c->kstep_runs++;
    return true;
}

// Greedy decoding of B chunks at once: each sequence follows exactly the single-chunk loop in greedy()
// (stop at EOS or the length limit); finished sequences keep stepping in lockstep, their logits unused.
bool greedy_batch(cohere_v2_context* c, const std::vector<const float*>& encs, const std::vector<int>& T_encs,
                  const std::vector<int32_t>& prompt, int max_new, std::vector<std::vector<int32_t>>& outs,
                  std::vector<std::vector<float>>& lps, std::vector<int>* repetition_steps = nullptr) {
    decode_scratch scratch_guard{c};
    const auto& hp = c->m.hp;
    const int B = (int)encs.size(), V = hp.vocab, P = (int)prompt.size();
    if (!prepare_batch(c, encs, T_encs))
        return false;
    const int ctx_len = (int)c->bt.kv_k->ne[1];
    int limit = std::min(hp.max_length, ctx_len) - P;
    if (max_new > 0)
        limit = std::min(limit, max_new);
    outs.assign(B, {});
    lps.assign(B, {});
    std::vector<int32_t> ids;
    for (int b = 0; b < B; b++)
        ids.insert(ids.end(), prompt.begin(), prompt.end());
    std::vector<float> logits;
    if (!decoder_step_batch(c, ids, P, 0, logits))
        return false;
    std::vector<char> done(B, 0);
    std::vector<core_repetition::State> repetition(repetition_steps ? B : 0);
    if (repetition_steps)
        repetition_steps->assign(B, 0);
    int n_past = P;
    // K-step blocks (c->kstep > 1): pend[i] are the logits after feeding the device tokens dev[i-1]
    std::vector<std::vector<float>> pend;
    std::vector<std::vector<int32_t>> dev;
    size_t pi = 0;
    std::vector<core_context_bias::MatchState> hws(B);
    std::vector<std::vector<int>> counts(B, std::vector<int>(c->frequency_penalty > 0.0f ? (size_t)V : 0));
    std::vector<float> scratch;
    for (int step = 0; step < limit; step++) {
        ids.assign(B, hp.eos);
        int live = 0;
        for (int b = 0; b < B; b++) {
            if (done[b])
                continue;
            const std::vector<float> lb(logits.begin() + (size_t)b * V, logits.begin() + (size_t)(b + 1) * V);
            const int t = pick_token(c, hws[b], counts[b], lb.data(), V, scratch);
            if (t == hp.eos) {
                done[b] = 1;
                continue;
            }
            outs[b].push_back(t);
            if (!counts[b].empty())
                counts[b][(size_t)t]++;
            core_context_bias::advance(c->hotword_trie, hws[b], t);
            lps[b].push_back(log_softmax_at(lb, t));
            if (repetition_steps && step + 1 < limit && repetition[b].advance(outs[b].data(), outs[b].size())) {
                (*repetition_steps)[b] = step + 1;
                done[b] = 1;
                continue;
            }
            ids[b] = t;
            live++;
        }
        if (live == 0 || step + 1 == limit)
            break;
        // the block's next row is valid only if every live sequence's token is the one the device fed
        bool chain = pi > 0 && pi < pend.size();
        for (int b = 0; chain && b < B; b++)
            chain = done[b] || dev[pi - 1][b] == ids[b];
        if (chain) {
            logits.swap(pend[pi++]);
            c->kstep_used++;
            n_past++;
            continue;
        }
        pend.clear();
        pi = 0;
        const int kb = c->kstep_batch;
        if (kb > 1 && n_past + kb <= ctx_len && decoder_kstep_batch(c, ids, kb, n_past, pend, dev)) {
            logits.swap(pend[0]);
            pi = 1;
            c->kstep_used++;
            n_past++;
            continue;
        }
        if (!decoder_step_batch(c, ids, 1, n_past, logits))
            return false;
        n_past++;
    }
    return true;
}

bool build_prompt(const model& m, const char* language, const char* mode, std::vector<int32_t>& out) {
    std::string lang_tok;
    if (!language || !*language || !strcmp(language, "auto")) {
        lang_tok = m.auto_lang_token;
    } else {
        if (std::find(m.langs.begin(), m.langs.end(), language) == m.langs.end())
            return false;
        lang_tok = std::string("<|") + language + "|>";
    }
    const std::string md = (mode && *mode) ? mode : (m.modes.empty() ? "verbatim" : m.modes.front());
    if (!m.modes.empty() && std::find(m.modes.begin(), m.modes.end(), md) == m.modes.end())
        return false;
    out.clear();
    for (std::string piece : m.prompt_template) {
        if (piece == "<|{language}|>")
            piece = lang_tok;
        else if (piece == "<|{transcript_mode}|>")
            piece = "<|" + md + "|>";
        auto it = m.tok2id.find(piece);
        if (it == m.tok2id.end()) {
            fprintf(stderr, "%s: prompt token '%s' not in vocab\n", kTag, piece.c_str());
            return false;
        }
        out.push_back(it->second);
    }
    return true;
}

// SentencePiece-style detokenisation: drop control tokens, ▁ -> space, <0xNN> byte fallback.
std::string detok(const model& m, const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int)m.vocab.size())
            continue;
        const std::string& t = m.vocab[id];
        if (t.size() >= 4 && t.compare(0, 2, "<|") == 0 && t.compare(t.size() - 2, 2, "|>") == 0)
            continue;
        if (t == "<unk>" || t == "<pad>")
            continue;
        if (t.size() == 6 && t.compare(0, 3, "<0x") == 0 && t[5] == '>') {
            s.push_back((char)std::strtol(t.substr(3, 2).c_str(), nullptr, 16));
            continue;
        }
        size_t p = 0;
        std::string piece = t;
        while ((p = piece.find("\xE2\x96\x81", p)) != std::string::npos)
            piece.replace(p, 3, " ");
        s += piece;
    }
    // Byte fallback pieces may be individual bytes, so validate only after
    // assembling the transcript. A decoder loop must not emit invalid UTF-8
    // through the direct result API or subtitle writers (#668).
    core_utf8::replace_invalid(s);
    const size_t b = s.find_first_not_of(' ');
    const size_t e = s.find_last_not_of(' ');
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
}

// The override may only shorten the model window. Ignore invalid values.
int chunk_seconds(const char* value, int model_max) {
    if (!value || !*value)
        return model_max;
    char* end = nullptr;
    const long seconds = std::strtol(value, &end, 10);
    return *end == '\0' && seconds > 0 && seconds < model_max ? (int)seconds : model_max;
}

// Search backwards from the nominal start for the nearest quiet window.
// Compare mean-square energy against the search region (half its RMS).
int quiet_overlap_start(const float* samples, int earliest, int nominal, int sr) {
    if (earliest >= nominal)
        return nominal;
    const int window = sr / 10;
    const int step = std::max(1, sr / 100);
    auto energy = [&](int start, int end) {
        double sum = 0.0;
        for (int i = start; i < end; i++)
            sum += (double)samples[i] * samples[i];
        return sum / (end - start);
    };
    const double threshold = 0.25 * energy(earliest, nominal + window);
    for (int start = nominal;; start = std::max(earliest, start - step)) {
        if (energy(start, start + window) <= threshold)
            return start;
        if (start == earliest)
            return nominal;
    }
}

// Long audio, as CohereAsrFeatureExtractor._split_audio_chunks_energy: each
// chunk of at most max_clip_s ends at the start of the quietest (lowest RMS)
// 1600-sample window within its last `search_s` seconds. With overlap enabled,
// the next chunk can start up to two seconds before its nominal start to
// begin on quieter audio.
std::vector<std::pair<int, int>> chunks(const float* s, int n, int sr, int max_clip_s, int search_s, int overlap = 0) {
    const int chunk = std::max(1, max_clip_s * sr), win = 1600;
    overlap = std::max(0, std::min(overlap, chunk / 4));
    const int extra = overlap >= sr / 10 && overlap > 0 ? std::min(2 * sr, chunk / 4 - overlap) : 0;
    // Searching a whole short clip would pick its first sample on silence,
    // advancing only one sample per chunk. Keep at least half the window.
    const int context = std::min(chunk / 2, std::max(1, search_s * sr));
    std::vector<std::pair<int, int>> out;
    if (n <= chunk) {
        out.emplace_back(0, n);
        return out;
    }
    int idx = 0;
    while (idx < n) {
        if (chunk >= n - idx) {
            out.emplace_back(idx, n);
            break;
        }
        const int lo = std::max(idx, idx + chunk - context), hi = std::min(idx + chunk, n);
        int split = idx + chunk;
        if (hi > lo) {
            if (hi - lo <= win) {
                split = lo + (hi - lo) / 2;
            } else {
                double best = INFINITY;
                split = lo;
                for (int i = 0; i < hi - lo - win; i += win) {
                    double e = 0.0;
                    for (int k = 0; k < win; k++)
                        e += (double)s[lo + i + k] * s[lo + i + k];
                    e = std::sqrt(e / win);
                    if (e < best) {
                        best = e;
                        split = lo + i;
                    }
                }
            }
        }
        split = std::max(idx + 1, std::min(split, n));
        out.emplace_back(idx, split);
        const int nominal = std::max(idx + 1, split - overlap);
        const int earliest = std::max(idx + 1, nominal - extra);
        idx = quiet_overlap_start(s, earliest, nominal, sr);
    }
    return out;
}

// ---- word timestamps -----------------------------------------------------------
//
// Port of CohereAsrV2Processor.align_word_timestamps: the transcript is
// re-tokenized, grouped into words (a word starts with "▁"; one piece per word
// in Chinese and Japanese), each word normalized (NFKC, casefold, no
// punctuation) and re-tokenized into the CTC head's labels, which are
// force-aligned on the head's 80 ms frames. The word boundary head then places
// each word's start and end on the 10 ms spectrogram frames within a window
// around those anchors (see place_boundaries).

void put_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

std::vector<uint32_t> codepoints(const std::string& s) {
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < s.size();)
        cps.push_back(core_unicode::utf8_next(s.data(), s.size(), i));
    return cps;
}

bool is_space_cp(uint32_t cp) {
    return cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F) ||
           core_unicode::category(cp) == core_unicode::CAT_WS;
}

// _normalize_ctc_text: NFKC, casefold, drop controls and punctuation/symbols except
// a decimal point between digits (or any point when spaces are dropped).
std::string normalize_ctc_text(const model& m, const std::string& text, bool keep_spaces) {
    std::vector<uint32_t> cps;
    for (uint32_t cp : codepoints(text)) {
        auto it = m.nfkc.find(cp);
        if (it == m.nfkc.end())
            cps.push_back(cp);
        else
            for (uint32_t c : codepoints(it->second))
                cps.push_back(c);
    }
    std::string out;
    bool last_space = false;
    for (size_t i = 0; i < cps.size(); i++) {
        const uint32_t cp = cps[i];
        if (is_space_cp(cp)) {
            if (keep_spaces && !out.empty() && !last_space) {
                out.push_back(' ');
                last_space = true;
            }
            continue;
        }
        last_space = false;
        const uint8_t cat = core_unicode::category(cp);
        if (cat == core_unicode::CAT_C)
            continue;
        if (cat == core_unicode::CAT_P) {
            const bool between_digits = i > 0 && i + 1 < cps.size() &&
                                        core_unicode::category(cps[i - 1]) == core_unicode::CAT_N &&
                                        core_unicode::category(cps[i + 1]) == core_unicode::CAT_N;
            if ((cp == '.' || cp == 0x066B) && (between_digits || !keep_spaces))
                out.push_back('.');
            continue;
        }
        auto it = m.casefold.find(cp);
        if (it != m.casefold.end())
            out += it->second;
        else
            put_utf8(out, cp);
    }
    while (!out.empty() && out.back() == ' ')
        out.pop_back();
    if (!keep_spaces)
        out.erase(std::remove(out.begin(), out.end(), ' '), out.end());
    return out;
}

using cohere_v2_hotwords::kSpmWord;

bool is_byte_piece(const std::string& p) {
    return core_spm::byte_piece_value(p) >= 0;
}

std::string normalize_ctc_piece(const model& m, const std::string& piece) {
    if (is_byte_piece(piece))
        return piece;
    const bool word_start = piece.compare(0, 3, kSpmWord) == 0;
    const std::string body = normalize_ctc_text(m, piece.substr(word_start ? 3 : 0), false);
    return body.empty() ? body : (word_start ? kSpmWord : "") + body;
}

// The tokenizer: Prepend "▁", spaces -> "▁", BPE with byte fallback (the precompiled
// NFKC charsmap is a no-op on the model's own, already normalized output).
std::vector<std::string> spm_tokenize(const model& m, const std::string& text) {
    const auto t = cohere_v2_hotwords::metaspace(text);
    std::vector<std::string> pieces;
    for (int32_t id : core_spm_bpe::bpe_merge(t, m.spm_tok2id, m.merge_rank))
        pieces.push_back(m.vocab[id]);
    return pieces;
}

// convert_tokens_to_string: "▁" -> " ", byte fallback runs decoded (an invalid run
// becomes U+FFFD per byte, as the tokenizers ByteFallback decoder does), one
// leading space stripped.
std::string pieces_to_string(const std::vector<std::string>& pieces) {
    std::string out, bytes;
    auto flush = [&]() {
        size_t i = 0;
        bool ok = true;
        while (i < bytes.size()) {
            const size_t len = core_utf8::sequence_length(bytes, i);
            if (!len) {
                ok = false;
                break;
            }
            i += len;
        }
        if (ok)
            out += bytes;
        else
            for (size_t k = 0; k < bytes.size(); k++)
                out += "\xEF\xBF\xBD";
        bytes.clear();
    };
    for (const auto& p : pieces) {
        if (is_byte_piece(p)) {
            bytes.push_back((char)std::strtol(p.substr(3, 2).c_str(), nullptr, 16));
            continue;
        }
        flush();
        size_t pos = 0;
        std::string q = p;
        while ((pos = q.find(kSpmWord, pos)) != std::string::npos)
            q.replace(pos, 3, " ");
        out += q;
    }
    flush();
    if (!out.empty() && out[0] == ' ')
        out.erase(0, 1);
    return out;
}

// Read the actual block-8 projection from run_encoder, not the C API's
// linear projection of a final encoder embedding. The alignment head is
// casefolded and punctuation-stripped: this is a draft, never emitted text.
bool ctc_draft_compatible(const model& m) {
    return m.ctc_w && m.ctc_b && m.ctc_blank > 0 && m.hp.ctc_layer >= 0 && m.hp.ctc_layer < m.hp.enc_layers &&
           m.ctc_w->ne[0] == m.hp.enc_d && m.ctc_w->ne[1] == (int64_t)m.ctc_blank + 1 &&
           m.ctc_b->ne[0] == m.ctc_w->ne[1] && m.ctc_labels.size() == (size_t)m.ctc_blank &&
           m.ctc_vocab.size() == m.ctc_labels.size();
}

// Shared alphabet gate for trainer export and dedicated-head proposals.
// A draft is never allowed to propose control, unused or unknown IDs.
bool draft_allowed(const model& m, int32_t id) {
    if (id < 0 || id >= m.hp.vocab || (size_t)id >= m.vocab.size() || id == m.hp.bos || id == m.hp.eos ||
        id == m.hp.start_token || m.vocab[id].empty() || m.vocab[id] == "<unk>" || m.vocab[id] == "<pad>" ||
        m.vocab[id].compare(0, 2, "<|") == 0)
        return false;
    if ((size_t)id < m.spm_vocab_types.size()) {
        const auto type = m.spm_vocab_types[id];
        if (type == 2 || type == 3 || type == 5)
            return false;
    }
    return true;
}

bool make_ctc_draft(const model& m, const std::vector<float>& logits, int frames, ctc_shadow_draft& draft) {
    std::string text;
    auto encode = [&](const std::string& str) {
        return core_spm_bpe::bpe_merge(cohere_v2_hotwords::metaspace(str), m.spm_tok2id, m.merge_rank);
    };
    auto valid = [&](int32_t id) {
        return id >= 0 && id < (int)m.vocab.size() && id != m.hp.bos && id != m.hp.eos && id != m.hp.start_token &&
               ((size_t)id >= m.spm_vocab_types.size() || m.spm_vocab_types[id] != 3) && m.vocab[id] != "<unk>" &&
               m.vocab[id] != "<pad>" && m.vocab[id].compare(0, 2, "<|") != 0;
    };
    auto decode = [&](const core_spec_decode::Tokens& ids) {
        std::vector<std::string> pieces;
        pieces.reserve(ids.size());
        for (auto id : ids)
            pieces.emplace_back(m.vocab[id]);
        return pieces_to_string(pieces);
    };
    return core_spec_ctc::make_draft(logits, frames, (int)m.ctc_w->ne[1], m.ctc_blank, m.ctc_labels, pieces_to_string,
                                     encode, valid, decode, draft.ids, text);
}

bool is_cj_char(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2CEAF) || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F) ||
           (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) || (cp >= 0xFF66 && cp <= 0xFF9F);
}

// Chinese / Japanese are written without spaces. For "auto" (the model doesn't
// report the language) guess from the script, as the processor does when joining.
bool no_space_language(const std::string& lang, const std::string& text) {
    if (lang == "zh" || lang == "ja")
        return true;
    if (!lang.empty() && lang != "auto")
        return false;
    int letters = 0, cj = 0;
    for (uint32_t cp : codepoints(text)) {
        if (core_unicode::is_letter(core_unicode::category(cp))) {
            letters++;
            cj += is_cj_char(cp);
        }
    }
    return 2 * cj > letters;
}

struct word_labels {
    std::string word;
    std::vector<int> labels;
};

// Japanese / Chinese retain token-sized alignment units, but a byte-fallback
// character spans several tokens. Decode it as one group before normalization;
// decoding each byte separately replaces the whole character with U+FFFD.
std::vector<std::vector<std::string>> group_ctc_pieces(const std::vector<std::string>& pieces, bool no_space) {
    std::vector<std::vector<std::string>> groups;
    for (size_t i = 0; i < pieces.size();) {
        const auto& p = pieces[i];
        if (no_space && is_byte_piece(p)) {
            const size_t start = i;
            std::string bytes;
            while (i < pieces.size() && is_byte_piece(pieces[i]))
                bytes.push_back((char)core_spm::byte_piece_value(pieces[i++]));
            for (size_t at = 0; at < bytes.size();) {
                const size_t len = std::max<size_t>(1, core_utf8::sequence_length(bytes, at));
                groups.emplace_back(pieces.begin() + (ptrdiff_t)(start + at),
                                    pieces.begin() + (ptrdiff_t)(start + at + len));
                at += len;
            }
            continue;
        }
        if (!no_space && !groups.empty() && p.compare(0, 3, kSpmWord) != 0)
            groups.back().push_back(p);
        else
            groups.push_back({p});
        ++i;
    }
    return groups;
}

std::vector<word_labels> map_to_ctc_labels(const model& m, const std::string& text, bool no_space) {
    auto groups = group_ctc_pieces(spm_tokenize(m, text), no_space);
    std::vector<word_labels> out;
    std::string leading_text;
    for (auto& g : groups) {
        word_labels w;
        w.word = pieces_to_string(g);
        const std::string norm = normalize_ctc_text(m, w.word, !no_space);
        if (!norm.empty()) {
            for (auto& p : spm_tokenize(m, norm)) {
                const std::string q = p == "<unk>" ? p : normalize_ctc_piece(m, p);
                auto it = m.ctc_vocab.find(q);
                if (it != m.ctc_vocab.end())
                    w.labels.push_back(it->second);
            }
        }
        // Punctuation has no CTC label, but is still part of the transcript.
        // Attach it to a timed neighbor instead of silently dropping it in
        // align_words. Leading punctuation belongs to the first timed unit.
        if (w.labels.empty()) {
            if (out.empty())
                leading_text += w.word;
            else
                out.back().word += w.word;
            continue;
        }
        if (!leading_text.empty()) {
            w.word.insert(0, leading_text);
            leading_text.clear();
        }
        out.push_back(std::move(w));
    }
    return out;
}

// A retry trigger, never a text-deletion rule. Either of:
//  - 32 consecutive repeats of a short token cycle, comfortably beyond ordinary
//    repeated speech such as the 9-10 occurrences of 来た in #668;
//  - 128 consecutive tokens drawn from at most 40 distinct ones. A loop need not
//    be periodic: #672 ends in "c'est, c, cest, quand,, que,,,, je dis,,". On
//    that clip cut at 25 offsets, 50 of 54 runaway decodes (F16, Q8_0, Q4_K) had
//    <= 33 distinct; an hour of spontaneous French never had < 52, and the
//    Japanese of #668 never < 48.
// Inspect the entire sequence: a loop may end before EOS, so a tail-only test
// misses the reported 183-token あ run.
bool excessive_repetition(const std::vector<int32_t>& ids) {
    core_repetition::State repetition;
    for (size_t n = 1; n <= ids.size(); ++n)
        if (repetition.advance(ids.data(), n))
            return true;
    return false;
}

bool retry_repetitive_decode(cohere_v2_context* c, const float* enc, int T_enc, const std::vector<int32_t>& prompt,
                             std::vector<int32_t>& ids, std::vector<float>& logprobs, int* repetition_step = nullptr) {
    const int requested_beam = c->params.beam_size;
    // An aborted beam search has no winning tokens to inspect.
    const bool aborted = repetition_step && *repetition_step;
    if (requested_beam >= 5 || (!aborted && !excessive_repetition(ids)))
        return false;
    std::vector<int32_t> retry_ids;
    std::vector<float> retry_lp;
    struct restore_beam {
        int& beam;
        int saved;
        ~restore_beam() { beam = saved; }
    } restore{c->params.beam_size, requested_beam};
    c->params.beam_size = 5;
    int retry_step = 0;
    const bool ok = greedy(c, enc, T_enc, prompt, c->params.max_new_tokens, retry_ids, &retry_lp, nullptr, nullptr,
                           nullptr, repetition_step ? &retry_step : nullptr);
    if (retry_step && std::getenv("CRISPASR_COHERE_V2_BENCH"))
        fprintf(stderr, "%s: bench beam-5 retry stopped at step %d (repetition)\n", kTag, retry_step);
    if (!ok || retry_step || retry_ids.empty() || excessive_repetition(retry_ids) || detok(c->m, retry_ids).empty())
        return false;
    if (repetition_step)
        *repetition_step = 0;
    ids.swap(retry_ids);
    logprobs.swap(retry_lp);
    return true;
}

// One decoded stretch of audio, samples [a, b).
struct chunk_state {
    int a = 0, b = 0, T = 0, T_enc = 0;
    std::vector<float> mel, enc, h_ctc, h_wb; // h_*: the timestamp heads' logits (CTC, word boundary)
    std::vector<int32_t> ids;
    std::vector<float> lp;
    ctc_shadow_draft ctc_draft;
    bool ctc_ready = false;
    double mel_ms = 0, enc_ms = 0, dec_ms = 0;
    bool looping = false;
    int repetition_step = 0; // nonzero: incomplete, never emit this decode
};

// An explicit width selects a real decode. Never inherit a sweep, a shadow
// experiment or a tuned decoder that has not been compared against this path.
int spec_decode_width(const cohere_v2_context* c, bool timestamps, const std::string& lang, const std::string& mode,
                      size_t chunks) {
    const char* value = std::getenv("CRISPASR_COHERE_V2_SPEC_DECODE");
    if (!value || !*value || !std::strcmp(value, "0"))
        return 0;
    const auto set = [](const char* name) {
        const char* v = std::getenv(name);
        return v && *v;
    };
    const auto widths = spec_widths(value, 32);
    if (widths.size() != 1 || widths[0] < 2 || std::to_string(widths[0]) != value || !c->spec_head ||
        !c->spec_head->supports(lang) || c->backend != c->backend_cpu || c->backend_blas || c->batch != 1 ||
        c->params.beam_size != 1 || c->frequency_penalty != 0 || !c->hotword_trie.empty() || timestamps ||
        mode != "verbatim" || chunks != 1 || c->flash || c->kstep > 1 || c->step_cache.enabled || c->graph_cache ||
        c->boundary_fix || set("CRISPASR_COHERE_V2_SPEC_ORACLE") || set("CRISPASR_COHERE_V2_SPEC_CTC") ||
        set("CRISPASR_COHERE_V2_SPEC_HEAD_K")) {
        fprintf(stderr,
                "%s: spec-decode skipped: requires K=2..32, a matching head, one plain CPU EN/DE verbatim "
                "chunk, batch=1, no timestamps or shadow modes\n",
                kTag);
        return 0;
    }
    return widths[0];
}

// One target prefill and one verification loop. Only publish tokens and
// confidences together after the whole decode succeeds. The scope guard
// retires every graph referencing cross KV before the caller resets self KV.
bool decode_spec_head(cohere_v2_context* c, chunk_state& st, const std::vector<int32_t>& prompt, int width) try {
    decode_scratch scratch_guard{c};
    const auto& hp = c->m.hp;
    if (!ensure_kv(c) || !prepare_cross(c, st.enc.data(), st.T_enc))
        return false;
    int limit = std::min(hp.max_length, (int)c->kv_k->ne[1]) - (int)prompt.size();
    if (c->params.max_new_tokens > 0)
        limit = std::min(limit, c->params.max_new_tokens);
    std::vector<float> logits, scores;
    auto valid = [&](const std::vector<float>& row) {
        return (int)row.size() == hp.vocab && !row.empty() &&
               std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); });
    };
    if (limit < 1 || !decoder_step(c, prompt, 0, logits) || !valid(logits))
        return false;
    const int32_t first = (int32_t)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (first != hp.eos)
        scores.push_back(log_softmax_at(logits, first));
    std::vector<std::vector<float>> rows;
    auto verify = [&](const auto& ids, size_t past, auto& predictions) {
        if (ids.size() == 1) {
            rows.resize(1);
            if (!decoder_step(c, ids, (int)past, rows[0]))
                return false;
        } else if (!decoder_verify(c, ids, (int)past, predictions, &rows) || rows.size() != ids.size()) {
            return false;
        }
        // Use the ordinary greedy tie rule, even if a backend argmax differs.
        predictions.clear();
        for (const auto& row : rows) {
            if (!valid(row))
                return false;
            predictions.push_back((int32_t)(std::max_element(row.begin(), row.end()) - row.begin()));
        }
        return true;
    };
    auto score = [&](size_t i, int32_t id) {
        scores.push_back(log_softmax_at(rows[i], id));
        return std::isfinite(scores.back());
    };
    core_spec_decode::Stats stats;
    core_spec_decode::Tokens tokens;
    if (!core_spec_decode::run(first, hp.eos, prompt.size(), (size_t)limit, (size_t)width, st.ctc_draft.ids, verify,
                               tokens, stats, score) ||
        tokens.size() != scores.size() || (!scores.empty() && !std::isfinite(scores.front())))
        return false;
    st.ids.swap(tokens);
    st.lp.swap(scores);
    fprintf(stderr,
            "%s: spec-decode K=%d tokens=%zu forwards=%zu accepted=%zu proposed=%zu corrections=%zu eos=%d "
            "draft_tokens=%zu draft_ms=%.3f\n",
            kTag, width, st.ids.size(), stats.passes, stats.accepted, stats.proposed, stats.corrections, (int)stats.eos,
            st.ctc_draft.ids.size(), st.ctc_draft.draft_ms);
    return true;
} catch (const std::exception&) {
    return false;
}

// For a chunk that loops with beam 5 as well (#674): the decoder loses count in a long run of a repeated word and
// never reaches the speech after it. Cut the chunk at the quietest 100 ms of its middle half and decode both parts
// on their own, cutting again while a part loops and is at least 2 s long. Parts come out in time order and their
// spectrogram frames add up to the chunk's, so word times stay exact.
// `decode` runs the encoder, the decoder and the beam-5 retry on [a, b); false = it failed.
bool decode_in_parts(const float* s, int a, int b, int sr, int hop, const std::function<bool(chunk_state&)>& decode,
                     std::vector<chunk_state>& out) {
    const int n = b - a, win = sr / 10, step = win / 4;
    int cut = a + n / 2;
    double best = INFINITY;
    for (int i = a + n / 4; i + win <= a + n - n / 4; i += step) {
        double e = 0.0;
        for (int k = 0; k < win; k++)
            e += (double)s[i + k] * s[i + k];
        if (e < best) {
            best = e;
            cut = i + win / 2;
        }
    }
    cut = a + (cut - a) / hop * hop;
    for (const auto& part : {std::make_pair(a, cut), std::make_pair(cut, b)}) {
        chunk_state st;
        st.a = part.first;
        st.b = part.second;
        if (!decode(st))
            return false;
        st.looping = st.repetition_step || excessive_repetition(st.ids);
        if (st.looping && st.b - st.a >= 2 * sr) {
            if (!decode_in_parts(s, st.a, st.b, sr, hop, decode, out))
                return false;
        } else {
            out.push_back(std::move(st));
        }
    }
    return true;
}

// _place_word_boundaries: starts/ends on the spectrogram frames, start_1 < end_1 <=
// start_2 < ..., each word >= min_dur frames, each boundary within `window` of its
// anchor, maximizing the summed log-sigmoid scores minus penalty * distance.
bool place_boundaries(const std::vector<double>& start_s, const std::vector<double>& end_s,
                      const std::vector<std::pair<double, double>>& anchors, double window, double penalty, int min_dur,
                      std::vector<std::pair<int, int>>& out) {
    out.clear();
    if (anchors.empty())
        return true;
    const int P = (int)start_s.size();
    const double UNREACH = -1e18;
    struct step {
        int low;
        std::vector<int> back; // index into the previous window
    };
    std::vector<step> steps;
    int prev_low = 0;
    std::vector<double> prev_vals, prev_best;
    std::vector<int> prev_best_idx;
    for (int bnd = 0; bnd < 2 * (int)anchors.size(); bnd++) {
        const double anchor = bnd % 2 == 0 ? anchors[bnd / 2].first : anchors[bnd / 2].second;
        const int low = (int)std::max(0.0, std::floor(anchor - window));
        const int high = (int)std::min((double)P - 1, std::ceil(anchor + window));
        if (low > high)
            return false;
        const auto& sc = bnd % 2 == 0 ? start_s : end_s;
        std::vector<double> vals(high - low + 1);
        step st{low, {}};
        for (int k = 0; k <= high - low; k++) {
            const int pos = low + k;
            const double score = sc[pos] - penalty * std::fabs(pos - anchor);
            if (bnd == 0) {
                vals[k] = score;
                continue;
            }
            const int gap = bnd % 2 == 1 ? min_dur : 0;
            int latest = std::min(pos - gap, prev_low + (int)prev_vals.size() - 1) - prev_low;
            const bool reachable = latest >= 0;
            latest = std::max(latest, 0);
            const double best = reachable ? prev_best[latest] : UNREACH;
            vals[k] = best > UNREACH / 2 ? score + best : UNREACH;
            st.back.push_back(reachable ? prev_best_idx[latest] : 0);
        }
        if (*std::max_element(vals.begin(), vals.end()) < UNREACH / 2)
            return false;
        steps.push_back(std::move(st));
        prev_low = low;
        prev_vals = vals;
        prev_best.assign(vals.size(), 0.0);
        prev_best_idx.assign(vals.size(), 0);
        for (size_t k = 0; k < vals.size(); k++) {
            prev_best[k] = k == 0 ? vals[0] : std::max(prev_best[k - 1], vals[k]);
            // among equal running maxima, the latest position
            const int cand = vals[k] >= prev_best[k] ? (int)k : 0;
            prev_best_idx[k] = k == 0 ? cand : std::max(prev_best_idx[k - 1], cand);
        }
    }
    int pos = prev_low + (int)(std::max_element(prev_vals.begin(), prev_vals.end()) - prev_vals.begin());
    std::vector<int> path = {pos};
    int win_start = prev_low;
    for (int bnd = 2 * (int)anchors.size() - 1; bnd > 0; bnd--) {
        const int start = steps[bnd - 1].low;
        pos = start + steps[bnd].back[pos - win_start];
        win_start = start;
        path.push_back(pos);
    }
    std::reverse(path.begin(), path.end());
    for (size_t w = 0; w < anchors.size(); w++)
        out.emplace_back(path[2 * w], path[2 * w + 1]);
    return true;
}

struct word_time {
    std::string word;
    double t0, t1;
};

constexpr int kCtcStep = 8; // spectrogram frames per encoder frame

// Omitted speech can attract the first or last labels of a nearby word.
// If the gap exceeds both refinement windows, try the whole word on each
// side without moving any other word's CTC anchors.
ctc_label_span word_span(const float* logits, int V, int blank, const std::vector<int>& labels,
                         const ctc_label_span* spans, int window) {
    const ctc_label_span original{spans[0].start, spans[labels.size() - 1].end};
    if (window <= 0 || labels.size() == 1)
        return original;
    auto large_gap = [window](ctc_label_span a, ctc_label_span b) {
        return (b.start - a.end) * kCtcStep > 2LL * window;
    };
    size_t cut = 0;
    for (size_t i = 1; i < labels.size(); ++i) {
        if (large_gap(spans[i - 1], spans[i])) {
            if (cut) // more than two possible locations
                return original;
            cut = i;
        }
    }
    if (!cut)
        return original;

    const int margin = window / kCtcStep;
    ctc_label_span sides[] = {{original.start, spans[cut - 1].end + margin}, {spans[cut].start - margin, original.end}};
    double score[2] = {};
    size_t supported[2] = {};
    for (int s = 0; s < 2; ++s) {
        auto& side = sides[s];
        const float* rows = logits + (size_t)side.start * V;
        const auto path = ctc_forced_align_labels(rows, side.end - side.start, V, labels, blank);
        if (path.empty())
            return original;
        // Compare against blank on the same frames. Log-softmax cancels and
        // any extra blank frames in the longer window cost nothing.
        for (size_t i = 0; i < path.size(); ++i) {
            if (i && large_gap(path[i - 1], path[i]))
                return original;
            bool matched = false;
            for (int t = path[i].start; t < path[i].end; ++t) {
                const float* row = rows + (size_t)t * V;
                const double delta = (double)row[labels[i]] - row[blank];
                score[s] += delta;
                matched |= delta > 0;
            }
            supported[s] += matched;
        }
        side = {side.start + path.front().start, side.start + path.back().end};
    }
    if (!large_gap(sides[0], sides[1]) || score[0] == score[1])
        return original;
    const int best = score[0] > score[1] ? 0 : 1;
    const int other = 1 - best;
    // A strong prefix alone can beat blank. If both sides do, require the
    // winner to be the only side with evidence for every label.
    if (score[other] > 0 && (supported[best] < labels.size() || supported[other] == labels.size()))
        return original;
    // A supported label cannot justify recovery if the whole path fails to beat blank.
    return score[best] > 0 ? sides[best] : original;
}

// Word times (seconds, relative to the chunk) for one chunk's transcript.
bool align_words(cohere_v2_context* c, const std::string& text, const std::string& lang, const float* mel, int T_mel,
                 const std::vector<float>& ctc_logits, const std::vector<float>& wb, int T_enc, bool boundary_mode,
                 std::vector<word_time>& out, std::string& error,
                 std::vector<std::pair<int, int>>* deferred = nullptr) {
    const auto& m = c->m;
    const auto& hp = m.hp;
    out.clear();
    if (deferred)
        deferred->clear();
    if (m.ctc_blank < 0) {
        error = "this GGUF has no word timestamp vocabulary (re-convert it)";
        return false;
    }
    const bool no_space = no_space_language(lang, text);
    auto words = map_to_ctc_labels(m, text, no_space);
    std::vector<int> labels;
    for (auto& w : words)
        labels.insert(labels.end(), w.labels.begin(), w.labels.end());
    if (labels.empty())
        return true;
    const int frames = (T_mel + kCtcStep - 1) / kCtcStep;
    const int T = std::min(frames, T_enc);
    // CTC needs a blank between equal labels, including across words. Like the
    // reference processor, split each frame in two only if the target needs it.
    size_t required = labels.size();
    for (size_t i = 1; i < labels.size(); ++i)
        required += labels[i] == labels[i - 1];
    if (T <= 0 || required > 2 * (size_t)T) {
        error = "CTC alignment needs " + std::to_string(required) + " steps for " + std::to_string(T) + " frames";
        return false;
    }
    const bool split = required > (size_t)T;
    const auto& logits = ctc_logits; // (V, T_enc), computed in the encoder graph
    const int V = (int)m.ctc_w->ne[1];
    auto spans = ctc_forced_align_labels(logits.data(), T, V, labels, m.ctc_blank, split);
    if (spans.empty()) {
        error =
            "CTC alignment failed (" + std::to_string(T) + " frames for " + std::to_string(labels.size()) + " labels)";
        return false;
    }
    const double hop_s = (double)hp.hop / hp.sample_rate;
    const int step = split ? kCtcStep / 2 : kCtcStep;
    std::vector<std::pair<double, double>> anchors;
    anchors.reserve(words.size());
    size_t li = 0;
    for (const auto& w : words) {
        auto span = word_span(logits.data(), V, m.ctc_blank, w.labels, spans.data() + li, split ? 0 : hp.wb_window);
        // Stitching uses word times to choose which tokens survive. Keep its
        // original anchors and defer corrections until after the splice.
        if (deferred) {
            const ctc_label_span original{spans[li].start, spans[li + w.labels.size() - 1].end};
            if (span.start != original.start || span.end != original.end) {
                deferred->resize(words.size());
                (*deferred)[anchors.size()] = {span.start * step, span.end * step};
                span = original;
            }
        }
        li += w.labels.size();
        anchors.emplace_back(span.start * step, span.end * step);
    }
    auto use_ctc = [&]() {
        // The last half of a padded encoder frame can start past the audio.
        if (anchors.back().first >= T_mel) {
            error = "last CTC word starts in padding";
            return false;
        }
        for (size_t i = 0; i < words.size(); ++i) {
            const auto& [start, end] = anchors[i];
            out.push_back({words[i].word, start * hop_s, std::min(end, (double)T_mel) * hop_s});
        }
        return true;
    };
    if (!boundary_mode)
        return use_ctc();
    (void)mel; // the boundary head's mel input was consumed in the encoder graph
    // log-sigmoid scores, plus a position past the last frame (repeating its scores) where the last word can end
    std::vector<double> ss(T_mel + 1), es(T_mel + 1);
    auto logsig = [](double x) { return x >= 0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x)); };
    for (int t = 0; t < T_mel; t++) {
        ss[t] = logsig(wb[t]);
        es[t] = logsig(wb[(size_t)T_mel + t]);
    }
    ss[T_mel] = ss[T_mel - 1];
    es[T_mel] = es[T_mel - 1];
    std::vector<std::pair<int, int>> bounds;
    if (!place_boundaries(ss, es, anchors, hp.wb_window, hp.wb_penalty, hp.wb_min_dur, bounds)) {
        error = "infeasible word boundary placement, using CTC times";
        return use_ctc();
    }
    for (size_t i = 0; i < words.size(); i++)
        out.push_back({words[i].word, bounds[i].first * hop_s, bounds[i].second * hop_s});
    if (deferred) {
        for (auto& span : *deferred)
            if (span.second && place_boundaries(ss, es, {span}, hp.wb_window, hp.wb_penalty, hp.wb_min_dur, bounds))
                span = bounds.front();
    }
    return true;
}

template <typename T> T* dup_vec(const std::vector<T>& v) {
    T* r = (T*)malloc(std::max<size_t>(1, v.size()) * sizeof(T));
    if (!v.empty())
        std::memcpy(r, v.data(), v.size() * sizeof(T));
    return r;
}

// Retain only the transcript and timing data, never the encoder output of past batches.
struct decoded_piece {
    int frames;
    std::string text;
    std::vector<int32_t> ids;
    std::vector<float> lp;
    std::vector<word_time> words;
    std::string align_error;
    int a = 0, b = 0; // samples [a, b) of the input
    // Only populated for overlapping chunks with a correction. Entries follow
    // words, in mel frames, with {0, 0} for unchanged words.
    std::vector<std::pair<int, int>> deferred = {};
};

// Match the timed units back to the original text, ignoring whitespace but
// preserving its byte offsets. Some CTC word units contain attached punctuation.
bool overlap_word_spans(const decoded_piece& piece, std::vector<std::pair<size_t, size_t>>& spans) {
    namespace bc = core_boundary_casing::detail;
    size_t cursor = 0;
    auto next_character = [&]() {
        while (cursor < piece.text.size()) {
            size_t end = cursor;
            const auto cp = core_unicode::utf8_next(piece.text.data(), piece.text.size(), end);
            if (!bc::is_ws(cp))
                break;
            cursor = end;
        }
    };
    for (const auto& w : piece.words) {
        next_character();
        const size_t start = cursor;
        for (auto cp : bc::decode(w.word)) {
            if (bc::is_ws(cp))
                continue;
            next_character();
            if (cursor >= piece.text.size() ||
                core_unicode::utf8_next(piece.text.data(), piece.text.size(), cursor) != cp)
                return false;
        }
        if (start == cursor)
            return false;
        spans.emplace_back(start, cursor);
    }
    next_character();
    return cursor == piece.text.size();
}

struct overlap_cut {
    size_t prefix_end, suffix_start, token;
};

// Only splice at a real decoder token boundary. This preserves the retained
// token IDs and their original log probabilities alongside the timed words.
bool overlap_token_cut(const model& m, const decoded_piece& p, const std::vector<std::pair<size_t, size_t>>& spans,
                       size_t word, overlap_cut& cut) {
    if (word == 0) {
        cut = {0, 0, 0};
        return true;
    }
    if (word == spans.size()) {
        cut = {p.text.size(), p.text.size(), p.ids.size()};
        return true;
    }
    const size_t end = spans[word - 1].second, start = spans[word].first;
    const std::string prefix = p.text.substr(0, end), suffix = p.text.substr(start);
    for (size_t i = 1; i < p.ids.size(); i++) {
        const std::string left = detok(m, std::vector<int32_t>(p.ids.begin(), p.ids.begin() + i));
        if (left == prefix && detok(m, std::vector<int32_t>(p.ids.begin() + i, p.ids.end())) == suffix) {
            cut = {end, start, i};
            return true;
        }
    }
    return false;
}

// Splice two independently decoded chunks inside their shared audio. Prefer a
// pair of consecutive matching words with similar absolute times. Take the
// matching word from the later chunk, where it has both left and right context.
// A shared silence is also a safe splice; otherwise the caller retries with
// non-overlapping chunks.
bool stitch_overlap(const model& m, decoded_piece& prev, decoded_piece& next, bool debug) {
    // Repetition recovery can split a chunk into pieces shorter than the
    // overlap. A reversed start or end means this pair does not cover the
    // shared audio: splicing it alone can leave words in another recovered
    // piece duplicated. Let the caller retry the input with disjoint chunks.
    if (next.a < prev.a || next.b < prev.b)
        return false;
    const double sr = m.hp.sample_rate;
    const double left = next.a / sr, right = prev.b / sr;
    if (right <= left)
        return true;
    const double center = (left + right) / 2;
    const double prev_offset = prev.a / sr, next_offset = next.a / sr;
    constexpr double tolerance = 0.35;
    std::vector<std::pair<size_t, size_t>> prev_spans, next_spans;
    if (!overlap_word_spans(prev, prev_spans) || !overlap_word_spans(next, next_spans))
        return false;

    auto midpoint = [](const word_time& w, double offset) { return offset + (w.t0 + w.t1) / 2; };
    auto matches = [&](size_t i, size_t j) {
        const double a = midpoint(prev.words[i], prev_offset), b = midpoint(next.words[j], next_offset);
        return a >= left - tolerance && b <= right + tolerance && std::abs(a - b) <= tolerance &&
               core_boundary_casing::detail::cores_equal(prev.words[i].word, next.words[j].word);
    };
    struct candidate {
        size_t i, j;
        double score;
    };
    std::vector<candidate> candidates;
    for (size_t i = 0; i < prev.words.size(); i++) {
        const double a = midpoint(prev.words[i], prev_offset);
        if (a < left + 0.15 || a > right - 0.15)
            continue;
        for (size_t j = 0; j < next.words.size(); j++) {
            if (!matches(i, j))
                continue;
            const bool before = i > 0 && j > 0 && matches(i - 1, j - 1);
            const bool after = i + 1 < prev.words.size() && j + 1 < next.words.size() && matches(i + 1, j + 1);
            if (!before && !after)
                continue;
            const double b = midpoint(next.words[j], next_offset);
            if (b < left + 0.15 || b > right - 0.15)
                continue;
            candidates.push_back({i, j, std::abs((a + b) / 2 - center) + 2 * std::abs(a - b)});
        }
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const candidate& a, const candidate& b) { return a.score < b.score; });

    auto apply = [&](size_t i, size_t j, const char* method) {
        overlap_cut a, b;
        if (!overlap_token_cut(m, prev, prev_spans, i, a) || !overlap_token_cut(m, next, next_spans, j, b))
            return false;
        if (i > 0 && j < next.words.size()) {
            const double end = prev_offset + prev.words[i - 1].t1, start = next_offset + next.words[j].t0;
            // A small boundary discrepancy can be reconciled, but a large
            // overlap or an entire reversed word indicates a bad match.
            if (end > start + 0.15 || prev_offset + prev.words[i - 1].t0 >= start)
                return false;
            if (end > start)
                prev.words[i - 1].t1 = start - prev_offset;
        }
        if (debug)
            fprintf(stderr, "%s: overlap %.2f-%.2f s: %s, keep %zu/%zu left words, drop %zu/%zu right words\n", kTag,
                    left, right, method, i, prev.words.size(), j, next.words.size());
        prev.text.resize(a.prefix_end);
        prev.ids.resize(a.token);
        prev.lp.resize(a.token);
        prev.words.resize(i);
        if (!prev.deferred.empty())
            prev.deferred.resize(i);
        next.text.erase(0, b.suffix_start);
        next.ids.erase(next.ids.begin(), next.ids.begin() + b.token);
        next.lp.erase(next.lp.begin(), next.lp.begin() + b.token);
        next.words.erase(next.words.begin(), next.words.begin() + j);
        if (!next.deferred.empty())
            next.deferred.erase(next.deferred.begin(), next.deferred.begin() + j);
        return true;
    };
    for (const auto& c : candidates)
        if (apply(c.i, c.j, "word alignment"))
            return true;

    // If both decodes have silence around the middle, there is no duplicated
    // speech to align. Leave a margin for differences in timestamp placement.
    auto silence_cut = [](const std::vector<word_time>& words, double offset, double at, size_t& i) {
        i = 0;
        while (i < words.size() && offset + words[i].t1 <= at - 0.1)
            i++;
        return i == words.size() || offset + words[i].t0 >= at + 0.1;
    };
    size_t i, j;
    if (silence_cut(prev.words, prev_offset, center, i) && silence_cut(next.words, next_offset, center, j))
        return apply(i, j, "shared silence");
    return false;
}

bool stitch_overlaps(const model& m, std::vector<std::vector<decoded_piece>>& batches, bool debug) {
    decoded_piece* prev = nullptr;
    for (auto& batch : batches) {
        for (auto& piece : batch) {
            if (prev && !stitch_overlap(m, *prev, piece, debug))
                return false;
            prev = &piece;
        }
    }
    return true;
}

// #746: chunks are decoded independently with the same prompt, so a chunk that starts in the middle of a
// sentence (the cut fell into a pause) starts with a capital: "in einem Netzwerk, Das hieß". Where the text
// before a cut does not end a sentence and the text after it starts with a capital, decode
// [cut - lead, cut + tail] once more with the same prompt and decoder settings, find the word after the cut
// there (anchored by the surrounding words, core/boundary_casing.h) and take its letter case. Nothing else
// changes: the words, their timestamps and the token log-probs stay those of the chunk decode; the first
// token's id is swapped for its recased spelling when the vocabulary has it. Ambiguity = no change.
void repair_boundary_casing(cohere_v2_context* c, const float* samples, int n, const std::vector<int32_t>& prompt,
                            std::vector<std::vector<decoded_piece>>& batches) {
    namespace bc = core_boundary_casing;
    const auto& hp = c->m.hp;
    std::vector<decoded_piece*> pieces;
    for (auto& batch : batches)
        for (auto& p : batch)
            pieces.push_back(&p);
    const bool log = c->debug || c->params.verbosity > 1;
    for (size_t i = 1; i < pieces.size(); i++) {
        decoded_piece& prev = *pieces[i - 1];
        decoded_piece& next = *pieces[i];
        if (prev.b != next.a || prev.text.empty() || next.text.empty())
            continue;
        const double cut_s = next.a / (double)hp.sample_rate;
        if (bc::ends_sentence(prev.text) || !bc::starts_capitalized(next.text)) {
            if (log)
                fprintf(stderr, "%s: boundary %.2f s: %s, kept\n", kTag, cut_s,
                        bc::ends_sentence(prev.text) ? "sentence end" : "no capital");
            continue;
        }
        const auto next_words = bc::split_words(next.text), prev_words = bc::split_words(prev.text);
        if (next_words.empty() || prev_words.empty())
            continue;
        const auto& old_word = next_words.front();
        const auto& prev_word = prev_words.back();
        const auto t0 = std::chrono::steady_clock::now();
        const int a = std::max(0, next.a - (int)(c->boundary_lead_s * hp.sample_rate));
        const int b = std::min(n, next.a + (int)(c->boundary_tail_s * hp.sample_rate));
        int T = 0, T_enc = 0;
        std::vector<float> mel = compute_mel(c->m, samples + a, b - a, T), enc;
        std::vector<int32_t> ids;
        std::vector<float> lp;
        if (T <= 0 || !run_encoder(c, mel.data(), T, enc, T_enc, nullptr, 0) ||
            !greedy(c, enc.data(), T_enc, prompt, c->params.max_new_tokens, ids, &lp, nullptr)) {
            fprintf(stderr, "%s: boundary %.2f s: overlap decode failed, kept\n", kTag, cut_s);
            continue;
        }
        const std::string overlap = detok(c->m, ids);
        const std::string new_word = bc::adopt_boundary_casing(next_words, prev_words, bc::split_words(overlap));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (log)
            fprintf(stderr, "%s: boundary %.2f s: '%s' | '%s' -> '%s' (overlap %.2f-%.2f s, %.0f ms: %s)\n", kTag,
                    cut_s, prev_word.c_str(), old_word.c_str(), new_word.c_str(), a / (double)hp.sample_rate,
                    b / (double)hp.sample_rate, ms, overlap.c_str());
        if (new_word == old_word)
            continue;
        // detok() trims, so the transcript starts with its first word
        if (next.text.compare(0, old_word.size(), old_word) != 0)
            continue;
        next.text.replace(0, old_word.size(), new_word);
        if (!next.words.empty() && next.words.front().word == old_word)
            next.words.front().word = new_word;
        for (auto& id : next.ids) {
            if (id < 0 || id >= (int)c->m.vocab.size())
                break;
            const std::string& piece = c->m.vocab[id];
            if (piece.size() >= 4 && piece.compare(0, 2, "<|") == 0 && piece.compare(piece.size() - 2, 2, "|>") == 0)
                continue; // control token
            const bool ws = piece.compare(0, 3, kSpmWord) == 0;
            const std::string body = piece.substr(ws ? 3 : 0);
            const std::string re = bc::recase_prefix(body, old_word, new_word);
            if (!re.empty() && re != body) {
                auto it = c->m.tok2id.find((ws ? std::string(kSpmWord) : std::string()) + re);
                if (it != c->m.tok2id.end())
                    id = it->second;
            }
            break;
        }
    }
}

cohere_v2_result* assemble_result(const hparams& hp, const std::vector<std::vector<decoded_piece>>& batches,
                                  const std::string& lang, bool want_words, bool overlapping = false) {
    std::vector<int32_t> all_ids;
    std::vector<float> all_lp;
    std::vector<std::string> texts;
    std::vector<word_time> words;
    std::string align_error;
    double offset_s = 0.0;
    for (const auto& batch : batches) {
        for (const auto& st : batch) {
            if (!st.text.empty())
                texts.push_back(st.text);
            if (overlapping)
                offset_s = st.a / (double)hp.sample_rate;
            for (size_t i = 0; i < st.words.size(); ++i) {
                const auto& w = st.words[i];
                double start = w.t0, end = w.t1;
                if (!st.deferred.empty() && st.deferred[i].second) {
                    // A splice may have shortened the retained word.
                    const double hop = (double)hp.hop / hp.sample_rate;
                    const double a = std::max(start, st.deferred[i].first * hop);
                    const double b = std::min(end, st.deferred[i].second * hop);
                    if (a < b) {
                        start = a;
                        end = b;
                    }
                }
                words.push_back({w.word, offset_s + start, offset_s + end});
            }
            if (!st.align_error.empty())
                align_error += (align_error.empty() ? "" : " ") + st.align_error;
            // Use spectrogram length even for silence and failed alignment.
            offset_s += st.frames * (double)hp.hop / hp.sample_rate;
            all_ids.insert(all_ids.end(), st.ids.begin(), st.ids.end());
            all_lp.insert(all_lp.end(), st.lp.begin(), st.lp.end());
        }
    }
    std::string joined;
    for (auto& t : texts)
        joined += t;
    const std::string sep = no_space_language(lang, joined) ? "" : " ";
    std::string text;
    for (size_t i = 0; i < texts.size(); i++)
        text += (i ? sep : "") + texts[i];
    auto* r = (cohere_v2_result*)calloc(1, sizeof(cohere_v2_result));
    r->text = strdup(text.c_str());
    snprintf(r->language, sizeof(r->language), "%s", lang.c_str());
    r->n_tokens = (int)all_ids.size();
    r->tokens = dup_vec(all_ids);
    r->token_logprobs = dup_vec(all_lp);
    if (want_words) {
        r->n_words = (int)words.size();
        r->words = (cohere_v2_word*)calloc(std::max<size_t>(1, words.size()), sizeof(cohere_v2_word));
        for (size_t i = 0; i < words.size(); i++) {
            r->words[i].text = strdup(words[i].word.c_str());
            // whole 10 ms frames: rounding only removes float noise
            r->words[i].t0 = (float)(std::round(words[i].t0 * 100.0) / 100.0);
            r->words[i].t1 = (float)(std::round(words[i].t1 * 100.0) / 100.0);
        }
        if (!align_error.empty())
            r->align_error = strdup(align_error.c_str());
    }
    return r;
}

using batch_worker = std::unique_ptr<cohere_v2_context, decltype(&cohere_v2_free)>;

batch_worker make_batch_worker(cohere_v2_context* src, int threads) {
    batch_worker w(new cohere_v2_context(&src->m), cohere_v2_free);
    w->params = src->params;
    w->batch_workers = src->batch_workers;
    w->backend = w->backend_cpu = core_cpu_backend::init();
    if (!w->backend)
        return batch_worker(nullptr, cohere_v2_free);
    core_cpu_backend::set_n_threads(w->backend, threads);
    w->compute_meta.resize(src->compute_meta.size());
    w->direct_conv = src->direct_conv;
    w->channels_first = src->channels_first;
    w->enc_flash = src->enc_flash;
    w->fused_glu = src->fused_glu;
    w->gqa_broadcast = src->gqa_broadcast;
    w->batch_beam = src->batch_beam;
    w->cross_f16 = src->cross_f16;
    w->graph_cache = src->graph_cache;
    w->step_cache.enabled = src->step_cache.enabled;
    w->kstep_batch = src->kstep_batch;
    w->view_kv = src->view_kv;
    w->hotword_trie = src->hotword_trie;
    w->hotword_boost = src->hotword_boost;
    w->frequency_penalty = src->frequency_penalty;
    return w;
}

} // namespace

extern "C" struct cohere_v2_context_params cohere_v2_context_default_params(void) {
    cohere_v2_context_params p;
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = true;
    p.max_new_tokens = 0;
    p.word_timestamps = false;
    p.beam_size = 1;
    p.timestamp_mode = COHERE_V2_TIMESTAMPS_BOUNDARY;
    return p;
}

extern "C" struct cohere_v2_context* cohere_v2_init_from_file(const char* path,
                                                              struct cohere_v2_context_params params) {
    auto* c = new cohere_v2_context();
    c->params = params;
    c->backend_cpu = core_cpu_backend::init();
    core_cpu_backend::set_n_threads(c->backend_cpu, params.n_threads > 0 ? params.n_threads : 4);
    c->backend = params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : nullptr;
    // Auto-selection can return a second CPU backend with ggml's default thread count.
    if (!c->backend || core_cpu_backend::is_cpu(c->backend)) {
        ggml_backend_free(c->backend);
        c->backend = c->backend_cpu;
    }
    c->compute_meta.resize(ggml_tensor_overhead() * kGraphNodes + ggml_graph_overhead_custom(kGraphNodes, false));
    auto env_on = [](const char* k) {
        const char* v = std::getenv(k);
        return v && *v && std::strcmp(v, "0") != 0;
    };
    c->trim = env_on("CRISPASR_COHERE_V2_TRIM");
    c->flash = env_on("CRISPASR_COHERE_V2_FLASH");
    c->cross_f16 = env_on("CRISPASR_COHERE_V2_CROSS_F16");
    c->boundary_fix = env_on("CRISPASR_COHERE_V2_BOUNDARY_FIX");
    c->debug = env_on("CRISPASR_COHERE_V2_DEBUG");
    auto env_seconds = [](const char* k, float def) {
        const char* v = std::getenv(k);
        if (!v || !*v)
            return def;
        char* end = nullptr;
        const float x = std::strtof(v, &end);
        return (*end == '\0' && x >= 0.5f && x <= 15.0f) ? x : def;
    };
    c->boundary_lead_s = env_seconds("CRISPASR_COHERE_V2_BOUNDARY_LEAD", c->boundary_lead_s);
    c->boundary_tail_s = env_seconds("CRISPASR_COHERE_V2_BOUNDARY_TAIL", c->boundary_tail_s);
    c->overlap_s = env_seconds("CRISPASR_COHERE_V2_OVERLAP", c->overlap_s);
    // Defaults measured on Metal (M1, docs/cohere_v2/results-2026-11-27-metal): direct subsampling convs,
    // GQA broadcast and 8-chunk batched decode are the fastest combination there (25 s: -22%, 153 s:
    // -50%) with identical F16/Q8_0 output. CPU (x86 AVX512, 2026-11-28): direct conv + encoder flash +
    // fused GLU cut the Nano encoder ~25-30% (F16 3.69 -> 2.76 s, Q4_K 2.68 -> 2.18 s on 25 s), parity
    // set F16 identical (56/58, same word times), Q4_K 33/58 and CER 0.86 -> 0.48%. Vulkan (Radeon 780M, RADV,
    // 2B Q8_0, 2026-12-23): encoder -13% and decode -57% on 183 s, beam-5 decode -77%; 205/208 German
    // clips identical, FLEURS-de WER 2.55 -> 2.53%. The 3 differences come from DIRECT_CONV, so it stays opt-in
    // on Vulkan (all 208 identical without it, 4.6% slower). Each env var overrides: 0 = off, otherwise on / N.
    const char* bn = ggml_backend_name(c->backend);
    const bool cpu = core_cpu_backend::is_cpu(c->backend);
    const bool metal = !cpu && bn && std::strncmp(bn, "MTL", 3) == 0;
#if defined(__x86_64__) || defined(_M_X64)
    const bool x86 = cpu;
#else
    const bool x86 = false;
#endif
    auto env_or = [](const char* k, bool def) {
        const char* v = std::getenv(k);
        return (v && *v) ? std::strcmp(v, "0") != 0 : def;
    };
    // CUDA (T4, Kaggle 2026-11-28): batched chunks -30% total on 153 s audio, transcripts identical; DIRECT_CONV
    // (+6..13% on 25 s) and KSTEP (+6..12%) are slower there, so only the batch options are the CUDA default.
    const bool cuda = !cpu && bn && std::strncmp(bn, "CUDA", 4) == 0;
    const bool vulkan = !cpu && bn && std::strncmp(bn, "Vulkan", 6) == 0;
    c->graph_cache = env_or("CRISPASR_COHERE_V2_GRAPH_CACHE", vulkan);
    c->direct_conv = env_or("CRISPASR_COHERE_V2_DIRECT_CONV", metal || cpu);
    c->channels_first = cpu && env_or("CRISPASR_COHERE_V2_CHANNELS_FIRST", x86);
    c->gqa_broadcast = env_or("CRISPASR_COHERE_V2_GQA_BROADCAST", metal || vulkan || x86);
    // CPU (M1, 4 threads, Nano 153 s): decode 3.0-3.2x faster with 8 chunks in lockstep, transcripts identical.
    c->batch = (metal || cuda || cpu || vulkan) ? 8 : 1;
    c->batch_beam = env_or("CRISPASR_COHERE_V2_BATCH_BEAM", metal || cuda || vulkan);
    c->enc_flash = env_or("CRISPASR_COHERE_V2_ENC_FLASH", cpu || vulkan);
    c->fused_glu = env_or("CRISPASR_COHERE_V2_FUSED_GLU", cpu || vulkan);
    // Opt-in. Bit-identical to the ggml path on Arm since it calls ggml's vec_dot (12/12 JSON incl. token p on
    // Nano F16/Q8_0/Q4_K) but no faster there (M1, 4 threads); x86: +7..9% single-thread, identity unverified.
    c->step_cache.enabled = env_or("CRISPASR_COHERE_V2_STEP_CACHE", false);
    c->kstep = metal ? 4 : 0; // Metal: K=4 measured fastest (25 s: -6.5% Q8_0, -8.1% F16; K=8 less)
    if (const char* v = std::getenv("CRISPASR_COHERE_V2_KSTEP"); v && *v)
        c->kstep = std::max(0, std::min(16, std::atoi(v)));
    c->kstep_batch = metal ? 8 : 0;
    if (const char* v = std::getenv("CRISPASR_COHERE_V2_KSTEP_BATCH"); v && *v)
        c->kstep_batch = std::max(0, std::min(16, std::atoi(v)));
    c->kstep_cache.enabled = c->kstep > 1;
    // Pipelined K-step: Metal default (M1, Nano: decode -15..21%, output byte-identical); needs backend events.
    c->kpipe = env_or("CRISPASR_COHERE_V2_KSTEP_PIPE", metal) && !cpu;
    // Decoder attention without the per-step K/V cache copies (strided views into the mat-muls) and without the
    // single-query permute copies: Metal default (M1, Nano Q8_0: decode -3..11%, 28/28 parity JSON byte-identical)
    // and Vulkan default. x86 CPU default together with GQA_BROADCAST (AVX-512, 4 threads, Nano Q8_0: decode -13..21%;
    // tokens and log-probabilities bit-identical on Nano and 2B). Other CPUs are unmeasured.
    c->view_kv = env_or("CRISPASR_COHERE_V2_VIEW_KV", metal || vulkan || x86);
    c->fused_qkv = env_or("CRISPASR_COHERE_V2_FUSED_QKV", false);
    c->fused_gate_up = env_or("CRISPASR_COHERE_V2_FUSED_GATE_UP", false);
#if defined(__APPLE__)
    // Accelerate (M1, Nano 25 s, 4 threads): F16 total -66% (encoder 4.6 -> 1.3 s), Q8_0 -7% on top of the CPU
    // defaults. Other BLAS vendors (OpenBLAS on x86) are unmeasured: opt-in there.
    const bool cpu_blas_default = true;
#else
    const bool cpu_blas_default = false;
#endif
    if (cpu && env_or("CRISPASR_COHERE_V2_CPU_BLAS", cpu_blas_default))
        c->backend_blas = ggml_backend_init_by_name("BLAS", nullptr);
    if (const char* v = std::getenv("CRISPASR_COHERE_V2_STEP_CACHE_WIDTH"); v && *v)
        c->step_cache.width = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("CRISPASR_COHERE_V2_BATCH"); v && *v)
        c->batch = std::max(1, std::atoi(v));
    if (!load(c->m, path, c->backend)) {
        fprintf(stderr, "%s: failed to load '%s'\n", kTag, path);
        cohere_v2_free(c);
        return nullptr;
    }
    // Head load is opt-in. The teacher file digest is computed once, not per
    // chunk. The optional draft must match the exact local GGUF (including
    // quantization) and ordered token bytes. Never fetch or auto-select weights.
    if (const char* path_head = std::getenv("CRISPASR_COHERE_V2_SPEC_HEAD"); path_head && *path_head) {
        try {
            auto head = std::make_unique<core_cohere_spec_head::Model>();
            std::string err;
            const auto teacher_sha = core_cohere_spec_fingerprint::file(path);
            const auto tokenizer_sha = core_cohere_spec_fingerprint::vocab(c->m.vocab);
            if (teacher_sha.empty() || tokenizer_sha.empty() || (int)c->m.vocab.size() != c->m.hp.vocab) {
                fprintf(stderr, "%s: spec-head unavailable: teacher identity could not be verified\n", kTag);
            } else if (head->load(path_head, c->backend_cpu, c->m.hp.enc_d, c->m.hp.vocab, teacher_sha, tokenizer_sha,
                                  err)) {
                c->spec_head = std::move(head);
                fprintf(stderr, "%s: loaded local spec-head (CPU%s)\n", kTag,
                        env_on("CRISPASR_COHERE_V2_SPEC_DECODE") ? "" : ", shadow only");
            } else {
                fprintf(stderr, "%s: spec-head unavailable: %s\n", kTag, err.c_str());
            }
        } catch (const std::exception&) {
            fprintf(stderr, "%s: spec-head unavailable: setup failed\n", kTag);
        }
    }
    auto& max_clip_s = c->m.hp.max_clip_s;
    max_clip_s = chunk_seconds(std::getenv("CRISPASR_COHERE_V2_CHUNK_SECONDS"), max_clip_s);
    if ((c->fused_qkv || c->fused_gate_up) && !fuse_decoder_weights(c, c->fused_qkv, c->fused_gate_up))
        fprintf(stderr, "%s: decoder weight fusion skipped\n", kTag);
    if (params.verbosity > 0) {
        const auto& hp = c->m.hp;
        fprintf(stderr, "%s: encoder %d x d=%d, decoder %d x d=%d (%d/%d heads), vocab %d, %zu languages, backend %s\n",
                kTag, hp.enc_layers, hp.enc_d, hp.dec_layers, hp.dec_d, hp.dec_heads, hp.dec_kv_heads, hp.vocab,
                c->m.langs.size(), ggml_backend_name(c->backend));
        fprintf(stderr, "%s: max chunk %d s, trim=%d\n", kTag, hp.max_clip_s, c->trim);
        if (c->m.n_repacked > 0)
            fprintf(stderr, "%s: %d matmul weights in the CPU repack buffer\n", kTag, c->m.n_repacked);
        fprintf(stderr,
                "%s: options: direct_conv=%d gqa_broadcast=%d batch=%d batch_beam=%d graph_cache=%d flash=%d "
                "cross_f16=%d\n",
                kTag, c->direct_conv, c->gqa_broadcast, c->batch, c->batch_beam, c->graph_cache, c->flash,
                c->cross_f16);
        fprintf(stderr,
                "%s: options: kstep=%d kstep_pipe=%d view_kv=%d kstep_batch=%d step_cache=%d enc_flash=%d fused_glu=%d "
                "fused_qkv=%d fused_gate_up=%d metal_q8_0_nsg=%s cpu_blas=%d\n",
                kTag, c->kstep, c->kpipe, c->view_kv, c->kstep_batch, c->step_cache.enabled, c->enc_flash, c->fused_glu,
                c->fused_qkv, c->fused_gate_up,
                std::getenv("CRISPASR_METAL_Q8_0_NSG") ? std::getenv("CRISPASR_METAL_Q8_0_NSG") : "default",
                c->backend_blas != nullptr);
    }
    return c;
}

extern "C" void cohere_v2_free(struct cohere_v2_context* c) {
    if (!c)
        return;
    free_cross(c);
    free_batch(c);
    free_workspace(c);
    if (c->fuse_buf)
        ggml_backend_buffer_free(c->fuse_buf);
    if (c->fuse_ctx)
        ggml_free(c->fuse_ctx);
    for (auto& ev : c->kpipe_ev)
        if (ev)
            ggml_backend_event_free(ev);
    if (c->kcarry_buf)
        ggml_backend_buffer_free(c->kcarry_buf);
    if (c->kcarry_ctx)
        ggml_free(c->kcarry_ctx);
    if (c->owned.head_buf)
        ggml_backend_buffer_free(c->owned.head_buf);
    if (c->owned.head_ctx)
        ggml_free(c->owned.head_ctx);
    if (c->owned.buf)
        core_gguf::release_weight_buffer(c->owned.buf);
    if (c->owned.buf_cpu)
        core_gguf::release_weight_buffer(c->owned.buf_cpu);
    if (c->owned.ctx)
        ggml_free(c->owned.ctx);
    // The head owns ggml weights on the borrowed CPU backend.
    c->spec_head.reset();
    if (c->backend_blas)
        ggml_backend_free(c->backend_blas);
    if (c->backend_cpu && c->backend_cpu != c->backend)
        ggml_backend_free(c->backend_cpu);
    if (c->backend)
        ggml_backend_free(c->backend);
    delete c;
}

extern "C" void cohere_v2_set_hotwords(struct cohere_v2_context* c, const char** hotwords, int n_hotwords,
                                       float boost) {
    if (!c)
        return;
    std::vector<std::string> list;
    for (int i = 0; hotwords && i < n_hotwords; i++)
        if (hotwords[i] && *hotwords[i])
            list.push_back(hotwords[i]);
    c->hotword_boost = boost > 0.0f ? boost : 2.0f;
    c->hotword_trie = cohere_v2_hotwords::build(list, c->m.vocab, c->m.spm_tok2id, c->m.merge_rank);
}

extern "C" void cohere_v2_set_beam_size(struct cohere_v2_context* c, int beam_size) {
    c->params.beam_size = beam_size > 1 ? beam_size : 1;
}

extern "C" void cohere_v2_set_chunk_seconds(struct cohere_v2_context* c, int seconds) {
    if (c)
        c->chunk_s = std::max(0, seconds);
}

extern "C" void cohere_v2_set_batch_workers(struct cohere_v2_context* c, int workers) {
    if (c)
        c->batch_workers = std::max(1, workers);
}

extern "C" void cohere_v2_set_frequency_penalty(struct cohere_v2_context* c, float penalty) {
    if (c)
        c->frequency_penalty = penalty > 0.0f ? penalty : 0.0f;
}

extern "C" bool cohere_v2_is_supported_language(struct cohere_v2_context* c, const char* language) {
    if (!language || !*language || !strcmp(language, "auto"))
        return true;
    return std::find(c->m.langs.begin(), c->m.langs.end(), language) != c->m.langs.end();
}

extern "C" int cohere_v2_n_enc_layers(struct cohere_v2_context* c) {
    return c->m.hp.enc_layers;
}
extern "C" int cohere_v2_n_mels(struct cohere_v2_context* c) {
    return c->m.hp.n_mels;
}
extern "C" int cohere_v2_d_enc(struct cohere_v2_context* c) {
    return c->m.hp.enc_d;
}
extern "C" int cohere_v2_d_dec(struct cohere_v2_context* c) {
    return c->m.hp.dec_d;
}
extern "C" int cohere_v2_vocab_size(struct cohere_v2_context* c) {
    return c->m.hp.vocab;
}
extern "C" const char* cohere_v2_token_text(struct cohere_v2_context* c, int id) {
    return (id >= 0 && id < (int)c->m.vocab.size()) ? c->m.vocab[id].c_str() : "";
}

extern "C" const char* cohere_v2_token_bytes(struct cohere_v2_context* c, int id, int* n_bytes) {
    if (!n_bytes)
        return nullptr;
    *n_bytes = 0;
    if (!c || id < 0 || (size_t)id >= c->m.vocab.size() ||
        c->m.vocab[id].size() > (size_t)std::numeric_limits<int>::max())
        return nullptr;
    const auto& token = c->m.vocab[id];
    *n_bytes = (int)token.size();
    return token.data();
}
extern "C" bool cohere_v2_token_is_draft_allowed(struct cohere_v2_context* c, int id) {
    return c && draft_allowed(c->m, id);
}
extern "C" int cohere_v2_eos_id(struct cohere_v2_context* c) {
    return c ? c->m.hp.eos : -1;
}

extern "C" float* cohere_v2_compute_mel(struct cohere_v2_context* c, const float* samples, int n, int* out_T) {
    int T = 0;
    auto mel = compute_mel(c->m, samples, n, T);
    *out_T = T;
    return dup_vec(mel);
}

extern "C" float* cohere_v2_run_encoder(struct cohere_v2_context* c, const float* mel, int T_mel, int* out_T_enc,
                                        int* out_d, float** dumps, int n_dumps) {
    std::vector<float> enc;
    int T_enc = 0;
    if (!run_encoder(c, mel, T_mel, enc, T_enc, dumps, n_dumps))
        return nullptr;
    *out_T_enc = T_enc;
    *out_d = c->m.hp.enc_d;
    return dup_vec(enc);
}

extern "C" float* cohere_v2_bridge(struct cohere_v2_context* c, const float* enc, int T_enc) {
    auto out = run_linear(c, enc, T_enc, c->m.bridge_w, nullptr, "bridge");
    return out.empty() ? nullptr : dup_vec(out);
}

extern "C" float* cohere_v2_ctc_logits(struct cohere_v2_context* c, const float* enc, int T_enc, int* out_V) {
    auto out = run_linear(c, enc, T_enc, c->m.ctc_w, c->m.ctc_b, "ctc");
    if (out.empty())
        return nullptr;
    *out_V = (int)c->m.ctc_w->ne[1];
    return dup_vec(out);
}

extern "C" int cohere_v2_build_prompt(struct cohere_v2_context* c, const char* language, const char* mode, int32_t* out,
                                      int cap) {
    std::vector<int32_t> p;
    if (!build_prompt(c->m, language, mode, p))
        return -1;
    for (int i = 0; i < (int)p.size() && i < cap; i++)
        out[i] = p[i];
    return (int)p.size();
}

extern "C" int32_t* cohere_v2_decode_greedy(struct cohere_v2_context* c, const float* enc, int T_enc,
                                            const int32_t* prompt, int n_prompt, int max_new_tokens, int* out_n,
                                            float** out_logits, int* out_n_steps) {
    std::vector<int32_t> ids;
    std::vector<float> all;
    if (!greedy(c, enc, T_enc, std::vector<int32_t>(prompt, prompt + n_prompt), max_new_tokens, ids, nullptr,
                out_logits ? &all : nullptr))
        return nullptr;
    *out_n = (int)ids.size();
    if (out_logits) {
        *out_logits = dup_vec(all);
        if (out_n_steps)
            *out_n_steps = (int)(all.size() / c->m.hp.vocab);
    }
    return dup_vec(ids);
}

// Qualification only: one exact native encoder/greedy chunk, then the
// existing shadow verifier over its prompt KV. No production dispatch changes.
extern "C" bool cohere_v2_spec_external(struct cohere_v2_context* c, const float* pcm, int n, const char* language,
                                        const char* text, int width, crispasr_spec_external_result* result) try {
    if (!result)
        return false;
    *result = {};
    if (!c || !pcm || n <= 0 || !language || !text || width < 2 || width > 32 ||
        n > c->m.hp.sample_rate * c->m.hp.max_clip_s || c->params.beam_size > 1 || c->frequency_penalty > 0 ||
        !c->hotword_trie.empty())
        return false;
    std::vector<int32_t> prompt;
    if (!build_prompt(c->m, language, "verbatim", prompt))
        return false;
    using namespace core_spec_external;
    auto started = Clock::now();
    ctc_shadow_draft draft;
    draft.widths = {width};
    draft.tag = "spec-external";
    draft.external_result = result;
    auto encode = [&](const std::string& str) {
        const auto& m = c->m;
        auto ids = core_spm_bpe::bpe_merge(cohere_v2_hotwords::metaspace(str), m.spm_tok2id, m.merge_rank);
        if (m.hp.start_token != m.hp.bos && m.hp.start_token != m.hp.eos)
            escape_start_space(ids, m.hp.start_token, m.vocab, m.spm_vocab_types, m.spm_tok2id);
        return ids;
    };
    auto decode = [&](const core_spec_decode::Tokens& ids) {
        std::vector<std::string> pieces;
        for (auto id : ids)
            pieces.emplace_back(c->m.vocab[id]);
        return pieces_to_string(pieces);
    };
    result->usable =
        retokenize(text, 512, encode, [&](int32_t id) { return draft_allowed(c->m, id); }, decode, draft.ids);
    draft.draft_ms = result->tokenize_ms = ms(started, Clock::now());
    started = Clock::now();
    int T = 0, frames = 0, dim = 0;
    std::unique_ptr<float, decltype(&std::free)> mel(cohere_v2_compute_mel(c, pcm, n, &T), std::free);
    if (!mel || T <= 0)
        return false;
    std::unique_ptr<float, decltype(&std::free)> enc(cohere_v2_run_encoder(c, mel.get(), T, &frames, &dim, nullptr, 0),
                                                     std::free);
    result->encoder_ms = ms(started, Clock::now());
    if (!enc || frames <= 0 || dim != cohere_v2_d_enc(c))
        return false;
    std::vector<int32_t> ids;
    return greedy(c, enc.get(), frames, prompt, 512, ids, nullptr, nullptr, nullptr, &draft) && result->exact &&
           result->eos;
} catch (const std::exception&) {
    return false;
}

extern "C" struct cohere_v2_result* cohere_v2_transcribe_ex(struct cohere_v2_context* c, const float* samples, int n,
                                                            const char* language, const char* mode) {
    return cohere_v2_transcribe_with_timestamps(c, samples, n, language, mode, true);
}

extern "C" struct cohere_v2_result* cohere_v2_transcribe_with_timestamps(struct cohere_v2_context* ctx,
                                                                         const float* samples, int n,
                                                                         const char* language, const char* mode,
                                                                         bool word_timestamps) try {
    transcription_workspace workspace{ctx};
    const auto& hp = ctx->m.hp;
    std::vector<int32_t> prompt;
    if (!build_prompt(ctx->m, language, mode, prompt)) {
        fprintf(stderr, "%s: unsupported language '%s' or mode '%s'\n", kTag, language ? language : "",
                mode ? mode : "");
        return nullptr;
    }
    const bool want_words = ctx->params.word_timestamps && word_timestamps;
    const std::string lang = (language && *language) ? language : "auto";
    using clk = std::chrono::steady_clock;
    static const bool bench = std::getenv("CRISPASR_COHERE_V2_BENCH") != nullptr;
    auto ms = [](clk::time_point x, clk::time_point y) {
        return std::chrono::duration<double, std::milli>(y - x).count();
    };
    const int clip_s = ctx->chunk_s > 0 ? std::min(ctx->chunk_s, hp.max_clip_s) : hp.max_clip_s;
    const int overlap = want_words && n > clip_s * hp.sample_rate
                            ? std::min((int)(ctx->overlap_s * hp.sample_rate), clip_s * hp.sample_rate / 4)
                            : 0;
    const auto spans = chunks(samples, n, hp.sample_rate, clip_s, hp.chunk_search_s, overlap);
    // CRISPASR_COHERE_V2_BATCH=N: encode N chunks, then decode them together (greedy, eager attention only).
    // N = 1 runs mel -> encoder -> decode per chunk exactly as before.
    const size_t group =
        (ctx->batch > 1 && ctx->params.beam_size <= 1 && !ctx->flash && spans.size() > 1) ? (size_t)ctx->batch : 1;
    auto ctc_widths = spec_widths(std::getenv("CRISPASR_COHERE_V2_SPEC_CTC"), std::min(hp.max_length, hp.max_ctx));
    const std::string md = (mode && *mode) ? mode : (ctx->m.modes.empty() ? "verbatim" : ctx->m.modes.front());
    if (!ctc_widths.empty() &&
        (ctx->batch != 1 || ctx->params.beam_size > 1 || ctx->frequency_penalty > 0 || !ctx->hotword_trie.empty() ||
         (lang != "en" && lang != "de") || md != "verbatim" || !ctc_draft_compatible(ctx->m))) {
        fprintf(stderr, "%s: spec-ctc skipped: requires batch=1, plain EN/DE verbatim and compatible CTC head\n", kTag);
        ctc_widths.clear();
    }
    auto head_widths = spec_widths(std::getenv("CRISPASR_COHERE_V2_SPEC_HEAD_K"), std::min(hp.max_length, hp.max_ctx));
    if (!head_widths.empty() &&
        (ctx->batch != 1 || ctx->params.beam_size > 1 || ctx->frequency_penalty > 0 || !ctx->hotword_trie.empty() ||
         md != "verbatim" || !ctx->spec_head || !ctx->spec_head->supports(lang) || !ctc_widths.empty())) {
        fprintf(stderr,
                "%s: spec-head skipped: requires a matching local head, batch=1, plain EN/DE verbatim, "
                "and no alignment draft\n",
                kTag);
        head_widths.clear();
    }
    const bool want_head_shadow = !head_widths.empty();
    const bool want_ctc_shadow = !ctc_widths.empty();
    const int decode_width = spec_decode_width(ctx, want_words, lang, md, spans.size());
    const char* oracle = std::getenv("CRISPASR_COHERE_V2_SPEC_ORACLE");
    const bool early_abort = !core_env::explicitly_off("CRISPASR_COHERE_V2_EARLY_ABORT") && !decode_width &&
                             !want_head_shadow && !want_ctc_shadow && !(oracle && *oracle);
    const int n_batches = (int)((spans.size() + group - 1) / group);
    int workers = group > 1 ? std::min(ctx->batch_workers, n_batches) : 1;
    // Step-cache and single-sequence K-step allocate directly, outside allocate_graph.
    if (workers > 1 &&
        (ctx->backend != ctx->backend_cpu || ctx->backend_blas || ctx->step_cache.enabled || ctx->kstep > 1)) {
        fprintf(stderr, "%s: parallel batches require CPU without BLAS, STEP_CACHE or KSTEP; using one worker\n", kTag);
        workers = 1;
    }
    const int threads = ctx->params.n_threads > 0 ? ctx->params.n_threads : 4;
    std::vector<batch_worker> extra;
    for (int i = 1; i < workers; ++i) {
        extra.push_back(make_batch_worker(ctx, threads));
        if (!extra.back()) {
            fprintf(stderr, "%s: failed to initialize batch worker; using one worker\n", kTag);
            extra.clear();
            workers = 1;
            break;
        }
    }
    const int mel_threads = workers > 1 ? threads : 0;
    auto run_batch = [&](cohere_v2_context* c, size_t g0, std::vector<decoded_piece>& result) {
        auto encode = [&](chunk_state& st, bool retry = false) {
            const auto t0 = clk::now();
            st.mel = compute_mel(c->m, samples + st.a, st.b - st.a, st.T, mel_threads);
            const auto t1 = clk::now();
            bool ok = st.T > 0 && run_encoder(c, st.mel.data(), st.T, st.enc, st.T_enc, nullptr, 0,
                                              (want_words || want_ctc_shadow) ? &st.h_ctc : nullptr,
                                              want_words ? &st.h_wb : nullptr);
            const bool shadow_encoded = ok && want_ctc_shadow;
            if (!ok && st.T > 0 && want_ctc_shadow && !want_words) {
                // Optional extra CTC output must not turn a normal decode failure-free
                // path into a failure just because the instrumentation is unsupported.
                fprintf(stderr, "%s: spec-ctc skipped: encoder with extra head failed; retrying without it\n", kTag);
                ok = run_encoder(c, st.mel.data(), st.T, st.enc, st.T_enc, nullptr, 0);
            }
            st.mel_ms = ms(t0, t1);
            st.enc_ms = ms(t1, clk::now()); // includes optional head compute & readback
            if (shadow_encoded) {
                const auto t_draft = clk::now();
                try {
                    st.ctc_ready = make_ctc_draft(c->m, st.h_ctc, st.T_enc, st.ctc_draft);
                    st.ctc_draft.widths = ctc_widths;
                    st.ctc_draft.timestamps = want_words;
                } catch (const std::exception&) {
                    st.ctc_ready = false;
                }
                st.ctc_draft.draft_ms = ms(t_draft, clk::now());
                if (!st.ctc_ready)
                    fprintf(stderr, "%s: spec-ctc skipped: unusable collapsed or retokenized draft\n", kTag);
            }
            if (ok && (want_head_shadow || (decode_width && !retry))) {
                // The original head reads the already materialized final RMSNorm
                // encoder output, before the decoder projection; no extra teacher
                // encoder pass, no change to alignment head/timestamp behavior.
                const auto t_draft = clk::now();
                std::string err;
                try {
                    st.ctc_ready = c->spec_head->infer(st.enc.data(), st.T_enc, st.ctc_draft.ids, err) &&
                                   std::all_of(st.ctc_draft.ids.begin(), st.ctc_draft.ids.end(),
                                               [&](int32_t id) { return draft_allowed(c->m, id); });
                    st.ctc_draft.widths = head_widths;
                    st.ctc_draft.timestamps = want_words;
                    st.ctc_draft.tag = "spec-head";
                } catch (const std::exception&) {
                    st.ctc_ready = false;
                }
                st.ctc_draft.draft_ms = ms(t_draft, clk::now());
                if (!st.ctc_ready) {
                    st.ctc_draft.ids.clear();
                    fprintf(stderr, "%s: spec-head skipped: inference or token validation failed\n", kTag);
                }
            }
            if (!want_words)
                std::vector<float>().swap(st.h_ctc); // no alignment consumer
            return ok;
        };
        auto decode_part = [&](chunk_state& st) {
            if (!encode(st, true))
                return false;
            double replay_ms = 0;
            const auto t0 = clk::now();
            // Below the split limit keep a complete original in case the retry also loops.
            const bool can_split = st.b - st.a >= 2 * hp.sample_rate;
            if (!greedy(c, st.enc.data(), st.T_enc, prompt, c->params.max_new_tokens, st.ids, &st.lp, nullptr,
                        &replay_ms, st.ctc_ready ? &st.ctc_draft : nullptr,
                        early_abort && can_split ? &st.repetition_step : nullptr))
                return false;
            retry_repetitive_decode(c, st.enc.data(), st.T_enc, prompt, st.ids, st.lp,
                                    early_abort ? &st.repetition_step : nullptr);
            st.dec_ms = ms(t0, clk::now()) - replay_ms;
            return true;
        };
        const size_t g1 = std::min(spans.size(), g0 + group);
        std::vector<chunk_state> cs(g1 - g0);
        for (size_t k = 0; k < cs.size(); k++) {
            auto& st = cs[k];
            st.a = spans[g0 + k].first;
            st.b = spans[g0 + k].second;
            if (!encode(st))
                return false;
            if (group == 1) {
                double replay_ms = 0;
                const auto t_dec = clk::now();
                const char* fallback = nullptr;
                if (decode_width) {
                    if (!st.ctc_ready || st.ctc_draft.ids.empty()) {
                        fallback = st.ctc_ready ? "empty" : "invalid";
                    } else if (!decode_spec_head(c, st, prompt, decode_width)) {
                        free_workspace(c);
                        fallback = "verify";
                    }
                }
                if ((!decode_width || fallback) &&
                    !greedy(c, st.enc.data(), st.T_enc, prompt, c->params.max_new_tokens, st.ids, &st.lp, nullptr,
                            &replay_ms, st.ctc_ready && !decode_width ? &st.ctc_draft : nullptr,
                            early_abort ? &st.repetition_step : nullptr))
                    return false;
                st.dec_ms = ms(t_dec, clk::now()) - replay_ms + (decode_width ? st.ctc_draft.draft_ms : 0);
                if (fallback) {
                    // Counts describe the completed ordinary greedy loop only.
                    // Failed verification work is charged to elapsed decode time.
                    int limit = std::min(hp.max_length, hp.max_ctx) - (int)prompt.size();
                    if (c->params.max_new_tokens > 0)
                        limit = std::min(limit, c->params.max_new_tokens);
                    const bool eos = (int)st.ids.size() < limit;
                    fprintf(stderr,
                            "%s: spec-decode fallback K=%d reason=%s tokens=%zu forwards=%zu accepted=0 proposed=0 "
                            "corrections=0 eos=%d draft_tokens=%zu draft_ms=%.3f\n",
                            kTag, decode_width, fallback, st.ids.size(), st.ids.size() - (!eos && !st.ids.empty()),
                            (int)eos, st.ctc_draft.ids.size(), st.ctc_draft.draft_ms);
                }
            }
        }
        // Keep the original batch layout available for a full replay even after earlier
        // chunks have been moved to the output or replaced by their parts.
        std::vector<std::vector<float>> batch_enc;
        std::vector<const float*> encs;
        std::vector<int> tes;
        std::vector<std::vector<int32_t>> outs;
        std::vector<std::vector<float>> lps;
        if (group > 1) {
            batch_enc.reserve(cs.size());
            for (auto& st : cs) {
                batch_enc.push_back(std::move(st.enc));
                encs.push_back(batch_enc.back().data());
                tes.push_back(st.T_enc);
            }
            double replay_ms = 0;
            const auto t_dec = clk::now();
            if (cs.size() == 1) { // a lone last chunk: the single-sequence path
                if (!greedy(c, encs[0], tes[0], prompt, c->params.max_new_tokens, cs[0].ids, &cs[0].lp, nullptr,
                            &replay_ms, nullptr, early_abort ? &cs[0].repetition_step : nullptr))
                    return false;
            } else {
                std::vector<int> steps;
                if (!greedy_batch(c, encs, tes, prompt, c->params.max_new_tokens, outs, lps,
                                  early_abort ? &steps : nullptr))
                    return false;
                for (size_t k = 0; k < cs.size(); k++) {
                    cs[k].ids = std::move(outs[k]);
                    cs[k].lp = std::move(lps[k]);
                    if (early_abort)
                        cs[k].repetition_step = steps[k];
                }
            }
            const double dt =
                (ms(t_dec, clk::now()) - replay_ms) / (double)cs.size(); // shared: split evenly for the report
            for (auto& st : cs)
                st.dec_ms = dt;
        }
        bool replayed = false;
        std::vector<chunk_state> done;
        for (size_t k = 0; k < cs.size(); k++) {
            auto& st = cs[k];
            // Retry only pathological chunks: first with beam 5 on the encoder
            // output we already have (this also covers batched greedy output),
            // then in parts. Never truncate repetitions and call that recovery.
            if (!st.repetition_step && !excessive_repetition(st.ids)) {
                done.push_back(std::move(st));
                continue;
            }
            const double t0 = st.a / (double)hp.sample_rate, t1 = st.b / (double)hp.sample_rate;
            const auto retry_start = clk::now();
            const float* enc = group > 1 ? encs[k] : st.enc.data();
            if (bench && st.repetition_step)
                fprintf(stderr, "%s: bench %.2f-%.2f s beam %d stopped at step %d (repetition)\n", kTag, t0, t1,
                        c->params.beam_size, st.repetition_step);
            const bool recovered = retry_repetitive_decode(c, enc, st.T_enc, prompt, st.ids, st.lp,
                                                           early_abort ? &st.repetition_step : nullptr);
            st.dec_ms += ms(retry_start, clk::now());
            std::vector<chunk_state> parts;
            if (recovered || !decode_in_parts(samples, st.a, st.b, hp.sample_rate, hp.hop, decode_part, parts)) {
                parts.clear();
                if (st.repetition_step) {
                    // Splitting failed. Rebuild the original without early stopping, at most once per batch.
                    const auto start = clk::now();
                    if (cs.size() == 1) {
                        st.ids.clear();
                        st.lp.clear();
                        if (!greedy(c, enc, st.T_enc, prompt, c->params.max_new_tokens, st.ids, &st.lp, nullptr))
                            return false;
                    } else {
                        if (!replayed && !greedy_batch(c, encs, tes, prompt, c->params.max_new_tokens, outs, lps))
                            return false;
                        replayed = true;
                        st.ids = std::move(outs[k]);
                        st.lp = std::move(lps[k]);
                    }
                    st.repetition_step = 0;
                    st.dec_ms += ms(start, clk::now());
                    if (bench)
                        fprintf(stderr, "%s: bench %.2f-%.2f s using full replay after failed split\n", kTag, t0, t1);
                }
                st.looping = !recovered;
                parts.push_back(std::move(st));
            }
            if (c->params.verbosity > 0) {
                if (recovered)
                    fprintf(stderr, "%s: repetitive decode at %.2f-%.2f s; replaced by one beam-5 retry\n", kTag, t0,
                            t1);
                else if (parts.size() > 1)
                    fprintf(stderr, "%s: repetitive decode at %.2f-%.2f s; decoded again in %zu parts\n", kTag, t0, t1,
                            parts.size());
            }
            for (auto& p : parts) {
                if (p.looping) // the text is wrong here: say so at every verbosity
                    fprintf(stderr, "%s: warning: repetitive decode at %.2f-%.2f s not recovered; review this part\n",
                            kTag, p.a / (double)hp.sample_rate, p.b / (double)hp.sample_rate);
                done.push_back(std::move(p));
            }
        }
        for (auto& st : done) {
            const auto t_ts = clk::now();
            result.emplace_back();
            auto& piece = result.back();
            piece.a = st.a;
            piece.b = st.b;
            piece.frames = st.T;
            piece.text = detok(c->m, st.ids);
            const auto& t = piece.text;
            if (c->params.verbosity > 1)
                fprintf(stderr, "%s: chunk %.2f-%.2f s, %d frames, %zu tokens: %s\n", kTag,
                        st.a / (double)hp.sample_rate, st.b / (double)hp.sample_rate, st.T_enc, st.ids.size(),
                        t.c_str());
            if (want_words && !t.empty())
                align_words(c, t, lang, st.mel.data(), st.T, st.h_ctc, st.h_wb, st.T_enc,
                            c->params.timestamp_mode != COHERE_V2_TIMESTAMPS_CTC, piece.words, piece.align_error,
                            overlap > 0 ? &piece.deferred : nullptr);
            if (bench) {
                fprintf(stderr,
                        "%s: bench %.2f s audio: mel %.0f ms, encoder %.0f ms, decode %.0f ms (%zu tokens, %.1f "
                        "ms/token), timestamps %.0f ms\n",
                        kTag, (st.b - st.a) / (double)hp.sample_rate, st.mel_ms, st.enc_ms, st.dec_ms, st.ids.size(),
                        st.ids.empty() ? 0.0 : st.dec_ms / (double)(st.ids.size() + 1), ms(t_ts, clk::now()));
                auto& sp = c->step_prof;
                if (sp.steps > 0)
                    fprintf(stderr,
                            "%s: bench decoder steps %d (uncached path): build %.2f, sched alloc %.2f, set inputs "
                            "%.2f, compute %.2f, logits read %.2f ms/step\n",
                            kTag, sp.steps, sp.build / sp.steps, sp.alloc / sp.steps, sp.set / sp.steps,
                            sp.run / sp.steps, sp.get / sp.steps);
                sp = {};
                if (c->kstep_runs > 0)
                    fprintf(stderr, "%s: bench kstep K=%d: %d blocks, %d steps from blocks\n", kTag, c->kstep,
                            c->kstep_runs, c->kstep_used);
                c->kstep_runs = c->kstep_used = 0;
            }
            piece.ids = std::move(st.ids);
            piece.lp = std::move(st.lp);
        }
        return true;
    };

    std::vector<std::vector<decoded_piece>> batches(n_batches);
    std::atomic<bool> failed{false};
    core_parallel::for_each_task(n_batches, workers, [&](int i, int slot) {
        auto* worker = slot ? extra[slot - 1].get() : ctx;
        try {
            if (!failed.load() && !run_batch(worker, i * group, batches[i]))
                failed.store(true);
        } catch (const std::exception& e) {
            failed.store(true);
            fprintf(stderr, "%s: batch failed: %s\n", kTag, e.what());
            free_workspace(worker);
        }
    });
    if (failed.load())
        return nullptr;
    if (overlap > 0) {
        if (stitch_overlaps(ctx->m, batches, ctx->debug))
            return assemble_result(hp, batches, lang, want_words, true);
        fprintf(stderr, "%s: overlap alignment failed; retrying with non-overlapping chunks\n", kTag);
        // The speculative merge is discarded in full. Keep the existing path
        // available when reliable word times or compatible token cuts are absent.
        batches.clear();
        extra.clear();
        struct restore_overlap {
            float& value;
            float saved;
            ~restore_overlap() { value = saved; }
        } restore{ctx->overlap_s, ctx->overlap_s};
        ctx->overlap_s = 0;
        return cohere_v2_transcribe_with_timestamps(ctx, samples, n, language, mode, word_timestamps);
    }
    if (ctx->boundary_fix)
        repair_boundary_casing(ctx, samples, n, prompt, batches);
    return assemble_result(hp, batches, lang, want_words);
} catch (const std::exception& e) {
    fprintf(stderr, "%s: transcription failed: %s\n", kTag, e.what());
    return nullptr;
}

extern "C" void cohere_v2_result_free(struct cohere_v2_result* r) {
    if (!r)
        return;
    free(r->text);
    free(r->tokens);
    free(r->token_logprobs);
    for (int i = 0; i < r->n_words; i++)
        free(r->words[i].text);
    free(r->words);
    free(r->align_error);
    free(r);
}

extern "C" char* cohere_v2_transcribe(struct cohere_v2_context* c, const float* samples, int n, const char* language) {
    cohere_v2_result* r = cohere_v2_transcribe_ex(c, samples, n, language, nullptr);
    if (!r)
        return nullptr;
    char* t = strdup(r->text);
    cohere_v2_result_free(r);
    return t;
}
