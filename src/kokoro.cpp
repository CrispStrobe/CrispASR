// kokoro.cpp — runtime for hexgrad/Kokoro-82M and yl4579/StyleTTS2-
// LJSpeech (same architecture). The full forward pass at synthesis
// time:
//
//   phonemes (IPA, from espeak-ng or --tts-phonemes) → token IDs
//     ↓
//   text_enc (Embedding → 3× Conv1d k=5 + LN + GELU → bidir LSTM)
//                                                        → t_enc [L, 512]
//   bert (custom ALBERT-base, 12 parameter-shared layers) → bert_dur [L, 512]
//                                                        ↓
//   ref_s = voice_pack[L-1, 0, :]   split [pred 0:128 | dec 128:256]
//                                                        ↓
//   ProsodyPredictor (dur_enc 3× alternating LSTM/AdaLN, post-encoder
//   LSTM, dur_proj, shared LSTM, F0/N AdainResBlk1d stacks) →
//   durations + F0 + N
//                                                        ↓
//   align(t_enc, durations) → en [T_frames, 512]
//                                                        ↓
//   iSTFTNet decoder (encode + 4× decode AdainResBlk1d + asr_res +
//   F0_conv + N_conv → Generator with HnNSF source + 2× upsample +
//   noise injection + 6 resblocks averaged + conv_post → 22 channels)
//                                                        ↓
//   iSTFT on CPU (n_fft=20, hop=5, Hann) → 24 kHz audio
//
// This file is the M1 skeleton: GGUF two-pass load, hparams + vocab,
// voice-pack secondary loader, scheduler setup, and stub C ABI for the
// synth + stage extractors. Subsequent milestones fill in the forward
// pass.

#include "kokoro.h"
#include "phonemizer.h"

#include "core/activation.h"
#include "core/align.h"
#include "core/attention.h"
#include "core/conv.h"
#include "core/cpu_adain.h"
#include "core/cpu_conv1d_op.h"
#include "core/cpu_snake.h"
#include "core/dac_decoder.h" // core_dac::fastconv_cache (FASTCONV kernel bake)
#include "core/gguf_loader.h"
#include "core/cpu_lstm.h"
#include "core/lstm.h"
#include "core/phoneme_split.h"
#include "core/parallel_for.h"
#include "core/sched_prof.h"
#include "core/gpu_backend_pref.h" // crispasr_init_gpu_backend (#214)
#include "core/crispasr_env.h"
#include "core/phoneme_dialect.h" // #316: one G2P, several phoneme conventions
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include "core/ggml_cpu_backend.h"

#ifdef CRISPASR_HAVE_ESPEAK_NG
#include <espeak-ng/speak_lib.h>
#elif defined(CRISPASR_ESPEAK_DLOPEN)
#include "espeak_dlopen.h"
#endif

namespace {

bool env_bool(const char* k) {
    const char* v = crispasr_env::get(k);
    return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0;
}

// ===========================================================================
// Bench instrumentation — `KOKORO_BENCH=1` for per-stage timings.
// ===========================================================================

bool kokoro_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_KOKORO_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct kokoro_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit kokoro_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~kokoro_bench_stage() {
        if (!kokoro_bench_enabled())
            return;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::fprintf(stderr, "  kokoro_bench: %-22s %.2f ms\n", name, ms);
    }
};

// Hyperparameters read from `kokoro.*` and `kokoro.plbert.*` GGUF KV.
struct kokoro_hp {
    // Top-level
    uint32_t hidden_dim = 512;
    uint32_t style_dim = 128;
    uint32_t max_dur = 50;
    uint32_t n_token = 178;
    uint32_t n_mels = 80; // unused by the synthesis path; kept for completeness
    uint32_t n_layer = 3; // duration-encoder depth
    uint32_t text_enc_k = 5;
    uint32_t sample_rate = 24000;
    uint32_t vocab_size = 178;

    // PL-BERT (custom 12-layer parameter-shared ALBERT)
    uint32_t plbert_embd_size = 128;
    uint32_t plbert_hidden = 768;
    uint32_t plbert_n_layers = 12;
    uint32_t plbert_n_heads = 12;
    uint32_t plbert_ff = 2048;
    uint32_t plbert_max_pos = 512;
    uint32_t plbert_vocab_size = 178;

    // iSTFTNet
    uint32_t istft_init_ch = 512;
    uint32_t istft_n_fft = 20;
    uint32_t istft_hop = 5;
    uint32_t istft_n_dilations = 3;                    // entries per resblock
    std::vector<uint32_t> istft_upsample_rates;        // [10, 6]
    std::vector<uint32_t> istft_upsample_kernel_sizes; // [20, 12]
    std::vector<uint32_t> istft_resblock_kernel_sizes; // [3, 7, 11]
    std::vector<uint32_t> istft_resblock_dilations;    // flat, length 3*n_dilations
};

struct kokoro_vocab {
    std::vector<std::string> id_to_token;                 // size = vocab_size
    std::unordered_map<std::string, int32_t> token_to_id; // lookup for tokenizer
    int32_t pad_id = 0;                                   // index of "$" (Kokoro/StyleTTS2 pad)
};

struct kokoro_voice_pack {
    std::string name;
    uint32_t max_phonemes = 0;
    uint32_t style_dim = 0;
    ggml_tensor* pack = nullptr; // (max_phon, 1, 256) F32 — owned by vp_ctx_w/vp_buf_w
    ggml_context* vp_ctx_w = nullptr;
    ggml_backend_buffer_t vp_buf_w = nullptr;
    std::map<std::string, ggml_tensor*> tensors;
};

// Bounded LRU for (lang \0 text) → IPA phonemes. The phonemizer (popen or
// libespeak-ng) is the wall-clock floor for short inputs, so caching pays
// for the diff harness, benchmarks, and any UI where the same text is
// resynthesized after voice changes.
struct kokoro_phoneme_cache {
    static constexpr size_t kMax = 1024;
    using value_t = std::pair<std::string, std::string>; // key, phonemes
    std::list<value_t> lru;
    std::unordered_map<std::string, std::list<value_t>::iterator> idx;
    std::mutex mu;

    bool lookup(const std::string& key, std::string& out) {
        std::lock_guard<std::mutex> g(mu);
        auto it = idx.find(key);
        if (it == idx.end())
            return false;
        lru.splice(lru.begin(), lru, it->second);
        out = it->second->second;
        return true;
    }

    void insert(const std::string& key, const std::string& val) {
        std::lock_guard<std::mutex> g(mu);
        auto it = idx.find(key);
        if (it != idx.end()) {
            it->second->second = val;
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        lru.emplace_front(key, val);
        idx[key] = lru.begin();
        if (lru.size() > kMax) {
            idx.erase(lru.back().first);
            lru.pop_back();
        }
    }

    void clear() {
        std::lock_guard<std::mutex> g(mu);
        lru.clear();
        idx.clear();
    }
};

} // namespace

struct kokoro_context {
    kokoro_context_params params{};
    int n_threads = 4;
    std::string espeak_lang = "en-us";

    kokoro_hp hp;
    kokoro_vocab vocab;

    // Backends. `backend` is the user's choice (Metal/CUDA/CPU); `backend_cpu`
    // is always present. `gen_backend` is forced to CPU when
    // gen_force_metal=false (the default — see header) to avoid a known
    // Metal hang on stride-10 ConvTranspose1d in iSTFTNet's `gen.ups.0`.
    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_backend_t gen_backend = nullptr; // either backend or backend_cpu

    // Schedulers. `sched` runs everything except the iSTFTNet generator;
    // `gen_sched` runs the generator alone (typically CPU-only for the
    // Metal-hang workaround); `bert_sched` is the same as `sched` (BERT
    // is light enough not to need its own scheduler — kept as a named
    // alias so the BERT graph code can stay decoupled).
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_sched_t gen_sched = nullptr;

    // Primary weights (talker GGUF). Tensors stay resident here for the
    // life of the context.
    ggml_context* ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    std::map<std::string, ggml_tensor*> tensors;

    // Pre-permuted ConvTranspose1d weights for decomposed mul_mat + col2im_1d.
    ggml_tensor* ups_w_perm[2] = {nullptr, nullptr}; // gen.ups.{0,1}
    ggml_context* ctx_perm = nullptr;
    ggml_backend_buffer_t buf_perm = nullptr;
    std::vector<uint8_t> compute_meta;
    int graph_room = 0; // nodes `sched` and `compute_meta` are made for, see kokoro_make_room

    // Outputs of the stages one synthesis asks for more than once, see kokoro_keep_outputs.
    bool keep_outputs = false;
    std::map<std::string, std::vector<float>> kept;

    // FASTCONV: baked F32 copies of the F16 conv kernels (cast-kill). Owns its own
    // ctx+buffer; freed in kokoro_free before the backend.
    core_dac::fastconv_cache fc;

    // On a CPU: tiled convolutions, and AdaIN and Snake as single operations.
    core_cpu_conv1d::PackedConvs convs;

    // Voice pack (secondary GGUF).
    kokoro_voice_pack vp;
    bool vp_loaded = false;

    // Phoneme cache (lang \0 text → IPA). Lives for the life of the context.
    kokoro_phoneme_cache phon_cache;
    bool kitten = false; // KittenTTS: Kokoro's architecture, but espeak's phoneme spelling
};

namespace {

ggml_tensor* try_get(const kokoro_context* c, const char* name) {
    auto it = c->tensors.find(name);
    return it == c->tensors.end() ? nullptr : it->second;
}

ggml_tensor* require(const kokoro_context* c, const char* name) {
    auto* t = try_get(c, name);
    if (!t) {
        fprintf(stderr, "kokoro: required tensor missing: %s\n", name);
    }
    return t;
}

// Read a uint32 array from GGUF metadata into a std::vector. Empty result if
// the key is absent or the array element type is unexpected.
std::vector<uint32_t> kv_u32_array(gguf_context* g, const char* key) {
    std::vector<uint32_t> out;
    const int k = gguf_find_key(g, key);
    if (k < 0)
        return out;
    if (gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY)
        return out;
    const gguf_type elem = gguf_get_arr_type(g, k);
    const int n = gguf_get_arr_n(g, k);
    out.reserve((size_t)n);
    if (elem == GGUF_TYPE_UINT32 || elem == GGUF_TYPE_INT32) {
        const auto* d = (const uint32_t*)gguf_get_arr_data(g, k);
        out.assign(d, d + n);
    } else if (elem == GGUF_TYPE_UINT64 || elem == GGUF_TYPE_INT64) {
        const auto* d = (const uint64_t*)gguf_get_arr_data(g, k);
        for (int i = 0; i < n; i++)
            out.push_back((uint32_t)d[i]);
    }
    return out;
}

// Sanity-check the loaded weights. Soft-validates a representative
// subset rather than enumerating every tensor (the full list is 459
// names; load_weights already provides the full map).
bool sanity_check_weights(const kokoro_context* c) {
    const char* must_have[] = {
        "bert.embd.tok.weight",
        "bert.embd_proj.weight",
        "bert.attn_q.weight",
        "bert.attn_q.bias",
        "bert.ffn_up.weight",
        "bert_proj.weight",
        "bert_proj.bias",
        "text_enc.embd.weight",
        "text_enc.cnn.0.conv.weight",
        "text_enc.lstm.weight_ih_l0",
        "text_enc.lstm.weight_ih_l0_reverse",
        "pred.F0_proj.weight",
        "pred.N_proj.weight",
        "dec.gen.conv_post.weight",
    };
    bool ok = true;
    for (const char* name : must_have) {
        if (c->tensors.find(name) == c->tensors.end()) {
            fprintf(stderr, "kokoro: required tensor missing: %s\n", name);
            ok = false;
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------
// M3 — BERT (PL-BERT, parameter-shared 12-layer ALBERT)
//
// Architecture (from kokoro/custom_albert.py + the AlbertConfig defaults
// inherited by PL-BERT):
//   * Embeddings: tok(178→128) + pos(512→128) + tt(2→128, idx 0)  → LN
//   * embd_proj: Linear 128 → 768
//   * 12× shared layers (post-norm):
//       y = LN(x + self_attn(x), attn_ln, eps=1e-12)
//       y = LN(y + GELU_new(ffn_up(y))→ffn_down, ffn_ln, eps=1e-12)
//   * (pooler exists in the GGUF but is unused by the synthesis path —
//     Kokoro reads `last_hidden_state`, not `pooler_output`.)
//   * bert_proj: Linear 768 → 512, applied per-token.
//
// The "bert_pooler_out" stage name in kokoro.h is legacy from the plan;
// the value at this stage is the per-token last_hidden_state of shape
// (768, L), not a pooled vector. Kept for ABI stability.
// ---------------------------------------------------------------------------

static const float kBertLayerNormEps = 1e-12f;

// Nodes of a graph with `n_lstm` bidirectional LSTMs over `steps` steps. The rest of any
// such graph stays below 2048.
static int kokoro_lstm_graph_size(const kokoro_context* c, int n_lstm, int steps) {
    return 2048 + (c->convs.on_cpu ? 0 : n_lstm * core_lstm::bidir_max_nodes(steps));
}

// A bidirectional LSTM of H values per direction: one node for its steps on a CPU, else unrolled.
static ggml_tensor* kokoro_lstm(kokoro_context* c, ggml_context* g, ggml_cgraph* gf, ggml_tensor* x,
                                ggml_tensor* W_ih_f, ggml_tensor* W_hh_f, ggml_tensor* b_ih_f, ggml_tensor* b_hh_f,
                                ggml_tensor* W_ih_r, ggml_tensor* W_hh_r, ggml_tensor* b_ih_r, ggml_tensor* b_hh_r,
                                int H) {
    if (c->convs.on_cpu)
        return core_cpu_lstm::lstm_bidir(g, x, W_ih_f, W_hh_f, b_ih_f, b_hh_f, W_ih_r, W_hh_r, b_ih_r, b_hh_r);
    return core_lstm::lstm_bidir(g, gf, x, W_ih_f, W_hh_f, b_ih_f, b_hh_f, W_ih_r, W_hh_r, b_ih_r, b_hh_r, H);
}

// Make `sched` and `compute_meta` large enough for a graph of `size` nodes and as many
// leafs. They start small and grow with the longest text: in the browser the memory of a
// scheduler counts whether it is used or not. False if there is no memory left.
static bool kokoro_make_room(kokoro_context* c, int size) {
    if (size <= c->graph_room)
        return true;
    int room = 4096;
    while (room < size)
        room *= 2;
    if (c->sched)
        ggml_backend_sched_free(c->sched);
    c->graph_room = 0;
    ggml_backend_t backends[2] = {c->backend, c->backend_cpu};
    const int n_be = c->backend_cpu && c->backend_cpu != c->backend ? 2 : 1;
    c->sched = ggml_backend_sched_new(backends, nullptr, n_be, /*graph_size=*/2 * (size_t)room, /*parallel=*/false,
                                      /*op_offload=*/false);
    if (!c->sched) {
        fprintf(stderr, "kokoro: failed to allocate a scheduler for %d nodes\n", room);
        return false;
    }
    c->compute_meta.resize(ggml_tensor_overhead() * 2 * (size_t)room + ggml_graph_overhead_custom(room, false));
    c->graph_room = room;
    return true;
}

// Generator scheduler — multi-backend (CPU + Metal/GPU when present), because the generator
// weights live on `c->backend` and the sched needs cross-backend access. The Metal-hang
// workaround is enforced at graph build time: every conv_transpose_1d output is pinned to CPU
// via ggml_backend_sched_set_tensor_backend. Two env vars skip the pin and let the sched pick
// freely:
//   KOKORO_GEN_FORCE_METAL=1 — debug-only, used to reproduce the stride-10 ConvTranspose1d
//                              M1 hang.
//   KOKORO_GEN_GPU=1         — clean GPU path on CUDA / Vulkan, where the M1 hang does not
//                              apply.
static bool kokoro_new_gen_sched(kokoro_context* c) {
    if (c->gen_sched)
        ggml_backend_sched_free(c->gen_sched);
    ggml_backend_t backends[2] = {c->backend, c->backend_cpu};
    const int n_be = c->backend_cpu && c->backend_cpu != c->backend ? 2 : 1;
    c->gen_sched = ggml_backend_sched_new(backends, nullptr, n_be, /*graph_size=*/2 * 8192, false, false);
    return c->gen_sched != nullptr;
}

// Build the BERT graph for L tokens. The graph has two int32 inputs
// ("ids" and "positions", both length L) and exposes two outputs by
// name: "bert_pooler_out" (768, L) and "bert_proj_out" (512, L).
static ggml_cgraph* kokoro_build_graph_bert(kokoro_context* c, int L) {
    const auto& hp = c->hp;
    const int D_emb = (int)hp.plbert_embd_size; // 128
    const int D = (int)hp.plbert_hidden;        // 768
    const int n_h = (int)hp.plbert_n_heads;     // 12
    const int n_lay = (int)hp.plbert_n_layers;  // 12 shared
    const int hd = D / n_h;                     // 64
    const float attn_scale = 1.0f / std::sqrt((float)hd);

    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* ctx0 = ggml_init(ip);
    // ~30 ops per layer × 12 + embd/proj/pooler = a few hundred. 1024 is plenty.
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 1024, false);

    ggml_tensor* ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, L);
    ggml_set_name(ids, "ids");
    ggml_set_input(ids);

    ggml_tensor* positions = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, L);
    ggml_set_name(positions, "positions");
    ggml_set_input(positions);

    // ---- Embeddings ----
    ggml_tensor* tok_w = require(c, "bert.embd.tok.weight");
    ggml_tensor* pos_w = require(c, "bert.embd.pos.weight");
    ggml_tensor* tt_w = require(c, "bert.embd.tt.weight");
    ggml_tensor* eln_w = require(c, "bert.embd.ln.weight");
    ggml_tensor* eln_b = require(c, "bert.embd.ln.bias");
    ggml_tensor* ep_w = require(c, "bert.embd_proj.weight");
    ggml_tensor* ep_b = require(c, "bert.embd_proj.bias");

    ggml_tensor* tok_emb = ggml_get_rows(ctx0, tok_w, ids);       // (D_emb, L) F32
    ggml_tensor* pos_emb = ggml_get_rows(ctx0, pos_w, positions); // (D_emb, L) F32
    // token_type_ids defaults to zero — slice tt_w[:, 0:1] and broadcast on L.
    ggml_tensor* tt_view = ggml_view_2d(ctx0, tt_w, D_emb, 1, tt_w->nb[1], 0); // (D_emb, 1) F16
    ggml_tensor* tt_emb = ggml_cast(ctx0, tt_view, GGML_TYPE_F32);             // (D_emb, 1) F32

    ggml_tensor* x = ggml_add(ctx0, tok_emb, pos_emb);
    x = ggml_add(ctx0, x, tt_emb);

    // Embedding LayerNorm (eps=1e-12).
    x = ggml_norm(ctx0, x, kBertLayerNormEps);
    x = ggml_mul(ctx0, x, eln_w);
    x = ggml_add(ctx0, x, eln_b);

    // embd_proj: Linear D_emb → D
    x = ggml_mul_mat(ctx0, ep_w, x);
    x = ggml_add(ctx0, x, ep_b); // (D, L)

    // ---- 12 shared ALBERT layers ----
    ggml_tensor* q_w = require(c, "bert.attn_q.weight");
    ggml_tensor* q_b = require(c, "bert.attn_q.bias");
    ggml_tensor* k_w = require(c, "bert.attn_k.weight");
    ggml_tensor* k_b = require(c, "bert.attn_k.bias");
    ggml_tensor* v_w = require(c, "bert.attn_v.weight");
    ggml_tensor* v_b = require(c, "bert.attn_v.bias");
    ggml_tensor* o_w = require(c, "bert.attn_o.weight");
    ggml_tensor* o_b = require(c, "bert.attn_o.bias");
    ggml_tensor* aln_w = require(c, "bert.attn_ln.weight");
    ggml_tensor* aln_b = require(c, "bert.attn_ln.bias");
    ggml_tensor* fu_w = require(c, "bert.ffn_up.weight");
    ggml_tensor* fu_b = require(c, "bert.ffn_up.bias");
    ggml_tensor* fd_w = require(c, "bert.ffn_down.weight");
    ggml_tensor* fd_b = require(c, "bert.ffn_down.bias");
    ggml_tensor* fln_w = require(c, "bert.ffn_ln.weight");
    ggml_tensor* fln_b = require(c, "bert.ffn_ln.bias");

    core_attn::EncoderSelfAttnParams eap{};
    eap.n_heads = n_h;
    eap.n_kv_heads = n_h; // MHA
    eap.head_dim = hd;
    eap.n_kv_grp = 1;
    eap.attn_scale = attn_scale;
    eap.n_ctx_orig = 0;
    eap.rope_theta = 0.0f;
    eap.permute_cont = true;

    for (int il = 0; il < n_lay; il++) {
        // Self-attention with biased Q/K/V/O, no RoPE, no mask.
        ggml_tensor* attn_out = core_attn::encoder_self_attn(ctx0, x, q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b,
                                                             /*positions*/ nullptr, /*mask*/ nullptr, eap);
        x = ggml_add(ctx0, x, attn_out);
        x = ggml_norm(ctx0, x, kBertLayerNormEps);
        x = ggml_mul(ctx0, x, aln_w);
        x = ggml_add(ctx0, x, aln_b);

        // FFN: up → GELU(tanh approx, "gelu_new") → down (with biases).
        ggml_tensor* ffn = ggml_mul_mat(ctx0, fu_w, x);
        ffn = ggml_add(ctx0, ffn, fu_b);
        ffn = ggml_gelu(ctx0, ffn); // tanh-approx == ALBERT "gelu_new"
        ffn = ggml_mul_mat(ctx0, fd_w, ffn);
        ffn = ggml_add(ctx0, ffn, fd_b);
        x = ggml_add(ctx0, x, ffn);
        x = ggml_norm(ctx0, x, kBertLayerNormEps);
        x = ggml_mul(ctx0, x, fln_w);
        x = ggml_add(ctx0, x, fln_b);
    }

    // Per-token last_hidden_state — exposed for diff-harness as the
    // "bert_pooler_out" stage (legacy name; not actually pooled).
    ggml_tensor* seq = x; // (D, L)
    seq = ggml_cont(ctx0, seq);
    ggml_set_name(seq, "bert_pooler_out");
    ggml_set_output(seq);
    ggml_build_forward_expand(gf, seq);

    // bert_proj: Linear 768 → 512, applied per-token.
    ggml_tensor* bp_w = require(c, "bert_proj.weight");
    ggml_tensor* bp_b = require(c, "bert_proj.bias");
    ggml_tensor* proj = ggml_mul_mat(ctx0, bp_w, seq); // (512, L)
    proj = ggml_add(ctx0, proj, bp_b);
    ggml_set_name(proj, "bert_proj_out");
    ggml_set_output(proj);
    ggml_build_forward_expand(gf, proj);

    ggml_free(ctx0);
    return gf;
}

// Wrap raw phoneme ids with the StyleTTS2 pad convention:
//   wrapped = [pad_id, raw_ids..., pad_id]
// The reference Python (KModel.forward) does this before feeding into
// BERT / text_enc / predictor. The pad_id is the StyleTTS2 "$" token
// (vocab index 0). All downstream stages see length L+2.
static std::vector<int32_t> kokoro_pad_wrap_ids(const kokoro_context* c, const int32_t* raw, int n_raw) {
    std::vector<int32_t> w;
    w.reserve((size_t)n_raw + 2);
    w.push_back(c->vocab.pad_id);
    w.insert(w.end(), raw, raw + n_raw);
    w.push_back(c->vocab.pad_id);
    return w;
}

// ---------------------------------------------------------------------------
// AdaLayerNorm (used by the predictor's DurationEncoder).
//
// Reference: kokoro/modules.py AdaLayerNorm (eps=1e-5).
//   gamma, beta = chunk(fc(s), 2)        # fc: Linear(style_dim, 2*C)
//   y = (1 + gamma) * LayerNorm(x) + beta
//
// We compute (1 + γ)·x + β as x + x·γ + β to avoid materialising a "1.0"
// tensor for the (1 + γ) term. Mathematically identical, one fewer
// constant input.
//
// Inputs:
//   x      ne = (C, T)  F32, channel-major (LN normalises over ne[0])
//   style  ne = (sty, 1) F32 — predictor reference vector
//   fc_w   ne = (sty, 2C) F16 — Linear weight
//   fc_b   ne = (2C,) F32 — Linear bias
//
// Output: (C, T) F32.
static const float kAdaLnEps = 1e-5f;

static inline ggml_tensor* kokoro_adaln(ggml_context* ctx, ggml_tensor* x, ggml_tensor* style, ggml_tensor* fc_w,
                                        ggml_tensor* fc_b) {
    const int C = (int)x->ne[0];
    // h = fc(s) → (2C, 1)
    ggml_tensor* h = ggml_mul_mat(ctx, fc_w, style);
    h = ggml_add(ctx, h, fc_b);
    // chunk along ne[0]: γ ∈ [0, C), β ∈ [C, 2C).
    const size_t ts = ggml_type_size(GGML_TYPE_F32);
    ggml_tensor* gamma = ggml_view_2d(ctx, h, C, 1, h->nb[1], (size_t)0 * C * ts);
    ggml_tensor* beta = ggml_view_2d(ctx, h, C, 1, h->nb[1], (size_t)1 * C * ts);

    ggml_tensor* normed = ggml_norm(ctx, x, kAdaLnEps);
    // x*γ + x → broadcast γ (C, 1) over T
    ggml_tensor* x_gamma = ggml_mul(ctx, normed, gamma);
    ggml_tensor* out = ggml_add(ctx, normed, x_gamma);
    out = ggml_add(ctx, out, beta);
    return out;
}

// ---------------------------------------------------------------------------
// M4 — TextEncoder
//
// Reference: kokoro/modules.py TextEncoder.
//   Embedding(178, 512) → 3× Sequential(
//       Conv1d(512, 512, k=5, pad=2),
//       LayerNorm(512)        # over channel dim, ε=1e-5
//       LeakyReLU(0.2),
//       Dropout(0.2)          # no-op at inference
//   )
//   bidirectional LSTM(in=512, hidden=256) → output (B, D=512, T) after
//   the final transpose.
//
// Input: pad-wrapped phoneme ids (length L).
// Output stage `text_enc_out`: ne = (512, L)  F32.
// ---------------------------------------------------------------------------

static const float kTextEncLayerNormEps = 1e-5f;
static const float kTextEncLeakySlope = 0.2f;

static ggml_cgraph* kokoro_build_graph_text_enc(kokoro_context* c, int L) {
    const auto& hp = c->hp;
    const int D = (int)hp.hidden_dim; // 512
    const int H_lstm = D / 2;         // 256 (bidir → 2*H = D)
    const int K = (int)hp.text_enc_k; // 5

    const int graph_size = kokoro_lstm_graph_size(c, 1, L);
    if (!kokoro_make_room(c, graph_size))
        return nullptr;
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, graph_size, false);

    ggml_tensor* ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, L);
    ggml_set_name(ids, "ids");
    ggml_set_input(ids);

    // ---- Embedding: (178, 512) → (D, L) ----
    ggml_tensor* emb_w = require(c, "text_enc.embd.weight");
    ggml_tensor* x = ggml_get_rows(ctx0, emb_w, ids); // (D, L) F32

    // ---- 3× Conv1d(k=5, pad=2) + LN(channel) + LeakyReLU(0.2) ----
    // Layout flow per block:
    //   in:        (D, L)         ne[0]=D, ne[1]=L
    //   transpose: (L, D)         for ggml_conv_1d which expects (T, C_in)
    //   conv1d:    (L, D, 1)      output is 3D (OL, OC, B=1)
    //   add bias:  bias reshaped (1, D, 1) broadcasts on L and B
    //   reshape:   (L, D)         drop trailing 1
    //   transpose: (D, L)         channel-major for ggml_norm
    //   norm:      (D, L)         normalises over ne[0]=D
    //   * gamma + bias beta:      (D, L)
    //   leaky:     (D, L)
    auto bias_1d = [&](ggml_tensor* b) { return ggml_reshape_3d(ctx0, b, 1, b->ne[0], 1); };

    for (int il = 0; il < (int)c->hp.n_layer; il++) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "text_enc.cnn.%d.conv.weight", il);
        ggml_tensor* cw = require(c, nm);
        std::snprintf(nm, sizeof(nm), "text_enc.cnn.%d.conv.bias", il);
        ggml_tensor* cb = require(c, nm);
        std::snprintf(nm, sizeof(nm), "text_enc.cnn.%d.ln.gamma", il);
        ggml_tensor* lg = require(c, nm);
        std::snprintf(nm, sizeof(nm), "text_enc.cnn.%d.ln.beta", il);
        ggml_tensor* lb = require(c, nm);

        // (D, L) → (L, D) for conv input layout.
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));                       // (L, D)
        x = ggml_conv_1d(ctx0, cw, x, /*s=*/1, /*p=*/(K - 1) / 2, /*d=*/1); // (L, D, 1)
        x = ggml_add(ctx0, x, bias_1d(cb));
        // Drop the trailing batch dim → (L, D).
        x = ggml_reshape_2d(ctx0, x, L, D);

        // (L, D) → (D, L) for channel-major LN.
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // (D, L)
        x = ggml_norm(ctx0, x, kTextEncLayerNormEps);
        x = ggml_mul(ctx0, x, lg);
        x = ggml_add(ctx0, x, lb);
        x = ggml_leaky_relu(ctx0, x, kTextEncLeakySlope, /*inplace=*/false);
    }

    // ---- Bidirectional LSTM ----
    // Input shape requirement: (in, T) = (D=512, L). x is already (D, L). ✓
    ggml_tensor* W_ih_f = require(c, "text_enc.lstm.weight_ih_l0");
    ggml_tensor* W_hh_f = require(c, "text_enc.lstm.weight_hh_l0");
    ggml_tensor* b_ih_f = require(c, "text_enc.lstm.bias_ih_l0");
    ggml_tensor* b_hh_f = require(c, "text_enc.lstm.bias_hh_l0");
    ggml_tensor* W_ih_r = require(c, "text_enc.lstm.weight_ih_l0_reverse");
    ggml_tensor* W_hh_r = require(c, "text_enc.lstm.weight_hh_l0_reverse");
    ggml_tensor* b_ih_r = require(c, "text_enc.lstm.bias_ih_l0_reverse");
    ggml_tensor* b_hh_r = require(c, "text_enc.lstm.bias_hh_l0_reverse");

    ggml_tensor* lstm_out = kokoro_lstm(c, ctx0, gf, x, W_ih_f, W_hh_f, b_ih_f, b_hh_f, W_ih_r, W_hh_r, b_ih_r, b_hh_r,
                                        H_lstm); // (2H = D, L)

    ggml_set_name(lstm_out, "text_enc_out");
    ggml_set_output(lstm_out);
    ggml_build_forward_expand(gf, lstm_out);

    ggml_free(ctx0);
    return gf;
}

// Run text_enc and copy the named stage back to a malloc'd float buffer.
// Pad-wraps the raw ids before computing.
static float* kokoro_run_text_enc(kokoro_context* c, const int32_t* raw_ids, int n_raw, const char* stage_name,
                                  int* out_n) {
    kokoro_bench_stage _b("text_enc");
    if (out_n)
        *out_n = 0;
    if (n_raw <= 0)
        return nullptr;
    std::vector<int32_t> padded = kokoro_pad_wrap_ids(c, raw_ids, n_raw);
    const int L = (int)padded.size();
    if (L > (int)c->hp.plbert_max_pos) {
        fprintf(stderr, "kokoro: text_enc L_padded=%d exceeds max=%u\n", L, c->hp.plbert_max_pos);
        return nullptr;
    }

    ggml_cgraph* gf = kokoro_build_graph_text_enc(c, L);
    if (!gf)
        return nullptr;

    ggml_backend_sched_reset(c->sched);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
        fprintf(stderr, "kokoro: sched_alloc_graph failed for text_enc\n");
        return nullptr;
    }

    ggml_tensor* in_ids = ggml_graph_get_tensor(gf, "ids");
    ggml_backend_tensor_set(in_ids, padded.data(), 0, (size_t)L * sizeof(int32_t));

    if (core_sched_prof::compute(c->sched, gf, "kokoro") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "kokoro: text_enc graph compute failed\n");
        return nullptr;
    }

    ggml_tensor* out = ggml_graph_get_tensor(gf, stage_name);
    if (!out) {
        fprintf(stderr, "kokoro: text_enc graph missing output '%s'\n", stage_name);
        return nullptr;
    }

    const size_t n_floats = (size_t)out->ne[0] * (size_t)out->ne[1];
    float* r = (float*)std::malloc(n_floats * sizeof(float));
    if (!r)
        return nullptr;
    ggml_backend_tensor_get(out, r, 0, n_floats * sizeof(float));
    if (out_n)
        *out_n = (int)n_floats;
    return r;
}

// Run the BERT graph and copy the named stage tensor back to a malloc'd
// float buffer. Returns nullptr on failure. *out_n is set to the total
// number of float elements (D × L_padded) on success. The input `ids`
// are RAW phoneme ids; this function adds the StyleTTS2 pad-wrap before
// computing, so the output corresponds to L+2 tokens.
static float* kokoro_run_bert(kokoro_context* c, const int32_t* raw_ids, int n_raw, const char* stage_name,
                              int* out_n) {
    kokoro_bench_stage _b("bert");
    if (out_n)
        *out_n = 0;
    if (n_raw <= 0) {
        fprintf(stderr, "kokoro: bert needs L > 0 (got %d)\n", n_raw);
        return nullptr;
    }
    std::vector<int32_t> padded = kokoro_pad_wrap_ids(c, raw_ids, n_raw);
    const int L = (int)padded.size();
    if (L > (int)c->hp.plbert_max_pos) {
        fprintf(stderr, "kokoro: bert L_padded=%d exceeds max_position_embeddings=%u\n", L, c->hp.plbert_max_pos);
        return nullptr;
    }

    ggml_cgraph* gf = kokoro_build_graph_bert(c, L);
    if (!gf)
        return nullptr;

    ggml_backend_sched_reset(c->sched);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
        fprintf(stderr, "kokoro: sched_alloc_graph failed for bert\n");
        return nullptr;
    }

    // Fill inputs.
    ggml_tensor* in_ids = ggml_graph_get_tensor(gf, "ids");
    ggml_tensor* in_pos = ggml_graph_get_tensor(gf, "positions");
    ggml_backend_tensor_set(in_ids, padded.data(), 0, (size_t)L * sizeof(int32_t));

    std::vector<int32_t> positions(L);
    for (int i = 0; i < L; i++)
        positions[i] = i;
    ggml_backend_tensor_set(in_pos, positions.data(), 0, (size_t)L * sizeof(int32_t));

    if (core_sched_prof::compute(c->sched, gf, "kokoro") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "kokoro: bert graph compute failed\n");
        return nullptr;
    }

    ggml_tensor* out = ggml_graph_get_tensor(gf, stage_name);
    if (!out) {
        fprintf(stderr, "kokoro: bert graph missing output '%s'\n", stage_name);
        return nullptr;
    }

    const size_t n_floats = (size_t)out->ne[0] * (size_t)out->ne[1];
    float* r = (float*)std::malloc(n_floats * sizeof(float));
    if (!r)
        return nullptr;
    ggml_backend_tensor_get(out, r, 0, n_floats * sizeof(float));
    if (out_n)
        *out_n = (int)n_floats;
    return r;
}

// ---------------------------------------------------------------------------
// M6 — Alignment (CPU)
//
// Reference (model.py:110-114):
//   indices = repeat_interleave(arange(L), pred_dur)
//   aln[indices, arange(T_frames)] = 1
//   en = d.transpose(-1, -2) @ aln       # (640, T_frames)
//
// The matmul is just a column-repeat: en[:, j] = d[:, indices[j]]. We
// implement that directly to avoid materialising the (L, T_frames) one-hot
// alignment matrix.
//
// features:  (D, L) F32 input
// durations: (L,)   integer counts
// Returns malloc'd (D, T_frames) F32 buffer with T_frames = sum(durations).
// ---------------------------------------------------------------------------

static inline float* kokoro_align_repeat(const float* features, int D, int L, const int* durations, int* out_T_frames) {
    return core_align::repeat_interleave(features, D, L, durations, out_T_frames);
}

// ---------------------------------------------------------------------------
// AdaIN1d (used by AdainResBlk1d in M5b predictor F0/N stacks and M7
// decoder).
//
// Reference: kokoro/istftnet.py AdaIN1d.
//   InstanceNorm1d(C, affine=True) but the affine γ'/β' were *not* trained
//   meaningfully (kokoro author note), so the converter dropped them. We
//   only have fc.weight (sty, 2C) and fc.bias (2C,).
//
// Math:
//   gamma, beta = chunk(fc(s), 2)
//   y = (1 + gamma) * InstanceNorm1d(x) + beta
//
// InstanceNorm1d on (C, T) layout: per-channel mean/var across T. ggml_norm
// normalises along ne[0]; with (T, C) layout that's per-channel-along-T,
// which is exactly instance norm 1D. So we transpose, norm, transpose back.
// ---------------------------------------------------------------------------

static const float kAdaIn1dEps = 1e-5f; // PyTorch InstanceNorm1d default

static inline ggml_tensor* kokoro_adain1d(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* x,
                                          ggml_tensor* style, ggml_tensor* fc_w, ggml_tensor* fc_b,
                                          const char* dbg_prefix = nullptr) {
    const int C = (int)x->ne[0];
    if (convs.on_cpu && !dbg_prefix)
        return core_cpu_adain::adain(ctx, x, ggml_add(ctx, ggml_mul_mat(ctx, fc_w, style), fc_b));

    // Instance norm: transpose (C, T) → (T, C); ggml_norm normalises
    // along ne[0]=T per other dim ⇒ per-channel mean+var along T;
    // transpose back. NOTE: ggml-metal's kernel_norm_fuse_impl had a
    // cross-simdgroup reduction bug that produced wrong per-row mean
    // and variance for short T (specifically T values where the last
    // simdgroup ended up with ≤ a few active threads in the prior
    // parallel-sum loop, e.g. T=65 in the kokoro AdaIN1d). The bug
    // cascaded through AdaIN → conv → AdaIN into garbage audio for
    // short utterances ("hello world"). Fixed by the CrispASR patch
    // in ggml/src/ggml-metal/ggml-metal.metal (search for
    // "serial reduction by thread 0") — that patch MUST stay
    // co-versioned with this code; if you bump ggml without
    // re-applying it, kokoro short-input audio on Metal regresses.
    // See tests/test_metal_norm_repro.cpp for a standalone repro.
    ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, x));
    if (dbg_prefix) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s_pre_norm_TC", dbg_prefix);
        ggml_set_name(xt, nm);
        ggml_set_output(xt);
    }
    xt = ggml_norm(ctx, xt, kAdaIn1dEps);
    if (dbg_prefix) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s_post_norm_TC", dbg_prefix);
        ggml_set_name(xt, nm);
        ggml_set_output(xt);
    }
    ggml_tensor* normed = ggml_cont(ctx, ggml_transpose(ctx, xt)); // (C, T)
    if (dbg_prefix) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s_normed", dbg_prefix);
        ggml_set_name(normed, nm);
        ggml_set_output(normed);
    }

    // gamma, beta from fc(s).
    ggml_tensor* h = ggml_mul_mat(ctx, fc_w, style);
    h = ggml_add(ctx, h, fc_b);
    if (dbg_prefix) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s_h", dbg_prefix);
        ggml_set_name(h, nm);
        ggml_set_output(h);
    }
    const size_t ts = ggml_type_size(GGML_TYPE_F32);
    ggml_tensor* gamma = ggml_view_2d(ctx, h, C, 1, h->nb[1], (size_t)0 * C * ts);
    ggml_tensor* beta = ggml_view_2d(ctx, h, C, 1, h->nb[1], (size_t)1 * C * ts);

    // (1 + γ) * normed + β  →  normed + normed*γ + β  (saves the "1" tensor).
    ggml_tensor* x_gamma = ggml_mul(ctx, normed, gamma);
    if (dbg_prefix) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s_xgamma", dbg_prefix);
        ggml_set_name(x_gamma, nm);
        ggml_set_output(x_gamma);
    }
    ggml_tensor* out = ggml_add(ctx, normed, x_gamma);
    if (dbg_prefix) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s_normed_plus_xgamma", dbg_prefix);
        ggml_set_name(out, nm);
        ggml_set_output(out);
    }
    out = ggml_add(ctx, out, beta);
    if (dbg_prefix) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "%s_out", dbg_prefix);
        ggml_set_name(out, nm);
        ggml_set_output(out);
    }
    return out;
}

// Thin alias for the depthwise ConvTranspose1d pool layer used by
// every Kokoro AdainResBlk1d with `upsample=True` (predictor F0[1] /
// N[1] and decoder.decode[3]). See core_convt::convt1d_depthwise_2x_k3
// for the (k=3, s=2, p=1, op=1) derivation, including the wrong-end
// trap that the M11 diff harness caught.
static inline ggml_tensor* kokoro_pool_2x_depthwise(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w_kernel,
                                                    ggml_tensor* w_bias) {
    return core_convt::convt1d_depthwise_2x_k3(ctx, x, w_kernel, w_bias);
}

// ---------------------------------------------------------------------------
// AdainResBlk1d (predictor F0/N stacks).
//
// Reference: kokoro/istftnet.py AdainResBlk1d (note: M7 decoder uses a
// *different* class AdaINResBlock1 which has Snake-α; this one uses
// LeakyReLU(0.2)).
//
// Forward:
//   residual = x
//   x' = norm1(residual)              # AdaIN1d on dim_in
//   x' = LeakyReLU(0.2)(x')
//   x' = pool(x')                     # ConvTranspose1d depthwise 2× if upsample, else identity
//   x' = conv1(x')                    # Conv1d(dim_in→dim_out, k=3, pad=1)
//   x' = norm2(x')                    # AdaIN1d on dim_out
//   x' = LeakyReLU(0.2)(x')
//   x' = conv2(x')                    # Conv1d(dim_out→dim_out, k=3, pad=1)
//   shortcut = upsample(residual)     # F.interpolate(2x, nearest) if upsample
//   shortcut = conv1x1(shortcut)      # if learned_sc (dim_in != dim_out)
//   out = (x' + shortcut) / sqrt(2)
//
// Pass nullptr for `pool_w/pool_b` to skip pool (upsample=False blocks),
// and nullptr for `conv1x1_w` to skip the learned shortcut conv (when
// dim_in == dim_out).
// ---------------------------------------------------------------------------

static const float kAdainLeakySlope = 0.2f;

static inline ggml_tensor* kokoro_adain_resblk(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* x,
                                               ggml_tensor* style, ggml_tensor* adain1_w, ggml_tensor* adain1_b,
                                               ggml_tensor* adain2_w, ggml_tensor* adain2_b, ggml_tensor* conv1_w,
                                               ggml_tensor* conv1_b, ggml_tensor* conv2_w, ggml_tensor* conv2_b,
                                               ggml_tensor* pool_w, ggml_tensor* pool_b, ggml_tensor* conv1x1_w,
                                               const char* dbg_prefix = nullptr) {
    const bool upsample = (pool_w != nullptr);
    const int dim_in = (int)x->ne[0];
    (void)dim_in;

    // ---- Residual path ----
    char nm[64];
    auto tag = [&](ggml_tensor* t, const char* suffix) {
        if (!dbg_prefix)
            return;
        std::snprintf(nm, sizeof(nm), "%s_%s", dbg_prefix, suffix);
        ggml_set_name(t, nm);
        ggml_set_output(t);
    };
    char ad1_prefix_buf[80];
    const char* ad1_prefix = nullptr;
    if (dbg_prefix) {
        std::snprintf(ad1_prefix_buf, sizeof(ad1_prefix_buf), "%s_adain1", dbg_prefix);
        ad1_prefix = ad1_prefix_buf;
    }
    ggml_tensor* xt = kokoro_adain1d(ctx, convs, x, style, adain1_w, adain1_b, ad1_prefix); // (Cin, T)
    xt = ggml_leaky_relu(ctx, xt, kAdainLeakySlope, /*inplace=*/false);
    tag(xt, "after_lr1");

    if (upsample) {
        xt = kokoro_pool_2x_depthwise(ctx, xt, pool_w, pool_b); // (Cin, 2T)
        tag(xt, "after_pool");
    }

    // conv1: Conv1d(dim_in → dim_out, k=3, pad=1). Layout flow:
    //   (Cin, T') → transpose → (T', Cin) → ggml_conv_1d → (T', Cout, 1) → squeeze → (T', Cout) → transpose → (Cout, T')
    auto conv_k3 = [&](ggml_tensor* in, ggml_tensor* w, ggml_tensor* b) -> ggml_tensor* {
        if (convs.on_cpu)
            return convs.conv1d(ctx, in, w, b, /*pad=*/1);
        const int Tin = (int)in->ne[1];
        ggml_tensor* y = ggml_cont(ctx, ggml_transpose(ctx, in)); // (T, Cin)
        y = ggml_conv_1d(ctx, w, y, /*s*/ 1, /*p*/ 1, /*d*/ 1);   // (T, Cout, 1)
        // Add bias broadcast: bias ne=(Cout,) → reshape (1, Cout, 1)
        ggml_tensor* b3 = ggml_reshape_3d(ctx, b, 1, b->ne[0], 1);
        y = ggml_add(ctx, y, b3);
        const int Cout = (int)w->ne[2];
        y = ggml_reshape_2d(ctx, y, Tin, Cout);        // (T, Cout)
        return ggml_cont(ctx, ggml_transpose(ctx, y)); // (Cout, T)
    };

    xt = conv_k3(xt, conv1_w, conv1_b); // (Cout, T')
    tag(xt, "after_conv1");
    char ad2_prefix_buf[80];
    const char* ad2_prefix = nullptr;
    if (dbg_prefix) {
        std::snprintf(ad2_prefix_buf, sizeof(ad2_prefix_buf), "%s_adain2", dbg_prefix);
        ad2_prefix = ad2_prefix_buf;
    }
    xt = kokoro_adain1d(ctx, convs, xt, style, adain2_w, adain2_b, ad2_prefix); // (Cout, T')
    xt = ggml_leaky_relu(ctx, xt, kAdainLeakySlope, /*inplace=*/false);
    tag(xt, "after_lr2");
    xt = conv_k3(xt, conv2_w, conv2_b); // (Cout, T')
    tag(xt, "after_conv2");

    // ---- Shortcut path ----
    ggml_tensor* sc = x;
    if (upsample) {
        // F.interpolate(scale=2, mode='nearest'): each input column is duplicated.
        // Equivalent to (Cin, 1, T) → concat with itself on a new dim → (Cin, 2, T) → reshape (Cin, 2T).
        ggml_tensor* sc_3d = ggml_reshape_3d(ctx, sc, sc->ne[0], 1, sc->ne[1]);
        ggml_tensor* sc_dup = ggml_concat(ctx, sc_3d, sc_3d, /*dim=*/1); // (Cin, 2, T)
        sc = ggml_cont(ctx, ggml_reshape_2d(ctx, sc_dup, sc->ne[0], 2 * (int)sc->ne[1]));
    }
    if (conv1x1_w && convs.on_cpu) {
        sc = convs.conv1d(ctx, sc, conv1x1_w, nullptr);
    } else if (conv1x1_w) {
        // Conv1d k=1, no bias. (Cin, T') → transpose → (T', Cin) → conv → (T', Cout, 1) → reshape → transpose
        const int Tin = (int)sc->ne[1];
        ggml_tensor* sct = ggml_cont(ctx, ggml_transpose(ctx, sc));         // (T', Cin)
        sct = ggml_conv_1d(ctx, conv1x1_w, sct, /*s*/ 1, /*p*/ 0, /*d*/ 1); // (T', Cout, 1)
        const int Cout = (int)conv1x1_w->ne[2];
        sct = ggml_reshape_2d(ctx, sct, Tin, Cout);    // (T', Cout)
        sc = ggml_cont(ctx, ggml_transpose(ctx, sct)); // (Cout, T')
    }

    // out = (xt + sc) / sqrt(2)
    ggml_tensor* sum = ggml_add(ctx, xt, sc);
    return ggml_scale(ctx, sum, 1.0f / std::sqrt(2.0f));
}

// ---------------------------------------------------------------------------
// M5a — ProsodyPredictor (dur_enc + pred.lstm + dur_proj → durations)
//
// Reference: kokoro/modules.py ProsodyPredictor + DurationEncoder.
//
// Voice pack split (corrects the briefing — see model.py:104, 118):
//   ref_s[:, :128]   → DECODER style (used in M7)
//   ref_s[:, 128:]   → PREDICTOR style (used here)
//
// Forward at synth time:
//   bert_proj_out  (D=512, L)         from M3
//   style_pred     (sty=128, 1)        from voice.pack[idx, 0, 128:256]
//
//   x = cat([bert_proj_out, style_pred.broadcast(L)], axis=0)   (640, L)
//   for il in 0..2:
//       x = bidir_LSTM(x)                                        (512, L)
//       x = AdaLN(x, style_pred)                                 (512, L)
//       x = cat([x, style_pred.broadcast(L)], axis=0)            (640, L)
//   dur_enc_out = x                                              (640, L)
//
//   y = bidir_LSTM_pred(x)                                       (512, L)
//   z = Linear_dur_proj(y)                                       (50, L)
//   durations_pre = sum_rows(sigmoid(z))                         (1, L)
//   # ↑ runtime-side: round + clamp(min=1) → int durations[L]
// ---------------------------------------------------------------------------

// Pull the per-voice predictor style vector from the loaded voice pack.
// voice.pack ne = (256, 1, 510) per the converter; index along ne[2] by
// (clamp(L_raw, 1, max_phon) - 1) to get a (256, 1) slice, then take
// the back half (offset 128*sizeof(F32)) for the predictor side.
//
// We bake the index into the graph (graph is rebuilt per-utterance
// anyway), so this returns a graph-time view of the voice-pack tensor.
static ggml_tensor* kokoro_voice_style_slice(ggml_context* ctx, kokoro_context* c, int L_raw, int byte_offset) {
    ggml_tensor* pack = c->vp.pack;
    const uint32_t max_phon = (uint32_t)pack->ne[2];
    int idx = L_raw;
    if (idx < 1)
        idx = 1;
    if (idx > (int)max_phon) {
        fprintf(stderr, "kokoro: L_raw=%d clamped to max_phon=%u for voice pack\n", L_raw, max_phon);
        idx = (int)max_phon;
    }
    idx -= 1;
    // Single ggml_view_2d at the combined absolute offset. The previous
    // view-of-view (pack → idx slice → 128-channel half) hit a Metal-
    // specific bug where short utterances on GPU read the wrong slice
    // of the voice pack — the first divergent stages in the per-stage
    // diff (`f0_curve`, `n_curve`) showed amplitude ~15× the PyTorch
    // reference, cascading to dec_encode_out cos=0.27 and
    // dec_decode_3_out cos=-0.30. Folding the two offsets into one
    // view restores the cascade. Note ggml view tensors are named
    // "<parent> (view)" by default — the original logs flagged
    // "voice.pack (view) (view)" which is the symptom of this
    // double-view path.
    return ggml_view_2d(ctx, pack, /*ne0*/ 128, /*ne1*/ 1, pack->nb[1],
                        (size_t)idx * pack->nb[2] + (size_t)byte_offset);
}

// Predictor style: back half (offset 128*F32). model.py:104 → ref_s[:, 128:]
static ggml_tensor* kokoro_voice_style_pred_view(ggml_context* ctx, kokoro_context* c, int L_raw) {
    return kokoro_voice_style_slice(ctx, c, L_raw, 128 * (int)sizeof(float));
}

// Decoder style: front half (offset 0). model.py:118 → ref_s[:, :128]
static ggml_tensor* kokoro_voice_style_dec_view(ggml_context* ctx, kokoro_context* c, int L_raw) {
    return kokoro_voice_style_slice(ctx, c, L_raw, 0);
}

static ggml_cgraph* kokoro_build_graph_predictor(kokoro_context* c, int L, int L_raw) {
    const auto& hp = c->hp;
    const int D = (int)hp.hidden_dim;   // 512
    const int Hsty = (int)hp.style_dim; // 128
    const int H_lstm = D / 2;           // 256

    const int graph_size = kokoro_lstm_graph_size(c, (int)hp.n_layer + 1, L);
    if (!kokoro_make_room(c, graph_size))
        return nullptr;
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // ---- Inputs ----
    // bert_dur is the per-token output of `bert_proj` (M3 stage `bert_proj_out`),
    // re-supplied as a graph input. Layout (D, L_padded) F32.
    ggml_tensor* bert_dur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, D, L);
    ggml_set_name(bert_dur, "bert_dur");
    ggml_set_input(bert_dur);

    // ---- Style: bake voice-pack slice into the graph ----
    // s_pred is F16 (the voice pack is loaded F32 — wait, voice.pack is F32
    // per the GGUF dump — so style is F32 and ggml_mul_mat with the AdaLN
    // fc_w (F16) works fine).
    ggml_tensor* style_pred = kokoro_voice_style_pred_view(ctx0, c, L_raw); // (128, 1) F32

    // Broadcast style to (Hsty, L) for the cat operations.
    ggml_tensor* s_template = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, Hsty, L);
    ggml_tensor* s_broad = ggml_repeat(ctx0, style_pred, s_template); // (128, L)

    // Initial cat([bert_dur, s_broad], dim=0) → (D + Hsty, L) = (640, L)
    ggml_tensor* x = ggml_concat(ctx0, bert_dur, s_broad, /*dim=*/0);

    // ---- n_layer × alternating bidir-LSTM + AdaLN + cat-with-style ----
    for (int il = 0; il < (int)c->hp.n_layer; il++) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.weight_ih_l0", il);
        ggml_tensor* W_ih_f = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.weight_hh_l0", il);
        ggml_tensor* W_hh_f = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.bias_ih_l0", il);
        ggml_tensor* b_ih_f = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.bias_hh_l0", il);
        ggml_tensor* b_hh_f = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.weight_ih_l0_reverse", il);
        ggml_tensor* W_ih_r = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.weight_hh_l0_reverse", il);
        ggml_tensor* W_hh_r = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.bias_ih_l0_reverse", il);
        ggml_tensor* b_ih_r = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.lstm.bias_hh_l0_reverse", il);
        ggml_tensor* b_hh_r = require(c, buf);

        x = kokoro_lstm(c, ctx0, gf, x, W_ih_f, W_hh_f, b_ih_f, b_hh_f, W_ih_r, W_hh_r, b_ih_r, b_hh_r,
                        H_lstm); // (512, L)

        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.adaln.weight", il);
        ggml_tensor* fc_w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "pred.dur_enc.%d.adaln.bias", il);
        ggml_tensor* fc_b = require(c, buf);
        x = kokoro_adaln(ctx0, x, style_pred, fc_w, fc_b); // (512, L)

        x = ggml_concat(ctx0, x, s_broad, /*dim=*/0); // (640, L)
    }

    // dur_enc_out — the (640, L) input to pred.lstm and to alignment.
    ggml_tensor* dur_enc_out = ggml_cont(ctx0, x);
    ggml_set_name(dur_enc_out, "dur_enc_out");
    ggml_set_output(dur_enc_out);
    ggml_build_forward_expand(gf, dur_enc_out);

    // ---- pred.lstm: (640, L) → (512, L) ----
    ggml_tensor* pl_W_ih_f = require(c, "pred.lstm.weight_ih_l0");
    ggml_tensor* pl_W_hh_f = require(c, "pred.lstm.weight_hh_l0");
    ggml_tensor* pl_b_ih_f = require(c, "pred.lstm.bias_ih_l0");
    ggml_tensor* pl_b_hh_f = require(c, "pred.lstm.bias_hh_l0");
    ggml_tensor* pl_W_ih_r = require(c, "pred.lstm.weight_ih_l0_reverse");
    ggml_tensor* pl_W_hh_r = require(c, "pred.lstm.weight_hh_l0_reverse");
    ggml_tensor* pl_b_ih_r = require(c, "pred.lstm.bias_ih_l0_reverse");
    ggml_tensor* pl_b_hh_r = require(c, "pred.lstm.bias_hh_l0_reverse");

    ggml_tensor* pl_out = kokoro_lstm(c, ctx0, gf, dur_enc_out, pl_W_ih_f, pl_W_hh_f, pl_b_ih_f, pl_b_hh_f, pl_W_ih_r,
                                      pl_W_hh_r, pl_b_ih_r, pl_b_hh_r, H_lstm); // (512, L)
    ggml_set_name(pl_out, "pred_lstm_out");
    ggml_set_output(pl_out);

    // ---- pred.dur_proj: Linear(512 → 50) ----
    ggml_tensor* dp_w = require(c, "pred.dur_proj.weight"); // ne=(512, 50)
    ggml_tensor* dp_b = require(c, "pred.dur_proj.bias");   // ne=(50,)
    ggml_tensor* dp = ggml_mul_mat(ctx0, dp_w, pl_out);     // (50, L)
    dp = ggml_add(ctx0, dp, dp_b);
    dp = ggml_sigmoid(ctx0, dp);
    // sum over the 50 dim (ne[0]) → (1, L). Runtime does the round+clamp.
    ggml_tensor* dur_pre = ggml_sum_rows(ctx0, dp); // (1, L)
    ggml_set_name(dur_pre, "durations_pre");
    ggml_set_output(dur_pre);
    ggml_build_forward_expand(gf, dur_pre);

    ggml_free(ctx0);
    return gf;
}

// While one lives, the predictor, F0Ntrain and the generator run once and keep both of
// their outputs. Every stage runs those before it again, so a synthesis used to run the
// generator and the decoder twice, F0Ntrain 6 times, the predictor and BERT 16 times.
struct kokoro_keep_outputs {
    kokoro_context* c;
    explicit kokoro_keep_outputs(kokoro_context* ctx) : c(ctx) {
        c->kept.clear();
        c->keep_outputs = true;
    }
    ~kokoro_keep_outputs() {
        c->keep_outputs = false;
        c->kept.clear();
    }
    kokoro_keep_outputs(const kokoro_keep_outputs&) = delete;
    kokoro_keep_outputs& operator=(const kokoro_keep_outputs&) = delete;
};

// A malloc'd copy of a kept output, or nullptr.
static float* kokoro_kept(const kokoro_context* c, const char* stage_name, int* out_n) {
    const auto it = c->kept.find(stage_name);
    if (it == c->kept.end())
        return nullptr;
    float* r = (float*)std::malloc(it->second.size() * sizeof(float));
    if (!r)
        return nullptr;
    std::memcpy(r, it->second.data(), it->second.size() * sizeof(float));
    if (out_n)
        *out_n = (int)it->second.size();
    return r;
}

// Keep the named outputs of a graph that has just run.
static void kokoro_keep(kokoro_context* c, ggml_cgraph* gf, std::initializer_list<const char*> names) {
    if (!c->keep_outputs)
        return;
    for (const char* name : names) {
        if (ggml_tensor* t = ggml_graph_get_tensor(gf, name)) {
            std::vector<float>& v = c->kept[name];
            v.resize((size_t)t->ne[0] * (size_t)t->ne[1]);
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        }
    }
}

// The frames of each phoneme from a predictor graph that has just run.
static std::vector<float> kokoro_read_durations(const kokoro_context* c, ggml_cgraph* gf, int L) {
    ggml_tensor* out = ggml_graph_get_tensor(gf, "durations_pre"); // (1, L) F32
    std::vector<float> d((size_t)L);
    ggml_backend_tensor_get(out, d.data(), 0, (size_t)L * sizeof(float));
    // Banker's rounding to match PyTorch's torch.round (R5).
    // fesetround(FE_TONEAREST) is already set globally for nearbyintf
    // to use round-half-to-even; we set it once at process init below.
    // PLAN #88: per-phoneme length_scale is applied BEFORE the
    // round so the round-half-to-even semantics are preserved
    // (>1.0 stretches the audio; <1.0 squeezes). 1.0 = upstream
    // default = no-op.
    const float length_scale = c->params.length_scale > 0.0f ? c->params.length_scale : 1.0f;
    for (float& v : d)
        v = std::max(1.0f, std::nearbyintf(v * length_scale));
    return d;
}

// Run the predictor graph and return the named stage as malloc'd float[].
// Stage handling:
//   "dur_enc_out"  → (640, L) raw output
//   "durations"    → (L,) post-round, post-clamp(min=1), cast to float
static float* kokoro_run_predictor(kokoro_context* c, const int32_t* raw_ids, int n_raw, const char* stage_name,
                                   int* out_n) {
    kokoro_bench_stage _b("predictor");
    if (out_n)
        *out_n = 0;
    if (!c->vp_loaded) {
        fprintf(stderr, "kokoro: predictor needs voice pack — call kokoro_load_voice_pack first\n");
        return nullptr;
    }
    if (n_raw <= 0)
        return nullptr;
    if (float* r = kokoro_kept(c, stage_name, out_n))
        return r;

    // 1. Run BERT to get bert_proj_out.
    int n_bp = 0;
    float* bp = kokoro_run_bert(c, raw_ids, n_raw, "bert_proj_out", &n_bp);
    if (!bp)
        return nullptr;
    const int D = (int)c->hp.hidden_dim;
    const int L = n_bp / D;
    if (L * D != n_bp) {
        fprintf(stderr, "kokoro: bert_proj_out size mismatch: %d not divisible by %d\n", n_bp, D);
        std::free(bp);
        return nullptr;
    }

    // 2. Build + run predictor graph.
    ggml_cgraph* gf = kokoro_build_graph_predictor(c, L, n_raw);
    if (!gf) {
        std::free(bp);
        return nullptr;
    }
    ggml_backend_sched_reset(c->sched);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
        fprintf(stderr, "kokoro: sched_alloc_graph failed for predictor\n");
        std::free(bp);
        return nullptr;
    }
    ggml_tensor* in_bd = ggml_graph_get_tensor(gf, "bert_dur");
    ggml_backend_tensor_set(in_bd, bp, 0, (size_t)n_bp * sizeof(float));
    std::free(bp);

    if (core_sched_prof::compute(c->sched, gf, "kokoro") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "kokoro: predictor graph compute failed\n");
        return nullptr;
    }
    kokoro_keep(c, gf, {"dur_enc_out"});
    if (c->keep_outputs)
        c->kept["durations"] = kokoro_read_durations(c, gf, L);

    if (std::strcmp(stage_name, "dur_enc_out") == 0) {
        ggml_tensor* out = ggml_graph_get_tensor(gf, "dur_enc_out");
        const size_t n_floats = (size_t)out->ne[0] * (size_t)out->ne[1];
        float* r = (float*)std::malloc(n_floats * sizeof(float));
        if (!r)
            return nullptr;
        ggml_backend_tensor_get(out, r, 0, n_floats * sizeof(float));
        if (out_n)
            *out_n = (int)n_floats;
        return r;
    }
    if (std::strcmp(stage_name, "durations") == 0) {
        const std::vector<float> d = kokoro_read_durations(c, gf, L);
        float* r = (float*)std::malloc(d.size() * sizeof(float));
        if (!r)
            return nullptr;
        std::memcpy(r, d.data(), d.size() * sizeof(float));
        if (out_n)
            *out_n = L;
        return r;
    }
    if (std::strcmp(stage_name, "pred_lstm_out") == 0) {
        ggml_tensor* out = ggml_graph_get_tensor(gf, "pred_lstm_out");
        const size_t n_floats = (size_t)out->ne[0] * (size_t)out->ne[1];
        float* r = (float*)std::malloc(n_floats * sizeof(float));
        if (!r)
            return nullptr;
        ggml_backend_tensor_get(out, r, 0, n_floats * sizeof(float));
        if (out_n)
            *out_n = (int)n_floats;
        return r;
    }
    fprintf(stderr, "kokoro: unknown predictor stage '%s'\n", stage_name);
    return nullptr;
}

// ---------------------------------------------------------------------------
// M5b — F0Ntrain (pred.shared LSTM + F0/N AdainResBlk1d × 3 + F0/N_proj)
//
// Reference: kokoro/modules.py ProsodyPredictor.F0Ntrain.
//   x, _ = self.shared(en.transpose(-1,-2))   # bidir LSTM 640 → 512
//   F0 = x.transpose(-1,-2)                   # (B, 512, T)
//   for block in self.F0:                     # 3 AdainResBlk1d:
//       F0 = block(F0, s)                     # F0[1] upsamples 2×
//   F0 = self.F0_proj(F0)                     # Conv1d 256 → 1, k=1
//   # N mirrors F0 with separate weights
//
// Output dims after the F0 stack:
//   F0[0]: (512, T) → (512, T)
//   F0[1]: (512, T) → (256, 2T)   [upsample=True, dim_in=512, dim_out=256]
//   F0[2]: (256, 2T) → (256, 2T)
//   F0_proj: (256, 2T) → (1, 2T)
//
// Final F0 / N curves are 1D length 2*T_frames.
// ---------------------------------------------------------------------------

static ggml_cgraph* kokoro_build_graph_f0n(kokoro_context* c, int T_frames, int L_raw) {
    const auto& hp = c->hp;
    const int D = (int)hp.hidden_dim; // 512
    const int H_lstm = D / 2;         // 256

    const int graph_size = kokoro_lstm_graph_size(c, 1, T_frames);
    if (!kokoro_make_room(c, graph_size))
        return nullptr;
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* ctx0 = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, graph_size, false);

    // ---- Input ----
    const int Hsty = (int)hp.style_dim;
    ggml_tensor* en = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, /*ne0=D+sty=*/D + Hsty, T_frames);
    ggml_set_name(en, "en");
    ggml_set_input(en);

    // ---- Style: bake voice-pack predictor slice ----
    ggml_tensor* style_pred = kokoro_voice_style_pred_view(ctx0, c, L_raw); // (128, 1) F32

    // ---- pred.shared bidir LSTM (640 → 512) ----
    ggml_tensor* sh_W_ih_f = require(c, "pred.shared.weight_ih_l0");
    ggml_tensor* sh_W_hh_f = require(c, "pred.shared.weight_hh_l0");
    ggml_tensor* sh_b_ih_f = require(c, "pred.shared.bias_ih_l0");
    ggml_tensor* sh_b_hh_f = require(c, "pred.shared.bias_hh_l0");
    ggml_tensor* sh_W_ih_r = require(c, "pred.shared.weight_ih_l0_reverse");
    ggml_tensor* sh_W_hh_r = require(c, "pred.shared.weight_hh_l0_reverse");
    ggml_tensor* sh_b_ih_r = require(c, "pred.shared.bias_ih_l0_reverse");
    ggml_tensor* sh_b_hh_r = require(c, "pred.shared.bias_hh_l0_reverse");

    ggml_tensor* shared_out = kokoro_lstm(c, ctx0, gf, en, sh_W_ih_f, sh_W_hh_f, sh_b_ih_f, sh_b_hh_f, sh_W_ih_r,
                                          sh_W_hh_r, sh_b_ih_r, sh_b_hh_r,
                                          H_lstm); // (512, T_frames)
    // Tag the shared LSTM output so kokoro_extract_stage can surface it
    // via "pred_shared_out". Used to bisect Metal-specific kokoro
    // regressions inside F0Ntrain (the LSTM is between pred_lstm_out and
    // f0_curve in the per-stage diff cascade).
    ggml_set_name(shared_out, "pred_shared_out");
    ggml_set_output(shared_out);
    ggml_build_forward_expand(gf, shared_out);

    // Helper to load AdainResBlk1d weights for prefix "pred.X.{idx}".
    auto load_resblk = [&](const char* prefix, int idx, bool has_pool) {
        struct W {
            ggml_tensor* a1w;
            ggml_tensor* a1b;
            ggml_tensor* a2w;
            ggml_tensor* a2b;
            ggml_tensor* c1w;
            ggml_tensor* c1b;
            ggml_tensor* c2w;
            ggml_tensor* c2b;
            ggml_tensor* poolw;
            ggml_tensor* poolb;
            ggml_tensor* sc;
        } w;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s.%d.adain1.weight", prefix, idx);
        w.a1w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.%d.adain1.bias", prefix, idx);
        w.a1b = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.%d.adain2.weight", prefix, idx);
        w.a2w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.%d.adain2.bias", prefix, idx);
        w.a2b = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.%d.conv1.weight", prefix, idx);
        w.c1w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.%d.conv1.bias", prefix, idx);
        w.c1b = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.%d.conv2.weight", prefix, idx);
        w.c2w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.%d.conv2.bias", prefix, idx);
        w.c2b = require(c, buf);
        if (has_pool) {
            std::snprintf(buf, sizeof(buf), "%s.%d.pool.weight", prefix, idx);
            w.poolw = require(c, buf);
            std::snprintf(buf, sizeof(buf), "%s.%d.pool.bias", prefix, idx);
            w.poolb = require(c, buf);
            std::snprintf(buf, sizeof(buf), "%s.%d.conv1x1.weight", prefix, idx);
            w.sc = require(c, buf);
        } else {
            w.poolw = w.poolb = w.sc = nullptr;
        }
        return w;
    };

    // Opt-in op-level bisect for the F0[0] / N[0] AdainResBlk1d. When
    // KOKORO_DEBUG_INTERMEDIATES=1, every sub-op output inside the
    // first block (AdaIN1d → LeakyReLU → Conv1d → AdaIN1d → LeakyReLU
    // → Conv1d → residual) is named "dbg_pred_{f0,n}_0_…" and marked
    // as a graph output so KOKORO_DUMP_STAGES (see crispasr-diff) can
    // write each one to disk for GPU-vs-CPU comparison. Unset (the
    // default) and the block runs with no extra ops or outputs, so
    // production builds pay zero cost. Used to bisect the ggml_norm
    // Metal regression — keep available for the next per-op-level bug.
    static const bool s_dbg = []() {
        const char* v = crispasr_env::get("CRISPASR_KOKORO_DEBUG_INTERMEDIATES");
        return v && *v && *v != '0';
    }();
    auto run_stack = [&](const char* prefix, const char* stage_branch, ggml_tensor* in) -> ggml_tensor* {
        // F0/N stacks all share: idx 0 (no upsample, dim 512→512), idx 1 (upsample, 512→256), idx 2 (no upsample, 256→256).
        ggml_tensor* y = in;
        auto w0 = load_resblk(prefix, 0, /*has_pool=*/false);
        auto w1 = load_resblk(prefix, 1, /*has_pool=*/true);
        auto w2 = load_resblk(prefix, 2, /*has_pool=*/false);
        char dbg0_buf[64];
        const char* dbg0 = nullptr;
        if (s_dbg) {
            std::snprintf(dbg0_buf, sizeof(dbg0_buf), "dbg_pred_%s_0", stage_branch);
            dbg0 = dbg0_buf;
        }
        y = kokoro_adain_resblk(ctx0, c->convs, y, style_pred, w0.a1w, w0.a1b, w0.a2w, w0.a2b, w0.c1w, w0.c1b, w0.c2w,
                                w0.c2b,
                                /*pool*/ nullptr, nullptr, /*conv1x1*/ nullptr, dbg0);
        // Tag each AdainResBlk1d output as `pred_{f0,n}_{k}_out` so
        // crispasr-diff can compare them against the Python reference
        // and pinpoint the first stage that diverges on Metal.
        {
            char nm[32];
            std::snprintf(nm, sizeof(nm), "pred_%s_0_out", stage_branch);
            y = ggml_cont(ctx0, y);
            ggml_set_name(y, nm);
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
        }
        y = kokoro_adain_resblk(ctx0, c->convs, y, style_pred, w1.a1w, w1.a1b, w1.a2w, w1.a2b, w1.c1w, w1.c1b, w1.c2w,
                                w1.c2b, w1.poolw, w1.poolb, w1.sc);
        {
            char nm[32];
            std::snprintf(nm, sizeof(nm), "pred_%s_1_out", stage_branch);
            y = ggml_cont(ctx0, y);
            ggml_set_name(y, nm);
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
        }
        y = kokoro_adain_resblk(ctx0, c->convs, y, style_pred, w2.a1w, w2.a1b, w2.a2w, w2.a2b, w2.c1w, w2.c1b, w2.c2w,
                                w2.c2b,
                                /*pool*/ nullptr, nullptr, /*conv1x1*/ nullptr);
        {
            char nm[32];
            std::snprintf(nm, sizeof(nm), "pred_%s_2_out", stage_branch);
            y = ggml_cont(ctx0, y);
            ggml_set_name(y, nm);
            ggml_set_output(y);
            ggml_build_forward_expand(gf, y);
        }
        return y; // (256, 2*T_frames)
    };

    // F0 stack
    ggml_tensor* F0 = run_stack("pred.F0", "f0", shared_out);
    // F0_proj: Conv1d(256 → 1, k=1).
    ggml_tensor* fp_w = require(c, "pred.F0_proj.weight"); // ne=(1, 256, 1)
    ggml_tensor* fp_b = require(c, "pred.F0_proj.bias");   // ne=(1,)
    {
        const int Tf = (int)F0->ne[1];
        ggml_tensor* y = ggml_cont(ctx0, ggml_transpose(ctx0, F0));  // (T, 256)
        y = ggml_conv_1d(ctx0, fp_w, y, /*s*/ 1, /*p*/ 0, /*d*/ 1);  // (T, 1, 1)
        y = ggml_add(ctx0, y, ggml_reshape_3d(ctx0, fp_b, 1, 1, 1)); // bias broadcast
        F0 = ggml_reshape_2d(ctx0, y, Tf, 1);                        // (T, 1)
        // ggml_squeeze isn't available; just keep as (T, 1) and treat the 1 dim
        // as a no-op channel for the downstream extractor.
    }
    F0 = ggml_cont(ctx0, F0);
    ggml_set_name(F0, "f0_curve");
    ggml_set_output(F0);
    ggml_build_forward_expand(gf, F0);

    // N stack (mirror)
    ggml_tensor* N = run_stack("pred.N", "n", shared_out);
    ggml_tensor* np_w = require(c, "pred.N_proj.weight");
    ggml_tensor* np_b = require(c, "pred.N_proj.bias");
    {
        const int Tf = (int)N->ne[1];
        ggml_tensor* y = ggml_cont(ctx0, ggml_transpose(ctx0, N));
        y = ggml_conv_1d(ctx0, np_w, y, /*s*/ 1, /*p*/ 0, /*d*/ 1);
        y = ggml_add(ctx0, y, ggml_reshape_3d(ctx0, np_b, 1, 1, 1));
        N = ggml_reshape_2d(ctx0, y, Tf, 1);
    }
    N = ggml_cont(ctx0, N);
    ggml_set_name(N, "n_curve");
    ggml_set_output(N);
    ggml_build_forward_expand(gf, N);

    ggml_free(ctx0);
    return gf;
}

// Run the full predictor + alignment + F0Ntrain pipeline. Returns the named
// stage as malloc'd float[]. Stages handled:
//   "align_out" → (640, T_frames)
//   "f0_curve"  → (2*T_frames,)   (already squeezed from (1, 2*T_frames))
//   "n_curve"   → (2*T_frames,)
static float* kokoro_run_f0n(kokoro_context* c, const int32_t* raw_ids, int n_raw, const char* stage_name, int* out_n) {
    kokoro_bench_stage _b("f0n");
    if (out_n)
        *out_n = 0;
    if (!c->vp_loaded) {
        fprintf(stderr, "kokoro: F0Ntrain needs voice pack\n");
        return nullptr;
    }
    if (float* r = kokoro_kept(c, stage_name, out_n))
        return r;
    // 1. Run predictor → dur_enc_out + durations.
    int n_de = 0, n_dr = 0;
    float* de = kokoro_run_predictor(c, raw_ids, n_raw, "dur_enc_out", &n_de);
    if (!de)
        return nullptr;
    float* dr = kokoro_run_predictor(c, raw_ids, n_raw, "durations", &n_dr);
    if (!dr) {
        std::free(de);
        return nullptr;
    }

    const int D = (int)c->hp.hidden_dim + (int)c->hp.style_dim;
    const int L = n_dr;
    if (n_de != D * L) {
        fprintf(stderr, "kokoro: dur_enc/durations length mismatch %d vs %d*%d\n", n_de, D, L);
        std::free(de);
        std::free(dr);
        return nullptr;
    }

    // 2. CPU alignment (M6).
    std::vector<int> dur_int((size_t)L);
    for (int i = 0; i < L; i++)
        dur_int[i] = (int)dr[i];
    std::free(dr);
    int T_frames = 0;
    float* en = kokoro_align_repeat(de, D, L, dur_int.data(), &T_frames);
    std::free(de);
    if (!en || T_frames <= 0) {
        std::free(en);
        return nullptr;
    }

    if (std::strcmp(stage_name, "align_out") == 0) {
        if (out_n)
            *out_n = D * T_frames;
        return en;
    }

    // 3. Run F0/N graph.
    ggml_cgraph* gf = kokoro_build_graph_f0n(c, T_frames, n_raw);
    if (!gf) {
        std::free(en);
        return nullptr;
    }
    ggml_backend_sched_reset(c->sched);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
        fprintf(stderr, "kokoro: sched_alloc_graph failed for F0Ntrain\n");
        std::free(en);
        return nullptr;
    }
    ggml_tensor* in_en = ggml_graph_get_tensor(gf, "en");
    ggml_backend_tensor_set(in_en, en, 0, (size_t)D * T_frames * sizeof(float));
    std::free(en);

    if (core_sched_prof::compute(c->sched, gf, "kokoro") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "kokoro: F0Ntrain graph compute failed\n");
        return nullptr;
    }
    kokoro_keep(c, gf, {"f0_curve", "n_curve"});

    const char* tname = stage_name; // "f0_curve" or "n_curve" — names match graph
    ggml_tensor* out = ggml_graph_get_tensor(gf, tname);
    if (!out) {
        // dbg_* stages are opt-in (KOKORO_DEBUG_INTERMEDIATES=1); when
        // that's unset they're never tagged into the graph. Silently
        // return null so crispasr-diff can route them to SKIP rather
        // than flooding stderr in normal runs.
        if (std::strncmp(tname, "dbg_", 4) != 0)
            fprintf(stderr, "kokoro: F0Ntrain graph missing output '%s'\n", tname);
        return nullptr;
    }
    const size_t n_floats = (size_t)out->ne[0] * (size_t)out->ne[1];
    float* r = (float*)std::malloc(n_floats * sizeof(float));
    if (!r)
        return nullptr;
    ggml_backend_tensor_get(out, r, 0, n_floats * sizeof(float));
    if (out_n)
        *out_n = (int)n_floats;
    return r;
}

// ---------------------------------------------------------------------------
// M7a/M7b — Decoder body (F0_conv + N_conv + asr_res + encode + 4× decode)
//
// Reference: kokoro/istftnet.py Decoder.forward.
//   F0 = self.F0_conv(F0_curve.unsqueeze(1))    # Conv1d 1→1, k=3, s=2, pad=1
//   N  = self.N_conv(N_curve.unsqueeze(1))      # same
//   x  = cat([asr, F0, N], axis=1)              # (514, T_frames)
//   x  = self.encode(x, s_dec)                  # AdainResBlk1d 514→1024
//   asr_res = self.asr_res(asr)                 # Conv1d 512→64, k=1
//   for i in 0..3:
//       x = cat([x, asr_res, F0, N], axis=1)    # → (1090, T)
//       x = self.decode[i](x, s_dec)            # AdainResBlk1d, last has upsample=True
//
// Output dims:
//   dec_encode_out:    (1024, T_frames)
//   dec.decode[0..2]:  (1024, T_frames)
//   dec.decode[3]:     (512, 2*T_frames)        [upsample=True]
//
// All AdainResBlk1d in the decoder use s_dec (voice pack [0:128], NOT
// the predictor's [128:256]).
// ---------------------------------------------------------------------------

static ggml_cgraph* kokoro_build_graph_decoder_body(kokoro_context* c, int T_frames, int L_raw) {
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* ctx0 = ggml_init(ip);
    // Decoder body has no LSTMs, just convs+AdaIN+LeakyReLU. ~50 ops/block × 5 blocks
    // + a few cat/F0_conv/asr_res steps. 16k node budget is generous.
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 8192, false);

    // ---- Inputs (asr, F0_curve, N_curve from upstream stages) ----
    // asr ne=(D, T_frames) — duration-aligned text_enc_out
    ggml_tensor* asr_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int)c->hp.hidden_dim, T_frames);
    ggml_set_name(asr_in, "asr");
    ggml_set_input(asr_in);
    // F0_curve ne=(2*T_frames,) → unsqueeze to (1, 2*T_frames) before F0_conv
    ggml_tensor* f0_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, 2 * T_frames);
    ggml_set_name(f0_in, "f0");
    ggml_set_input(f0_in);
    ggml_tensor* n_in = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, 2 * T_frames);
    ggml_set_name(n_in, "n");
    ggml_set_input(n_in);

    ggml_tensor* style_dec = kokoro_voice_style_dec_view(ctx0, c, L_raw); // (128, 1)

    // ---- F0_conv / N_conv: Conv1d(1, 1, k=3, s=2, pad=1) ----
    auto small_conv1d = [&](ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, int s, int p) {
        // Input x ne=(1, 2T). Conv expects (T, C, 1) layout — we have (1, 2T) which IS (C=1, T=2T) in ggml,
        // but conv_1d wants (T, C). Transpose to (2T, 1).
        const int Tin = (int)x->ne[1];
        ggml_tensor* y = ggml_cont(ctx0, ggml_transpose(ctx0, x)); // (2T, 1)
        y = ggml_conv_1d(ctx0, w, y, s, p, /*d*/ 1);               // (Tout, 1, 1)
        const int Cout = (int)w->ne[2];
        ggml_tensor* b3 = ggml_reshape_3d(ctx0, b, 1, b->ne[0], 1);
        y = ggml_add(ctx0, y, b3);
        const int Tout = (int)y->ne[0];
        y = ggml_reshape_2d(ctx0, y, Tout, Cout);
        (void)Tin;
        return ggml_cont(ctx0, ggml_transpose(ctx0, y)); // (Cout, Tout)
    };
    ggml_tensor* F0_conv_w = require(c, "dec.F0_conv.weight");
    ggml_tensor* F0_conv_b = require(c, "dec.F0_conv.bias");
    ggml_tensor* N_conv_w = require(c, "dec.N_conv.weight");
    ggml_tensor* N_conv_b = require(c, "dec.N_conv.bias");
    ggml_tensor* F0_d = small_conv1d(f0_in, F0_conv_w, F0_conv_b, /*s*/ 2, /*p*/ 1); // (1, T_frames)
    ggml_tensor* N_d = small_conv1d(n_in, N_conv_w, N_conv_b, /*s*/ 2, /*p*/ 1);     // (1, T_frames)

    // ---- cat([asr, F0_d, N_d], axis=0) → (514, T_frames) ----
    ggml_tensor* x = ggml_concat(ctx0, asr_in, F0_d, /*dim=*/0);
    x = ggml_concat(ctx0, x, N_d, /*dim=*/0); // (514, T)

    // ---- encode: AdainResBlk1d(514→1024) ----
    auto load_decoder_resblk = [&](const char* prefix, bool has_pool) {
        struct W {
            ggml_tensor *a1w, *a1b, *a2w, *a2b, *c1w, *c1b, *c2w, *c2b, *poolw, *poolb, *sc;
        } w;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s.adain1.weight", prefix);
        w.a1w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.adain1.bias", prefix);
        w.a1b = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.adain2.weight", prefix);
        w.a2w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.adain2.bias", prefix);
        w.a2b = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.conv1.weight", prefix);
        w.c1w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.conv1.bias", prefix);
        w.c1b = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.conv2.weight", prefix);
        w.c2w = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.conv2.bias", prefix);
        w.c2b = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.conv1x1.weight", prefix);
        w.sc = require(c, buf);
        if (has_pool) {
            std::snprintf(buf, sizeof(buf), "%s.pool.weight", prefix);
            w.poolw = require(c, buf);
            std::snprintf(buf, sizeof(buf), "%s.pool.bias", prefix);
            w.poolb = require(c, buf);
        } else {
            w.poolw = w.poolb = nullptr;
        }
        return w;
    };

    {
        auto e = load_decoder_resblk("dec.encode", /*has_pool=*/false);
        x = kokoro_adain_resblk(ctx0, c->convs, x, style_dec, e.a1w, e.a1b, e.a2w, e.a2b, e.c1w, e.c1b, e.c2w, e.c2b,
                                /*pool*/ nullptr, nullptr, e.sc); // (1024, T)
    }
    ggml_tensor* dec_encode_out = ggml_cont(ctx0, x);
    ggml_set_name(dec_encode_out, "dec_encode_out");
    ggml_set_output(dec_encode_out);
    ggml_build_forward_expand(gf, dec_encode_out);

    // ---- asr_res: Conv1d(512→64, k=1) ----
    ggml_tensor* asr_res_w = require(c, "dec.asr_res.weight");
    ggml_tensor* asr_res_b = require(c, "dec.asr_res.bias");
    ggml_tensor* asr_res_out;
    {
        const int Tin = (int)asr_in->ne[1];
        ggml_tensor* y = ggml_cont(ctx0, ggml_transpose(ctx0, asr_in));  // (T, 512)
        y = ggml_conv_1d(ctx0, asr_res_w, y, /*s*/ 1, /*p*/ 0, /*d*/ 1); // (T, 64, 1)
        ggml_tensor* b3 = ggml_reshape_3d(ctx0, asr_res_b, 1, asr_res_b->ne[0], 1);
        y = ggml_add(ctx0, y, b3);
        y = ggml_reshape_2d(ctx0, y, Tin, 64);                  // (T, 64)
        asr_res_out = ggml_cont(ctx0, ggml_transpose(ctx0, y)); // (64, T)
    }

    // ---- 4× decode AdainResBlk1d, with cat([x, asr_res, F0_d, N_d]) before each ----
    x = dec_encode_out;
    for (int il = 0; il < 4; il++) {
        // cat → (1024 + 64 + 1 + 1, T) = (1090, T)
        ggml_tensor* xc = ggml_concat(ctx0, x, asr_res_out, /*dim=*/0); // (1088, T)
        xc = ggml_concat(ctx0, xc, F0_d, /*dim=*/0);
        xc = ggml_concat(ctx0, xc, N_d, /*dim=*/0); // (1090, T)

        char prefix[64];
        std::snprintf(prefix, sizeof(prefix), "dec.decode.%d", il);
        const bool has_pool = (il == 3);
        auto w = load_decoder_resblk(prefix, has_pool);
        x = kokoro_adain_resblk(ctx0, c->convs, xc, style_dec, w.a1w, w.a1b, w.a2w, w.a2b, w.c1w, w.c1b, w.c2w, w.c2b,
                                w.poolw, w.poolb, w.sc);
    }
    // After block 3 (upsample=True): x is (512, 2*T_frames).
    ggml_tensor* dec_decode_3_out = ggml_cont(ctx0, x);
    ggml_set_name(dec_decode_3_out, "dec_decode_3_out");
    ggml_set_output(dec_decode_3_out);
    ggml_build_forward_expand(gf, dec_decode_3_out);

    ggml_free(ctx0);
    return gf;
}

// Run the full preamble (BERT, predictor, alignment, F0Ntrain, text_enc) +
// decoder body, returning the named stage as malloc'd float[].
static float* kokoro_run_decoder_body(kokoro_context* c, const int32_t* raw_ids, int n_raw, const char* stage_name,
                                      int* out_n) {
    kokoro_bench_stage _b("decoder_body");
    if (out_n)
        *out_n = 0;
    if (!c->vp_loaded) {
        fprintf(stderr, "kokoro: decoder needs voice pack\n");
        return nullptr;
    }

    // 1. dur_enc_out + durations from predictor.
    int n_de = 0, n_dr = 0;
    float* de = kokoro_run_predictor(c, raw_ids, n_raw, "dur_enc_out", &n_de);
    if (!de)
        return nullptr;
    float* dr = kokoro_run_predictor(c, raw_ids, n_raw, "durations", &n_dr);
    if (!dr) {
        std::free(de);
        return nullptr;
    }
    const int L = n_dr;
    std::vector<int> dur_int((size_t)L);
    for (int i = 0; i < L; i++)
        dur_int[i] = (int)dr[i];
    std::free(dr);
    int T_frames = 0;
    const int D_en = (int)c->hp.hidden_dim + (int)c->hp.style_dim;
    float* en = kokoro_align_repeat(de, D_en, L, dur_int.data(), &T_frames);
    std::free(de);
    if (!en)
        return nullptr;

    // 2. F0/N curves from F0Ntrain (uses en internally — recompute here for simplicity).
    int n_f = 0, n_nc = 0;
    float* f0 = kokoro_run_f0n(c, raw_ids, n_raw, "f0_curve", &n_f);
    if (!f0) {
        std::free(en);
        return nullptr;
    }
    float* nc = kokoro_run_f0n(c, raw_ids, n_raw, "n_curve", &n_nc);
    if (!nc) {
        std::free(en);
        std::free(f0);
        return nullptr;
    }

    // 3. text_enc_out, then duration-align to asr.
    int n_te = 0;
    float* te = kokoro_run_text_enc(c, raw_ids, n_raw, "text_enc_out", &n_te);
    if (!te) {
        std::free(en);
        std::free(f0);
        std::free(nc);
        return nullptr;
    }
    int T_frames_asr = 0;
    const int D_asr = (int)c->hp.hidden_dim;
    float* asr = kokoro_align_repeat(te, D_asr, L, dur_int.data(), &T_frames_asr);
    std::free(te);
    if (!asr || T_frames_asr != T_frames) {
        fprintf(stderr, "kokoro: T_frames mismatch (%d != %d)\n", T_frames_asr, T_frames);
        std::free(asr);
        std::free(en);
        std::free(f0);
        std::free(nc);
        return nullptr;
    }
    std::free(en); // not directly used by decoder body — F0Ntrain consumed it already

    // 4. Build + run decoder-body graph.
    ggml_cgraph* gf = kokoro_build_graph_decoder_body(c, T_frames, n_raw);
    if (!gf) {
        std::free(asr);
        std::free(f0);
        std::free(nc);
        return nullptr;
    }
    ggml_backend_sched_reset(c->sched);
    if (!ggml_backend_sched_alloc_graph(c->sched, gf)) {
        fprintf(stderr, "kokoro: sched_alloc_graph failed for decoder body\n");
        std::free(asr);
        std::free(f0);
        std::free(nc);
        return nullptr;
    }
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "asr"), asr, 0, (size_t)D_asr * T_frames * sizeof(float));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "f0"), f0, 0, (size_t)2 * T_frames * sizeof(float));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "n"), nc, 0, (size_t)2 * T_frames * sizeof(float));
    std::free(asr);
    std::free(f0);
    std::free(nc);

    if (core_sched_prof::compute(c->sched, gf, "kokoro") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "kokoro: decoder-body graph compute failed\n");
        return nullptr;
    }

    ggml_tensor* out = ggml_graph_get_tensor(gf, stage_name);
    if (!out) {
        fprintf(stderr, "kokoro: decoder-body graph missing output '%s'\n", stage_name);
        return nullptr;
    }
    const size_t n_floats = (size_t)out->ne[0] * (size_t)out->ne[1];
    float* r = (float*)std::malloc(n_floats * sizeof(float));
    if (!r)
        return nullptr;
    ggml_backend_tensor_get(out, r, 0, n_floats * sizeof(float));
    if (out_n)
        *out_n = (int)n_floats;
    return r;
}

// ---------------------------------------------------------------------------
// M7c — Generator (iSTFTNet)
//
// Reference: kokoro/istftnet.py Generator + AdaINResBlock1 + SineGen +
// SourceModuleHnNSF + TorchSTFT.
//
// Forward at synth time:
//   x = dec_decode_3_out                 (512, 2*T_frames)   from M7b
//   F0_curve = pred.F0_proj output        (1, 2*T_frames)    from M5b
//   s_dec  = voice.pack[:, :128]          (128, 1)
//
//   # CPU-side (pre-built before graph), uses random noise + STFT:
//   f0_up = repeat-300×(F0_curve)        (600*T_frames,)
//   har_source = m_source(SineGen(f0_up))(600*T_frames,)
//   har_spec, har_phase = STFT(har_source, n_fft=20, hop=5, hann periodic, center=True)
//   har = cat(har_spec, har_phase, dim=0) (22, T_har) where T_har = 120*T_frames + 1
//
//   for i in 0..1:
//       x = LeakyReLU(0.1)(x)
//       x_source = noise_convs[i](har)                    # k=12 s=6 (i=0); k=1 (i=1)
//       x_source = noise_res[i](x_source, s_dec)           # AdaINResBlock1 with Snake-α
//       x = ups[i](x)                                       # ConvTranspose1d
//       if i == 1: x = reflection_pad(x, (1, 0))           # left-pad 1
//       x = x + x_source
//       x = mean_j(resblocks[i*3+j](x, s_dec) for j in 0..2)
//   x = LeakyReLU(0.01)(x)                                  # default slope, NOT 0.1!
//   x = conv_post(x)                                        # Conv1d 128→22, k=7, p=3
//   spec  = exp(x[:11, :])                                  # NOT raw mag
//   phase = sin(x[11:, :])                                  # NOT raw phase
//
// All Generator AdaINResBlock1 (note capital B!) use Snake-α activation:
//   y = x + (1/α) * sin²(α*x)   with per-channel α (1, C, 1) F16, init=1.
// This is *different* from the predictor / decoder-body's `kokoro_adain_resblk`
// which uses LeakyReLU(0.2).
// ---------------------------------------------------------------------------

// Snake-α activation. Thin alias to core_act::snake_alpha — see that
// header for the (1, C, 1) layout convention and Metal-typing notes.
static inline ggml_tensor* kokoro_snake1d(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* x,
                                          ggml_tensor* alpha) {
    if (convs.on_cpu)
        return core_cpu_snake::snake_alpha(ctx, x, alpha);
    return core_act::snake_alpha(ctx, x, alpha);
}

// AdaINResBlock1 (NOTE the capital "B" — this is the Generator's class, not
// the predictor/decoder-body's `kokoro_adain_resblk`).
// 3 sub-blocks (j=0..2) looping over `dilations` for the convs1; convs2
// always uses dilation=1. All convs use kernel_size=K with same-padding.
struct kokoro_resblock1_w {
    int K = 0;
    int dilations[3] = {1, 3, 5};
    ggml_tensor* a1w[3] = {};
    ggml_tensor* a1b[3] = {};
    ggml_tensor* a2w[3] = {};
    ggml_tensor* a2b[3] = {};
    ggml_tensor* alpha1[3] = {};
    ggml_tensor* alpha2[3] = {};
    ggml_tensor* c1w[3] = {};
    ggml_tensor* c1b[3] = {};
    ggml_tensor* c2w[3] = {};
    ggml_tensor* c2b[3] = {};
};

static void kokoro_load_resblock1(const kokoro_context* c, kokoro_resblock1_w& w, const char* prefix, int K,
                                  const int dilations[3]) {
    char buf[128];
    w.K = K;
    for (int j = 0; j < 3; j++)
        w.dilations[j] = dilations[j];
    for (int j = 0; j < 3; j++) {
        std::snprintf(buf, sizeof(buf), "%s.adain1.%d.weight", prefix, j);
        w.a1w[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.adain1.%d.bias", prefix, j);
        w.a1b[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.adain2.%d.weight", prefix, j);
        w.a2w[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.adain2.%d.bias", prefix, j);
        w.a2b[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.alpha1.%d", prefix, j);
        w.alpha1[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.alpha2.%d", prefix, j);
        w.alpha2[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.convs1.%d.weight", prefix, j);
        w.c1w[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.convs1.%d.bias", prefix, j);
        w.c1b[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.convs2.%d.weight", prefix, j);
        w.c2w[j] = require(c, buf);
        std::snprintf(buf, sizeof(buf), "%s.convs2.%d.bias", prefix, j);
        w.c2b[j] = require(c, buf);
    }
}

// Conv1d helper used by AdaINResBlock1: kernel size K, dilation d, same-padding.
// in: (Cin, T) F32. w: ne=(K, Cin, Cout) F16. b: ne=(Cout,) F32.
// Returns (Cout, T) F32.
static inline ggml_tensor* kokoro_conv1d_kd(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* in,
                                            ggml_tensor* w, ggml_tensor* b, int K, int d) {
    const int Tin = (int)in->ne[1];
    const int Cout = (int)w->ne[2];
    const int p = d * (K - 1) / 2; // same-padding for stride=1
    if (convs.on_cpu)
        return convs.conv1d(ctx, in, w, b, p, d);
    ggml_tensor* y = ggml_cont(ctx, ggml_transpose(ctx, in)); // (T, Cin)
    y = ggml_conv_1d(ctx, w, y, /*s*/ 1, p, d);               // (T, Cout, 1)
    if (b) {
        ggml_tensor* b3 = ggml_reshape_3d(ctx, b, 1, b->ne[0], 1);
        y = ggml_add(ctx, y, b3);
    }
    y = ggml_reshape_2d(ctx, y, Tin, Cout);        // (T, Cout)
    return ggml_cont(ctx, ggml_transpose(ctx, y)); // (Cout, T)
}

static inline ggml_tensor* kokoro_resblock1_forward(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs,
                                                    ggml_tensor* x, ggml_tensor* style, const kokoro_resblock1_w& w) {
    for (int j = 0; j < 3; j++) {
        ggml_tensor* xt = kokoro_adain1d(ctx, convs, x, style, w.a1w[j], w.a1b[j]);
        xt = kokoro_snake1d(ctx, convs, xt, w.alpha1[j]);
        xt = kokoro_conv1d_kd(ctx, convs, xt, w.c1w[j], w.c1b[j], w.K, w.dilations[j]);
        xt = kokoro_adain1d(ctx, convs, xt, style, w.a2w[j], w.a2b[j]);
        xt = kokoro_snake1d(ctx, convs, xt, w.alpha2[j]);
        xt = kokoro_conv1d_kd(ctx, convs, xt, w.c2w[j], w.c2b[j], w.K, /*d=*/1);
        x = ggml_add(ctx, x, xt); // in the place of x
    }
    return x;
}

// PyTorch ConvTranspose1d wrapper: tiles on a CPU that has them, which need no memory
// besides the result; decomposed mul_mat + col2im_1d when w_perm is available, otherwise falls back to ggml_conv_transpose_1d with
// manual symmetric crop.
//
// in: (Cin, T) F32. w: ne=(K, Cout, Cin) F16. b: ne=(Cout,) F32.
// w_perm: ne=(Cin, K*Cout) F32 or nullptr.
// Returns (Cout, T_out) F32.
static inline ggml_tensor* kokoro_convt1d_pad(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* in,
                                              ggml_tensor* w, ggml_tensor* w_perm, ggml_tensor* b, int stride,
                                              int pad) {
    if (convs.can_transpose(w, stride))
        return convs.conv_transpose_1d(ctx, in, w, b, stride, pad, pad);
    if (w_perm) {
        const int K = (int)w->ne[0];
        return core_convt::convt1d_decomp(ctx, in, w_perm, b, stride, K, pad, pad);
    }
    // Old path — stable, works on CPU without the col2im op.
    const int Cout = (int)w->ne[1];
    ggml_tensor* xT = ggml_cont(ctx, ggml_transpose(ctx, in));         // (T, Cin)
    ggml_tensor* y = ggml_conv_transpose_1d(ctx, w, xT, stride, 0, 1); // (T_unpad, Cout, 1, 1)
    const int T_unpad = (int)y->ne[0];
    const int T_out = T_unpad - 2 * pad;
    y = ggml_reshape_2d(ctx, y, T_unpad, Cout); // (T_unpad, Cout)
    if (pad > 0) {
        // Slice [pad : pad + T_out] along the time (ne[0]) axis.
        y = ggml_view_2d(ctx, y, T_out, Cout, (size_t)T_unpad * sizeof(float), (size_t)pad * sizeof(float));
        y = ggml_cont(ctx, y); // (T_out, Cout)
    }
    ggml_tensor* yT = ggml_cont(ctx, ggml_transpose(ctx, y)); // (Cout, T_out)
    if (b)
        yT = ggml_add(ctx, yT, b); // bias broadcasts on T
    return yT;
}

// Conv1d helper for noise_convs[i]. Different from kokoro_conv1d_kd in that K
// and stride may be non-trivial (k=12,s=6 for noise_convs[0]; k=1,s=1 for
// noise_convs[1]). Does PyTorch-style same-output handling via explicit
// padding param.
static inline ggml_tensor* kokoro_conv1d_ks(ggml_context* ctx, core_cpu_conv1d::PackedConvs& convs, ggml_tensor* in,
                                            ggml_tensor* w, ggml_tensor* b, int s, int p) {
    if (convs.on_cpu && s == 1)
        return convs.conv1d(ctx, in, w, b, p);
    const int Cout = (int)w->ne[2];
    ggml_tensor* y = ggml_cont(ctx, ggml_transpose(ctx, in)); // (T, Cin)
    y = ggml_conv_1d(ctx, w, y, s, p, /*d*/ 1);               // (T_out, Cout, 1)
    if (b) {
        ggml_tensor* b3 = ggml_reshape_3d(ctx, b, 1, b->ne[0], 1);
        y = ggml_add(ctx, y, b3);
    }
    const int Tout = (int)y->ne[0];
    y = ggml_reshape_2d(ctx, y, Tout, Cout);
    return ggml_cont(ctx, ggml_transpose(ctx, y)); // (Cout, T_out)
}

// ---------------------------------------------------------------------------
// CPU-side: produce `har` (22, T_har) from f0_curve via SineGen + l_linear +
// tanh + STFT. Has random noise (rand_ini, randn_like) so MUST be CPU.
//
// Reference: istftnet.py SineGen._f02sine + SourceModuleHnNSF.forward +
// TorchSTFT.transform.
//
//   upsample_scale = 300 (= 10 * 6 * 5 from upsample_rates [10, 6] * hop 5)
//   harmonic_num = 8, dim = 9, sample_rate = 24000
//   sine_amp = 0.1, noise_std = 0.003, voiced_threshold = 10
//   n_fft = 20, hop = 5, hann periodic, center=True
//
// Output T_har = (L_high - n_fft + n_fft) / hop + 1 = L_high/hop + 1
//              = 600*T_frames/5 + 1 = 120*T_frames + 1.
// ---------------------------------------------------------------------------

static const float kKokoroTwoPi = 6.283185307179586f;

} // namespace

// ---- Test hooks for Kokoro CPU parallelization (#Rule 4 & A/B) ----
namespace kokoro_test {

static void f0_upsample(const float* f0_curve, int L_low, int upsample_scale, float* f0_up, int n_threads) {
    const char* env_serial = std::getenv("CRISPASR_KOKORO_SERIAL");
    const bool force_serial = (env_serial && env_serial[0] == '1');
    if (force_serial || L_low <= 4) {
        for (int i = 0; i < L_low; i++) {
            const float v = f0_curve[i];
            for (int j = 0; j < upsample_scale; j++)
                f0_up[(size_t)i * upsample_scale + j] = v;
        }
    } else {
        core_parallel::for_each_chunk_work(L_low, n_threads, upsample_scale, 65536, [&](int i_start, int i_end) {
            for (int i = i_start; i < i_end; i++) {
                const float v = f0_curve[i];
                for (int j = 0; j < upsample_scale; j++)
                    f0_up[(size_t)i * upsample_scale + j] = v;
            }
        });
    }
}

static void make_har_dft(const float* padded, int hop, int n_fft, int n_bins, float* har, int T_har, int n_threads) {
    // Hann periodic: w[n] = 0.5 - 0.5 cos(2π n / N).
    std::vector<float> hann((size_t)n_fft);
    for (int n = 0; n < n_fft; n++)
        hann[n] = 0.5f - 0.5f * std::cos(kKokoroTwoPi * (float)n / (float)n_fft);

    // Direct DFT (n_fft=20 makes 20² = 400 ops/frame trivial).
    // Pre-compute twiddles cos/sin for k in 0..n_bins-1, n in 0..n_fft-1.
    std::vector<float> tw_cos((size_t)n_bins * n_fft);
    std::vector<float> tw_sin((size_t)n_bins * n_fft);
    for (int k = 0; k < n_bins; k++) {
        for (int n = 0; n < n_fft; n++) {
            float ang = -kKokoroTwoPi * (float)k * (float)n / (float)n_fft;
            tw_cos[(size_t)k * n_fft + n] = std::cos(ang);
            tw_sin[(size_t)k * n_fft + n] = std::sin(ang);
        }
    }

    const char* env_serial = std::getenv("CRISPASR_KOKORO_SERIAL");
    const bool force_serial = (env_serial && env_serial[0] == '1');

    if (force_serial || T_har <= 16) {
        for (int frame = 0; frame < T_har; frame++) {
            const int t0 = frame * hop;
            for (int k = 0; k < n_bins; k++) {
                float re = 0.0f, im = 0.0f;
                const float* tc = &tw_cos[(size_t)k * n_fft];
                const float* ts = &tw_sin[(size_t)k * n_fft];
                for (int n = 0; n < n_fft; n++) {
                    const float xn = padded[t0 + n] * hann[n];
                    re += xn * tc[n];
                    im += xn * ts[n];
                }
                const float mag = std::sqrt(re * re + im * im);
                const float ph = std::atan2(im, re);
                // (22, T_har) channel-major: element (c, t) at offset c + t*22.
                har[(size_t)frame * 22 + k] = mag;
                har[(size_t)frame * 22 + n_bins + k] = ph;
            }
        }
    } else {
        core_parallel::for_each_chunk_work(T_har, n_threads, (uint64_t)n_fft * n_bins * 4, 65536,
                                           [&](int f_start, int f_end) {
                                               for (int frame = f_start; frame < f_end; frame++) {
                                                   const int t0 = frame * hop;
                                                   for (int k = 0; k < n_bins; k++) {
                                                       float re = 0.0f, im = 0.0f;
                                                       const float* tc = &tw_cos[(size_t)k * n_fft];
                                                       const float* ts = &tw_sin[(size_t)k * n_fft];
                                                       for (int n = 0; n < n_fft; n++) {
                                                           const float xn = padded[t0 + n] * hann[n];
                                                           re += xn * tc[n];
                                                           im += xn * ts[n];
                                                       }
                                                       const float mag = std::sqrt(re * re + im * im);
                                                       const float ph = std::atan2(im, re);
                                                       har[(size_t)frame * 22 + k] = mag;
                                                       har[(size_t)frame * 22 + n_bins + k] = ph;
                                                   }
                                               }
                                           });
    }
}

// Preserve the existing model-free hooks; both call the production helpers.
void test_f0_upsample(const float* f0_curve, int L_low, int upsample_scale, float* f0_up) {
    f0_upsample(f0_curve, L_low, upsample_scale, f0_up, 0);
}
void test_make_har_dft(const float* padded, int hop, int n_fft, int n_bins, float* har, int T_har) {
    make_har_dft(padded, hop, n_fft, n_bins, har, T_har, 0);
}

} // namespace kokoro_test

namespace {

static float* kokoro_make_har(const kokoro_context* c, const float* f0_curve, int T_frames, int* out_T_har,
                              std::mt19937& rng) {
    const int upsample_scale = 300; // prod(upsample_rates) * hop
    const int harmonic_num = 8;
    const int dim = harmonic_num + 1; // 9
    const int sample_rate = 24000;
    const float sine_amp = 0.1f;
    const float noise_std = 0.003f;
    const float voiced_threshold = 10.0f;
    const int n_fft = 20;
    const int hop = 5;
    const int n_bins = n_fft / 2 + 1; // 11

    const int L_low = 2 * T_frames;
    const int L_high = upsample_scale * L_low;

    // ---- f0_upsamp: nn.Upsample(scale_factor=300) → default mode='nearest'.
    // Each f0 sample is repeated upsample_scale times.
    const char* env_serial = std::getenv("CRISPASR_KOKORO_SERIAL");
    const bool force_serial = (env_serial && env_serial[0] == '1');

    std::vector<float> f0_up((size_t)L_high);
    kokoro_test::f0_upsample(f0_curve, L_low, upsample_scale, f0_up.data(), c->n_threads);

    // ---- SineGen._f02sine ----
    // 1. fn[t, k] = f0[t] * (k+1)
    // 2. rad[t, k] = (fn[t, k] / sr) mod 1
    // 3. rand_ini at t=0 for k>=1
    // 4. Downsample rad by 1/upsample_scale (linear interp, align_corners=False)
    // 5. cumsum * 2π → phase_low
    // 6. Upsample phase_low * upsample_scale by upsample_scale (linear)
    // 7. sin(phase) * sine_amp = sines
    std::vector<float> rad((size_t)L_high * dim);
    if (force_serial || L_high <= 256) {
        for (int t = 0; t < L_high; t++) {
            const float fv = f0_up[t];
            for (int k = 0; k < dim; k++) {
                float fn = fv * (float)(k + 1);
                float r = fn / (float)sample_rate;
                r = r - std::floor(r);
                rad[(size_t)t * dim + k] = r;
            }
        }
    } else {
        core_parallel::for_each_chunk_work(L_high, c->n_threads, (uint64_t)dim * 8, 65536, [&](int t_start, int t_end) {
            for (int t = t_start; t < t_end; t++) {
                const float fv = f0_up[t];
                for (int k = 0; k < dim; k++) {
                    float fn = fv * (float)(k + 1);
                    float r = fn / (float)sample_rate;
                    r = r - std::floor(r);
                    rad[(size_t)t * dim + k] = r;
                }
            }
        });
    }
    // rand_ini: per-(B, dim) noise, B=1; entry at [0] zeroed; only first time step gets noise.
    std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
    std::vector<float> rand_ini((size_t)dim, 0.0f);
    for (int k = 1; k < dim; k++)
        rand_ini[k] = uni01(rng);
    for (int k = 0; k < dim; k++)
        rad[(size_t)0 * dim + k] += rand_ini[k];

    // Downsample rad (L_high → L_low). PyTorch F.interpolate(linear, align_corners=False):
    //   src_idx = (dst + 0.5) * scale - 0.5    (with scale = L_high / L_low = upsample_scale)
    std::vector<float> rad_low((size_t)L_low * dim);
    for (int j = 0; j < L_low; j++) {
        float src_idx = ((float)j + 0.5f) * (float)upsample_scale - 0.5f;
        float clamped = std::max(0.0f, std::min((float)(L_high - 1), src_idx));
        int i0 = (int)std::floor(clamped);
        int i1 = std::min(i0 + 1, L_high - 1);
        float frac = clamped - (float)i0;
        for (int k = 0; k < dim; k++) {
            float v0 = rad[(size_t)i0 * dim + k];
            float v1 = rad[(size_t)i1 * dim + k];
            rad_low[(size_t)j * dim + k] = v0 * (1.0f - frac) + v1 * frac;
        }
    }
    // cumsum * 2π
    std::vector<float> phase_low((size_t)L_low * dim);
    for (int k = 0; k < dim; k++) {
        float acc = 0.0f;
        for (int t = 0; t < L_low; t++) {
            acc += rad_low[(size_t)t * dim + k];
            phase_low[(size_t)t * dim + k] = acc * kKokoroTwoPi;
        }
    }
    // Upsample phase_low * upsample_scale (L_low → L_high), linear interp.
    std::vector<float> sines((size_t)L_high * dim);
    if (force_serial || L_high <= 256) {
        for (int t = 0; t < L_high; t++) {
            float src_idx = ((float)t + 0.5f) / (float)upsample_scale - 0.5f;
            float clamped = std::max(0.0f, std::min((float)(L_low - 1), src_idx));
            int i0 = (int)std::floor(clamped);
            int i1 = std::min(i0 + 1, L_low - 1);
            float frac = clamped - (float)i0;
            for (int k = 0; k < dim; k++) {
                float v0 = phase_low[(size_t)i0 * dim + k] * (float)upsample_scale;
                float v1 = phase_low[(size_t)i1 * dim + k] * (float)upsample_scale;
                float ph = v0 * (1.0f - frac) + v1 * frac;
                sines[(size_t)t * dim + k] = std::sin(ph) * sine_amp;
            }
        }
    } else {
        core_parallel::for_each_chunk_work(L_high, c->n_threads, (uint64_t)dim * 8, 65536, [&](int t_start, int t_end) {
            for (int t = t_start; t < t_end; t++) {
                float src_idx = ((float)t + 0.5f) / (float)upsample_scale - 0.5f;
                float clamped = std::max(0.0f, std::min((float)(L_low - 1), src_idx));
                int i0 = (int)std::floor(clamped);
                int i1 = std::min(i0 + 1, L_low - 1);
                float frac = clamped - (float)i0;
                for (int k = 0; k < dim; k++) {
                    float v0 = phase_low[(size_t)i0 * dim + k] * (float)upsample_scale;
                    float v1 = phase_low[(size_t)i1 * dim + k] * (float)upsample_scale;
                    float ph = v0 * (1.0f - frac) + v1 * frac;
                    sines[(size_t)t * dim + k] = std::sin(ph) * sine_amp;
                }
            }
        });
    }

    // uv mask + noise + apply.
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> sine_waves((size_t)L_high * dim);
    for (int t = 0; t < L_high; t++) {
        const float uv = (f0_up[t] > voiced_threshold) ? 1.0f : 0.0f;
        const float noise_a = uv * noise_std + (1.0f - uv) * sine_amp / 3.0f;
        for (int k = 0; k < dim; k++) {
            float n = noise_a * norm(rng);
            sine_waves[(size_t)t * dim + k] = sines[(size_t)t * dim + k] * uv + n;
        }
    }

    // ---- m_source: l_linear (9 → 1) + tanh ----
    // weight ne=(9, 1) F16; bias ne=(1,) F32.
    ggml_tensor* lw = require(c, "dec.gen.m_source.weight");
    ggml_tensor* lb = require(c, "dec.gen.m_source.bias");
    if (!lw || !lb)
        return nullptr;
    std::vector<uint16_t> w_f16((size_t)dim);
    std::vector<float> w_f32((size_t)dim);
    ggml_backend_tensor_get(lw, w_f16.data(), 0, (size_t)dim * sizeof(uint16_t));
    ggml_fp16_to_fp32_row((const ggml_fp16_t*)w_f16.data(), w_f32.data(), dim);
    float bias_v = 0.0f;
    ggml_backend_tensor_get(lb, &bias_v, 0, sizeof(float));

    std::vector<float> har_source((size_t)L_high);
    if (force_serial || L_high <= 256) {
        for (int t = 0; t < L_high; t++) {
            float s = bias_v;
            for (int k = 0; k < dim; k++)
                s += sine_waves[(size_t)t * dim + k] * w_f32[k];
            har_source[t] = std::tanh(s);
        }
    } else {
        core_parallel::for_each_chunk_work(L_high, c->n_threads, (uint64_t)dim * 8, 65536, [&](int t_start, int t_end) {
            for (int t = t_start; t < t_end; t++) {
                float s = bias_v;
                for (int k = 0; k < dim; k++)
                    s += sine_waves[(size_t)t * dim + k] * w_f32[k];
                har_source[t] = std::tanh(s);
            }
        });
    }

    // ---- STFT (n_fft=20, hop=5, hann periodic, center=True, pad_mode=reflect) ----
    const int pad_n = n_fft / 2; // 10
    const int L_pad = L_high + 2 * pad_n;
    std::vector<float> padded((size_t)L_pad);
    for (int t = 0; t < L_high; t++)
        padded[t + pad_n] = har_source[t];
    // PyTorch reflect: 'b a | a b c ... y z | z y' actually non-replicated:
    //   padded[pad - 1 - i] = signal[i + 1]   for i in [0, pad-1]
    //   padded[pad + L + i] = signal[L - 2 - i]
    for (int i = 0; i < pad_n; i++) {
        if (i + 1 < L_high)
            padded[pad_n - 1 - i] = har_source[i + 1];
        if (L_high - 2 - i >= 0)
            padded[pad_n + L_high + i] = har_source[L_high - 2 - i];
    }

    const int T_har = L_high / hop + 1;
    float* har = (float*)std::malloc((size_t)22 * T_har * sizeof(float));
    if (!har)
        return nullptr;
    kokoro_test::make_har_dft(padded.data(), hop, n_fft, n_bins, har, T_har, c->n_threads);
    if (out_T_har)
        *out_T_har = T_har;
    return har;
}

// ---------------------------------------------------------------------------
// Generator graph builder.
//
// Inputs (graph-level):
//   "x_in"   ne=(512, 2*T_frames) F32  — dec_decode_3_out
//   "har"    ne=(22,  T_har)      F32  — pre-computed CPU-side
// Style is baked from the voice pack (decoder half).
//
// Outputs:
//   "gen_pre_post_out"  ne=(128, T_har)  — last leaky_relu output, before conv_post
//   "mag"               ne=(11, T_har)   — exp(x[:11]) after conv_post
//   "phase"             ne=(11, T_har)   — sin(x[11:]) after conv_post
// ---------------------------------------------------------------------------

static ggml_cgraph* kokoro_build_graph_generator(kokoro_context* c, int T_frames, int T_har, int L_raw) {
    // Only here: the generator adds the predictor's pitch up over the whole text, which turns its last bits into a phase.
    c->convs.fast = true;
    ggml_init_params ip = {c->compute_meta.size(), c->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* ctx0 = ggml_init(ip);
    // Each AdaINResBlock1 has 3 sub-blocks × ~14 ops (adain ×2 + snake ×2 + conv ×2 + add).
    // 8 such blocks (2 noise_res + 6 resblocks). Plus 2 ups, 2 noise_convs, conv_post.
    // Roughly 8*40 + 6*30 + 60 = 600 ops, comfortably within 32k.
    ggml_cgraph* gf = ggml_new_graph_custom(ctx0, 8192, false);

    const int C_gen = (int)c->hp.istft_init_ch;
    ggml_tensor* x = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, C_gen, 2 * T_frames);
    ggml_set_name(x, "x_in");
    ggml_set_input(x);

    ggml_tensor* har = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 22, T_har);
    ggml_set_name(har, "har");
    ggml_set_input(har);

    ggml_tensor* style = kokoro_voice_style_dec_view(ctx0, c, L_raw); // (128, 1)

    // Load all generator weights up-front.
    ggml_tensor* ups0_w = require(c, "dec.gen.ups.0.weight");
    ggml_tensor* ups0_b = require(c, "dec.gen.ups.0.bias");
    ggml_tensor* ups1_w = require(c, "dec.gen.ups.1.weight");
    ggml_tensor* ups1_b = require(c, "dec.gen.ups.1.bias");
    ggml_tensor* nc0_w = require(c, "dec.gen.noise_convs.0.weight");
    ggml_tensor* nc0_b = require(c, "dec.gen.noise_convs.0.bias");
    ggml_tensor* nc1_w = require(c, "dec.gen.noise_convs.1.weight");
    ggml_tensor* nc1_b = require(c, "dec.gen.noise_convs.1.bias");
    ggml_tensor* cp_w = require(c, "dec.gen.conv_post.weight");
    ggml_tensor* cp_b = require(c, "dec.gen.conv_post.bias");

    const int dilations[3] = {1, 3, 5};
    auto resblock_kernel = [&](const char* prefix, int fallback_k) -> int {
        char nm[96];
        std::snprintf(nm, sizeof(nm), "%s.convs1.0.weight", prefix);
        auto it = c->tensors.find(nm);
        ggml_tensor* w = (it != c->tensors.end()) ? it->second : nullptr;
        return (w && w->ne[0] > 0) ? (int)w->ne[0] : fallback_k;
    };
    kokoro_resblock1_w noise_res0, noise_res1;
    kokoro_load_resblock1(c, noise_res0, "dec.gen.noise_res.0", resblock_kernel("dec.gen.noise_res.0", 7), dilations);
    kokoro_load_resblock1(c, noise_res1, "dec.gen.noise_res.1", resblock_kernel("dec.gen.noise_res.1", 11), dilations);
    const int n_rb = c->hp.istft_resblock_kernel_sizes.empty() ? 3 : (int)c->hp.istft_resblock_kernel_sizes.size();
    std::vector<kokoro_resblock1_w> resblocks((size_t)(2 * n_rb));
    const int default_rb_K[3] = {3, 7, 11};
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < n_rb; j++) {
            char prefix[64];
            std::snprintf(prefix, sizeof(prefix), "dec.gen.resblocks.%d", i * n_rb + j);
            const int k = (j < (int)c->hp.istft_resblock_kernel_sizes.size())
                              ? (int)c->hp.istft_resblock_kernel_sizes[(size_t)j]
                              : default_rb_K[j % 3];
            kokoro_load_resblock1(c, resblocks[(size_t)(i * n_rb + j)], prefix, resblock_kernel(prefix, k), dilations);
        }
    }

    // x_source[i] = noise_res[i](noise_convs[i](har), s_dec). The longer one comes before everything else: the sums below
    // take its place in memory, and with that at the bottom no gaps are left between the large tensors of the last stage.
    ggml_tensor* x_source[2];
    // k=1, s=1, p=0
    x_source[1] = kokoro_conv1d_ks(ctx0, c->convs, har, nc1_w, nc1_b, /*s*/ 1, /*p*/ 0);
    x_source[1] = kokoro_resblock1_forward(ctx0, c->convs, x_source[1], style, noise_res1);
    ggml_build_forward_expand(gf, x_source[1]);
    // k=12, s=6, p=(s+1)/2=3
    x_source[0] = kokoro_conv1d_ks(ctx0, c->convs, har, nc0_w, nc0_b, /*s*/ 6, /*p*/ 3);
    x_source[0] = kokoro_resblock1_forward(ctx0, c->convs, x_source[0], style, noise_res0);
    ggml_build_forward_expand(gf, x_source[0]);

    // ---- Upsample loop ----
    for (int i = 0; i < 2; i++) {
        // x = LeakyReLU(0.1)(x)
        x = ggml_leaky_relu(ctx0, x, /*slope=*/0.1f, /*inplace=*/false);

        // x = ups[i](x)  with PyTorch padding handled via post-crop
        if (i == 0) {
            // k=20, s=10, p=(k-s)/2 = 5
            x = kokoro_convt1d_pad(ctx0, c->convs, x, ups0_w, c->ups_w_perm[0], ups0_b, /*s*/ 10, /*p*/ 5);
        } else {
            // k=12, s=6, p=(k-s)/2 = 3
            x = kokoro_convt1d_pad(ctx0, c->convs, x, ups1_w, c->ups_w_perm[1], ups1_b, /*s*/ 6, /*p*/ 3);
        }

        // Last upsample: reflection_pad((1, 0)), which puts frame 1 in front of frame 0: (C, T+1).
        if (i == 1)
            x = ggml_concat(ctx0, ggml_view_2d(ctx0, x, x->ne[0], 1, x->nb[1], x->nb[1]), x, 1);

        x = ggml_add(ctx0, x_source[i], x);

        // Average of n_rb resblocks at indices i*n_rb + 0..n_rb-1.
        ggml_tensor* xs = nullptr;
        for (int j = 0; j < n_rb; j++) {
            ggml_tensor* xj = kokoro_resblock1_forward(ctx0, c->convs, x, style, resblocks[(size_t)(i * n_rb + j)]);
            xs = (xs == nullptr) ? xj : ggml_add(ctx0, xs, xj);
        }
        x = ggml_scale(ctx0, xs, 1.0f / (float)n_rb);
    }

    // x = LeakyReLU(0.01)(x)  — default PyTorch slope, NOT 0.1.
    x = ggml_leaky_relu(ctx0, x, /*slope=*/0.01f, /*inplace=*/false);
    ggml_tensor* gen_pre_post = ggml_cont(ctx0, x);
    ggml_set_name(gen_pre_post, "gen_pre_post_out");
    ggml_set_output(gen_pre_post);
    ggml_build_forward_expand(gf, gen_pre_post);

    // conv_post: Conv1d(128, 22, k=7, p=3). Same-padding output length = T_har.
    x = kokoro_conv1d_ks(ctx0, c->convs, gen_pre_post, cp_w, cp_b, /*s*/ 1, /*p*/ 3); // (22, T_har)

    // Split (22, T_har) along ne[0]: rows 0..10 = mag-side, 11..21 = phase-side.
    // View along ne[0] is non-contiguous (stride between rows mismatches ne[0]),
    // so cont after the view to give exp/sin a clean buffer.
    ggml_tensor* mag_view = ggml_view_2d(ctx0, x, 11, T_har, x->nb[1], 0);
    ggml_tensor* mag_in = ggml_cont(ctx0, mag_view);
    ggml_tensor* mag = ggml_exp(ctx0, mag_in);
    ggml_set_name(mag, "mag");
    ggml_set_output(mag);
    ggml_build_forward_expand(gf, mag);

    ggml_tensor* phase_view = ggml_view_2d(ctx0, x, 11, T_har, x->nb[1], (size_t)11 * sizeof(float));
    ggml_tensor* phase_in = ggml_cont(ctx0, phase_view);
    ggml_tensor* phase = ggml_sin(ctx0, phase_in);
    ggml_set_name(phase, "phase");
    ggml_set_output(phase);
    ggml_build_forward_expand(gf, phase);

    c->convs.fast = false;
    ggml_free(ctx0);
    return gf;
}

// Run the full pre-generator chain (predictor → align → F0Ntrain → decoder
// body) plus the generator graph itself, and return the named stage as
// malloc'd float[]. Stages handled:
//   "gen_pre_post_out" → (128, T_har)
//   "mag"              → (11, T_har)
//   "phase"            → (11, T_har)
//
// rng is seeded from KOKORO_SEED env (default 0x12345) so the SineGen noise
// is reproducible run-to-run; the diff-harness M11 dumper should set the
// same seed on the Python side.
static float* kokoro_run_generator(kokoro_context* c, const int32_t* raw_ids, int n_raw, const char* stage_name,
                                   int* out_n) {
    kokoro_bench_stage _b("generator");
    if (out_n)
        *out_n = 0;
    if (!c->vp_loaded) {
        fprintf(stderr, "kokoro: generator needs voice pack\n");
        return nullptr;
    }
    if (float* r = kokoro_kept(c, stage_name, out_n))
        return r;

    // 1. dec_decode_3_out — runs predictor + align + F0Ntrain + decoder body.
    int n_x = 0;
    float* x_in = kokoro_run_decoder_body(c, raw_ids, n_raw, "dec_decode_3_out", &n_x);
    if (!x_in)
        return nullptr;
    const int C_gen = (int)c->hp.istft_init_ch;
    const int two_T = n_x / C_gen;
    if (two_T * C_gen != n_x) {
        fprintf(stderr, "kokoro: dec_decode_3_out size %d not divisible by %d\n", n_x, C_gen);
        std::free(x_in);
        return nullptr;
    }
    const int T_frames = two_T / 2;
    if (T_frames <= 0) {
        fprintf(stderr, "kokoro: T_frames=%d invalid\n", T_frames);
        std::free(x_in);
        return nullptr;
    }

    // 2. f0_curve — used by SineGen to build `har`.
    int n_f0 = 0;
    float* f0 = kokoro_run_f0n(c, raw_ids, n_raw, "f0_curve", &n_f0);
    if (!f0) {
        std::free(x_in);
        return nullptr;
    }
    if (n_f0 != 2 * T_frames) {
        fprintf(stderr, "kokoro: f0_curve length %d != 2*T_frames=%d\n", n_f0, 2 * T_frames);
        std::free(x_in);
        std::free(f0);
        return nullptr;
    }

    // 3. Build `har` (22, T_har) on CPU.
    const char* seed_env = crispasr_env::get("CRISPASR_KOKORO_SEED");
    uint32_t seed = seed_env ? (uint32_t)std::strtoul(seed_env, nullptr, 0) : 0x12345u;
    std::mt19937 rng(seed);
    int T_har = 0;
    float* har = kokoro_make_har(c, f0, T_frames, &T_har, rng);
    std::free(f0);
    if (!har) {
        std::free(x_in);
        return nullptr;
    }

    // 4. Build + run the generator graph on gen_sched (multi-backend, with
    //    conv_transpose_1d pinned to CPU unless gen_force_metal=true).
    ggml_cgraph* gf = kokoro_build_graph_generator(c, T_frames, T_har, n_raw);
    if (!gf) {
        std::free(x_in);
        std::free(har);
        return nullptr;
    }
    ggml_backend_sched_reset(c->gen_sched);
    if (!c->params.gen_force_metal && c->backend_cpu && c->backend_cpu != c->backend) {
        // Pin every conv_transpose_1d output to CPU to dodge the Metal hang
        // (LEARNINGS.md: stride-10 kernel-20 ConvTranspose1d on M1).
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; i++) {
            ggml_tensor* n = ggml_graph_node(gf, i);
            if (n->op == GGML_OP_CONV_TRANSPOSE_1D)
                ggml_backend_sched_set_tensor_backend(c->gen_sched, n, c->backend_cpu);
        }
    }
    if (!ggml_backend_sched_alloc_graph(c->gen_sched, gf)) {
        fprintf(stderr, "kokoro: sched_alloc_graph failed for generator\n");
        std::free(x_in);
        std::free(har);
        return nullptr;
    }
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "x_in"), x_in, 0, (size_t)C_gen * 2 * T_frames * sizeof(float));
    ggml_backend_tensor_set(ggml_graph_get_tensor(gf, "har"), har, 0, (size_t)22 * T_har * sizeof(float));
    std::free(x_in);
    std::free(har);

    if (core_sched_prof::compute(c->gen_sched, gf, "kokoro generator") != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "kokoro: generator graph compute failed\n");
        return nullptr;
    }
    kokoro_keep(c, gf, {"mag", "phase"});

    ggml_tensor* out = ggml_graph_get_tensor(gf, stage_name);
    if (!out) {
        fprintf(stderr, "kokoro: generator graph missing output '%s'\n", stage_name);
        return nullptr;
    }
    const size_t n_floats = (size_t)out->ne[0] * (size_t)out->ne[1];
    float* r = (float*)std::malloc(n_floats * sizeof(float));
    if (!r)
        return nullptr;
    ggml_backend_tensor_get(out, r, 0, n_floats * sizeof(float));
    if (out_n)
        *out_n = (int)n_floats;
#ifdef __EMSCRIPTEN__
    // Give the largest buffer back. The heap of a browser never shrinks, and what the next part of a text allocates
    // before its generator would land behind this buffer and leave a gap.
    if (!kokoro_new_gen_sched(c)) {
        std::free(r);
        return nullptr;
    }
#endif
    return r;
}

// ---------------------------------------------------------------------------
// M8 — iSTFT (CPU)
//
// Reference: torch.istft(filter_length=20, hop=5, win_length=20,
//                        window=hann_window(20, periodic=True), center=True).
//
// For each frame m in 0..T_har-1:
//   X[k] = mag[k, m] * exp(j * phase[k, m])    for k in 0..10  (n_bins)
//   Mirror to full 20-bin: X[20-k] = conj(X[k]) for k in 1..9
//   y_frame[n] = (1/N) * Re(sum_k X[k] * exp(j*2π*k*n/N))      for n in 0..19
//   y_frame *= window
//   out[m*hop : m*hop + N] += y_frame
//   ola_norm[m*hop : m*hop + N] += window²
// out /= ola_norm  (where ola_norm > 0); strip pad samples.
// Output length = (T_har - 1) * hop = 600 * T_frames.
// ---------------------------------------------------------------------------

static float* kokoro_run_istft(const float* mag, const float* phase, int T_har, int* out_T_audio) {
    kokoro_bench_stage _b("istft");
    const int n_fft = 20;
    const int hop = 5;
    const int n_bins = n_fft / 2 + 1;
    const int pad_n = n_fft / 2;

    // Hann periodic.
    std::vector<float> hann((size_t)n_fft);
    for (int n = 0; n < n_fft; n++)
        hann[n] = 0.5f - 0.5f * std::cos(kKokoroTwoPi * (float)n / (float)n_fft);

    // L_padded covers the OLA region; L_audio is the unpadded output (center=True
    // strips n_fft/2 samples from each end).
    const int L_padded = (T_har - 1) * hop + n_fft;
    const int L_audio = L_padded - 2 * pad_n;
    if (L_audio <= 0) {
        if (out_T_audio)
            *out_T_audio = 0;
        return nullptr;
    }

    std::vector<float> y((size_t)L_padded, 0.0f);
    std::vector<float> wsum((size_t)L_padded, 0.0f);

    // Pre-compute IDFT twiddles: cos/sin(2π k n / N) for k in 0..n_bins-1.
    // For k in [n_bins, n_fft-1] we exploit Hermitian symmetry (see below).
    std::vector<float> tw_cos((size_t)n_bins * n_fft);
    std::vector<float> tw_sin((size_t)n_bins * n_fft);
    for (int k = 0; k < n_bins; k++) {
        for (int n = 0; n < n_fft; n++) {
            float ang = kKokoroTwoPi * (float)k * (float)n / (float)n_fft;
            tw_cos[(size_t)k * n_fft + n] = std::cos(ang);
            tw_sin[(size_t)k * n_fft + n] = std::sin(ang);
        }
    }

    // Per frame: IDFT directly from half-spectrum using Hermitian symmetry.
    // For real-valued y[n]:
    //   y[n] = (1/N) * (Xr[0] + (-1)^n * Xr[N/2]
    //                   + 2 * sum_{k=1}^{N/2-1} (Xr[k]*cos(2πkn/N) - Xi[k]*sin(2πkn/N)))
    const float invN = 1.0f / (float)n_fft;
    for (int m = 0; m < T_har; m++) {
        // mag/phase have layout (n_bins, T_har) F32 contiguous: element (k, m) at k + m*n_bins.
        const int t0 = m * hop;
        for (int n = 0; n < n_fft; n++) {
            float acc = mag[(size_t)m * n_bins + 0]; // X[0] (real)
            // X[N/2]: real, sign alternates with n.
            const float xN2 =
                mag[(size_t)m * n_bins + (n_bins - 1)] * std::cos(phase[(size_t)m * n_bins + (n_bins - 1)]);
            acc += ((n & 1) ? -xN2 : xN2);
            // k = 1..N/2-1: doubled Hermitian pair.
            for (int k = 1; k < n_bins - 1; k++) {
                const float r = mag[(size_t)m * n_bins + k];
                const float ph = phase[(size_t)m * n_bins + k];
                const float xr = r * std::cos(ph);
                const float xi = r * std::sin(ph);
                acc += 2.0f * (xr * tw_cos[(size_t)k * n_fft + n] - xi * tw_sin[(size_t)k * n_fft + n]);
            }
            const float yval = acc * invN * hann[n];
            y[(size_t)t0 + n] += yval;
            wsum[(size_t)t0 + n] += hann[n] * hann[n];
        }
    }

    // Normalize by window-sum and strip the center=True padding.
    float* out = (float*)std::malloc((size_t)L_audio * sizeof(float));
    if (!out) {
        if (out_T_audio)
            *out_T_audio = 0;
        return nullptr;
    }
    const float wsum_eps = 1e-11f;
    for (int t = 0; t < L_audio; t++) {
        const float w = wsum[(size_t)pad_n + t];
        out[t] = (w > wsum_eps) ? y[(size_t)pad_n + t] / w : 0.0f;
    }
    if (out_T_audio)
        *out_T_audio = L_audio;
    return out;
}

// Stage extractor entry for the iSTFT'd audio. Runs the full chain
// (preamble → decoder body → generator → iSTFT) and returns the audio buffer.
static float* kokoro_run_audio(kokoro_context* c, const int32_t* raw_ids, int n_raw, int* out_n) {
    if (out_n)
        *out_n = 0;
    const kokoro_keep_outputs keep(c);
    int n_mag = 0;
    float* mag = kokoro_run_generator(c, raw_ids, n_raw, "mag", &n_mag);
    if (!mag)
        return nullptr;
    int n_phase = 0;
    float* phase = kokoro_run_generator(c, raw_ids, n_raw, "phase", &n_phase);
    if (!phase) {
        std::free(mag);
        return nullptr;
    }
    if (n_mag != n_phase || n_mag % 11 != 0) {
        fprintf(stderr, "kokoro: mag/phase length mismatch %d vs %d\n", n_mag, n_phase);
        std::free(mag);
        std::free(phase);
        return nullptr;
    }
    const int T_har = n_mag / 11;
    int T_audio = 0;
    float* audio = kokoro_run_istft(mag, phase, T_har, &T_audio);
    std::free(mag);
    std::free(phase);
    if (!audio)
        return nullptr;
    if (out_n)
        *out_n = T_audio;
    return audio;
}

} // namespace

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------

extern "C" struct kokoro_context_params kokoro_context_default_params(void) {
    kokoro_context_params p{};
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = true;
    // Two env vars route the generator onto the main GPU backend instead of
    // the Metal-hang-workaround CPU backend. Same effect, different audience:
    //   KOKORO_GEN_FORCE_METAL=1 — debug-named, used to reproduce the M1
    //                              ConvTranspose1d hang for instrumentation.
    //   KOKORO_GEN_GPU=1         — clean-named for CUDA / Vulkan users where
    //                              the M1 hang doesn't apply and CPU path
    //                              is dramatically slower than the GPU.
    // Mirrors the QWEN3_TTS_CODEC_GPU pattern from the qwen3-tts codec.
    p.gen_force_metal = env_bool("CRISPASR_KOKORO_GEN_FORCE_METAL") || env_bool("CRISPASR_KOKORO_GEN_GPU");
    p.flash_attn = true;
    p.length_scale = 1.0f;
    std::strncpy(p.espeak_lang, "en-us", sizeof(p.espeak_lang) - 1);
    return p;
}

extern "C" struct kokoro_context* kokoro_context_create_for_testing(struct kokoro_context_params params) {
    auto* c = new kokoro_context();
    c->params = params;
    c->n_threads = params.n_threads > 0 ? params.n_threads : 4;
    return c;
}

extern "C" struct kokoro_context* kokoro_init_from_file(const char* path_model, struct kokoro_context_params params) {
    if (!path_model) {
        fprintf(stderr, "kokoro: null model path\n");
        return nullptr;
    }
    // Match PyTorch's torch.round behaviour (banker's rounding) when the
    // runtime later applies `nearbyintf` to durations (R5 in the plan).
    // Setting this globally is benign — the only place we round is the
    // duration post-processing.
    std::fesetround(FE_TONEAREST);
    auto* c = new kokoro_context();
    c->params = params;
    c->n_threads = params.n_threads > 0 ? params.n_threads : 4;
    if (params.espeak_lang[0])
        c->espeak_lang = params.espeak_lang;

    // ---- Pass 1: metadata (hparams + vocab) ----
    {
        gguf_context* g = core_gguf::open_metadata(path_model);
        if (!g) {
            fprintf(stderr, "kokoro: failed to read GGUF '%s'\n", path_model);
            delete c;
            return nullptr;
        }

        // Architecture sanity. The converter writes "kokoro" for both
        // hexgrad/Kokoro-82M and yl4579/StyleTTS2-LJSpeech.
        std::string arch = core_gguf::kv_str(g, "general.architecture", "");
        if (arch != "kokoro") {
            fprintf(stderr, "kokoro: unexpected general.architecture='%s' (want 'kokoro')\n", arch.c_str());
            gguf_free(g);
            delete c;
            return nullptr;
        }

        auto& hp = c->hp;
        hp.hidden_dim = core_gguf::kv_u32(g, "kokoro.hidden_dim", hp.hidden_dim);
        hp.style_dim = core_gguf::kv_u32(g, "kokoro.style_dim", hp.style_dim);
        hp.max_dur = core_gguf::kv_u32(g, "kokoro.max_dur", hp.max_dur);
        hp.n_token = core_gguf::kv_u32(g, "kokoro.n_token", hp.n_token);
        hp.n_mels = core_gguf::kv_u32(g, "kokoro.n_mels", hp.n_mels);
        hp.n_layer = core_gguf::kv_u32(g, "kokoro.n_layer", hp.n_layer);
        hp.text_enc_k = core_gguf::kv_u32(g, "kokoro.text_encoder_kernel_size", hp.text_enc_k);
        hp.sample_rate = core_gguf::kv_u32(g, "kokoro.sample_rate", hp.sample_rate);
        hp.vocab_size = core_gguf::kv_u32(g, "kokoro.vocab_size", hp.vocab_size);

        hp.plbert_embd_size = core_gguf::kv_u32(g, "kokoro.plbert.embedding_size", hp.plbert_embd_size);
        hp.plbert_hidden = core_gguf::kv_u32(g, "kokoro.plbert.hidden_size", hp.plbert_hidden);
        hp.plbert_n_layers = core_gguf::kv_u32(g, "kokoro.plbert.num_hidden_layers", hp.plbert_n_layers);
        hp.plbert_n_heads = core_gguf::kv_u32(g, "kokoro.plbert.num_attention_heads", hp.plbert_n_heads);
        hp.plbert_ff = core_gguf::kv_u32(g, "kokoro.plbert.intermediate_size", hp.plbert_ff);
        hp.plbert_max_pos = core_gguf::kv_u32(g, "kokoro.plbert.max_position_embeddings", hp.plbert_max_pos);
        hp.plbert_vocab_size = core_gguf::kv_u32(g, "kokoro.plbert.vocab_size", hp.plbert_vocab_size);

        hp.istft_init_ch = core_gguf::kv_u32(g, "kokoro.istft.init_channel", hp.istft_init_ch);
        hp.istft_n_fft = core_gguf::kv_u32(g, "kokoro.istft.n_fft", hp.istft_n_fft);
        hp.istft_hop = core_gguf::kv_u32(g, "kokoro.istft.hop_size", hp.istft_hop);
        hp.istft_n_dilations = core_gguf::kv_u32(g, "kokoro.istft.resblock_n_dilations", hp.istft_n_dilations);

        hp.istft_upsample_rates = kv_u32_array(g, "kokoro.istft.upsample_rates");
        hp.istft_upsample_kernel_sizes = kv_u32_array(g, "kokoro.istft.upsample_kernel_sizes");
        hp.istft_resblock_kernel_sizes = kv_u32_array(g, "kokoro.istft.resblock_kernel_sizes");
        hp.istft_resblock_dilations = kv_u32_array(g, "kokoro.istft.resblock_dilation_sizes");

        if (hp.istft_upsample_rates.empty())
            hp.istft_upsample_rates = {10, 6};
        if (hp.istft_upsample_kernel_sizes.empty())
            hp.istft_upsample_kernel_sizes = {20, 12};
        if (hp.istft_resblock_kernel_sizes.empty())
            hp.istft_resblock_kernel_sizes = {3, 7, 11};
        if (hp.istft_resblock_dilations.empty())
            hp.istft_resblock_dilations = {1, 3, 5, 1, 3, 5, 1, 3, 5};

        c->vocab.id_to_token = core_gguf::kv_str_array(g, "tokenizer.ggml.tokens");
        c->vocab.token_to_id.reserve(c->vocab.id_to_token.size());
        for (int i = 0; i < (int)c->vocab.id_to_token.size(); i++) {
            const auto& t = c->vocab.id_to_token[i];
            if (!t.empty())
                c->vocab.token_to_id[t] = i;
        }
        c->kitten = core_gguf::kv_str(g, "general.name", "").rfind("kitten", 0) == 0;
        if (c->kitten && c->vocab.id_to_token.size() == 176 && hp.n_token == 178) {
            // The first conversion lacks the end of the table: "wanted" and "roses" lost a vowel.
            c->vocab.token_to_id.erase("\u0303");
            c->vocab.token_to_id["\u0329"] = 175;
            c->vocab.token_to_id["\u1d7b"] = 177;
        }
        // StyleTTS2/Kokoro convention: index 0 is the "$" pad token.
        c->vocab.pad_id = 0;

        gguf_free(g);
    }

    if (params.verbosity >= 1) {
        const auto& hp = c->hp;
        fprintf(stderr,
                "kokoro: arch=kokoro  hidden=%u style=%u max_dur=%u n_token=%u "
                "vocab=%zu plbert=%uL/%uH/ff=%u  iSTFT n_fft=%u hop=%u sr=%u\n",
                hp.hidden_dim, hp.style_dim, hp.max_dur, hp.n_token, c->vocab.id_to_token.size(), hp.plbert_n_layers,
                hp.plbert_hidden, hp.plbert_ff, hp.istft_n_fft, hp.istft_hop, hp.sample_rate);
    }

    // ---- Backends ----
    c->backend_cpu = core_cpu_backend::init();
    if (!c->backend_cpu) {
        fprintf(stderr, "kokoro: failed to init CPU backend\n");
        delete c;
        return nullptr;
    }
    core_cpu_backend::set_n_threads(c->backend_cpu, c->n_threads);
    c->backend = params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : c->backend_cpu;
    if (!c->backend)
        c->backend = c->backend_cpu;
    c->gen_backend = params.gen_force_metal ? c->backend : c->backend_cpu;
    c->convs.on_cpu = core_cpu_backend::is_cpu(c->backend) && core_cpu_conv1d::PackedConvs::enabled();

    // ---- Pass 2: weights ----
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path_model, c->backend, "kokoro", wl)) {
        fprintf(stderr, "kokoro: failed to load weights from '%s'\n", path_model);
        kokoro_free(c);
        return nullptr;
    }
    c->ctx_w = wl.ctx;
    c->buf_w = wl.buf;
    c->tensors = std::move(wl.tensors);

    if (!sanity_check_weights(c)) {
        fprintf(stderr, "kokoro: weight sanity check failed for '%s'\n", path_model);
        kokoro_free(c);
        return nullptr;
    }

    // ---- Permute ConvTranspose1d weights for decomposed mul_mat + col2im ----
    {
        const char* ups_names[2] = {"dec.gen.ups.0.weight", "dec.gen.ups.1.weight"};
        const size_t meta_bytes = ggml_tensor_overhead() * 2 + 4096;
        struct ggml_init_params pp = {meta_bytes, nullptr, true};
        c->ctx_perm = ggml_init(pp);
        std::unique_ptr<float[]> perm_bufs[2];
        for (int i = 0; i < 2; i++) {
            auto it = c->tensors.find(ups_names[i]);
            if (it == c->tensors.end())
                continue;
            ggml_tensor* src = it->second;
            const int strides[2] = {10, 6};
            if (c->convs.can_transpose(src, strides[i])) // has its own copy
                continue;
            perm_bufs[i] = core_convt::permute_convt1d_weight(src);
            c->ups_w_perm[i] =
                ggml_new_tensor_2d(c->ctx_perm, GGML_TYPE_F32, (int)src->ne[2], (int)src->ne[0] * (int)src->ne[1]);
        }
        if (perm_bufs[0] || perm_bufs[1])
            c->buf_perm = ggml_backend_alloc_ctx_tensors(c->ctx_perm, c->backend);
        for (int i = 0; i < 2; i++) {
            if (c->ups_w_perm[i] && perm_bufs[i])
                ggml_backend_tensor_set(c->ups_w_perm[i], perm_bufs[i].get(), 0, ggml_nbytes(c->ups_w_perm[i]));
        }
    }

    // ---- FASTCONV: bake one F32 copy of each F16 conv kernel and re-point the
    // c->tensors map entry to it. kokoro feeds these kernels straight to
    // ggml_conv_1d, which casts an F16 kernel → F32 inside EVERY graph when the
    // activations are F32; baking that cast once makes it a no-op, bitwise-equal.
    // The ConvTranspose1d upsamples (dec.gen.ups.{0,1}) use the SEPARATE F32
    // `ups_w_perm` buffers built just above (from the original F16 src), so swapping
    // their c->tensors entry is harmless (that entry is unused afterwards). The
    // depthwise-convt path (core_convt::convt1d_depthwise_2x_k3) casts F16→F32
    // internally too, so an already-F32 base just skips that cast. Gated
    // CRISPASR_KOKORO_FASTCONV (default on — numerically equivalent).
    {
        const char* env = getenv("CRISPASR_KOKORO_FASTCONV");
        // On a CPU `convs` has its own copy of these kernels.
        const bool fc_on = env ? env[0] != '0' : !c->convs.on_cpu;
        std::vector<ggml_tensor*> kernels;
        for (auto& kv : c->tensors) {
            ggml_tensor* w = kv.second;
            if (w && w->type == GGML_TYPE_F16 && ggml_n_dims(w) == 3)
                kernels.push_back(w);
        }
        c->fc.bake(c->backend, kernels, fc_on);
        int swapped = 0;
        for (auto& kv : c->tensors) {
            ggml_tensor* baked = c->fc.get(kv.second);
            if (baked != kv.second) {
                kv.second = baked;
                swapped++;
            }
        }
        if (getenv("CRISPASR_KOKORO_FASTCONV_DEBUG"))
            fprintf(stderr, "kokoro: FASTCONV %s: %zu F16 3D conv kernels, %d baked+swapped\n", fc_on ? "ON" : "OFF",
                    kernels.size(), swapped);
    }

    // ---- Schedulers ----
    {
        if (!kokoro_make_room(c, 1)) {
            kokoro_free(c);
            return nullptr;
        }

        if (!kokoro_new_gen_sched(c)) {
            fprintf(stderr, "kokoro: failed to allocate generator scheduler\n");
            kokoro_free(c);
            return nullptr;
        }
    }

    if (params.verbosity >= 1) {
        const char* gpu_label = "GPU (KOKORO_GEN_FORCE_METAL or KOKORO_GEN_GPU)";
        if (c->gen_backend != c->backend_cpu) {
            // Disambiguate which env var was set so the log line tells the
            // operator which knob is in effect.
            if (env_bool("CRISPASR_KOKORO_GEN_GPU"))
                gpu_label = "GPU (KOKORO_GEN_GPU)";
            else if (env_bool("CRISPASR_KOKORO_GEN_FORCE_METAL"))
                gpu_label = "GPU (KOKORO_GEN_FORCE_METAL)";
        }
        fprintf(stderr, "kokoro: loaded %zu tensors from '%s'  gen=%s\n", c->tensors.size(), path_model,
                c->gen_backend == c->backend_cpu ? "CPU (Metal-hang workaround)" : gpu_label);
    }
    return c;
}

extern "C" int kokoro_load_voice_pack(struct kokoro_context* ctx, const char* path) {
    if (!ctx || !path)
        return -1;

    // Stage the replacement before changing the resident pack. A failed
    // request must not leave the context with a half-loaded voice (#634).
    kokoro_voice_pack vp;
    // Read voice metadata: kokoro_voice.{name,max_phonemes,style_dim}.
    {
        gguf_context* g = core_gguf::open_metadata(path);
        if (!g) {
            fprintf(stderr, "kokoro: failed to read voice pack '%s'\n", path);
            return -1;
        }

        std::string arch = core_gguf::kv_str(g, "general.architecture", "");
        if (arch != "kokoro-voice") {
            fprintf(stderr, "kokoro: voice pack '%s' has architecture='%s' (want 'kokoro-voice')\n", path,
                    arch.c_str());
            gguf_free(g);
            return -1;
        }

        vp.name = core_gguf::kv_str(g, "kokoro_voice.name", "");
        vp.max_phonemes = core_gguf::kv_u32(g, "kokoro_voice.max_phonemes", 0);
        vp.style_dim = core_gguf::kv_u32(g, "kokoro_voice.style_dim", 0);
        gguf_free(g);
    }

    // Load the single F32 tensor `voice.pack`. Use the main `backend` so
    // ggml_get_rows / ggml_view_2d access works without a backend hop
    // during graph build.
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path, ctx->backend, "kokoro.voice", wl)) {
        fprintf(stderr, "kokoro: failed to load voice pack tensors from '%s'\n", path);
        return -1;
    }

    auto it = wl.tensors.find("voice.pack");
    if (it == wl.tensors.end() || !it->second) {
        fprintf(stderr, "kokoro: voice pack '%s' missing 'voice.pack' tensor\n", path);
        core_gguf::free_weights(wl);
        return -1;
    }

    vp.pack = it->second;
    if (vp.pack->type != GGML_TYPE_F32 || vp.pack->ne[0] != 256 || vp.pack->ne[1] != 1 || vp.pack->ne[2] <= 0 ||
        vp.pack->ne[3] != 1) {
        fprintf(stderr, "kokoro: voice pack '%s' has invalid 'voice.pack' shape or type\n", path);
        core_gguf::free_weights(wl);
        return -1;
    }
    vp.tensors = std::move(wl.tensors);
    vp.vp_ctx_w = wl.ctx;
    vp.vp_buf_w = wl.buf;

    // Synthesis is synchronous, but the schedulers can still retain graph
    // allocations referencing the previous pack. Drop those before releasing
    // its weight buffer, then publish the fully loaded replacement.
    if (ctx->vp_loaded) {
        if (ctx->gen_sched)
            ggml_backend_sched_reset(ctx->gen_sched);
        if (ctx->sched)
            ggml_backend_sched_reset(ctx->sched);
    }
    if (ctx->vp.vp_buf_w)
        core_gguf::release_weight_buffer(ctx->vp.vp_buf_w);
    if (ctx->vp.vp_ctx_w)
        ggml_free(ctx->vp.vp_ctx_w);
    ctx->vp = std::move(vp);
    ctx->vp_loaded = true;

    if (ctx->params.verbosity >= 1) {
        fprintf(stderr, "kokoro: voice '%s' (max_phonemes=%u style_dim=%u) loaded from '%s'\n", ctx->vp.name.c_str(),
                ctx->vp.max_phonemes, ctx->vp.style_dim, path);
    }
    return 0;
}

extern "C" int kokoro_set_language(struct kokoro_context* ctx, const char* espeak_lang) {
    if (!ctx || !espeak_lang)
        return -1;
    ctx->espeak_lang = espeak_lang;
    return 0;
}

extern "C" void kokoro_phoneme_cache_clear(struct kokoro_context* ctx) {
    if (!ctx)
        return;
    ctx->phon_cache.clear();
}

extern "C" int32_t* kokoro_phonemes_to_ids(struct kokoro_context* ctx, const char* phonemes, int* out_n) {
    if (out_n)
        *out_n = 0;
    if (!ctx || !phonemes)
        return nullptr;

    // The vocab is 178 IPA symbols, each typically 1 codepoint (1-4 UTF-8
    // bytes). We greedy-tokenise: at each position, try the longest
    // matching token first (combining marks like ̃ or ː are 2 bytes and
    // attach to the previous letter, so they tokenise as their own ids
    // when they appear standalone). Unknown codepoints emit pad_id and a
    // stderr warning.
    std::vector<int32_t> ids;
    ids.reserve(std::strlen(phonemes));

    auto utf8_len = [](unsigned char c) -> int {
        if ((c & 0x80) == 0)
            return 1;
        if ((c & 0xE0) == 0xC0)
            return 2;
        if ((c & 0xF0) == 0xE0)
            return 3;
        if ((c & 0xF8) == 0xF0)
            return 4;
        return 1; // invalid leading byte — consume one byte and move on
    };

    const char* p = phonemes;
    while (*p) {
        // Try lookahead: 4-byte → 3-byte → 2-byte → 1-byte greedy.
        // Combining marks following a base letter can form 2-codepoint
        // tokens (e.g. "̃" follows a base) — we don't try to combine them
        // because StyleTTS2's vocab stores them as standalone entries.
        int best_len = 0;
        int best_id = -1;
        for (int try_len = 4; try_len >= 1; try_len--) {
            // Fast path: skip if the current byte's UTF-8 length forbids it.
            const int real_len = utf8_len((unsigned char)*p);
            if (try_len > real_len)
                continue;
            std::string tok(p, (size_t)try_len);
            auto it = ctx->vocab.token_to_id.find(tok);
            if (it != ctx->vocab.token_to_id.end()) {
                best_len = try_len;
                best_id = it->second;
                break;
            }
        }
        if (best_id >= 0) {
            ids.push_back(best_id);
            p += best_len;
        } else {
            // Match the reference KModel.forward() behaviour: unknown
            // phonemes are dropped (Python uses
            // `filter(lambda i: i is not None, map(vocab.get, phonemes))`).
            // Emitting pad here would diverge from the reference and
            // poison every downstream stage's diff.
            const int n = utf8_len((unsigned char)*p);
            if (ctx->params.verbosity >= 1) {
                std::string bad(p, (size_t)n);
                fprintf(stderr, "kokoro: unknown phoneme '%s' — skipped\n", bad.c_str());
            }
            p += n;
        }
    }

    int32_t* out = (int32_t*)std::malloc(ids.size() * sizeof(int32_t));
    if (!out)
        return nullptr;
    std::memcpy(out, ids.data(), ids.size() * sizeof(int32_t));
    if (out_n)
        *out_n = (int)ids.size();
    return out;
}

// Phonemes synthesized at once. A text with more is divided and the audio joined.
struct kokoro_part_size {
    size_t limit;  // BERT has positions for 512 tokens, two of them padding
    size_t wanted; // where punctuation allows it
};

// The generator needs some 36 MiB per second of audio. In the browser, where 510 phonemes
// took 2.3 GiB, shorter parts are wanted.
static kokoro_part_size kokoro_get_part_size(const kokoro_context* ctx) {
    kokoro_part_size r;
    r.limit = ctx->hp.plbert_max_pos > 2 ? ctx->hp.plbert_max_pos - 2 : 1;
#ifdef __EMSCRIPTEN__
    r.wanted = 150;
#else
    r.wanted = r.limit;
#endif
    if (const char* e = crispasr_env::get("CRISPASR_KOKORO_PART_PHONEMES")) {
        const long v = std::strtol(e, nullptr, 10);
        if (v > 0)
            r.wanted = (size_t)v;
    }
    return r;
}

extern "C" float* kokoro_synthesize_phonemes(struct kokoro_context* ctx, const char* phonemes, int* out_n_samples) {
    if (out_n_samples)
        *out_n_samples = 0;
    if (!ctx || !phonemes)
        return nullptr;

    int n_ids = 0;
    int32_t* ids = nullptr;
    {
        kokoro_bench_stage _b("phoneme_tokenize");
        ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
    }
    if (!ids || n_ids == 0) {
        std::free(ids);
        fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
        return nullptr;
    }
    const kokoro_part_size size = kokoro_get_part_size(ctx);
    std::vector<int> strength((size_t)n_ids);
    for (int i = 0; i < n_ids; i++)
        strength[(size_t)i] = core_phoneme_split::break_after(ctx->vocab.id_to_token[(size_t)ids[i]]);
    const std::vector<size_t> ends = core_phoneme_split::piece_ends(strength, size.limit, size.wanted);
    if (ends.size() > 1 && ctx->params.verbosity >= 1)
        fprintf(stderr, "kokoro: %d phonemes, synthesizing in %zu parts\n", n_ids, ends.size());

    // The longest part first: the others then fit into its memory. Longer ones each time
    // would leave gaps, which the browser never gives back.
    const auto part_start = [&](size_t i) { return i == 0 ? (size_t)0 : ends[i - 1]; };
    std::vector<size_t> order(ends.size());
    std::iota(order.begin(), order.end(), (size_t)0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return ends[a] - part_start(a) > ends[b] - part_start(b); });

    struct free_samples {
        void operator()(float* samples) const { std::free(samples); }
    };
    std::vector<std::unique_ptr<float, free_samples>> parts(ends.size());
    std::vector<int> n_part(ends.size(), 0);
    bool ok = true;
    int n_audio = 0;
    for (const size_t i : order) {
        parts[i].reset(kokoro_run_audio(ctx, ids + part_start(i), (int)(ends[i] - part_start(i)), &n_part[i]));
        // Text left out without a word would be worse than no audio.
        ok = parts[i] && n_part[i] > 0;
        if (!ok)
            break;
        n_audio += n_part[i];
    }
    float* audio = nullptr;
    if (ok && parts.size() == 1) {
        audio = parts[0].release();
    } else if (ok && (audio = (float*)std::malloc((size_t)n_audio * sizeof(float)))) {
        float* out = audio;
        for (size_t i = 0; i < parts.size(); i++) {
            std::memcpy(out, parts[i].get(), (size_t)n_part[i] * sizeof(float));
            out += n_part[i];
        }
    }
    std::free(ids);
    if (!audio)
        return nullptr;
    if (out_n_samples)
        *out_n_samples = n_audio;
    return audio;
}

namespace {

// Strip ASCII whitespace from both ends.
void rstrip_inplace(std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b]))
        b++;
    while (e > b && std::isspace((unsigned char)s[e - 1]))
        e--;
    s = s.substr(b, e - b);
}

#if defined(CRISPASR_HAVE_ESPEAK_NG) || defined(CRISPASR_ESPEAK_DLOPEN)
// libespeak-ng's state is process-global, so all access goes through one
// mutex. Init is one-shot; voice switches are sticky.
std::mutex g_espeak_mu;
bool g_espeak_inited = false;
bool g_espeak_init_failed = false; // sticky — don't keep retrying
std::string g_espeak_voice;

// ---------------------------------------------------------------------------
// MeCab-based kanji → kana preprocessor for Japanese (#56).
// Uses dlopen to load libmecab at runtime — builds without MeCab still work,
// the JA phonemizer just falls back to espeak (kana-only, kanji→English).
// MeCab is BSD-3-Clause; mecab-ipadic is BSD-3-Clause + ICOT. MIT-clean.
// ---------------------------------------------------------------------------
#ifndef _WIN32
#include <dlfcn.h>
#endif

static std::mutex g_mecab_mu;
static bool g_mecab_tried = false;
static bool g_mecab_ok = false;

// MeCab C API (from mecab.h) — only the functions we need.
typedef struct mecab_t mecab_t;
typedef struct mecab_node_t {
    // We only need surface + length + feature.
    // The actual struct has more fields but we access them via the API.
} mecab_node_t;

// Function pointers loaded via dlopen
static mecab_t* (*p_mecab_new2)(const char*) = nullptr;
static const char* (*p_mecab_sparse_tostr)(mecab_t*, const char*) = nullptr;
static void (*p_mecab_destroy)(mecab_t*) = nullptr;
static mecab_t* g_mecab = nullptr;

static bool mecab_init() {
    if (g_mecab_tried)
        return g_mecab_ok;
    g_mecab_tried = true;
#ifdef _WIN32
    return false; // no dlopen on Windows
#else
    void* lib = dlopen("libmecab.so.2", RTLD_LAZY);
    if (!lib)
        lib = dlopen("libmecab.so", RTLD_LAZY);
    if (!lib) {
        if (getenv("CRISPASR_NEMOTRON_DEBUG") || getenv("CRISPASR_KOKORO_DEBUG"))
            fprintf(stderr, "kokoro: libmecab not found — JA kanji→kana disabled\n");
        return false;
    }
    p_mecab_new2 = (mecab_t * (*)(const char*)) dlsym(lib, "mecab_new2");
    p_mecab_sparse_tostr = (const char* (*)(mecab_t*, const char*))dlsym(lib, "mecab_sparse_tostr");
    p_mecab_destroy = (void (*)(mecab_t*))dlsym(lib, "mecab_destroy");
    if (!p_mecab_new2 || !p_mecab_sparse_tostr || !p_mecab_destroy)
        return false;
    // Initialize with default dictionary + output reading
    g_mecab = p_mecab_new2("-Oyomi");
    if (!g_mecab) {
        fprintf(stderr, "kokoro: mecab_new2 failed — check mecab dictionary\n");
        return false;
    }
    g_mecab_ok = true;
    fprintf(stderr, "kokoro: MeCab loaded — JA kanji→kana enabled\n");
    return true;
#endif
}

// Convert Japanese text (with kanji) to kana reading via MeCab.
// Returns true if conversion was done; false means "leave text as-is".
static bool kanji_to_kana(const std::string& text, std::string& kana) {
    std::lock_guard<std::mutex> g(g_mecab_mu);
    if (!mecab_init())
        return false;
    const char* result = p_mecab_sparse_tostr(g_mecab, text.c_str());
    if (!result || !*result)
        return false;
    kana = result;
    // MeCab -Oyomi output ends with newline — strip it
    while (!kana.empty() && (kana.back() == '\n' || kana.back() == '\r'))
        kana.pop_back();
    return !kana.empty();
}

// Returns true on success and fills `out`. Returns false to signal "fall
// back to popen" (init failed, voice switch failed, or no output).
bool phonemize_espeak_lib(const std::string& lang, const std::string& text, std::string& out) {
    std::lock_guard<std::mutex> g(g_espeak_mu);
    if (g_espeak_init_failed)
        return false;
    if (!g_espeak_inited) {
        const char* path = std::getenv("CRISPASR_ESPEAK_DATA_PATH");
#if defined(CRISPASR_HAVE_ESPEAK_NG)
        int sr = espeak_Initialize(AUDIO_OUTPUT_SYNCHRONOUS, 0, path,
                                   espeakINITIALIZE_PHONEME_IPA | espeakINITIALIZE_DONT_EXIT);
#elif defined(CRISPASR_ESPEAK_DLOPEN)
        auto& dl = espeak_dl_get();
        if (!dl.load())
            return false;
        int sr = dl.Initialize(CRISPASR_ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS, 0, path,
                               CRISPASR_ESPEAK_INITIALIZE_PHONEME_IPA | CRISPASR_ESPEAK_INITIALIZE_DONT_EXIT);
#endif
        if (sr < 0) {
            fprintf(stderr, "kokoro: espeak_Initialize failed (data path=%s) — falling back to popen\n",
                    path ? path : "<default>");
            g_espeak_init_failed = true;
            return false;
        }
        g_espeak_inited = true;
    }
    if (g_espeak_voice != lang) {
#if defined(CRISPASR_HAVE_ESPEAK_NG)
        if (espeak_SetVoiceByName(lang.c_str()) != EE_OK &&
            espeak_SetVoiceByName(crispasr::espeak_base_language(lang).c_str()) != EE_OK) {
#elif defined(CRISPASR_ESPEAK_DLOPEN)
        auto& dl = espeak_dl_get();
        if (!dl.loaded || (dl.SetVoiceByName(lang.c_str()) != 0 &&
                           dl.SetVoiceByName(crispasr::espeak_base_language(lang).c_str()) != 0)) {
#endif
            fprintf(stderr, "kokoro: espeak_SetVoiceByName('%s') failed — falling back to popen\n", lang.c_str());
            return false;
        }
        g_espeak_voice = lang;
    }
    out.clear();
    const void* tp = text.c_str();
    while (tp) {
#if defined(CRISPASR_HAVE_ESPEAK_NG)
        const char* chunk = espeak_TextToPhonemes(&tp, espeakCHARS_UTF8, espeakPHONEMES_IPA);
#elif defined(CRISPASR_ESPEAK_DLOPEN)
        const char* chunk = espeak_dl_get().TextToPhonemes(&tp, CRISPASR_ESPEAK_CHARS_UTF8, 0x02);
#endif
        if (chunk && *chunk) {
            if (!out.empty())
                out += ' ';
            out += chunk;
        }
    }
    rstrip_inplace(out);
    return !out.empty();
}
#endif

// popen("espeak-ng …") fallback. Always available; used when libespeak-ng
// is not compiled in or its in-process init failed.
bool phonemize_popen(const std::string& lang, const std::string& text, std::string& out) {
    return crispasr::phonemize_espeak_popen(lang, text, out);
}

// Post-process Mandarin/Chinese phonemes from espeak-ng.  espeak emits
// tone numbers (1-5) after each syllable (e.g. "ni2xˈɑu3") which
// Kokoro's 178-symbol IPA tokenizer can't represent.  Strip them so
// the IPA tokens map cleanly.  Also strip numeric stress markers that
// espeak sometimes emits for CJK (e.g. "ˈ1" sequences).  (PLAN #56)
static void strip_cmn_tone_numbers(std::string& s) {
    std::string r;
    r.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] >= '0' && s[i] <= '9')
            continue; // drop tone number
        r += s[i];
    }
    s = std::move(r);
}

static bool is_cmn_lang(const std::string& lang) {
    return lang == "cmn" || lang == "zh" || lang == "zh-cn" || lang == "zh_cn" || lang == "cmn-latn-pinyin";
}

#if defined(CRISPASR_HAVE_ESPEAK_NG) || defined(CRISPASR_ESPEAK_DLOPEN)
static bool is_ja_lang(const std::string& lang) {
    return lang == "ja" || lang == "ja-jp" || lang == "ja_jp";
}
#endif

bool phonemize_cached(kokoro_context* ctx, const std::string& lang, const std::string& text, std::string& out) {
    std::string key = lang;
    key.push_back('\0');
    key += text;
    if (ctx->phon_cache.lookup(key, out))
        return true;

    // §56 JA kanji→kana: convert kanji to kana via MeCab before espeak.
    // espeak-ng's JA voice handles kana fine but falls back to English
    // pronunciation for kanji (e.g. 日本語 → "Chinese letter"). MeCab
    // converts kanji → katakana reading which espeak then IPA-phonemizes.
    std::string effective_text = text;
    // The JA kanji→kana pre-step (MeCab) is compiled under the same guard as
    // espeak (both live in the espeak #if block above), and it only matters as a
    // pre-step before espeak phonemization — so skip it cleanly on no-espeak
    // builds where kanji_to_kana / is_ja_lang aren't compiled.
#if defined(CRISPASR_HAVE_ESPEAK_NG) || defined(CRISPASR_ESPEAK_DLOPEN)
    if (is_ja_lang(lang)) {
        std::string kana;
        if (kanji_to_kana(text, kana)) {
            effective_text = kana;
        }
    }
#endif

    // §156 permissive G2P dicts — try builtin phonemizers first (no GPL dep).
    // These auto-download IPA dicts from HuggingFace on first call.
    //
    // CRISPASR_KOKORO_G2P env var selects strategy (#216):
    //   "builtin-first"  — builtin G2P, then espeak fallback (default)
    //   "espeak-first"   — espeak first, then builtin fallback
    //   "espeak-only"    — espeak only, no builtin
    //   "builtin-only"   — builtin only, no espeak
    static const char* g2p_strategy = std::getenv("CRISPASR_KOKORO_G2P");
    static const bool espeak_first =
        g2p_strategy && (strcmp(g2p_strategy, "espeak-first") == 0 || strcmp(g2p_strategy, "espeak-only") == 0);
    static const bool skip_builtin = g2p_strategy && strcmp(g2p_strategy, "espeak-only") == 0;
    static const bool skip_espeak = g2p_strategy && strcmp(g2p_strategy, "builtin-only") == 0;

    // #316 round 2: keep punctuation in the phoneme string for the non-English
    // built-in G2Ps. English is settled — misaki emits the marks and the ASR
    // round-trip proves the difference. de/fr/es have no equivalent reference,
    // so this is A/B'd by round-trip on kokoro-de-hui-base and gated:
    // CRISPASR_KOKORO_PUNCT=0 restores the old drop-everything behaviour.
    // Never remove the gate — it is the bisection mechanism.
    static const bool kokoro_punct = [] {
        const char* v = crispasr_env::get("CRISPASR_KOKORO_PUNCT");
        return !(v && *v && strcmp(v, "0") == 0);
    }();
    auto kokoro_punctuation = [] { return kokoro_punct; };

    // Lambda: try builtin phonemizers for the given language.
    auto try_builtin = [&]() -> bool {
        if (skip_builtin)
            return false;
        bool ok = false;
        if (ctx->kitten)
            ok = crispasr::phonemize_builtin_tts(lang.empty() ? "en-us" : lang, text, out);
        else if (lang == "en" || lang == "en-us" || lang == "en-gb") {
            // #316: prefer misaki's own lexicon — Kokoro was trained on its
            // output, and CMUdict disagrees with it on ~42% of words (stress
            // and unstressed vowels, not spelling). Falls back automatically
            // when the lexicon is not installed.
            ok = crispasr::phonemize_misaki_en(lang, text, out);
            if (!ok)
                ok = crispasr::phonemize_builtin_en(lang, text, out, /*misaki_style=*/true);
        } else if (lang == "de")
            ok = crispasr::phonemize_builtin_de(lang, text, out, kokoro_punctuation());
        else if (lang == "fr" || lang == "fr-fr")
            ok = crispasr::phonemize_builtin_fr(lang, text, out, kokoro_punctuation());
        else if (lang == "es" || lang == "es-es")
            ok = crispasr::phonemize_builtin_es(lang, text, out, kokoro_punctuation());
        return ok && !out.empty();
    };

    // Lambda: try espeak phonemizers (lib then popen).
    // espeak's "en" is British; the models are American.
    const std::string espeak_lang = lang == "en" ? "en-us" : lang;
    auto try_espeak = [&]() -> bool {
        if (skip_espeak)
            return false;
#if defined(CRISPASR_HAVE_ESPEAK_NG) || defined(CRISPASR_ESPEAK_DLOPEN)
        if (phonemize_espeak_lib(espeak_lang, effective_text, out)) {
            crispasr::strip_espeak_lang_markers(out); // #169
            return true;
        }
#endif
        if (phonemize_popen(espeak_lang, effective_text, out)) {
            crispasr::strip_espeak_lang_markers(out); // #169
            return true;
        }
        return false;
    };

    // Apply the selected strategy.
    bool ok = false;
    if (espeak_first) {
        ok = try_espeak() || try_builtin();
    } else {
        ok = try_builtin() || try_espeak();
    }

    if (ok && !out.empty()) {
        if (is_cmn_lang(lang))
            strip_cmn_tone_numbers(out);
        // #316: our G2P (and espeak) speak textbook IPA — `tʃ`, `oʊ`, `ː`.
        // Kokoro was trained on misaki's alphabet, which uses `ʧ`, `O` and no
        // length marks. Every symbol is in the vocab either way, so nothing is
        // dropped and nothing errors; the model just gets a token sequence it
        // never saw in training and drifts ("sounds British"). Rewrite it.
        // Kokoro-scoped on purpose: piper wants the espeak spelling.
        // Default ON; CRISPASR_KOKORO_MISAKI_IPA=0 restores the raw G2P
        // spelling for A/B (never delete the old path).
        static const bool misaki_ipa = [] {
            const char* v = crispasr_env::get("CRISPASR_KOKORO_MISAKI_IPA");
            return !(v && *v && strcmp(v, "0") == 0);
        }();
        const bool is_en = lang.empty() || lang.rfind("en", 0) == 0;
        if (is_en && misaki_ipa && !ctx->kitten)
            out = core_phoneme::convert(out, core_phoneme::Dialect::Misaki);
        // #316 German. Two separate things, and only the first is on:
        //
        // (a) VOCABULARY FIXUPS — always. `ʏ` is not in the German model's
        //     178-token vocabulary, and a missing symbol is DROPPED, not
        //     approximated, so we were deleting the vowel out of every
        //     München, Frühstück, fünf, Glück and zurück. dida-80b's own
        //     dataset script makes the same `ʏ`→`y` substitution.
        //
        // (b) misaki's TIED-SEQUENCE COLLAPSE (`ʦvˈI` for `tsvˈaɪ`) — opt-in,
        //     CRISPASR_KOKORO_DE_MISAKI_ALPHABET=1. It is what the published
        //     training recipe does and it moves our phonemes measurably closer
        //     to it, but on the hui base we ship it made the ASR round-trip
        //     WORSE, so it does not get the default on evidence we have.
        //     See PLAN.md — this needs a listening test, and it is likely to
        //     be right for the newer kikiri-tts models.
        if (lang.rfind("de", 0) == 0) {
            static const bool de_alphabet = [] {
                const char* v = crispasr_env::get("CRISPASR_KOKORO_DE_MISAKI_ALPHABET");
                return v && *v && strcmp(v, "0") != 0;
            }();
            out = core_phoneme::convert(out,
                                        de_alphabet ? core_phoneme::Dialect::MisakiDe : core_phoneme::Dialect::DeVocab);
        }
        ctx->phon_cache.insert(key, out);
        return true;
    }
    return false;
}

} // namespace

// Phonemize via the in-process libespeak-ng path. Returns malloc'd UTF-8
// IPA (caller frees) or nullptr if (a) libespeak-ng isn't compiled in,
// (b) espeak_Initialize failed, (c) voice switch failed, or (d) the
// engine returned no output. Stateless — no kokoro_context needed.
// Exposed for the diff-harness to compare against the popen path.
// (PLAN #56 #4)
extern "C" char* kokoro_phonemize_text_lib(const char* lang, const char* text) {
    if (!lang || !text)
        return nullptr;
#if defined(CRISPASR_HAVE_ESPEAK_NG) || defined(CRISPASR_ESPEAK_DLOPEN)
    std::string out;
    if (!phonemize_espeak_lib(lang, text, out))
        return nullptr;
    char* buf = (char*)malloc(out.size() + 1);
    if (!buf)
        return nullptr;
    memcpy(buf, out.data(), out.size());
    buf[out.size()] = '\0';
    return buf;
#else
    return nullptr;
#endif
}

// Phonemize via popen("espeak-ng …"). Returns malloc'd UTF-8 IPA (caller
// frees) or nullptr if espeak-ng isn't on PATH or returned no output.
// Always available regardless of CRISPASR_HAVE_ESPEAK_NG. Exposed for
// the diff-harness to detect drift between the two phonemizer paths.
// (PLAN #56 #4)
extern "C" char* kokoro_phonemize_text_popen(const char* lang, const char* text) {
    if (!lang || !text)
        return nullptr;
    std::string out;
    if (!phonemize_popen(lang, text, out))
        return nullptr;
    char* buf = (char*)malloc(out.size() + 1);
    if (!buf)
        return nullptr;
    memcpy(buf, out.data(), out.size());
    buf[out.size()] = '\0';
    return buf;
}

extern "C" float* kokoro_synthesize(struct kokoro_context* ctx, const char* text, int* out_n_samples) {
    if (out_n_samples)
        *out_n_samples = 0;
    if (!ctx || !text || !*text)
        return nullptr;

    // CJK quality warnings (one-shot per language, PLAN #56)
    static bool warned_cmn = false, warned_ja_kanji = false;
    if (!warned_cmn && is_cmn_lang(ctx->espeak_lang)) {
        warned_cmn = true;
        fprintf(stderr, "kokoro: WARNING — Mandarin tone information is lost (espeak-ng tone "
                        "numbers stripped; the 178-symbol vocab has no tone slots). For tonal "
                        "fidelity use a misaki-based phonemizer or a dedicated Mandarin TTS.\n");
    }
    if (!warned_ja_kanji && (ctx->espeak_lang == "ja" || ctx->espeak_lang == "jp")) {
        // Check for CJK Unified Ideographs (U+4E00–U+9FFF)
        const auto* p = (const unsigned char*)text;
        while (*p) {
            if (p[0] >= 0xE4 && p[0] <= 0xE9 && p[1] && p[2]) {
                uint32_t cp = ((p[0] & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
                if (cp >= 0x4E00 && cp <= 0x9FFF) {
                    warned_ja_kanji = true;
                    fprintf(stderr, "kokoro: WARNING — Japanese text contains kanji. espeak-ng's "
                                    "kanji dictionary is incomplete; consider pre-converting to "
                                    "hiragana for better phoneme accuracy.\n");
                    break;
                }
                p += 3;
            } else if (*p < 0x80) {
                p++;
            } else if (*p < 0xE0) {
                p += 2;
            } else if (*p < 0xF0) {
                p += 3;
            } else {
                p += 4;
            }
        }
    }

    std::string phonemes;
    {
        kokoro_bench_stage _b("phonemize");
        if (!phonemize_cached(ctx, ctx->espeak_lang, text, phonemes)) {
            fprintf(stderr, "kokoro: phonemizer produced no output for '%s'\n", text);
            return nullptr;
        }
    }
    if (ctx->params.verbosity >= 1)
        fprintf(stderr, "kokoro: phonemes: '%s'\n", phonemes.c_str());
    return kokoro_synthesize_phonemes(ctx, phonemes.c_str(), out_n_samples);
}

extern "C" float* kokoro_extract_stage(struct kokoro_context* ctx, const char* phonemes, const char* stage_name,
                                       int* out_n) {
    if (out_n)
        *out_n = 0;
    if (!ctx || !phonemes || !stage_name)
        return nullptr;

    // Stages: token_ids (M1), bert_pooler_out / bert_proj_out (M3).
    // Future: text_enc_out, dur_enc_out, durations, align_out, f0_curve,
    // n_curve, dec_*_out, mag, phase, audio_out.
    if (std::strcmp(stage_name, "token_ids") == 0) {
        int n = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n);
        if (!ids)
            return nullptr;
        float* out = (float*)std::malloc((size_t)n * sizeof(float));
        if (!out) {
            std::free(ids);
            return nullptr;
        }
        for (int i = 0; i < n; i++)
            out[i] = (float)ids[i];
        std::free(ids);
        if (out_n)
            *out_n = n;
        return out;
    }

    if (std::strcmp(stage_name, "bert_pooler_out") == 0 || std::strcmp(stage_name, "bert_proj_out") == 0) {
        int n_ids = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
        if (!ids || n_ids == 0) {
            std::free(ids);
            fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
            return nullptr;
        }
        float* r = kokoro_run_bert(ctx, ids, n_ids, stage_name, out_n);
        std::free(ids);
        return r;
    }

    if (std::strcmp(stage_name, "text_enc_out") == 0) {
        int n_ids = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
        if (!ids || n_ids == 0) {
            std::free(ids);
            fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
            return nullptr;
        }
        float* r = kokoro_run_text_enc(ctx, ids, n_ids, stage_name, out_n);
        std::free(ids);
        return r;
    }

    if (std::strcmp(stage_name, "dur_enc_out") == 0 || std::strcmp(stage_name, "durations") == 0 ||
        std::strcmp(stage_name, "pred_lstm_out") == 0) {
        int n_ids = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
        if (!ids || n_ids == 0) {
            std::free(ids);
            fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
            return nullptr;
        }
        float* r = kokoro_run_predictor(ctx, ids, n_ids, stage_name, out_n);
        std::free(ids);
        return r;
    }

    if (std::strcmp(stage_name, "align_out") == 0 || std::strcmp(stage_name, "f0_curve") == 0 ||
        std::strcmp(stage_name, "n_curve") == 0 || std::strcmp(stage_name, "pred_shared_out") == 0 ||
        std::strcmp(stage_name, "pred_f0_0_out") == 0 || std::strcmp(stage_name, "pred_f0_1_out") == 0 ||
        std::strcmp(stage_name, "pred_f0_2_out") == 0 || std::strcmp(stage_name, "pred_n_0_out") == 0 ||
        std::strcmp(stage_name, "pred_n_1_out") == 0 || std::strcmp(stage_name, "pred_n_2_out") == 0 ||
        // Opt-in op-level bisect inside F0[0] / N[0] AdainResBlk1d.
        // Only valid when KOKORO_DEBUG_INTERMEDIATES=1 was set at the
        // time kokoro_init_from_file ran — otherwise the named tensors
        // aren't in the graph and kokoro_run_f0n returns nullptr.
        std::strncmp(stage_name, "dbg_pred_", 9) == 0) {
        int n_ids = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
        if (!ids || n_ids == 0) {
            std::free(ids);
            fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
            return nullptr;
        }
        float* r = kokoro_run_f0n(ctx, ids, n_ids, stage_name, out_n);
        std::free(ids);
        return r;
    }

    if (std::strcmp(stage_name, "dec_encode_out") == 0 || std::strcmp(stage_name, "dec_decode_3_out") == 0) {
        int n_ids = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
        if (!ids || n_ids == 0) {
            std::free(ids);
            fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
            return nullptr;
        }
        float* r = kokoro_run_decoder_body(ctx, ids, n_ids, stage_name, out_n);
        std::free(ids);
        return r;
    }

    if (std::strcmp(stage_name, "gen_pre_post_out") == 0 || std::strcmp(stage_name, "mag") == 0 ||
        std::strcmp(stage_name, "phase") == 0) {
        int n_ids = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
        if (!ids || n_ids == 0) {
            std::free(ids);
            fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
            return nullptr;
        }
        float* r = kokoro_run_generator(ctx, ids, n_ids, stage_name, out_n);
        std::free(ids);
        return r;
    }

    if (std::strcmp(stage_name, "audio_out") == 0) {
        int n_ids = 0;
        int32_t* ids = kokoro_phonemes_to_ids(ctx, phonemes, &n_ids);
        if (!ids || n_ids == 0) {
            std::free(ids);
            fprintf(stderr, "kokoro: empty phoneme tokenisation for '%s'\n", phonemes);
            return nullptr;
        }
        float* r = kokoro_run_audio(ctx, ids, n_ids, out_n);
        std::free(ids);
        return r;
    }

    fprintf(stderr, "kokoro: stage '%s' not yet implemented\n", stage_name);
    return nullptr;
}

extern "C" void kokoro_pcm_free(float* pcm) {
    std::free(pcm);
}

extern "C" void kokoro_set_n_threads(struct kokoro_context* ctx, int n_threads) {
    if (!ctx || n_threads <= 0)
        return;
    ctx->n_threads = n_threads;
    core_cpu_backend::set_n_threads_all(n_threads, ctx->backend, ctx->backend_cpu);
}

// Runtime length-scale setter (PLAN #88). The duration-predictor
// output gets multiplied by this scalar BEFORE the banker's round +
// clamp-min-1 in the "durations" stage extractor. Read on every
// synthesize call, so post-init mutation just changes the next
// call's pacing.
extern "C" void kokoro_set_length_scale(struct kokoro_context* ctx, float scale) {
    if (!ctx)
        return;
    // NaN is not a speed request, it is malformed input — so it must land on
    // the NEUTRAL value, not inside the clamp range. length_scale is 1/speed,
    // so the 0.25 floor is the FASTEST setting (4x) and the most degraded
    // output; folding NaN into it would mean the input path least likely to be
    // deliberate silently selects the worst-sounding extreme. Fall back to the
    // no-op instead, and leave the clamp to handle values that are real.
    if (std::isnan(scale))
        scale = 1.0f;
    if (scale < 0.25f)
        scale = 0.25f;
    if (scale > 4.0f)
        scale = 4.0f;
    ctx->params.length_scale = scale;
}

extern "C" float kokoro_get_length_scale(const struct kokoro_context* ctx) {
    if (!ctx)
        return 1.0f;
    return ctx->params.length_scale;
}

extern "C" void kokoro_free(struct kokoro_context* ctx) {
    if (!ctx)
        return;
    ctx->fc.free(); // FASTCONV baked kernels (before the backend is freed)
    if (ctx->gen_sched)
        ggml_backend_sched_free(ctx->gen_sched);
    if (ctx->sched)
        ggml_backend_sched_free(ctx->sched);
    if (ctx->vp.vp_buf_w)
        core_gguf::release_weight_buffer(ctx->vp.vp_buf_w);
    if (ctx->vp.vp_ctx_w)
        ggml_free(ctx->vp.vp_ctx_w);
    if (ctx->buf_perm)
        ggml_backend_buffer_free(ctx->buf_perm);
    if (ctx->ctx_perm)
        ggml_free(ctx->ctx_perm);
    if (ctx->buf_w)
        core_gguf::release_weight_buffer(ctx->buf_w);
    if (ctx->ctx_w)
        ggml_free(ctx->ctx_w);
    if (ctx->backend && ctx->backend != ctx->backend_cpu)
        ggml_backend_free(ctx->backend);
    if (ctx->backend_cpu)
        ggml_backend_free(ctx->backend_cpu);
    delete ctx;
}

// ---------------------------------------------------------------------------
// Per-language model + voice routing (PLAN #56 opt 2b)
// ---------------------------------------------------------------------------
//
// These helpers implement the policy table described in kokoro.h. They are
// pure (no kokoro_context required) so wrappers can call them before
// opening a session.

namespace {

bool kokoro_starts_with(const char* s, const char* prefix) {
    if (!s || !prefix)
        return false;
    while (*prefix) {
        if (*s++ != *prefix++)
            return false;
    }
    return true;
}

const char* kokoro_basename(const char* path) {
    if (!path)
        return path;
    const char* last = path;
    for (const char* p = path; *p; ++p) {
        if (*p == '/' || *p == '\\')
            last = p + 1;
    }
    return last;
}

// Copy `s` (full string) into `out[out_len]` with NUL-termination. Returns
// 0 on success, -1 if `out_len` cannot hold s + '\0'.
int kokoro_copy_str(char* out, int out_len, const char* s) {
    if (!out || out_len <= 0)
        return -1;
    int n = 0;
    while (s[n])
        ++n;
    if (n + 1 > out_len)
        return -1;
    for (int i = 0; i <= n; ++i)
        out[i] = s[i];
    return 0;
}

// Build "<dir(model_path)>/<filename>" into `out`.
int kokoro_join_dir(char* out, int out_len, const char* model_path, const char* filename) {
    if (!model_path || !filename || out_len <= 0)
        return -1;
    const char* base = kokoro_basename(model_path);
    int dir_len = (int)(base - model_path); // includes trailing slash, or 0
    int file_len = 0;
    while (filename[file_len])
        ++file_len;
    int needed = dir_len + file_len + 1;
    if (needed > out_len)
        return -1;
    for (int i = 0; i < dir_len; ++i)
        out[i] = model_path[i];
    if (dir_len == 0) {
        // No directory component: write "./<filename>"
        if (file_len + 3 > out_len)
            return -1;
        out[0] = '.';
        out[1] = '/';
        for (int i = 0; i < file_len; ++i)
            out[2 + i] = filename[i];
        out[2 + file_len] = '\0';
        return 0;
    }
    for (int i = 0; i < file_len; ++i)
        out[dir_len + i] = filename[i];
    out[dir_len + file_len] = '\0';
    return 0;
}

bool kokoro_file_exists(const char* path) {
    if (!path)
        return false;
    FILE* f = std::fopen(path, "rb");
    if (!f)
        return false;
    std::fclose(f);
    return true;
}

} // namespace

extern "C" bool crispasr_kokoro_lang_is_german(const char* lang) {
    if (!lang)
        return false;
    if (lang[0] != 'd' || lang[1] != 'e')
        return false;
    char c = lang[2];
    return c == '\0' || c == '-' || c == '_';
}

extern "C" bool crispasr_kokoro_lang_has_native_voice(const char* lang) {
    if (!lang || !*lang)
        return false;
    static const char* kNative[] = {"en", "es", "fr", "hi", "it", "ja", "pt", "cmn", "zh"};
    for (const char* p : kNative) {
        int n = 0;
        while (p[n])
            ++n;
        bool match = true;
        for (int i = 0; i < n; ++i) {
            if (lang[i] != p[i]) {
                match = false;
                break;
            }
        }
        if (!match)
            continue;
        char tail = lang[n];
        if (tail == '\0' || tail == '-' || tail == '_')
            return true;
    }
    return false;
}

extern "C" int crispasr_kokoro_resolve_model_for_lang(const char* model_path, const char* lang, char* out_path,
                                                      int out_path_len) {
    auto pass_through = [&](int rc) {
        if (out_path && out_path_len > 0 && model_path) {
            if (kokoro_copy_str(out_path, out_path_len, model_path) != 0)
                return -1;
        }
        return rc;
    };
    if (!model_path || !lang)
        return pass_through(1);
    if (!crispasr_kokoro_lang_is_german(lang))
        return pass_through(1);
    const char* base = kokoro_basename(model_path);
    if (!kokoro_starts_with(base, "kokoro-82m"))
        return pass_through(1);
    char candidate[1024];
    if (kokoro_join_dir(candidate, (int)sizeof(candidate), model_path, "kokoro-de-hui-base-f16.gguf") != 0)
        return pass_through(1);
    if (!kokoro_file_exists(candidate))
        return pass_through(1);
    if (out_path && out_path_len > 0) {
        if (kokoro_copy_str(out_path, out_path_len, candidate) != 0)
            return -1;
    }
    return 0;
}

extern "C" int crispasr_kokoro_resolve_fallback_voice(const char* model_path, const char* lang, char* out_path,
                                                      int out_path_len, char* out_picked, int out_picked_len) {
    if (!model_path || !lang)
        return 2;
    if (crispasr_kokoro_lang_has_native_voice(lang))
        return 1;
    // Per-language candidate cascade.
    static const char* kGerman[] = {"df_victoria", "df_eva", "ff_siwis", nullptr};
    static const char* kGeneric[] = {"ff_siwis", nullptr};
    const char** cascade = crispasr_kokoro_lang_is_german(lang) ? kGerman : kGeneric;
    char fname[256];
    char candidate[1024];
    for (int i = 0; cascade[i]; ++i) {
        const char* name = cascade[i];
        // fname = "kokoro-voice-<name>.gguf"
        int nlen = 0;
        while (name[nlen])
            ++nlen;
        if ((int)sizeof(fname) < 13 + nlen + 5 + 1)
            continue;
        const char* prefix = "kokoro-voice-";
        int j = 0;
        while (prefix[j]) {
            fname[j] = prefix[j];
            ++j;
        }
        for (int k = 0; k < nlen; ++k)
            fname[j + k] = name[k];
        const char* suffix = ".gguf";
        int k = j + nlen;
        for (int s = 0; suffix[s]; ++s)
            fname[k++] = suffix[s];
        fname[k] = '\0';
        if (kokoro_join_dir(candidate, (int)sizeof(candidate), model_path, fname) != 0)
            continue;
        if (!kokoro_file_exists(candidate))
            continue;
        if (out_path && out_path_len > 0) {
            if (kokoro_copy_str(out_path, out_path_len, candidate) != 0)
                return -1;
        }
        if (out_picked && out_picked_len > 0) {
            if (kokoro_copy_str(out_picked, out_picked_len, name) != 0)
                return -1;
        }
        return 0;
    }
    return 2;
}
