// pokka_tts.cpp -- Pokka TTS runtime (bgub/pokka; Pokka Mini / Pokka). See pokka_tts.h and
// docs/pokka/PLAN.md, whose "Architecture" sections (with upstream file:line citations) every graph
// function below mirrors:
//   §1 prefix [bos_before_voice ; voice @ speaker_proj^T ; embed(ids)]   §2 backbone layer (4-norm
//   sandwich, gated attention, value residual, QK-norm, interleaved RoPE, GQA)   §3 Prefix-LM mask
//   §4 out_norm / EOS / 1-step LSD flow head   §5 generation loop   §6 Pokka Vocos + 4-quarter iSTFT.
//
// Env: CRISPASR_POKKA_DEBUG=1 per-chunk timing; CRISPASR_POKKA_STEP_GRAPH=0 rebuilds the decode graph every
// frame (legacy) instead of reusing one cached graph per 32-position KV bucket; CRISPASR_POKKA_ISTFT=cpu uses the CPU DFT
// instead of the in-graph iSTFT GEMM.

#include "pokka_tts.h"

#include "pokka_frontend.h"
#ifdef POKKA_HAVE_JA
#include "core/crispasr_sha256.h"
#include "pokka_ja.h"
#endif
#include "pokka_rng.h"

#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int> kv_int_array(gguf_context* g, const char* key) {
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
        case GGUF_TYPE_UINT8:
            out.push_back(((const uint8_t*)d)[i]);
            break;
        default:
            return {};
        }
    }
    return out;
}

struct layer_w {
    ggml_tensor *norm1, *norm1_post, *norm2, *norm2_post;
    ggml_tensor *in_proj, *out_proj, *q_norm, *k_norm;
    ggml_tensor* v_res; // [n_kv] logits, layers >= 1
    ggml_tensor *linear1, *linear2;
};

struct vocos_block {
    ggml_tensor *dw_w, *dw_b, *ln_w, *ln_b, *pw1_w, *pw1_b, *pw2_w, *pw2_b, *gamma;
};

struct conv_w {
    ggml_tensor *w = nullptr, *b = nullptr; // w ne = [K, Cin, Cout]
};

struct mimi_layer {
    ggml_tensor *n1_w, *n1_b, *n2_w, *n2_b, *in_proj, *out_proj, *ls1, *ls2, *lin1, *lin2;
};

struct voice_preset {
    std::string id, name, lang, variety, gender, license;
    std::vector<float> lat; // [T, 32]
};

} // namespace

#ifdef POKKA_HAVE_JA
// Paths are UTF-8 (CLI, C API); on Windows a std::string path would be read in the ANSI code page.
static std::filesystem::path u8p(const std::string& s) {
    return std::filesystem::u8path(s);
}

#endif

struct pokka_tts_context {
#ifdef POKKA_HAVE_JA
    std::unique_ptr<pokka_ja::Analyzer> ja; // Japanese readings (Open JTalk dictionary companion)
#endif
    std::string ja_dict, ja_sudachi;                 // extracted companion directories
    std::string ja_dict_pending, ja_sudachi_pending; // discovered at init, loaded on the first Japanese text
    pokka_tts_context_params p;
    ggml_backend_t backend = nullptr;
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    core_gguf::tensor_map T;
    std::string path;

    // hparams
    int D = 640, L = 12, NH = 10, NKV = 2, HD = 64, FF = 1920, LAT = 32, C = 768, FDEPTH = 6;
    float rms_eps = 1e-6f, rope_theta = 10000.0f, flow_ln_eps = 1e-6f;
    bool four_norm = true, gated = true, value_res = true;
    // vocos
    int VD = 640, VL = 10, VUP = 8, NFFT = 960, HOP = 240, VK = 7, VPRE = 3, VPRE_RP = 1;
    int VLOOK = 2; // pokka.vocos.lookahead_frames: latent frames the vocoder looks ahead (streaming finality)
    float v_ln_eps = 1e-6f, logmag_min = -12.0f, logmag_max = 6.0f;
    std::vector<int> right_pads{1, 1, 1, 1, 1, 1, 0, 0, 0, 0};

    // weights
    ggml_tensor *embed = nullptr, *bos_before_voice = nullptr, *speaker_proj = nullptr, *input_linear = nullptr;
    ggml_tensor *out_norm = nullptr, *eos_w = nullptr, *eos_b = nullptr;
    std::vector<layer_w> layers;
    ggml_tensor *t_const = nullptr, *cond_w = nullptr, *cond_b = nullptr, *inp_w = nullptr, *inp_b = nullptr;
    std::vector<ggml_tensor*> rb_ada_w, rb_ada_b, rb_ln_w, rb_ln_b, rb_m0_w, rb_m0_b, rb_m2_w, rb_m2_b;
    ggml_tensor *fin_ada_w = nullptr, *fin_ada_b = nullptr, *fin_w = nullptr, *fin_b = nullptr;
    ggml_tensor *v_pre_b = nullptr, *v_pre_ln_w = nullptr, *v_pre_ln_b = nullptr, *v_up_w = nullptr, *v_up_b = nullptr,
                *v_up_ln_w = nullptr, *v_up_ln_b = nullptr, *v_fin_ln_w = nullptr, *v_fin_ln_b = nullptr,
                *v_head_w = nullptr, *v_head_b = nullptr;
    std::vector<vocos_block> vblocks;
    // Mimi encoder (voice cloning, PLAN §7)
    bool has_mimi = false;
    conv_w m_init, m_final, m_down;             // SEANet init (k7), final (k3); downsample (k32 s16, no bias)
    conv_w m_res_a[3], m_res_b[3], m_stride[3]; // per stage: residual k3 / k1, strided conv k = 2 * ratio
    int m_ratios[3] = {4, 5, 6};
    std::vector<mimi_layer> m_layers;
    int m_heads = 8, m_context = 250;
    float m_rope_theta = 10000.0f, voice_clone_seconds = 5.0f;
    ggml_gallocr_t ga_mimi = nullptr;
    // derived (own buffer): pre_conv kernel reordered to [VPRE*LAT, VD] for one mul_mat over an im2col input
    ggml_context* cctx = nullptr;
    ggml_backend_buffer_t cbuf = nullptr;
    ggml_tensor* v_pre_w2 = nullptr;
    ggml_tensor* irfft_basis = nullptr; // (2*NB, NFFT): [re | im] -> windowed irfft frame (graph iSTFT)
    bool istft_graph = true;            // CRISPASR_POKKA_ISTFT=cpu: legacy CPU DFT path
    std::vector<float> bos_emb, emb_mean, emb_std, window;

    // voices + frontend
    std::vector<voice_preset> voices;
    std::map<std::string, std::string> default_by_lang, default_by_variety;
    std::vector<float> cur_voice; // [T, 32]
    std::string cur_voice_id;
    bool voice_explicit = false; // false: each synthesis uses its language / variety default preset
    std::string voice_info_buf;
    pokka_fe::Frontend fe;
    bool fe_ok = false;

    // KV cache (own buffer)
    ggml_context* kctx = nullptr;
    ggml_backend_buffer_t kbuf = nullptr;
    std::vector<ggml_tensor*> kc, vc; // (HD, max_ctx, NKV)
    int max_ctx = 0, n_past = 0;
    // persistent graph allocators
    ggml_gallocr_t ga_bb = nullptr, ga_voc = nullptr, ga_misc = nullptr;
    // cached single-frame decode graph (input_linear + backbone + EOS + flow), rebuilt only when the KV
    // length crosses a 32-position bucket; the K/V write position is a runtime input (ggml_set_rows).
    struct {
        ggml_context* ctx = nullptr;
        ggml_cgraph* gf = nullptr;
        int Lkb = 0;
        ggml_tensor *lat_in = nullptr, *pos = nullptr, *idx = nullptr, *mask = nullptr, *nz = nullptr;
        ggml_tensor *z = nullptr, *eos = nullptr, *lat = nullptr;
    } sg;
    ggml_gallocr_t ga_step = nullptr;
    bool step_graph = true; // CRISPASR_POKKA_STEP_GRAPH=0: rebuild the decode graph every frame (legacy)
};

// ===========================================================================
// Loading
// ===========================================================================

static ggml_tensor* req(pokka_tts_context* c, const std::string& n) {
    return core_gguf::require(c->T, n.c_str(), "pokka");
}

static bool load_model(pokka_tts_context* c, const char* path) {
    gguf_context* g = core_gguf::open_metadata(path);
    if (!g)
        return false;
    if (core_gguf::kv_str(g, "general.architecture", "") != "pokka") {
        fprintf(stderr, "pokka-tts: '%s' is not a pokka GGUF\n", path);
        core_gguf::free_metadata(g);
        return false;
    }
    if (core_gguf::kv_bool(g, "pokka.frontend_only", false)) {
        fprintf(stderr, "pokka-tts: '%s' is a frontend-only GGUF (no weights)\n", path);
        core_gguf::free_metadata(g);
        return false;
    }
    auto U = [&](const char* k, int d) { return (int)core_gguf::kv_u32(g, k, (uint32_t)d); };
    auto F = [&](const char* k, float d) { return core_gguf::kv_f32(g, k, d); };
    auto B = [&](const char* k, bool d) { return core_gguf::kv_bool(g, k, d); };
    c->D = U("pokka.d_model", c->D);
    c->L = U("pokka.n_layers", c->L);
    c->NH = U("pokka.n_heads", c->NH);
    c->NKV = U("pokka.n_kv_heads", c->NKV);
    c->HD = U("pokka.head_dim", c->HD);
    c->FF = U("pokka.ff_dim", c->FF);
    c->LAT = U("pokka.latent_dim", c->LAT);
    c->rms_eps = F("pokka.rms_eps", c->rms_eps);
    c->rope_theta = F("pokka.rope_theta", c->rope_theta);
    c->four_norm = B("pokka.four_norm", true);
    c->gated = B("pokka.gated_attn", true);
    c->value_res = B("pokka.value_residual", true);
    c->C = U("pokka.flow.dim", c->C);
    c->FDEPTH = U("pokka.flow.depth", c->FDEPTH);
    c->flow_ln_eps = F("pokka.flow.ln_eps", c->flow_ln_eps);
    if (U("pokka.flow.lsd_decode_steps", 1) != 1) {
        fprintf(stderr, "pokka-tts: only 1-step LSD decoding is implemented\n");
        core_gguf::free_metadata(g);
        return false;
    }
    c->VD = U("pokka.vocos.dim", c->VD);
    c->VL = U("pokka.vocos.n_layers", c->VL);
    c->VUP = U("pokka.vocos.upsample_factor", c->VUP);
    c->NFFT = U("pokka.vocos.n_fft", c->NFFT);
    c->HOP = U("pokka.vocos.hop_length", c->HOP);
    c->VK = U("pokka.vocos.kernel_size", c->VK);
    c->VPRE = U("pokka.vocos.pre_kernel_size", c->VPRE);
    c->VPRE_RP = U("pokka.vocos.pre_right_pad", c->VPRE_RP);
    c->VLOOK = U("pokka.vocos.lookahead_frames", c->VLOOK);
    c->v_ln_eps = F("pokka.vocos.ln_eps", c->v_ln_eps);
    c->logmag_min = F("pokka.vocos.log_mag_min", c->logmag_min);
    c->logmag_max = F("pokka.vocos.log_mag_max", c->logmag_max);
    c->m_heads = U("pokka.mimi.xfmr_num_heads", c->m_heads);
    c->m_context = U("pokka.mimi.xfmr_context", c->m_context);
    c->m_rope_theta = F("pokka.mimi.xfmr_max_period", c->m_rope_theta);
    c->voice_clone_seconds = F("pokka.voice_clone_max_seconds", c->voice_clone_seconds);
    auto rp = kv_int_array(g, "pokka.vocos.block_right_pads");
    if (!rp.empty())
        c->right_pads = rp;
    // voices metadata
    auto ids = core_gguf::kv_str_array(g, "pokka.voices.ids");
    auto names = core_gguf::kv_str_array(g, "pokka.voices.names");
    auto langs = core_gguf::kv_str_array(g, "pokka.voices.langs");
    auto vars = core_gguf::kv_str_array(g, "pokka.voices.varieties");
    auto genders = core_gguf::kv_str_array(g, "pokka.voices.genders");
    auto lic = core_gguf::kv_str_array(g, "pokka.voices.licenses");
    auto at = [](const std::vector<std::string>& v, size_t i) { return i < v.size() ? v[i] : std::string(); };
    for (size_t i = 0; i < ids.size(); i++)
        c->voices.push_back({ids[i], at(names, i), at(langs, i), at(vars, i), at(genders, i), at(lic, i), {}});
    for (const auto& kvs : core_gguf::kv_str_array(g, "pokka.voices.default_by_lang")) {
        const size_t eq = kvs.find('=');
        if (eq != std::string::npos)
            c->default_by_lang[kvs.substr(0, eq)] = kvs.substr(eq + 1);
    }
    for (const auto& kvs : core_gguf::kv_str_array(g, "pokka.voices.default_by_variety")) {
        const size_t eq = kvs.find('=');
        if (eq != std::string::npos)
            c->default_by_variety[kvs.substr(0, eq)] = kvs.substr(eq + 1);
    }
    core_gguf::free_metadata(g);
    if (c->right_pads.size() != (size_t)c->VL || c->NH % c->NKV != 0) {
        fprintf(stderr, "pokka-tts: inconsistent hyper-parameters\n");
        return false;
    }

    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path, c->backend, "pokka", wl))
        return false;
    c->wctx = wl.ctx;
    c->wbuf = wl.buf;
    c->T = std::move(wl.tensors);
    auto opt = [&](const std::string& n) { return core_gguf::try_get(c->T, n.c_str()); };

    c->embed = req(c, "flow_lm.conditioner.embed.weight");
    c->bos_before_voice = req(c, "flow_lm.bos_before_voice");
    c->speaker_proj = req(c, "flow_lm.speaker_proj.weight");
    c->input_linear = req(c, "flow_lm.input_linear.weight");
    c->out_norm = req(c, "flow_lm.out_norm.weight");
    c->eos_w = req(c, "flow_lm.out_eos.weight");
    c->eos_b = req(c, "flow_lm.out_eos.bias");
    c->layers.resize(c->L);
    for (int i = 0; i < c->L; i++) {
        const std::string p = "flow_lm.transformer.layers." + std::to_string(i) + ".";
        auto& l = c->layers[i];
        l.norm1 = req(c, p + "norm1.weight");
        l.norm2 = req(c, p + "norm2.weight");
        l.norm1_post = c->four_norm ? req(c, p + "norm1_post.weight") : nullptr;
        l.norm2_post = c->four_norm ? req(c, p + "norm2_post.weight") : nullptr;
        l.in_proj = req(c, p + "self_attn.in_proj.weight");
        l.out_proj = req(c, p + "self_attn.out_proj.weight");
        l.q_norm = opt(p + "self_attn.q_norm.weight");
        l.k_norm = opt(p + "self_attn.k_norm.weight");
        l.v_res = (c->value_res && i > 0) ? req(c, p + "self_attn.v_res_logit") : nullptr;
        l.linear1 = req(c, p + "linear1.weight");
        l.linear2 = req(c, p + "linear2.weight");
    }
    const std::string f = "flow_lm.flow_net.";
    c->t_const = req(c, f + "t_const");
    c->cond_w = req(c, f + "cond_embed.weight");
    c->cond_b = req(c, f + "cond_embed.bias");
    c->inp_w = req(c, f + "input_proj.weight");
    c->inp_b = req(c, f + "input_proj.bias");
    for (int b = 0; b < c->FDEPTH; b++) {
        const std::string r = f + "res_blocks." + std::to_string(b) + ".";
        c->rb_ada_w.push_back(req(c, r + "adaLN_modulation.1.weight"));
        c->rb_ada_b.push_back(req(c, r + "adaLN_modulation.1.bias"));
        c->rb_ln_w.push_back(req(c, r + "in_ln.weight"));
        c->rb_ln_b.push_back(req(c, r + "in_ln.bias"));
        c->rb_m0_w.push_back(req(c, r + "mlp.0.weight"));
        c->rb_m0_b.push_back(req(c, r + "mlp.0.bias"));
        c->rb_m2_w.push_back(req(c, r + "mlp.2.weight"));
        c->rb_m2_b.push_back(req(c, r + "mlp.2.bias"));
    }
    c->fin_ada_w = req(c, f + "final_layer.adaLN_modulation.1.weight");
    c->fin_ada_b = req(c, f + "final_layer.adaLN_modulation.1.bias");
    c->fin_w = req(c, f + "final_layer.linear.weight");
    c->fin_b = req(c, f + "final_layer.linear.bias");
    // vocos
    ggml_tensor* v_pre_w = req(c, "vocos.pre_conv.conv.weight");
    c->v_pre_b = req(c, "vocos.pre_conv.conv.bias");
    c->v_pre_ln_w = req(c, "vocos.pre_norm.weight");
    c->v_pre_ln_b = req(c, "vocos.pre_norm.bias");
    c->v_up_w = req(c, "vocos.up_proj.weight");
    c->v_up_b = req(c, "vocos.up_proj.bias");
    c->v_up_ln_w = req(c, "vocos.up_norm.weight");
    c->v_up_ln_b = req(c, "vocos.up_norm.bias");
    c->v_fin_ln_w = req(c, "vocos.final_norm.weight");
    c->v_fin_ln_b = req(c, "vocos.final_norm.bias");
    c->v_head_w = req(c, "vocos.head.weight");
    c->v_head_b = req(c, "vocos.head.bias");
    for (int i = 0; i < c->VL; i++) {
        const std::string b = "vocos.blocks." + std::to_string(i) + ".";
        c->vblocks.push_back({req(c, b + "dwconv.conv.weight"), req(c, b + "dwconv.conv.bias"),
                              req(c, b + "norm.weight"), req(c, b + "norm.bias"), req(c, b + "pwconv1.weight"),
                              req(c, b + "pwconv1.bias"), req(c, b + "pwconv2.weight"), req(c, b + "pwconv2.bias"),
                              req(c, b + "gamma")});
    }
    ggml_tensor* win = req(c, "vocos.window_norm");
    ggml_tensor *bos = req(c, "flow_lm.bos_emb"), *mean = req(c, "flow_lm.emb_mean"), *std_ = req(c, "flow_lm.emb_std");
    for (auto* t : {c->embed, c->t_const, v_pre_w, win, bos, mean, std_, c->v_head_w})
        if (!t)
            return false;
    auto get_f32 = [](ggml_tensor* t, std::vector<float>& out) {
        out.resize(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
        } else if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(out.size());
            ggml_backend_tensor_get(t, h.data(), 0, ggml_nbytes(t));
            for (size_t i = 0; i < h.size(); i++)
                out[i] = ggml_fp16_to_fp32(h[i]);
        } else {
            return false;
        }
        return true;
    };
    std::vector<float> prew;
    if (!get_f32(bos, c->bos_emb) || !get_f32(mean, c->emb_mean) || !get_f32(std_, c->emb_std) ||
        !get_f32(win, c->window) || !get_f32(v_pre_w, prew))
        return false;
    // pre_conv kernel torch [VD, LAT, VPRE] -> [VPRE*LAT (fast), VD]: row (k*LAT + ci) for one im2col matmul
    c->cctx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    c->v_pre_w2 = ggml_new_tensor_2d(c->cctx, GGML_TYPE_F32, c->VPRE * c->LAT, c->VD);
    const int NB = c->NFFT / 2 + 1;
    c->irfft_basis = ggml_new_tensor_2d(c->cctx, GGML_TYPE_F32, 2 * NB, c->NFFT);
    c->cbuf = ggml_backend_alloc_ctx_tensors(c->cctx, c->backend);
    if (!c->cbuf)
        return false;
    std::vector<float> w2((size_t)c->VPRE * c->LAT * c->VD);
    for (int co = 0; co < c->VD; co++)
        for (int ci = 0; ci < c->LAT; ci++)
            for (int k = 0; k < c->VPRE; k++)
                w2[(size_t)co * c->VPRE * c->LAT + k * c->LAT + ci] = prew[((size_t)co * c->LAT + ci) * c->VPRE + k];
    ggml_backend_tensor_set(c->v_pre_w2, w2.data(), 0, w2.size() * sizeof(float));
    // irfft as a GEMM: frame[n] = window[n]/N * (sum_k w_k (re_k cos(2pi kn/N) - im_k sin(2pi kn/N))),
    // w_k = 1 for DC/Nyquist (their imaginary parts are ignored, as torch.fft.irfft does), else 2.
    {
        const int N = c->NFFT;
        std::vector<float> bs((size_t)2 * NB * N);
        for (int n = 0; n < N; n++)
            for (int k = 0; k < NB; k++) {
                const double a = 2.0 * kPi * (double)((int64_t)k * n % N) / (double)N;
                const bool edge = (k == 0 || (N % 2 == 0 && k == N / 2));
                const double sc = (edge ? 1.0 : 2.0) / N * c->window[n];
                bs[(size_t)n * 2 * NB + k] = (float)(sc * std::cos(a));
                bs[(size_t)n * 2 * NB + NB + k] = edge ? 0.0f : (float)(-sc * std::sin(a));
            }
        ggml_backend_tensor_set(c->irfft_basis, bs.data(), 0, bs.size() * sizeof(float));
    }
    if (const char* e = std::getenv("CRISPASR_POKKA_STEP_GRAPH"))
        c->step_graph = std::strcmp(e, "0") != 0;
    if (const char* e = std::getenv("CRISPASR_POKKA_ISTFT"))
        c->istft_graph = std::strcmp(e, "cpu") != 0;
    // Mimi encoder (optional: only GGUFs converted with it support cloning)
    {
        auto cw = [&](const std::string& n, bool bias) {
            conv_w r;
            r.w = opt("mimi." + n + ".weight");
            r.b = bias ? opt("mimi." + n + ".bias") : nullptr;
            return r;
        };
        c->m_init = cw("encoder.model.0.conv", true);
        c->m_final = cw("encoder.model.11.conv", true);
        c->m_down = cw("downsample.conv", false);
        bool ok = c->m_init.w && c->m_init.b && c->m_final.w && c->m_final.b && c->m_down.w;
        for (int s = 0; s < 3; s++) {
            const int base = 1 + 3 * s;
            c->m_res_a[s] = cw("encoder.model." + std::to_string(base) + ".block.1.conv", true);
            c->m_res_b[s] = cw("encoder.model." + std::to_string(base) + ".block.3.conv", true);
            c->m_stride[s] = cw("encoder.model." + std::to_string(base + 2) + ".conv", true);
            ok = ok && c->m_res_a[s].w && c->m_res_a[s].b && c->m_res_b[s].w && c->m_res_b[s].b && c->m_stride[s].w &&
                 c->m_stride[s].b && c->m_stride[s].w->ne[0] == 2 * c->m_ratios[s];
        }
        for (int i = 0; ok; i++) {
            const std::string p = "mimi.encoder_transformer.transformer.layers." + std::to_string(i) + ".";
            mimi_layer l{opt(p + "norm1.weight"),
                         opt(p + "norm1.bias"),
                         opt(p + "norm2.weight"),
                         opt(p + "norm2.bias"),
                         opt(p + "self_attn.in_proj.weight"),
                         opt(p + "self_attn.out_proj.weight"),
                         opt(p + "layer_scale_1.scale"),
                         opt(p + "layer_scale_2.scale"),
                         opt(p + "linear1.weight"),
                         opt(p + "linear2.weight")};
            if (!l.in_proj)
                break;
            c->m_layers.push_back(l);
        }
        c->has_mimi = ok && c->m_layers.size() == 2 && c->m_down.w->ne[0] == 32;
    }
    // voice presets
    for (auto& v : c->voices) {
        ggml_tensor* t = opt("voice." + v.id);
        if (!t || t->ne[0] != c->LAT || !get_f32(t, v.lat)) {
            fprintf(stderr, "pokka-tts: voice preset '%s' missing or malformed\n", v.id.c_str());
            return false;
        }
    }
    return true;
}

// ===========================================================================
// Graph helpers
// ===========================================================================

static ggml_tensor* rmsn(ggml_context* g, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(g, ggml_rms_norm(g, x, eps), w);
}

static ggml_tensor* lnorm(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b, float eps) {
    ggml_tensor* y = ggml_norm(g, x, eps);
    if (w)
        y = ggml_mul(g, y, w);
    if (b)
        y = ggml_add(g, y, b);
    return y;
}

static ggml_tensor* linb(ggml_context* g, ggml_tensor* w, ggml_tensor* x, ggml_tensor* b) {
    ggml_tensor* y = ggml_mul_mat(g, w, x);
    return b ? ggml_add(g, y, b) : y;
}

static bool compute(pokka_tts_context* c, ggml_cgraph* gf, ggml_gallocr_t& ga,
                    const std::function<void()>& set_inputs) {
    if (!ga)
        ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!ga || !ggml_gallocr_alloc_graph(ga, gf))
        return false;
    set_inputs();
    if (core_cpu_backend::is_cpu(c->backend))
        core_cpu_backend::set_n_threads(c->backend, c->p.n_threads);
    return ggml_backend_graph_compute(c->backend, gf) == GGML_STATUS_SUCCESS;
}

static std::vector<float> read(ggml_tensor* t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

struct stage_list {
    std::vector<std::pair<std::string, ggml_tensor*>> v;
    ggml_context* g = nullptr;
    ggml_cgraph* gf = nullptr;
    bool on = false;
    void add(const std::string& name, ggml_tensor* t) {
        if (!on)
            return;
        ggml_tensor* s = ggml_cont(g, t);
        ggml_set_output(s);
        ggml_build_forward_expand(gf, s);
        v.push_back({name, s});
    }
    void emit(pokka_tts_stage_cb cb, void* ud) {
        for (auto& st : v) {
            auto b = read(st.second);
            cb(st.first.c_str(), b.data(), (int)st.second->ne[1], (int)st.second->ne[0], ud);
        }
    }
};

static bool ensure_kv(pokka_tts_context* c, int need) {
    if (c->kbuf && need <= c->max_ctx)
        return true;
    if (c->sg.ctx) { // the cached step graph references the old KV tensors
        ggml_free(c->sg.ctx);
        c->sg.ctx = nullptr;
    }
    if (c->kbuf)
        ggml_backend_buffer_free(c->kbuf);
    if (c->kctx)
        ggml_free(c->kctx);
    c->kc.clear();
    c->vc.clear();
    const int mx = ((need + 63) / 64) * 64;
    c->kctx = ggml_init({(size_t)(2 * c->L + 2) * ggml_tensor_overhead(), nullptr, true});
    for (int i = 0; i < c->L; i++) {
        c->kc.push_back(ggml_new_tensor_3d(c->kctx, GGML_TYPE_F32, c->HD, mx, c->NKV));
        c->vc.push_back(ggml_new_tensor_3d(c->kctx, GGML_TYPE_F32, c->HD, mx, c->NKV));
    }
    c->kbuf = ggml_backend_alloc_ctx_tensors(c->kctx, c->backend);
    if (!c->kbuf)
        return false;
    ggml_backend_buffer_clear(c->kbuf, 0);
    c->max_ctx = mx;
    return true;
}

// ===========================================================================
// Backbone step (PLAN §2/§3) + out_norm + EOS + flow head (§4).
// x_in: (D, T) rows at absolute positions n_past..n_past+T-1. Prefill (n_past == 0) passes the
// prefix length P so rows < P attend bidirectionally among themselves.
// Returns the LAST row's hidden, eos logit and latent (noise + velocity).
// ===========================================================================

struct step_out {
    std::vector<float> hidden; // D
    float eos = 0.0f;
    std::vector<float> lat; // LAT
};

struct bb_outs {
    ggml_tensor *z, *eos, *lat;
};

// Backbone + out_norm + EOS + flow head graph over x (D, T). Lk = KV length the attention reads (mask is
// (Lk, T)); K/V of the T rows are written at n_past (static) or at the I64 rows kv_idx (runtime input).
static bb_outs build_bb(pokka_tts_context* c, ggml_context* g, ggml_cgraph* gf, stage_list& st, ggml_tensor* x,
                        ggml_tensor* pos, ggml_tensor* mask, ggml_tensor* nz, int T, int Lk, int n_past,
                        ggml_tensor* kv_idx, bool layer_stages, bool flow_stages) {
    const int D = c->D, HD = c->HD, NH = c->NH, NKV = c->NKV;
    const float scale = 1.0f / std::sqrt((float)HD);
    ggml_tensor* v0 = nullptr; // layer 0's raw V for these rows (value residual)
    for (int il = 0; il < c->L; il++) {
        const auto& l = c->layers[il];
        ggml_tensor* h = rmsn(g, x, l.norm1, c->rms_eps);
        ggml_tensor* pr = ggml_mul_mat(g, l.in_proj, h); // (D + gate + 2*KV, T): [Q | gate | K | V]
        const size_t es = ggml_element_size(pr);
        const int GD = c->gated ? D : 0, KVD = NKV * HD;
        ggml_tensor* q = ggml_cont(g, ggml_view_2d(g, pr, D, T, pr->nb[1], 0));
        ggml_tensor* gt = c->gated ? ggml_cont(g, ggml_view_2d(g, pr, D, T, pr->nb[1], (size_t)D * es)) : nullptr;
        ggml_tensor* k = ggml_cont(g, ggml_view_2d(g, pr, KVD, T, pr->nb[1], (size_t)(D + GD) * es));
        ggml_tensor* v = ggml_cont(g, ggml_view_2d(g, pr, KVD, T, pr->nb[1], (size_t)(D + GD + KVD) * es));
        v = ggml_reshape_3d(g, v, HD, NKV, T);
        if (il == 0) {
            v0 = v;
        } else if (l.v_res) {
            // v = (1 - λ) v + λ v0,  λ = sigmoid(v_res_logit[kv head])  (on the raw projection)
            ggml_tensor* lam = ggml_reshape_3d(g, ggml_sigmoid(g, l.v_res), 1, NKV, 1);
            v = ggml_add(g, v, ggml_mul(g, ggml_sub(g, v0, v), lam));
        }
        q = ggml_reshape_3d(g, q, HD, NH, T);
        k = ggml_reshape_3d(g, k, HD, NKV, T);
        if (l.q_norm)
            q = rmsn(g, q, l.q_norm, c->rms_eps);
        if (l.k_norm)
            k = rmsn(g, k, l.k_norm, c->rms_eps);
        // interleaved pairs (2i, 2i+1): ggml NORMAL rope
        q = ggml_rope_ext(g, q, pos, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, c->rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        k = ggml_rope_ext(g, k, pos, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, c->rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        ggml_tensor *ck = c->kc[il], *cv = c->vc[il];
        if (kv_idx) { // cached step graph: write position is a runtime input
            ggml_build_forward_expand(gf, ggml_set_rows(g, ck, ggml_cont(g, ggml_permute(g, k, 0, 2, 1, 3)), kv_idx));
            ggml_build_forward_expand(gf, ggml_set_rows(g, cv, ggml_cont(g, ggml_permute(g, v, 0, 2, 1, 3)), kv_idx));
        } else {
            ggml_build_forward_expand(
                gf, ggml_cpy(g, ggml_permute(g, k, 0, 2, 1, 3),
                             ggml_view_3d(g, ck, HD, T, NKV, ck->nb[1], ck->nb[2], (size_t)n_past * ck->nb[1])));
            ggml_build_forward_expand(
                gf, ggml_cpy(g, ggml_permute(g, v, 0, 2, 1, 3),
                             ggml_view_3d(g, cv, HD, T, NKV, cv->nb[1], cv->nb[2], (size_t)n_past * cv->nb[1])));
        }
        ggml_tensor* ka = ggml_view_3d(g, ck, HD, Lk, NKV, ck->nb[1], ck->nb[2], 0);
        ggml_tensor* va = ggml_view_3d(g, cv, HD, Lk, NKV, cv->nb[1], cv->nb[2], 0);
        ggml_tensor* qp = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // (HD, T, NH)
        ggml_tensor* kq = ggml_mul_mat(g, ka, qp);                      // (Lk, T, NH); head h -> kv h / (NH/NKV)
        kq = ggml_soft_max_ext(g, kq, mask, scale, 0.0f);
        ggml_tensor* vt = ggml_cont(g, ggml_permute(g, va, 1, 0, 2, 3)); // (Lk, HD, NKV)
        ggml_tensor* o = ggml_mul_mat(g, vt, kq);                        // (HD, T, NH)
        o = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, o, 0, 2, 1, 3)), D, T);
        if (gt)
            o = ggml_mul(g, o, ggml_sigmoid(g, gt)); // elementwise gate before out_proj
        ggml_tensor* u = ggml_mul_mat(g, l.out_proj, o);
        if (l.norm1_post)
            u = rmsn(g, u, l.norm1_post, c->rms_eps);
        x = ggml_add(g, x, u);
        ggml_tensor* ab = ggml_mul_mat(g, l.linear1, rmsn(g, x, l.norm2, c->rms_eps)); // (2FF, T)
        ggml_tensor* a = ggml_view_2d(g, ab, c->FF, T, ab->nb[1], 0);
        ggml_tensor* b = ggml_view_2d(g, ab, c->FF, T, ab->nb[1], (size_t)c->FF * ggml_element_size(ab));
        ggml_tensor* fo = ggml_mul_mat(g, l.linear2, ggml_mul(g, ggml_silu(g, ggml_cont(g, a)), ggml_cont(g, b)));
        if (l.norm2_post)
            fo = rmsn(g, fo, l.norm2_post, c->rms_eps);
        x = ggml_add(g, x, fo);
        if (layer_stages)
            st.add("bb_layer_" + std::to_string(il), x);
    }
    ggml_tensor* xn = rmsn(g, x, c->out_norm, c->rms_eps);
    if (layer_stages)
        st.add("bb_out_norm", xn);
    ggml_tensor* z = ggml_cont(g, ggml_view_2d(g, xn, D, 1, xn->nb[1], (size_t)(T - 1) * xn->nb[1]));
    ggml_set_output(z);
    ggml_build_forward_expand(gf, z);
    ggml_tensor* eos = linb(g, c->eos_w, z, c->eos_b);
    ggml_set_output(eos);
    ggml_build_forward_expand(gf, eos);
    // ---- 1-step LSD flow head (SimpleMLPAdaLN), s = 0, t = 1 ----
    ggml_tensor* y = ggml_add(g, linb(g, c->cond_w, z, c->cond_b), c->t_const); // (C, 1)
    ggml_tensor* sy = ggml_silu(g, y);
    ggml_tensor* xf = linb(g, c->inp_w, nz, c->inp_b);
    if (flow_stages) {
        st.add("flow_y", y);
        st.add("flow_x_in", xf);
    }
    for (int bk = 0; bk < c->FDEPTH; bk++) {
        ggml_tensor* mod = linb(g, c->rb_ada_w[bk], sy, c->rb_ada_b[bk]); // (3C, 1): shift | scale | gate
        const size_t mes = ggml_element_size(mod);
        ggml_tensor* sh = ggml_view_1d(g, mod, c->C, 0);
        ggml_tensor* sc = ggml_view_1d(g, mod, c->C, (size_t)c->C * mes);
        ggml_tensor* ga = ggml_view_1d(g, mod, c->C, (size_t)2 * c->C * mes);
        ggml_tensor* hh = lnorm(g, xf, c->rb_ln_w[bk], c->rb_ln_b[bk], c->flow_ln_eps);
        hh = ggml_add(g, ggml_mul(g, hh, ggml_scale_bias(g, sc, 1.0f, 1.0f)), sh); // * (1 + scale) + shift
        hh = linb(g, c->rb_m2_w[bk], ggml_silu(g, linb(g, c->rb_m0_w[bk], hh, c->rb_m0_b[bk])), c->rb_m2_b[bk]);
        xf = ggml_add(g, xf, ggml_mul(g, hh, ga));
        if (flow_stages)
            st.add("flow_res_" + std::to_string(bk), xf);
    }
    ggml_tensor* fm = linb(g, c->fin_ada_w, sy, c->fin_ada_b); // (2C, 1): shift | scale
    const size_t fes = ggml_element_size(fm);
    ggml_tensor* fsh = ggml_view_1d(g, fm, c->C, 0);
    ggml_tensor* fsc = ggml_view_1d(g, fm, c->C, (size_t)c->C * fes);
    ggml_tensor* hf =
        ggml_add(g, ggml_mul(g, ggml_norm(g, xf, c->flow_ln_eps), ggml_scale_bias(g, fsc, 1.0f, 1.0f)), fsh);
    ggml_tensor* vel = linb(g, c->fin_w, hf, c->fin_b); // (LAT, 1)
    if (flow_stages)
        st.add("flow_vel", vel);
    ggml_tensor* lat = ggml_add(g, nz, vel);
    ggml_set_output(lat);
    ggml_build_forward_expand(gf, lat);
    return {z, eos, lat};
}

static bool backbone_step(pokka_tts_context* c, const std::vector<float>& x_in, int T, int P,
                          const std::vector<float>& noise, step_out& out, pokka_tts_stage_cb cb, void* ud,
                          bool layer_stages, bool flow_stages) {
    const int D = c->D, n_past = c->n_past, Lk = n_past + T;
    if (Lk > c->max_ctx)
        return false;
    ggml_context* g =
        ggml_init({(size_t)8192 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph_custom(g, 16384, false);
    stage_list st{{}, g, gf, cb != nullptr};
    ggml_tensor* inp = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, T);
    ggml_set_input(inp);
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, T);
    ggml_set_input(pos);
    ggml_tensor* mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, Lk, T);
    ggml_set_input(mask);
    ggml_tensor* nz = ggml_new_tensor_2d(g, GGML_TYPE_F32, c->LAT, 1);
    ggml_set_input(nz);
    const bb_outs bo = build_bb(c, g, gf, st, inp, pos, mask, nz, T, Lk, n_past, nullptr, layer_stages, flow_stages);
    ggml_tensor *z = bo.z, *eos = bo.eos, *lat = bo.lat;

    const bool ok = compute(c, gf, c->ga_bb, [&]() {
        ggml_backend_tensor_set(inp, x_in.data(), 0, (size_t)D * T * sizeof(float));
        std::vector<int32_t> pv(T);
        for (int i = 0; i < T; i++)
            pv[i] = n_past + i;
        ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
        // Prefix-LM: allowed(q, k) = k <= q  ||  (q < P && k < P)   (absolute positions)
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> mv((size_t)Lk * T);
        for (int t = 0; t < T; t++) {
            const int qa = n_past + t;
            for (int k = 0; k < Lk; k++)
                mv[(size_t)t * Lk + k] = (k <= qa || (qa < P && k < P)) ? 0.0f : ninf;
        }
        ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(float));
        ggml_backend_tensor_set(nz, noise.data(), 0, (size_t)c->LAT * sizeof(float));
    });
    if (ok) {
        out.hidden = read(z);
        out.eos = read(eos)[0];
        out.lat = read(lat);
        if (cb)
            st.emit(cb, ud);
        c->n_past = Lk;
    } else {
        fprintf(stderr, "pokka-tts: backbone compute failed\n");
    }
    ggml_free(g);
    return ok;
}

// One generated frame on the cached step graph: x = input_linear(lat_in) at position n_past.
static bool decode_step(pokka_tts_context* c, const std::vector<float>& lat_in, const std::vector<float>& noise,
                        step_out& out) {
    auto& sg = c->sg;
    const int n_past = c->n_past, Lk = n_past + 1, Lkb = std::min(c->max_ctx, ((Lk + 31) / 32) * 32);
    if (Lk > c->max_ctx)
        return false;
    if (!sg.ctx || sg.Lkb != Lkb) {
        if (sg.ctx)
            ggml_free(sg.ctx);
        sg.ctx = ggml_init(
            {(size_t)8192 * ggml_tensor_overhead() + ggml_graph_overhead_custom(16384, false), nullptr, true});
        ggml_context* g = sg.ctx;
        sg.gf = ggml_new_graph_custom(g, 16384, false);
        sg.Lkb = Lkb;
        sg.lat_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, c->LAT, 1);
        sg.pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, 1);
        sg.idx = ggml_new_tensor_2d(g, GGML_TYPE_I64, 1, 1);
        sg.mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, Lkb, 1);
        sg.nz = ggml_new_tensor_2d(g, GGML_TYPE_F32, c->LAT, 1);
        for (auto* t : {sg.lat_in, sg.pos, sg.idx, sg.mask, sg.nz})
            ggml_set_input(t);
        stage_list st{{}, g, sg.gf, false};
        ggml_tensor* x = ggml_mul_mat(g, c->input_linear, sg.lat_in);
        const bb_outs bo = build_bb(c, g, sg.gf, st, x, sg.pos, sg.mask, sg.nz, 1, Lkb, n_past, sg.idx, false, false);
        sg.z = bo.z;
        sg.eos = bo.eos;
        sg.lat = bo.lat;
        if (!c->ga_step)
            c->ga_step = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
        if (!c->ga_step || !ggml_gallocr_alloc_graph(c->ga_step, sg.gf)) {
            ggml_free(sg.ctx);
            sg.ctx = nullptr;
            return false;
        }
    }
    ggml_backend_tensor_set(sg.lat_in, lat_in.data(), 0, (size_t)c->LAT * sizeof(float));
    const int32_t p = n_past;
    const int64_t ix = n_past;
    ggml_backend_tensor_set(sg.pos, &p, 0, sizeof(p));
    ggml_backend_tensor_set(sg.idx, &ix, 0, sizeof(ix));
    std::vector<float> mv(Lkb);
    for (int k = 0; k < Lkb; k++)
        mv[k] = k <= n_past ? 0.0f : -std::numeric_limits<float>::infinity();
    ggml_backend_tensor_set(sg.mask, mv.data(), 0, mv.size() * sizeof(float));
    ggml_backend_tensor_set(sg.nz, noise.data(), 0, (size_t)c->LAT * sizeof(float));
    if (core_cpu_backend::is_cpu(c->backend))
        core_cpu_backend::set_n_threads(c->backend, c->p.n_threads);
    if (ggml_backend_graph_compute(c->backend, sg.gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "pokka-tts: decode step compute failed\n");
        return false;
    }
    out.hidden = read(sg.z);
    out.eos = read(sg.eos)[0];
    out.lat = read(sg.lat);
    c->n_past = Lk;
    return true;
}

// Prefix rows (PLAN §1): [bos_before_voice ; voice @ speaker_proj^T ; embed(ids)] -> (D, P) column-major.
static bool build_prefix(pokka_tts_context* c, const std::vector<float>& voice, const std::vector<int32_t>& ids,
                         std::vector<float>& prefix, std::vector<float>& step0, pokka_tts_stage_cb cb, void* ud) {
    const int D = c->D, Tv = (int)(voice.size() / c->LAT), N = (int)ids.size();
    ggml_context* g = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_tensor* vin = Tv > 0 ? ggml_new_tensor_2d(g, GGML_TYPE_F32, c->LAT, Tv) : nullptr;
    ggml_tensor* idx = ggml_new_tensor_1d(g, GGML_TYPE_I32, std::max(1, N));
    ggml_tensor* bos = ggml_new_tensor_2d(g, GGML_TYPE_F32, c->LAT, 1);
    for (auto* t : {vin, idx, bos})
        if (t)
            ggml_set_input(t);
    ggml_tensor* ve = vin ? ggml_mul_mat(g, c->speaker_proj, vin) : nullptr; // (D, Tv)
    ggml_tensor* te = ggml_get_rows(g, c->embed, idx);
    if (te->type != GGML_TYPE_F32)
        te = ggml_cast(g, te, GGML_TYPE_F32);
    ggml_tensor* s0 = ggml_mul_mat(g, c->input_linear, bos); // (D, 1)
    for (auto* t : {ve, te, s0})
        if (t) {
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
        }
    const bool ok = compute(c, gf, c->ga_misc, [&]() {
        if (vin)
            ggml_backend_tensor_set(vin, voice.data(), 0, voice.size() * sizeof(float));
        std::vector<int32_t> iv(ids.begin(), ids.end());
        if (iv.empty())
            iv.push_back(0);
        ggml_backend_tensor_set(idx, iv.data(), 0, iv.size() * sizeof(int32_t));
        ggml_backend_tensor_set(bos, c->bos_emb.data(), 0, c->bos_emb.size() * sizeof(float));
    });
    if (ok) {
        std::vector<float> bb(D);
        ggml_backend_tensor_get(c->bos_before_voice, bb.data(), 0, (size_t)D * sizeof(float));
        prefix = bb;
        std::vector<float> vv = ve ? read(ve) : std::vector<float>();
        std::vector<float> tt = read(te);
        tt.resize((size_t)N * D);
        prefix.insert(prefix.end(), vv.begin(), vv.end());
        prefix.insert(prefix.end(), tt.begin(), tt.end());
        step0 = read(s0);
        if (cb) {
            cb("text_embeds", tt.data(), N, D, ud);
            if (Tv > 0)
                cb("voice_embeds", vv.data(), Tv, D, ud);
            cb("prefix_embeds", prefix.data(), (int)(prefix.size() / D), D, ud);
            cb("step0_input", step0.data(), 1, D, ud);
        }
    }
    ggml_free(g);
    return ok;
}

static bool input_linear(pokka_tts_context* c, const std::vector<float>& lat, std::vector<float>& out) {
    ggml_context* g = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_tensor* in = ggml_new_tensor_2d(g, GGML_TYPE_F32, c->LAT, 1);
    ggml_set_input(in);
    ggml_tensor* y = ggml_mul_mat(g, c->input_linear, in);
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);
    const bool ok =
        compute(c, gf, c->ga_misc, [&]() { ggml_backend_tensor_set(in, lat.data(), 0, lat.size() * sizeof(float)); });
    if (ok)
        out = read(y);
    ggml_free(g);
    return ok;
}

// ===========================================================================
// Pokka Vocos (PLAN §6): de-normalised latents (F, 32) -> F * up * hop samples.
// ===========================================================================

static bool vocos(pokka_tts_context* c, const std::vector<float>& lat_dn, int F, std::vector<float>& audio,
                  pokka_tts_stage_cb cb, void* ud) {
    const int LAT = c->LAT, VD = c->VD, KP = c->VPRE, TT = F * c->VUP, NB = c->NFFT / 2 + 1;
    audio.clear();
    if (F <= 0)
        return true;
    // im2col for pre_conv (k=KP, left pad KP-1-rp, right pad rp; zeros)
    const int lp = KP - 1 - c->VPRE_RP;
    std::vector<float> col((size_t)KP * LAT * F, 0.0f);
    for (int t = 0; t < F; t++)
        for (int k = 0; k < KP; k++) {
            const int src = t + k - lp;
            if (src < 0 || src >= F)
                continue;
            for (int ci = 0; ci < LAT; ci++)
                col[(size_t)t * KP * LAT + k * LAT + ci] = lat_dn[(size_t)src * LAT + ci];
        }
    ggml_context* g =
        ggml_init({(size_t)2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph_custom(g, 4096, false);
    stage_list st{{}, g, gf, cb != nullptr};
    ggml_tensor* in = ggml_new_tensor_2d(g, GGML_TYPE_F32, KP * LAT, F);
    ggml_set_input(in);
    ggml_tensor* h = ggml_add(g, ggml_mul_mat(g, c->v_pre_w2, in), c->v_pre_b); // (VD, F)
    st.add("vocos_pre_conv", h);
    h = lnorm(g, h, c->v_pre_ln_w, c->v_pre_ln_b, c->v_ln_eps);
    st.add("vocos_pre_norm", h);
    h = linb(g, c->v_up_w, h, c->v_up_b); // (VD * up, F)
    h = ggml_reshape_2d(g, h, VD, TT);    // frame f -> rows f*up .. f*up+up-1
    h = lnorm(g, h, c->v_up_ln_w, c->v_up_ln_b, c->v_ln_eps);
    st.add("vocos_up", h);
    for (int i = 0; i < c->VL; i++) {
        const auto& b = c->vblocks[i];
        const int rp = c->right_pads[i], lpad = c->VK - 1 - rp;
        ggml_tensor* r = h;
        ggml_tensor* ht = ggml_cont(g, ggml_transpose(g, h));              // (TT, VD)
        ggml_tensor* sx = ggml_pad_ext(g, ht, lpad, rp, 0, 0, 0, 0, 0, 0); // (TT + VK - 1, VD)
        ggml_tensor* kern = ggml_reshape_2d(g, b.dw_w, c->VK, VD);
        if (kern->type != GGML_TYPE_F32)
            kern = ggml_cast(g, kern, GGML_TYPE_F32);
        ggml_tensor* y = ggml_ssm_conv(g, ggml_reshape_3d(g, sx, TT + c->VK - 1, VD, 1), kern); // (VD, TT, 1)
        y = ggml_add(g, ggml_reshape_2d(g, y, VD, TT), b.dw_b);
        y = lnorm(g, y, b.ln_w, b.ln_b, c->v_ln_eps);
        y = linb(g, b.pw2_w, ggml_gelu_erf(g, linb(g, b.pw1_w, y, b.pw1_b)), b.pw2_b);
        h = ggml_add(g, r, ggml_mul(g, y, b.gamma));
        st.add("vocos_block_" + std::to_string(i), h);
    }
    h = lnorm(g, h, c->v_fin_ln_w, c->v_fin_ln_b, c->v_ln_eps);
    st.add("vocos_final_norm", h);
    ggml_tensor* sp = ggml_cont(g, linb(g, c->v_head_w, h, c->v_head_b)); // (2*NB, TT)
    ggml_set_output(sp);
    ggml_build_forward_expand(gf, sp);
    ggml_tensor* frames = nullptr; // (NFFT, TT) windowed irfft frames
    if (c->istft_graph) {
        const size_t es = ggml_element_size(sp);
        ggml_tensor* lm = ggml_view_2d(g, sp, NB, TT, sp->nb[1], 0);
        ggml_tensor* ph = ggml_view_2d(g, sp, NB, TT, sp->nb[1], (size_t)NB * es);
        ggml_tensor* mag = ggml_exp(g, ggml_clamp(g, ggml_cont(g, lm), c->logmag_min, c->logmag_max));
        ph = ggml_cont(g, ph);
        ggml_tensor* ri = ggml_concat(g, ggml_mul(g, mag, ggml_cos(g, ph)), ggml_mul(g, mag, ggml_sin(g, ph)), 0);
        frames = ggml_mul_mat(g, c->irfft_basis, ri);
        ggml_set_output(frames);
        ggml_build_forward_expand(gf, frames);
    }
    const bool ok =
        compute(c, gf, c->ga_voc, [&]() { ggml_backend_tensor_set(in, col.data(), 0, col.size() * sizeof(float)); });
    std::vector<float> spec, frv;
    if (ok) {
        if (cb || !frames)
            spec = read(sp);
        if (frames)
            frv = read(frames);
        if (cb) {
            st.emit(cb, ud);
            cb("vocos_head", spec.data(), TT, 2 * NB, ud);
        }
    }
    ggml_free(g);
    if (!ok)
        return false;
    const int drop = 2 * c->HOP;
    if (frames) {
        // overlap-add at hop, drop the first istft_lookahead (2) hops: exactly TT * hop samples.
        const int N = c->NFFT, H = c->HOP;
        std::vector<float> acc((size_t)(TT + 4) * H + N, 0.0f);
        for (int f = 0; f < TT; f++) {
            const float* fp = &frv[(size_t)f * N];
            float* ap = &acc[(size_t)f * H];
            for (int n = 0; n < N; n++)
                ap[n] += fp[n];
        }
        audio.assign(acc.begin() + drop, acc.begin() + drop + (size_t)TT * H);
        if (cb)
            cb("audio_raw", audio.data(), 1, (int)audio.size(), ud);
        return true;
    }
    // spec = exp(clamp(log_mag)) * e^{i phase}; frame = irfft(spec, n_fft) * window_norm; overlap-add at hop;
    // drop the first istft_lookahead (2) hops: exactly TT * hop samples.
    const int N = c->NFFT, H = c->HOP;
    std::vector<float> ct((size_t)NB * N), sn((size_t)NB * N);
    for (int k = 0; k < NB; k++)
        for (int n = 0; n < N; n++) {
            const double a = 2.0 * kPi * (double)((int64_t)k * n % N) / (double)N;
            ct[(size_t)k * N + n] = (float)std::cos(a);
            sn[(size_t)k * N + n] = (float)std::sin(a);
        }
    std::vector<std::vector<double>> fr(TT, std::vector<double>(N));
    auto work = [&](int f0, int f1) {
        std::vector<double> re(NB), im(NB);
        for (int f = f0; f < f1; f++) {
            const float* colp = &spec[(size_t)f * 2 * NB];
            for (int k = 0; k < NB; k++) {
                const double lm = std::min<double>(std::max<double>(colp[k], c->logmag_min), c->logmag_max);
                const double mag = std::exp(lm), ph = colp[NB + k];
                re[k] = mag * std::cos(ph);
                im[k] = mag * std::sin(ph);
            }
            for (int n = 0; n < N; n++) {
                double v = re[0] + re[NB - 1] * ((n & 1) ? -1.0 : 1.0);
                for (int k = 1; k < NB - 1; k++)
                    v += 2.0 * (re[k] * ct[(size_t)k * N + n] - im[k] * sn[(size_t)k * N + n]);
                fr[f][n] = v / N * (double)c->window[n];
            }
        }
    };
    const int nt = std::max(1, std::min(c->p.n_threads, TT));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++)
        th.emplace_back(work, (int)((int64_t)TT * i / nt), (int)((int64_t)TT * (i + 1) / nt));
    for (auto& t : th)
        t.join();
    std::vector<double> acc((size_t)(TT + 4) * H + N, 0.0);
    for (int f = 0; f < TT; f++)
        for (int n = 0; n < N; n++)
            acc[(size_t)f * H + n] += fr[f][n];
    audio.resize((size_t)TT * H);
    for (size_t i = 0; i < audio.size(); i++)
        audio[i] = (float)acc[i + drop];
    if (cb)
        cb("audio_raw", audio.data(), 1, (int)audio.size(), ud);
    return true;
}

// ===========================================================================
// Mimi encoder (PLAN §7; R:mimi.rs CpuMimiEncoder, F:models/mimi.py encode_to_latent): 24 kHz PCM ->
// raw [T, 32] voice latents. Activations stay time-fastest (ne = [T, C]) for ggml_conv_1d.
// Every conv is causal: left pad K - stride; zeros, except the final bias-free downsample, which repeats
// the first frame (pad_mode "replicate"; R:mimi.rs:146-157). Input zero-padded to a multiple of 1920.
// ===========================================================================

static ggml_tensor* mimi_conv(ggml_context* g, ggml_tensor* x, const conv_w& cw, int stride, bool replicate) {
    const int K = (int)cw.w->ne[0], C = (int)x->ne[1], T = (int)x->ne[0], pad = K - stride;
    if (pad > 0) {
        if (replicate) {
            ggml_tensor* first = ggml_view_2d(g, x, 1, C, x->nb[1], 0);
            x = ggml_concat(g, ggml_repeat_4d(g, first, pad, C, 1, 1), x, 0);
        } else {
            x = ggml_pad_ext(g, x, pad, 0, 0, 0, 0, 0, 0, 0);
        }
    }
    (void)T;
    ggml_tensor* y = ggml_conv_1d(g, cw.w, x, stride, 0, 1); // [T_out, Cout, 1]
    y = ggml_reshape_2d(g, y, y->ne[0], y->ne[1]);
    if (cw.b)
        y = ggml_add(g, y, ggml_reshape_2d(g, cw.b, 1, cw.b->ne[0]));
    return y;
}

static bool mimi_encode(pokka_tts_context* c, const float* pcm, int n, std::vector<float>& lat_out,
                        pokka_tts_stage_cb cb, void* ud) {
    if (!c->has_mimi) {
        fprintf(stderr, "pokka-tts: this GGUF has no Mimi encoder (convert without --no-mimi-encoder)\n");
        return false;
    }
    const int T0 = ((n + 1919) / 1920) * 1920;
    if (n <= 0 || T0 / 120 > 4096)
        return false;
    ggml_context* g =
        ggml_init({(size_t)1024 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false), nullptr, true});
    ggml_cgraph* gf = ggml_new_graph_custom(g, 2048, false);
    stage_list st{{}, g, gf, cb != nullptr};
    ggml_tensor* in = ggml_new_tensor_2d(g, GGML_TYPE_F32, T0, 1);
    ggml_set_input(in);
    ggml_tensor* x = mimi_conv(g, in, c->m_init, 1, false); // [T, 64]
    for (int s = 0; s < 3; s++) {
        ggml_tensor* h = mimi_conv(g, ggml_elu(g, x), c->m_res_a[s], 1, false);
        h = mimi_conv(g, ggml_elu(g, h), c->m_res_b[s], 1, false);
        x = ggml_elu(g, ggml_add(g, x, h));
        x = mimi_conv(g, x, c->m_stride[s], c->m_ratios[s], false);
    }
    x = mimi_conv(g, ggml_elu(g, x), c->m_final, 1, false); // [T_enc, 512]
    const int TE = (int)x->ne[0], D = (int)x->ne[1], H = c->m_heads, HD = D / H;
    ggml_tensor* xs = ggml_cont(g, ggml_transpose(g, x)); // [512, T_enc]
    st.add("clone_seanet", xs);
    ggml_tensor* pos = ggml_new_tensor_1d(g, GGML_TYPE_I32, TE);
    ggml_set_input(pos);
    ggml_tensor* mask = ggml_new_tensor_2d(g, GGML_TYPE_F32, TE, TE);
    ggml_set_input(mask);
    for (const auto& l : c->m_layers) {
        ggml_tensor* h = lnorm(g, xs, l.n1_w, l.n1_b, 1e-5f);
        ggml_tensor* qkv = ggml_mul_mat(g, l.in_proj, h); // [3D, T]
        const size_t es = ggml_element_size(qkv);
        auto part = [&](int i) {
            return ggml_reshape_3d(g, ggml_cont(g, ggml_view_2d(g, qkv, D, TE, qkv->nb[1], (size_t)i * D * es)), HD, H,
                                   TE);
        };
        ggml_tensor *q = part(0), *k = part(1), *v = part(2);
        q = ggml_rope_ext(g, q, pos, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, c->m_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        k = ggml_rope_ext(g, k, pos, nullptr, HD, GGML_ROPE_TYPE_NORMAL, 0, c->m_rope_theta, 1.0f, 0.0f, 1.0f, 0.0f,
                          0.0f);
        ggml_tensor* qp = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // [HD, T, H]
        ggml_tensor* kp = ggml_cont(g, ggml_permute(g, k, 0, 2, 1, 3));
        ggml_tensor* kq = ggml_soft_max_ext(g, ggml_mul_mat(g, kp, qp), mask, 1.0f / std::sqrt((float)HD), 0.0f);
        ggml_tensor* vt = ggml_cont(g, ggml_permute(g, v, 1, 2, 0, 3)); // [T, HD, H]
        ggml_tensor* o = ggml_mul_mat(g, vt, kq);                       // [HD, T, H]
        o = ggml_reshape_2d(g, ggml_cont(g, ggml_permute(g, o, 0, 2, 1, 3)), D, TE);
        xs = ggml_add(g, xs, ggml_mul(g, ggml_mul_mat(g, l.out_proj, o), l.ls1));
        h = lnorm(g, xs, l.n2_w, l.n2_b, 1e-5f);
        h = ggml_mul_mat(g, l.lin2, ggml_gelu_erf(g, ggml_mul_mat(g, l.lin1, h)));
        xs = ggml_add(g, xs, ggml_mul(g, h, l.ls2));
    }
    st.add("clone_xfmr", xs);
    ggml_tensor* lat = mimi_conv(g, ggml_cont(g, ggml_transpose(g, xs)), c->m_down, 16, true); // [T, 32]
    lat = ggml_cont(g, ggml_transpose(g, lat));                                                // [32, T]
    ggml_set_output(lat);
    ggml_build_forward_expand(gf, lat);
    std::vector<float> pcm_pad((size_t)T0, 0.0f);
    std::copy(pcm, pcm + n, pcm_pad.begin());
    const bool ok = compute(c, gf, c->ga_mimi, [&]() {
        ggml_backend_tensor_set(in, pcm_pad.data(), 0, pcm_pad.size() * sizeof(float));
        std::vector<int32_t> pv(TE);
        for (int i = 0; i < TE; i++)
            pv[i] = i;
        ggml_backend_tensor_set(pos, pv.data(), 0, pv.size() * sizeof(int32_t));
        // causal, sliding context: key k visible to query q iff q - context < k <= q
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> mv((size_t)TE * TE);
        for (int q = 0; q < TE; q++)
            for (int k = 0; k < TE; k++)
                mv[(size_t)q * TE + k] = (k <= q && k > q - c->m_context) ? 0.0f : ninf;
        ggml_backend_tensor_set(mask, mv.data(), 0, mv.size() * sizeof(float));
    });
    if (ok) {
        lat_out = read(lat);
        if (cb) {
            st.emit(cb, ud);
            cb("voice_latents", lat_out.data(), (int)(lat_out.size() / c->LAT), c->LAT, ud);
        }
    } else {
        fprintf(stderr, "pokka-tts: Mimi encoder compute failed\n");
    }
    ggml_free(g);
    return ok;
}

// ===========================================================================
// One chunk (PLAN §5): prefill + AR frames + Vocos. forced_* for the diff harness.
// ===========================================================================

static bool run_chunk(pokka_tts_context* c, const std::vector<int32_t>& ids, const std::vector<float>& voice,
                      uint64_t seed, const float* forced_noise, int n_noise, const float* forced_lat, int n_forced,
                      int flow_detail, std::vector<float>& audio, int* n_frames_out, pokka_tts_stage_cb cb, void* ud,
                      const std::function<bool(const float* lat_denorm)>* on_frame = nullptr) {
    const double t0 = now_ms();
    // per-frame flow_* stages are collected over frames 0..flow_detail-1 and delivered once as (K, cols)
    struct flow_acc {
        pokka_tts_stage_cb cb;
        void* ud;
        std::vector<std::string> order;
        std::map<std::string, std::pair<int, std::vector<float>>> rows;
    } fa{cb, ud, {}, {}};
    auto acc_cb = [](const char* name, const float* data, int rows, int cols, void* u) {
        auto* a = (flow_acc*)u;
        if (std::strncmp(name, "flow_", 5) != 0) {
            a->cb(name, data, rows, cols, a->ud);
            return;
        }
        auto it = a->rows.find(name);
        if (it == a->rows.end()) {
            a->order.push_back(name);
            it = a->rows.emplace(name, std::make_pair(cols, std::vector<float>())).first;
        }
        it->second.second.insert(it->second.second.end(), data, data + (size_t)rows * cols);
    };
    std::vector<float> prefix, step0;
    if (!build_prefix(c, voice, ids, prefix, step0, cb, ud))
        return false;
    const int P = (int)(prefix.size() / c->D);
    const int max_steps = n_forced > 0 ? n_forced : std::max(1, c->p.max_steps);
    if (!ensure_kv(c, P + 1 + max_steps + 2))
        return false;
    ggml_backend_buffer_clear(c->kbuf, 0);
    c->n_past = 0;
    pokka_rng::SimpleRng rng(seed);
    const float nstd = c->p.temperature > 0 ? std::sqrt(c->p.temperature) : 0.0f;
    std::vector<float> lats, hid, eosv, noises, noise(c->LAT);
    int eos_trigger = -1;
    std::vector<float> x = prefix;
    x.insert(x.end(), step0.begin(), step0.end());
    std::vector<float> next; // previous frame's latent (backbone input of the next frame)
    for (int step = 0; step < max_steps; step++) {
        if (n_forced <= 0 && eos_trigger >= 0 && step >= eos_trigger + c->p.steps_after_eos)
            break;
        if (forced_noise && step < n_noise) {
            std::copy(forced_noise + (size_t)step * c->LAT, forced_noise + (size_t)(step + 1) * c->LAT, noise.begin());
            rng.fill_normal(noise.data(), 0, 0.0f); // keep the key schedule aligned (no-op draw)
        } else if (nstd > 0) {
            rng.fill_normal(noise.data(), noise.size(), nstd);
        } else {
            std::fill(noise.begin(), noise.end(), 0.0f);
        }
        step_out so;
        const bool stages = cb != nullptr && (step == 0 || step < flow_detail);
        if (step > 0 && c->step_graph && !stages) {
            if (!decode_step(c, next, noise, so))
                return false;
        } else {
            if (step > 0 && !input_linear(c, next, x))
                return false;
            if (!backbone_step(c, x, step == 0 ? P + 1 : 1, step == 0 ? P : 0, noise, so,
                               cb ? (pokka_tts_stage_cb)acc_cb : nullptr, &fa, step == 0 && cb != nullptr,
                               cb != nullptr && step < flow_detail))
                return false;
        }
        noises.insert(noises.end(), noise.begin(), noise.end());
        hid.insert(hid.end(), so.hidden.begin(), so.hidden.end());
        eosv.push_back(so.eos);
        lats.insert(lats.end(), so.lat.begin(), so.lat.end());
        if (eos_trigger < 0 && step >= c->p.min_steps_before_eos && so.eos > c->p.eos_threshold)
            eos_trigger = step;
        if (on_frame) { // streaming: hand the de-normalised latent over; false = stop
            std::vector<float> dnf(c->LAT);
            for (int j = 0; j < c->LAT; j++)
                dnf[j] = so.lat[j] * c->emb_std[j] + c->emb_mean[j];
            if (!(*on_frame)(dnf.data()))
                break;
        }
        // next input: the normalised latent (teacher-forced when given)
        next = so.lat;
        if (forced_lat && step < n_forced)
            next.assign(forced_lat + (size_t)step * c->LAT, forced_lat + (size_t)(step + 1) * c->LAT);
    }
    const int F = (int)(lats.size() / c->LAT);
    if (cb) {
        cb("hidden", hid.data(), F, c->D, ud);
        cb("eos_logits", eosv.data(), F, 1, ud);
        cb("noise", noises.data(), F, c->LAT, ud);
        cb("latents", lats.data(), F, c->LAT, ud);
        std::vector<float> tc(c->C);
        ggml_backend_tensor_get(c->t_const, tc.data(), 0, tc.size() * sizeof(float));
        cb("flow_t_const", tc.data(), 1, c->C, ud);
        for (const auto& name : fa.order) {
            const auto& r = fa.rows[name];
            cb(name.c_str(), r.second.data(), (int)(r.second.size() / r.first), r.first, ud);
        }
    }
    // vocoder input: the generated (or forced) normalised latents, de-normalised
    const float* src = (forced_lat && n_forced > 0) ? forced_lat : lats.data();
    std::vector<float> dn((size_t)F * c->LAT);
    for (int f = 0; f < F; f++)
        for (int j = 0; j < c->LAT; j++)
            dn[(size_t)f * c->LAT + j] = src[(size_t)f * c->LAT + j] * c->emb_std[j] + c->emb_mean[j];
    if (cb)
        cb("latents_denorm", dn.data(), F, c->LAT, ud);
    const double t1 = now_ms();
    if (on_frame) { // the streamer ran the vocoder as the frames arrived
        audio.clear();
        if (n_frames_out)
            *n_frames_out = F;
        return true;
    }
    if (!vocos(c, dn, F, audio, cb, ud))
        return false;
    if (n_frames_out)
        *n_frames_out = F;
    if (std::getenv("CRISPASR_POKKA_DEBUG"))
        fprintf(stderr, "pokka-tts: prefix %d, %d frames (eos at %d), generate %.0f ms, vocos %.0f ms\n", P, F,
                eos_trigger, t1 - t0, now_ms() - t1);
    return true;
}

// ---- streaming (upstream model.rs stream_until + vocos decode_step / flush, frontend.rs StreamSilenceTrimmer) ----

// model.rs has_speech_energy: any 10 ms hop above -46 dBFS RMS
static bool has_speech_energy(const std::vector<float>& pcm) {
    const size_t HOP = 240;
    const float THR_SQ = 0.005f * 0.005f;
    if (pcm.empty())
        return false;
    const size_t nf = pcm.size() / HOP;
    if (nf > 0) {
        for (size_t f = 0; f < nf; f++) {
            float ss = 0.0f;
            for (size_t i = 0; i < HOP; i++)
                ss += pcm[f * HOP + i] * pcm[f * HOP + i];
            if (ss > THR_SQ * (float)HOP)
                return true;
        }
        return false;
    }
    float ss = 0.0f;
    for (float x : pcm)
        ss += x * x;
    return ss > THR_SQ * (float)pcm.size();
}

// frontend.rs apply_fade_in / apply_fade_out (raised cosine, at most a quarter of the block)
static void fade_in(std::vector<float>& pcm, size_t fade) {
    const size_t k = std::min(fade, pcm.size() / 4);
    if (k <= 1)
        return;
    for (size_t i = 0; i < k; i++)
        pcm[i] *= 0.5f - 0.5f * std::cos(3.14159265358979323846f * (float)i / (float)(k - 1));
}
static void fade_out(std::vector<float>& pcm, size_t fade) {
    const size_t n = pcm.size(), k = std::min(fade, n / 4);
    if (k <= 1)
        return;
    for (size_t i = 0; i < k; i++)
        pcm[n - 1 - i] *= 0.5f - 0.5f * std::cos(3.14159265358979323846f * (float)i / (float)(k - 1));
}

// frontend.rs StreamSilenceTrimmer: drops leading dead air (30 ms cushion), holds trailing silence until speech
// resumes or the chunk ends (then 50 ms + fade-out). Analysis hops are aligned to each pushed block, as upstream.
struct StreamTrimmer {
    static constexpr size_t HOP = 240, LEAD_PAD = 720, TRAIL_PAD = 1200;
    static constexpr float THR = 0.005f;
    size_t fade;
    bool started = false;
    std::vector<float> lead_ring, pending_tail;
    explicit StreamTrimmer(size_t f) : fade(f) {}
    std::vector<float> push(const std::vector<float>& pcm) {
        std::vector<float> out;
        if (pcm.empty())
            return out;
        const size_t nf = pcm.size() / HOP;
        long first_act = -1, last_act = -1;
        if (nf > 0) {
            for (size_t f = 0; f < nf; f++) {
                float s = 0.0f;
                for (size_t i = 0; i < HOP; i++)
                    s += pcm[f * HOP + i] * pcm[f * HOP + i];
                if (std::sqrt(s / (float)HOP) > THR) {
                    if (first_act < 0)
                        first_act = (long)f;
                    last_act = (long)f;
                }
            }
        } else {
            float s = 0.0f;
            for (float x : pcm)
                s += x * x;
            if (std::sqrt(s / (float)pcm.size()) > THR)
                first_act = last_act = 0;
        }
        if (!started) {
            if (first_act < 0) {
                lead_ring.insert(lead_ring.end(), pcm.begin(), pcm.end());
                if (lead_ring.size() > LEAD_PAD)
                    lead_ring.erase(lead_ring.begin(), lead_ring.begin() + (long)(lead_ring.size() - LEAD_PAD));
                return out;
            }
            started = true;
            const long la = last_act >= 0 ? last_act : first_act;
            const size_t first_pos = (size_t)first_act * HOP;
            const size_t last_end = nf > 0 ? std::min((size_t)(la + 1) * HOP, pcm.size()) : pcm.size();
            std::vector<float> combined;
            combined.swap(lead_ring);
            const size_t lead_len = combined.size();
            combined.insert(combined.end(), pcm.begin(), pcm.begin() + (long)last_end);
            const size_t start = lead_len + first_pos > LEAD_PAD ? lead_len + first_pos - LEAD_PAD : 0;
            out.assign(combined.begin() + (long)start, combined.end());
            if (fade > 0)
                fade_in(out, fade);
            pending_tail.assign(pcm.begin() + (long)last_end, pcm.end());
            return out;
        }
        if (last_act < 0) {
            pending_tail.insert(pending_tail.end(), pcm.begin(), pcm.end());
            return out;
        }
        const size_t last_end = nf > 0 ? std::min((size_t)(last_act + 1) * HOP, pcm.size()) : pcm.size();
        out.swap(pending_tail);
        out.insert(out.end(), pcm.begin(), pcm.begin() + (long)last_end);
        pending_tail.assign(pcm.begin() + (long)last_end, pcm.end());
        return out;
    }
    std::vector<float> finish() {
        std::vector<float> out;
        if (started) {
            if (pending_tail.empty())
                return out;
            out.assign(pending_tail.begin(), pending_tail.begin() + (long)std::min(pending_tail.size(), TRAIL_PAD));
            if (fade > 0)
                fade_out(out, fade);
        } else {
            out.swap(lead_ring);
        }
        return out;
    }
};

// Streams one chunk's audio as upstream stream_until does: the first emission after lookahead + 1 frames, then
// every frame until speech starts (or lookahead + 9 frames), then every `chunk_frames`; the rest at the end
// (frames still buffered, then the lookahead tail). Each emission is rendered by our offline vocoder over a
// window that starts `kContext` frames before the first sample not yet emitted (the vocoder's receptive field is
// ~8 frames), so the emissions concatenate to the offline vocoder output of the chunk.
struct VocosStreamer {
    static constexpr int kContext = 12;
    pokka_tts_context* c;
    std::function<bool(std::vector<float>&)> emit; // false = stop
    std::vector<float> dn;
    int F = 0, buffered = 0, chunk_frames = 4;
    size_t emitted = 0;
    bool first_emitted = false, speech_started = false, stopped = false, failed = false;
    size_t spf() const { return (size_t)c->VUP * c->HOP; }
    size_t final_samples() const { return F > c->VLOOK ? (size_t)(F - c->VLOOK) * spf() : 0; }
    bool render(size_t limit, std::vector<float>& out) {
        out.clear();
        if (limit <= emitted)
            return true;
        const int ws = std::max(0, (int)(emitted / spf()) - kContext);
        std::vector<float> win(dn.begin() + (long)ws * c->LAT, dn.end()), audio;
        if (!vocos(c, win, F - ws, audio, nullptr, nullptr))
            return false;
        const size_t base = (size_t)ws * spf();
        out.assign(audio.begin() + (long)(emitted - base), audio.begin() + (long)(limit - base));
        emitted = limit;
        return true;
    }
    bool push(const float* frame) {
        dn.insert(dn.end(), frame, frame + c->LAT);
        F++;
        buffered++;
        const int prime = c->VLOOK + 1;
        const bool want =
            !first_emitted ? buffered >= prime : (!speech_started ? buffered >= 1 : buffered >= chunk_frames);
        if (!want)
            return true;
        buffered = 0;
        std::vector<float> pcm;
        if (!render(final_samples(), pcm)) {
            failed = true;
            return false;
        }
        if (pcm.empty())
            return true;
        first_emitted = true;
        if (!speech_started && (has_speech_energy(pcm) || F >= prime + 8))
            speech_started = true;
        if (!emit(pcm)) {
            stopped = true;
            return false;
        }
        return true;
    }
    bool finish() {
        if (stopped || failed)
            return !failed;
        std::vector<float> pcm;
        if (buffered > 0) {
            if (!render(final_samples(), pcm))
                return false;
            if (!pcm.empty() && !emit(pcm)) {
                stopped = true;
                return true;
            }
        }
        if (!render((size_t)F * spf(), pcm)) // vocoder flush: the lookahead tail
            return false;
        if (!pcm.empty() && !emit(pcm))
            stopped = true;
        return true;
    }
};

static void split_lang(const char* language, const char* variety, std::string& lang, std::string& var) {
    lang = (language && *language) ? language : "en"; // "auto" is kept, see settle_language
    var = variety ? variety : "";
    const size_t dash = lang.find_first_of("-_");
    if (dash != std::string::npos) {
        if (var.empty()) {
            var = lang.substr(0, dash) + "-" + lang.substr(dash + 1);
            for (size_t i = dash + 1; i < var.size(); i++)
                var[i] = (char)std::toupper((unsigned char)var[i]);
        }
        lang = lang.substr(0, dash);
    }
    for (auto& ch : lang)
        ch = (char)std::tolower((unsigned char)ch);
}

static const voice_preset* find_voice(pokka_tts_context* c, const std::string& id) {
    for (const auto& v : c->voices)
        if (v.id == id)
            return &v;
    return nullptr;
}

// resolve_voice: an explicit preset id, else the variety default, else the language default.
static const voice_preset* resolve_voice(pokka_tts_context* c, const std::string& key, const std::string& var) {
    if (const voice_preset* v = find_voice(c, key))
        return v;
    if (!var.empty()) {
        auto it = c->default_by_variety.find(var);
        if (it != c->default_by_variety.end())
            if (const voice_preset* v = find_voice(c, it->second))
                return v;
    }
    std::string lang = key;
    const size_t dash = lang.find_first_of("-_");
    if (dash != std::string::npos)
        lang = lang.substr(0, dash);
    auto it = c->default_by_lang.find(lang);
    if (it != c->default_by_lang.end())
        return find_voice(c, it->second);
    return nullptr; // like model.rs resolve_voice: no silent fallback to another language's voice
}

// Decides "auto" once for the whole text, so that the voice, the chunk size and the language of every chunk
// agree. Upstream asks again for each chunk, and one without a stop word ("25 Euro pro Monat") is then read as
// English in the middle of a German text. A language this model has no voice for is read as English.
static void settle_language(pokka_tts_context* c, const char* text, const std::string& var, std::string& lang) {
    if (lang != "auto")
        return;
    lang = pokka_fe::text_language(text ? text : "");
    if (!c->voice_explicit && !resolve_voice(c, lang, var))
        lang = "en";
}

// Default voice for a synthesis in `lang` / `var` when no voice was chosen explicitly (PokkaTTS._resolve_voice:
// voice None -> the language).
static const voice_preset* auto_voice(pokka_tts_context* c, const std::string& lang, const std::string& var) {
    const voice_preset* v = resolve_voice(c, lang, var);
    if (!v) {
        std::string have;
        for (const auto& kv : c->default_by_lang)
            have += (have.empty() ? "" : " ") + kv.first;
        fprintf(stderr,
                "pokka-tts: this model has no preset voice for language '%s' (preset languages: %s); pass a preset "
                "id or clone a voice from a recording\n",
                lang.c_str(), have.c_str());
    }
    return v;
}

static float* to_malloc(const std::vector<float>& v, int* n) {
    float* out = (float*)std::malloc(std::max<size_t>(1, v.size()) * sizeof(float));
    if (!out)
        return nullptr;
    std::copy(v.begin(), v.end(), out);
    if (n)
        *n = (int)v.size();
    return out;
}

// ===========================================================================
// C API
// ===========================================================================

extern "C" {

struct pokka_tts_context_params pokka_tts_context_default_params(void) {
    pokka_tts_context_params p{};
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = true;
    p.temperature = 0.25f;
    p.seed = 470;
    p.eos_threshold = -4.0f;
    p.min_steps_before_eos = 6;
    p.steps_after_eos = 2;
    p.max_steps = 300;
    p.max_tokens_per_chunk = 0; // 0: per language (default_max_tokens: 110 for yue, else 280)
    p.min_tokens_per_chunk = 25;
    p.trim_silence = true;
    p.pause_samples = 5280;
    p.paragraph_pause_samples = 10800;
    p.edge_fade_samples = 120;
    return p;
}

struct pokka_tts_context* pokka_tts_init_from_file(const char* path_model, struct pokka_tts_context_params params) {
    if (!path_model)
        return nullptr;
    auto* c = new pokka_tts_context();
    c->p = params;
    c->path = path_model;
    c->backend = params.use_gpu ? crispasr_init_gpu_backend(params.n_threads) : nullptr;
    if (!c->backend)
        c->backend = core_cpu_backend::init();
    if (!c->backend || !load_model(c, path_model)) {
        pokka_tts_free(c);
        return nullptr;
    }
    std::string err;
    c->fe_ok = c->fe.load_gguf(path_model, &err);
    if (!c->fe_ok)
        fprintf(stderr, "pokka-tts: text frontend unavailable (%s); token-id synthesis only\n", err.c_str());
#ifdef POKKA_HAVE_JA
    // Japanese companions, each optional (pokka_tts_set_ja_dict / pokka_tts_set_ja_sudachi can provide them later):
    // the Open JTalk dictionary (without it Japanese text fails) and Sudachi (without it the readings follow
    // pyopenjtalk-plus with use_sudachi_kanji_yomi=False). Looked up in the env variable, else next to the model;
    // only recorded here -- extracted, hash-checked and loaded on the first Japanese text (ensure_japanese).
    {
        const std::string dir = c->path.find_last_of("/\\") == std::string::npos
                                    ? std::string()
                                    : c->path.substr(0, c->path.find_last_of("/\\") + 1);
        auto discover = [&](const char* env, const char* stem, const char* probe_file, std::string& pending) {
            std::vector<std::string> cands;
            if (const char* e = std::getenv(env))
                if (*e)
                    cands.push_back(e);
            cands.push_back(dir + stem + ".gguf");
            cands.push_back(dir + stem);
            for (const auto& cand : cands) {
                std::error_code ec;
                const bool exists = std::filesystem::is_regular_file(
                    u8p(cand.find(".gguf") == std::string::npos ? cand + "/" + probe_file : cand), ec);
                if (exists) {
                    pending = cand;
                    break;
                }
            }
        };
        discover("CRISPASR_POKKA_JA_SUDACHI", "pokka-ja-sudachi", "system.dic", c->ja_sudachi_pending);
        discover("CRISPASR_POKKA_JA_DICT", "pokka-ja-dict", "sys.dic", c->ja_dict_pending);
    }
#endif
    if (const voice_preset* v = resolve_voice(c, "en", "")) {
        c->cur_voice = v->lat;
        c->cur_voice_id = v->id;
    }
    if (params.verbosity >= 1)
        fprintf(stderr, "pokka-tts: %d layers x %d, flow %d x %d, vocos %d x %d, %zu voices\n", c->L, c->D, c->FDEPTH,
                c->C, c->VL, c->VD, c->voices.size());
    return c;
}

void pokka_tts_free(struct pokka_tts_context* c) {
    if (!c)
        return;
    if (c->sg.ctx)
        ggml_free(c->sg.ctx);
    for (auto* ga : {c->ga_bb, c->ga_voc, c->ga_misc, c->ga_mimi, c->ga_step})
        if (ga)
            ggml_gallocr_free(ga);
    if (c->kbuf)
        ggml_backend_buffer_free(c->kbuf);
    if (c->kctx)
        ggml_free(c->kctx);
    if (c->cbuf)
        ggml_backend_buffer_free(c->cbuf);
    if (c->cctx)
        ggml_free(c->cctx);
    if (c->wbuf)
        core_gguf::release_weight_buffer(c->wbuf);
    if (c->wctx)
        ggml_free(c->wctx);
    if (c->backend)
        ggml_backend_free(c->backend);
    delete c;
}

#ifdef POKKA_HAVE_JA
// pokka-ja-dict.gguf (tools/make_pokka_ja_dict.py) -> "<stem>-<sha12>/" next to it, every file sha256-checked.
static bool extract_ja_dict(const std::string& gguf_path, std::string& dir_out) {
    gguf_context* g = core_gguf::open_metadata(gguf_path.c_str());
    if (!g)
        return false;
    const auto files = core_gguf::kv_str_array(g, "pokka_ja_dict.files");
    const auto shas = core_gguf::kv_str_array(g, "pokka_ja_dict.sha256");
    core_gguf::free_metadata(g);
    if (files.empty() || files.size() != shas.size()) {
        fprintf(stderr, "pokka-tts: '%s' is not a pokka-ja-dict GGUF\n", gguf_path.c_str());
        return false;
    }
    std::string stem = gguf_path;
    if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".gguf") == 0)
        stem.resize(stem.size() - 5);
    dir_out = stem + "-" + shas[0].substr(0, 12);
    auto hex = [](const std::array<uint8_t, 32>& h) {
        static const char* d = "0123456789abcdef";
        std::string s;
        for (uint8_t b : h) {
            s += d[b >> 4];
            s += d[b & 15];
        }
        return s;
    };
    auto file_ok = [&](const std::string& p, const std::string& sha) {
        std::ifstream f(u8p(p), std::ios::binary);
        if (!f)
            return false;
        const std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return hex(crispasr::sha::sha256(buf)) == sha;
    };
    // After one full sha256 check a stamp records every file's hash, size and mtime; while all three still match,
    // later runs skip re-hashing (~200 MB for the Sudachi companion).
    auto stamp = [&]() {
        std::string st;
        for (size_t k = 0; k < files.size(); k++) {
            std::error_code e1, e2;
            const std::string fp = dir_out + "/" + files[k];
            const auto sz = std::filesystem::file_size(u8p(fp), e1);
            const auto mt = std::filesystem::last_write_time(u8p(fp), e2);
            if (e1 || e2)
                return std::string();
            st += files[k] + " " + shas[k] + " " + std::to_string(sz) + " " +
                  std::to_string((long long)mt.time_since_epoch().count()) + "\n";
        }
        return st;
    };
    const std::string stamp_path = dir_out + "/.pokka-verified";
    auto read_file = [](const std::string& p) {
        std::ifstream f(u8p(p), std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    };
    auto write_stamp = [&]() {
        const std::string st = stamp();
        if (st.empty())
            return;
        std::ofstream f(u8p(stamp_path), std::ios::binary | std::ios::trunc);
        f << st;
    };
    {
        const std::string st = stamp();
        if (!st.empty() && read_file(stamp_path) == st)
            return true;
    }
    bool all_ok = true;
    for (size_t k = 0; k < files.size() && all_ok; k++)
        all_ok = file_ok(dir_out + "/" + files[k], shas[k]);
    if (all_ok) {
        write_stamp();
        return true;
    }
    std::error_code ec;
    std::filesystem::create_directories(u8p(dir_out), ec);
    ggml_context* meta = nullptr;
    gguf_init_params ip{false, &meta};
    gguf_context* gc = gguf_init_from_file(gguf_path.c_str(), ip);
    if (!gc)
        return false;
    bool ok = true;
    for (size_t k = 0; k < files.size() && ok; k++) {
        ggml_tensor* t = ggml_get_tensor(meta, ("file." + files[k]).c_str());
        if (!t) {
            ok = false;
            break;
        }
        const uint8_t* data = (const uint8_t*)t->data;
        const size_t n = ggml_nbytes(t);
        if (hex(crispasr::sha::sha256(data, n)) != shas[k]) {
            fprintf(stderr, "pokka-tts: %s: sha256 mismatch in the dictionary GGUF\n", files[k].c_str());
            ok = false;
            break;
        }
        const std::string tmp = dir_out + "/" + files[k] + ".tmp";
        {
            std::ofstream f(u8p(tmp), std::ios::binary | std::ios::trunc);
            ok = (bool)f && (bool)f.write((const char*)data, (std::streamsize)n);
        }
        // std::filesystem::rename replaces an existing (damaged) file on Windows too; std::rename does not
        std::error_code rc;
        if (ok)
            std::filesystem::rename(u8p(tmp), u8p(dir_out + "/" + files[k]), rc);
        ok = ok && !rc;
    }
    gguf_free(gc);
    ggml_free(meta);
    if (ok)
        write_stamp();
    return ok;
}
#endif

extern "C" int pokka_tts_set_ja_dict(struct pokka_tts_context* c, const char* path) {
#ifdef POKKA_HAVE_JA
    if (!c || !path || !*path)
        return -1;
    std::string dir = path;
    if (dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0 && !extract_ja_dict(path, dir))
        return -1;
    auto a = std::make_unique<pokka_ja::Analyzer>();
    std::string err;
    if (!a->load(dir, &err)) {
        fprintf(stderr, "pokka-tts: %s\n", err.c_str());
        return -1;
    }
    if (!c->ja_sudachi.empty() && !a->load_sudachi(c->ja_sudachi, &err))
        fprintf(stderr, "pokka-tts: %s\n", err.c_str());
    c->ja = std::move(a);
    c->ja_dict = dir;
    pokka_ja::Analyzer* an = c->ja.get();
    c->fe.set_japanese_reader([an](const std::string& span) { return an->tokens(span); });
    return 0;
#else
    (void)c;
    (void)path;
    fprintf(stderr, "pokka-tts: built without Japanese support (CRISPASR_POKKA_JA=OFF)\n");
    return -1;
#endif
}

extern "C" int pokka_tts_set_ja_sudachi(struct pokka_tts_context* c, const char* path) {
#ifdef POKKA_HAVE_JA
    if (!c || !path || !*path)
        return -1;
    std::string dir = path;
    if (dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0 && !extract_ja_dict(path, dir))
        return -1;
    if (c->ja) { // the analyzer exists already: load into it now
        std::string err;
        if (!c->ja->load_sudachi(dir, &err)) {
            fprintf(stderr, "pokka-tts: %s\n", err.c_str());
            return -1;
        }
    }
    c->ja_sudachi = dir;
    return 0;
#else
    (void)c;
    (void)path;
    return -1;
#endif
}

extern "C" int pokka_tts_needs_japanese_sudachi(struct pokka_tts_context* c, const char* text, const char* language) {
    if (!c || !c->fe_ok || !c->ja_sudachi.empty() || !c->ja_sudachi_pending.empty())
        return 0;
    std::string lang, var;
    split_lang(language, nullptr, lang, var);
    if (lang == "auto")
        lang = std::string(pokka_fe::text_language(text ? text : ""));
    return lang == "ja" ? 1 : 0;
}

extern "C" int pokka_tts_needs_japanese_dict(struct pokka_tts_context* c, const char* text, const char* language) {
    if (!c || !c->fe_ok || c->fe.has_japanese_reader() || !c->ja_dict_pending.empty())
        return 0;
    std::string lang, var;
    split_lang(language, nullptr, lang, var);
    if (lang == "auto")
        lang = std::string(pokka_fe::text_language(text ? text : ""));
    return lang == "ja" ? 1 : 0;
}

int pokka_tts_n_voices(struct pokka_tts_context* c) {
    return c ? (int)c->voices.size() : 0;
}

const char* pokka_tts_voice_id(struct pokka_tts_context* c, int i) {
    return (c && i >= 0 && i < (int)c->voices.size()) ? c->voices[i].id.c_str() : nullptr;
}

const char* pokka_tts_voice_info(struct pokka_tts_context* c, int i) {
    if (!c || i < 0 || i >= (int)c->voices.size())
        return nullptr;
    const auto& v = c->voices[i];
    c->voice_info_buf = v.name + "\t" + v.lang + "\t" + v.variety + "\t" + v.gender + "\t" + v.license;
    return c->voice_info_buf.c_str();
}

int pokka_tts_set_voice(struct pokka_tts_context* c, const char* voice, const char* variety) {
    if (!c)
        return -1;
    if (!voice || !*voice) { // back to the per-synthesis language default
        c->voice_explicit = false;
        return 0;
    }
    std::string lang, var;
    split_lang(voice, variety, lang, var); // "pt-BR" -> language pt + variety pt-BR
    const voice_preset* v = find_voice(c, voice);
    if (!v)
        v = resolve_voice(c, lang, var);
    if (!v) {
        fprintf(stderr, "pokka-tts: unknown voice '%s' (not a preset id, nor a language with a default voice)\n",
                voice);
        return -1;
    }
    c->cur_voice = v->lat;
    c->cur_voice_id = v->id;
    c->voice_explicit = true;
    return 0;
}

float* pokka_tts_encode_voice_staged(struct pokka_tts_context* c, const float* pcm_24k, int n_samples,
                                     pokka_tts_stage_cb cb, void* userdata, int* out_n_frames) {
    if (out_n_frames)
        *out_n_frames = 0;
    if (!c || !pcm_24k || n_samples <= 0)
        return nullptr;
    // upstream encodes the first voice_clone_max_seconds (5 s) of the clip
    const int n = std::min(n_samples, (int)std::lround(c->voice_clone_seconds * 24000.0f));
    std::vector<float> lat;
    if (!mimi_encode(c, pcm_24k, n, lat, cb, userdata))
        return nullptr;
    if (out_n_frames)
        *out_n_frames = (int)(lat.size() / c->LAT);
    return to_malloc(lat, nullptr);
}

int pokka_tts_set_voice_pcm(struct pokka_tts_context* c, const float* pcm_24k, int n_samples) {
    int nf = 0;
    float* lat = pokka_tts_encode_voice_staged(c, pcm_24k, n_samples, nullptr, nullptr, &nf);
    if (!lat)
        return -1;
    const int rc = pokka_tts_set_voice_latents(c, lat, nf);
    std::free(lat);
    if (rc == 0)
        c->cur_voice_id = "(cloned)";
    return rc;
}

int pokka_tts_set_voice_latents(struct pokka_tts_context* c, const float* latents, int n_frames) {
    if (!c || !latents || n_frames <= 0)
        return -1;
    c->cur_voice.assign(latents, latents + (size_t)n_frames * c->LAT);
    c->cur_voice_id = "(custom)";
    c->voice_explicit = true;
    return 0;
}

float* pokka_tts_encode_voice(struct pokka_tts_context* c, const float* pcm_24k, int n_samples, int* out_n_frames) {
    return pokka_tts_encode_voice_staged(c, pcm_24k, n_samples, nullptr, nullptr, out_n_frames);
}

// Loads the Japanese companions discovered at init, the first time Japanese text is encoded.
static void ensure_japanese(struct pokka_tts_context* c, const char* text, const std::string& lang) {
    if (c->ja_dict_pending.empty() && c->ja_sudachi_pending.empty())
        return;
    if ((lang == "auto" ? std::string(pokka_fe::text_language(text ? text : "")) : lang) != "ja")
        return;
    const std::string su = std::move(c->ja_sudachi_pending), di = std::move(c->ja_dict_pending);
    c->ja_sudachi_pending.clear();
    c->ja_dict_pending.clear();
    if (!su.empty() && c->ja_sudachi.empty() && pokka_tts_set_ja_sudachi(c, su.c_str()) != 0)
        fprintf(stderr, "pokka-tts: Sudachi dictionary '%s' unusable\n", su.c_str());
    if (!di.empty() && !c->fe.has_japanese_reader() && pokka_tts_set_ja_dict(c, di.c_str()) != 0)
        fprintf(stderr, "pokka-tts: Japanese dictionary '%s' unusable\n", di.c_str());
}

int pokka_tts_encode_text(struct pokka_tts_context* c, const char* text, const char* language, const char* variety,
                          int32_t* out_ids, int max_ids) {
    if (!c || !text || !c->fe_ok)
        return -1;
    std::string lang, var;
    split_lang(language, variety, lang, var);
    ensure_japanese(c, text, lang);
    try {
        auto ids = c->fe.encode(lang, text, var);
        if (out_ids)
            for (int i = 0; i < (int)ids.size() && i < max_ids; i++)
                out_ids[i] = ids[i];
        return (int)ids.size();
    } catch (const std::exception& e) {
        fprintf(stderr, "pokka-tts: %s\n", e.what());
        return -1;
    }
}

float* pokka_tts_synthesize_tokens(struct pokka_tts_context* c, const int32_t* ids, int n_ids, uint64_t seed,
                                   int* out_n_samples, int* out_n_frames) {
    if (out_n_samples)
        *out_n_samples = 0;
    if (!c || !ids || n_ids <= 0)
        return nullptr;
    std::vector<float> audio;
    if (!run_chunk(c, std::vector<int32_t>(ids, ids + n_ids), c->cur_voice, seed, nullptr, 0, nullptr, 0, 0, audio,
                   out_n_frames, nullptr, nullptr))
        return nullptr;
    return to_malloc(audio, out_n_samples);
}

// Upstream's generate_text plan: language / voice settled once for the whole text, then chunk by chunk (trim,
// edge fade, pause after it). `emit` gets each chunk's audio with its trailing pause as soon as it is done, so the
// pieces concatenate to exactly what pokka_tts_synthesize returns; a false return stops the synthesis.
static bool synthesize_plan(struct pokka_tts_context* c, const char* text, const char* language, const char* variety,
                            const std::function<bool(std::vector<float>&, bool)>& emit) {
    if (!c || !text || !c->fe_ok)
        return false;
    std::string lang, var;
    split_lang(language, variety, lang, var);
    settle_language(c, text, var, lang);
    ensure_japanese(c, text, lang);
    const std::vector<float>* voice = &c->cur_voice;
    if (!c->voice_explicit) {
        const voice_preset* v = auto_voice(c, lang, var);
        if (!v)
            return false;
        voice = &v->lat;
    }
    std::vector<std::pair<std::string, bool>> plan;
    try {
        const size_t max_tok =
            c->p.max_tokens_per_chunk > 0 ? (size_t)c->p.max_tokens_per_chunk : pokka_fe::default_max_tokens(lang);
        plan = c->fe.split_text_for_tts(text, lang, var, max_tok, (size_t)std::max(1, c->p.min_tokens_per_chunk));
    } catch (const std::exception& e) {
        fprintf(stderr, "pokka-tts: %s\n", e.what());
        return false;
    }
    for (size_t ci = 0; ci < plan.size(); ci++) {
        std::vector<int32_t> ids;
        try {
            ids = c->fe.encode(lang, plan[ci].first, var);
        } catch (const std::exception& e) {
            fprintf(stderr, "pokka-tts: %s\n", e.what());
            return false;
        }
        std::vector<float> w;
        if (!run_chunk(c, ids, *voice, c->p.seed + ci, nullptr, 0, nullptr, 0, 0, w, nullptr, nullptr, nullptr))
            return false;
        if (c->p.trim_silence)
            w = pokka_fe::trim_chunk_silence(w.data(), w.size());
        pokka_fe::apply_edge_fade(w.data(), w.size(), (size_t)std::max(0, c->p.edge_fade_samples));
        const bool last = ci + 1 == plan.size();
        if (!last)
            w.resize(w.size() + (size_t)(plan[ci].second ? c->p.paragraph_pause_samples : c->p.pause_samples), 0.0f);
        if (!emit(w, last))
            return false;
    }
    return true;
}

// Upstream stream_text: the same plan, voice and seeds as synthesize, but each chunk is streamed by its vocoder
// as the frames are generated and trimmed by StreamSilenceTrimmer (offline synthesis trims the finished chunk
// instead, so the two outputs differ at chunk edges, as upstream's do). In the last chunk one emission is held
// back so that the final callback carries `is_final`.
int pokka_tts_synthesize_stream(struct pokka_tts_context* c, const char* text, const char* language,
                                const char* variety, pokka_tts_chunk_cb cb, void* user_data) {
    if (!c || !text || !c->fe_ok || !cb)
        return -1;
    std::string lang, var;
    split_lang(language, variety, lang, var);
    settle_language(c, text, var, lang);
    ensure_japanese(c, text, lang);
    const std::vector<float>* voice = &c->cur_voice;
    if (!c->voice_explicit) {
        const voice_preset* v = auto_voice(c, lang, var);
        if (!v)
            return -1;
        voice = &v->lat;
    }
    std::vector<std::pair<std::string, bool>> plan;
    try {
        const size_t max_tok =
            c->p.max_tokens_per_chunk > 0 ? (size_t)c->p.max_tokens_per_chunk : pokka_fe::default_max_tokens(lang);
        plan = c->fe.split_text_for_tts(text, lang, var, max_tok, (size_t)std::max(1, c->p.min_tokens_per_chunk));
    } catch (const std::exception& e) {
        fprintf(stderr, "pokka-tts: %s\n", e.what());
        return -1;
    }
    int n_out = 0;
    bool stop = false;
    std::vector<float> held; // last chunk only: the emission before the newest one
    bool have_held = false;
    auto deliver = [&](std::vector<float>& pcm, bool in_last_chunk) {
        if (pcm.empty())
            return true;
        if (!in_last_chunk) {
            n_out++;
            return !(stop = cb(pcm.data(), (int)pcm.size(), 0, user_data) != 0);
        }
        if (have_held) {
            n_out++;
            if (cb(held.data(), (int)held.size(), 0, user_data) != 0)
                return !(stop = true);
        }
        held.swap(pcm);
        have_held = true;
        return true;
    };
    const size_t fade = (size_t)std::max(0, c->p.edge_fade_samples);
    for (size_t ci = 0; ci < plan.size() && !stop; ci++) {
        const bool last = ci + 1 == plan.size();
        std::vector<int32_t> ids;
        try {
            ids = c->fe.encode(lang, plan[ci].first, var);
        } catch (const std::exception& e) {
            fprintf(stderr, "pokka-tts: %s\n", e.what());
            return -1;
        }
        StreamTrimmer trimmer(fade);
        size_t chunk_samples = 0;
        VocosStreamer vs{c, nullptr, {}, 0, 0, 4, 0, false, false, false, false};
        vs.emit = [&](std::vector<float>& pcm) {
            std::vector<float> out;
            if (c->p.trim_silence)
                out = trimmer.push(pcm);
            else {
                out = pcm;
                if (chunk_samples == 0 && fade > 0)
                    fade_in(out, fade);
            }
            chunk_samples += out.size();
            return deliver(out, last);
        };
        const std::function<bool(const float*)> on_frame = [&](const float* f) { return vs.push(f); };
        std::vector<float> unused;
        if (!run_chunk(c, ids, *voice, c->p.seed + ci, nullptr, 0, nullptr, 0, 0, unused, nullptr, nullptr, nullptr,
                       &on_frame) ||
            vs.failed || !vs.finish())
            return -1;
        if (stop || vs.stopped)
            break;
        if (c->p.trim_silence) {
            std::vector<float> tail = trimmer.finish();
            if (!deliver(tail, last))
                break;
        }
        if (!last) {
            std::vector<float> pause((size_t)(plan[ci].second ? c->p.paragraph_pause_samples : c->p.pause_samples),
                                     0.0f);
            if (!deliver(pause, false))
                break;
        }
    }
    if (have_held && !stop) {
        n_out++;
        cb(held.data(), (int)held.size(), 1, user_data);
    }
    return n_out;
}

float* pokka_tts_synthesize(struct pokka_tts_context* c, const char* text, const char* language, const char* variety,
                            int* out_n_samples) {
    if (out_n_samples)
        *out_n_samples = 0;
    std::vector<float> all;
    if (!synthesize_plan(c, text, language, variety, [&](std::vector<float>& w, bool) {
            all.insert(all.end(), w.begin(), w.end());
            return true;
        }))
        return nullptr;
    return to_malloc(all, out_n_samples);
}

int pokka_tts_synthesize_chunked(struct pokka_tts_context* c, const char* text, const char* language,
                                 const char* variety, pokka_tts_chunk_cb cb, void* user_data) {
    if (!cb)
        return -1;
    int n_chunks = 0;
    bool stopped = false;
    const bool ok = synthesize_plan(c, text, language, variety, [&](std::vector<float>& w, bool last) {
        n_chunks++;
        if (cb(w.data(), (int)w.size(), last ? 1 : 0, user_data) != 0) {
            stopped = true;
            return false;
        }
        return true;
    });
    return ok || stopped ? n_chunks : -1;
}

void pokka_tts_pcm_free(float* pcm) {
    std::free(pcm);
}

void pokka_tts_set_temperature(struct pokka_tts_context* c, float temperature) {
    if (c)
        c->p.temperature = temperature;
}

void pokka_tts_set_seed(struct pokka_tts_context* c, uint64_t seed) {
    if (c)
        c->p.seed = seed;
}

int pokka_tts_sample_rate(struct pokka_tts_context*) {
    return 24000;
}

float* pokka_tts_run_staged(struct pokka_tts_context* c, const int32_t* ids, int n_ids, const float* voice_latents,
                            int n_voice, const float* forced_noise, int n_noise, const float* forced_latents,
                            int n_forced, int flow_detail_frames, pokka_tts_stage_cb cb, void* userdata,
                            int* out_n_samples) {
    if (out_n_samples)
        *out_n_samples = 0;
    if (!c || !ids || n_ids <= 0)
        return nullptr;
    std::vector<float> voice =
        voice_latents ? std::vector<float>(voice_latents, voice_latents + (size_t)n_voice * c->LAT) : c->cur_voice;
    if (cb && !voice.empty())
        cb("voice_latents", voice.data(), (int)(voice.size() / c->LAT), c->LAT, userdata);
    if (cb) {
        std::vector<float> f(ids, ids + n_ids);
        cb("prompt_token_ids", f.data(), 1, n_ids, userdata);
    }
    std::vector<float> audio;
    if (!run_chunk(c, std::vector<int32_t>(ids, ids + n_ids), voice, c->p.seed, forced_noise, n_noise, forced_latents,
                   n_forced, std::max(0, flow_detail_frames), audio, nullptr, cb, userdata))
        return nullptr;
    // single chunk: the final output trims silence and fades exactly as pokka_tts_synthesize does
    std::vector<float> fin = c->p.trim_silence ? pokka_fe::trim_chunk_silence(audio.data(), audio.size()) : audio;
    pokka_fe::apply_edge_fade(fin.data(), fin.size(), (size_t)std::max(0, c->p.edge_fade_samples));
    if (cb)
        cb("audio", fin.data(), 1, (int)fin.size(), userdata);
    return to_malloc(fin, out_n_samples);
}

} // extern "C"
