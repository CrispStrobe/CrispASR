// acestep_vae.cpp — ACE-Step 1.5 Turbo AutoencoderOobleck 1D Stereo Audio VAE
// decoder (ggml backend graph + GGUF loader).
//
// Architecture (`ACE-Step/Ace-Step1.5`, MIT):
//   - decoder.conv1: Conv1d(64 -> 2048, k=7, pad=3)
//   - 5 upsample blocks (`decoder.block.0..4`), strides [10, 6, 4, 4, 2] (hop=1920):
//       * Snake1d (logscale=true): y = x + sin^2(exp(alpha)*x) / (exp(beta) + 1e-9)
//       * ConvTranspose1d(k=2*stride, stride=stride, pad=ceil(stride/2))
//       * 3 dilated residual units (d=1, 3, 9): snake1 -> conv1(k=7) -> snake2 -> conv2(k=1) + skip
//   - decoder.snake1 + decoder.conv2(128 -> 2, k=7, pad=3, no bias) -> 48 kHz stereo

#include "acestep_vae.h"

#include "core/crispasr_license_policy.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "core/gpu_backend_pref.h"

#include "ggml-backend.h"
#include "core/cpu_conv1d_op.h"
#include "core/cpu_snake.h"
#include "core/sched_prof.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

struct conv1d_layer {
    ggml_tensor* w = nullptr;
    ggml_tensor* b = nullptr;
};

struct snake1d_layer {
    ggml_tensor* alpha = nullptr;
    ggml_tensor* beta = nullptr;
};

struct res_unit_layer {
    int dilation = 1;
    snake1d_layer snake1;
    conv1d_layer conv1;
    snake1d_layer snake2;
    conv1d_layer conv2;
};

struct dec_block_layer {
    int stride = 1;
    snake1d_layer snake1;
    conv1d_layer conv_t1;
    res_unit_layer res_units[3];
};

struct acestep_vae_hparams {
    int audio_channels = 2;
    int sampling_rate = 48000;
    int decoder_channels = 128;
    int decoder_input_channels = 64;
    std::vector<int> downsampling_ratios = {2, 4, 4, 6, 10};

    int total_hop() const {
        int hop = 1;
        for (int r : downsampling_ratios)
            hop *= r;
        return hop;
    }
};

} // namespace

struct acestep_vae_ctx {
    acestep_vae_params params;
    acestep_vae_hparams hp;

    ggml_backend_t backend = nullptr;
    ggml_backend_t backend_cpu = nullptr;
    ggml_context* ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    std::map<std::string, ggml_tensor*> tensors;

    ggml_backend_sched_t sched = nullptr;
    size_t sched_capacity = 0;
    std::vector<uint8_t> compute_meta;

    conv1d_layer conv1;
    std::vector<dec_block_layer> blocks;
    snake1d_layer final_snake;
    conv1d_layer conv2;

    // On a CPU: the whole decoder on (C, T) with convolutions and Snake as single operations.
    core_cpu_conv1d::PackedConvs convs;

    ~acestep_vae_ctx() {
        if (sched)
            ggml_backend_sched_free(sched);
        if (buf_w)
            ggml_backend_buffer_free(buf_w);
        if (ctx_w)
            ggml_free(ctx_w);
        if (backend && backend != backend_cpu)
            ggml_backend_free(backend);
        if (backend_cpu)
            ggml_backend_free(backend_cpu);
    }
};

namespace {

ggml_tensor* find_tensor(const acestep_vae_ctx* c, const std::string& name, bool required = true) {
    auto it = c->tensors.find(name);
    if (it != c->tensors.end())
        return it->second;
    if (required)
        fprintf(stderr, "acestep_vae: missing required tensor '%s'\n", name.c_str());
    return nullptr;
}

// Channel-last in ggml: x has shape [T, C] (ne0 = T, ne1 = C).
// Snake1d (logscale=true): y = x + sin^2(exp(alpha) * x) / (exp(beta) + 1e-9).
ggml_tensor* build_snake1d(ggml_context* ctx, ggml_tensor* x, const snake1d_layer& s) {
    const int64_t C = x->ne[1];
    ggml_tensor* a = ggml_exp(ctx, ggml_reshape_2d(ctx, s.alpha, 1, C));
    ggml_tensor* b = ggml_exp(ctx, ggml_reshape_2d(ctx, s.beta, 1, C));
    // Add tiny epsilon via ggml_scale_bias(b, 1.0f, 1e-9f) to avoid div-by-zero.
    ggml_tensor* b_safe = ggml_scale_bias(ctx, b, 1.0f, 1e-9f);
    ggml_tensor* ax = ggml_mul(ctx, x, a);
    ggml_tensor* sin2 = ggml_sqr(ctx, ggml_sin(ctx, ax));
    ggml_tensor* term = ggml_div(ctx, sin2, b_safe);
    return ggml_add(ctx, x, term);
}

ggml_tensor* build_conv1d(ggml_context* ctx, ggml_tensor* x, const conv1d_layer& c, int pad, int dilation) {
    // ggml_conv_1d expects kernel [K, Cin, Cout] and input [T, Cin] -> [T_out, Cout].
    ggml_tensor* y = ggml_conv_1d(ctx, c.w, x, /*s0=*/1, /*p0=*/pad, /*d0=*/dilation);
    if (c.b)
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, c.b, 1, c.b->ne[0]));
    return y;
}

ggml_tensor* build_conv_transpose1d(ggml_context* ctx, ggml_tensor* x, const conv1d_layer& c, int stride) {
    // ggml_conv_transpose_1d has no built-in padding: output length is (T - 1) * stride + K.
    // PyTorch / diffusers Oobleck uses padding = ceil(stride / 2) = (stride + 1) / 2.
    ggml_tensor* y = ggml_conv_transpose_1d(ctx, c.w, x, stride, /*p0=*/0, /*d0=*/1);
    y = ggml_reshape_2d(ctx, y, y->ne[0], y->ne[1]);
    const int pad = (stride + 1) / 2;
    const int64_t out_t = y->ne[0] - 2 * pad;
    if (pad > 0 && out_t > 0) {
        y = ggml_view_2d(ctx, y, out_t, y->ne[1], y->nb[1], (size_t)pad * sizeof(float));
        y = ggml_cont(ctx, y);
    }
    if (c.b)
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, c.b, 1, c.b->ne[0]));
    return y;
}

ggml_tensor* build_res_unit(ggml_context* ctx, ggml_tensor* x, const res_unit_layer& ru) {
    ggml_tensor* h = build_snake1d(ctx, x, ru.snake1);
    const int k = (int)ru.conv1.w->ne[0];
    const int pad = ((k - 1) * ru.dilation) / 2;
    h = build_conv1d(ctx, h, ru.conv1, pad, ru.dilation);
    h = build_snake1d(ctx, h, ru.snake2);
    h = build_conv1d(ctx, h, ru.conv2, /*pad=*/0, /*dilation=*/1);
    return ggml_add(ctx, x, h);
}

// x (C, T) of latents -> (channels, T * hop), without the transpositions of the graph for GPUs.
ggml_tensor* build_decoder_cpu(ggml_context* g, acestep_vae_ctx* c, ggml_tensor* x) {
    auto conv = [&](ggml_tensor* h, const conv1d_layer& l, int dilation) {
        return c->convs.conv1d(g, h, l.w, l.b, ((int)l.w->ne[0] - 1) * dilation / 2, dilation);
    };
    auto snake = [&](ggml_tensor* h, const snake1d_layer& s) {
        return core_cpu_snake::snake_beta(g, h, s.alpha, s.beta);
    };
    ggml_tensor* h = conv(x, c->conv1, 1);
    for (const auto& blk : c->blocks) {
        const int pad = (blk.stride + 1) / 2;
        h = c->convs.conv_transpose_1d(g, snake(h, blk.snake1), blk.conv_t1.w, blk.conv_t1.b, blk.stride, pad, pad);
        for (const auto& ru : blk.res_units) {
            ggml_tensor* y = conv(snake(h, ru.snake1), ru.conv1, ru.dilation);
            h = ggml_add(g, conv(snake(y, ru.snake2), ru.conv2, 1), h);
        }
    }
    return conv(snake(h, c->final_snake), c->conv2, 1);
}

bool cpu_graph_possible(const acestep_vae_ctx* c) {
    bool possible = c->convs.usable();
    for (const auto& blk : c->blocks)
        possible = possible && c->convs.can_transpose(blk.conv_t1.w, blk.stride);
    return possible;
}

bool read_metadata_and_check_license(acestep_vae_ctx* c, gguf_context* g, const char* path) {
    auto get_str = [&](const char* key) -> std::string {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING)
            return {};
        const char* s = gguf_get_val_str(g, id);
        return s ? std::string(s) : std::string();
    };
    auto get_u32 = [&](const char* key, int def_val) -> int {
        const int64_t id = gguf_find_key(g, key);
        if (id < 0)
            return def_val;
        if (gguf_get_kv_type(g, id) == GGUF_TYPE_UINT32)
            return (int)gguf_get_val_u32(g, id);
        if (gguf_get_kv_type(g, id) == GGUF_TYPE_INT32)
            return (int)gguf_get_val_i32(g, id);
        return def_val;
    };

    const std::string arch = get_str("general.architecture");
    if (arch != "acestep-vae") {
        fprintf(stderr, "acestep_vae: unexpected architecture '%s' in '%s' (expected 'acestep-vae')\n", arch.c_str(),
                path);
        return false;
    }

    // Enforce Step 1 commercial-safe GenerativeAudio licence gate BEFORE loading weights.
    core_license::ModelLicenseMetadata meta;
    meta.model_id = get_str("general.name");
    if (meta.model_id.empty())
        meta.model_id = "acestep-vae";
    meta.domain = core_license::ModelDomain::GenerativeAudio;
    meta.origin = core_license::ModelOrigin::RegistryOptional;
    meta.spdx_or_raw_license = get_str("general.license");
    meta.source_url = get_str("general.source.repository");
    meta.attribution_notice = meta.model_id + " (" + meta.spdx_or_raw_license + ")";

    core_license::LicenseGatePolicy pol;
    pol.commercial_only = true;
    pol.require_explicit_acceptance_for_gen = true;
    pol.accepted_gen_audio_tag = c->params.accepted_gen_audio_license;

    const auto dec = core_license::evaluate_license_gate(meta, pol);
    if (!dec.allowed()) {
        fprintf(stderr, "acestep_vae: licence gate refused '%s': %s\n", path, dec.reason.c_str());
        return false;
    }

    c->hp.audio_channels = get_u32("acestep.vae.audio_channels", 2);
    c->hp.sampling_rate = get_u32("acestep.vae.sampling_rate", 48000);
    c->hp.decoder_channels = get_u32("acestep.vae.decoder_channels", 128);
    c->hp.decoder_input_channels = get_u32("acestep.vae.decoder_input_channels", 64);

    const int64_t arr_id = gguf_find_key(g, "acestep.vae.downsampling_ratios");
    if (arr_id >= 0 && gguf_get_kv_type(g, arr_id) == GGUF_TYPE_ARRAY) {
        const size_t n = gguf_get_arr_n(g, arr_id);
        if (n > 0 && gguf_get_arr_type(g, arr_id) == GGUF_TYPE_UINT32) {
            const uint32_t* data = (const uint32_t*)gguf_get_arr_data(g, arr_id);
            c->hp.downsampling_ratios.assign(data, data + n);
        }
    }
    return true;
}

bool bind_decoder_tensors(acestep_vae_ctx* c) {
    c->conv1.w = find_tensor(c, "decoder.conv1.weight");
    c->conv1.b = find_tensor(c, "decoder.conv1.bias", false);
    if (!c->conv1.w)
        return false;

    const size_t n_blocks = c->hp.downsampling_ratios.size();
    c->blocks.resize(n_blocks);
    static const int kDilations[3] = {1, 3, 9};

    for (size_t i = 0; i < n_blocks; ++i) {
        auto& blk = c->blocks[i];
        blk.stride = c->hp.downsampling_ratios[n_blocks - 1 - i];
        const std::string p = "decoder.block." + std::to_string(i) + ".";

        blk.snake1.alpha = find_tensor(c, p + "snake1.alpha");
        blk.snake1.beta = find_tensor(c, p + "snake1.beta");
        blk.conv_t1.w = find_tensor(c, p + "conv_t1.weight");
        blk.conv_t1.b = find_tensor(c, p + "conv_t1.bias", false);
        if (!blk.snake1.alpha || !blk.snake1.beta || !blk.conv_t1.w)
            return false;

        for (int u = 0; u < 3; ++u) {
            auto& ru = blk.res_units[u];
            ru.dilation = kDilations[u];
            const std::string rp = p + "res_unit" + std::to_string(u + 1) + ".";
            ru.snake1.alpha = find_tensor(c, rp + "snake1.alpha");
            ru.snake1.beta = find_tensor(c, rp + "snake1.beta");
            ru.conv1.w = find_tensor(c, rp + "conv1.weight");
            ru.conv1.b = find_tensor(c, rp + "conv1.bias", false);
            ru.snake2.alpha = find_tensor(c, rp + "snake2.alpha");
            ru.snake2.beta = find_tensor(c, rp + "snake2.beta");
            ru.conv2.w = find_tensor(c, rp + "conv2.weight");
            ru.conv2.b = find_tensor(c, rp + "conv2.bias", false);
            if (!ru.snake1.alpha || !ru.snake1.beta || !ru.conv1.w || !ru.snake2.alpha || !ru.snake2.beta ||
                !ru.conv2.w)
                return false;
        }
    }

    c->final_snake.alpha = find_tensor(c, "decoder.snake1.alpha");
    c->final_snake.beta = find_tensor(c, "decoder.snake1.beta");
    c->conv2.w = find_tensor(c, "decoder.conv2.weight");
    c->conv2.b = find_tensor(c, "decoder.conv2.bias", false);
    return c->final_snake.alpha && c->final_snake.beta && c->conv2.w;
}

} // namespace

acestep_vae_params acestep_vae_default_params() {
    return {};
}

acestep_vae_ctx* acestep_vae_init_from_file(const char* gguf_path, const acestep_vae_params& params) {
    if (!gguf_path)
        return nullptr;
    auto* c = new acestep_vae_ctx();
    c->params = params;

    gguf_context* g = core_gguf::open_metadata(gguf_path);
    if (!g) {
        fprintf(stderr, "acestep_vae: cannot open '%s'\n", gguf_path);
        delete c;
        return nullptr;
    }
    const bool meta_ok = read_metadata_and_check_license(c, g, gguf_path);
    core_gguf::free_metadata(g);
    if (!meta_ok) {
        delete c;
        return nullptr;
    }

    if (params.use_gpu)
        c->backend = crispasr_init_gpu_backend(params.n_threads);
    c->backend_cpu = core_cpu_backend::init();
    if (!c->backend)
        c->backend = c->backend_cpu;

    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(gguf_path, c->backend, "acestep_vae", wl)) {
        fprintf(stderr, "acestep_vae: weight loading failed for '%s'\n", gguf_path);
        delete c;
        return nullptr;
    }
    c->ctx_w = wl.ctx;
    c->buf_w = wl.buf;
    c->tensors = std::move(wl.tensors);

    if (!bind_decoder_tensors(c)) {
        delete c;
        return nullptr;
    }
    c->convs.on_cpu = core_cpu_backend::is_cpu(c->backend);
    c->convs.n_threads = params.n_threads;
    return c;
}

void acestep_vae_free(acestep_vae_ctx* ctx) {
    delete ctx;
}

int acestep_vae_sample_rate(const acestep_vae_ctx* ctx) {
    return ctx ? ctx->hp.sampling_rate : 0;
}

int acestep_vae_total_hop(const acestep_vae_ctx* ctx) {
    return ctx ? ctx->hp.total_hop() : 0;
}

int acestep_vae_latent_channels(const acestep_vae_ctx* ctx) {
    return ctx ? ctx->hp.decoder_input_channels : 0;
}

int acestep_vae_audio_channels(const acestep_vae_ctx* ctx) {
    return ctx ? ctx->hp.audio_channels : 0;
}

bool acestep_vae_decode(acestep_vae_ctx* ctx, const float* latents_ct, int n_frames,
                        std::vector<float>& pcm_interleaved) {
    if (!ctx || !latents_ct || n_frames <= 0)
        return false;

    if (ctx->sched)
        ggml_backend_sched_reset(ctx->sched);

    const size_t capacity = 2048;
    ctx->compute_meta.resize(capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false));
    ggml_init_params gparams{ctx->compute_meta.size(), ctx->compute_meta.data(), /*no_alloc=*/true};
    ggml_context* gctx = ggml_init(gparams);
    if (!gctx)
        return false;

    // Input tensor [T_lat, C_lat] (ggml ne0 = T_lat, ne1 = C_lat).
    ggml_tensor* x = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_frames, ctx->hp.decoder_input_channels);
    ggml_set_name(x, "latents");
    ggml_set_input(x);

    const bool channels_first = cpu_graph_possible(ctx);
    ggml_tensor *h = nullptr, *out = nullptr;
    if (channels_first) {
        out = build_decoder_cpu(gctx, ctx, ggml_cont(gctx, ggml_transpose(gctx, x)));
    } else {
        h = build_conv1d(gctx, x, ctx->conv1, ((int)ctx->conv1.w->ne[0] - 1) / 2, 1);
        for (const auto& blk : ctx->blocks) {
            h = build_snake1d(gctx, h, blk.snake1);
            h = build_conv_transpose1d(gctx, h, blk.conv_t1, blk.stride);
            for (int u = 0; u < 3; ++u)
                h = build_res_unit(gctx, h, blk.res_units[u]);
        }
        h = build_snake1d(gctx, h, ctx->final_snake);
        out = build_conv1d(gctx, h, ctx->conv2, ((int)ctx->conv2.w->ne[0] - 1) / 2, 1);
    }
    ggml_set_name(out, "audio_out");
    ggml_set_output(out);

    ggml_cgraph* gf = ggml_new_graph_custom(gctx, capacity, false);
    ggml_build_forward_expand(gf, out);

    const size_t required = (size_t)ggml_graph_n_nodes(gf) + ctx->tensors.size() + 32;
    if (!ctx->sched || ctx->sched_capacity < required) {
        if (ctx->sched)
            ggml_backend_sched_free(ctx->sched);
        ggml_backend_t backends[2] = {ctx->backend, ctx->backend_cpu};
        const int n_be = (ctx->backend != ctx->backend_cpu) ? 2 : 1;
        ctx->sched_capacity = required + 128;
        ctx->sched = ggml_backend_sched_new(backends, nullptr, n_be, ctx->sched_capacity, false, false);
    }

    if (!ggml_backend_sched_alloc_graph(ctx->sched, gf)) {
        ggml_free(gctx);
        return false;
    }

    if (ctx->backend_cpu)
        ggml_backend_cpu_set_n_threads(ctx->backend_cpu, std::max(1, ctx->params.n_threads));

    // latents_ct is already [C_lat, n_frames] row-major == [n_frames, C_lat] in ggml!
    ggml_backend_tensor_set(x, latents_ct, 0, ggml_nbytes(x));

    const ggml_status st = core_sched_prof::compute(ctx->sched, gf, "acestep vae");
    if (st != GGML_STATUS_SUCCESS) {
        ggml_free(gctx);
        return false;
    }

    if (channels_first) { // interleaved already
        pcm_interleaved.resize((size_t)ggml_nelements(out));
        ggml_backend_tensor_get(out, pcm_interleaved.data(), 0, ggml_nbytes(out));
        ggml_free(gctx);
        return true;
    }

    const int64_t t_out = out->ne[0];
    const int64_t ch_out = out->ne[1];
    std::vector<float> planar((size_t)(t_out * ch_out));
    ggml_backend_tensor_get(out, planar.data(), 0, ggml_nbytes(out));
    ggml_free(gctx);

    // Transpose planar [ch_out, t_out] -> interleaved [t_out, ch_out].
    pcm_interleaved.resize((size_t)(t_out * ch_out));
    for (int64_t t = 0; t < t_out; ++t) {
        for (int64_t c = 0; c < ch_out; ++c) {
            pcm_interleaved[(size_t)(t * ch_out + c)] = planar[(size_t)(c * t_out + t)];
        }
    }
    return true;
}
