// euphon_vadr.cpp — Euphon VAD-R runtime. See euphon_vadr.h.
//
// The network and the audio front end follow the C++ runtime that TetiAI S.R.L.
// publishes with the GGUF files (Apache-2.0, Copyright 2026 TetiAI S.R.L.,
// huggingface.co/tetiai/euphon-vad-r-GGUF, src/euphon_vadr.cpp). Changed for
// CrispASR: that runtime computes one 20 ms frame per graph and writes keys and
// values into a ring; this one computes any number of frames per graph over a
// sliding cache, with threads, and has only the speech output.

#include "euphon_vadr.h"

#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "core/parallel_for.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kFrame = EUPHON_VADR_HOP;
constexpr int kContext = 320; // samples before the frame that its features also see
constexpr int kFft = 400, kHop = 160, kBins = kFft / 2 + 1, kMels = 80;
constexpr int kPitchWin = 320, kPitchFft = 512, kPitchBins = kPitchFft / 2 + 1, kLagMin = 20, kLagMax = 134;
constexpr int kLags = kLagMax + 1;
constexpr int kFeatures = 2 * kMels + 3;
constexpr int kMaxFrames = 128; // per graph

// ── Audio front end ────────────────────────────────────────────────────────
// Per frame: two log-mel columns, and pitch, voicing and energy from an
// autocorrelation at 8 kHz.

struct FrontEnd {
    std::vector<float> basis, pitch_basis; // [n][2 * bins]: windowed cos, then -sin
    std::vector<float> mel;                // [kBins][kMels]
    std::vector<float> inv;                // [kPitchBins][kLags]: power spectrum -> autocorrelation
    std::array<float, kLags> window_ac{};
    std::array<float, kLags> octave_cost{}, log_f0{}; // from kLagMin on

    static std::vector<float> dft(int n, int fft) {
        const int bins = fft / 2 + 1;
        std::vector<float> b((size_t)n * 2 * bins);
        for (int i = 0; i < n; i++) {
            const double w = 0.5 - 0.5 * std::cos(2 * kPi * i / n);
            for (int k = 0; k < bins; k++) {
                const double a = 2 * kPi * k * i / fft;
                b[(size_t)i * 2 * bins + k] = (float)(std::cos(a) * w);
                b[(size_t)i * 2 * bins + bins + k] = (float)(-std::sin(a) * w);
            }
        }
        return b;
    }

    FrontEnd() : basis(dft(kFft, kFft)), pitch_basis(dft(kPitchWin, kPitchFft)) {
        // Slaney mel filters
        const double nyquist = EUPHON_VADR_SAMPLE_RATE / 2;
        const double logstep = std::log(6.4) / 27.0;
        auto hz = [&](double m) { return m >= 15.0 ? 1000.0 * std::exp(logstep * (m - 15.0)) : 200.0 * m / 3.0; };
        const double mel_max = 15.0 + std::log(nyquist / 1000.0) / logstep;
        std::array<double, kMels + 2> f;
        for (int i = 0; i < kMels + 2; i++)
            f[i] = hz(mel_max * i / (kMels + 1));
        mel.resize((size_t)kBins * kMels);
        for (int k = 0; k < kBins; k++) {
            const double x = nyquist * k / (kBins - 1);
            for (int m = 0; m < kMels; m++) {
                const double up = (x - f[m]) / (f[m + 1] - f[m]), down = (f[m + 2] - x) / (f[m + 2] - f[m + 1]);
                mel[(size_t)k * kMels + m] = (float)(std::max(0.0, std::min(up, down)) * 2.0 / (f[m + 2] - f[m]));
            }
        }
        inv.resize((size_t)kPitchBins * kLags);
        for (int k = 0; k < kPitchBins; k++) {
            const double twice = k == 0 || k == kPitchBins - 1 ? 1.0 : 2.0;
            for (int l = 0; l < kLags; l++)
                inv[(size_t)k * kLags + l] = (float)(std::cos(2 * kPi * k * l / kPitchFft) * twice / kPitchFft);
        }
        std::array<double, kPitchWin> w;
        for (int i = 0; i < kPitchWin; i++)
            w[i] = 0.5 - 0.5 * std::cos(2 * kPi * i / kPitchWin);
        double w0 = 0;
        for (int l = 0; l < kLags; l++) {
            double sum = 0;
            for (int i = 0; i + l < kPitchWin; i++)
                sum += w[i] * w[i + l];
            if (l == 0)
                w0 = sum;
            window_ac[l] = (float)(sum / w0);
        }
        for (int l = kLagMin; l < kLags; l++) {
            octave_cost[l] = (float)(0.01 * std::log2((double)l / kLagMin));
            log_f0[l] = (float)std::log2(8000.0 / l / 150.0);
        }
    }

    // out += x[0..n) * m[n][width]. The inner loop runs over the outputs, which
    // compilers vectorise without -ffast-math.
    static void accumulate(const float* m, const float* x, int n, int width, float* out) {
        for (int i = 0; i < n; i++) {
            const float* row = m + (size_t)i * width;
            const float v = x[i];
            for (int k = 0; k < width; k++)
                out[k] += v * row[k];
        }
    }

    template <int Bins> static std::array<float, Bins> power(const std::vector<float>& b, const float* x, int n) {
        std::array<float, 2 * Bins> s{};
        accumulate(b.data(), x, n, 2 * Bins, s.data());
        std::array<float, Bins> p;
        for (int k = 0; k < Bins; k++)
            p[k] = s[k] * s[k] + s[Bins + k] * s[Bins + k];
        return p;
    }

    // wav: kContext + kFrame samples ending with the frame. out: kFeatures values.
    void run(const float* wav, float* out) const {
        for (int h = 0; h < 2; h++) {
            const auto p = power<kBins>(basis, wav + kContext - (kFft - kHop) + h * kHop, kFft);
            std::array<float, kMels> sum{};
            accumulate(mel.data(), p.data(), kBins, kMels, sum.data());
            for (int m = 0; m < kMels; m++)
                out[h * kMels + m] = (std::log(sum[m] + 1e-6f) + 5.0f) / 4.0f;
        }
        std::array<float, kPitchWin> x; // 8 kHz
        for (int i = 0; i < kPitchWin; i++)
            x[i] = 0.5f * (wav[2 * i] + wav[2 * i + 1]);
        const auto p = power<kPitchBins>(pitch_basis, x.data(), kPitchWin);
        std::array<float, kLags> ac{};
        accumulate(inv.data(), p.data(), kPitchBins, kLags, ac.data());
        float best = -std::numeric_limits<float>::infinity();
        int at = kLagMin;
        for (int l = kLagMin; l < kLags; l++) {
            const float c = ac[l] / (ac[0] + 1e-9f) / window_ac[l] - octave_cost[l];
            if (c > best) {
                best = c;
                at = l;
            }
        }
        const float voicing = ac[0] > 1e-6f ? std::min(std::max(best, 0.0f), 1.0f) : 0.0f;
        out[2 * kMels] = voicing > 0.45f ? log_f0[at] : 0.0f;
        out[2 * kMels + 1] = voicing;
        out[2 * kMels + 2] = (std::log(ac[0] / kPitchWin + 1e-9f) + 8.0f) / 4.0f;
    }
};

const FrontEnd& front_end() {
    static const FrontEnd f;
    return f;
}

struct Linear {
    ggml_tensor *w = nullptr, *b = nullptr;
};
struct Attention {
    Linear q, kv, o;
};
struct ChannelLayer {
    Linear ln1, ln2, ff0, ff3;
    Attention att;
};
struct CrossLayer {
    Linear ln_s, ln_q, ln_kv, ln_f, ff0, ff3;
    Attention self_att, cross_att;
};

} // namespace

// ── Model ──────────────────────────────────────────────────────────────────

struct euphon_vadr_model {
    int d = 0, heads = 0, window = 0, mem = 0;
    std::vector<float> alpha; // decay per frame of each moving average

    Linear in0, in2, mem_in, mem_out, ln_out, vad;
    ggml_tensor* channel_emb = nullptr;
    std::vector<ChannelLayer> channel_layers;
    std::vector<CrossLayer> cross_layers;

    core_gguf::WeightLoad weights;
    ggml_backend_t backend = nullptr;

    int n_attention() const { return (int)(channel_layers.size() + 2 * cross_layers.size()); }

    ~euphon_vadr_model() {
        core_gguf::free_weights(weights);
        if (backend)
            ggml_backend_free(backend);
    }
};

static bool euphon_vadr_read_metadata(euphon_vadr_model& m, const char* path) {
    gguf_context* g = core_gguf::open_metadata(path);
    if (!g) {
        fprintf(stderr, "euphon_vadr: failed to open '%s'\n", path);
        return false;
    }
    const std::string arch = core_gguf::kv_str(g, "general.architecture", "");
    auto u32 = [&](const char* name) {
        const int64_t id = gguf_find_key(g, (std::string("euphon-vad-r.") + name).c_str());
        return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_UINT32 ? (int64_t)gguf_get_val_u32(g, id) : 0;
    };
    const int64_t d = u32("d_model"), heads = u32("n_heads"), window = u32("window"), mem = u32("memory_dim");
    const int64_t n_channel = u32("n_channel_layers"), n_cross = u32("n_cross_layers");
    const std::vector<float> taus = core_gguf::kv_f32_array(g, "euphon-vad-r.memory_taus_s");
    core_gguf::free_metadata(g);

    if (arch != "euphon-vad-r") {
        fprintf(stderr, "euphon_vadr: '%s' is not an Euphon VAD-R model (architecture '%s')\n", path, arch.c_str());
        return false;
    }
    auto in = [](int64_t x, int64_t lo, int64_t hi) { return x >= lo && x <= hi; };
    bool ok = in(d, 1, 8192) && in(heads, 1, 256) && in(window, 2, 65536) && in(mem, 1, 8192) && in(n_channel, 0, 64) &&
              in(n_cross, 0, 64) && d % heads == 0 && in((int64_t)taus.size(), 1, 64);
    for (float t : taus)
        ok = ok && t > 0.0f;
    if (!ok) {
        fprintf(stderr, "euphon_vadr: missing or invalid metadata in '%s'\n", path);
        return false;
    }
    m.d = (int)d;
    m.heads = (int)heads;
    m.window = (int)window;
    m.mem = (int)mem;
    m.channel_layers.resize((size_t)n_channel);
    m.cross_layers.resize((size_t)n_cross);
    for (float t : taus)
        m.alpha.push_back((float)std::exp(-0.02 / (double)t));
    return true;
}

static bool euphon_vadr_bind(euphon_vadr_model& m) {
    bool ok = true;
    auto get = [&](const std::string& name, int64_t ne0, int64_t ne1) {
        ggml_tensor* t = core_gguf::require(m.weights.tensors, name.c_str(), "euphon_vadr");
        if (t && (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != 1 || t->ne[3] != 1)) {
            fprintf(stderr, "euphon_vadr: tensor '%s' has an unexpected shape\n", name.c_str());
            t = nullptr;
        }
        ok = ok && t;
        return t;
    };
    auto linear = [&](Linear& l, const std::string& name, int64_t in, int64_t out) {
        l.w = get(name + ".weight", in, out);
        l.b = get(name + ".bias", out, 1);
    };
    const int64_t d = m.d;
    auto norm = [&](Linear& l, const std::string& name) {
        l.w = get(name + ".weight", d, 1);
        l.b = get(name + ".bias", d, 1);
    };
    // The width inside the feed-forward blocks is not in the metadata.
    auto ff = [&](Linear& l0, Linear& l3, const std::string& name) {
        const ggml_tensor* t = core_gguf::try_get(m.weights.tensors, (name + ".net.0.weight").c_str());
        const int64_t width = t ? t->ne[1] : 0;
        linear(l0, name + ".net.0", d, width);
        linear(l3, name + ".net.3", width, d);
    };
    auto attention = [&](Attention& a, const std::string& name) {
        linear(a.q, name + ".q", d, d);
        linear(a.kv, name + ".kv", d, 2 * d);
        linear(a.o, name + ".o", d, d);
    };

    linear(m.in0, "in_proj.0", kFeatures, d);
    linear(m.in2, "in_proj.2", d, d);
    m.channel_emb = get("channel_emb", d, 2);
    for (size_t i = 0; i < m.channel_layers.size(); i++) {
        ChannelLayer& l = m.channel_layers[i];
        const std::string n = "channel_layers." + std::to_string(i) + ".";
        norm(l.ln1, n + "ln1");
        attention(l.att, n + "att");
        norm(l.ln2, n + "ln2");
        ff(l.ff0, l.ff3, n + "ff");
    }
    linear(m.mem_in, "mem_in", 2 * d, m.mem);
    linear(m.mem_out, "mem_out", (int64_t)m.mem * (int64_t)m.alpha.size(), d);
    for (size_t i = 0; i < m.cross_layers.size(); i++) {
        CrossLayer& l = m.cross_layers[i];
        const std::string n = "cross_layers." + std::to_string(i) + ".";
        norm(l.ln_s, n + "ln_s");
        attention(l.self_att, n + "self_att");
        norm(l.ln_q, n + "ln_q");
        norm(l.ln_kv, n + "ln_kv");
        attention(l.cross_att, n + "cross_att");
        norm(l.ln_f, n + "ln_f");
        ff(l.ff0, l.ff3, n + "ff");
    }
    norm(m.ln_out, "ln_out");
    linear(m.vad, "heads.vad", d, 1);
    return ok;
}

extern "C" struct euphon_vadr_model* euphon_vadr_init(const char* model_path) {
    if (!model_path)
        return nullptr;
    auto m = std::make_unique<euphon_vadr_model>();
    if (!euphon_vadr_read_metadata(*m, model_path))
        return nullptr;
    m->backend = core_cpu_backend::init();
    if (!m->backend || !core_gguf::load_weights(model_path, m->backend, "euphon_vadr", m->weights) ||
        !euphon_vadr_bind(*m))
        return nullptr;
    return m.release();
}

extern "C" void euphon_vadr_free(struct euphon_vadr_model* model) {
    delete model;
}

// ── Stream ─────────────────────────────────────────────────────────────────

struct euphon_vadr_stream {
    const euphon_vadr_model* model = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc = nullptr;
    std::vector<uint8_t> graph_mem;

    // State. One cache per attention layer: keys and values of the last
    // window - 1 frames, oldest first, [2 d, window - 1, channel].
    ggml_context* cache_ctx = nullptr;
    ggml_backend_buffer_t cache_buf = nullptr;
    std::vector<ggml_tensor*> cache;
    std::vector<float> memory; // moving averages, [alpha][mem]
    std::array<float, kContext> context{};
    int64_t n_past = 0; // frames seen

    std::array<float, kFeatures> silence{}; // features of the silent second channel

    ~euphon_vadr_stream() {
        if (galloc)
            ggml_gallocr_free(galloc);
        if (cache_buf)
            ggml_backend_buffer_free(cache_buf);
        if (cache_ctx)
            ggml_free(cache_ctx);
        if (backend)
            ggml_backend_free(backend);
    }
};

extern "C" void euphon_vadr_stream_reset(struct euphon_vadr_stream* st) {
    if (!st)
        return;
    ggml_backend_buffer_clear(st->cache_buf, 0);
    std::fill(st->memory.begin(), st->memory.end(), 0.0f);
    st->context.fill(0.0f);
    st->n_past = 0;
}

extern "C" struct euphon_vadr_stream* euphon_vadr_stream_new(const struct euphon_vadr_model* model) {
    if (!model)
        return nullptr;
    auto st = std::make_unique<euphon_vadr_stream>();
    st->model = model;
    st->backend = core_cpu_backend::init();
    if (!st->backend)
        return nullptr;
    st->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(st->backend));
    const int n = model->n_attention();
    st->cache_ctx = ggml_init({ggml_tensor_overhead() * (size_t)(n + 1), nullptr, /*no_alloc=*/true});
    if (!st->galloc || !st->cache_ctx)
        return nullptr;
    for (int i = 0; i < n; i++)
        st->cache.push_back(ggml_new_tensor_3d(st->cache_ctx, GGML_TYPE_F32, 2 * model->d, model->window - 1, 2));
    st->cache_buf = ggml_backend_alloc_ctx_tensors(st->cache_ctx, st->backend);
    if (!st->cache_buf)
        return nullptr;
    st->memory.resize((size_t)model->mem * model->alpha.size());
    const std::array<float, kContext + kFrame> zeros{};
    front_end().run(zeros.data(), st->silence.data());
    euphon_vadr_stream_reset(st.get());
    return st.release();
}

extern "C" void euphon_vadr_stream_free(struct euphon_vadr_stream* stream) {
    delete stream;
}

// dst [mem * n_alpha, T]: the moving averages after each frame of src0 [mem, T].
static void euphon_vadr_memory_op(ggml_tensor* dst, int ith, int /*nth*/, void* userdata) {
    if (ith != 0)
        return;
    auto* st = (euphon_vadr_stream*)userdata;
    const ggml_tensor* src = dst->src[0];
    const std::vector<float>& alpha = st->model->alpha;
    const int mem = st->model->mem;
    for (int64_t t = 0; t < src->ne[1]; t++) {
        const float* x = (const float*)((const char*)src->data + t * src->nb[1]);
        for (size_t k = 0; k < alpha.size(); k++) {
            float* m = &st->memory[k * mem];
            for (int i = 0; i < mem; i++)
                m[i] = m[i] * alpha[k] + x[i] * (1 - alpha[k]);
        }
        std::memcpy((char*)dst->data + t * dst->nb[1], st->memory.data(), st->memory.size() * sizeof(float));
    }
}

// T <= kMaxFrames frames; wav starts kContext samples before the first.
static bool euphon_vadr_compute(euphon_vadr_stream* st, const float* wav, int T, int n_threads, float* probs) {
    const euphon_vadr_model& m = *st->model;
    const int d = m.d, H = m.heads, dh = d / H, W = m.window;
    const int N = W - 1 + T; // keys: the cache, then the new frames

    const size_t n_nodes = 256 + 64 * (size_t)m.n_attention();
    st->graph_mem.resize(ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false));
    ggml_context* g = ggml_init({st->graph_mem.size(), st->graph_mem.data(), /*no_alloc=*/true});
    if (!g)
        return false;
    ggml_cgraph* gf = ggml_new_graph_custom(g, n_nodes, false);

    ggml_tensor* features = ggml_new_tensor_3d(g, GGML_TYPE_F32, kFeatures, T, 2);
    ggml_set_input(features);
    ggml_tensor* bias = ggml_new_tensor_3d(g, GGML_TYPE_F32, N, T, H);
    ggml_set_input(bias);

    auto linear = [&](const Linear& l, ggml_tensor* x) { return ggml_add(g, ggml_mul_mat(g, l.w, x), l.b); };
    auto norm = [&](const Linear& l, ggml_tensor* x) {
        return ggml_add(g, ggml_mul(g, ggml_norm(g, x, 1e-5f), l.w), l.b);
    };
    auto ff = [&](const Linear& l0, const Linear& l3, ggml_tensor* x) {
        return linear(l3, ggml_gelu_erf(g, linear(l0, x)));
    };
    auto channel = [&](ggml_tensor* x, int c) {
        return ggml_view_3d(g, x, x->ne[0], x->ne[1], 1, x->nb[1], x->nb[2], c * x->nb[2]);
    };
    int i_cache = 0;
    auto attend = [&](const Attention& a, ggml_tensor* query, ggml_tensor* source) {
        ggml_tensor* cache = st->cache[i_cache++];
        ggml_tensor* kv = ggml_concat(g, cache, linear(a.kv, source), 1); // [2 d, N, 2]
        ggml_tensor* last = ggml_view_3d(g, kv, 2 * d, W - 1, 2, kv->nb[1], kv->nb[2], T * kv->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(g, last, cache));
        const size_t fl = sizeof(float);
        ggml_tensor* k = ggml_view_4d(g, kv, dh, H, N, 2, dh * fl, kv->nb[1], kv->nb[2], 0);
        ggml_tensor* v = ggml_view_4d(g, kv, dh, H, N, 2, dh * fl, kv->nb[1], kv->nb[2], d * fl);
        ggml_tensor* q = ggml_reshape_4d(g, linear(a.q, query), dh, H, T, 2);
        k = ggml_cont(g, ggml_permute(g, k, 0, 2, 1, 3)); // [dh, N, H, 2]
        v = ggml_cont(g, ggml_permute(g, v, 1, 2, 0, 3)); // [N, dh, H, 2]
        q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // [dh, T, H, 2]
        ggml_tensor* s = ggml_soft_max_ext(g, ggml_mul_mat(g, k, q), bias, 1.0f / std::sqrt((float)dh), 0.0f);
        ggml_tensor* o = ggml_permute(g, ggml_mul_mat(g, v, s), 0, 2, 1, 3); // [dh, H, T, 2]
        return linear(a.o, ggml_cont_3d(g, o, d, T, 2));
    };

    ggml_tensor* x = linear(m.in2, ggml_gelu_erf(g, linear(m.in0, features)));
    x = ggml_add(g, x, ggml_reshape_3d(g, m.channel_emb, d, 1, 2));
    for (const ChannelLayer& l : m.channel_layers) {
        ggml_tensor* h = norm(l.ln1, x);
        x = ggml_add(g, x, attend(l.att, h, h));
        x = ggml_add(g, x, ff(l.ff0, l.ff3, norm(l.ln2, x)));
    }
    // Slow memory: both channels in, added to the user's channel.
    ggml_tensor* both = ggml_cont_2d(g, ggml_permute(g, x, 0, 2, 1, 3), 2 * d, T);
    ggml_tensor* mem_args[1] = {linear(m.mem_in, both)};
    ggml_tensor* mem = ggml_custom_4d(g, GGML_TYPE_F32, (int64_t)st->memory.size(), T, 1, 1, mem_args, 1,
                                      euphon_vadr_memory_op, /*n_tasks=*/1, st);
    x = ggml_concat(g, ggml_add(g, channel(x, 0), linear(m.mem_out, mem)), channel(x, 1), 2);
    for (const CrossLayer& l : m.cross_layers) {
        ggml_tensor* h = norm(l.ln_s, x);
        x = ggml_add(g, x, attend(l.self_att, h, h));
        ggml_tensor* o = norm(l.ln_kv, x); // each channel reads the other one
        ggml_tensor* other = ggml_concat(g, channel(o, 1), channel(o, 0), 2);
        x = ggml_add(g, x, attend(l.cross_att, norm(l.ln_q, x), other));
        x = ggml_add(g, x, ff(l.ff0, l.ff3, norm(l.ln_f, x)));
    }
    ggml_tensor* out = ggml_sigmoid(g, linear(m.vad, norm(m.ln_out, channel(x, 0))));
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    bool ok = ggml_gallocr_alloc_graph(st->galloc, gf);
    if (ok) {
        std::vector<float> f((size_t)kFeatures * T * 2);
        const FrontEnd& fe = front_end();
        core_parallel::for_each_chunk(T, T >= 32 ? n_threads : 1, [&](int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                fe.run(wav + (size_t)t * kFrame, &f[(size_t)t * kFeatures]);
                std::copy(st->silence.begin(), st->silence.end(), &f[(size_t)(T + t) * kFeatures]);
            }
        });
        ggml_backend_tensor_set(features, f.data(), 0, f.size() * sizeof(float));

        // ALiBi: the older a key, the lower its weight. Frames outside the
        // window, in the future or before the start are excluded.
        std::vector<float> b((size_t)N * T * H, -std::numeric_limits<float>::infinity());
        for (int h = 0; h < H; h++) {
            const float slope = std::pow(2.0f, -8.0f * (float)(h + 1) / (float)H);
            for (int t = 0; t < T; t++) {
                const int max_age = (int)std::min<int64_t>(W - 1, st->n_past + t);
                float* newest = &b[((size_t)h * T + t) * N + W - 1 + t];
                for (int age = 0; age <= max_age; age++)
                    newest[-age] = -slope * (float)age;
            }
        }
        ggml_backend_tensor_set(bias, b.data(), 0, b.size() * sizeof(float));

        core_cpu_backend::set_n_threads(st->backend, n_threads);
        ok = ggml_backend_graph_compute(st->backend, gf) == GGML_STATUS_SUCCESS;
        if (ok)
            ggml_backend_tensor_get(out, probs, 0, (size_t)T * sizeof(float));
    }
    ggml_free(g);
    st->n_past += T;
    return ok;
}

extern "C" int euphon_vadr_stream_push(struct euphon_vadr_stream* st, const float* samples, int n_frames, int n_threads,
                                       float* probs) {
    if (!st || n_frames < 0 || (n_frames > 0 && (!samples || !probs)))
        return -1;
    n_threads = std::max(1, n_threads);
    std::vector<float> wav;
    for (int done = 0; done < n_frames;) {
        const int T = std::min(kMaxFrames, n_frames - done);
        const float* src = samples + (size_t)done * kFrame;
        wav.assign(st->context.begin(), st->context.end());
        wav.insert(wav.end(), src, src + (size_t)T * kFrame);
        std::copy(wav.end() - kContext, wav.end(), st->context.begin());
        if (!euphon_vadr_compute(st, wav.data(), T, n_threads, probs + done)) {
            fprintf(stderr, "euphon_vadr: the computation failed\n");
            euphon_vadr_stream_reset(st);
            return -2;
        }
        done += T;
    }
    return 0;
}
