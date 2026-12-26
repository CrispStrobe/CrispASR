// euphon_vadr.cpp — Euphon VAD-R runtime. See euphon_vadr.h.
//
// The network and the audio front end follow the C++ runtime that TetiAI S.R.L.
// publishes with the GGUF files (Apache-2.0, Copyright 2026 TetiAI S.R.L.,
// huggingface.co/tetiai/euphon-vad-r-GGUF, src/euphon_vadr.cpp). Changed for
// CrispASR: that runtime computes one 20 ms frame per graph; this one computes
// many, with threads, and leaves out what a silent agent makes constant.

#include "euphon_vadr.h"

#include "core/cpu_convnext.h" // gelu_erf
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"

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
constexpr int kMaxFrames = 64;   // per graph
constexpr int kCacheSlack = 128; // frames a key/value cache can take before it is moved back
constexpr int kAlign = 16;       // ggml's fast paths want row lengths that are multiples of this

constexpr int round_up(int x) {
    return (x + kAlign - 1) / kAlign * kAlign;
}

// ── Audio front end ────────────────────────────────────────────────────────
// Per frame: two log-mel columns, and pitch, voicing and energy from an
// autocorrelation at 8 kHz. The Fourier transforms are matrix products in the
// graph, FrontEnd::run does the rest.

struct FrontEnd {
    struct Band { // mel filters that a frequency bin belongs to
        int first = 0, n = 0;
        float weight[2] = {};
    };
    std::array<Band, kBins> bands;
    std::vector<float> inv; // [kPitchBins][kLags]: power spectrum -> autocorrelation
    std::array<float, kLags> window_ac{};
    std::array<float, kLags> octave_cost{}, log_f0{}; // from kLagMin on

    // [2 * bins][n]: windowed cos rows, then -sin
    static std::vector<float> dft(int n, int fft) {
        const int bins = fft / 2 + 1;
        std::vector<float> b((size_t)n * 2 * bins);
        for (int k = 0; k < bins; k++) {
            for (int i = 0; i < n; i++) {
                const double w = 0.5 - 0.5 * std::cos(2 * kPi * i / n), a = 2 * kPi * k * i / fft;
                b[(size_t)k * n + i] = (float)(std::cos(a) * w);
                b[(size_t)(bins + k) * n + i] = (float)(-std::sin(a) * w);
            }
        }
        return b;
    }

    FrontEnd() {
        // Slaney mel filters
        const double nyquist = EUPHON_VADR_SAMPLE_RATE / 2;
        const double logstep = std::log(6.4) / 27.0;
        auto hz = [&](double m) { return m >= 15.0 ? 1000.0 * std::exp(logstep * (m - 15.0)) : 200.0 * m / 3.0; };
        const double mel_max = 15.0 + std::log(nyquist / 1000.0) / logstep;
        std::array<double, kMels + 2> f;
        for (int i = 0; i < kMels + 2; i++)
            f[i] = hz(mel_max * i / (kMels + 1));
        for (int k = 0; k < kBins; k++) {
            const double x = nyquist * k / (kBins - 1);
            Band& band = bands[k];
            for (int m = 0; m < kMels; m++) {
                const double up = (x - f[m]) / (f[m + 1] - f[m]), down = (f[m + 2] - x) / (f[m + 2] - f[m + 1]);
                const float w = (float)(std::max(0.0, std::min(up, down)) * 2.0 / (f[m + 2] - f[m]));
                if (w <= 0.0f || band.n == 2) // triangles overlap with their neighbours only
                    continue;
                if (band.n == 0)
                    band.first = m;
                band.weight[band.n++] = w;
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

    // mel: two spectra, kBins real then kBins imaginary parts each. pitch: one of
    // 2 * kPitchBins. out: kFeatures values.
    void run(const float* mel, const float* pitch, float* out) const {
        for (int h = 0; h < 2; h++, mel += 2 * kBins, out += kMels) {
            std::array<float, kMels> sum{};
            for (int k = 0; k < kBins; k++) {
                const float p = mel[k] * mel[k] + mel[kBins + k] * mel[kBins + k];
                for (int i = 0; i < bands[k].n; i++)
                    sum[bands[k].first + i] += p * bands[k].weight[i];
            }
            for (int m = 0; m < kMels; m++)
                out[m] = (std::log(sum[m] + 1e-6f) + 5.0f) / 4.0f;
        }
        std::array<float, kLags> ac{};
        for (int k = 0; k < kPitchBins; k++) {
            const float p = pitch[k] * pitch[k] + pitch[kPitchBins + k] * pitch[kPitchBins + k];
            const float* row = &inv[(size_t)k * kLags];
            for (int l = 0; l < kLags; l++)
                ac[l] += p * row[l];
        }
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
        out[0] = voicing > 0.45f ? log_f0[at] : 0.0f;
        out[1] = voicing;
        out[2] = (std::log(ac[0] / kPitchWin + 1e-9f) + 8.0f) / 4.0f;
    }
};

const FrontEnd& front_end() {
    static const FrontEnd f;
    return f;
}

// dst [kFeatures, n] from the spectra src0 [2 * kBins, 2 n] and src1 [2 * kPitchBins, n].
void features_op(ggml_tensor* dst, int ith, int nth, void*) {
    const FrontEnd& fe = front_end();
    const float *mel = (const float*)dst->src[0]->data, *pitch = (const float*)dst->src[1]->data;
    const int64_t n = dst->ne[1];
    for (int64_t t = n * ith / nth; t < n * (ith + 1) / nth; t++)
        fe.run(mel + t * 2 * 2 * kBins, pitch + t * 2 * kPitchBins, (float*)dst->data + t * kFeatures);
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

    euphon_vadr_thresholds thresholds{};

    Linear in0, in2, mem_in, mem_out, ln_out, vad, eot, backchannel, barge_in, para;
    ggml_tensor* channel_emb = nullptr;
    std::vector<ChannelLayer> channel_layers;
    std::vector<CrossLayer> cross_layers;

    core_gguf::WeightLoad weights;
    ggml_backend_t backend = nullptr;

    // Computed when the model is loaded: the Fourier matrices, and what a silent
    // agent contributes. Its features never change, attention over equal values
    // returns that value whatever the weights, and so its channel stays constant
    // up to the point where it first reads the user's.
    ggml_context* const_ctx = nullptr;
    ggml_backend_buffer_t const_buf = nullptr;
    ggml_tensor *dft_mel = nullptr, *dft_pitch = nullptr;
    ggml_tensor* silent_channel = nullptr; // after the channel layers, [d]
    ggml_tensor* silent_self = nullptr;    // after the self-attention of the first cross layer, [d]
    ggml_tensor* silent_heard = nullptr;   // what the user's channel reads from it there, [d]

    ~euphon_vadr_model() {
        if (const_buf)
            ggml_backend_buffer_free(const_buf);
        if (const_ctx)
            ggml_free(const_ctx);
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
    auto f32 = [&](const char* name, float def) {
        const int64_t id = gguf_find_key(g, (std::string("euphon-vad-r.") + name).c_str());
        return id >= 0 && gguf_get_kv_type(g, id) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(g, id) : def;
    };
    m.thresholds = {f32("eot_threshold", 0.5f), f32("eot_min_silence_ms", 100.0f), f32("barge_threshold", 0.5f),
                    f32("bc_threshold", 0.5f)};
    core_gguf::free_metadata(g);

    if (arch != "euphon-vad-r") {
        fprintf(stderr, "euphon_vadr: '%s' is not an Euphon VAD-R model (architecture '%s')\n", path, arch.c_str());
        return false;
    }
    auto in = [](int64_t x, int64_t lo, int64_t hi) { return x >= lo && x <= hi; };
    bool ok = in(d, 1, 8192) && in(heads, 1, 256) && in(window, 2, 65536) && in(mem, 1, 8192) && in(n_channel, 0, 64) &&
              in(n_cross, 1, 64) && d % heads == 0 && in((int64_t)taus.size(), 1, 64);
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
    linear(m.eot, "heads.eot", d, 1);
    linear(m.backchannel, "heads.backchannel", d, 1);
    linear(m.barge_in, "heads.barge_in", d, 1);
    linear(m.para, "heads.para", d, 4);
    return ok;
}

// ── Stream ─────────────────────────────────────────────────────────────────

struct euphon_vadr_stream {
    const euphon_vadr_model* model = nullptr;
    bool with_agent = false;
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc = nullptr;
    std::vector<uint8_t> graph_mem;

    // State. Per attention, keys [d / heads, capacity, heads, channels] and values
    // [capacity, d / heads, heads, channels]. New frames are appended at `end`, and
    // read together with the frames before them without a copy. When the capacity
    // is used up, the last window - 1 frames move back to the front.
    struct Cache {
        ggml_tensor *k = nullptr, *v = nullptr;
    };
    std::vector<Cache> caches;
    ggml_context* cache_ctx = nullptr;
    ggml_backend_buffer_t cache_buf = nullptr;
    int start = 0, end = 0, capacity = 0;
    std::vector<float> memory; // moving averages, [alpha][mem]
    std::array<std::array<float, kContext>, 2> context{};
    int64_t n_past = 0; // frames seen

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

    void make_room(int n_frames) {
        if (end + n_frames <= capacity)
            return;
        const int keep = model->window - 1;
        auto move_rows = [&](ggml_tensor* t, size_t row, size_t n_rows, size_t frame) {
            for (size_t i = 0; i < n_rows; i++) {
                char* p = (char*)t->data + i * row;
                std::memmove(p + (size_t)(start - keep) * frame, p + (size_t)(end - keep) * frame,
                             (size_t)keep * frame);
            }
        };
        for (const Cache& c : caches) {
            move_rows(c.k, c.k->nb[2], (size_t)(c.k->ne[2] * c.k->ne[3]), c.k->nb[1]);
            move_rows(c.v, c.v->nb[1], (size_t)(c.v->ne[1] * c.v->ne[2] * c.v->ne[3]), c.v->nb[0]);
        }
        end = start;
    }
};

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

// T <= kMaxFrames frames. wav: per channel, kContext samples and then the frames;
// wav[1] only in a stream with agent. `silent`, if not null, receives the values
// for euphon_vadr_model::silent_*, one after the other.
static bool euphon_vadr_compute(euphon_vadr_stream* st, const float* const wav[2], int T, int n_threads,
                                euphon_vadr_frame* frames, float* silent = nullptr) {
    const euphon_vadr_model& m = *st->model;
    const int d = m.d, H = m.heads, dh = d / H, W = m.window;
    const int N = round_up(W - 1 + T); // keys: the window of the first new frame, and the new ones
    const int C = st->with_agent ? 2 : 1;
    const size_t fl = sizeof(float);
    st->make_room(T);

    const size_t n_nodes = 256 + 96 * (m.channel_layers.size() + 2 * m.cross_layers.size());
    st->graph_mem.resize(ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false));
    ggml_context* g = ggml_init({st->graph_mem.size(), st->graph_mem.data(), /*no_alloc=*/true});
    if (!g)
        return false;
    ggml_cgraph* gf = ggml_new_graph_custom(g, n_nodes, false);

    ggml_tensor* mel_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, kFft, 2 * T * C);
    ggml_tensor* pitch_in = ggml_new_tensor_2d(g, GGML_TYPE_F32, kPitchWin, T * C);
    ggml_tensor* bias = ggml_new_tensor_3d(g, GGML_TYPE_F32, N, T, H);
    for (ggml_tensor* t : {mel_in, pitch_in, bias})
        ggml_set_input(t);

    auto linear = [&](const Linear& l, ggml_tensor* x) { return ggml_add(g, ggml_mul_mat(g, l.w, x), l.b); };
    auto norm = [&](const Linear& l, ggml_tensor* x) {
        return ggml_add(g, ggml_mul(g, ggml_norm(g, x, 1e-5f), l.w), l.b);
    };
    auto ff = [&](const Linear& l0, const Linear& l3, ggml_tensor* x) {
        return linear(l3, core_cpu_convnext::gelu_erf(g, linear(l0, x)));
    };
    auto channel = [&](ggml_tensor* x, int c) {
        return ggml_view_3d(g, x, x->ne[0], x->ne[1], 1, x->nb[1], x->nb[2], c * x->nb[2]);
    };
    size_t i_cache = 0;
    auto attend = [&](const Attention& a, ggml_tensor* query, ggml_tensor* source) { // [d, T, channels] each
        const euphon_vadr_stream::Cache& c = st->caches[i_cache++];
        const int n = (int)source->ne[2];
        GGML_ASSERT(c.k->ne[3] == n && query->ne[2] == n);
        ggml_tensor* kv = linear(a.kv, source); // [2 d, T, n]: keys, then values
        ggml_tensor* k = ggml_view_4d(g, kv, dh, H, T, n, dh * fl, kv->nb[1], kv->nb[2], 0);
        ggml_tensor* v = ggml_view_4d(g, kv, dh, H, T, n, dh * fl, kv->nb[1], kv->nb[2], d * fl);
        // Written before the caches are read: the graph runs in the order it is expanded.
        const int at = st->end, from = at + T - N;
        ggml_build_forward_expand(
            gf, ggml_cpy(g, ggml_permute(g, k, 0, 2, 1, 3),
                         ggml_view_4d(g, c.k, dh, T, H, n, c.k->nb[1], c.k->nb[2], c.k->nb[3], at * c.k->nb[1])));
        ggml_build_forward_expand(
            gf, ggml_cpy(g, ggml_permute(g, v, 1, 2, 0, 3),
                         ggml_view_4d(g, c.v, T, dh, H, n, c.v->nb[1], c.v->nb[2], c.v->nb[3], at * c.v->nb[0])));
        k = ggml_view_4d(g, c.k, dh, N, H, n, c.k->nb[1], c.k->nb[2], c.k->nb[3], from * c.k->nb[1]);
        v = ggml_view_4d(g, c.v, N, dh, H, n, c.v->nb[1], c.v->nb[2], c.v->nb[3], from * c.v->nb[0]);
        ggml_tensor* q = ggml_reshape_4d(g, linear(a.q, query), dh, H, T, n);
        q = ggml_cont(g, ggml_permute(g, q, 0, 2, 1, 3)); // [dh, T, H, n]
        ggml_tensor* s = ggml_soft_max_ext(g, ggml_mul_mat(g, k, q), bias, 1.0f / std::sqrt((float)dh), 0.0f);
        ggml_tensor* o = ggml_permute(g, ggml_mul_mat(g, v, s), 0, 2, 1, 3); // [dh, H, T, n]
        return linear(a.o, ggml_cont_3d(g, o, d, T, n));
    };
    auto constant = [&](ggml_tensor* t) { return ggml_repeat_4d(g, t, d, T, 1, 1); };

    ggml_tensor* spectra[2] = {ggml_mul_mat(g, m.dft_mel, mel_in), ggml_mul_mat(g, m.dft_pitch, pitch_in)};
    ggml_tensor* x =
        ggml_custom_4d(g, GGML_TYPE_F32, kFeatures, T * C, 1, 1, spectra, 2, features_op, GGML_N_TASKS_MAX, nullptr);
    x = ggml_reshape_3d(g, x, kFeatures, T, C);
    x = linear(m.in2, core_cpu_convnext::gelu_erf(g, linear(m.in0, x)));
    x = ggml_add(g, x, ggml_view_3d(g, m.channel_emb, d, 1, C, m.channel_emb->nb[1], m.channel_emb->nb[1], 0));
    for (const ChannelLayer& l : m.channel_layers) {
        ggml_tensor* h = norm(l.ln1, x);
        x = ggml_add(g, x, attend(l.att, h, h));
        x = ggml_add(g, x, ff(l.ff0, l.ff3, norm(l.ln2, x)));
    }
    ggml_tensor* user = channel(x, 0);
    ggml_tensor* agent = st->with_agent ? channel(x, 1) : constant(m.silent_channel);
    ggml_tensor* consts[3] = {agent, nullptr, nullptr};

    // Slow memory: both channels in, added to the user's.
    ggml_tensor* mem_args[1] = {linear(m.mem_in, ggml_concat(g, user, agent, 0))};
    ggml_tensor* mem = ggml_custom_4d(g, GGML_TYPE_F32, (int64_t)st->memory.size(), T, 1, 1, mem_args, 1,
                                      euphon_vadr_memory_op, /*n_tasks=*/1, st);
    user = ggml_add(g, user, linear(m.mem_out, mem));

    // Each channel reads itself, then the other one. The outputs need only the
    // user's channel, so the last layer computes the agent's no further than that.
    for (size_t i = 0; i < m.cross_layers.size(); i++) {
        const CrossLayer& l = m.cross_layers[i];
        const bool last = i + 1 == m.cross_layers.size();
        if (i == 0 && !st->with_agent) {
            ggml_tensor* h = norm(l.ln_s, user);
            user = ggml_add(g, user, attend(l.self_att, h, h));
            if (!last) {
                agent = constant(m.silent_self);
                agent = ggml_add(g, agent, attend(l.cross_att, norm(l.ln_q, agent), norm(l.ln_kv, user)));
            }
            user = ggml_add(g, user, m.silent_heard);
        } else {
            x = ggml_concat(g, user, agent, 2);
            ggml_tensor* h = norm(l.ln_s, x);
            x = ggml_add(g, x, attend(l.self_att, h, h));
            ggml_tensor* o = norm(l.ln_kv, x);
            user = channel(x, 0);
            ggml_tensor* heard;
            if (last) {
                heard = attend(l.cross_att, norm(l.ln_q, user), channel(o, 1));
            } else {
                heard = attend(l.cross_att, norm(l.ln_q, x), ggml_concat(g, channel(o, 1), channel(o, 0), 2));
            }
            if (i == 0) {
                consts[1] = channel(x, 1);
                consts[2] = channel(heard, 0);
            }
            if (!last) {
                x = ggml_add(g, x, heard);
                user = channel(x, 0);
                agent = channel(x, 1);
            } else {
                user = ggml_add(g, user, heard);
            }
        }
        if (last) {
            user = ggml_add(g, user, ff(l.ff0, l.ff3, norm(l.ln_f, user)));
        } else {
            x = ggml_concat(g, user, agent, 2);
            x = ggml_add(g, x, ff(l.ff0, l.ff3, norm(l.ln_f, x)));
            user = channel(x, 0);
            agent = channel(x, 1);
        }
    }
    ggml_tensor* y = norm(m.ln_out, user);
    ggml_tensor* out = linear(m.vad, y); // [8, T] in the order of euphon_vadr_frame
    for (const Linear* head : {&m.eot, &m.backchannel, &m.barge_in, &m.para})
        out = ggml_concat(g, out, linear(*head, y), 0);
    out = ggml_sigmoid(g, out);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 3 && silent; i++) {
        consts[i] = ggml_cont(g, consts[i]);
        ggml_set_output(consts[i]);
        ggml_build_forward_expand(gf, consts[i]);
    }

    bool ok = ggml_gallocr_alloc_graph(st->galloc, gf);
    if (ok) {
        auto *mel = (float*)mel_in->data, *pitch = (float*)pitch_in->data;
        for (int c = 0; c < C; c++) {
            for (int t = 0; t < T; t++) {
                const float* w = wav[c] + (size_t)t * kFrame;
                for (int h = 0; h < 2; h++, mel += kFft)
                    std::memcpy(mel, w + kContext - (kFft - kHop) + h * kHop, kFft * fl);
                for (int i = 0; i < kPitchWin; i++) // 8 kHz
                    *pitch++ = 0.5f * (w[2 * i] + w[2 * i + 1]);
            }
        }
        // ALiBi: the older a key, the lower its weight. Frames outside the
        // window, in the future or before the start are excluded.
        auto* b = (float*)bias->data;
        std::fill(b, b + ggml_nelements(bias), -std::numeric_limits<float>::infinity());
        for (int h = 0; h < H; h++) {
            const float slope = std::pow(2.0f, -8.0f * (float)(h + 1) / (float)H);
            for (int t = 0; t < T; t++) {
                const int max_age = (int)std::min<int64_t>(W - 1, st->n_past + t);
                float* newest = &b[((size_t)h * T + t) * N + N - T + t];
                for (int age = 0; age <= max_age; age++)
                    newest[-age] = -slope * (float)age;
            }
        }
        core_cpu_backend::set_n_threads(st->backend, n_threads);
        ok = ggml_backend_graph_compute(st->backend, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok) {
        static_assert(sizeof(euphon_vadr_frame) == 8 * sizeof(float), "one float per output");
        std::memcpy(frames, out->data, (size_t)T * sizeof(euphon_vadr_frame));
        for (int i = 0; i < 3 && silent; i++)
            std::memcpy(silent + (size_t)i * d, consts[i]->data, d * fl);
    }
    ggml_free(g);
    st->n_past += T;
    st->end += T;
    return ok;
}

extern "C" void euphon_vadr_stream_reset(struct euphon_vadr_stream* st) {
    if (!st)
        return;
    // Frames from before the start have no weight, but 0 times NaN would be NaN.
    ggml_backend_buffer_clear(st->cache_buf, 0);
    std::fill(st->memory.begin(), st->memory.end(), 0.0f);
    for (auto& c : st->context)
        c.fill(0.0f);
    st->n_past = 0;
    st->end = st->start;
}

extern "C" struct euphon_vadr_stream* euphon_vadr_stream_new(const struct euphon_vadr_model* model, int with_agent) {
    if (!model)
        return nullptr;
    auto st = std::make_unique<euphon_vadr_stream>();
    st->model = model;
    st->with_agent = with_agent != 0;
    st->backend = core_cpu_backend::init();
    if (!st->backend)
        return nullptr;
#ifdef __EMSCRIPTEN__
    // ggml's WebAssembly code cuts off the decimals of 8-bit activations unless told to
    // round. That moved probabilities by up to 0.04 and some events by 40 ms.
    ggml_backend_cpu_set_wasm_q8_0_rounding(st->backend, true);
#endif

    // Channels per attention, in the order the graph runs them.
    std::vector<int> channels(model->channel_layers.size(), with_agent ? 2 : 1);
    for (size_t i = 0; i < model->cross_layers.size(); i++) {
        const bool last = i + 1 == model->cross_layers.size(), user_only = i == 0 && !with_agent;
        channels.push_back(user_only ? 1 : 2);
        if (!(user_only && last))
            channels.push_back(user_only || last ? 1 : 2);
    }
    st->start = st->end = round_up(model->window - 1 + kMaxFrames);
    st->capacity = st->start + kCacheSlack;
    st->galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(st->backend));
    st->cache_ctx = ggml_init({ggml_tensor_overhead() * (2 * channels.size() + 1), nullptr, /*no_alloc=*/true});
    if (!st->galloc || !st->cache_ctx)
        return nullptr;
    const int dh = model->d / model->heads;
    for (int n : channels) {
        st->caches.push_back({ggml_new_tensor_4d(st->cache_ctx, GGML_TYPE_F32, dh, st->capacity, model->heads, n),
                              ggml_new_tensor_4d(st->cache_ctx, GGML_TYPE_F32, st->capacity, dh, model->heads, n)});
    }
    st->cache_buf = ggml_backend_alloc_ctx_tensors(st->cache_ctx, st->backend);
    if (!st->cache_buf)
        return nullptr;
    st->memory.resize((size_t)model->mem * model->alpha.size());
    euphon_vadr_stream_reset(st.get());
    return st.release();
}

extern "C" void euphon_vadr_stream_free(struct euphon_vadr_stream* stream) {
    delete stream;
}

extern "C" int euphon_vadr_stream_push(struct euphon_vadr_stream* st, const float* user, const float* agent,
                                       int n_frames, int n_threads, struct euphon_vadr_frame* out) {
    if (!st || n_frames < 0 || (n_frames > 0 && (!user || !out)))
        return -1;
    n_threads = std::max(1, n_threads);
    std::vector<float> wav[2];
    const float* const in[2] = {user, agent};
    for (int done = 0; done < n_frames;) {
        const int T = std::min(kMaxFrames, n_frames - done);
        const size_t n = (size_t)T * kFrame;
        for (int c = 0; c < (st->with_agent ? 2 : 1); c++) {
            wav[c].assign(st->context[c].begin(), st->context[c].end());
            if (in[c])
                wav[c].insert(wav[c].end(), in[c] + (size_t)done * kFrame, in[c] + (size_t)done * kFrame + n);
            else
                wav[c].resize(kContext + n, 0.0f);
            std::copy(wav[c].end() - kContext, wav[c].end(), st->context[c].begin());
        }
        const float* const p[2] = {wav[0].data(), wav[1].data()};
        if (!euphon_vadr_compute(st, p, T, n_threads, out + done)) {
            fprintf(stderr, "euphon_vadr: the computation failed\n");
            euphon_vadr_stream_reset(st);
            return -2;
        }
        done += T;
    }
    return 0;
}

// ── Loading ────────────────────────────────────────────────────────────────

static bool euphon_vadr_compute_constants(euphon_vadr_model& m) {
    m.const_ctx = ggml_init({ggml_tensor_overhead() * 8, nullptr, /*no_alloc=*/true});
    if (!m.const_ctx)
        return false;
    m.dft_mel = ggml_new_tensor_2d(m.const_ctx, GGML_TYPE_F32, kFft, 2 * kBins);
    m.dft_pitch = ggml_new_tensor_2d(m.const_ctx, GGML_TYPE_F32, kPitchWin, 2 * kPitchBins);
    ggml_tensor** const silent[3] = {&m.silent_channel, &m.silent_self, &m.silent_heard};
    for (ggml_tensor** t : silent)
        *t = ggml_new_tensor_1d(m.const_ctx, GGML_TYPE_F32, m.d);
    m.const_buf = ggml_backend_alloc_ctx_tensors(m.const_ctx, m.backend);
    if (!m.const_buf)
        return false;
    const std::vector<float> mel = FrontEnd::dft(kFft, kFft), pitch = FrontEnd::dft(kPitchWin, kPitchFft);
    ggml_backend_tensor_set(m.dft_mel, mel.data(), 0, ggml_nbytes(m.dft_mel));
    ggml_backend_tensor_set(m.dft_pitch, pitch.data(), 0, ggml_nbytes(m.dft_pitch));

    const std::unique_ptr<euphon_vadr_stream> st(euphon_vadr_stream_new(&m, /*with_agent=*/1));
    const std::vector<float> zeros(kContext + kFrame, 0.0f);
    const float* const wav[2] = {zeros.data(), zeros.data()};
    std::vector<float> values(3 * (size_t)m.d);
    euphon_vadr_frame frame;
    if (!st || !euphon_vadr_compute(st.get(), wav, 1, 1, &frame, values.data()))
        return false;
    for (int i = 0; i < 3; i++)
        ggml_backend_tensor_set(*silent[i], &values[(size_t)i * m.d], 0, (size_t)m.d * sizeof(float));
    return true;
}

extern "C" bool euphon_vadr_is_model_file(const char* path) {
    char magic[4] = {};
    FILE* f = path ? ggml_fopen(path, "rb") : nullptr;
    if (!f)
        return false;
    const bool gguf = fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "GGUF", 4) == 0;
    fclose(f);
    gguf_context* g = gguf ? core_gguf::open_metadata(path) : nullptr;
    if (!g)
        return false;
    const bool found = core_gguf::kv_str(g, "general.architecture", "") == std::string("euphon-vad-r");
    core_gguf::free_metadata(g);
    return found;
}

extern "C" struct euphon_vadr_model* euphon_vadr_init(const char* model_path) {
    if (!model_path)
        return nullptr;
    auto m = std::make_unique<euphon_vadr_model>();
    if (!euphon_vadr_read_metadata(*m, model_path))
        return nullptr;
    m->backend = core_cpu_backend::init();
    if (!m->backend || !core_gguf::load_weights(model_path, m->backend, "euphon_vadr", m->weights) ||
        !euphon_vadr_bind(*m) || !euphon_vadr_compute_constants(*m))
        return nullptr;
    return m.release();
}

extern "C" void euphon_vadr_free(struct euphon_vadr_model* model) {
    delete model;
}

extern "C" struct euphon_vadr_thresholds euphon_vadr_get_thresholds(const struct euphon_vadr_model* model) {
    return model->thresholds;
}
