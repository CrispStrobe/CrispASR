// tiny_voca_tts.cpp — Tiny-Voca v2 TTS native CPU runtime.
//
// See tiny_voca_tts.h for the architecture summary and docs/tts.md for the
// front end and the honest list of what is approximated (vowelization).
//
// Tensor names are the PyTorch state_dict names (models/convert-tiny-voca-to-gguf.py);
// tools/reference_backends/tiny_voca_tts.py dumps the same stages for diffing
// (CRISPASR_TINY_VOCA_DUMP=<dir> writes hidden/durations/prosody/acoustic/audio).
//
// One utterance per model call (the reference model pads a batch; upstream
// speak_text() also runs one sentence at a time, so no padding mask is needed
// here: every mask is all-true).

#include "tiny_voca_tts.h"
#include "core/thread_object.h"

#include "core/cpu_gelu.h"
#include "core/cpu_linear.h"
#include "core/crispasr_env.h"
#include "core/fft.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "core/tiny_voca_text.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Bench / debug gates
// ---------------------------------------------------------------------------

static bool tv_bench_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = crispasr_env::get("CRISPASR_TINY_VOCA_BENCH");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

struct tv_bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit tv_bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~tv_bench_stage() {
        if (!tv_bench_enabled())
            return;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "  tiny_voca_bench: %-20s %.2f ms\n", name, ms);
    }
};

static std::string tv_dump_dir() {
    const char* e = crispasr_env::get("CRISPASR_TINY_VOCA_DUMP");
    return (e && *e) ? std::string(e) : std::string();
}

static void tv_dump_f32(const char* name, const float* data, size_t n) {
    std::string dir = tv_dump_dir();
    if (dir.empty())
        return;
    std::string path = dir + "/" + name;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
        return;
    std::fwrite(data, sizeof(float), n, f);
    std::fclose(f);
}

// ---------------------------------------------------------------------------
// Hyperparameters and weights
// ---------------------------------------------------------------------------

struct tiny_voca_hparams {
    int sample_rate = 24000;
    int hop = 256;
    int channels = 192;
    int heads = 4;
    int feedforward = 640;
    int kernel = 7;
    int encoder_layers = 4;
    int prosody_layers = 2;
    int acoustic_layers = 5;
    int predictor_channels = 128;
    int synth_fft = 512;
    int synth_hop = 128;
    int noise_fft = 256;
    int noise_hop = 64;
    int cep_causal = 80;
    int cep_anti = 16;
    int noise_cep = 32;
    float harmonic_limit = 0.47f;
    int max_tokens = 512;
    int max_frames = 3000;
    float f0_min = 50.0f;
    float f0_max = 600.0f;
    float pitch_reference_hz = 200.0f;
    bool voicing_gate = true;
    bool pulsed_noise = false;
    float duration_phone_offset = 0.008f;
    float duration_pause_offset = 0.0f;
    int n_vocab = 86;
    int n_voices = 2;
};

struct tv_block {
    std::vector<float> norm1_w, norm1_b, qkv_w, qkv_b, out_w, out_b;
    std::vector<float> norm2_w, norm2_b, dw_w, dw_b, expand_w, expand_b, project_w, project_b;
};

struct tv_stack {
    std::vector<tv_block> blocks;
    std::vector<float> norm_w, norm_b;
    int channels = 0;
    int heads = 0;
    int feedforward = 0;
    int kernel = 0;
};

struct tv_predictor {
    std::vector<float> conv1_w, conv1_b, norm1_w, norm1_b;
    std::vector<float> conv2_w, conv2_b, norm2_w, norm2_b;
    std::vector<float> out_w, out_b;
    int channels = 0;
    int hidden = 0;
};

struct tiny_voca_context {
    tiny_voca_params params;
    tiny_voca_hparams hp;
    std::vector<std::string> symbols;
    std::vector<std::string> voices;
    tiny_voca_text::Lexicon lexicon;
    std::vector<uint8_t> is_phone_token; // vocab
    std::vector<uint8_t> is_vowel_token; // vocab

    std::vector<float> tok_emb; // [V, C]
    std::vector<float> stress_emb, voice_emb, frame_voice_emb;
    std::vector<float> frame_pos_w, frame_pos_b;       // [C,3], [C]
    std::vector<float> prosody_head_w, prosody_head_b; // [3,C], [3]
    std::vector<float> prosody_proj_w, prosody_proj_b; // [C,3], [C]
    tv_stack encoder, prosody_stack, acoustic_stack;
    tv_predictor duration;
    std::vector<float> harmonic_w, harmonic_b; // [cep_causal+cep_anti+2, C]
    std::vector<float> noise_w, noise_b;       // [noise_cep+4, C]
    int cur_speaker = 0;
};

// ---------------------------------------------------------------------------
// Tensor read helper (F32 / F16 -> host float, PyTorch row-major order)
// ---------------------------------------------------------------------------

static bool read_tensor(const core_gguf::tensor_map& tensors, const std::string& name, std::vector<float>& out) {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
        std::fprintf(stderr, "tiny_voca: missing tensor %s\n", name.c_str());
        return false;
    }
    ggml_tensor* t = it->second;
    const int64_t n = ggml_nelements(t);
    out.resize((size_t)n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, (size_t)n * sizeof(float));
        return true;
    }
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> raw((size_t)n);
        ggml_backend_tensor_get(t, raw.data(), 0, (size_t)n * sizeof(ggml_fp16_t));
        for (int64_t i = 0; i < n; i++)
            out[(size_t)i] = ggml_fp16_to_fp32(raw[(size_t)i]);
        return true;
    }
    // A quantized GGUF (Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, ...) is dequantised to
    // host F32 once at load: the runtime does its own float loops, so the
    // quantized file only changes weight fidelity and file size, not the
    // compute path.
    if (ggml_is_quantized(t->type)) {
        const ggml_type_traits* traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            std::fprintf(stderr, "tiny_voca: tensor %s: type %s has no dequantiser\n", name.c_str(),
                         ggml_type_name(t->type));
            return false;
        }
        const int64_t n_per_row = t->ne[0];
        const size_t row_bytes = ggml_row_size(t->type, n_per_row);
        const int64_t nrows = n / n_per_row;
        std::vector<uint8_t> raw((size_t)nrows * row_bytes);
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        for (int64_t r = 0; r < nrows; r++)
            traits->to_float(raw.data() + (size_t)r * row_bytes, out.data() + (size_t)r * (size_t)n_per_row, n_per_row);
        return true;
    }
    std::fprintf(stderr, "tiny_voca: tensor %s has unsupported type %d (%s)\n", name.c_str(), (int)t->type,
                 ggml_type_name(t->type));
    return false;
}

static bool load_stack(const core_gguf::tensor_map& tensors, tv_stack& st, const std::string& prefix, int layers,
                       int channels, int heads, int feedforward, int kernel) {
    st.channels = channels;
    st.heads = heads;
    st.feedforward = feedforward;
    st.kernel = kernel;
    if (!read_tensor(tensors, prefix + ".norm.weight", st.norm_w) ||
        !read_tensor(tensors, prefix + ".norm.bias", st.norm_b))
        return false;
    st.blocks.resize((size_t)layers);
    for (int i = 0; i < layers; i++) {
        std::string p = prefix + ".blocks." + std::to_string(i);
        tv_block& b = st.blocks[(size_t)i];
        if (!read_tensor(tensors, p + ".norm1.weight", b.norm1_w) ||
            !read_tensor(tensors, p + ".norm1.bias", b.norm1_b) ||
            !read_tensor(tensors, p + ".attention.qkv.weight", b.qkv_w) ||
            !read_tensor(tensors, p + ".attention.qkv.bias", b.qkv_b) ||
            !read_tensor(tensors, p + ".attention.out.weight", b.out_w) ||
            !read_tensor(tensors, p + ".attention.out.bias", b.out_b) ||
            !read_tensor(tensors, p + ".norm2.weight", b.norm2_w) ||
            !read_tensor(tensors, p + ".norm2.bias", b.norm2_b) ||
            !read_tensor(tensors, p + ".depthwise.weight", b.dw_w) ||
            !read_tensor(tensors, p + ".depthwise.bias", b.dw_b) ||
            !read_tensor(tensors, p + ".expand.weight", b.expand_w) ||
            !read_tensor(tensors, p + ".expand.bias", b.expand_b) ||
            !read_tensor(tensors, p + ".project.weight", b.project_w) ||
            !read_tensor(tensors, p + ".project.bias", b.project_b))
            return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Math primitives
// ---------------------------------------------------------------------------

static void layernorm(const float* x, const float* w, const float* b, float* y, int T, int C) {
    for (int t = 0; t < T; t++) {
        const float* row = x + (size_t)t * C;
        float* dst = y + (size_t)t * C;
        double mean = 0;
        for (int c = 0; c < C; c++)
            mean += row[c];
        mean /= C;
        double var = 0;
        for (int c = 0; c < C; c++) {
            double d = row[c] - mean;
            var += d * d;
        }
        var /= C;
        float inv = (float)(1.0 / std::sqrt(var + 1e-5));
        for (int c = 0; c < C; c++)
            dst[c] = (float)((row[c] - mean) * inv) * w[c] + b[c];
    }
}

static void linear(const float* x, const float* W, const float* b, float* y, int T, int in, int out) {
    core_cpu_linear::run(x, W, b, y, T, in, out);
}

static void gelu_exact(float* x, int64_t n) {
    const float k = 0.70710678f; // 1/sqrt(2)
    for (int64_t i = 0; i < n; i++)
        x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * k));
}

static float sigmoidf_(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static void softmax(float* x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++)
        m = std::max(m, x[i]);
    float s = 0;
    for (int i = 0; i < n; i++) {
        x[i] = std::exp(x[i] - m);
        s += x[i];
    }
    float inv = 1.0f / s;
    for (int i = 0; i < n; i++)
        x[i] *= inv;
}

// Depthwise Conv1d(k=7, pad=3) over x [T,C] -> y [T,C]; w [C,1,K], b [C].
static void depthwise_conv1d(const float* x, const float* w, const float* b, float* y, int T, int C, int K) {
    const int pad = K / 2;
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            float s = b[c];
            const float* wc = w + (size_t)c * K;
            for (int k = 0; k < K; k++) {
                int tt = t - pad + k;
                if (tt >= 0 && tt < T)
                    s += x[(size_t)tt * C + c] * wc[k];
            }
            y[(size_t)t * C + c] = s;
        }
    }
}

// Conv1d(k=3, pad=1) over x [T,in] -> y [T,out]; w [out,in,3], b [out].
static void conv1d_k3(const float* x, const float* w, const float* b, float* y, int T, int in, int out) {
    for (int t = 0; t < T; t++) {
        for (int o = 0; o < out; o++) {
            float s = b[o];
            const float* wo = w + (size_t)o * in * 3;
            for (int k = 0; k < 3; k++) {
                int tt = t - 1 + k;
                if (tt < 0 || tt >= T)
                    continue;
                const float* xr = x + (size_t)tt * in;
                for (int c = 0; c < in; c++)
                    s += xr[c] * wo[(size_t)c * 3 + k];
            }
            y[(size_t)t * out + o] = s;
        }
    }
}

// ---------------------------------------------------------------------------
// Transformer stack (rotary self-attention + depthwise conv + GELU FFN)
// ---------------------------------------------------------------------------

struct tv_rotary {
    int T = 0, dh = 0;
    std::vector<float> cos_tab, sin_tab; // [(dh/2) * T] as [t][j]
};

static void build_rotary(tv_rotary& r, int T, int dh) {
    r.T = T;
    r.dh = dh;
    int half = dh / 2;
    r.cos_tab.resize((size_t)T * half);
    r.sin_tab.resize((size_t)T * half);
    for (int j = 0; j < half; j++) {
        float inv = 1.0f / std::pow(10000.0f, (float)(2 * j) / (float)dh);
        for (int t = 0; t < T; t++) {
            float angle = (float)t * inv;
            r.cos_tab[(size_t)t * half + j] = std::cos(angle);
            r.sin_tab[(size_t)t * half + j] = std::sin(angle);
        }
    }
}

static void apply_rotary(float* x, const tv_rotary& r) {
    const int half = r.dh / 2;
    for (int j = 0; j < half; j++) {
        float c = r.cos_tab[j], s = r.sin_tab[j];
        float a = x[2 * j], b = x[2 * j + 1];
        x[2 * j] = a * c - b * s;
        x[2 * j + 1] = a * s + b * c;
    }
}

static void attention(const tv_block& blk, const float* x, float* out, int T, int C, int heads) {
    const int dh = C / heads;
    const float scale = 1.0f / std::sqrt((float)dh);
    tv_rotary rot;
    build_rotary(rot, T, dh);

    std::vector<float> n1((size_t)T * C), qkv((size_t)T * 3 * C);
    layernorm(x, blk.norm1_w.data(), blk.norm1_b.data(), n1.data(), T, C);
    linear(n1.data(), blk.qkv_w.data(), blk.qkv_b.data(), qkv.data(), T, C, 3 * C);

    // q, k, v: [T, heads, dh] within their own C block.
    std::vector<float> q((size_t)T * C), k((size_t)T * C), v((size_t)T * C);
    for (int t = 0; t < T; t++) {
        const float* src = qkv.data() + (size_t)t * 3 * C;
        std::memcpy(q.data() + (size_t)t * C, src, sizeof(float) * C);
        std::memcpy(k.data() + (size_t)t * C, src + C, sizeof(float) * C);
        std::memcpy(v.data() + (size_t)t * C, src + 2 * C, sizeof(float) * C);
    }
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < heads; h++) {
            // rotate q and k of this position and head
            float* qp = q.data() + (size_t)t * C + h * dh;
            float* kp = k.data() + (size_t)t * C + h * dh;
            const int half = dh / 2;
            for (int j = 0; j < half; j++) {
                float c = rot.cos_tab[(size_t)t * half + j], s = rot.sin_tab[(size_t)t * half + j];
                float a = qp[2 * j], b = qp[2 * j + 1];
                qp[2 * j] = a * c - b * s;
                qp[2 * j + 1] = a * s + b * c;
                a = kp[2 * j];
                b = kp[2 * j + 1];
                kp[2 * j] = a * c - b * s;
                kp[2 * j + 1] = a * s + b * c;
            }
        }
    }

    std::vector<float> ctx((size_t)T * C, 0.f), scores((size_t)T);
    for (int h = 0; h < heads; h++) {
        for (int t = 0; t < T; t++) {
            const float* qp = q.data() + (size_t)t * C + h * dh;
            for (int s = 0; s < T; s++) {
                const float* kp = k.data() + (size_t)s * C + h * dh;
                float dot = 0;
                for (int d = 0; d < dh; d++)
                    dot += qp[d] * kp[d];
                scores[(size_t)s] = dot * scale;
            }
            softmax(scores.data(), T);
            float* op = ctx.data() + (size_t)t * C + h * dh;
            for (int s = 0; s < T; s++) {
                float p = scores[(size_t)s];
                const float* vp = v.data() + (size_t)s * C + h * dh;
                for (int d = 0; d < dh; d++)
                    op[d] += p * vp[d];
            }
        }
    }
    // output projection
    linear(ctx.data(), blk.out_w.data(), blk.out_b.data(), out, T, C, C);
}

static void tv_stack_forward(const tv_stack& st, const float* x_in, float* x_out, int T) {
    const int C = st.channels;
    const int FF = st.feedforward;
    std::vector<float> x(x_in, x_in + (size_t)T * C);
    std::vector<float> attn((size_t)T * C), n2((size_t)T * C), dw((size_t)T * C), ff((size_t)T * FF);
    std::vector<float> proj((size_t)T * C);
    for (const tv_block& blk : st.blocks) {
        attention(blk, x.data(), attn.data(), T, C, st.heads);
        for (size_t i = 0; i < (size_t)T * C; i++)
            x[i] += attn[i];
        layernorm(x.data(), blk.norm2_w.data(), blk.norm2_b.data(), n2.data(), T, C);
        depthwise_conv1d(n2.data(), blk.dw_w.data(), blk.dw_b.data(), dw.data(), T, C, st.kernel);
        linear(dw.data(), blk.expand_w.data(), blk.expand_b.data(), ff.data(), T, C, FF);
        gelu_exact(ff.data(), (int64_t)T * FF);
        linear(ff.data(), blk.project_w.data(), blk.project_b.data(), proj.data(), T, FF, C);
        for (size_t i = 0; i < (size_t)T * C; i++)
            x[i] += proj[i];
    }
    layernorm(x.data(), st.norm_w.data(), st.norm_b.data(), x_out, T, C);
}

// ---------------------------------------------------------------------------
// Duration predictor (conv k=3 x2 + LayerNorm + GELU + linear -> 2)
// ---------------------------------------------------------------------------

static void predictor_forward(const tv_predictor& p, const float* x, float* out, int T) {
    const int C = p.channels;
    std::vector<float> a((size_t)T * p.hidden), b((size_t)T * p.hidden), c((size_t)T * p.hidden);
    conv1d_k3(x, p.conv1_w.data(), p.conv1_b.data(), a.data(), T, C, p.hidden);
    gelu_exact(a.data(), (int64_t)T * p.hidden);
    layernorm(a.data(), p.norm1_w.data(), p.norm1_b.data(), b.data(), T, p.hidden);
    conv1d_k3(b.data(), p.conv2_w.data(), p.conv2_b.data(), c.data(), T, p.hidden, p.hidden);
    gelu_exact(c.data(), (int64_t)T * p.hidden);
    layernorm(c.data(), p.norm2_w.data(), p.norm2_b.data(), a.data(), T, p.hidden);
    linear(a.data(), p.out_w.data(), p.out_b.data(), out, T, p.hidden, 2);
}

// ---------------------------------------------------------------------------
// FFT helpers (re-using core_fft's radix-2 transform)
// ---------------------------------------------------------------------------

static void rfft_real(const float* in, int N, std::vector<float>& out_re, std::vector<float>& out_im) {
    std::vector<float> re(in, in + N), im((size_t)N, 0.0f);
    core_fft::fft_radix2_inplace(re.data(), im.data(), N);
    int bins = N / 2 + 1;
    out_re.assign(re.begin(), re.begin() + bins);
    out_im.assign(im.begin(), im.begin() + bins);
}

// Inverse of rfft_real: bins (N/2+1) complex -> N real samples.
static void irfft_real(const float* re_in, const float* im_in, int N, float* out) {
    std::vector<float> re((size_t)N, 0.0f), im((size_t)N, 0.0f);
    int half = N / 2;
    for (int k = 0; k <= half; k++) {
        re[(size_t)k] = re_in[k];
        im[(size_t)k] = -im_in[k]; // conjugate for the inverse transform
    }
    for (int k = 1; k < half; k++) {
        re[(size_t)(N - k)] = re_in[k];
        im[(size_t)(N - k)] = im_in[k];
    }
    core_fft::fft_radix2_inplace(re.data(), im.data(), N);
    float inv = 1.0f / (float)N;
    for (int n = 0; n < N; n++)
        out[n] = re[(size_t)n] * inv;
}

// ---------------------------------------------------------------------------
// Source-filter vocoder
// ---------------------------------------------------------------------------

static float tv_causal_lifter(int c) {
    return c == 0 ? 2.0f : 1.0f / (1.0f + (float)c / 4.0f);
}
static float tv_anti_lifter(int a) {
    return 1.0f / (1.0f + (float)(1 + a) / 4.0f);
}
static float tv_noise_lifter(int c) {
    return c == 0 ? 2.0f : 1.0f / (1.0f + (float)c / 4.0f);
}

static constexpr double TV_PI = 3.14159265358979323846;

static std::vector<float> hann_window(int N) {
    std::vector<float> w((size_t)N);
    for (int n = 0; n < N; n++)
        w[(size_t)n] = 0.5f - 0.5f * std::cos((float)(2.0 * TV_PI * (double)n / (double)N));
    return w;
}

// cepstrum_response: buffer[0..causal) = causal, buffer[fft-anti..fft) = reversed anti;
// response = exp(clamp(rfft.real, -14, 6)) * (cos(imag) + i sin(imag)).
static void cepstrum_response(const float* causal, int n_causal, const float* anti, int n_anti, int fft,
                              std::vector<float>& out_re, std::vector<float>& out_im) {
    std::vector<float> buf((size_t)fft, 0.0f);
    for (int i = 0; i < n_causal; i++)
        buf[(size_t)i] = causal[i];
    for (int i = 0; i < n_anti; i++)
        buf[(size_t)(fft - n_anti + i)] = anti[n_anti - 1 - i];
    std::vector<float> re, im;
    rfft_real(buf.data(), fft, re, im);
    int bins = fft / 2 + 1;
    out_re.resize((size_t)bins);
    out_im.resize((size_t)bins);
    for (int k = 0; k < bins; k++) {
        float mag = std::exp(std::min(6.0f, std::max(-14.0f, re[(size_t)k])));
        out_re[(size_t)k] = mag * std::cos(im[(size_t)k]);
        out_im[(size_t)k] = mag * std::sin(im[(size_t)k]);
    }
}

// A buffer and the response frames it is filtered by (one complex response per frame).
struct tv_response {
    int fft = 0;
    int hop = 0;
    int bins = 0;
    int frames = 0;
    std::vector<float> re, im; // [frames, bins]
    std::vector<float> window;
    tv_response(int fft_, int hop_, int frames_, const std::vector<float>& win)
        : fft(fft_), hop(hop_), bins(fft_ / 2 + 1), frames(frames_), re((size_t)frames_ * (fft_ / 2 + 1)),
          im((size_t)frames_ * (fft_ / 2 + 1)), window(win) {}
    float* re_frame(int k) { return re.data() + (size_t)k * bins; }
    float* im_frame(int k) { return im.data() + (size_t)k * bins; }
};

// filtered(pad(source, (0, fft/2)), response, fft, hop, window)[:source_len]
static void shape_source(const std::vector<float>& source, const tv_response& resp, std::vector<float>& out) {
    const int fft = resp.fft, hop = resp.hop, bins = resp.bins, frames = resp.frames;
    const int src_len = (int)source.size();
    const int L = src_len + fft / 2; // padded source length (trailing half window of zeros)
    const int total = frames * hop + fft;
    std::vector<float> acc((size_t)total, 0.0f), env((size_t)total, 0.0f);
    std::vector<float> buf((size_t)fft), fre((size_t)bins), fim((size_t)bins), tmpre((size_t)bins), tmpim((size_t)bins),
        frame((size_t)fft);
    for (int k = 0; k < frames; k++) {
        // torch.stft(center=True, pad_mode="constant"): fft/2 zeros at the start.
        for (int m = 0; m < fft; m++) {
            int idx = k * hop + m - fft / 2;
            float v = (idx >= 0 && idx < L) ? (idx < src_len ? source[(size_t)idx] : 0.0f) : 0.0f;
            buf[(size_t)m] = v * resp.window[(size_t)m];
        }
        rfft_real(buf.data(), fft, fre, fim);
        const float* rr = resp.re.data() + (size_t)k * bins;
        const float* ri = resp.im.data() + (size_t)k * bins;
        for (int b = 0; b < bins; b++) {
            tmpre[(size_t)b] = fre[(size_t)b] * rr[b] - fim[(size_t)b] * ri[b];
            tmpim[(size_t)b] = fre[(size_t)b] * ri[b] + fim[(size_t)b] * rr[b];
        }
        irfft_real(tmpre.data(), tmpim.data(), fft, frame.data());
        for (int m = 0; m < fft; m++) {
            float w = resp.window[(size_t)m];
            acc[(size_t)(k * hop + m)] += frame[(size_t)m] * w;
            env[(size_t)(k * hop + m)] += w * w;
        }
    }
    out.resize((size_t)src_len);
    for (int n = 0; n < src_len; n++) {
        int p = n + fft / 2;
        float e = env[(size_t)p];
        out[(size_t)n] = e > 1e-8f ? acc[(size_t)p] / e : 0.0f;
    }
}

static void pulse_train(const float* f0, int T, int sr, int hop, float limit, std::vector<float>& out,
                        std::vector<float>& theta_out) {
    const int S = T * hop;
    out.resize((size_t)S);
    theta_out.resize((size_t)S);
    std::vector<double> knots((size_t)T + 1);
    for (int t = 0; t < T; t++)
        knots[(size_t)t] = std::log(std::max(1.0, (double)f0[t]));
    knots[(size_t)T] = knots[(size_t)T - 1];

    std::vector<double> freq((size_t)S), theta((size_t)S);
    double cum = 0.0;
    const double two_pi = 2.0 * TV_PI;
    for (int s = 0; s < S; s++) {
        double pos = (double)s / (double)hop;
        int low = (int)std::floor(pos);
        if (low > T - 1)
            low = T - 1;
        double w = pos - (double)low;
        double f = std::exp(knots[(size_t)low] * (1.0 - w) + knots[(size_t)low + 1] * w);
        freq[(size_t)s] = f;
        cum += f / (double)sr;
        // torch: theta = 2*pi*cumsum(f/sr) then remainder(theta, 2*pi) (floor modulo)
        double th = two_pi * cum;
        th = std::fmod(th, two_pi);
        if (th < 0)
            th += two_pi;
        theta[(size_t)s] = th;
    }
    for (int s = 0; s < S; s++) {
        double th = theta[(size_t)s];
        double harmonics = std::max(1.0, (double)limit * (double)sr / freq[(size_t)s]);
        double whole = std::floor(harmonics);
        double denom = 2.0 * std::sin(th / 2.0);
        double core;
        if (std::fabs(denom) < 1e-7)
            core = whole;
        else
            core = std::sin((whole + 0.5) * th) / denom - 0.5;
        double wave = core + (harmonics - whole) * std::cos((whole + 1.0) * th);
        wave *= std::sqrt(2.0 / harmonics);
        out[(size_t)s] = (float)wave;
        theta_out[(size_t)s] = (float)th;
    }
}

// sample_track(values[T], hop, width=97): nearest-frame value per sample then a
// moving average over `width` samples with replicated ends.
static void sample_track(const float* values, int T, int hop, int width, std::vector<float>& out) {
    const int S = T * hop;
    const int half = width / 2;
    std::vector<float> track((size_t)S);
    for (int s = 0; s < S; s++) {
        int idx = (s + hop / 2) / hop;
        if (idx > T - 1)
            idx = T - 1;
        track[(size_t)s] = values[idx];
    }
    out.resize((size_t)S);
    // sliding window sum over replicate-padded track
    double sum = 0;
    for (int k = -half; k <= half; k++) {
        int idx = std::min(std::max(k, 0), S - 1);
        sum += track[(size_t)idx];
    }
    for (int s = 0; s < S; s++) {
        out[(size_t)s] = (float)(sum / width);
        int out_idx = std::min(std::max(s - half, 0), S - 1);
        int in_idx = std::min(std::max(s + half + 1, 0), S - 1);
        sum -= track[(size_t)out_idx];
        sum += track[(size_t)in_idx];
    }
}

static void vocoder_forward(const tiny_voca_context& ctx, const std::vector<float>& acoustic, const float* f0,
                            const float* voicing, int T, const std::vector<float>* noise_in,
                            std::vector<float>& wave_out) {
    const tiny_voca_hparams& hp = ctx.hp;
    const int S = T * hp.hop;
    tv_bench_stage _b("vocoder");
    const int split = hp.cep_causal + hp.cep_anti;
    const int h_out = split + hp.hop / hp.synth_hop;        // 98
    const int n_out = hp.noise_cep + hp.hop / hp.noise_hop; // 36

    std::vector<float> h((size_t)T * h_out), n((size_t)T * n_out);
    linear(acoustic.data(), ctx.harmonic_w.data(), ctx.harmonic_b.data(), h.data(), T, hp.channels, h_out);
    linear(acoustic.data(), ctx.noise_w.data(), ctx.noise_b.data(), n.data(), T, hp.channels, n_out);

    // ---- harmonic response ----
    const int steps_h = hp.hop / hp.synth_hop;
    const int frames_h = steps_h * T + 3;
    tv_response resp_h(hp.synth_fft, hp.synth_hop, frames_h, hann_window(hp.synth_fft));
    std::vector<float> cep((size_t)split);
    for (int k = 0; k < frames_h; k++) {
        int sub = std::min(k, steps_h * T - 1);
        int here = sub / steps_h;
        int following = std::min((sub + 1) / steps_h, T - 1);
        for (int c = 0; c < hp.cep_causal; c++)
            cep[(size_t)c] =
                0.5f * (h[(size_t)here * h_out + c] + h[(size_t)following * h_out + c]) * tv_causal_lifter(c);
        for (int a = 0; a < hp.cep_anti; a++)
            cep[(size_t)(hp.cep_causal + a)] =
                0.5f *
                (h[(size_t)here * h_out + hp.cep_causal + a] + h[(size_t)following * h_out + hp.cep_causal + a]) *
                tv_anti_lifter(a);
        // gain per sub-frame: h[..., split:].flatten(1)[sub]
        cep[0] += h[(size_t)(sub / steps_h) * h_out + split + (sub % steps_h)];
        std::vector<float> re, im;
        cepstrum_response(cep.data(), hp.cep_causal, cep.data() + hp.cep_causal, hp.cep_anti, hp.synth_fft, re, im);
        std::memcpy(resp_h.re_frame(k), re.data(), sizeof(float) * (size_t)resp_h.bins);
        std::memcpy(resp_h.im_frame(k), im.data(), sizeof(float) * (size_t)resp_h.bins);
    }

    // ---- noise response ----
    const int steps_n = hp.hop / hp.noise_hop;
    const int frames_n = steps_n * T + 3;
    tv_response resp_n(hp.noise_fft, hp.noise_hop, frames_n, hann_window(hp.noise_fft));
    cep.assign((size_t)hp.noise_cep, 0.0f);
    for (int k = 0; k < frames_n; k++) {
        int sub = std::min(k, steps_n * T - 1);
        int here = sub / steps_n;
        for (int c = 0; c < hp.noise_cep; c++)
            cep[(size_t)c] = n[(size_t)here * n_out + c] * tv_noise_lifter(c);
        cep[0] += n[(size_t)(sub / steps_n) * n_out + hp.noise_cep + (sub % steps_n)];
        std::vector<float> re, im;
        cepstrum_response(cep.data(), hp.noise_cep, nullptr, 0, hp.noise_fft, re, im);
        std::memcpy(resp_n.re_frame(k), re.data(), sizeof(float) * (size_t)resp_n.bins);
        std::memcpy(resp_n.im_frame(k), im.data(), sizeof(float) * (size_t)resp_n.bins);
    }

    // ---- sources ----
    std::vector<float> pulses, theta;
    pulse_train(f0, T, hp.sample_rate, hp.hop, hp.harmonic_limit, pulses, theta);
    tv_dump_f32("raw_pulses.f32", pulses.data(), pulses.size());
    tv_dump_f32("theta.f32", theta.data(), theta.size());
    std::vector<float> voiced_track;
    if (hp.voicing_gate || hp.pulsed_noise) {
        sample_track(voicing, T, hp.hop, 97, voiced_track);
        tv_dump_f32("voiced_track.f32", voiced_track.data(), voiced_track.size());
        if (hp.voicing_gate) {
            for (int s = 0; s < S; s++)
                pulses[(size_t)s] *= 0.1f + 0.9f * voiced_track[(size_t)s];
        }
    }
    std::vector<float> noise;
    if (noise_in && (int)noise_in->size() >= S) {
        noise.assign(noise_in->begin(), noise_in->begin() + S);
    } else {
        noise.resize((size_t)S);
        std::mt19937 rng(ctx.params.seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (int s = 0; s < S; s++)
            noise[(size_t)s] = dist(rng);
        tv_dump_f32("noise.f32", noise.data(), (size_t)S);
    }

    std::vector<float> harm_wave, noise_wave;
    {
        tv_bench_stage _s("vocoder.harmonic");
        shape_source(pulses, resp_h, harm_wave);
    }
    {
        tv_bench_stage _s("vocoder.noise");
        shape_source(noise, resp_n, noise_wave);
    }
    wave_out.resize((size_t)S);
    for (int s = 0; s < S; s++)
        wave_out[(size_t)s] = harm_wave[(size_t)s] + noise_wave[(size_t)s];
    tv_dump_f32("harm.f32", harm_wave.data(), (size_t)S);
    tv_dump_f32("noise_wave.f32", noise_wave.data(), (size_t)S);
    tv_dump_f32("pulses.f32", pulses.data(), (size_t)S);
    tv_dump_f32("f0.f32", f0, (size_t)T);
    tv_dump_f32("wave.f32", wave_out.data(), (size_t)S);
}

// ---------------------------------------------------------------------------
// Model forward: tokens+stress+voice -> waveform
// ---------------------------------------------------------------------------

static bool tv_synthesize_tokens(const tiny_voca_context& ctx, const int32_t* ids, const int32_t* stress, int N,
                                 std::vector<float>& wave, std::vector<int>& durations_out) {
    const tiny_voca_hparams& hp = ctx.hp;
    const int C = hp.channels;
    if (N < 1 || N > hp.max_tokens) {
        std::fprintf(stderr, "tiny_voca: token count %d outside 1..%d\n", N, hp.max_tokens);
        return false;
    }
    const int speaker = ctx.cur_speaker;
    // ---- encoder input: tok + stress + voice ----
    std::vector<float> x((size_t)N * C);
    for (int t = 0; t < N; t++) {
        int id = ids[t];
        int st = stress[t];
        if (id < 0 || id >= hp.n_vocab) {
            std::fprintf(stderr, "tiny_voca: token id %d out of range\n", id);
            return false;
        }
        if (st < 0 || st > 2)
            st = 0;
        const float* tok = ctx.tok_emb.data() + (size_t)id * C;
        const float* ste = ctx.stress_emb.data() + (size_t)st * C;
        const float* voi = ctx.voice_emb.data() + (size_t)speaker * C;
        for (int c = 0; c < C; c++)
            x[(size_t)t * C + c] = tok[c] + ste[c] + voi[c];
    }
    // ---- encoder stack ----
    std::vector<float> hidden((size_t)N * C);
    {
        tv_bench_stage _b("encoder");
        tv_stack_forward(ctx.encoder, x.data(), hidden.data(), N);
    }
    tv_dump_f32("hidden.f32", hidden.data(), hidden.size());

    // ---- durations ----
    std::vector<float> dur_out((size_t)N * 2);
    {
        tv_bench_stage _b("duration");
        predictor_forward(ctx.duration, hidden.data(), dur_out.data(), N);
    }
    const float max_log = std::log(401.0f);
    const float speed = ctx.params.speed;
    std::vector<int> durations((size_t)N, 0);
    int T = 0;
    for (int t = 0; t < N; t++) {
        bool is_phone = ctx.is_phone_token[(size_t)ids[t]] != 0;
        float log_frames = dur_out[(size_t)t * 2] + (is_phone ? hp.duration_phone_offset : hp.duration_pause_offset);
        log_frames = std::min(max_log, std::max(0.0f, log_frames));
        long frames = (long)std::nearbyint((std::exp(log_frames) - 1.0f) / speed);
        if (frames < 1)
            frames = 1;
        bool present = is_phone || dur_out[(size_t)t * 2 + 1] > 0.0f;
        durations[(size_t)t] = present ? (int)frames : 0;
        T += durations[(size_t)t];
    }
    if (T < 1) {
        std::fprintf(stderr, "tiny_voca: utterance has no frames\n");
        return false;
    }
    if (T > hp.max_frames) {
        std::fprintf(stderr, "tiny_voca: utterance needs %d frames > max_frames %d\n", T, hp.max_frames);
        return false;
    }
    durations_out = durations;
    if (!tv_dump_dir().empty()) {
        std::vector<float> dur_f((size_t)N);
        for (int t = 0; t < N; t++)
            dur_f[(size_t)t] = (float)durations[(size_t)t];
        tv_dump_f32("durations.f32", dur_f.data(), dur_f.size());
    }

    // ---- expand tokens by duration ----
    tv_bench_stage _b_expand("expand+prosody");
    std::vector<float> frames((size_t)T * C);
    std::vector<int> owner((size_t)T);
    {
        std::vector<int> ends((size_t)N);
        int acc = 0;
        for (int t = 0; t < N; t++) {
            acc += durations[(size_t)t];
            ends[(size_t)t] = acc;
        }
        int idx = 0;
        for (int f = 0; f < T; f++) {
            while (idx < N - 1 && ends[(size_t)idx] <= f)
                idx++;
            owner[(size_t)f] = idx;
            int owned = std::max(durations[(size_t)idx], 1);
            int start = ends[(size_t)idx] - durations[(size_t)idx];
            float relative = ((float)(f - start) + 0.5f) / (float)owned;
            float feat[3] = {relative, 1.0f - relative, std::log1p((float)owned) / 4.0f};
            const float* hid = hidden.data() + (size_t)idx * C;
            const float* fv = ctx.frame_voice_emb.data() + (size_t)speaker * C;
            for (int c = 0; c < C; c++) {
                float pos = ctx.frame_pos_b[(size_t)c] + ctx.frame_pos_w[(size_t)c * 3] * feat[0] +
                            ctx.frame_pos_w[(size_t)c * 3 + 1] * feat[1] + ctx.frame_pos_w[(size_t)c * 3 + 2] * feat[2];
                frames[(size_t)f * C + c] = hid[c] + pos + fv[c];
            }
        }
    }

    // ---- prosody ----
    std::vector<float> prosody_hidden((size_t)T * C), prosody((size_t)T * 3);
    tv_stack_forward(ctx.prosody_stack, frames.data(), prosody_hidden.data(), T);
    linear(prosody_hidden.data(), ctx.prosody_head_w.data(), ctx.prosody_head_b.data(), prosody.data(), T, C, 3);
    // voiced vowels: a vowel is voiced by definition
    std::vector<uint8_t> vowel((size_t)T, 0);
    for (int f = 0; f < T; f++) {
        int tok = ids[owner[(size_t)f]];
        vowel[(size_t)f] = ctx.is_vowel_token[(size_t)tok];
        if (vowel[(size_t)f] && prosody[(size_t)f * 3 + 1] < 2.0f)
            prosody[(size_t)f * 3 + 1] = 2.0f;
    }
    tv_dump_f32("prosody.f32", prosody.data(), prosody.size());

    // voicing gate (sigmoid of the clamped voicing logit; vowels gated to 1)
    std::vector<float> voicing((size_t)T);
    for (int f = 0; f < T; f++)
        voicing[(size_t)f] = vowel[(size_t)f] ? 1.0f : sigmoidf_(prosody[(size_t)f * 3 + 1]);

    tv_dump_f32("voicing.f32", voicing.data(), voicing.size());
    // widen_pitch (pitch_range; 1.0 leaves the prediction untouched)
    const float pitch_range = ctx.params.pitch_range;
    std::vector<float> pitch((size_t)T);
    for (int f = 0; f < T; f++)
        pitch[(size_t)f] = prosody[(size_t)f * 3];
    if (pitch_range != 1.0f) {
        double sum = 0;
        int count = 0;
        for (int f = 0; f < T; f++) {
            if (prosody[(size_t)f * 3 + 1] > 0.0f) {
                sum += prosody[(size_t)f * 3];
                count++;
            }
        }
        float mean = count ? (float)(sum / count) : 0.0f;
        for (int f = 0; f < T; f++)
            pitch[(size_t)f] = mean + (pitch[(size_t)f] - mean) * pitch_range;
    }

    // ---- acoustic stack ----
    std::vector<float> cond((size_t)T * C), acoustic((size_t)T * C);
    for (int f = 0; f < T; f++) {
        float c0 = std::min(1.5f, std::max(-2.0f, pitch[(size_t)f]));
        float c1 = prosody[(size_t)f * 3 + 1] > 0.0f ? 1.0f : 0.0f;
        float c2 = std::min(3.0f, std::max(-4.5f, prosody[(size_t)f * 3 + 2]));
        for (int c = 0; c < C; c++) {
            cond[(size_t)f * C + c] = prosody_hidden[(size_t)f * C + c] + ctx.prosody_proj_b[(size_t)c] +
                                      ctx.prosody_proj_w[(size_t)c * 3] * c0 +
                                      ctx.prosody_proj_w[(size_t)c * 3 + 1] * c1 +
                                      ctx.prosody_proj_w[(size_t)c * 3 + 2] * c2;
        }
    }
    tv_stack_forward(ctx.acoustic_stack, cond.data(), acoustic.data(), T);
    tv_dump_f32("acoustic.f32", acoustic.data(), acoustic.size());

    // ---- pitch to Hz ----
    std::vector<float> f0((size_t)T);
    for (int f = 0; f < T; f++) {
        float hz = hp.pitch_reference_hz * std::exp(pitch[(size_t)f] + ctx.params.pitch_shift);
        f0[(size_t)f] = std::min(hp.f0_max, std::max(hp.f0_min, hz));
    }

    // ---- vocoder ----
    const std::vector<float>* noise_in = nullptr;
    std::vector<float> noise_file;
    const char* noise_path = crispasr_env::get("CRISPASR_TINY_VOCA_NOISE_FILE");
    if (noise_path && *noise_path) {
        FILE* f = std::fopen(noise_path, "rb");
        if (f) {
            noise_file.resize((size_t)T * hp.hop);
            size_t got = std::fread(noise_file.data(), sizeof(float), noise_file.size(), f);
            std::fclose(f);
            if ((int)got == T * hp.hop)
                noise_in = &noise_file;
            else
                std::fprintf(stderr, "tiny_voca: noise file has %zu samples, expected %d\n", got, T * hp.hop);
        }
    }
    vocoder_forward(ctx, acoustic, f0.data(), voicing.data(), T, noise_in, wave);
    return true;
}

// ---------------------------------------------------------------------------
// Public C API
// ---------------------------------------------------------------------------

static std::string tv_build_phonemes(tiny_voca_context& ctx, const std::string& text, tiny_voca_text::Phonemized& ph,
                                     std::string& err) {
    if (!tiny_voca_text::phonemize(ctx.lexicon, text, ph, err))
        return "error";
    return "";
}

struct tiny_voca_params tiny_voca_default_params(void) {
    tiny_voca_params p;
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = false;
    p.speed = 1.0f;
    p.pitch_shift = 0.0f;
    p.pitch_range = 1.0f;
    p.seed = 0;
    p.speaker_id = 0;
    p.max_tokens = 0;
    return p;
}

tiny_voca_context* tiny_voca_init_from_file(const char* path_model, tiny_voca_params params) {
    if (!path_model || !*path_model)
        return nullptr;
    gguf_context* meta = core_gguf::open_metadata(path_model);
    if (!meta)
        return nullptr;
    auto* ctx = new tiny_voca_context();
    ctx->params = params;
    tiny_voca_hparams& hp = ctx->hp;
    hp.sample_rate = (int)core_gguf::kv_u32(meta, "tiny_voca.sample_rate", 24000);
    hp.hop = (int)core_gguf::kv_u32(meta, "tiny_voca.hop", 256);
    hp.channels = (int)core_gguf::kv_u32(meta, "tiny_voca.channels", 192);
    hp.heads = (int)core_gguf::kv_u32(meta, "tiny_voca.heads", 4);
    hp.feedforward = (int)core_gguf::kv_u32(meta, "tiny_voca.feedforward", 640);
    hp.kernel = (int)core_gguf::kv_u32(meta, "tiny_voca.kernel", 7);
    hp.encoder_layers = (int)core_gguf::kv_u32(meta, "tiny_voca.encoder_layers", 4);
    hp.prosody_layers = (int)core_gguf::kv_u32(meta, "tiny_voca.prosody_layers", 2);
    hp.acoustic_layers = (int)core_gguf::kv_u32(meta, "tiny_voca.acoustic_layers", 5);
    hp.predictor_channels = (int)core_gguf::kv_u32(meta, "tiny_voca.predictor_channels", 128);
    hp.synth_fft = (int)core_gguf::kv_u32(meta, "tiny_voca.synth_fft", 512);
    hp.synth_hop = (int)core_gguf::kv_u32(meta, "tiny_voca.synth_hop", 128);
    hp.noise_fft = (int)core_gguf::kv_u32(meta, "tiny_voca.noise_fft", 256);
    hp.noise_hop = (int)core_gguf::kv_u32(meta, "tiny_voca.noise_hop", 64);
    hp.cep_causal = (int)core_gguf::kv_u32(meta, "tiny_voca.cep_causal", 80);
    hp.cep_anti = (int)core_gguf::kv_u32(meta, "tiny_voca.cep_anti", 16);
    hp.noise_cep = (int)core_gguf::kv_u32(meta, "tiny_voca.noise_cep", 32);
    hp.harmonic_limit = core_gguf::kv_f32(meta, "tiny_voca.harmonic_limit", 0.47f);
    hp.max_tokens = (int)core_gguf::kv_u32(meta, "tiny_voca.max_tokens", 512);
    hp.max_frames = (int)core_gguf::kv_u32(meta, "tiny_voca.max_frames", 3000);
    hp.f0_min = core_gguf::kv_f32(meta, "tiny_voca.f0_min", 50.0f);
    hp.f0_max = core_gguf::kv_f32(meta, "tiny_voca.f0_max", 600.0f);
    hp.pitch_reference_hz = core_gguf::kv_f32(meta, "tiny_voca.pitch_reference_hz", 200.0f);
    hp.voicing_gate = core_gguf::kv_bool(meta, "tiny_voca.voicing_gate", true);
    hp.pulsed_noise = core_gguf::kv_bool(meta, "tiny_voca.pulsed_noise", false);
    hp.duration_phone_offset = core_gguf::kv_f32(meta, "tiny_voca.duration_phone_offset", 0.008f);
    hp.duration_pause_offset = core_gguf::kv_f32(meta, "tiny_voca.duration_pause_offset", 0.0f);
    ctx->symbols = core_gguf::kv_str_array(meta, "tiny_voca.symbols");
    if (ctx->symbols.empty())
        ctx->symbols = core_gguf::kv_str_array(meta, "tokenizer.ggml.tokens");
    ctx->voices = core_gguf::kv_str_array(meta, "tiny_voca.voices");
    std::string en_blob = core_gguf::kv_str(meta, "tiny_voca.en_lexicon", "");
    std::string ar_blob = core_gguf::kv_str(meta, "tiny_voca.ar_glossary", "");
    core_gguf::free_metadata(meta);

    if ((int)ctx->symbols.size() != hp.n_vocab) {
        std::fprintf(stderr, "tiny_voca: expected %d symbols, GGUF has %zu\n", hp.n_vocab, ctx->symbols.size());
        delete ctx;
        return nullptr;
    }
    hp.n_voices = (int)ctx->voices.size();
    if (hp.n_voices < 1) {
        std::fprintf(stderr, "tiny_voca: GGUF has no voices\n");
        delete ctx;
        return nullptr;
    }
    ctx->lexicon.symbols = ctx->symbols;
    ctx->lexicon.finalize();
    size_t n_en = tiny_voca_text::parse_english_lexicon(en_blob, ctx->lexicon);
    size_t n_ar = tiny_voca_text::parse_arabic_glossary(ar_blob, ctx->lexicon);
    if (params.verbosity >= 2)
        std::fprintf(stderr, "tiny_voca: lexicon en=%zu ar=%zu voices=%d\n", n_en, n_ar, hp.n_voices);

    // token classes for duration and voicing
    ctx->is_phone_token.assign((size_t)hp.n_vocab, 0);
    ctx->is_vowel_token.assign((size_t)hp.n_vocab, 0);
    for (int i = 0; i < hp.n_vocab; i++) {
        ctx->is_phone_token[(size_t)i] = ctx->lexicon.phone(ctx->symbols[(size_t)i]) ? 1 : 0;
        int sid = ctx->lexicon.id(ctx->symbols[(size_t)i]);
        if (sid >= 0)
            ctx->is_vowel_token[(size_t)i] = ctx->lexicon.is_vowel[(size_t)sid];
    }

    ggml_backend_t backend = core_cpu_backend::init();
    if (!backend) {
        std::fprintf(stderr, "tiny_voca: no CPU backend\n");
        delete ctx;
        return nullptr;
    }
    core_cpu_backend::set_n_threads(backend, std::max(1, params.n_threads));
    core_gguf::WeightLoad wl;
    if (!core_gguf::load_weights(path_model, backend, "tiny_voca", wl)) {
        ggml_backend_free(backend);
        delete ctx;
        return nullptr;
    }
    const core_gguf::tensor_map& tm = wl.tensors;
    bool ok = read_tensor(tm, "tokens.weight", ctx->tok_emb) && read_tensor(tm, "stress.weight", ctx->stress_emb) &&
              read_tensor(tm, "voices.weight", ctx->voice_emb) &&
              read_tensor(tm, "frame_voices.weight", ctx->frame_voice_emb) &&
              read_tensor(tm, "frame_position.weight", ctx->frame_pos_w) &&
              read_tensor(tm, "frame_position.bias", ctx->frame_pos_b) &&
              read_tensor(tm, "prosody_head.weight", ctx->prosody_head_w) &&
              read_tensor(tm, "prosody_head.bias", ctx->prosody_head_b) &&
              read_tensor(tm, "prosody_projection.weight", ctx->prosody_proj_w) &&
              read_tensor(tm, "prosody_projection.bias", ctx->prosody_proj_b) &&
              read_tensor(tm, "vocoder.harmonic.weight", ctx->harmonic_w) &&
              read_tensor(tm, "vocoder.harmonic.bias", ctx->harmonic_b) &&
              read_tensor(tm, "vocoder.noise.weight", ctx->noise_w) &&
              read_tensor(tm, "vocoder.noise.bias", ctx->noise_b);
    ok = ok &&
         load_stack(tm, ctx->encoder, "encoder", hp.encoder_layers, hp.channels, hp.heads, hp.feedforward, hp.kernel);
    ok = ok && load_stack(tm, ctx->prosody_stack, "prosody_stack", hp.prosody_layers, hp.channels, hp.heads,
                          hp.feedforward, hp.kernel);
    ok = ok && load_stack(tm, ctx->acoustic_stack, "acoustic_stack", hp.acoustic_layers, hp.channels, hp.heads,
                          hp.feedforward, hp.kernel);
    if (ok) {
        tv_predictor& d = ctx->duration;
        d.channels = hp.channels;
        d.hidden = hp.predictor_channels;
        ok = read_tensor(tm, "duration.conv1.weight", d.conv1_w) && read_tensor(tm, "duration.conv1.bias", d.conv1_b) &&
             read_tensor(tm, "duration.norm1.weight", d.norm1_w) && read_tensor(tm, "duration.norm1.bias", d.norm1_b) &&
             read_tensor(tm, "duration.conv2.weight", d.conv2_w) && read_tensor(tm, "duration.conv2.bias", d.conv2_b) &&
             read_tensor(tm, "duration.norm2.weight", d.norm2_w) && read_tensor(tm, "duration.norm2.bias", d.norm2_b) &&
             read_tensor(tm, "duration.out.weight", d.out_w) && read_tensor(tm, "duration.out.bias", d.out_b);
    }
    core_gguf::free_weights(wl);
    ggml_backend_free(backend);
    if (!ok) {
        std::fprintf(stderr, "tiny_voca: failed to load weights from %s\n", path_model);
        delete ctx;
        return nullptr;
    }
    if (ctx->duration.conv1_w.size() != (size_t)hp.predictor_channels * hp.channels * 3) {
        std::fprintf(stderr, "tiny_voca: duration conv1 has unexpected shape\n");
        delete ctx;
        return nullptr;
    }
    ctx->cur_speaker = std::min(std::max(0, params.speaker_id), hp.n_voices - 1);
    if (params.max_tokens > 0)
        ctx->params.max_tokens = std::min(params.max_tokens, hp.max_tokens);
    return ctx;
}

void tiny_voca_free(tiny_voca_context* ctx) {
    delete ctx;
}

int tiny_voca_sample_rate(const tiny_voca_context* ctx) {
    return ctx ? ctx->hp.sample_rate : 24000;
}
int tiny_voca_n_vocab(const tiny_voca_context* ctx) {
    return ctx ? ctx->hp.n_vocab : 0;
}
int tiny_voca_n_speakers(const tiny_voca_context* ctx) {
    return ctx ? ctx->hp.n_voices : 0;
}

const char* tiny_voca_speaker_name(const tiny_voca_context* ctx, int speaker_id) {
    if (!ctx || speaker_id < 0 || speaker_id >= (int)ctx->voices.size())
        return nullptr;
    return ctx->voices[(size_t)speaker_id].c_str();
}

int tiny_voca_set_speaker_id(tiny_voca_context* ctx, int speaker_id) {
    if (!ctx || speaker_id < 0 || speaker_id >= ctx->hp.n_voices)
        return -1;
    ctx->cur_speaker = speaker_id;
    return 0;
}

int tiny_voca_set_speaker_by_name(tiny_voca_context* ctx, const char* name) {
    if (!ctx || !name)
        return -1;
    for (int i = 0; i < (int)ctx->voices.size(); i++) {
        if (ctx->voices[(size_t)i] == name) {
            ctx->cur_speaker = i;
            return 0;
        }
    }
    return -2;
}

void tiny_voca_set_speed(tiny_voca_context* ctx, float speed) {
    if (ctx && std::isfinite(speed))
        ctx->params.speed = std::min(4.0f, std::max(0.25f, speed));
}
void tiny_voca_set_pitch_shift(tiny_voca_context* ctx, float pitch_shift) {
    if (ctx && std::isfinite(pitch_shift))
        ctx->params.pitch_shift = pitch_shift;
}
void tiny_voca_set_pitch_range(tiny_voca_context* ctx, float pitch_range) {
    if (ctx && std::isfinite(pitch_range))
        ctx->params.pitch_range = std::min(3.0f, std::max(0.0f, pitch_range));
}
void tiny_voca_set_seed(tiny_voca_context* ctx, uint32_t seed) {
    if (ctx)
        ctx->params.seed = seed;
}
void tiny_voca_set_max_tokens(tiny_voca_context* ctx, int max_tokens) {
    if (!ctx)
        return;
    ctx->params.max_tokens = max_tokens > 0 ? std::min(max_tokens, ctx->hp.max_tokens) : 0;
}

int tiny_voca_synthesize_ids(tiny_voca_context* ctx, const int32_t* ids, const int32_t* stress, int n_tokens,
                             float** pcm_out, int* sample_rate_out) {
    if (!ctx || !ids || !stress || n_tokens < 1 || !pcm_out)
        return -1;
    std::vector<float> wave;
    std::vector<int> durations;
    if (!tv_synthesize_tokens(*ctx, ids, stress, n_tokens, wave, durations))
        return -1;
    float* pcm = (float*)std::malloc(sizeof(float) * wave.size());
    if (!pcm)
        return -1;
    std::memcpy(pcm, wave.data(), sizeof(float) * wave.size());
    *pcm_out = pcm;
    if (sample_rate_out)
        *sample_rate_out = ctx->hp.sample_rate;
    return (int)wave.size();
}

int tiny_voca_phonemize(tiny_voca_context* ctx, const char* text, int32_t* ids, int32_t* stress, const char** symbols,
                        int capacity, int* n_out) {
    if (!ctx || !text)
        return -1;
    tiny_voca_text::Phonemized ph;
    std::string err;
    if (!tiny_voca_text::phonemize(ctx->lexicon, text, ph, err))
        return -1;
    if (n_out)
        *n_out = (int)ph.ids.size();
    for (int i = 0; i < (int)ph.ids.size() && i < capacity; i++) {
        if (ids)
            ids[i] = ph.ids[(size_t)i];
        if (stress)
            stress[i] = ph.stress[(size_t)i];
        if (symbols) {
            // caller-owned UTF-8 strings; stored per call in a static thread-local pool
            static thread_local core_tls::object<std::vector<std::string>> pool;
            std::vector<std::string>& payload = *pool;
            if (payload.size() < ph.symbols.size())
                payload.resize(ph.symbols.size());
            payload[(size_t)i] = ph.symbols[(size_t)i];
            symbols[i] = payload[(size_t)i].c_str();
        }
    }
    return (int)ph.ids.size();
}

// Split a long sentence the way upstream infer.shorter() does, and split the
// whole text into sentences like infer.sentences() (approximate: split on
// [.!?؟…] followed by whitespace, keeping common titles and initials intact).
static std::vector<std::string> tv_sentences(const std::string& text) {
    std::vector<std::string> out;
    std::string cur;
    auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    auto has_alnum = [](const std::string& s) {
        for (unsigned char c : s)
            if (std::isalnum(c) || c >= 0x80) // Arabic letters are multi-byte UTF-8
                return true;
        return false;
    };
    const char* marks[] = {".", "!", "?", "؟", "…"};
    for (size_t i = 0; i < text.size();) {
        // copy one codepoint
        unsigned char c = (unsigned char)text[i];
        size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        if (i + n > text.size())
            n = text.size() - i;
        std::string cp = text.substr(i, n);
        cur += cp;
        i += n;
        bool is_end = false;
        for (const char* m : marks)
            if (cp == m)
                is_end = true;
        if (is_end) {
            size_t j = i;
            while (j < text.size() && is_ws(text[j]))
                j++;
            if (j > i && j < text.size()) {
                // close the sentence unless it ends with a known title/initial
                bool title = false;
                static const char* titles[] = {"mr.", "mrs.", "ms.",  "dr.", "prof.", "sr.",  "jr.",
                                               "st.", "vs.",  "etc.", "no.", "inc.",  "ltd.", "co."};
                std::string lowered;
                for (unsigned char ch : cur)
                    lowered.push_back((char)std::tolower(ch));
                std::string tail = lowered.size() > 8 ? lowered.substr(lowered.size() - 8) : lowered;
                for (const char* t : titles) {
                    size_t tl = std::strlen(t);
                    if (tail.size() >= tl && tail.compare(tail.size() - tl, tl, t) == 0)
                        title = true;
                }
                if (!title && has_alnum(cur)) {
                    out.push_back(cur);
                    cur.clear();
                    i = j;
                }
            }
        }
    }
    if (has_alnum(cur))
        out.push_back(cur);
    return out;
}

// finished(): add a full stop when the text ends without a mark.
static std::string tv_finished(const std::string& text) {
    size_t end = text.size();
    while (end > 0 && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\n' || text[end - 1] == '\r'))
        end--;
    if (end == 0)
        return text;
    std::string body = text.substr(0, end);
    // last whitespace-separated token
    size_t sp = body.find_last_of(" \t\n\r");
    std::string last = sp == std::string::npos ? body : body.substr(sp + 1);
    bool alnum = false;
    for (unsigned char c : last)
        if (std::isalnum(c) || c >= 0x80)
            alnum = true;
    if (alnum) {
        // strip closing quotes/brackets
        while (!last.empty() && (last.back() == '"' || last.back() == '\'' || last.back() == ')' || last.back() == ']'))
            last.pop_back();
        if (last.size() >= 2 && last.compare(last.size() - 2, 2, "\xC2\xBB") == 0)
            last.resize(last.size() - 2);
        if (!last.empty()) {
            char c = last.back();
            if (c == '.' || c == '!' || c == '?' || c == ',' || c == ';' || c == ':')
                return text;
            if (last.size() >= 3 && last.compare(last.size() - 3, 3, "…") == 0)
                return text;
        }
    } else {
        for (unsigned char c : last)
            if (c == '.' || c == '!' || c == '?' || c == ',' || c == ';' || c == ':')
                return text;
    }
    return body + ".";
}

int tiny_voca_synthesize(tiny_voca_context* ctx, const char* text, float** pcm_out, int* sample_rate_out) {
    if (!ctx || !text || !pcm_out)
        return -1;
    *pcm_out = nullptr;
    std::string whole = tv_finished(text);
    std::vector<std::string> sents = tv_sentences(whole);
    if (sents.empty())
        return -1;
    const int max_tok = ctx->hp.max_tokens - 12;
    std::vector<float> all;
    bool any = false;

    std::function<bool(const std::string&, int)> read_piece = [&](const std::string& piece, int depth) -> bool {
        tiny_voca_text::Phonemized ph;
        std::string err;
        if (!tiny_voca_text::phonemize(ctx->lexicon, piece, ph, err))
            return false;
        bool fits = (int)ph.ids.size() <= max_tok;
        std::vector<float> wave;
        std::vector<int> durations;
        if (fits) {
            if (tv_synthesize_tokens(*ctx, ph.ids.data(), ph.stress.data(), (int)ph.ids.size(), wave, durations)) {
                all.insert(all.end(), wave.begin(), wave.end());
                any = true;
                return true;
            }
        }
        if (depth > 3)
            return false;
        // shorter(): cut after commas, else in two between words
        std::string pieces_text = piece;
        std::vector<std::string> pieces;
        {
            size_t start = 0;
            for (size_t i = 0; i < piece.size(); i++) {
                if (piece[i] == ',' || piece[i] == ';' || piece[i] == ':') {
                    size_t j = i + 1;
                    while (j < piece.size() && piece[j] == ' ')
                        j++;
                    if (j > i + 1 && j < piece.size()) {
                        pieces.push_back(piece.substr(start, j - start));
                        start = j;
                        i = j - 1;
                    }
                }
            }
            if (start > 0)
                pieces.push_back(piece.substr(start));
        }
        if (pieces.size() <= 1) {
            std::vector<std::string> words;
            size_t pos = 0;
            while (pos < piece.size()) {
                size_t nxt = piece.find(' ', pos);
                if (nxt == std::string::npos)
                    nxt = piece.size();
                if (nxt > pos)
                    words.push_back(piece.substr(pos, nxt - pos));
                pos = nxt + 1;
            }
            if (words.size() < 2)
                return false;
            size_t half = (words.size() + 1) / 2;
            std::string a, b;
            for (size_t i = 0; i < words.size(); i++) {
                std::string& dst = i < half ? a : b;
                if (!dst.empty())
                    dst += " ";
                dst += words[i];
            }
            pieces = {a, b};
        }
        bool ok = false;
        for (const std::string& p : pieces)
            ok = read_piece(p, depth + 1) || ok;
        return ok;
    };

    for (const std::string& s : sents)
        read_piece(s, 0);
    if (!any || all.empty())
        return -1;

    // limit_peak: scale the whole clip down when its peak is above 0.99
    float peak = 0.0f;
    for (float v : all)
        peak = std::max(peak, std::fabs(v));
    if (peak > 0.99f) {
        float scale = 0.99f / peak;
        for (float& v : all)
            v *= scale;
    }
    float* pcm = (float*)std::malloc(sizeof(float) * all.size());
    if (!pcm)
        return -1;
    std::memcpy(pcm, all.data(), sizeof(float) * all.size());
    *pcm_out = pcm;
    if (sample_rate_out)
        *sample_rate_out = ctx->hp.sample_rate;
    return (int)all.size();
}
