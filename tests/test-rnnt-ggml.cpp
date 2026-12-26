// The transducer decoder's ggml graphs (core/rnnt_ggml.h) against the formulas they stand for: two LSTM layers and
// the joint network, with F16 weights as in the model files.

#include "core/ggml_cpu_backend.h"
#include "core/rnnt_ggml.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <random>
#include <vector>

namespace {

using vec = std::vector<float>;

struct Matrix {
    ggml_tensor* t = nullptr;
    vec v; // what the F16 tensor holds, rows of `cols`
    int rows = 0, cols = 0;
    vec times(const vec& x) const {
        vec y((size_t)rows);
        for (int r = 0; r < rows; r++) {
            double s = 0;
            for (int c = 0; c < cols; c++)
                s += (double)v[(size_t)r * cols + c] * x[(size_t)c];
            y[(size_t)r] = (float)s;
        }
        return y;
    }
};

struct Net {
    static constexpr int H = 40, Jh = 48, D = 56, V = 101, vocab = 9;
    ggml_backend_t backend = core_cpu_backend::init();
    ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 32, nullptr, true});
    ggml_backend_buffer_t buf = nullptr;
    std::mt19937 rng{7};
    Matrix embed, ih[2], hh[2], pred, out, enc;
    Matrix b_ih[2], b_hh[2], b_pred, b_out, b_enc;

    vec noise(size_t n, float scale) {
        std::normal_distribution<float> d(0.0f, scale);
        vec v(n);
        for (float& x : v)
            x = d(rng);
        return v;
    }
    void make(Matrix& m, int cols, int rows) {
        m.cols = cols;
        m.rows = rows;
        m.t = rows > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cols, rows)
                       : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cols);
    }
    void fill(Matrix& m) {
        const size_t n = (size_t)m.cols * m.rows;
        m.v = noise(n, 0.2f);
        if (m.t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(n);
            ggml_fp32_to_fp16_row(m.v.data(), h.data(), (int64_t)n);
            ggml_fp16_to_fp32_row(h.data(), m.v.data(), (int64_t)n);
            ggml_backend_tensor_set(m.t, h.data(), 0, n * sizeof(ggml_fp16_t));
        } else {
            ggml_backend_tensor_set(m.t, m.v.data(), 0, n * sizeof(float));
        }
    }
    Net() {
        make(embed, H, vocab);
        for (int l = 0; l < 2; l++) {
            make(ih[l], H, 4 * H);
            make(hh[l], H, 4 * H);
            make(b_ih[l], 4 * H, 1);
            make(b_hh[l], 4 * H, 1);
        }
        make(pred, H, Jh);
        make(out, Jh, V);
        make(enc, D, Jh);
        make(b_pred, Jh, 1);
        make(b_out, V, 1);
        make(b_enc, Jh, 1);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        for (Matrix* m : {&embed, &ih[0], &ih[1], &hh[0], &hh[1], &pred, &out, &enc, &b_ih[0], &b_ih[1], &b_hh[0],
                          &b_hh[1], &b_pred, &b_out, &b_enc})
            fill(*m);
    }
    ~Net() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
    bool init(core_rnnt_ggml::Decoder& d, bool two_layers) {
        return core_rnnt_ggml::decoder_init(d, backend, embed.t, ih[0].t, b_ih[0].t, hh[0].t, b_hh[0].t,
                                            two_layers ? ih[1].t : nullptr, two_layers ? b_ih[1].t : nullptr,
                                            two_layers ? hh[1].t : nullptr, two_layers ? b_hh[1].t : nullptr, pred.t,
                                            b_pred.t, out.t, b_out.t, H, Jh);
    }
    void lstm(int l, const vec& x, vec& h, vec& c) const {
        const vec a = ih[l].times(x), b = hh[l].times(h);
        auto gate = [&](int g, int j) {
            const size_t i = (size_t)g * H + j;
            return a[i] + b_ih[l].v[i] + b[i] + b_hh[l].v[i];
        };
        auto sigmoid = [](float v) { return 1.0f / (1.0f + std::exp(-v)); };
        for (int j = 0; j < H; j++) {
            c[(size_t)j] = sigmoid(gate(1, j)) * c[(size_t)j] + sigmoid(gate(0, j)) * std::tanh(gate(2, j));
            h[(size_t)j] = sigmoid(gate(3, j)) * std::tanh(c[(size_t)j]);
        }
    }
};

float largest_difference(const vec& a, const vec& b) {
    REQUIRE(a.size() == b.size());
    float d = 0;
    for (size_t i = 0; i < a.size(); i++)
        d = std::max(d, std::abs(a[i] - b[i]));
    return d;
}

} // namespace

TEST_CASE("transducer graphs: prediction network over several tokens", "[unit][rnnt]") {
    for (const bool two_layers : {true, false}) {
        INFO("two layers: " << two_layers);
        Net n;
        core_rnnt_ggml::Decoder d;
        REQUIRE(n.init(d, two_layers));
        vec h[2] = {vec(Net::H), vec(Net::H)}, c[2] = {vec(Net::H), vec(Net::H)}, got;
        vec wh[2] = {vec(Net::H), vec(Net::H)}, wc[2] = {vec(Net::H), vec(Net::H)};
        for (const int token : {8, 3, 3, 0, 5}) {
            core_rnnt_ggml::decoder_predictor(d, token, h[0], c[0], h[1], c[1], got);
            const vec x(n.embed.v.begin() + token * Net::H, n.embed.v.begin() + (token + 1) * Net::H);
            n.lstm(0, x, wh[0], wc[0]);
            if (two_layers)
                n.lstm(1, wh[0], wh[1], wc[1]);
            CHECK(largest_difference(got, wh[two_layers ? 1 : 0]) < 1e-5f);
            CHECK(largest_difference(c[0], wc[0]) < 1e-5f);
            CHECK(largest_difference(c[1], wc[1]) < 1e-5f);
        }
    }
}

TEST_CASE("transducer graphs: joint network and the projection of all frames", "[unit][rnnt]") {
    Net n;
    core_rnnt_ggml::Decoder d;
    REQUIRE(n.init(d, true));
    const int T = 5;
    const vec frames = n.noise((size_t)T * Net::D, 1.0f), u = n.noise(Net::H, 1.0f);
    vec projected, logits;
    REQUIRE(core_rnnt_ggml::decoder_project_encoder(d, n.enc.t, n.b_enc.t, frames.data(), T, Net::D, projected));
    REQUIRE(projected.size() == (size_t)T * Net::Jh);
    const vec pu = n.pred.times(u);
    for (int t = 0; t < T; t++) {
        vec want = n.enc.times(vec(frames.begin() + t * Net::D, frames.begin() + (t + 1) * Net::D));
        for (int j = 0; j < Net::Jh; j++)
            want[(size_t)j] += n.b_enc.v[(size_t)j];
        const vec p(projected.begin() + t * Net::Jh, projected.begin() + (t + 1) * Net::Jh);
        CHECK(largest_difference(p, want) < 1e-5f);
        for (int j = 0; j < Net::Jh; j++)
            want[(size_t)j] = std::max(0.0f, want[(size_t)j] + pu[(size_t)j] + n.b_pred.v[(size_t)j]);
        want = n.out.times(want);
        for (int v = 0; v < Net::V; v++)
            want[(size_t)v] += n.b_out.v[(size_t)v];
        core_rnnt_ggml::decoder_joint(d, p.data(), u.data(), logits);
        CHECK(largest_difference(logits, want) < 2e-5f);
    }
}

TEST_CASE("transducer graphs: the CPU default follows the build and the CPU", "[unit][rnnt]") {
    ggml_backend_t cpu = core_cpu_backend::init();
#if defined(HAVE_ACCELERATE)
    CHECK_FALSE(core_rnnt_ggml::faster_on_cpu(cpu));
#else
    const bool kernels = (core_cpu_backend::has_feature("AVX2") && core_cpu_backend::has_feature("F16C")) ||
                         core_cpu_backend::has_feature("NEON");
    CHECK(core_rnnt_ggml::faster_on_cpu(cpu) == kernels);
#endif
    CHECK_FALSE(core_rnnt_ggml::faster_on_cpu(nullptr));
    ggml_backend_free(cpu);
}
