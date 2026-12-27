// The transducer decoder's ggml graphs (core/rnnt_ggml.h) against the formulas they stand for: two LSTM layers and
// the joint network, with F16 weights as in the model files. And the same on packed weights (core/rnnt_cpu.h).

#include "core/ggml_cpu_backend.h"
#include "core/rnnt_ggml.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <random>
#include <utility>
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
    // The decoder with packed weights instead of the graphs; false if this CPU has no kernels for it.
    bool pack(core_rnnt_ggml::Decoder& d, bool two_layers, int threads) const {
        core_rnnt_ggml::decoder_use_cpu(d,
                                        core_rnnt_cpu::pack({embed.t,
                                                             {ih[0].t, two_layers ? ih[1].t : nullptr},
                                                             {b_ih[0].t, two_layers ? b_ih[1].t : nullptr},
                                                             {hh[0].t, two_layers ? hh[1].t : nullptr},
                                                             {b_hh[0].t, two_layers ? b_hh[1].t : nullptr},
                                                             pred.t,
                                                             b_pred.t,
                                                             out.t,
                                                             b_out.t,
                                                             enc.t,
                                                             b_enc.t}),
                                        threads);
        return d.cpu != nullptr;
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
    for (const int variant : {0, 1, 2, 3}) {
        const bool two_layers = variant & 1, packed = variant & 2;
        INFO("two layers: " << two_layers << ", packed: " << packed);
        Net n;
        core_rnnt_ggml::Decoder d;
        REQUIRE(n.init(d, two_layers));
        if (packed && !n.pack(d, two_layers, 3))
            continue;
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
    core_rnnt_ggml::Decoder packed;
    REQUIRE(n.init(packed, true));
    vec exact;
    if (n.pack(packed, true, 2))
        exact = core_rnnt_cpu::project(*packed.cpu, *packed.team, frames.data(), T, Net::D);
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
        if (packed.cpu) {
            CHECK(largest_difference(vec(exact.begin() + t * Net::Jh, exact.begin() + (t + 1) * Net::Jh), p) < 1e-5f);
            core_rnnt_ggml::decoder_joint(packed, p.data(), u.data(), logits);
            CHECK(largest_difference(logits, want) < 2e-5f);
        }
    }
}

// Several frames are scored with the state of the last token; a new token has to end that.
TEST_CASE("transducer on packed weights: greedy search looks ahead with the right state", "[unit][rnnt]") {
    Net n;
    core_rnnt_ggml::Decoder d;
    REQUIRE(n.init(d, true));
    if (!n.pack(d, true, 4))
        SKIP("no kernels for this CPU");
    const int T = 70;
    const vec frames = n.noise((size_t)T * Net::Jh, 1.0f);
    vec h[2] = {vec(Net::H), vec(Net::H)}, c[2] = {vec(Net::H), vec(Net::H)}, u, got, want;
    core_rnnt_ggml::decoder_predictor(d, 0, h[0], c[0], h[1], c[1], u);
    for (int t = 0; t < T; t += t % 9 == 8 ? 3 : 1) {
        for (int again = 0; again < (t % 11 == 5 ? 3 : 1); again++) {
            if (t % 7 == 3)
                core_rnnt_ggml::decoder_predictor(d, (t + again) % Net::vocab, h[0], c[0], h[1], c[1], u);
            core_rnnt_ggml::decoder_joint_greedy(d, frames.data(), T, t, u.data(), got);
            core_rnnt_ggml::decoder_joint(d, frames.data() + t * Net::Jh, u.data(), want);
            CAPTURE(t, again);
            CHECK(largest_difference(got, want) < 1e-6f);
        }
    }
}

TEST_CASE("transducer on packed weights: other types and shapes stay with the graphs", "[unit][rnnt]") {
    Net n;
    core_rnnt_ggml::Decoder d;
    REQUIRE(n.init(d, true));
    std::swap(n.pred, n.out);
    CHECK_FALSE(n.pack(d, true, 1));
    std::swap(n.pred, n.out);
    std::swap(n.embed, n.b_out); // F32
    CHECK_FALSE(n.pack(d, true, 1));
}

// The weights are packed for each width of this CPU, not only the best; ends of blocks are partly filled.
TEST_CASE("matrix with half-precision weights", "[unit][rnnt]") {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    const int best = core_linear_f16::best_width();
    for (const int width : {4, 8, 16}) {
        if (width != best && !(width == 8 && best == 16))
            continue;
        for (const auto [n_out, n_in] : {std::pair{1, 1}, {7, 5}, {64, 33}, {131, 40}, {203, 17}}) {
            CAPTURE(width, n_out, n_in);
            std::vector<ggml_fp16_t> w((size_t)n_out * n_in);
            for (ggml_fp16_t& x : w)
                x = ggml_fp32_to_fp16(normal(rng));
            vec b((size_t)n_out);
            for (float& x : b)
                x = normal(rng);
            core_linear_f16::Matrix m;
            REQUIRE(m.reset(w.data(), b.data(), n_out, n_in, width));
            for (const int inputs : {1, 3, 4, 9}) {
                const int ldx = n_in + 2, ldy = n_out + 3;
                vec x((size_t)inputs * ldx), y((size_t)inputs * ldy, 77.0f);
                for (float& f : x)
                    f = normal(rng);
                const int middle = m.n_blocks / 2;
                core_linear_f16::run(m, x.data(), ldx, inputs, y.data(), ldy, 0, middle);
                core_linear_f16::run(m, x.data(), ldx, inputs, y.data(), ldy, middle, m.n_blocks);
                float worst = 0;
                bool outside = true;
                for (int i = 0; i < inputs; i++) {
                    for (int o = 0; o < n_out; o++) {
                        double want = b[(size_t)o];
                        for (int k = 0; k < n_in; k++)
                            want += (double)ggml_fp16_to_fp32(w[(size_t)o * n_in + k]) * x[(size_t)i * ldx + k];
                        worst = std::max(worst, std::abs(y[(size_t)i * ldy + o] - (float)want));
                    }
                    for (int o = n_out; o < ldy; o++)
                        outside = outside && y[(size_t)i * ldy + o] == 77.0f;
                }
                CHECK(worst < 2e-5f);
                CHECK(outside);
            }
        }
    }
}

TEST_CASE("a team of threads does every piece of every job once", "[unit][rnnt]") {
    for (const int threads : {1, 2, 4, 9}) {
        core_parallel::ThreadTeam team(threads);
        long wrong = 0;
        for (int job = 0; job < 3000; job++) {
            const int n = job % 23;           // none and one included
            std::vector<int> done((size_t)n); // not atomic: a second visit or a late one is a data race
            team.run(n, [&](int i) { done[(size_t)i] += job + i; });
            for (int i = 0; i < n; i++)
                wrong += done[(size_t)i] != job + i;
            if (job % 1000 == 999) // long enough for the threads to fall asleep
                std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
        CHECK(wrong == 0);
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
