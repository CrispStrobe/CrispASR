// core/rnnt_cpu.h — the prediction and joint networks of a transducer (one or two LSTM layers, ReLU joint) on the CPU.
//
// The same formulas as the graphs in core/rnnt_ggml.h. Those run one small graph per token and one per frame, and every
// graph makes all threads wait for each other, which takes ten times as long while another program keeps one core busy.
// Here the matrices are packed (core/packed_linear_f16.h), a core/thread_team.h computes them in small pieces, and Ahead
// scores several frames at once: up to four take as long as one.
#pragma once

#include "core/packed_linear.h"
#include "core/packed_linear_f16.h"
#include "core/thread_team.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace core_rnnt_cpu {

// CRISPASR_RNNT_CPU=0 keeps the ggml graphs.
inline bool enabled() {
    static const bool on = [] {
        const char* e = std::getenv("CRISPASR_RNNT_CPU");
        return !(e && *e == '0') && core_linear_f16::best_width() > 0;
    }();
    return on;
}

// The tensors of the model file, matrices of F16 and vectors of F32; `enc` may have any type. Those of the second layer
// may be null.
struct Tensors {
    const ggml_tensor *embed = nullptr, *ih[2] = {}, *b_ih[2] = {}, *hh[2] = {}, *b_hh[2] = {};
    const ggml_tensor *pred = nullptr, *b_pred = nullptr, *out = nullptr, *b_out = nullptr;
    const ggml_tensor *enc = nullptr, *b_enc = nullptr;
};

struct Weights {
    int H = 0, Jh = 0, V = 0, layers = 0;
    const ggml_tensor* embed = nullptr;
    core_linear_f16::Matrix lstm[2]; // [4 H][2 H]: the matrices for the input and for the state next to each other
    core_linear_f16::Matrix pred, out;
    core_packed_linear::PackedLinear enc; // small, so in F32: it may be quantized in the file
};

namespace detail {

// Elements [first, first + n) of a tensor; empty if it has another type.
template <class T> std::vector<T> values(const ggml_tensor* t, ggml_type type, int64_t first, int64_t n) {
    std::vector<T> out;
    if (t && t->type == type && ggml_is_contiguous(t) && first + n <= ggml_nelements(t)) {
        out.resize((std::size_t)n);
        ggml_backend_tensor_get(t, out.data(), (std::size_t)first * sizeof(T), (std::size_t)n * sizeof(T));
    }
    return out;
}

inline std::vector<float> bias(const ggml_tensor* t, int64_t n) {
    return values<float>(t, GGML_TYPE_F32, 0, n);
}

inline std::vector<uint16_t> matrix(const ggml_tensor* t, int64_t n_in, int64_t n_out) {
    return t && t->ne[0] == n_in && t->ne[1] == n_out ? values<uint16_t>(t, GGML_TYPE_F16, 0, n_in * n_out)
                                                      : std::vector<uint16_t>();
}

inline bool pack(core_linear_f16::Matrix& to, const ggml_tensor* w, const ggml_tensor* b, int n_out, int n_in) {
    const std::vector<uint16_t> rows = matrix(w, n_in, n_out);
    const std::vector<float> add = bias(b, n_out);
    return !rows.empty() && !add.empty() && to.reset(rows.data(), add.data(), n_out, n_in);
}

inline bool pack_lstm(core_linear_f16::Matrix& to, const Tensors& t, int l, int H) {
    const std::vector<uint16_t> ih = matrix(t.ih[l], H, 4 * H), hh = matrix(t.hh[l], H, 4 * H);
    std::vector<float> add = bias(t.b_ih[l], 4 * H);
    const std::vector<float> more = bias(t.b_hh[l], 4 * H);
    if (ih.empty() || hh.empty() || add.empty() || more.empty())
        return false;
    std::vector<uint16_t> rows;
    rows.reserve(2 * ih.size());
    for (std::size_t o = 0; o < add.size(); o++) {
        add[o] += more[o];
        rows.insert(rows.end(), ih.begin() + o * H, ih.begin() + (o + 1) * H);
        rows.insert(rows.end(), hh.begin() + o * H, hh.begin() + (o + 1) * H);
    }
    return to.reset(rows.data(), add.data(), 4 * H, 2 * H);
}

// y[i] = b + W·x[i], see core_linear_f16::run.
inline void multiply(core_parallel::ThreadTeam& team, const core_linear_f16::Matrix& m, const float* x, std::size_t ldx,
                     int n, float* y, std::size_t ldy) {
    constexpr int at_once = 8;        // the most blocks one kernel takes
    constexpr int64_t least = 160000; // weights in a piece, 0.02 ms
    const int64_t unit = (int64_t)m.n_in * m.width * at_once;
    const int step = at_once * (int)((least + unit - 1) / unit), pieces = (m.n_blocks + step - 1) / step;
    team.run(pieces, [&](int i) {
        core_linear_f16::run(m, x, ldx, n, y, ldy, i * step, std::min(m.n_blocks, (i + 1) * step));
    });
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

} // namespace detail

// Null if a tensor has another type or shape: then the graphs have to do it.
inline std::shared_ptr<const Weights> pack(const Tensors& t) {
    if (!enabled() || !t.embed || !t.b_pred || !t.b_out)
        return nullptr;
    auto w = std::make_shared<Weights>();
    w->embed = t.embed;
    w->H = (int)t.embed->ne[0];
    w->Jh = (int)ggml_nelements(t.b_pred);
    w->V = (int)ggml_nelements(t.b_out);
    w->layers = t.ih[1] ? 2 : 1;
    bool ok = t.embed->type == GGML_TYPE_F16 && ggml_is_contiguous(t.embed);
    for (const ggml_tensor* m : {t.ih[0], t.ih[1], t.hh[0], t.hh[1], t.pred, t.out})
        ok = ok && (!m || m->type == GGML_TYPE_F16); // before any work: a caller may ask again for every audio
    for (int l = 0; l < w->layers; l++)
        ok = ok && detail::pack_lstm(w->lstm[l], t, l, w->H);
    ok =
        ok && detail::pack(w->pred, t.pred, t.b_pred, w->Jh, w->H) && detail::pack(w->out, t.out, t.b_out, w->V, w->Jh);
    if (!ok || !t.enc || t.enc->ne[1] != w->Jh || !ggml_is_contiguous(t.enc))
        return nullptr;
    std::vector<uint8_t> raw(ggml_nbytes(t.enc));
    ggml_backend_tensor_get(t.enc, raw.data(), 0, raw.size());
    std::vector<float> rows((std::size_t)ggml_nelements(t.enc));
    if (t.enc->type == GGML_TYPE_F32)
        std::memcpy(rows.data(), raw.data(), raw.size());
    else if (const ggml_type_traits* traits = ggml_get_type_traits(t.enc->type); traits->to_float)
        traits->to_float(raw.data(), rows.data(), (int64_t)rows.size());
    else
        return nullptr;
    const std::vector<float> b_enc = detail::bias(t.b_enc, w->Jh);
    ok = !b_enc.empty() && w->enc.reset(rows.data(), b_enc.data(), w->Jh, (int)t.enc->ne[0]);
    return ok ? w : nullptr;
}

// The encoder side of the joint network for T frames of D values: [T, Jh], with the same bits as a plain loop.
inline std::vector<float> project(const Weights& w, core_parallel::ThreadTeam& team, const float* frames, int T,
                                  int D) {
    if (D != w.enc.n_in)
        return {};
    std::vector<float> out((std::size_t)T * w.Jh);
    constexpr int step = 8;
    team.run((T + step - 1) / step, [&](int i) {
        const std::size_t t = (std::size_t)i * step;
        core_packed_linear::run_blocks(w.enc, frames + t * D, (std::size_t)D, std::min(step, T - i * step),
                                       out.data() + t * w.Jh, (std::size_t)w.Jh, 0, w.enc.n_blocks);
    });
    return out;
}

// One token through the prediction network. h and c are the state of each layer.
inline void predict(const Weights& w, core_parallel::ThreadTeam& team, int token, std::vector<float>* const (&h)[2],
                    std::vector<float>* const (&c)[2]) {
    const std::size_t H = (std::size_t)w.H;
    const std::vector<uint16_t> row = detail::values<uint16_t>(w.embed, GGML_TYPE_F16, (int64_t)token * w.H, w.H);
    std::vector<float> x(2 * H), gates(4 * H); // the input and the state of a layer next to each other
    ggml_fp16_to_fp32_row(row.data(), x.data(), (int64_t)row.size());
    for (int l = 0; l < w.layers; l++) {
        if (l)
            std::copy_n(h[0]->data(), H, x.data());
        std::copy_n(h[l]->data(), H, x.data() + H);
        detail::multiply(team, w.lstm[l], x.data(), 0, 1, gates.data(), 0);
        for (std::size_t j = 0; j < H; j++) {
            float& cell = (*c[l])[j];
            cell = detail::sigmoid(gates[H + j]) * cell + detail::sigmoid(gates[j]) * std::tanh(gates[2 * H + j]);
            (*h[l])[j] = detail::sigmoid(gates[3 * H + j]) * std::tanh(cell);
        }
    }
}

// Logits [n, V] of n frames for one state of the prediction network. `projected` holds rows of Jh.
inline void joint(const Weights& w, core_parallel::ThreadTeam& team, const float* projected, int n,
                  const float* predicted, float* logits) {
    const std::size_t J = (std::size_t)w.Jh;
    std::vector<float> u(J), mid(J * n);
    detail::multiply(team, w.pred, predicted, 0, 1, u.data(), 0);
    for (int i = 0; i < n; i++)
        for (std::size_t j = 0; j < J; j++)
            mid[i * J + j] = std::max(0.0f, projected[i * J + j] + u[j]);
    detail::multiply(team, w.out, mid.data(), J, n, logits, (std::size_t)w.V);
}

// Greedy search: the state changes only with a token, so the frames after this one are scored with it, more of them the
// longer no token comes.
class Ahead {
public:
    // Logits [V] of frame t of `projected` [frames, Jh].
    const float* at(const Weights& w, core_parallel::ThreadTeam& team, const float* projected, int frames, int t,
                    const float* predicted) {
        if (t < begin_ || t >= end_) {
            const int n = std::min(next_, frames - t);
            logits_.resize((std::size_t)n * w.V);
            joint(w, team, projected + (std::size_t)t * w.Jh, n, predicted, logits_.data());
            begin_ = t;
            end_ = t + n;
            next_ = std::min(2 * next_, 16);
        }
        return logits_.data() + (std::size_t)(t - begin_) * w.V;
    }
    // To be called when the state of the prediction network has changed.
    void reset() {
        begin_ = end_ = 0;
        next_ = first;
    }

private:
    static constexpr int first = 4;
    std::vector<float> logits_;
    int begin_ = 0, end_ = 0, next_ = first;
};

} // namespace core_rnnt_cpu
