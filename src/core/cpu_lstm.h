// core/cpu_lstm.h: an LSTM layer over all steps as one CPU op.
//
// core/lstm.h builds about twenty graph nodes per step, each of them a synchronization of all threads for a few
// hundred numbers. Here the threads share out the cells and meet once per step. The matrix of the recurrence is packed
// for the SIMD kernels of core/packed_linear.h.
//
// This is a ggml custom op, so only for graphs that run on the CPU backend.

#pragma once

#include "core/cpu_elu.h"
#include "core/cpu_ops.h"
#include "core/env_gate.h"
#include "core/packed_linear.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <thread>
#include <vector>

namespace core_cpu_lstm {

namespace detail {

inline float tanh(float x) {
    const float t = core_cpu_elu::expm1_negative(-2.0f * std::fabs(x));
    return std::copysign(-t / (t + 2.0f), x);
}

inline float sigmoid(float x) {
    const float e = 1.0f + core_cpu_elu::expm1_negative(-std::fabs(x));
    const float small = e / (1.0f + e);
    return x < 0.0f ? small : 1.0f - small;
}

// All n threads wait for each other. A step takes microseconds, so they spin, and yield only if one is held up.
class Barrier {
public:
    void wait(int n) {
        if (n == 1)
            return;
        const unsigned phase = phase_.load(std::memory_order_acquire);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
            arrived_.store(0, std::memory_order_relaxed);
            phase_.store(phase + 1, std::memory_order_release);
            return;
        }
        for (int spins = 0; phase_.load(std::memory_order_acquire) == phase; spins++)
            if (spins > 4096)
                std::this_thread::yield();
    }

private:
    std::atomic<int> arrived_{0};
    std::atomic<unsigned> phase_{0};
};

struct Layer {
    core_packed_linear::PackedLinear gate[4]; // input, forget, cell, output: h(t-1) (H) -> (H)
    int H = 0;
    bool reverse = false;
    std::vector<float> state; // cells and four gates, H each
    Barrier barrier;
};

// One step for the cells [begin, end): x holds the input's part of the four gates, `gates` that of h(t-1).
inline void step(const float* x, const float* gates, float* cell, float* h, int H, int begin, int end) {
    for (int u = begin; u < end; u++) {
        const float in = sigmoid(x[u] + gates[u]), forget = sigmoid(x[H + u] + gates[H + u]);
        const float g = tanh(x[2 * H + u] + gates[2 * H + u]), out = sigmoid(x[3 * H + u] + gates[3 * H + u]);
        const float c = forget * cell[u] + in * g;
        cell[u] = c;
        h[u] = out * tanh(c);
    }
}

inline void compute(ggml_tensor* dst, int ith, int nth, void* userdata) {
    Layer& layer = *(Layer*)userdata;
    const ggml_tensor* x = dst->src[0];
    const int H = layer.H, blocks = layer.gate[0].n_blocks, width = layer.gate[0].width;
    const int64_t T = dst->ne[1];
    const int n = (int)std::min<int64_t>({nth, blocks, 1 + 4 * (int64_t)H * H / 32768});
    if (ith >= n)
        return;
    const int first = blocks * ith / n, last = blocks * (ith + 1) / n;
    const int begin = first * width, end = std::min(last * width, H);
    float *cell = layer.state.data(), *gates = cell + H;
    std::fill(cell + begin, cell + end, 0.0f);
    const float* before = nullptr; // h of the last step: a column of the result
    for (int64_t i = 0; i < T; i++) {
        const int64_t t = layer.reverse ? T - 1 - i : i;
        for (int g = 0; g < 4; g++) {
            if (before)
                core_packed_linear::run_blocks(layer.gate[g], before, H, 1, gates + g * H, H, first, last);
            else
                std::copy(layer.gate[g].b.begin() + begin, layer.gate[g].b.begin() + end, gates + g * H + begin);
        }
        float* h = (float*)((char*)dst->data + t * dst->nb[1]);
        step((const float*)((const char*)x->data + t * x->nb[1]), gates, cell, h, H, begin, end);
        layer.barrier.wait(n);
        before = h;
    }
}

} // namespace detail

// The packed layers of a model. Keep it as long as the graphs that use it; one graph at a time.
class PackedLstms {
public:
    bool on_cpu = false;

    void clear() { layers_.clear(); }

    // PyTorch's nn.LSTM, one layer in one direction: X (inputs, T), W_ih (inputs, 4H), W_hh (H, 4H), biases (4H) or
    // null. Returns h (H, T), or null if this can't do it better than core/lstm.h.
    ggml_tensor* forward(ggml_context* g, ggml_tensor* X, ggml_tensor* W_ih, ggml_tensor* W_hh, ggml_tensor* b_ih,
                         ggml_tensor* b_hh, bool reverse = false) {
        if (!usable())
            return nullptr;
        const int H = (int)W_hh->ne[0];
        GGML_ASSERT(W_hh->ne[1] == 4 * H && W_ih->ne[1] == 4 * H);
        std::unique_ptr<detail::Layer>& layer = layers_[{W_hh, reverse}];
        if (!layer) {
            layer.reset(new detail::Layer);
            layer->H = H;
            layer->reverse = reverse;
            layer->state.resize((size_t)5 * H);
            const std::vector<float> w = core_cpu::to_f32(W_hh), b = core_cpu::to_f32(b_hh);
            for (int i = 0; i < 4; i++)
                layer->gate[i].reset(w.data() + (size_t)i * H * H, b_hh ? b.data() + (size_t)i * H : nullptr, H, H);
        }
        ggml_tensor* x = ggml_mul_mat(g, W_ih, X);
        if (b_ih)
            x = ggml_add(g, x, b_ih);
        ggml_tensor* args[] = {x};
        return ggml_custom_4d(g, GGML_TYPE_F32, H, X->ne[1], 1, 1, args, 1, detail::compute, GGML_N_TASKS_MAX,
                              layer.get());
    }

    // Whether forward() returns anything.
    bool usable() const {
        return on_cpu && enabled() && core_packed_linear::best_isa() != core_packed_linear::Isa::scalar;
    }

    // Whether core_lstm::lstm_bidir() takes core/cpu_lstm_bidir.h, which needs no packed layers.
    bool usable_bidir() const { return on_cpu && enabled(); }

    static bool enabled() {
        static const bool on = !core_env::explicitly_off("CRISPASR_PACKED_LSTM");
        return on;
    }

private:
    std::map<std::pair<const ggml_tensor*, bool>, std::unique_ptr<detail::Layer>> layers_;
};

} // namespace core_cpu_lstm
