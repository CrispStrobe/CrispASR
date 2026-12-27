// core/cpu_lstm_bidir.h — the steps of a bidirectional LSTM as one operation of a ggml graph.
//
// core/lstm.h unrolls an LSTM into some 40 nodes per time step. For a long text these are tens of thousands of nodes,
// whose description takes more memory than their data, and on a CPU most of the time goes into starting them. Here
// only the projection of the inputs stays a matrix product of ggml; one custom node does all the steps, and with two
// threads or more each direction has its own.
//
// Only for graphs that run on the CPU. The values are those of core/lstm.h up to rounding.
#pragma once

#include "core/cpu_ops.h" // core_cpu::to_f32
#include "core/cpu_packed_conv1d.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace core_cpu_lstm_bidir {

namespace detail {

// exp(x) with a relative error below 2e-7, and without branches so that compilers compute several at a time.
inline float exp_of(float x) {
    x = x < -87.0f ? -87.0f : x;
    x = x > 87.0f ? 87.0f : x;
    const float shifted = x * 1.44269504f + 12582912.0f; // rounds to an integer n in the lowest bits
    const float n = shifted - 12582912.0f, r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    float p = 1.98756912e-4f;
    p = p * r + 1.39348009e-3f;
    p = p * r + 8.33337940e-3f;
    p = p * r + 4.16663736e-2f;
    p = p * r + 1.66666657e-1f;
    p = p * r + 0.5f;
    p = p * r * r + r + 1.0f;
    int32_t power, bits;
    std::memcpy(&power, &shifted, sizeof(power));
    std::memcpy(&bits, &p, sizeof(bits));
    bits += (int32_t)((uint32_t)power << 23); // times 2^n
    std::memcpy(&p, &bits, sizeof(p));
    return p;
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + exp_of(-x));
}
inline float tanh_of(float x) {
    return 1.0f - 2.0f / (exp_of(2.0f * x) + 1.0f);
} // error below 2e-7, not relative

// One step from the sums of the gates in PyTorch's order: input, forget, candidate, output.
inline void step(const float* gates, float* h, float* c, int H) {
    const float *gi = gates, *gf = gi + H, *gg = gf + H, *go = gg + H;
    for (int i = 0; i < H; i++)
        c[i] = sigmoid(gf[i]) * c[i] + sigmoid(gi[i]) * tanh_of(gg[i]);
    for (int i = 0; i < H; i++)
        h[i] = tanh_of(c[i]) * sigmoid(go[i]);
}

// One direction: proj (4H, T), W_hh (H, 4H), b_hh (4H); writes H values at out + t * stride.
inline void run_steps(const ggml_tensor* proj, const ggml_tensor* W_hh, const ggml_tensor* b_hh, float* out,
                      size_t stride, bool reverse) {
    const int H = (int)W_hh->ne[0], T = (int)proj->ne[1];
    // Packed for each call: the copy costs as much as one step and does not stay in memory.
    core_cpu_conv1d::PackedConv1d hidden; // a kernel of one frame is a matrix times a vector
    hidden.reset(core_cpu::to_f32(W_hh).data(), core_cpu::to_f32(b_hh).data(), 1, H, 4 * H, 1, 0);
    std::vector<float> h((size_t)H, 0.0f), c((size_t)H, 0.0f), gates((size_t)(4 * H));
    for (int n = 0; n < T; n++) {
        const int t = reverse ? T - 1 - n : n;
        const float* px = (const float*)proj->data + (size_t)t * (proj->nb[1] / sizeof(float));
        hidden.run_rows(h.data(), gates.data(), 1, 0, 1);
        for (int i = 0; i < 4 * H; i++)
            gates[(size_t)i] += px[i];
        step(gates.data(), h.data(), c.data(), H);
        std::memcpy(out + (size_t)t * stride, h.data(), (size_t)H * sizeof(float));
    }
}

inline void compute(ggml_tensor* dst, int ith, int nth, void*) {
    const size_t H = (size_t)dst->src[1]->ne[0], stride = dst->nb[1] / sizeof(float);
    for (int direction = 0; direction < 2; direction++)
        if (direction % nth == ith)
            run_steps(dst->src[3 * direction], dst->src[3 * direction + 1], dst->src[3 * direction + 2],
                      (float*)dst->data + (size_t)direction * H, stride, direction == 1);
}

} // namespace detail

// As core_lstm::lstm_bidir(): x (in, T), W_ih (in, 4H), W_hh (H, 4H), biases (4H) → (2H, T), forward H first.
inline ggml_tensor* lstm_bidir(ggml_context* g, ggml_tensor* x, ggml_tensor* W_ih_f, ggml_tensor* W_hh_f,
                               ggml_tensor* b_ih_f, ggml_tensor* b_hh_f, ggml_tensor* W_ih_r, ggml_tensor* W_hh_r,
                               ggml_tensor* b_ih_r, ggml_tensor* b_hh_r) {
    ggml_tensor* args[] = {ggml_add(g, ggml_mul_mat(g, W_ih_f, x), b_ih_f), W_hh_f, b_hh_f,
                           ggml_add(g, ggml_mul_mat(g, W_ih_r, x), b_ih_r), W_hh_r, b_hh_r};
    return ggml_custom_4d(g, GGML_TYPE_F32, 2 * W_hh_f->ne[0], x->ne[1], 1, 1, args, 6, detail::compute, 2, nullptr);
}

} // namespace core_cpu_lstm_bidir
