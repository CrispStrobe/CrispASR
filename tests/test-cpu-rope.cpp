// RoPE on the CPU where only some channels are rotated: the same bits as a plain loop, and as RoPE on a tensor that
// holds the rotated channels alone.
#include "core/ggml_cpu_backend.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHeads = 3, kLen = 7, kBatch = 2;
constexpr float kBase = 10000.0f;

struct options {
    int channels, n_dims, offset, mode;
    bool factors = false;
    int sections[4] = {};
};

// `x` has `channels` values per row; `pos` has kLen positions (4 times as many with sections).
std::vector<float> rope(ggml_backend_t cpu, const options& o, const std::vector<float>& x,
                        const std::vector<int32_t>& pos, const std::vector<float>& factors) {
    ggml_context* g = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    ggml_tensor* tx = ggml_new_tensor_4d(g, GGML_TYPE_F32, o.channels, kHeads, kLen, kBatch);
    ggml_tensor* tp = ggml_new_tensor_1d(g, GGML_TYPE_I32, (int64_t)pos.size());
    ggml_tensor* tf = o.factors ? ggml_new_tensor_1d(g, GGML_TYPE_F32, o.n_dims / 2) : nullptr;
    int sections[4];
    std::memcpy(sections, o.sections, sizeof(sections));
    ggml_tensor* out = sections[0]
                           ? ggml_rope_multi(g, tx, tp, tf, o.n_dims, sections, o.mode, 0, kBase, 1, 0, 1, 32, 1)
                           : ggml_rope_ext(g, tx, tp, tf, o.n_dims, o.mode, 0, kBase, 1, 0, 1, 32, 1);
    if (o.offset)
        ggml_rope_set_offset(out, o.offset);
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    ggml_backend_tensor_set(tp, pos.data(), 0, ggml_nbytes(tp));
    if (tf)
        ggml_backend_tensor_set(tf, factors.data(), 0, ggml_nbytes(tf));
    std::vector<float> y(x.size());
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS)
        y.clear();
    else
        ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(g);
    return y;
}

std::vector<float> plain(const options& o, const std::vector<float>& x, const std::vector<int32_t>& pos,
                         const std::vector<float>& factors) {
    std::vector<float> y = x; // the other channels are copied
    const float scale = std::pow(kBase, -2.0f / o.n_dims);
    const bool pairs = o.mode == GGML_ROPE_TYPE_NORMAL;
    for (size_t row = 0; row < x.size() / o.channels; ++row) {
        float theta = (float)pos[row / kHeads % kLen];
        for (int i = 0; i < o.n_dims / 2; ++i, theta *= scale) {
            const float a = o.factors ? theta / factors[i] : theta;
            const size_t p = row * o.channels + o.offset + (pairs ? 2 * i : i), q = p + (pairs ? 1 : o.n_dims / 2);
            const float c = std::cos(a), s = std::sin(a);
            y[p] = x[p] * c - x[q] * s;
            y[q] = x[p] * s + x[q] * c;
        }
    }
    return y;
}

} // namespace

int main() {
    ggml_backend_t cpu = core_cpu_backend::init();
    core_cpu_backend::set_n_threads(cpu, 3);
    std::mt19937 rng(7);
    std::normal_distribution<float> dist;
    int failures = 0, cases = 0;
    auto check = [&](bool ok, const char* what, const options& o) {
        ++cases;
        if (!ok) {
            ++failures;
            std::printf("FAIL: %s (channels %d, rotated %d from %d, mode %d, factors %d)\n", what, o.channels, o.n_dims,
                        o.offset, o.mode, o.factors);
        }
    };
    std::vector<options> all;
    for (int mode : {GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX})
        for (int channels : {64, 96})
            for (int n_dims : {2, 16, 34, 64})
                for (int offset : {0, 2, 32})
                    for (bool factors : {false, true})
                        if (offset + n_dims <= channels)
                            all.push_back({channels, n_dims, offset, mode, factors});
    for (int mode : {GGML_ROPE_TYPE_MROPE, GGML_ROPE_TYPE_IMROPE})
        for (int channels : {32, 48, 64})
            all.push_back({channels, 32, 0, mode, false, {6, 5, 5, 0}});
    for (const options& o : all) {
        std::vector<float> x((size_t)o.channels * kHeads * kLen * kBatch), factors(o.n_dims / 2);
        for (float& v : x)
            v = dist(rng);
        for (float& v : factors)
            v = 1.0f + std::fabs(dist(rng));
        std::vector<int32_t> pos(o.sections[0] ? 4 * kLen : kLen);
        for (size_t i = 0; i < pos.size(); ++i)
            pos[i] = (int32_t)(rng() % 2000);
        const std::vector<float> y = rope(cpu, o, x, pos, factors);
        check(y.size() == x.size(), "computed", o);
        if (y.size() != x.size())
            continue;
        if (!o.sections[0]) {
            const std::vector<float> want = plain(o, x, pos, factors);
            float worst = 0;
            for (size_t i = 0; i < y.size(); ++i)
                worst = std::max(worst, std::fabs(y[i] - want[i]));
            check(worst < 1e-5f, "plain loop", o); // a compiler may fuse the products in either loop
        }
        // The rotated channels alone.
        options narrow = o;
        narrow.channels = o.n_dims;
        narrow.offset = 0;
        const size_t rows = x.size() / o.channels;
        std::vector<float> nx(rows * o.n_dims);
        for (size_t r = 0; r < rows; ++r)
            std::memcpy(&nx[r * o.n_dims], &x[r * o.channels + o.offset], o.n_dims * sizeof(float));
        const std::vector<float> ny = rope(cpu, narrow, nx, pos, factors);
        bool same = ny.size() == nx.size(), copied = true;
        for (size_t r = 0; same && r < rows; ++r) {
            same = !std::memcmp(&ny[r * o.n_dims], &y[r * o.channels + o.offset], o.n_dims * sizeof(float));
            for (int c = 0; c < o.channels; ++c)
                if (c < o.offset || c >= o.offset + o.n_dims)
                    copied &= y[r * o.channels + c] == x[r * o.channels + c];
        }
        check(same, "rotated channels alone", o);
        check(copied, "other channels unchanged", o);
    }
    ggml_backend_free(cpu);
    std::printf("%d of %d checks failed\n", failures, cases);
    return failures ? 1 : 0;
}
