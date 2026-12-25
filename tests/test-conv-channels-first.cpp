// Convolutions on (channels, ...) tensors, as the Cohere 2 encoder uses them on CPU, against plain loops: ggml's
// channel-contiguous depthwise kernel (2-D and with a single row, which it must still split over threads) and a
// one-input-channel convolution written as an outer product.
#include "core/ggml_cpu_backend.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
int failures = 0;

std::vector<float> wave(size_t n, float step) {
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i)
        x[i] = std::sin(step * (float)i) * 0.7f + 0.1f;
    return x;
}

// x (C, W, H), w (kw, kh, C): the sum over the kernel for one channel at one position, zero outside.
float reference(const std::vector<float>& x, const std::vector<float>& w, int C, int W, int H, int kw, int kh, int s,
                int pw, int ph, int cx, int cw, int ox, int oy) {
    double sum = 0;
    for (int ky = 0; ky < kh; ++ky)
        for (int kx = 0; kx < kw; ++kx) {
            const int ix = ox * s + kx - pw, iy = oy * s + ky - ph;
            if (ix >= 0 && ix < W && iy >= 0 && iy < H)
                sum += (double)w[(size_t)(cw * kh + ky) * kw + kx] * x[(size_t)(iy * W + ix) * C + cx];
        }
    return (float)sum;
}

void check(ggml_backend_t backend, bool depthwise, int C, int W, int H, int kw, int kh, int s, int pw, int ph) {
    ggml_context* g = ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    const int Cin = depthwise ? C : 1;
    ggml_tensor* w = ggml_new_tensor_4d(g, GGML_TYPE_F32, kw, kh, 1, C);
    ggml_tensor* x = ggml_new_tensor_3d(g, GGML_TYPE_F32, Cin, W, H);
    ggml_tensor* y;
    if (depthwise) {
        ggml_tensor* knl = ggml_permute(g, ggml_cont(g, ggml_permute(g, w, 2, 3, 1, 0)), 3, 2, 0, 1);
        y = ggml_conv_2d_dw_direct(g, knl, ggml_permute(g, x, 2, 0, 1, 3), s, s, pw, ph, 1, 1);
        y = ggml_cont(g, ggml_permute(g, y, 1, 2, 0, 3));
    } else {
        ggml_tensor* p = ggml_im2col(g, w, ggml_reshape_4d(g, x, W, H, 1, 1), s, s, pw, ph, 1, 1, true, GGML_TYPE_F32);
        const int64_t ow = p->ne[1], oh = p->ne[2];
        ggml_tensor* wt = ggml_cont(g, ggml_transpose(g, ggml_reshape_2d(g, w, kw * kh, C)));
        y = ggml_out_prod(g, wt, ggml_transpose(g, ggml_reshape_2d(g, p, kw * kh, ow * oh)));
        y = ggml_reshape_3d(g, y, C, ow, oh);
    }
    ggml_cgraph* gf = ggml_new_graph(g);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, backend);
    const auto xv = wave((size_t)Cin * W * H, 0.37f), wv = wave((size_t)kw * kh * C, 0.91f);
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
    // Run twice: the second pass must not add to the first.
    bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS &&
              ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> out((size_t)ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    float worst = 0;
    for (int oy = 0; oy < y->ne[2]; ++oy)
        for (int ox = 0; ox < y->ne[1]; ++ox)
            for (int c = 0; c < C; ++c) {
                const float want = reference(xv, wv, Cin, W, H, kw, kh, s, pw, ph, depthwise ? c : 0, c, ox, oy);
                worst = std::fmax(worst, std::fabs(out[(size_t)(oy * y->ne[1] + ox) * C + c] - want));
            }
    ok = ok && worst < 1e-5f;
    failures += !ok;
    std::printf("%s C=%d W=%d H=%d kernel %dx%d stride %d: max error %g%s\n", depthwise ? "depthwise" : "one channel",
                C, W, H, kw, kh, s, (double)worst, ok ? "" : "  FAILED");
    ggml_backend_buffer_free(buf);
    ggml_free(g);
}
} // namespace

int main() {
    ggml_backend_t backend = core_cpu_backend::init();
    if (!backend)
        return 1;
    for (const int threads : {1, 3, 4}) {
        core_cpu_backend::set_n_threads(backend, threads);
        check(backend, true, 40, 17, 23, 3, 3, 2, 1, 1);
        check(backend, true, 37, 53, 1, 9, 1, 1, 4, 0); // one row, and channels that do not fill a vector
        check(backend, true, 37, 2, 1, 9, 1, 1, 4, 0);  // fewer positions than threads
        check(backend, false, 40, 17, 23, 3, 3, 2, 1, 1);
    }
    ggml_backend_free(backend);
    std::puts(failures ? "conv-channels-first: FAILED" : "conv-channels-first: ok");
    return failures != 0;
}
