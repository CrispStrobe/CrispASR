// test-cpu-fft-conv1d.cpp: core/cpu_fft_conv1d.h against the sum that defines a convolution.
#include "core/cpu_fft_conv1d.h"

#include <cstdio>
#include <random>

int main() {
    if (core_cpu_conv1d::best_isa() == core_cpu_conv1d::Isa::scalar) {
        printf("no tiles on this CPU, nothing to test\n");
        return 0;
    }
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    core_cpu_fft_conv1d::FftConv1d::Work work;
    double worst = 0.0;
    // K, C_in, C_out, stride, pad_left, T_in, T_out, sequences
    const int cases[][8] = {{512, 1, 32, 4, 254, 1024, 256, 5}, {64, 48, 16, 1, 31, 128, 128, 3},
                            {64, 16, 32, 1, 31, 8, 8, 4},       {64, 40, 16, 1, 31, 64, 64, 1},
                            {9, 3, 16, 1, 0, 30, 22, 2},        {15, 2, 16, 3, 7, 50, 17, 1},
                            {7, 1, 16, 1, 6, 5, 11, 1},         {33, 5, 16, 5, 0, 101, 14, 7},
                            {1, 4, 16, 1, 0, 1, 1, 1},          {64, 3, 16, 1, 31, 16, 16, 9}};
    for (const auto& c : cases) {
        const int K = c[0], in = c[1], out = c[2], stride = c[3], pad = c[4], T = c[5], T_out = c[6], n = c[7];
        std::vector<float> w((size_t)K * in * out), x((size_t)T * n * in), y((size_t)T_out * n * out);
        for (float& v : w)
            v = normal(rng);
        for (float& v : x)
            v = normal(rng);
        for (int threads : {1, 3}) {
            core_cpu_fft_conv1d::FftConv1d conv;
            if (!conv.pack(w.data(), K, in, out, stride, pad, T, T_out, threads)) {
                printf("FAIL: K %d not packed\n", K);
                return 1;
            }
            using core_cpu_fft_conv1d::FftConv1d;
            const int B = FftConv1d::kColumns;
            std::vector<float> xb((size_t)FftConv1d::blocks(n, in) * T * B, 1.0f);
            std::vector<float> yb((size_t)FftConv1d::blocks(n, out) * T_out * B, NAN);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < n * in; i++)
                    xb[((size_t)(i / B) * T + t) * B + i % B] = x[(size_t)t * n * in + i];
            conv.run(xb.data(), n, yb.data(), work, threads);
            for (int t = 0; t < T_out; t++)
                for (int i = 0; i < n * out; i++)
                    y[(size_t)t * n * out + i] = yb[((size_t)(i / B) * T_out + t) * B + i % B];
            double error = 0.0, largest = 1e-3;
            for (int t = 0; t < T_out; t++)
                for (int s = 0; s < n; s++)
                    for (int o = 0; o < out; o++) {
                        double sum = 0.0;
                        for (int k = 0; k < K; k++) {
                            const int from = t * stride + k - pad;
                            for (int i = 0; from >= 0 && from < T && i < in; i++)
                                sum += (double)w[((size_t)o * in + i) * K + k] * x[((size_t)from * n + s) * in + i];
                        }
                        const double got = y[((size_t)t * n + s) * out + o];
                        error = std::max(error, got == got ? std::fabs(got - sum) : 1e9);
                        largest = std::max(largest, std::fabs(sum));
                    }
            worst = std::max(worst, error / largest);
            if (error / largest > 3e-6) {
                printf("FAIL: K %d in %d out %d stride %d T %d: error %g of %g\n", K, in, out, stride, T, error,
                       largest);
                return 1;
            }
        }
    }
    printf("PASS, largest error %.2g\n", worst);
    return 0;
}
