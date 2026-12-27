// The convolution tiles of core/cpu_packed_conv1d.h in the browser build against its plain loop: the same bits, for
// every leftover number of frames and channel blocks, at the edges, and in parts. Run by tests/wasm-ci.sh.

#include "core/cpu_grouped_conv1d.h"
#include "core/cpu_packed_conv1d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace core_cpu_conv1d;

int main() {
    if (conv_isa() != Isa::wasm) {
        printf("no tiles: built without -msimd128\n");
        return 1;
    }
    int cases = 0, failed = 0;
    for (int kernel : {1, 3, 7})
        for (int dilation : {1, 5})
            for (int c_in : {1, 5, 16})
                for (int c_out : {4, 8, 12, 16, 20, 24})
                    for (int frames : {1, 2, 3, 4, 5, 9, 40}) {
                        std::vector<float> weights((size_t)kernel * c_in * c_out), bias((size_t)c_out);
                        std::vector<float> x((size_t)c_in * frames), y[2];
                        for (size_t i = 0; i < weights.size(); i++)
                            weights[i] = std::sin(1.7f * i + 0.3f);
                        for (size_t i = 0; i < bias.size(); i++)
                            bias[i] = 0.1f * i;
                        for (size_t i = 0; i < x.size(); i++)
                            x[i] = std::cos(0.9f * i);
                        const Isa isas[] = {Isa::scalar, Isa::wasm};
                        for (int i = 0; i < 2; i++) {
                            PackedConv1d conv;
                            const int pad = (kernel - 1) * dilation / 2;
                            // the tiles are what a caller gets who does not ask for anything
                            const bool ok =
                                i ? conv.reset(weights.data(), bias.data(), kernel, c_in, c_out, dilation, pad)
                                  : conv.reset(weights.data(), bias.data(), kernel, c_in, c_out, dilation, pad,
                                               Isa::scalar);
                            failed += !ok || conv.isa != isas[i];
                            y[i].assign((size_t)c_out * frames, -1.0f);
                            const int cut = frames / 3; // as two threads would
                            conv.run_rows(x.data(), y[i].data(), frames, 0, cut);
                            conv.run_rows(x.data(), y[i].data(), frames, cut, frames);
                        }
                        cases++;
                        if (std::memcmp(y[0].data(), y[1].data(), y[0].size() * sizeof(float)) != 0) {
                            if (failed++ < 5)
                                printf("K %d d %d C %d->%d T %d differs\n", kernel, dilation, c_in, c_out, frames);
                        }
                    }
    // In groups, as in wav2vec 2.0, and asking for more threads than this build has
    for (int groups : {1, 4, 16}) {
        const int C = 64, G = C / groups, K = 5, T = 20, left = 2;
        std::vector<float> weights((size_t)C * G * K), x((size_t)T * C), y(x.size());
        for (size_t i = 0; i < weights.size(); i++)
            weights[i] = std::sin(1.7f * i + 0.3f);
        for (size_t i = 0; i < x.size(); i++)
            x[i] = std::cos(0.9f * i);
        PackedGroupedConv1d conv;
        cases++;
        if (!conv.reset(weights.data(), nullptr, K, C, groups, left, 3)) {
            printf("%d groups: no tiles\n", groups);
            failed++;
            continue;
        }
        conv.run_rows(x.data(), y.data(), T, 0, T);
        float worst = 0;
        for (int t = 0; t < T; t++)
            for (int c = 0; c < C; c++) {
                double want = 0;
                for (int i = 0; i < G; i++)
                    for (int k = 0; k < K; k++)
                        if (const int from = t + k - left; from >= 0 && from < T)
                            want += (double)x[(size_t)from * C + c / G * G + i] * weights[((size_t)c * G + i) * K + k];
                worst = std::max(worst, std::fabs(y[(size_t)t * C + c] - (float)want));
            }
        if (!(worst < 1e-3f)) {
            printf("%d groups differ by %g\n", groups, worst);
            failed++;
        }
    }
    printf("%d convolutions, %d failed\n", cases, failed);
    return failed != 0;
}
