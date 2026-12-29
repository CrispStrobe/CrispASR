// SPDX-License-Identifier: MIT
#include "depthwise.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <memory>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

static void check(int channels, int frames, int stride, int threads, bool benchmark = false) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({64 * 1024 * 1024, nullptr, false}), ggml_free);
    CHECK(ctx);
    auto* w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 7, 1, channels);
    auto* x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, channels, frames);
    auto* weights = static_cast<float*>(w->data);
    auto* input = static_cast<float*>(x->data);
    for (int i = 0; i < 7 * channels; ++i)
        weights[i] = std::sin(i * 0.21f) * 0.83f;
    for (int i = 0; i < frames * channels; ++i)
        input[i] = std::cos(i * 0.031f) * 0.92f;
    auto* legacy = granite5::depthwise(ctx.get(), w, x, stride, false);
    auto* direct = granite5::depthwise(ctx.get(), w, x, stride, true);
    ggml_cgraph* graphs[2];
    ggml_cplan plans[2];
    std::vector<uint8_t> work[2];
    int graph_index = 0;
    for (auto* y : {legacy, direct}) {
        CHECK(y->ne[0] == channels && y->ne[1] == frames / stride);
        CHECK(y->nb[0] == sizeof(float) && y->nb[1] == channels * sizeof(float));
        auto* graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, y);
        graphs[graph_index] = graph;
        plans[graph_index] = ggml_graph_plan(graph, threads, nullptr);
        work[graph_index].resize(plans[graph_index].work_size);
        plans[graph_index].work_data = work[graph_index].data();
        CHECK(ggml_graph_compute(graph, &plans[graph_index]) == GGML_STATUS_SUCCESS);
        ++graph_index;
        for (int t = 0; t < frames / stride; ++t)
            for (int c = 0; c < channels; ++c) {
                double ref = 0;
                for (int k = 0; k < 7; ++k) {
                    const int at = t * stride + k - 3;
                    if (at >= 0 && at < frames)
                        ref += double(input[at * channels + c]) * weights[c * 7 + k];
                }
                CHECK(std::abs(static_cast<float*>(y->data)[t * channels + c] - ref) < 2e-6);
            }
    }
    if (benchmark) {
        using Clock = std::chrono::steady_clock;
        std::vector<double> elapsed[2], ratio;
        for (int i = 0; i < 13; ++i) {
            double ms[2];
            for (int j = 0; j < 2; ++j) {
                int k = (i + j) % 2;
                const auto start = Clock::now();
                CHECK(ggml_graph_compute(graphs[k], &plans[k]) == GGML_STATUS_SUCCESS);
                ms[k] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
            if (i >= 2) {
                for (int k = 0; k < 2; ++k)
                    elapsed[k].push_back(ms[k]);
                ratio.push_back(ms[0] / ms[1]);
            }
        }
        auto median = [](std::vector<double>& x) {
            std::sort(x.begin(), x.end());
            return x[x.size() / 2];
        };
        std::printf("DW_BENCH\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\n",
                    channels, frames, stride, median(elapsed[0]), median(elapsed[1]), median(ratio));
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--benchmark") == 0) {
        for (int frames : {32, 64, 128, 256, 512})
            for (int stride : {1, 2})
                check(2048, frames, stride, 4, true);
        return 0;
    }
    CHECK(argc == 1);
    int cases = 0;
    for (int channels : {8, 24, 64, 2048})
        for (int frames : {1, 2, 3, 4, 7, 31, 128, 129})
            for (int stride : {1, 2})
                if (frames >= stride)
                    for (int threads : {1, 4}) {
                        check(channels, frames, stride, threads);
                        ++cases;
                    }
    std::printf("%d depthwise shape/thread cases matched the independent double reference\n", cases);
}
