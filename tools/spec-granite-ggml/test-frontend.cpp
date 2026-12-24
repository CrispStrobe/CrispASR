// SPDX-License-Identifier: MIT
#include "frontend.h"
#include "granite.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

static void check(bool passed) {
    if (!passed)
        throw std::runtime_error("Granite frontend assertion failed");
}

int main() {
    const std::vector<float> filters(80 * 257, 1.0f), window(400, 1.0f);
    auto run = [&](const std::vector<float>& audio, int threads) {
        return granite5::frontend(audio, filters.data(), window.data(), threads);
    };
    auto reject = [&](std::vector<float> audio, int threads) {
        try {
            run(audio, threads);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error("invalid input accepted");
    };
    std::vector<float> pcm(1120);
    const auto silence = run(pcm, 1);
    check(silence.size() == 4 * 320);
    for (size_t i = 0; i < silence.size(); ++i)
        check(silence[i] == ((i / 80) % 2 ? 0.0f : -1.5f));
    reject(std::vector<float>(1119), 1);
    reject(pcm, 0);
    reject(pcm, 65);
    pcm[0] = 1.01f;
    reject(pcm, 1);
    pcm[0] = std::numeric_limits<float>::quiet_NaN();
    reject(pcm, 1);

    for (int n : {1120, 1121, 1280, 1281, 1440, 1441, 17120, 17121}) {
        pcm.resize(n);
        for (int i = 0; i < n; ++i)
            pcm[i] = std::sin(i * 0.02f);
        const auto features = run(pcm, 4);
        check(features == run(pcm, 1));
        const int rows = 2 * ((n / 160 + 1) / 2);
        check(features.size() == size_t(rows) * 160);
        for (int t = 0; t < rows; ++t) {
            const int a = t > 0 ? t - 1 : 0, b = t + 1 < rows ? t + 1 : t;
            check(features[160 * t + 80] == 0.5f * (features[160 * b] - features[160 * a]));
        }
    }
    check(!granite5_open(nullptr, 1));
    check(!granite5_open("missing.gguf", 4));
    check(!granite5_transcribe(nullptr, pcm.data(), int(pcm.size())));
    granite5_close(nullptr);
}
