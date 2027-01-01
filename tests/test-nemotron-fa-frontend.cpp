#include "nemotron_fa_frontend.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <vector>

static bool load(const char* path, std::vector<float>& data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        return false;
    const auto length = file.tellg();
    if (length <= 0 || length % sizeof(float) != 0)
        return false;
    data.resize((size_t)length / sizeof(float));
    file.seekg(0);
    return (bool)file.read(reinterpret_cast<char*>(data.data()), length);
}

static bool save(const char* path, const std::vector<float>& data) {
    std::ofstream file(path, std::ios::binary);
    return (bool)file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
}

int main(int argc, char** argv) {
    if (argc == 7) {
        // Real parity probe: checked file sizes and shape by the Python driver.
        std::vector<float> audio, window, bank, stacked;
        nemotron_fa::frontend_output out;
        if (!load(argv[1], audio) || !load(argv[2], window) || !load(argv[3], bank) ||
            !nemotron_fa::frontend(audio, window, bank, out) ||
            !nemotron_fa::stack_features(out, 0, out.valid_frames, stacked) || !save(argv[4], out.mel) ||
            !save(argv[5], out.normalized) || !save(argv[6], stacked))
            return 1;
        std::printf("frames=%d valid=%d\n", out.frames, out.valid_frames);
        return 0;
    }
    if (argc != 1)
        return 2;
    std::vector<float> audio(1600, 0.0f), window(400, 1.0f), bank(128 * 257, 1.0f), stacked;
    nemotron_fa::frontend_output out;
    if (!nemotron_fa::frontend(audio, window, bank, out) || out.frames != 11 || out.valid_frames != 10)
        return 3;
    const float silence = std::log(1.0f / 16777216.0f);
    for (int i = 0; i < 128; ++i) {
        for (int t = 0; t < 10; ++t)
            if (std::abs(out.mel[i * 11 + t] - silence) > 1e-6f || out.normalized[i * 11 + t] != 0)
                return 4;
        if (out.mel[i * 11 + 10] != 0 || out.normalized[i * 11 + 10] != 0)
            return 5;
    }
    for (int m = 0; m < 128; ++m)
        for (int t = 0; t < 10; ++t)
            out.normalized[m * 11 + t] = (float)(t * 128 + m);
    if (!nemotron_fa::stack_features(out, 0, 10, stacked) || stacked.size() != 16 * 128)
        return 6;
    for (int i = 0; i < 16 * 128; ++i)
        if (stacked[i] != (i < 10 * 128 ? (float)i : 0.0f))
            return 7;
    if (nemotron_fa::stack_features(out, 5, 6, stacked))
        return 8;
    audio[0] = std::numeric_limits<float>::quiet_NaN();
    if (nemotron_fa::frontend(audio, window, bank, out))
        return 9;
    return 0;
}
