// SPDX-License-Identifier: MIT
// Standalone native Granite reference probe. No CrispASR symbols or ggml ABI.
#include <transcribe.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static int positive(const char *arg, int max) {
    std::size_t end = 0;
    const int value = std::stoi(arg, &end);
    if (arg[end] || value < 1 || value > max) {
        throw std::runtime_error("invalid positive integer");
    }
    return value;
}

static std::vector<float> read_pcm(const char *path) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto bytes = in.tellg();
    if (bytes <= 0 || bytes > 35 * 16000 * 4 || bytes % 4 != 0) {
        throw std::runtime_error("invalid PCM length");
    }
    in.seekg(0);
    std::vector<float> pcm(static_cast<std::size_t>(bytes) / 4);
    // Explicit little-endian decoding (the interchange format is f32le).
    for (auto &x : pcm) {
        unsigned char b[4];
        if (!in.read(reinterpret_cast<char *>(b), sizeof(b))) {
            throw std::runtime_error("truncated PCM");
        }
        const uint32_t bits = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
        std::memcpy(&x, &bits, sizeof(x));
        if (!std::isfinite(x) || x < -1 || x > 1) {
            throw std::runtime_error("invalid PCM value");
        }
    }
    return pcm;
}

static void hex_text(const char *p) {
    static constexpr char hex[] = "0123456789abcdef";
    if (!p) {
        throw std::runtime_error("null transcript");
    }
    for (const auto *u = reinterpret_cast<const unsigned char *>(p); *u; ++u) {
        std::cout << hex[*u >> 4] << hex[*u & 15];
    }
}

int main(int argc, char **argv) {
    try {
        if (argc < 5) {
            throw std::runtime_error("usage: probe MODEL THREADS REPEATS PCM [PCM ...]");
        }
        const int threads = positive(argv[2], 64);
        const int reps = positive(argv[3], 32);
        transcribe_model_load_params mp;
        transcribe_model_load_params_init(&mp);
        mp.backend = TRANSCRIBE_BACKEND_CPU;
        transcribe_model *raw_model = nullptr;
        const auto status = transcribe_model_load_file(argv[1], &mp, &raw_model);
        std::unique_ptr<transcribe_model, decltype(&transcribe_model_free)> model(raw_model, transcribe_model_free);
        if (status != TRANSCRIBE_OK || !model) {
            throw std::runtime_error("model load failed");
        }
        std::cerr << "architecture=" << transcribe_model_arch_string(model.get()) << " backend=" << transcribe_model_backend(model.get()) << "\n";
        if (std::string(transcribe_model_arch_string(model.get())) != "granite_speech5_ctc" ||
            std::string(transcribe_model_backend(model.get())) != "CPU") {
            throw std::runtime_error("unexpected architecture or backend");
        }
        transcribe_session_params sp;
        transcribe_session_params_init(&sp);
        sp.n_threads = threads;
        transcribe_session *raw_session = nullptr;
        const auto session_status = transcribe_session_init(model.get(), &sp, &raw_session);
        std::unique_ptr<transcribe_session, decltype(&transcribe_session_free)> session(raw_session, transcribe_session_free);
        if (session_status != TRANSCRIBE_OK || !session) {
            throw std::runtime_error("session init failed");
        }
        transcribe_run_params rp;
        transcribe_run_params_init(&rp);
        for (int i = 4; i < argc; ++i) {
            const auto pcm = read_pcm(argv[i]);
            for (int rep = 0; rep < reps; ++rep) {
                const auto begin = std::chrono::steady_clock::now();
                const auto result = transcribe_run(session.get(), pcm.data(), static_cast<int>(pcm.size()), &rp);
                const auto end = std::chrono::steady_clock::now();
                if (result != TRANSCRIBE_OK) {
                    throw std::runtime_error("inference failed");
                }
                std::cout << "SPEC_GRANITE\t" << i - 4 << '\t' << rep << '\t'
                          << std::setprecision(17) << std::chrono::duration<double, std::milli>(end - begin).count() << '\t';
                hex_text(transcribe_raw_text(session.get()));
                std::cout << '\n' << std::flush;
            }
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "spec-granite-native: " << e.what() << '\n';
        return 1;
    }
}
