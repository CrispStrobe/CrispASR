#include "core/gpu_backend_pref.h"
#include "core/wav_reader.h"
#include "parakeet.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

using Context = std::unique_ptr<parakeet_context, decltype(&parakeet_free)>;
using FloatBuffer = std::unique_ptr<float, decltype(&std::free)>;

struct EncoderOutput {
    FloatBuffer values{nullptr, std::free};
    int frames = 0;
    int width = 0;
};

struct Parity {
    double cosine;
    double relative_l2;
};

static bool compare(const EncoderOutput& cpu, const EncoderOutput& candidate, Parity& parity) {
    if (!cpu.values || !candidate.values || cpu.frames <= 0 || cpu.width <= 0 ||
        cpu.frames != candidate.frames || cpu.width != candidate.width) {
        return false;
    }

    double dot = 0, cpu_squared = 0, candidate_squared = 0, error_squared = 0;
    const size_t count = static_cast<size_t>(cpu.frames) * cpu.width;
    for (size_t i = 0; i < count; ++i) {
        const double a = cpu.values.get()[i];
        const double b = candidate.values.get()[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            return false;
        }
        const double error = a - b;
        dot += a * b;
        cpu_squared += a * a;
        candidate_squared += b * b;
        error_squared += error * error;
    }
    if (cpu_squared == 0 || candidate_squared == 0) {
        return false;
    }

    parity = {dot / std::sqrt(cpu_squared * candidate_squared), std::sqrt(error_squared / cpu_squared)};
    return true;
}

static bool within_tolerance(const Parity& parity) {
    // Cosine alone would accept a silently rescaled tensor.
    return parity.cosine >= 0.999 && parity.relative_l2 <= 0.05;
}

static bool comparator_self_test() {
    EncoderOutput cpu, candidate;
    cpu.frames = candidate.frames = 1;
    cpu.width = candidate.width = 2;
    cpu.values.reset(static_cast<float*>(std::malloc(2 * sizeof(float))));
    candidate.values.reset(static_cast<float*>(std::malloc(2 * sizeof(float))));
    if (!cpu.values || !candidate.values) {
        return false;
    }
    cpu.values.get()[0] = candidate.values.get()[0] = 3.0f;
    cpu.values.get()[1] = candidate.values.get()[1] = -4.0f;
    Parity parity{};
    if (!compare(cpu, candidate, parity) || !within_tolerance(parity)) {
        return false;
    }
    candidate.values.get()[0] = 6.0f;
    candidate.values.get()[1] = -8.0f;
    if (!compare(cpu, candidate, parity) || parity.relative_l2 != 1.0 || within_tolerance(parity)) {
        return false;
    }
    candidate.values.get()[0] = 0.0f;
    candidate.values.get()[1] = 0.0f;
    if (compare(cpu, candidate, parity)) {
        return false;
    }
    candidate.values.get()[0] = std::numeric_limits<float>::infinity();
    if (compare(cpu, candidate, parity)) {
        return false;
    }
    candidate.values.get()[0] = 3.0f;
    candidate.values.get()[1] = -4.0f;
    candidate.frames = 2;
    return !compare(cpu, candidate, parity);
}

static EncoderOutput encode(parakeet_context* ctx, const float* mel, int mels, int mel_frames) {
    EncoderOutput result;
    result.values.reset(parakeet_run_encoder(ctx, mel, mels, mel_frames, &result.frames, &result.width));
    return result;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--self-test") == 0) {
        if (comparator_self_test()) {
            std::puts("Compact Redux encoder comparator passed");
            return 0;
        }
        std::fputs("Compact Redux encoder comparator failed\n", stderr);
        return 1;
    }
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <audio.wav> <backend>\n", argv[0]);
        return 2;
    }

    std::vector<float> pcm;
    int sample_rate = 0;
    if (!crispasr::core::read_wav_mono_pcm16(argv[2], pcm, sample_rate) ||
        sample_rate != 16000 || pcm.empty() || pcm.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        std::fputs("Could not read a 16 kHz PCM16 WAV for encoder comparison\n", stderr);
        return 1;
    }

    auto params = parakeet_context_default_params();
    params.n_threads = 4;
    params.use_gpu = false;
    Context cpu(parakeet_init_from_file(argv[1], params), parakeet_free);
    if (!cpu) {
        return 1;
    }
    int mels = 0, mel_frames = 0;
    const FloatBuffer mel(parakeet_compute_mel(cpu.get(), pcm.data(), static_cast<int>(pcm.size()), &mels, &mel_frames),
                          std::free);
    if (!mel) {
        return 1;
    }
    const auto reference = encode(cpu.get(), mel.get(), mels, mel_frames);
    if (!reference.values) {
        return 1;
    }
    cpu.reset();

    // The wrapper checks placement only after this marker, so the CPU reference cannot satisfy candidate fallback.
    std::fputs("encoder-parity: candidate\n", stderr);
    crispasr_set_gpu_backend_pref(argv[3]);
    params.use_gpu = std::strcmp(argv[3], "cpu") != 0;
    const Context candidate(parakeet_init_from_file(argv[1], params), parakeet_free);
    if (!candidate) {
        return 1;
    }
    const auto output = encode(candidate.get(), mel.get(), mels, mel_frames);
    Parity parity{};
    if (!compare(reference, output, parity)) {
        std::fputs("Encoder comparison requires matching, finite, nonzero outputs\n", stderr);
        return 1;
    }
    std::printf("encoder-parity: frames=%d width=%d cosine=%.9f relative_l2=%.9f\n",
                reference.frames, reference.width, parity.cosine, parity.relative_l2);
    return within_tolerance(parity) ? 0 : 1;
}
