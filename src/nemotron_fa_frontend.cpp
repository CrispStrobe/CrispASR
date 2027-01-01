#include "nemotron_fa_frontend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <utility>

namespace nemotron_fa {
namespace {

constexpr int fft_size = 512;
constexpr int bins = 257;
constexpr int window_size = 400;
constexpr int hop = 160;
constexpr int features = 128;
constexpr int stack = 8;
constexpr float log_guard = 1.0f / 16777216.0f;

bool finite(const std::vector<float>& v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

using spectrum = std::array<std::complex<double>, fft_size>;

void fft(spectrum& buffer) {
    for (unsigned i = 1, j = 0; i < fft_size; ++i) {
        unsigned bit = fft_size >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j)
            std::swap(buffer[i], buffer[j]);
    }
    const double two_pi = 2.0 * std::acos(-1.0);
    for (int length = 2; length <= fft_size; length *= 2) {
        for (int j = 0; j < length / 2; ++j) {
            const auto w = std::polar(1.0, -two_pi * j / length);
            for (int i = j; i < fft_size; i += length) {
                const auto a = buffer[i];
                const auto b = w * buffer[i + length / 2];
                buffer[i] = a + b;
                buffer[i + length / 2] = a - b;
            }
        }
    }
}

} // namespace

bool frontend(const std::vector<float>& audio, const std::vector<float>& window, const std::vector<float>& filterbank,
              frontend_output& output) {
    output = {};
    if (audio.size() < hop || audio.size() > 16000u * 120u || window.size() != window_size ||
        filterbank.size() != features * bins || !finite(audio) || !finite(window) || !finite(filterbank) ||
        std::any_of(filterbank.begin(), filterbank.end(), [](float v) { return v < 0; }))
        return false;

    const int valid = (int)audio.size() / hop;
    const int frames = valid + 1;
    frontend_output result;
    result.frames = frames;
    result.valid_frames = valid;
    result.mel.assign((size_t)features * frames, 0.0f);
    result.normalized.assign((size_t)features * frames, 0.0f);

    std::vector<float> preemphasis(audio.size());
    preemphasis[0] = audio[0];
    for (size_t i = 1; i < audio.size(); ++i)
        preemphasis[i] = audio[i] - 0.97f * audio[i - 1];

    // torch.stft centers the 512-point transform with constant zero padding;
    // the 400-sample checkpoint Hann window is centered within each FFT.
    for (int t = 0; t < valid; ++t) {
        spectrum fft_buffer{};
        for (int k = 0; k < window_size; ++k) {
            const int sample = t * hop + k - window_size / 2;
            if (sample >= 0 && (size_t)sample < audio.size())
                fft_buffer[k + (fft_size - window_size) / 2] = preemphasis[sample] * window[k];
        }
        fft(fft_buffer);
        std::array<float, bins> power{};
        for (int k = 0; k < bins; ++k) {
            const float re = (float)fft_buffer[k].real();
            const float im = (float)fft_buffer[k].imag();
            const float magnitude = std::sqrt(re * re + im * im);
            power[k] = magnitude * magnitude;
        }
        for (int m = 0; m < features; ++m) {
            const float* weights = filterbank.data() + m * bins;
            double sum = 0;
            for (int k = 0; k < bins; ++k)
                sum += (double)weights[k] * power[k];
            result.mel[(size_t)m * frames + t] = std::log((float)sum + log_guard);
        }
    }

    // Original preprocessing returns log mel with no normalization. LiteASR
    // then normalizes each channel using only valid frames, not the padded one.
    for (int m = 0; m < features; ++m) {
        const float* source = result.mel.data() + (size_t)m * frames;
        float* dest = result.normalized.data() + (size_t)m * frames;
        double centered = 0;
        for (int t = 0; t < valid; ++t)
            centered += (double)source[t] - source[0];
        const float mean = source[0] + (float)(centered / valid);
        double square = 0;
        for (int t = 0; t < valid; ++t) {
            const double deviation = (double)source[t] - mean;
            square += deviation * deviation;
        }
        const float stddev = (valid > 1 ? (float)std::sqrt(square / (valid - 1)) : 0.0f) + 1e-5f;
        for (int t = 0; t < valid; ++t)
            dest[t] = (source[t] - mean) / stddev;
    }
    if (!finite(result.mel) || !finite(result.normalized))
        return false;
    output = std::move(result);
    return true;
}

bool stack_features(const frontend_output& input, int begin, int count, std::vector<float>& output) {
    output.clear();
    if (input.frames <= 0 || input.valid_frames <= 0 || input.valid_frames != input.frames - 1 ||
        input.normalized.size() != (size_t)features * input.frames || begin < 0 || count <= 0 || count > 3000 ||
        begin >= input.valid_frames || count > input.valid_frames - begin || !finite(input.normalized))
        return false;
    const size_t padded = (size_t)((count + stack - 1) / stack) * stack;
    output.assign(padded * features, 0.0f);
    for (int t = 0; t < count; ++t)
        for (int m = 0; m < features; ++m)
            output[(size_t)t * features + m] = input.normalized[(size_t)m * input.frames + begin + t];
    return true;
}

} // namespace nemotron_fa
