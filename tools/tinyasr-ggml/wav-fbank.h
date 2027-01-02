#pragma once

#include "core/kaldi_fbank.h"
#include "core/wav_reader.h"

#include <stdexcept>

inline std::vector<float> tinyasr_wav_fbank(const char* path, int expected_frames) {
    if (expected_frames < 9 || expected_frames > 1500)
        throw std::invalid_argument("expected a bounded TinyASR fbank clip");
    std::vector<float> pcm;
    int sample_rate = 0;
    if (!crispasr::core::read_wav_mono_pcm16(path, pcm, sample_rate) || sample_rate != 16000 || pcm.empty() ||
        pcm.size() > size_t(expected_frames) * 160 + 79)
        throw std::invalid_argument("expected a bounded 16 kHz PCM16 WAV");
    core_kaldi::FbankParams params;
    params.high_freq = -400.0f;
    params.snip_edges = false;
    int frames = 0;
    auto features = core_kaldi::compute_fbank(pcm.data(), static_cast<int>(pcm.size()), params, frames);
    if (frames != expected_frames || features.size() != size_t(expected_frames) * 80)
        throw std::invalid_argument("WAV does not match reference frame count");
    return features;
}
