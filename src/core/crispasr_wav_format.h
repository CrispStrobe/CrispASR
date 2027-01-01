// core/crispasr_wav_format.h — CRVS05 edit-ready sample-format path
// (PCM16 default + opt-in 24-bit PCM RIFF & 32-bit IEEE float WAV).
//
// Zero external dependencies beyond C++17 standard headers.
// Preserves existing PCM16 defaults while providing exact byte-count estimates,
// deterministic peak/clipping/silence/finite-sample diagnostics (no content
// logging), and RIFF WAV encoding for PCM16, PCM24, and IEEE Float32.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace core_wav_fmt {

enum class WavSampleFormat {
    Pcm16 = 0,   // default RIFF PCM 16-bit signed LE (wFormatTag = 1)
    Pcm24 = 1,   // edit-ready RIFF PCM 24-bit signed LE (wFormatTag = 1)
    Float32 = 2, // edit-ready RIFF IEEE 754 float32 LE (wFormatTag = 3)
};

inline const char* wav_format_name(WavSampleFormat fmt) {
    switch (fmt) {
    case WavSampleFormat::Pcm16:
        return "pcm16";
    case WavSampleFormat::Pcm24:
        return "pcm24";
    case WavSampleFormat::Float32:
        return "f32";
    }
    return "pcm16";
}

inline bool parse_wav_format(const std::string& s, WavSampleFormat& out) {
    if (s == "pcm16" || s == "s16" || s == "16") {
        out = WavSampleFormat::Pcm16;
        return true;
    }
    if (s == "pcm24" || s == "s24" || s == "24") {
        out = WavSampleFormat::Pcm24;
        return true;
    }
    if (s == "f32" || s == "float32" || s == "32f" || s == "float") {
        out = WavSampleFormat::Float32;
        return true;
    }
    return false;
}

inline uint16_t wav_bits_per_sample(WavSampleFormat fmt) {
    switch (fmt) {
    case WavSampleFormat::Pcm16:
        return 16;
    case WavSampleFormat::Pcm24:
        return 24;
    case WavSampleFormat::Float32:
        return 32;
    }
    return 16;
}

inline uint16_t wav_format_tag(WavSampleFormat fmt) {
    return (fmt == WavSampleFormat::Float32) ? 3u : 1u;
}

// Exact RIFF WAV byte count (44-byte header + sample payload + RIFF word pad).
// Saturate on uint64_t overflow so size checks cannot accept a wrapped estimate.
inline uint64_t estimate_wav_bytes(uint64_t n_frames, uint16_t n_channels, WavSampleFormat fmt) {
    const uint64_t frame_bytes = (uint64_t)n_channels * (wav_bits_per_sample(fmt) / 8);
    const uint64_t max_bytes = std::numeric_limits<uint64_t>::max();
    if (frame_bytes != 0 && n_frames > (max_bytes - 45u) / frame_bytes)
        return max_bytes;
    const uint64_t data_bytes = n_frames * frame_bytes;
    return 44u + data_bytes + (data_bytes & 1u);
}

struct PcmDiagnostics {
    double peak_abs = 0.0;
    double rms_dbfs = -120.0;
    size_t clipped_samples = 0;
    size_t non_finite_samples = 0;
    bool is_silent = true;
};

inline PcmDiagnostics analyze_pcm_diagnostics(const float* samples, size_t n_samples) {
    PcmDiagnostics d;
    if (!samples || n_samples == 0)
        return d;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        const float v = samples[i];
        if (std::isnan(v) || std::isinf(v)) {
            ++d.non_finite_samples;
            continue;
        }
        const double av = std::fabs((double)v);
        if (av > d.peak_abs)
            d.peak_abs = av;
        if (av > 1.0)
            ++d.clipped_samples;
        sum_sq += (double)v * (double)v;
    }
    d.rms_dbfs = 10.0 * std::log10(std::max(sum_sq / (double)n_samples, 1e-12));
    d.is_silent = (d.peak_abs < 1e-6);
    return d;
}

inline void write_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back((uint8_t)(v & 0xFFu));
    buf.push_back((uint8_t)((v >> 8) & 0xFFu));
}

inline void write_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back((uint8_t)(v & 0xFFu));
    buf.push_back((uint8_t)((v >> 8) & 0xFFu));
    buf.push_back((uint8_t)((v >> 16) & 0xFFu));
    buf.push_back((uint8_t)((v >> 24) & 0xFFu));
}

// Encode interleaved float32 PCM (`n_frames * n_channels`) into canonical RIFF WAV bytes.
// Returns empty vector on invalid params, RIFF >4 GiB overflow, or non-finite samples when `strict_finite` is true.
inline std::vector<uint8_t> encode_wav_bytes(const float* samples, size_t n_frames, uint32_t sample_rate,
                                             uint16_t n_channels, WavSampleFormat fmt = WavSampleFormat::Pcm16,
                                             bool strict_finite = false) {
    if (!samples || n_frames == 0 || sample_rate == 0 || n_channels == 0)
        return {};
    const uint64_t total_bytes = estimate_wav_bytes((uint64_t)n_frames, n_channels, fmt);
    if (total_bytes > 0xFFFFFFFFull)
        return {};

    const uint16_t bits = wav_bits_per_sample(fmt);
    const uint16_t bytes_per_sample = (uint16_t)(bits / 8);
    const uint32_t frame_bytes = (uint32_t)n_channels * bytes_per_sample;
    if (frame_bytes > std::numeric_limits<uint16_t>::max() ||
        sample_rate > std::numeric_limits<uint32_t>::max() / frame_bytes)
        return {};
    const uint16_t block_align = (uint16_t)frame_bytes;
    const uint32_t byte_rate = sample_rate * (uint32_t)block_align;
    // The chunk size excludes padding; the outer RIFF size includes it.
    const uint32_t data_bytes = (uint32_t)((uint64_t)n_frames * frame_bytes);
    const uint32_t riff_size = (uint32_t)(total_bytes - 8u);

    std::vector<uint8_t> out;
    out.reserve((size_t)total_bytes);

    // RIFF header
    out.insert(out.end(), {'R', 'I', 'F', 'F'});
    write_u32_le(out, riff_size);
    out.insert(out.end(), {'W', 'A', 'V', 'E'});

    // fmt chunk
    out.insert(out.end(), {'f', 'm', 't', ' '});
    write_u32_le(out, 16u);
    write_u16_le(out, wav_format_tag(fmt));
    write_u16_le(out, n_channels);
    write_u32_le(out, sample_rate);
    write_u32_le(out, byte_rate);
    write_u16_le(out, block_align);
    write_u16_le(out, bits);

    // data chunk
    out.insert(out.end(), {'d', 'a', 't', 'a'});
    write_u32_le(out, data_bytes);

    const size_t n_total = n_frames * (size_t)n_channels;
    for (size_t i = 0; i < n_total; ++i) {
        float v = samples[i];
        if (std::isnan(v) || std::isinf(v)) {
            if (strict_finite)
                return {};
            v = 0.0f;
        }
        if (fmt == WavSampleFormat::Pcm16) {
            const float c = std::max(-1.0f, std::min(1.0f, v));
            const int32_t q = (int32_t)std::lrint((double)c * 32767.0);
            const int16_t s16 = (int16_t)std::max<int32_t>(-32768, std::min<int32_t>(32767, q));
            write_u16_le(out, (uint16_t)s16);
        } else if (fmt == WavSampleFormat::Pcm24) {
            const float c = std::max(-1.0f, std::min(1.0f, v));
            const int32_t q = (int32_t)std::llround((double)c * 8388607.0);
            const int32_t s24 = std::max<int32_t>(-8388608, std::min<int32_t>(8388607, q));
            out.push_back((uint8_t)(s24 & 0xFF));
            out.push_back((uint8_t)((s24 >> 8) & 0xFF));
            out.push_back((uint8_t)((s24 >> 16) & 0xFF));
        } else {
            uint32_t bits32 = 0;
            std::memcpy(&bits32, &v, sizeof(float));
            write_u32_le(out, bits32);
        }
    }
    if (data_bytes & 1u)
        out.push_back(0);
    return out;
}

inline bool write_wav_file(const std::string& path, const float* samples, size_t n_frames, uint32_t sample_rate,
                           uint16_t n_channels, WavSampleFormat fmt = WavSampleFormat::Pcm16,
                           bool strict_finite = false) {
    const auto bytes = encode_wav_bytes(samples, n_frames, sample_rate, n_channels, fmt, strict_finite);
    if (bytes.empty())
        return false;
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs)
        return false;
    ofs.write((const char*)bytes.data(), (std::streamsize)bytes.size());
    return ofs.good();
}

} // namespace core_wav_fmt
