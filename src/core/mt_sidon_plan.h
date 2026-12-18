// mt_sidon_plan.h — MT-Sidon's speaker selection and long-recording timeline (#675).
//
// Model-free part of sidon/mtsidon/infer.py and model/mtsidon/speaker_kernel.py
// (github.com/sarulab-speech/Sidon, MIT): diarizer probabilities -> the speakers
// to restore and their activities, the 30 s window plan, and the join of the
// windows' latents into one timeline per speaker. Header-only so that the rules
// are unit-tested without a model.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mt_sidon_plan {

constexpr int k_frames_per_second = 50; // encoder frames, 20 ms
constexpr int k_hop = 480;              // 24 kHz samples per encoder frame
constexpr int k_sample_rate = 24000;
constexpr float k_min_speech_s = 1.0f;
constexpr int k_max_speakers = 4;
constexpr float k_window_s = 30.0f;

// One row per speaker channel, at 20 ms.
using Activity = std::vector<std::vector<float>>;

struct Speaker {
    int channel = 0;
    float seconds = 0.0f;          // activity above 0.5
    std::vector<float> target;     // [frames]
    std::vector<float> background; // [frames], maximum over every other channel
};

// [t10][n_spk] probabilities at 10 ms -> [n_spk][t20], averaged in pairs.
inline Activity at_frames(const float* probs, int t10, int n_spk) {
    const bool pairs = t10 >= 2;
    const int t20 = pairs ? t10 / 2 : t10;
    Activity out((size_t)n_spk, std::vector<float>((size_t)std::max(0, t20)));
    for (int s = 0; s < n_spk; s++)
        for (int t = 0; t < t20; t++)
            out[s][t] = pairs ? 0.5f * (probs[(size_t)(2 * t) * n_spk + s] + probs[(size_t)(2 * t + 1) * n_spk + s])
                              : probs[(size_t)t * n_spk + s];
    return out;
}

// Cropped, or padded with the last value.
inline std::vector<float> fit_frames(const std::vector<float>& a, int frames) {
    std::vector<float> out(a.begin(), a.begin() + std::min<std::ptrdiff_t>((std::ptrdiff_t)a.size(), frames));
    out.resize((size_t)frames, a.empty() ? 0.0f : a.back());
    return out;
}

inline int onset(const std::vector<float>& a) {
    for (size_t t = 0; t < a.size(); t++)
        if (a[t] > 0.5f)
            return (int)t;
    return (int)a.size();
}

inline float active_seconds(const std::vector<float>& a) {
    int n = 0;
    for (float v : a)
        n += v > 0.5f;
    return (float)n / k_frames_per_second;
}

inline double total(const std::vector<float>& a) {
    double s = 0.0;
    for (float v : a)
        s += v;
    return s;
}

// Keep the `limit` most active channels, in order of their first active frame.
inline void keep_most_active(const Activity& act, std::vector<int>& channels, int limit) {
    if ((int)channels.size() > limit) {
        std::stable_sort(channels.begin(), channels.end(), [&](int a, int b) { return total(act[a]) > total(act[b]); });
        channels.resize((size_t)std::max(0, limit));
        std::sort(channels.begin(), channels.end());
    }
    std::stable_sort(channels.begin(), channels.end(), [&](int a, int b) { return onset(act[a]) < onset(act[b]); });
}

inline std::vector<Speaker> make_speakers(const Activity& act, const std::vector<int>& channels, int frames) {
    std::vector<Speaker> out;
    for (int c : channels) {
        Speaker s;
        s.channel = c;
        s.seconds = active_seconds(act[c]);
        std::vector<float> rest(act[c].size(), 0.0f);
        for (size_t o = 0; o < act.size(); o++)
            if ((int)o != c)
                for (size_t t = 0; t < rest.size(); t++)
                    rest[t] = std::max(rest[t], act[o][t]);
        s.target = fit_frames(act[c], frames);
        s.background = fit_frames(rest, frames);
        out.push_back(std::move(s));
    }
    return out;
}

// Speakers with more than one second of activity above 0.5, at most `limit`.
// Upstream selects at >= 1 s and then drops scores of exactly 0.5, which is the
// same as > 1 s after the limit was applied.
inline std::vector<Speaker> detected(const Activity& act, int frames, int limit = k_max_speakers) {
    std::vector<int> found;
    for (size_t c = 0; c < act.size(); c++)
        if (active_seconds(act[c]) >= k_min_speech_s)
            found.push_back((int)c);
    keep_most_active(act, found, limit);
    std::vector<Speaker> out = make_speakers(act, found, frames);
    out.erase(std::remove_if(out.begin(), out.end(), [](const Speaker& s) { return !(s.seconds > k_min_speech_s); }),
              out.end());
    return out;
}

// A known speaker count: the `n` most active channels whatever their speech.
inline std::vector<Speaker> most_active(const Activity& act, int frames, int n) {
    std::vector<int> all(act.size());
    for (size_t c = 0; c < act.size(); c++)
        all[c] = (int)c;
    keep_most_active(act, all, n);
    return make_speakers(act, all, frames);
}

// Window starts in 20 ms frames; the last window ends at the recording's end.
inline std::vector<int> plan_windows(int total_frames, int window, int hop) {
    if (total_frames <= window)
        return {0};
    std::vector<int> starts;
    for (int s = 0; s < total_frames - window; s += hop)
        starts.push_back(s);
    if (total_frames - window > starts.back())
        starts.push_back(total_frames - window);
    return starts;
}

struct Window {
    int start = 0;                           // frames
    int frames = 0;                          // frames of this window's latents
    std::vector<int> channels;               // speakers restored here
    std::vector<std::vector<float>> latents; // per channel [frames][dim]
};

// One channel's latents over the whole recording [frames][dim]. A frame comes
// from the window that owns it (overlaps split at their middle), else from any
// window that restored the channel there, else it is the silence latent.
inline std::vector<float> join(const std::vector<Window>& windows, int channel, int frames, int dim,
                               const std::vector<float>& silence) {
    std::vector<float> z((size_t)frames * dim);
    std::vector<char> have((size_t)frames, 0), owned((size_t)frames, 0);
    int window_frames = 0;
    for (const Window& w : windows)
        if (!w.channels.empty())
            window_frames = std::max(window_frames, w.frames);
    for (size_t k = 0; k < windows.size(); k++) {
        const Window& w = windows[k];
        const auto it = std::find(w.channels.begin(), w.channels.end(), channel);
        if (it == w.channels.end())
            continue;
        const std::vector<float>& row = w.latents[(size_t)(it - w.channels.begin())];
        const int lo = k == 0 ? 0 : (w.start + windows[k - 1].start + window_frames) / 2;
        const int hi = k + 1 == windows.size() ? frames : (windows[k + 1].start + w.start + window_frames) / 2;
        for (int t = 0; t < w.frames; t++) {
            const int f = w.start + t;
            if (f < 0 || f >= frames)
                continue;
            const bool own = f >= lo && f < hi;
            if (own || (!owned[f] && !have[f]))
                std::copy(row.begin() + (std::ptrdiff_t)t * dim, row.begin() + (std::ptrdiff_t)(t + 1) * dim,
                          z.begin() + (std::ptrdiff_t)f * dim);
            if (own)
                owned[f] = 1;
            have[f] = 1;
        }
    }
    for (int f = 0; f < frames; f++)
        if (!have[f])
            std::copy(silence.begin(), silence.begin() + dim, z.begin() + (std::ptrdiff_t)f * dim);
    return z;
}

// Scale all tracks of one recording by one shared gain so their sum has the
// RMS level of the raw input mixture (upstream --match-input-level).
inline void match_mixture_level(std::vector<std::vector<float>>& tracks,
                                const std::vector<float>& mixture) {
    if (tracks.empty() || mixture.empty() || tracks[0].empty())
        return;
    const size_t length = std::min(tracks[0].size(), mixture.size());
    if (length == 0)
        return;
    double sum_sq = 0.0;
    for (size_t i = 0; i < length; i++) {
        double s = 0.0;
        for (const auto& track : tracks)
            s += track[i];
        sum_sq += s * s;
    }
    double ref_sq = 0.0;
    for (size_t i = 0; i < length; i++)
        ref_sq += (double)mixture[i] * (double)mixture[i];
    const double out_rms = std::sqrt(sum_sq / (double)length);
    const double reference_rms = std::sqrt(ref_sq / (double)length);
    if (!std::isfinite(out_rms) || !std::isfinite(reference_rms) || out_rms <= 0.0 ||
        reference_rms <= 0.0)
        return;
    const float gain = (float)(reference_rms / out_rms);
    for (auto& track : tracks)
        for (float& v : track)
            v *= gain;
}

// Peak to 0.9, as upstream's prepare(); silence stays as it is.
inline void scale_peak(std::vector<float>& x) {
    float peak = 0.0f;
    for (float v : x)
        peak = std::max(peak, std::fabs(v));
    if (peak > 0.0f)
        for (float& v : x)
            v = v / peak * 0.9f;
}

} // namespace mt_sidon_plan
