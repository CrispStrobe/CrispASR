// core/crispasr_vt05_speaker_cache.h — VT05 speaker consistency comparator,
// identity-keyed reference conditioning cache, and native DSP click-free joins
// (`crispasr.vt05.v1`).
//
// Zero external dependencies beyond C++17 standard headers.
// Design invariants:
//   - Speaker similarity check is optional (off by default) and strictly
//     operates on authorized reference embeddings (never bypasses consent/provenance).
//   - Reference conditioning cache is keyed by (model_id, codec_id, reference_hash,
//     settings_hash), returns isolated copies, and invalidates on any change.
//   - Native DSP provides silence trimming, bounded RMS loudness normalization
//     (with peak ceiling & silence floor), and equal-power click-free crossfade joins.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace core_vt05 {

inline constexpr const char* kVt05SchemaVersion = "crispasr.vt05.v1";

// ─── 1. Optional Speaker Consistency Comparator ──────────────────────────────

struct SpeakerConsistencyPolicy {
    bool enabled = false;     // optional by default
    double min_cosine = 0.65; // calibrated on same/different-speaker controls
    bool require_explicit_rights = true;
};

enum class SpeakerCheckStatus {
    Skipped = 0,
    Match = 1,
    DriftRejected = 2,
    MissingRights = 3,
    InvalidEmbedding = 4,
};

struct SpeakerCheckResult {
    SpeakerCheckStatus status = SpeakerCheckStatus::Skipped;
    double cosine = 0.0;
    bool accepted() const { return status == SpeakerCheckStatus::Skipped || status == SpeakerCheckStatus::Match; }
};

inline double embedding_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size())
        return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = (double)a[i];
        const double vb = (double)b[i];
        if (!std::isfinite(va) || !std::isfinite(vb))
            return 0.0;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    const double denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 1e-12 ? (dot / denom) : 0.0;
}

inline SpeakerCheckResult check_speaker_consistency(const std::vector<float>& ref_emb,
                                                    const std::vector<float>& seg_emb,
                                                    const SpeakerConsistencyPolicy& policy,
                                                    bool has_explicit_rights = true) {
    SpeakerCheckResult r;
    if (!policy.enabled) {
        r.status = SpeakerCheckStatus::Skipped;
        return r;
    }
    if (policy.require_explicit_rights && !has_explicit_rights) {
        r.status = SpeakerCheckStatus::MissingRights;
        return r;
    }
    if (ref_emb.empty() || ref_emb.size() != seg_emb.size()) {
        r.status = SpeakerCheckStatus::InvalidEmbedding;
        return r;
    }
    r.cosine = embedding_cosine(ref_emb, seg_emb);
    r.status = (r.cosine >= policy.min_cosine) ? SpeakerCheckStatus::Match : SpeakerCheckStatus::DriftRejected;
    return r;
}

// ─── 2. Identity-Keyed Reference Conditioning Cache ──────────────────────────

struct RefCacheKey {
    std::string model_id;
    std::string codec_id;
    std::string reference_hash;
    std::string settings_hash;

    std::string serialized() const {
        return model_id + "\x1f" + codec_id + "\x1f" + reference_hash + "\x1f" + settings_hash;
    }
};

struct RefConditioningBlob {
    std::vector<float> speaker_embedding;
    std::vector<int32_t> prompt_tokens;
    int sample_rate = 24000;
};

class RefConditioningCache {
public:
    explicit RefConditioningCache(size_t max_entries = 16) : max_entries_(std::max<size_t>(1, max_entries)) {}

    bool get(const RefCacheKey& key, RefConditioningBlob& out_copy) {
        const std::string k = key.serialized();
        auto it = map_.find(k);
        if (it == map_.end()) {
            ++misses_;
            return false;
        }
        order_.splice(order_.begin(), order_, it->second.second);
        // Return an isolated copy so callers cannot mutate cached state across requests.
        out_copy = it->second.first;
        ++hits_;
        return true;
    }

    void put(const RefCacheKey& key, const RefConditioningBlob& blob) {
        const std::string k = key.serialized();
        auto it = map_.find(k);
        if (it != map_.end()) {
            it->second.first = blob;
            order_.splice(order_.begin(), order_, it->second.second);
            return;
        }
        if (map_.size() >= max_entries_ && !order_.empty()) {
            map_.erase(order_.back());
            order_.pop_back();
        }
        order_.push_front(k);
        map_.emplace(k, std::make_pair(blob, order_.begin()));
    }

    void invalidate_model(const std::string& model_id) {
        const std::string prefix = model_id + "\x1f";
        for (auto it = order_.begin(); it != order_.end();) {
            if (it->rfind(prefix, 0) == 0) {
                map_.erase(*it);
                it = order_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void invalidate_all() {
        map_.clear();
        order_.clear();
    }

    size_t size() const { return map_.size(); }
    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }

private:
    size_t max_entries_;
    size_t hits_ = 0;
    size_t misses_ = 0;
    std::list<std::string> order_;
    std::unordered_map<std::string, std::pair<RefConditioningBlob, std::list<std::string>::iterator>> map_;
};

// ─── 3. Native DSP: Silence Trim, Bounded Loudness Norm & Click-Free Joins ───

inline std::vector<float> trim_leading_trailing_silence(const std::vector<float>& pcm, int sample_rate,
                                                        double threshold_dbfs = -45.0, int keep_pad_ms = 20) {
    if (pcm.empty() || sample_rate <= 0)
        return {};
    const double thr_amp = std::pow(10.0, threshold_dbfs / 20.0);
    size_t first = pcm.size();
    size_t last = 0;
    for (size_t i = 0; i < pcm.size(); ++i) {
        if (std::fabs((double)pcm[i]) >= thr_amp) {
            if (first == pcm.size())
                first = i;
            last = i;
        }
    }
    if (first == pcm.size())
        return {}; // pure silence
    const size_t pad = (size_t)std::max(0, keep_pad_ms) * (size_t)sample_rate / 1000u;
    const size_t lo = (first > pad) ? (first - pad) : 0u;
    const size_t hi = std::min(pcm.size(), last + 1u + pad);
    return std::vector<float>(pcm.begin() + (std::ptrdiff_t)lo, pcm.begin() + (std::ptrdiff_t)hi);
}

// Bounded RMS loudness normalization with hard peak ceiling (never boosts silence,
// never clips above `peak_ceiling`).
inline std::vector<float> normalize_loudness_bounded(const std::vector<float>& pcm, double target_rms_dbfs = -20.0,
                                                     double max_gain_db = 12.0, double peak_ceiling = 0.98) {
    std::vector<float> out = pcm;
    if (out.empty())
        return out;
    double sum_sq = 0.0;
    double peak = 0.0;
    for (float v : out) {
        if (!std::isfinite(v))
            continue;
        const double dv = (double)v;
        sum_sq += dv * dv;
        peak = std::max(peak, std::fabs(dv));
    }
    const double rms = std::sqrt(sum_sq / (double)out.size());
    if (rms < 1e-6 || peak < 1e-6)
        return out; // silence guard: never amplify noise floor

    const double cur_dbfs = 20.0 * std::log10(rms);
    const double req_gain_db = std::max(-max_gain_db, std::min(max_gain_db, target_rms_dbfs - cur_dbfs));
    double gain = std::pow(10.0, req_gain_db / 20.0);
    if (peak * gain > peak_ceiling)
        gain = peak_ceiling / peak;

    for (float& v : out)
        v = std::isfinite(v) ? (float)((double)v * gain) : 0.0f;
    return out;
}

// Click-free equal-power cosine/sine crossfade stitching of mono segments.
inline std::vector<float> join_segments_crossfade(const std::vector<std::vector<float>>& segments, int sample_rate,
                                                  int crossfade_ms = 15, int gap_ms = 0) {
    std::vector<float> out;
    if (segments.empty() || sample_rate <= 0)
        return out;

    const size_t fade_len = (size_t)std::max(0, crossfade_ms) * (size_t)sample_rate / 1000u;
    const size_t gap_len = (size_t)std::max(0, gap_ms) * (size_t)sample_rate / 1000u;
    constexpr double kHalfPi = 1.57079632679489661923;

    for (const auto& seg : segments) {
        if (seg.empty())
            continue;
        if (out.empty()) {
            out = seg;
            continue;
        }
        if (gap_len > 0) {
            // Apply short fade-out / fade-in around the silent gap to prevent clicks.
            const size_t f_out = std::min(fade_len, out.size());
            for (size_t i = 0; i < f_out; ++i) {
                const double t = (double)(i + 1) / (double)(f_out + 1);
                out[out.size() - f_out + i] *= (float)std::cos(kHalfPi * t);
            }
            out.insert(out.end(), gap_len, 0.0f);
            const size_t base = out.size();
            out.insert(out.end(), seg.begin(), seg.end());
            const size_t f_in = std::min(fade_len, seg.size());
            for (size_t i = 0; i < f_in; ++i) {
                const double t = (double)(i + 1) / (double)(f_in + 1);
                out[base + i] *= (float)std::sin(kHalfPi * t);
            }
            continue;
        }

        const size_t ov = std::min({fade_len, out.size(), seg.size()});
        if (ov == 0) {
            out.insert(out.end(), seg.begin(), seg.end());
            continue;
        }
        const size_t start = out.size() - ov;
        for (size_t i = 0; i < ov; ++i) {
            const double t = (double)(i + 1) / (double)(ov + 1);
            const double w_out = std::cos(kHalfPi * t);
            const double w_in = std::sin(kHalfPi * t);
            out[start + i] = (float)(w_out * (double)out[start + i] + w_in * (double)seg[i]);
        }
        out.insert(out.end(), seg.begin() + (std::ptrdiff_t)ov, seg.end());
    }
    return out;
}

} // namespace core_vt05
