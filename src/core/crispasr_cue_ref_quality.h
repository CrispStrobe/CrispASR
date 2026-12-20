// core/crispasr_cue_ref_quality.h — CRVS04 reusable cue-duration and
// reference-quality primitives (`crispasr.cue_ref.v1`).
//
// Strictly advisory signal/duration checks: NO emotion recognition, identity,
// inferred speaker traits, or voice similarity scoring (EU AI Act low-risk).
// Zero external dependencies beyond C++17 standard headers.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core_cue_ref {

inline constexpr const char* kCueRefSchemaVersion = "crispasr.cue_ref.v1";

struct TimeSpanMs {
    int64_t t0_ms = 0;
    int64_t t1_ms = 0;
    int64_t duration_ms() const { return t1_ms > t0_ms ? (t1_ms - t0_ms) : 0; }
};

struct RefDurationLimits {
    double min_seconds = 2.0;
    double max_seconds = 15.0;
};

enum class RefQualityStatus {
    Ok = 0,
    EmptyOrSilent = 1,
    NonFiniteSignal = 2,
    TooShort = 3,
    TooLong = 4,
    ClippedWarning = 5,
    MissingRights = 6,
};

struct RefAudioAnalysis {
    RefQualityStatus status = RefQualityStatus::Ok;
    double duration_s = 0.0;
    double rms_dbfs = -120.0;
    double peak_abs = 0.0;
    size_t non_finite_count = 0;
    size_t clipped_count = 0;
    double speech_coverage = 0.0; // fraction of 20 ms frames above speech energy floor
    std::vector<TimeSpanMs> speech_intervals;
    bool usable_for_conditioning = false;
    std::string reason;
};

struct RefWindowSelection {
    TimeSpanMs selected_span;
    bool trimmed = false;
    bool transcript_valid = false; // invalidated if caller transcript span != selected_span
    bool rights_verified = false;
    std::string transcript;
    std::string reason;
};

enum class CueFitStatus {
    Fits = 0,
    Underflow = 1,
    Overflow = 2,
    InvalidRequest = 3,
    UnsupportedControl = 4,
    Cancelled = 5,
};

struct CueDurationAssessment {
    CueFitStatus status = CueFitStatus::Fits;
    double measured_ms = 0.0;
    double requested_ms = 0.0;
    double signed_error_ms = 0.0; // measured_ms - requested_ms
    int actual_sample_rate = 0;
    bool duration_control_supported = false;
    double recommended_speed = 1.0; // only populated when supported & within bounds
    bool within_bounds = true;
    std::string reason;
};

// Analyze a mono float32 reference clip for silence, clipping, non-finite
// samples, active speech intervals, speech coverage, and duration bounds.
inline RefAudioAnalysis analyze_reference_audio(const float* samples, size_t n_samples, int sample_rate,
                                                const RefDurationLimits& limits = {}, bool has_explicit_rights = true) {
    RefAudioAnalysis out;
    if (!has_explicit_rights) {
        out.status = RefQualityStatus::MissingRights;
        out.usable_for_conditioning = false;
        out.reason = "explicit rights/consent required before reference conditioning";
        return out;
    }
    if (!samples || n_samples == 0 || sample_rate <= 0) {
        out.status = RefQualityStatus::EmptyOrSilent;
        out.usable_for_conditioning = false;
        out.reason = "empty or invalid sample rate";
        return out;
    }

    out.duration_s = (double)n_samples / (double)sample_rate;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        const float v = samples[i];
        if (std::isnan(v) || std::isinf(v)) {
            ++out.non_finite_count;
            continue;
        }
        const double av = std::fabs((double)v);
        if (av > out.peak_abs)
            out.peak_abs = av;
        if (av >= 0.999)
            ++out.clipped_count;
        sum_sq += (double)v * (double)v;
    }

    if (out.non_finite_count > 0) {
        out.status = RefQualityStatus::NonFiniteSignal;
        out.usable_for_conditioning = false;
        out.reason = "reference audio contains NaN/Inf samples";
        return out;
    }

    const double mean_sq = sum_sq / (double)n_samples;
    out.rms_dbfs = 10.0 * std::log10(std::max(mean_sq, 1e-12));

    // Detect active speech intervals on 20 ms frames (-45 dBFS threshold).
    const size_t frame_len = std::max<size_t>(1, (size_t)sample_rate / 50);
    constexpr double kSpeechPowerThr = 3.16227766e-5; // -45 dBFS
    size_t total_frames = 0;
    size_t active_frames = 0;
    bool in_speech = false;
    int64_t seg_start_ms = 0;

    for (size_t pos = 0; pos + frame_len <= n_samples; pos += frame_len) {
        double fsq = 0.0;
        for (size_t i = 0; i < frame_len; ++i)
            fsq += (double)samples[pos + i] * (double)samples[pos + i];
        const bool active = (fsq / (double)frame_len) >= kSpeechPowerThr;
        const int64_t t_ms = (int64_t)std::llround((double)pos * 1000.0 / (double)sample_rate);
        ++total_frames;
        if (active) {
            ++active_frames;
            if (!in_speech) {
                in_speech = true;
                seg_start_ms = t_ms;
            }
        } else if (in_speech) {
            in_speech = false;
            out.speech_intervals.push_back({seg_start_ms, t_ms});
        }
    }
    if (in_speech) {
        out.speech_intervals.push_back({seg_start_ms, (int64_t)std::llround(out.duration_s * 1000.0)});
    }
    out.speech_coverage = total_frames > 0 ? (double)active_frames / (double)total_frames : 0.0;

    if (active_frames == 0 || out.peak_abs < 1e-5) {
        out.status = RefQualityStatus::EmptyOrSilent;
        out.usable_for_conditioning = false;
        out.reason = "reference audio is silent";
        return out;
    }
    if (out.duration_s + 1e-6 < limits.min_seconds) {
        out.status = RefQualityStatus::TooShort;
        out.usable_for_conditioning = false;
        out.reason = "reference duration below model minimum";
        return out;
    }
    if (limits.max_seconds > 0.0 && out.duration_s - 1e-6 > limits.max_seconds) {
        out.status = RefQualityStatus::TooLong;
        out.usable_for_conditioning = false;
        out.reason = "reference duration exceeds model maximum (requires explicit window selection)";
        return out;
    }
    if (out.clipped_count * 100 >= n_samples) { // >= 1% clipped samples
        out.status = RefQualityStatus::ClippedWarning;
        out.usable_for_conditioning = true;
        out.reason = "heavy clipping detected (>= 1% samples)";
        return out;
    }

    out.status = RefQualityStatus::Ok;
    out.usable_for_conditioning = true;
    return out;
}

// Select a bounded reference window cleanly: never trims without returning an
// explicit span, and invalidates any transcript whose span does not match.
inline RefWindowSelection select_reference_window(int64_t source_duration_ms, int64_t max_window_ms,
                                                  const TimeSpanMs& transcript_span, const std::string& transcript_text,
                                                  bool has_explicit_rights = true) {
    RefWindowSelection sel;
    sel.rights_verified = has_explicit_rights;
    if (!has_explicit_rights) {
        sel.reason = "missing explicit rights";
        return sel;
    }
    if (source_duration_ms <= 0 || max_window_ms <= 0) {
        sel.reason = "invalid source or window duration";
        return sel;
    }

    sel.selected_span.t0_ms = 0;
    if (source_duration_ms <= max_window_ms) {
        sel.selected_span.t1_ms = source_duration_ms;
        sel.trimmed = false;
    } else {
        sel.selected_span.t1_ms = max_window_ms;
        sel.trimmed = true;
    }

    // Transcript is valid ONLY if its span matches the selected span (within 50 ms tolerance).
    const bool span_matches = !transcript_text.empty() &&
                              std::llabs(transcript_span.t0_ms - sel.selected_span.t0_ms) <= 50 &&
                              std::llabs(transcript_span.t1_ms - sel.selected_span.t1_ms) <= 50;
    if (span_matches) {
        sel.transcript_valid = true;
        sel.transcript = transcript_text;
    } else {
        sel.transcript_valid = false;
        sel.transcript.clear();
        if (!transcript_text.empty())
            sel.reason = "transcript span does not match selected reference window (invalidated)";
    }
    return sel;
}

// Evaluate whether a synthesized cue fits its requested duration window.
// Never silently truncates/stretches or reports a fake fit.
inline CueDurationAssessment evaluate_cue_duration_fit(double measured_ms, double requested_ms, int actual_sample_rate,
                                                       bool duration_control_supported, double tolerance_ms = 100.0,
                                                       double min_speed = 0.75, double max_speed = 1.35,
                                                       bool cancelled = false) {
    CueDurationAssessment a;
    a.measured_ms = measured_ms;
    a.requested_ms = requested_ms;
    a.signed_error_ms = measured_ms - requested_ms;
    a.actual_sample_rate = actual_sample_rate;
    a.duration_control_supported = duration_control_supported;

    if (cancelled) {
        a.status = CueFitStatus::Cancelled;
        a.within_bounds = false;
        a.reason = "synthesis cancelled";
        return a;
    }
    if (requested_ms <= 0.0 || measured_ms < 0.0 || actual_sample_rate <= 0 || std::isnan(measured_ms) ||
        std::isnan(requested_ms)) {
        a.status = CueFitStatus::InvalidRequest;
        a.within_bounds = false;
        a.reason = "invalid requested or measured duration";
        return a;
    }

    if (std::fabs(a.signed_error_ms) <= tolerance_ms) {
        a.status = CueFitStatus::Fits;
        a.within_bounds = true;
        a.recommended_speed = 1.0;
        return a;
    }

    const double needed_speed = measured_ms / requested_ms;
    if (a.signed_error_ms > tolerance_ms) {
        if (!duration_control_supported) {
            a.status = CueFitStatus::UnsupportedControl;
            a.within_bounds = false;
            a.reason = "cue overflows window and backend does not support duration/speed control";
            return a;
        }
        a.status = CueFitStatus::Overflow;
        a.within_bounds = (needed_speed >= min_speed && needed_speed <= max_speed);
        a.recommended_speed = std::max(min_speed, std::min(max_speed, needed_speed));
        if (!a.within_bounds)
            a.reason = "required speed exceeds safe bounded range";
        return a;
    }

    a.status = CueFitStatus::Underflow;
    a.within_bounds = true;
    a.recommended_speed = duration_control_supported ? std::max(min_speed, std::min(max_speed, needed_speed)) : 1.0;
    return a;
}

} // namespace core_cue_ref
