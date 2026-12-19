// tts_verified.h — Opt-in bounded verified TTS synthesis and retry orchestration
// (PLAN VT03).
//
// Header-only, backend-agnostic orchestration built on top of core_tts_quality:
//   - Bounded per-segment retry attempts with deterministic SplitMix64 seed
//     derivation from (base_seed, segment_index, attempt_index).
//   - Sequential low-memory execution over pre-split text segments.
//   - Per-segment wall-clock time budget and cooperative cancellation.
//   - Deterministic candidate ranking via core_tts_quality::SegmentReport.
//   - Fail-closed semantics: never silently accepts the last failed candidate,
//     and never silently accepts unverified output when ASR is missing/failing.
//   - Explicit full-failure (EXHAUSTED) vs opt-in partial-output (PARTIAL)
//     semantics, with stable machine-readable JSON diagnostics.

#pragma once

#include "core/tts_quality.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace core_tts_verified {

enum class Status {
    OK = 0,
    PARTIAL = 1,
    EXHAUSTED = 2,
    CANCELLED = 3,
    MISSING_ASR = 4,
    SYNTH_ERROR = 5,
    EMPTY_INPUT = 6,
};

inline const char* status_name(Status s) {
    switch (s) {
    case Status::OK:
        return "ok";
    case Status::PARTIAL:
        return "partial";
    case Status::EXHAUSTED:
        return "exhausted";
    case Status::CANCELLED:
        return "cancelled";
    case Status::MISSING_ASR:
        return "missing_asr";
    case Status::SYNTH_ERROR:
        return "synth_error";
    case Status::EMPTY_INPUT:
        return "empty_input";
    }
    return "unknown";
}

// Deterministic SplitMix64 seed derivation for (base_seed, segment_index, attempt_index).
// Never returns 0 (some TTS backends treat seed==0 as "random").
inline uint64_t derive_attempt_seed(uint64_t base_seed, size_t segment_index, int attempt_index) {
    uint64_t z = base_seed ^ (static_cast<uint64_t>(segment_index + 1) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(attempt_index + 1) * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z == 0 ? 1ULL : z;
}

struct VerifiedPolicy {
    int max_attempts = 3;              // bounded per-segment attempts (>= 1)
    uint64_t base_seed = 42;           // root seed for deterministic per-attempt derivation
    int max_wall_ms_per_segment = 0;   // 0 = unlimited; >0 stops retrying segment after budget
    bool allow_partial_output = false; // false: fail whole run on any failed segment; true: keep accepted segments
    std::string language;
    bool use_custom_quality_cfg = false;
    core_tts_quality::Config quality_cfg;
};

struct SynthResult {
    std::vector<float> pcm;
    int sample_rate = 0;
    bool terminated_cleanly = true;
    bool ok = false;
    std::string error;
};

struct AsrResult {
    std::string text;
    double mean_confidence = -1.0;
    bool ok = false;
    std::string error;
};

using SynthFn = std::function<SynthResult(const std::string& segment_text, uint64_t seed)>;
using AsrFn = std::function<AsrResult(const float* pcm, size_t n_samples, int sample_rate)>;
using CancelFn = std::function<bool()>;

// Lower score is better. Accepted candidates always outrank rejected candidates.
inline double candidate_penalty(const core_tts_quality::SegmentReport& r) {
    double penalty = r.accepted ? 0.0 : 1000.0;
    penalty += r.word_edits.rate * 10.0 + r.char_edits.rate * 10.0;
    if (r.repetition.detected)
        penalty += 50.0;
    if (!r.terminated_cleanly)
        penalty += 25.0;
    if (r.audio.has_non_finite || r.audio.is_silent)
        penalty += 100.0;
    if (r.audio.excessive_silence || r.audio.duration_too_short || r.audio.duration_too_long)
        penalty += 20.0;
    return penalty;
}

struct SegmentOutcome {
    size_t segment_index = 0;
    std::string text;
    bool accepted = false;
    bool timed_out = false;
    int attempts_used = 0;
    uint64_t selected_seed = 0;
    std::string error;
    core_tts_quality::SegmentReport best_report;
};

struct VerifiedRunReport {
    Status status = Status::EMPTY_INPUT;
    int sample_rate = 0;
    std::vector<float> pcm;
    std::vector<SegmentOutcome> segments;
    size_t accepted_segments = 0;
    size_t failed_segments = 0;
    int total_attempts = 0;
    std::string error;

    std::string to_json() const {
        std::ostringstream oss;
        oss << "{\"status\":\"" << status_name(status) << "\",\"sample_rate\":" << sample_rate
            << ",\"n_samples\":" << pcm.size() << ",\"accepted_segments\":" << accepted_segments
            << ",\"failed_segments\":" << failed_segments << ",\"total_attempts\":" << total_attempts
            << ",\"segments\":[";
        for (size_t i = 0; i < segments.size(); ++i) {
            if (i > 0)
                oss << ",";
            const auto& s = segments[i];
            oss << "{\"index\":" << s.segment_index << ",\"accepted\":" << (s.accepted ? "true" : "false")
                << ",\"timed_out\":" << (s.timed_out ? "true" : "false") << ",\"attempts_used\":" << s.attempts_used
                << ",\"selected_seed\":" << s.selected_seed << ",\"report\":" << s.best_report.to_json() << "}";
        }
        oss << "]}";
        return oss.str();
    }
};

// Run bounded verified synthesis sequentially over `segment_texts`.
// Never alters unverified-mode defaults; callers opt into this helper explicitly.
inline VerifiedRunReport synthesize_verified(const std::vector<std::string>& segment_texts,
                                             const VerifiedPolicy& policy, const SynthFn& synth_fn, const AsrFn& asr_fn,
                                             const CancelFn& cancel_fn = {}) {
    VerifiedRunReport run;
    if (segment_texts.empty()) {
        run.status = Status::EMPTY_INPUT;
        return run;
    }
    if (!synth_fn) {
        run.status = Status::SYNTH_ERROR;
        run.error = "missing TTS synthesis callback";
        return run;
    }
    if (!asr_fn) {
        run.status = Status::MISSING_ASR;
        run.error = "verified synthesis requires an ASR callback";
        return run;
    }

    const int max_attempts = std::max(1, policy.max_attempts);
    const core_tts_quality::Config* cfg_ptr = policy.use_custom_quality_cfg ? &policy.quality_cfg : nullptr;

    run.segments.reserve(segment_texts.size());

    for (size_t seg_idx = 0; seg_idx < segment_texts.size(); ++seg_idx) {
        if (cancel_fn && cancel_fn()) {
            run.status = Status::CANCELLED;
            if (!policy.allow_partial_output)
                run.pcm.clear();
            return run;
        }

        SegmentOutcome out;
        out.segment_index = seg_idx;
        out.text = segment_texts[seg_idx];

        const auto seg_start = std::chrono::steady_clock::now();
        bool have_best = false;
        double best_pen = 1e18;
        std::vector<float> accepted_pcm;
        int accepted_sr = 0;

        for (int attempt = 0; attempt < max_attempts; ++attempt) {
            if (cancel_fn && cancel_fn()) {
                run.status = Status::CANCELLED;
                if (!policy.allow_partial_output)
                    run.pcm.clear();
                return run;
            }
            if (attempt > 0 && policy.max_wall_ms_per_segment > 0) {
                const auto elapsed_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - seg_start)
                        .count();
                if (elapsed_ms >= policy.max_wall_ms_per_segment) {
                    out.timed_out = true;
                    break;
                }
            }

            const uint64_t seed = derive_attempt_seed(policy.base_seed, seg_idx, attempt);
            ++out.attempts_used;
            ++run.total_attempts;

            SynthResult sr = synth_fn(out.text, seed);
            if (!sr.ok) {
                out.error = sr.error.empty() ? "TTS synthesis failed" : sr.error;
                auto rep =
                    core_tts_quality::score_segment(out.text, "", nullptr, 0, 0, false, -1.0, policy.language, cfg_ptr);
                const double pen = candidate_penalty(rep);
                if (!have_best || pen < best_pen) {
                    have_best = true;
                    best_pen = pen;
                    out.best_report = std::move(rep);
                    out.selected_seed = seed;
                }
                continue;
            }

            AsrResult ar = asr_fn(sr.pcm.data(), sr.pcm.size(), sr.sample_rate);
            if (!ar.ok) {
                run.status = Status::MISSING_ASR;
                run.error = ar.error.empty() ? "ASR verification failed" : ar.error;
                if (!policy.allow_partial_output)
                    run.pcm.clear();
                return run;
            }

            auto rep =
                core_tts_quality::score_segment(out.text, ar.text, sr.pcm.data(), sr.pcm.size(), sr.sample_rate,
                                                sr.terminated_cleanly, ar.mean_confidence, policy.language, cfg_ptr);
            const double pen = candidate_penalty(rep);
            if (!have_best || pen < best_pen) {
                have_best = true;
                best_pen = pen;
                out.best_report = rep;
                out.selected_seed = seed;
            }

            if (rep.accepted) {
                out.accepted = true;
                out.selected_seed = seed;
                out.best_report = std::move(rep);
                accepted_pcm = std::move(sr.pcm);
                accepted_sr = sr.sample_rate;
                break;
            }
        }

        if (out.accepted) {
            if (run.sample_rate == 0)
                run.sample_rate = accepted_sr;
            run.pcm.insert(run.pcm.end(), accepted_pcm.begin(), accepted_pcm.end());
            ++run.accepted_segments;
            run.segments.push_back(std::move(out));
        } else {
            // Never silently accept the last failed candidate.
            ++run.failed_segments;
            run.segments.push_back(std::move(out));
            if (!policy.allow_partial_output) {
                run.status = Status::EXHAUSTED;
                run.pcm.clear();
                return run;
            }
        }
    }

    run.status = (run.failed_segments == 0) ? Status::OK : Status::PARTIAL;
    return run;
}

} // namespace core_tts_verified
