// core/crispasr_timing_contract.h — CRVS03 honest timing and dictation result
// contract (`crispasr.timing.v1`).
//
// Zero external dependencies beyond C++17 standard headers and core/utf8.h.
// Provides:
//   1. Explicit `TimingOrigin` (native, external_aligner, approximate,
//      inferred_whole_clip, absent) and `TimingValidationState` (valid, partial,
//      invalid, unsupported, absent).
//   2. `SourceCoordinateMapper`: preserves source-coordinate monotonic
//      sample/time offsets across clips, resampling, VAD slices, and resumed
//      chunks without promoting inferred whole-clip intervals into validated
//      word/segment timing.
//   3. `validate_timing_contract`: detects missing, inverted, out-of-range,
//      overlapping/non-monotonic, duplicate, and fictitious whole-clip timings;
//      gates timed subtitle exports (`timed_export_allowed`) while keeping
//      plain text available.
//   4. `DictationResult`: keeps raw ASR text & timestamps strictly immutable
//      and separate from optional deterministic postprocessing (`normalized_text`)
//      and translated cues (`translated_text`), and distinguishes engine
//      hotword/context biasing from deterministic postprocessing.
//   5. `StreamEventEnvelope` + `StreamDedupTracker`: stable session/stream IDs,
//      draft vs committed-final vs stream-summary distinction, bounded
//      checkpoints, and rejection/deduplication of repeated finals and late
//      out-of-order messages.

#pragma once

#include "utf8.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace core_timing {

inline constexpr const char* kTimingContractSchemaVersion = "crispasr.timing.v1";

enum class TimingOrigin {
    Absent = 0,            // no timestamps produced (e.g. --no-timestamps)
    InferredWholeClip = 1, // whole-clip duration span only; NEVER valid for timed export
    Approximate = 2,       // heuristic / unverified timing
    ExternalAligner = 3,   // qualified external forced aligner (CTC / Qwen3-FA)
    Native = 4,            // native backend timestamp alignment
};

enum class TimingValidationState {
    Absent = 0,
    Unsupported = 1,
    Invalid = 2,
    Partial = 3,
    Valid = 4,
};

enum class BiasOrigin {
    None = 0,
    EngineHotwordContext = 1,    // native decoder hotword/context biasing
    DeterministicPostprocess = 2 // local deterministic text normalization/punctuation
};

enum class StreamEventKind {
    Draft = 0,          // mutable interim hypothesis
    CommittedFinal = 1, // committed utterance
    StreamSummary = 2,  // whole-stream closing summary
};

inline const char* timing_origin_str(TimingOrigin o) {
    switch (o) {
    case TimingOrigin::Absent:
        return "absent";
    case TimingOrigin::InferredWholeClip:
        return "inferred_whole_clip";
    case TimingOrigin::Approximate:
        return "approximate";
    case TimingOrigin::ExternalAligner:
        return "external_aligner";
    case TimingOrigin::Native:
        return "native";
    }
    return "absent";
}

inline const char* timing_state_str(TimingValidationState s) {
    switch (s) {
    case TimingValidationState::Absent:
        return "absent";
    case TimingValidationState::Unsupported:
        return "unsupported";
    case TimingValidationState::Invalid:
        return "invalid";
    case TimingValidationState::Partial:
        return "partial";
    case TimingValidationState::Valid:
        return "valid";
    }
    return "absent";
}

inline const char* bias_origin_str(BiasOrigin b) {
    switch (b) {
    case BiasOrigin::None:
        return "none";
    case BiasOrigin::EngineHotwordContext:
        return "engine_hotword_context";
    case BiasOrigin::DeterministicPostprocess:
        return "deterministic_postprocess";
    }
    return "none";
}

inline const char* stream_event_kind_str(StreamEventKind k) {
    switch (k) {
    case StreamEventKind::Draft:
        return "draft";
    case StreamEventKind::CommittedFinal:
        return "committed_final";
    case StreamEventKind::StreamSummary:
        return "stream_summary";
    }
    return "draft";
}

struct TimedWord {
    std::string text;
    int64_t t0_cs = -1; // source-coordinate centiseconds; -1 = absent
    int64_t t1_cs = -1;
};

struct TimedSegment {
    std::string text;
    int64_t t0_cs = -1;
    int64_t t1_cs = -1;
    std::vector<TimedWord> words;
};

struct TimingIssue {
    std::string
        code; // e.g. "missing_timestamp", "inverted_interval", "out_of_range", "overlap", "duplicate_interval", "fictitious_origin"
    size_t index = 0; // segment index
    std::string message;
};

struct TimingValidationOptions {
    int64_t source_duration_cs = -1; // -1 = unknown source duration
    int64_t range_tolerance_cs = 5;  // 50 ms tolerance for rounding at clip end
    bool allow_approximate_export = false;
};

struct TimingValidationReport {
    TimingOrigin segment_origin = TimingOrigin::Absent;
    TimingOrigin word_origin = TimingOrigin::Absent;
    TimingValidationState state = TimingValidationState::Absent;
    bool timed_export_allowed = false;
    bool plain_text_available = false;
    size_t segment_count = 0;
    size_t word_count = 0;
    size_t missing_count = 0;
    size_t inverted_count = 0;
    size_t out_of_range_count = 0;
    size_t overlap_count = 0;
    size_t duplicate_count = 0;
    std::vector<TimingIssue> issues;
};

// Maps chunk-local sample offsets (including after resampling or VAD slicing)
// back into monotonic source-audio centiseconds.
struct SourceCoordinateMapper {
    int64_t source_offset_cs = 0;    // clip/VAD/resume offset in source audio (cs)
    int64_t source_duration_cs = -1; // total source clip duration (cs), -1 if unbounded/live
    int local_sample_rate = 16000;   // sample rate of the local slice
    int64_t high_water_cs = 0;       // monotonic floor across resumed chunks

    int64_t samples_to_source_cs(int64_t local_samples) const {
        if (local_sample_rate <= 0 || local_samples < 0)
            return -1;
        const int64_t local_cs = (int64_t)std::llround((double)local_samples * 100.0 / (double)local_sample_rate);
        int64_t abs_cs = source_offset_cs + local_cs;
        if (source_duration_cs >= 0 && abs_cs > source_duration_cs)
            abs_cs = source_duration_cs;
        return abs_cs;
    }

    // Map a local [t0_local_cs, t1_local_cs] interval into source coordinates,
    // advancing `high_water_cs` so resumed/VAD chunks stay monotonic.
    bool map_interval_monotonic(int64_t local_t0_cs, int64_t local_t1_cs, int64_t& out_t0_cs, int64_t& out_t1_cs) {
        if (local_t0_cs < 0 || local_t1_cs < 0) {
            out_t0_cs = -1;
            out_t1_cs = -1;
            return false;
        }
        int64_t t0 = source_offset_cs + local_t0_cs;
        int64_t t1 = source_offset_cs + local_t1_cs;
        if (t0 < high_water_cs)
            t0 = high_water_cs;
        if (t1 < t0)
            t1 = t0;
        if (source_duration_cs >= 0) {
            if (t0 > source_duration_cs)
                t0 = source_duration_cs;
            if (t1 > source_duration_cs)
                t1 = source_duration_cs;
        }
        out_t0_cs = t0;
        out_t1_cs = t1;
        high_water_cs = t1;
        return true;
    }
};

inline bool origin_supports_timed_export(TimingOrigin origin, bool allow_approximate = false) {
    if (origin == TimingOrigin::Native || origin == TimingOrigin::ExternalAligner)
        return true;
    if (allow_approximate && origin == TimingOrigin::Approximate)
        return true;
    return false;
}

inline TimingValidationReport validate_timing_contract(const std::vector<TimedSegment>& segments,
                                                       TimingOrigin segment_origin, TimingOrigin word_origin,
                                                       const TimingValidationOptions& opts = {}) {
    TimingValidationReport rep;
    rep.segment_origin = segment_origin;
    rep.word_origin = word_origin;
    rep.segment_count = segments.size();

    for (const auto& s : segments) {
        if (!s.text.empty())
            rep.plain_text_available = true;
        rep.word_count += s.words.size();
    }

    // Absent or inferred whole-clip origins NEVER qualify for timed export.
    if (segment_origin == TimingOrigin::Absent) {
        rep.state = TimingValidationState::Absent;
        rep.timed_export_allowed = false;
        return rep;
    }
    if (segment_origin == TimingOrigin::InferredWholeClip) {
        rep.state = TimingValidationState::Unsupported;
        rep.timed_export_allowed = false;
        rep.issues.push_back(
            {"fictitious_origin", 0, "inferred whole-clip span cannot be promoted into validated segment timing"});
        return rep;
    }
    if (segment_origin == TimingOrigin::Approximate && !opts.allow_approximate_export) {
        rep.state = TimingValidationState::Unsupported;
        rep.timed_export_allowed = false;
        rep.issues.push_back({"approximate_origin", 0, "approximate timing requires explicit opt-in for timed export"});
        return rep;
    }

    int64_t prev_t0 = -1;
    int64_t prev_t1 = -1;
    std::string prev_text;

    for (size_t i = 0; i < segments.size(); ++i) {
        const auto& seg = segments[i];
        if (seg.t0_cs < 0 || seg.t1_cs < 0) {
            ++rep.missing_count;
            rep.issues.push_back({"missing_timestamp", i, "segment is missing t0 or t1"});
            continue;
        }
        if (seg.t1_cs < seg.t0_cs) {
            ++rep.inverted_count;
            rep.issues.push_back({"inverted_interval", i, "segment t1 < t0"});
        }
        if (opts.source_duration_cs >= 0 && seg.t1_cs > opts.source_duration_cs + opts.range_tolerance_cs) {
            ++rep.out_of_range_count;
            rep.issues.push_back({"out_of_range", i, "segment extends past source clip duration"});
        }
        if (prev_t1 >= 0) {
            if (seg.t0_cs == prev_t0 && seg.t1_cs == prev_t1 && seg.text == prev_text) {
                ++rep.duplicate_count;
                rep.issues.push_back({"duplicate_interval", i, "duplicate segment interval and text"});
            } else if (seg.t0_cs < prev_t1) {
                ++rep.overlap_count;
                rep.issues.push_back({"overlap", i, "segment overlaps or precedes previous segment"});
            }
        }

        // Validate word intervals inside the segment when word_origin claims validated timing.
        if (origin_supports_timed_export(word_origin, opts.allow_approximate_export) && !seg.words.empty()) {
            int64_t w_prev_t1 = -1;
            for (size_t wi = 0; wi < seg.words.size(); ++wi) {
                const auto& w = seg.words[wi];
                if (w.t0_cs < 0 || w.t1_cs < 0) {
                    ++rep.missing_count;
                    rep.issues.push_back({"missing_word_timestamp", i, "word is missing t0 or t1"});
                } else {
                    if (w.t1_cs < w.t0_cs) {
                        ++rep.inverted_count;
                        rep.issues.push_back({"inverted_word_interval", i, "word t1 < t0"});
                    }
                    if (w_prev_t1 >= 0 && w.t0_cs < w_prev_t1) {
                        ++rep.overlap_count;
                        rep.issues.push_back({"word_overlap", i, "word overlaps previous word"});
                    }
                    if (opts.source_duration_cs >= 0 && w.t1_cs > opts.source_duration_cs + opts.range_tolerance_cs) {
                        ++rep.out_of_range_count;
                        rep.issues.push_back({"word_out_of_range", i, "word extends past source duration"});
                    }
                    w_prev_t1 = w.t1_cs;
                }
            }
        }

        prev_t0 = seg.t0_cs;
        prev_t1 = seg.t1_cs;
        prev_text = seg.text;
    }

    const size_t hard_errors = rep.missing_count + rep.inverted_count + rep.out_of_range_count + rep.duplicate_count;
    if (segments.empty()) {
        rep.state = TimingValidationState::Absent;
        rep.timed_export_allowed = false;
    } else if (hard_errors > 0) {
        rep.state = TimingValidationState::Invalid;
        rep.timed_export_allowed = false;
    } else if (rep.overlap_count > 0) {
        rep.state = TimingValidationState::Partial;
        rep.timed_export_allowed = false;
    } else {
        rep.state = TimingValidationState::Valid;
        rep.timed_export_allowed = true;
    }
    return rep;
}

// Honest dictation result separating raw ASR output from deterministic
// postprocessing and optional translation.
struct DictationResult {
    std::string raw_text; // untouched verbatim ASR text
    std::vector<TimedSegment> raw_segments;
    std::string normalized_text; // optional local deterministic postprocessing
    std::string translated_text; // optional translated cue
    BiasOrigin bias_origin = BiasOrigin::None;
    TimingValidationReport timing;

    // Apply deterministic postprocessing without ever mutating `raw_text`.
    void set_deterministic_postprocessed(const std::string& text) {
        normalized_text = text;
        if (bias_origin == BiasOrigin::None)
            bias_origin = BiasOrigin::DeterministicPostprocess;
    }

    // Set translated cue without ever mutating `raw_text` or `normalized_text`.
    void set_translated(const std::string& text) { translated_text = text; }

    // Return best plain text for display while preserving `raw_text` intact.
    const std::string& display_text() const { return !normalized_text.empty() ? normalized_text : raw_text; }
};

// Streaming event envelope & deduplication/late-message guard.
struct StreamEventEnvelope {
    std::string session_id;
    std::string stream_id;
    uint64_t ordinal = 0;
    StreamEventKind kind = StreamEventKind::Draft;
    int64_t checkpoint_cs = -1; // bounded continuation offset in source audio
    std::string text;
};

enum class StreamEventAcceptStatus {
    Accepted = 0,
    RejectedDuplicateFinal = 1,
    RejectedLateMessage = 2,
    RejectedSessionMismatch = 3,
};

class StreamDedupTracker {
public:
    explicit StreamDedupTracker(std::string session_id = "", std::string stream_id = "")
        : session_id_(std::move(session_id)), stream_id_(std::move(stream_id)) {}

    StreamEventAcceptStatus accept(const StreamEventEnvelope& ev) {
        if (!session_id_.empty() && ev.session_id != session_id_)
            return StreamEventAcceptStatus::RejectedSessionMismatch;
        if (!stream_id_.empty() && ev.stream_id != stream_id_)
            return StreamEventAcceptStatus::RejectedSessionMismatch;

        if (ev.kind == StreamEventKind::CommittedFinal) {
            if (have_committed_ && ev.ordinal == last_committed_ordinal_)
                return StreamEventAcceptStatus::RejectedDuplicateFinal;
            if (have_committed_ && ev.ordinal < last_committed_ordinal_)
                return StreamEventAcceptStatus::RejectedLateMessage;
            have_committed_ = true;
            last_committed_ordinal_ = ev.ordinal;
            if (ev.checkpoint_cs > last_checkpoint_cs_)
                last_checkpoint_cs_ = ev.checkpoint_cs;
            return StreamEventAcceptStatus::Accepted;
        }

        if (ev.kind == StreamEventKind::Draft) {
            // A draft with ordinal <= already-committed final is a late message.
            if (have_committed_ && ev.ordinal <= last_committed_ordinal_)
                return StreamEventAcceptStatus::RejectedLateMessage;
            return StreamEventAcceptStatus::Accepted;
        }

        // StreamSummary: accept once; reject duplicate summaries.
        if (have_summary_)
            return StreamEventAcceptStatus::RejectedDuplicateFinal;
        have_summary_ = true;
        if (ev.checkpoint_cs > last_checkpoint_cs_)
            last_checkpoint_cs_ = ev.checkpoint_cs;
        return StreamEventAcceptStatus::Accepted;
    }

    uint64_t last_committed_ordinal() const { return last_committed_ordinal_; }
    int64_t last_checkpoint_cs() const { return last_checkpoint_cs_; }

private:
    std::string session_id_;
    std::string stream_id_;
    bool have_committed_ = false;
    bool have_summary_ = false;
    uint64_t last_committed_ordinal_ = 0;
    int64_t last_checkpoint_cs_ = -1;
};

inline std::string json_escape(const std::string& raw) {
    std::string s = raw;
    core_utf8::replace_invalid(s);
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                out += buf;
            } else {
                out.push_back((char)c);
            }
            break;
        }
    }
    return out;
}

inline std::string build_timing_contract_json(const DictationResult& res) {
    std::string out;
    out.reserve(512 + res.timing.issues.size() * 80);
    out += "{\n";
    out += "  \"schema_version\": \"" + std::string(kTimingContractSchemaVersion) + "\",\n";
    out += "  \"timing\": {\n";
    out += "    \"segment_origin\": \"" + std::string(timing_origin_str(res.timing.segment_origin)) + "\",\n";
    out += "    \"word_origin\": \"" + std::string(timing_origin_str(res.timing.word_origin)) + "\",\n";
    out += "    \"validation_state\": \"" + std::string(timing_state_str(res.timing.state)) + "\",\n";
    out += "    \"timed_export_allowed\": " + std::string(res.timing.timed_export_allowed ? "true" : "false") + ",\n";
    out += "    \"plain_text_available\": " + std::string(res.timing.plain_text_available ? "true" : "false") + ",\n";
    out += "    \"segment_count\": " + std::to_string(res.timing.segment_count) + ",\n";
    out += "    \"word_count\": " + std::to_string(res.timing.word_count) + ",\n";
    out += "    \"issue_counts\": {\"missing\": " + std::to_string(res.timing.missing_count) +
           ", \"inverted\": " + std::to_string(res.timing.inverted_count) +
           ", \"out_of_range\": " + std::to_string(res.timing.out_of_range_count) +
           ", \"overlap\": " + std::to_string(res.timing.overlap_count) +
           ", \"duplicate\": " + std::to_string(res.timing.duplicate_count) + "},\n";
    out += "    \"issues\": [";
    for (size_t i = 0; i < res.timing.issues.size(); ++i) {
        if (i > 0)
            out += ", ";
        out += "{\"code\": \"" + json_escape(res.timing.issues[i].code) +
               "\", \"index\": " + std::to_string(res.timing.issues[i].index) + ", \"message\": \"" +
               json_escape(res.timing.issues[i].message) + "\"}";
    }
    out += "]\n";
    out += "  },\n";
    out += "  \"bias_origin\": \"" + std::string(bias_origin_str(res.bias_origin)) + "\",\n";
    out += "  \"raw_text\": \"" + json_escape(res.raw_text) + "\",\n";
    out += "  \"normalized_text\": \"" + json_escape(res.normalized_text) + "\",\n";
    out += "  \"translated_text\": \"" + json_escape(res.translated_text) + "\"\n";
    out += "}\n";
    return out;
}

} // namespace core_timing
