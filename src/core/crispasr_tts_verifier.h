// core/crispasr_tts_verifier.h — VT02 (native text/audio quality scorer) and
// VT03 (bounded opt-in verified synthesis & retry policy) (`crispasr.tts_verify.v1`).
//
// Zero external dependencies beyond C++17 standard headers.
// Design invariants:
//   - Normalization preserves numbers, negations, and omissions (never masks them).
//   - ASR uncertainty is reported as UncertainAsr (diagnostic, never fake pass).
//   - Opt-in only (`VerifiedSynthPolicy::enabled == false` by default).
//   - Bounded retries never silently accept the last failed candidate.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace core_tts_verify {

inline constexpr const char* kTtsVerifySchemaVersion = "crispasr.tts_verify.v1";

// Deterministic SplitMix64 seed derivation for (base_seed, segment_idx, attempt_idx).
inline uint64_t derive_attempt_seed(uint64_t base_seed, size_t segment_idx, size_t attempt_idx) {
    uint64_t z = base_seed ^ (uint64_t(segment_idx) * 0x9E3779B97F4A7C15ull) ^
                 (uint64_t(attempt_idx + 1) * 0xBF58476D1CE4E5B9ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Decode UTF-8 string into Unicode codepoints (lossless for BMP/astral; invalid bytes -> U+FFFD).
inline std::vector<uint32_t> utf8_to_codepoints(const std::string& s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80u) {
            out.push_back(c);
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((unsigned char)s[i + 1] & 0x3Fu);
            out.push_back(cp);
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3Fu) << 6) |
                          (uint32_t)((unsigned char)s[i + 2] & 0x3Fu);
            out.push_back(cp);
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
            uint32_t cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3Fu) << 12) |
                          ((uint32_t)((unsigned char)s[i + 2] & 0x3Fu) << 6) |
                          (uint32_t)((unsigned char)s[i + 3] & 0x3Fu);
            out.push_back(cp);
            i += 4;
        } else {
            out.push_back(0xFFFDu);
            ++i;
        }
    }
    return out;
}

inline uint32_t tolower_basic_unicode(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z')
        return cp + 32;
    // Latin-1 Supplement uppercase (Ä Ö Ü À-Ö Ø-Þ)
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu))
        return cp + 32;
    return cp;
}

inline bool is_word_codepoint(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') || cp == '\'')
        return true;
    // Keep non-ASCII letters (umlauts, ß, Cyrillic, CJK, etc.)
    return cp >= 0x00C0u;
}

inline std::string codepoints_to_utf8(const std::vector<uint32_t>& cps) {
    std::string out;
    for (uint32_t cp : cps) {
        if (cp < 0x80u) {
            out.push_back((char)cp);
        } else if (cp < 0x800u) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }
    return out;
}

// Locale-aware normalization that strips punctuation/case without masking
// digits, negations, or omitted words.
inline std::vector<std::string> normalize_tokens(const std::string& text) {
    const auto cps = utf8_to_codepoints(text);
    std::vector<std::string> tokens;
    std::vector<uint32_t> cur;
    for (uint32_t raw : cps) {
        const uint32_t cp = tolower_basic_unicode(raw);
        if (is_word_codepoint(cp)) {
            cur.push_back(cp);
        } else if (!cur.empty()) {
            tokens.push_back(codepoints_to_utf8(cur));
            cur.clear();
        }
    }
    if (!cur.empty())
        tokens.push_back(codepoints_to_utf8(cur));
    return tokens;
}

struct EditCounts {
    size_t substitutions = 0;
    size_t insertions = 0;
    size_t deletions = 0;
    size_t distance() const { return substitutions + insertions + deletions; }
};

template <typename T> inline EditCounts compute_edits(const std::vector<T>& ref, const std::vector<T>& hyp) {
    const size_t n = ref.size();
    const size_t m = hyp.size();
    std::vector<std::vector<size_t>> dp(n + 1, std::vector<size_t>(m + 1, 0));
    for (size_t i = 0; i <= n; ++i)
        dp[i][0] = i;
    for (size_t j = 0; j <= m; ++j)
        dp[0][j] = j;
    for (size_t i = 1; i <= n; ++i) {
        for (size_t j = 1; j <= m; ++j) {
            const size_t cost = (ref[i - 1] == hyp[j - 1]) ? 0u : 1u;
            dp[i][j] = std::min({dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost});
        }
    }
    EditCounts ec;
    size_t i = n, j = m;
    while (i > 0 || j > 0) {
        if (i > 0 && j > 0 && ref[i - 1] == hyp[j - 1] && dp[i][j] == dp[i - 1][j - 1]) {
            --i;
            --j;
        } else if (i > 0 && j > 0 && dp[i][j] == dp[i - 1][j - 1] + 1) {
            ++ec.substitutions;
            --i;
            --j;
        } else if (i > 0 && dp[i][j] == dp[i - 1][j] + 1) {
            ++ec.deletions;
            --i;
        } else {
            ++ec.insertions;
            --j;
        }
    }
    return ec;
}

inline bool is_negation_token(const std::string& tok) {
    static const std::unordered_set<std::string> kNeg = {
        "no",    "not",   "never",   "none",   "nothing", "neither", "nor",     "cannot",
        "can't", "don't", "doesn't", "won't",  "isn't",   "aren't",  "wasn't",  "weren't",
        "nicht", "kein",  "keine",   "keinen", "keiner",  "nie",     "niemals",
    };
    return kNeg.count(tok) > 0;
}

inline bool has_digit(const std::string& tok) {
    for (char c : tok)
        if (c >= '0' && c <= '9')
            return true;
    return false;
}

// Detect runaway consecutive word repetitions (e.g. "word word word ...").
inline double compute_repetition_ratio(const std::vector<std::string>& toks) {
    if (toks.size() < 3)
        return 0.0;
    size_t repeated = 0;
    for (size_t i = 1; i < toks.size(); ++i) {
        if (toks[i] == toks[i - 1])
            ++repeated;
    }
    return (double)repeated / (double)toks.size();
}

struct VerifyThresholds {
    double max_wer = 0.25;
    double max_cer = 0.20;
    double max_repetition_ratio = 0.25;
    double min_rms_dbfs = -45.0;
    double min_duration_s = 0.15;
    double max_duration_s = 60.0;
    double asr_confidence_floor = 0.35;
    bool forbid_negation_drop = true;
    bool forbid_number_mismatch = true;
};

enum class VerifyOutcome {
    Pass = 0,
    FailTextError = 1,
    FailNegationDrop = 2,
    FailNumberMismatch = 3,
    FailRepetition = 4,
    FailSilentAudio = 5,
    FailDurationOutlier = 6,
    FailBadTermination = 7,
    UncertainAsr = 8,
};

struct AudioMetrics {
    double duration_s = 0.0;
    double rms_dbfs = -120.0;
    double peak_abs = 0.0;
    bool is_silent = true;
    bool terminated_cleanly = true;
};

inline AudioMetrics measure_audio_metrics(const float* pcm, size_t n_samples, int sample_rate,
                                          bool terminated_cleanly = true) {
    AudioMetrics m;
    m.terminated_cleanly = terminated_cleanly;
    if (!pcm || n_samples == 0 || sample_rate <= 0)
        return m;
    m.duration_s = (double)n_samples / (double)sample_rate;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        const float v = pcm[i];
        if (std::isnan(v) || std::isinf(v))
            continue;
        const double av = std::fabs((double)v);
        if (av > m.peak_abs)
            m.peak_abs = av;
        sum_sq += (double)v * (double)v;
    }
    m.rms_dbfs = 10.0 * std::log10(std::max(sum_sq / (double)n_samples, 1e-12));
    m.is_silent = (m.peak_abs < 1e-5);
    return m;
}

struct VerificationReport {
    VerifyOutcome outcome = VerifyOutcome::Pass;
    double wer = 0.0;
    double cer = 0.0;
    EditCounts word_edits;
    double repetition_ratio = 0.0;
    bool negation_dropped = false;
    bool number_mismatched = false;
    double asr_confidence = 1.0;
    AudioMetrics audio;
    std::string reason;

    bool passed() const { return outcome == VerifyOutcome::Pass; }
};

inline VerificationReport score_tts_candidate(const std::string& reference_text, const std::string& asr_transcript,
                                              double asr_confidence, const AudioMetrics& audio,
                                              const VerifyThresholds& thr = {}) {
    VerificationReport r;
    r.asr_confidence = asr_confidence;
    r.audio = audio;

    if (!audio.terminated_cleanly) {
        r.outcome = VerifyOutcome::FailBadTermination;
        r.reason = "synthesis did not reach clean EOS termination";
        return r;
    }
    if (audio.is_silent || audio.rms_dbfs < thr.min_rms_dbfs) {
        r.outcome = VerifyOutcome::FailSilentAudio;
        r.reason = "synthesized audio is silent or below energy floor";
        return r;
    }
    if (audio.duration_s < thr.min_duration_s || audio.duration_s > thr.max_duration_s) {
        r.outcome = VerifyOutcome::FailDurationOutlier;
        r.reason = "synthesized audio duration outside configured bounds";
        return r;
    }

    const auto ref_toks = normalize_tokens(reference_text);
    const auto hyp_toks = normalize_tokens(asr_transcript);
    r.word_edits = compute_edits(ref_toks, hyp_toks);
    r.wer =
        ref_toks.empty() ? (hyp_toks.empty() ? 0.0 : 1.0) : (double)r.word_edits.distance() / (double)ref_toks.size();

    // Codepoint-level CER on joined normalized tokens.
    auto join_cps = [](const std::vector<std::string>& toks) {
        std::vector<uint32_t> cps;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i > 0)
                cps.push_back(' ');
            const auto t = utf8_to_codepoints(toks[i]);
            cps.insert(cps.end(), t.begin(), t.end());
        }
        return cps;
    };
    const auto ref_cps = join_cps(ref_toks);
    const auto hyp_cps = join_cps(hyp_toks);
    const auto char_edits = compute_edits(ref_cps, hyp_cps);
    r.cer = ref_cps.empty() ? (hyp_cps.empty() ? 0.0 : 1.0) : (double)char_edits.distance() / (double)ref_cps.size();

    r.repetition_ratio = compute_repetition_ratio(hyp_toks);

    // Check negation preservation.
    std::unordered_set<std::string> hyp_set(hyp_toks.begin(), hyp_toks.end());
    for (const auto& t : ref_toks) {
        if (is_negation_token(t) && hyp_set.count(t) == 0)
            r.negation_dropped = true;
        if (has_digit(t) && hyp_set.count(t) == 0)
            r.number_mismatched = true;
    }

    // ASR uncertainty is diagnostic: never fabricate a pass when ASR is uncertain.
    if (asr_confidence < thr.asr_confidence_floor) {
        r.outcome = VerifyOutcome::UncertainAsr;
        r.reason = "ASR verifier confidence below floor (diagnostic uncertainty)";
        return r;
    }
    if (r.repetition_ratio > thr.max_repetition_ratio) {
        r.outcome = VerifyOutcome::FailRepetition;
        r.reason = "excessive word repetition detected";
        return r;
    }
    if (thr.forbid_negation_drop && r.negation_dropped) {
        r.outcome = VerifyOutcome::FailNegationDrop;
        r.reason = "negation token omitted in synthesized speech";
        return r;
    }
    if (thr.forbid_number_mismatch && r.number_mismatched) {
        r.outcome = VerifyOutcome::FailNumberMismatch;
        r.reason = "numeric token mismatch in synthesized speech";
        return r;
    }
    if (r.wer > thr.max_wer || r.cer > thr.max_cer) {
        r.outcome = VerifyOutcome::FailTextError;
        r.reason = "WER/CER exceeded configured threshold";
        return r;
    }

    r.outcome = VerifyOutcome::Pass;
    r.reason = "ok";
    return r;
}

// ─── VT03: Bounded opt-in verified synthesis & retry policy ──────────────────

struct VerifiedSynthPolicy {
    bool enabled = false; // opt-in only: preserves unverified defaults
    size_t max_attempts = 3;
    uint64_t base_seed = 42;
    bool sequential_low_mem = true;
    bool allow_partial_output = false;
    VerifyThresholds thresholds;
};

struct SynthCandidate {
    std::vector<float> pcm;
    int sample_rate = 24000;
    bool terminated_cleanly = true;
    bool ok = false;
};

struct AsrVerifyOutput {
    std::string transcript;
    double confidence = 1.0;
    bool ok = false;
};

enum class VerifiedRunStatus {
    Success = 0,
    UnverifiedPassThrough = 1,
    Exhausted = 2,
    PartialOutput = 3,
    Cancelled = 4,
    MissingAsr = 5,
};

struct SegmentVerifySummary {
    size_t segment_index = 0;
    size_t attempts_used = 0;
    uint64_t winning_seed = 0;
    bool accepted = false;
    VerificationReport final_report;
};

struct VerifiedRunResult {
    VerifiedRunStatus status = VerifiedRunStatus::Success;
    std::vector<float> stitched_pcm;
    int sample_rate = 0;
    std::vector<SegmentVerifySummary> segments;
    std::string reason;
};

using SynthFn = std::function<SynthCandidate(const std::string& segment_text, uint64_t seed)>;
using AsrFn = std::function<AsrVerifyOutput(const float* pcm, size_t n_samples, int sample_rate)>;
using CancelFn = std::function<bool()>;

inline VerifiedRunResult run_verified_synthesis(const std::vector<std::string>& segments,
                                                const VerifiedSynthPolicy& policy, const SynthFn& synth_fn,
                                                const AsrFn& asr_fn, const CancelFn& is_cancelled = nullptr) {
    VerifiedRunResult res;
    if (segments.empty() || !synth_fn) {
        res.status = VerifiedRunStatus::Exhausted;
        res.reason = "empty segments or missing synthesizer";
        return res;
    }

    // Unverified default mode: single pass, no ASR required, identical to legacy flow.
    if (!policy.enabled) {
        for (size_t si = 0; si < segments.size(); ++si) {
            if (is_cancelled && is_cancelled()) {
                res.status = VerifiedRunStatus::Cancelled;
                res.reason = "cancelled";
                return res;
            }
            const uint64_t seed = derive_attempt_seed(policy.base_seed, si, 0);
            auto cand = synth_fn(segments[si], seed);
            if (!cand.ok || cand.pcm.empty()) {
                res.status = VerifiedRunStatus::Exhausted;
                res.reason = "synthesis failed in unverified mode";
                return res;
            }
            res.sample_rate = cand.sample_rate;
            res.stitched_pcm.insert(res.stitched_pcm.end(), cand.pcm.begin(), cand.pcm.end());
            res.segments.push_back({si, 1, seed, true, {}});
        }
        res.status = VerifiedRunStatus::UnverifiedPassThrough;
        res.reason = "ok";
        return res;
    }

    if (!asr_fn) {
        res.status = VerifiedRunStatus::MissingAsr;
        res.reason = "verified synthesis requires an ASR verifier callback";
        return res;
    }

    const size_t max_att = std::max<size_t>(1, policy.max_attempts);
    bool any_failed = false;

    for (size_t si = 0; si < segments.size(); ++si) {
        SegmentVerifySummary seg_sum;
        seg_sum.segment_index = si;
        bool seg_accepted = false;
        std::vector<float> best_pcm;
        int best_sr = 0;
        double best_wer = 1e9;

        for (size_t att = 0; att < max_att; ++att) {
            if (is_cancelled && is_cancelled()) {
                res.status = VerifiedRunStatus::Cancelled;
                res.reason = "cancelled during verified synthesis";
                return res;
            }
            ++seg_sum.attempts_used;
            const uint64_t seed = derive_attempt_seed(policy.base_seed, si, att);
            auto cand = synth_fn(segments[si], seed);
            if (!cand.ok) {
                seg_sum.final_report.outcome = VerifyOutcome::FailBadTermination;
                seg_sum.final_report.reason = "backend synthesis error";
                continue;
            }
            const auto metrics =
                measure_audio_metrics(cand.pcm.data(), cand.pcm.size(), cand.sample_rate, cand.terminated_cleanly);
            const auto asr_out = asr_fn(cand.pcm.data(), cand.pcm.size(), cand.sample_rate);
            if (!asr_out.ok) {
                seg_sum.final_report.outcome = VerifyOutcome::UncertainAsr;
                seg_sum.final_report.reason = "ASR verifier call failed";
                continue;
            }
            const auto rep =
                score_tts_candidate(segments[si], asr_out.transcript, asr_out.confidence, metrics, policy.thresholds);
            seg_sum.final_report = rep;
            if (rep.passed() && rep.wer < best_wer) {
                best_wer = rep.wer;
                best_pcm = std::move(cand.pcm);
                best_sr = cand.sample_rate;
                seg_sum.winning_seed = seed;
                seg_accepted = true;
                break; // first passing attempt accepted cleanly
            }
        }

        seg_sum.accepted = seg_accepted;
        res.segments.push_back(seg_sum);

        if (seg_accepted) {
            res.sample_rate = best_sr;
            res.stitched_pcm.insert(res.stitched_pcm.end(), best_pcm.begin(), best_pcm.end());
        } else {
            any_failed = true;
            // Never silently accept the last failed candidate!
            if (!policy.allow_partial_output) {
                res.stitched_pcm.clear();
                res.status = VerifiedRunStatus::Exhausted;
                res.reason = "segment exhausted bounded verification attempts";
                return res;
            }
        }
    }

    if (any_failed) {
        res.status = VerifiedRunStatus::PartialOutput;
        res.reason = "one or more segments failed verification (partial output returned explicitly)";
    } else {
        res.status = VerifiedRunStatus::Success;
        res.reason = "ok";
    }
    return res;
}

} // namespace core_tts_verify
