// core/asr_ensemble.h — header-only multi-model ASR ensemble (ROVER) and
// speaker-turn transfer utilities (issue #712).
//
// Two composable capabilities with zero external dependencies beyond C++17 and
// core/utf8.h + core/unicode_punct.h:
//
//   1. ROVER word-level alignment & voting (`rover_combine`) + deterministic
//      comparison JSON (`build_comparison_json`):
//      Aligns 2+ ASR hypothesis word streams into a confusion network via
//      deterministic Levenshtein DP anchored on the primary hypothesis, votes
//      per slot with confidence-weighted majority (deterministic tie-break
//      favoring the primary hypothesis; skips non-majority insertions), and
//      enforces monotonic word timestamps.
//
//   2. Segment/speaker timing transfer (`transfer_speaker_turns`):
//      Transfers speaker labels and turn boundaries from a diarizing reference
//      model (e.g. MOSS-Transcribe-Diarize `[start-end] S1: ...`) onto another
//      ASR model's segments by maximum time overlap (or monotonic text-anchor
//      projection when target segments lack fine timestamps), preserving target
//      ASR text verbatim and never fabricating word-level timestamps.

#pragma once

#include "unicode_punct.h"
#include "utf8.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace core_ensemble {

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

struct EnsembleWord {
    std::string text;
    int64_t t0 = -1;    // centiseconds; -1 if unavailable
    int64_t t1 = -1;    // centiseconds; -1 if unavailable
    float prob = -1.0f; // confidence in [0, 1]; -1 if unavailable
};

struct EnsembleHypothesis {
    std::string model;
    std::string text;
    std::vector<EnsembleWord> words; // optional; auto-tokenized from `text` if empty
};

struct ConfusionSlot {
    std::vector<std::string> candidates; // one per model; "" denotes NULL / epsilon
    std::vector<float> confidences;      // one per model; -1 if NULL or unavailable
    std::string winner;                  // "" when NULL wins (slot skipped in consensus)
    float score = 0.0f;
    int64_t t0 = -1;
    int64_t t1 = -1;
    bool agreed = false; // true when every model has the same normalized token
};

struct PairwiseAgreement {
    size_t model_a = 0;
    size_t model_b = 0;
    size_t matched_words = 0;
    size_t total_slots = 0;
    double agreement_rate = 1.0;
};

enum class TokenizerMode {
    Auto = 0,       // word-level for space-delimited scripts, char-level for CJK
    Whitespace = 1, // split strictly on whitespace
    Char = 2,       // split every non-whitespace Unicode codepoint individually
};

struct RoverOptions {
    // Weight on confidence in [0, 1]. Each vote contributes:
    //   (1 - alpha) + alpha * conf
    // With alpha = 0.5: a 2-of-3 majority always beats a single 1.0-confidence
    // voter, while in a 1-vs-1 tie the higher-confidence model wins (and equal
    // confidence deterministically favors the pivot hypothesis).
    float alpha = 0.5f;
    float default_confidence = 0.5f; // used when word.prob < 0
    float null_confidence = 0.3f;    // confidence weight for NULL votes
    bool preserve_primary_casing = true;
    // ENS01: When true and >= 3 hypotheses are supplied, select the medoid
    // hypothesis (minimum sum of normalized edit distances to all others) as
    // the confusion-network alignment pivot instead of blindly anchoring on
    // hypothesis 0. Makes ROVER resilient when model 0 hallucinates.
    bool use_medoid_pivot = true;
    TokenizerMode tokenizer_mode = TokenizerMode::Auto;
    // ENS03: Optional per-model vote weight multipliers (e.g. Bayes posteriors
    // from cross-model teacher-forced NLL rescoring). Empty = uniform 1.0.
    std::vector<float> model_weights;
};

struct HypothesisScoreMatrix {
    // nll[scorer_idx][hyp_idx]: length-calibrated mean NLL (-log P / L).
    // Values < 0 or NaN indicate unavailable scores.
    std::vector<std::vector<double>> nll;
    // Optional per-scorer weights (defaults to 1.0 for each scorer).
    std::vector<double> scorer_weights;
};

struct RoverResult {
    std::string consensus_text;
    std::vector<EnsembleWord> consensus_words;
    std::vector<ConfusionSlot> slots;
    std::vector<PairwiseAgreement> pairwise;
    double mean_agreement_rate = 1.0;
    size_t pivot_index = 0;               // model index used as alignment pivot
    std::vector<double> model_posteriors; // populated when model_weights/rescoring is used
};

struct CascadeInfo {
    bool enabled = false;
    bool early_exit = false;
    double agree_threshold = 1.0;
    double stage1_agreement = 1.0;
    size_t models_configured = 0;
    size_t models_executed = 0;
};

struct SpeakerTurn {
    int64_t t0 = 0; // centiseconds
    int64_t t1 = 0; // centiseconds
    std::string speaker;
    std::string text; // optional reference text (e.g. from MOSS-Transcribe-Diarize)
};

struct TargetSegment {
    int64_t t0 = -1; // centiseconds; -1 when untimed
    int64_t t1 = -1; // centiseconds; -1 when untimed
    std::string text;
    std::string speaker; // output: transferred speaker label (empty if unmatched)
};

struct TransferOptions {
    int64_t min_overlap_cs = 1; // minimum overlap (1 cs = 10 ms) to assign speaker
};

// ---------------------------------------------------------------------------
// UTF-8, CJK-aware tokenization & normalization
// ---------------------------------------------------------------------------

inline uint32_t decode_codepoint(const std::string& s, size_t i, size_t n) {
    uint32_t cp = (unsigned char)s[i] & (n == 1 ? 0x7Fu : n == 2 ? 0x1Fu : n == 3 ? 0x0Fu : 0x07u);
    for (size_t j = 1; j < n; ++j)
        cp = (cp << 6) | ((unsigned char)s[i + j] & 0x3Fu);
    return cp;
}

inline void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0u | (cp >> 6)));
        out.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000) {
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

inline bool is_whitespace_cp(uint32_t cp) {
    return cp <= 0x20 || cp == 0x7F || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

inline bool is_cjk_cp(uint32_t cp) {
    return (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0xFF66 && cp <= 0xFF9D) || (cp >= 0x20000 && cp <= 0x3134F);
}

inline std::string sanitize_utf8(const std::string& text) {
    std::string out = text;
    core_utf8::replace_invalid(out);
    return out;
}

inline std::string trim_whitespace(const std::string& text) {
    const std::string clean = sanitize_utf8(text);
    size_t start = 0;
    while (start < clean.size()) {
        const size_t n = core_utf8::sequence_length(clean, start);
        if (n == 0)
            break;
        if (!is_whitespace_cp(decode_codepoint(clean, start, n)))
            break;
        start += n;
    }
    size_t end = clean.size();
    while (end > start) {
        size_t pos = end - 1;
        while (pos > start && ((unsigned char)clean[pos] & 0xC0) == 0x80)
            --pos;
        const size_t n = core_utf8::sequence_length(clean, pos);
        if (n == 0 || pos + n != end)
            break;
        if (!is_whitespace_cp(decode_codepoint(clean, pos, n)))
            break;
        end = pos;
    }
    return clean.substr(start, end - start);
}

// Tokenize a transcript string into units according to `mode`:
//   - Auto: unspaced CJK characters are emitted individually while space-delimited
//     scripts stay word-level so Chinese/Japanese/mixed hypotheses align cleanly.
//   - Whitespace: split strictly on Unicode whitespace.
//   - Char: emit every non-whitespace Unicode codepoint individually.
inline std::vector<EnsembleWord> tokenize_text(const std::string& text, TokenizerMode mode = TokenizerMode::Auto) {
    const std::string clean = sanitize_utf8(text);
    std::vector<EnsembleWord> words;
    std::string cur;

    auto flush = [&]() {
        if (!cur.empty()) {
            EnsembleWord w;
            w.text = cur;
            words.push_back(std::move(w));
            cur.clear();
        }
    };

    for (size_t i = 0; i < clean.size();) {
        const size_t n = core_utf8::sequence_length(clean, i);
        if (n == 0) {
            ++i;
            continue;
        }
        const uint32_t cp = decode_codepoint(clean, i, n);
        if (is_whitespace_cp(cp)) {
            flush();
        } else if (mode == TokenizerMode::Char || (mode == TokenizerMode::Auto && is_cjk_cp(cp))) {
            flush();
            EnsembleWord w;
            w.text = clean.substr(i, n);
            words.push_back(std::move(w));
        } else {
            cur.append(clean, i, n);
        }
        i += n;
    }
    flush();
    return words;
}

// Normalize a token for alignment & voting equality:
//   - full-width ASCII -> ASCII
//   - ASCII uppercase -> lowercase
//   - strip leading/trailing Unicode punctuation
// Falls back to the trimmed surface form if the token is purely punctuation.
inline std::string normalize_token(const std::string& token) {
    const std::string trimmed = trim_whitespace(token);
    if (trimmed.empty())
        return "";

    std::vector<uint32_t> cps;
    for (size_t i = 0; i < trimmed.size();) {
        const size_t n = core_utf8::sequence_length(trimmed, i);
        if (n == 0) {
            ++i;
            continue;
        }
        uint32_t cp = decode_codepoint(trimmed, i, n);
        if (cp >= 0xFF01 && cp <= 0xFF5E)
            cp -= 0xFEE0;
        if (cp >= 'A' && cp <= 'Z')
            cp += 'a' - 'A';
        cps.push_back(cp);
        i += n;
    }

    size_t lo = 0;
    size_t hi = cps.size();
    while (lo < hi && core_unicode::is_punct_p(cps[lo]))
        ++lo;
    while (hi > lo && core_unicode::is_punct_p(cps[hi - 1]))
        --hi;

    if (lo == hi)
        return trimmed;

    std::string out;
    for (size_t k = lo; k < hi; ++k)
        append_utf8(out, cps[k]);
    return out;
}

inline bool starts_with_cjk(const std::string& s) {
    if (s.empty())
        return false;
    const size_t n = core_utf8::sequence_length(s, 0);
    return n > 0 && is_cjk_cp(decode_codepoint(s, 0, n));
}

inline bool ends_with_cjk(const std::string& s) {
    if (s.empty())
        return false;
    size_t pos = s.size() - 1;
    while (pos > 0 && ((unsigned char)s[pos] & 0xC0) == 0x80)
        --pos;
    const size_t n = core_utf8::sequence_length(s, pos);
    return n > 0 && is_cjk_cp(decode_codepoint(s, pos, n));
}

// Join consensus words into a readable transcript string, omitting spaces
// between adjacent CJK tokens while keeping spaces for Latin/mixed scripts.
inline std::string join_words(const std::vector<EnsembleWord>& words) {
    std::string out;
    for (const auto& w : words) {
        const std::string t = trim_whitespace(w.text);
        if (t.empty())
            continue;
        if (!out.empty() && !(ends_with_cjk(out) && starts_with_cjk(t)))
            out.push_back(' ');
        out += t;
    }
    return out;
}

// ---------------------------------------------------------------------------
// ROVER word-level alignment & voting
// ---------------------------------------------------------------------------

inline float clamp_prob(float p, float fallback) {
    if (p < 0.0f || std::isnan(p))
        return fallback;
    if (p > 1.0f)
        return 1.0f;
    return p;
}

// Compute Levenshtein edit distance between two normalized token sequences.
inline size_t edit_distance_tokens(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    const size_t n = a.size();
    const size_t m = b.size();
    if (n == 0)
        return m;
    if (m == 0)
        return n;
    std::vector<size_t> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j)
        prev[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            const size_t cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        prev.swap(cur);
    }
    return prev[m];
}

// Normalized agreement rate in [0, 1] between two hypotheses:
//   1.0 - edit_distance(norm_a, norm_b) / max(len_a, len_b)
// Returns 1.0 when both hypotheses are empty.
inline double normalized_agreement_rate(const EnsembleHypothesis& a, const EnsembleHypothesis& b,
                                        TokenizerMode mode = TokenizerMode::Auto) {
    auto extract_norm = [mode](const EnsembleHypothesis& h) {
        std::vector<std::string> out;
        if (!h.words.empty() && mode == TokenizerMode::Auto) {
            out.reserve(h.words.size());
            for (const auto& w : h.words) {
                const std::string t = normalize_token(w.text);
                if (!t.empty())
                    out.push_back(t);
            }
        } else {
            const auto toks = tokenize_text(h.text, mode);
            out.reserve(toks.size());
            for (const auto& w : toks) {
                const std::string t = normalize_token(w.text);
                if (!t.empty())
                    out.push_back(t);
            }
        }
        return out;
    };
    const auto na = extract_norm(a);
    const auto nb = extract_norm(b);
    const size_t denom = std::max(na.size(), nb.size());
    if (denom == 0)
        return 1.0;
    const size_t dist = edit_distance_tokens(na, nb);
    const double rate = 1.0 - (double)dist / (double)denom;
    return rate < 0.0 ? 0.0 : rate;
}

// Stage-1 agreement gate for 2-model cascade early exit.
inline bool should_cascade_early_exit(const EnsembleHypothesis& a, const EnsembleHypothesis& b, double threshold = 1.0,
                                      double* out_agreement = nullptr, TokenizerMode mode = TokenizerMode::Auto) {
    const double clamped_thr = std::max(0.0, std::min(1.0, threshold));
    const double agree = normalized_agreement_rate(a, b, mode);
    if (out_agreement)
        *out_agreement = agree;
    return agree + 1e-9 >= clamped_thr;
}

// Select the medoid hypothesis index: the model minimizing the sum of
// normalized edit distances to all other models (deterministic lowest-index
// tie-break; returns 0 for < 3 models).
inline size_t select_medoid_pivot(const std::vector<std::vector<std::string>>& norm_streams) {
    const size_t n = norm_streams.size();
    if (n < 3)
        return 0;
    size_t best_idx = 0;
    double best_sum = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < n; ++j) {
            if (i == j)
                continue;
            const size_t denom = std::max(norm_streams[i].size(), norm_streams[j].size());
            if (denom > 0)
                sum += (double)edit_distance_tokens(norm_streams[i], norm_streams[j]) / (double)denom;
        }
        if (sum + 1e-9 < best_sum) {
            best_sum = sum;
            best_idx = i;
        }
    }
    return best_idx;
}

// Compute normalized Bayes posterior weights over hypotheses from a
// cross-model teacher-forced NLL score matrix (ENS03).
// Each valid scorer (finite non-negative NLL for every hypothesis) is shifted
// by its per-utterance minimum NLL so heterogeneous vocabularies/scales align
// cleanly, then aggregated with `scorer_weights` and mapped via softmax(-E / T).
// Returns uniform weights (1/H) when no valid scorer is available.
inline std::vector<double> compute_bayes_posteriors(const HypothesisScoreMatrix& scores, double temperature = 1.0) {
    size_t n_hyps = 0;
    for (const auto& row : scores.nll) {
        if (row.size() > n_hyps)
            n_hyps = row.size();
    }
    if (n_hyps == 0)
        return {};

    std::vector<double> energy(n_hyps, 0.0);
    double total_scorer_weight = 0.0;

    for (size_t s = 0; s < scores.nll.size(); ++s) {
        const auto& row = scores.nll[s];
        if (row.size() != n_hyps)
            continue;
        const double sw =
            (s < scores.scorer_weights.size() && scores.scorer_weights[s] > 0.0) ? scores.scorer_weights[s] : 1.0;
        bool valid = true;
        double min_nll = std::numeric_limits<double>::infinity();
        for (size_t h = 0; h < n_hyps; ++h) {
            if (std::isnan(row[h]) || std::isinf(row[h]) || row[h] < 0.0) {
                valid = false;
                break;
            }
            if (row[h] < min_nll)
                min_nll = row[h];
        }
        if (!valid)
            continue;
        for (size_t h = 0; h < n_hyps; ++h)
            energy[h] += sw * (row[h] - min_nll);
        total_scorer_weight += sw;
    }

    if (total_scorer_weight <= 0.0)
        return std::vector<double>(n_hyps, 1.0 / (double)n_hyps);

    const double temp = std::max(1e-3, std::isnan(temperature) ? 1.0 : temperature);
    double min_e = std::numeric_limits<double>::infinity();
    for (size_t h = 0; h < n_hyps; ++h) {
        energy[h] /= total_scorer_weight;
        if (energy[h] < min_e)
            min_e = energy[h];
    }

    std::vector<double> post(n_hyps, 0.0);
    double sum_p = 0.0;
    for (size_t h = 0; h < n_hyps; ++h) {
        const double z = -(energy[h] - min_e) / temp;
        post[h] = std::exp(std::max(-60.0, z));
        sum_p += post[h];
    }
    if (sum_p <= 0.0 || std::isnan(sum_p))
        return std::vector<double>(n_hyps, 1.0 / (double)n_hyps);
    for (size_t h = 0; h < n_hyps; ++h)
        post[h] /= sum_p;
    return post;
}

// Return the index of the highest-posterior hypothesis (deterministic lowest-index tie-break).
inline size_t select_best_by_posterior(const std::vector<double>& posteriors) {
    size_t best = 0;
    double best_p = -1.0;
    for (size_t i = 0; i < posteriors.size(); ++i) {
        if (posteriors[i] > best_p + 1e-12) {
            best_p = posteriors[i];
            best = i;
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// ENS05: Bidirectional Reverse Acoustic Grounding (Bayes-READ fusion)
// ---------------------------------------------------------------------------
// Combines forward ASR NLLs (`-log P_ASR(y | x) / L`) with reference-free
// reverse acoustic-discrepancy NLLs (`-log P_TTS(x_tok | y) / T`, supporting
// single- or multi-manifold weighted audio references via `scorer_weights`).
struct BidirectionalScoreInputs {
    HypothesisScoreMatrix forward_nll;
    HypothesisScoreMatrix reverse_nll;
    double forward_weight = 1.0;
    double reverse_weight = 1.0;
};

inline bool aggregate_normalized_energy(const HypothesisScoreMatrix& scores, size_t n_hyps,
                                        std::vector<double>& out_energy) {
    out_energy.assign(n_hyps, 0.0);
    double total_w = 0.0;
    for (size_t s = 0; s < scores.nll.size(); ++s) {
        const auto& row = scores.nll[s];
        if (row.size() != n_hyps)
            continue;
        const double sw =
            (s < scores.scorer_weights.size() && scores.scorer_weights[s] > 0.0) ? scores.scorer_weights[s] : 1.0;
        bool valid = true;
        double min_nll = std::numeric_limits<double>::infinity();
        for (size_t h = 0; h < n_hyps; ++h) {
            if (std::isnan(row[h]) || std::isinf(row[h]) || row[h] < 0.0) {
                valid = false;
                break;
            }
            if (row[h] < min_nll)
                min_nll = row[h];
        }
        if (!valid)
            continue;
        for (size_t h = 0; h < n_hyps; ++h)
            out_energy[h] += sw * (row[h] - min_nll);
        total_w += sw;
    }
    if (total_w <= 0.0)
        return false;
    for (size_t h = 0; h < n_hyps; ++h)
        out_energy[h] /= total_w;
    return true;
}

inline std::vector<double> compute_bidirectional_posteriors(const BidirectionalScoreInputs& in,
                                                            double temperature = 1.0) {
    size_t n_hyps = 0;
    for (const auto& r : in.forward_nll.nll)
        n_hyps = std::max(n_hyps, r.size());
    for (const auto& r : in.reverse_nll.nll)
        n_hyps = std::max(n_hyps, r.size());
    if (n_hyps == 0)
        return {};

    std::vector<double> e_fwd, e_rev;
    const bool have_fwd = (in.forward_weight > 0.0) && aggregate_normalized_energy(in.forward_nll, n_hyps, e_fwd);
    const bool have_rev = (in.reverse_weight > 0.0) && aggregate_normalized_energy(in.reverse_nll, n_hyps, e_rev);
    if (!have_fwd && !have_rev)
        return std::vector<double>(n_hyps, 1.0 / (double)n_hyps);

    std::vector<double> combined(n_hyps, 0.0);
    const double w_sum = (have_fwd ? in.forward_weight : 0.0) + (have_rev ? in.reverse_weight : 0.0);
    double min_e = std::numeric_limits<double>::infinity();
    for (size_t h = 0; h < n_hyps; ++h) {
        double e = 0.0;
        if (have_fwd)
            e += in.forward_weight * e_fwd[h];
        if (have_rev)
            e += in.reverse_weight * e_rev[h];
        combined[h] = e / w_sum;
        if (combined[h] < min_e)
            min_e = combined[h];
    }

    const double temp = std::max(1e-3, std::isnan(temperature) ? 1.0 : temperature);
    std::vector<double> post(n_hyps, 0.0);
    double sum_p = 0.0;
    for (size_t h = 0; h < n_hyps; ++h) {
        post[h] = std::exp(std::max(-60.0, -(combined[h] - min_e) / temp));
        sum_p += post[h];
    }
    if (sum_p <= 0.0 || std::isnan(sum_p))
        return std::vector<double>(n_hyps, 1.0 / (double)n_hyps);
    for (size_t h = 0; h < n_hyps; ++h)
        post[h] /= sum_p;
    return post;
}

// Lightweight reference-free speaking-rate / duration discrepancy fallback
// (penalizes hallucination loops or empty drops relative to audio duration).
inline std::vector<double> compute_acoustic_duration_discrepancy(const std::vector<EnsembleHypothesis>& hyps,
                                                                 double audio_duration_s,
                                                                 double target_chars_per_sec = 14.0) {
    std::vector<double> disc(hyps.size(), 0.0);
    if (audio_duration_s <= 0.05 || target_chars_per_sec <= 0.0)
        return disc;
    const double denom = std::max(0.5, audio_duration_s);
    for (size_t i = 0; i < hyps.size(); ++i) {
        size_t non_space_chars = 0;
        const std::string clean = sanitize_utf8(hyps[i].text);
        for (size_t p = 0; p < clean.size();) {
            const size_t n = core_utf8::sequence_length(clean, p);
            if (n == 0) {
                ++p;
                continue;
            }
            if (!is_whitespace_cp(decode_codepoint(clean, p, n)))
                ++non_space_chars;
            p += n;
        }
        const double expected_s = (double)non_space_chars / target_chars_per_sec;
        disc[i] = std::fabs(expected_s - audio_duration_s) / denom;
    }
    return disc;
}

inline RoverResult rover_combine(const std::vector<EnsembleHypothesis>& hypotheses, const RoverOptions& opts = {}) {
    RoverResult result;
    const size_t n_models = hypotheses.size();
    if (n_models == 0)
        return result;

    // 1. Extract word streams (auto-tokenizing from text when words are empty
    //    or when an explicit non-Auto tokenizer mode is requested).
    std::vector<std::vector<EnsembleWord>> streams(n_models);
    std::vector<std::vector<std::string>> norm_streams(n_models);
    for (size_t m = 0; m < n_models; ++m) {
        if (!hypotheses[m].words.empty() && opts.tokenizer_mode == TokenizerMode::Auto) {
            for (const auto& w : hypotheses[m].words) {
                const std::string t = trim_whitespace(w.text);
                if (t.empty())
                    continue;
                EnsembleWord cw = w;
                cw.text = t;
                streams[m].push_back(std::move(cw));
            }
        } else {
            streams[m] = tokenize_text(hypotheses[m].text, opts.tokenizer_mode);
        }
        norm_streams[m].reserve(streams[m].size());
        for (const auto& w : streams[m])
            norm_streams[m].push_back(normalize_token(w.text));
    }

    // Select alignment pivot: medoid hypothesis (when enabled and >= 3 models)
    // or primary hypothesis 0.
    const size_t pivot = (opts.use_medoid_pivot && n_models >= 3) ? select_medoid_pivot(norm_streams) : 0;
    result.pivot_index = pivot;

    // Build alignment order starting with `pivot`, followed by remaining models
    // in ascending original index order.
    std::vector<size_t> align_order;
    align_order.reserve(n_models);
    align_order.push_back(pivot);
    for (size_t m = 0; m < n_models; ++m) {
        if (m != pivot)
            align_order.push_back(m);
    }

    // Internal confusion-network slot during progressive alignment.
    // Entries are always indexed by original model index [0..n_models-1].
    struct NetEntry {
        bool present = false;
        EnsembleWord word;
        std::string norm;
    };
    struct NetSlot {
        std::vector<NetEntry> entries; // fixed size == n_models
    };

    // Initialize confusion network from the chosen pivot hypothesis.
    std::vector<NetSlot> net;
    net.reserve(streams[pivot].size());
    for (size_t i = 0; i < streams[pivot].size(); ++i) {
        NetSlot slot;
        slot.entries.resize(n_models);
        NetEntry e;
        e.present = true;
        e.word = streams[pivot][i];
        e.norm = norm_streams[pivot][i];
        slot.entries[pivot] = std::move(e);
        net.push_back(std::move(slot));
    }

    // 2. Progressively align each remaining hypothesis onto the confusion network
    //    via deterministic Levenshtein DP.
    for (size_t step_idx = 1; step_idx < n_models; ++step_idx) {
        const size_t m = align_order[step_idx];
        const size_t R = net.size();
        const size_t C = streams[m].size();

        auto slot_matches = [&](size_t r, size_t c) -> bool {
            const std::string& target = norm_streams[m][c];
            for (const auto& e : net[r].entries) {
                if (e.present && e.norm == target)
                    return true;
            }
            return false;
        };

        // DP cost table (R+1) x (C+1) and backpointers:
        //   0 = diag (match/sub), 1 = up (deletion in model m), 2 = left (insertion in model m)
        const size_t stride = C + 1;
        std::vector<int> dp((R + 1) * stride, 0);
        std::vector<uint8_t> bp((R + 1) * stride, 0);

        for (size_t r = 1; r <= R; ++r) {
            dp[r * stride] = (int)r;
            bp[r * stride] = 1;
        }
        for (size_t c = 1; c <= C; ++c) {
            dp[c] = (int)c;
            bp[c] = 2;
        }

        for (size_t r = 1; r <= R; ++r) {
            for (size_t c = 1; c <= C; ++c) {
                const int sub_cost = dp[(r - 1) * stride + (c - 1)] + (slot_matches(r - 1, c - 1) ? 0 : 1);
                const int del_cost = dp[(r - 1) * stride + c] + 1;
                const int ins_cost = dp[r * stride + (c - 1)] + 1;

                // Deterministic tie-break: diagonal (match/sub) < deletion < insertion.
                int best = sub_cost;
                uint8_t dir = 0;
                if (del_cost < best) {
                    best = del_cost;
                    dir = 1;
                }
                if (ins_cost < best) {
                    best = ins_cost;
                    dir = 2;
                }
                dp[r * stride + c] = best;
                bp[r * stride + c] = dir;
            }
        }

        // Backtrack alignment path.
        struct Step {
            uint8_t dir; // 0 = diag, 1 = del, 2 = ins
            size_t r;
            size_t c;
        };
        std::vector<Step> path;
        path.reserve(R + C);
        size_t r = R;
        size_t c = C;
        while (r > 0 || c > 0) {
            const uint8_t dir = bp[r * stride + c];
            if (dir == 0) {
                path.push_back({0, r - 1, c - 1});
                --r;
                --c;
            } else if (dir == 1) {
                path.push_back({1, r - 1, c});
                --r;
            } else {
                path.push_back({2, r, c - 1});
                --c;
            }
        }
        std::reverse(path.begin(), path.end());

        // Rebuild network with model m populated at its original index `m`.
        std::vector<NetSlot> next_net;
        next_net.reserve(path.size());
        for (const auto& step : path) {
            if (step.dir == 0) {
                NetSlot slot = std::move(net[step.r]);
                NetEntry e;
                e.present = true;
                e.word = streams[m][step.c];
                e.norm = norm_streams[m][step.c];
                slot.entries[m] = std::move(e);
                next_net.push_back(std::move(slot));
            } else if (step.dir == 1) {
                NetSlot slot = std::move(net[step.r]);
                slot.entries[m] = NetEntry{};
                next_net.push_back(std::move(slot));
            } else {
                NetSlot slot;
                slot.entries.resize(n_models); // all other models have NULL here
                NetEntry e;
                e.present = true;
                e.word = streams[m][step.c];
                e.norm = norm_streams[m][step.c];
                slot.entries[m] = std::move(e);
                next_net.push_back(std::move(slot));
            }
        }
        net.swap(next_net);
    }

    // 3. Vote per slot.
    const float alpha = std::max(0.0f, std::min(1.0f, opts.alpha));
    const bool have_model_weights = (opts.model_weights.size() == n_models);
    if (have_model_weights) {
        result.model_posteriors.resize(n_models);
        for (size_t m = 0; m < n_models; ++m)
            result.model_posteriors[m] = (double)std::max(0.0f, opts.model_weights[m]);
    }
    result.slots.reserve(net.size());

    for (const auto& nslot : net) {
        ConfusionSlot cslot;
        cslot.candidates.resize(n_models);
        cslot.confidences.resize(n_models, -1.0f);

        struct VoteBucket {
            float score = 0.0f;
            size_t count = 0;
            size_t first_model = std::numeric_limits<size_t>::max();
            bool pivot_voted = false;
            std::string surface;
            float best_surface_conf = -2.0f;
        };
        // Ordered map for 100% deterministic iteration.
        std::map<std::string, VoteBucket> buckets;
        size_t non_null_votes = 0;
        size_t null_votes = 0;
        float null_score = 0.0f;

        for (size_t m = 0; m < n_models; ++m) {
            const float mw = have_model_weights ? std::max(0.0f, opts.model_weights[m]) : 1.0f;
            const auto& e = nslot.entries[m];
            if (e.present) {
                ++non_null_votes;
                cslot.candidates[m] = e.word.text;
                cslot.confidences[m] = e.word.prob;
                const float conf = clamp_prob(e.word.prob, opts.default_confidence);
                const float w = mw * ((1.0f - alpha) + alpha * conf);
                auto& b = buckets[e.norm];
                b.score += w;
                b.count += 1;
                if (m < b.first_model)
                    b.first_model = m;
                if (m == pivot) {
                    b.pivot_voted = true;
                    if (opts.preserve_primary_casing) {
                        b.surface = e.word.text;
                        b.best_surface_conf = 2.0f; // pin pivot surface form
                    }
                }
                if (conf > b.best_surface_conf) {
                    b.best_surface_conf = conf;
                    b.surface = e.word.text;
                }
            } else {
                ++null_votes;
                cslot.candidates[m] = "";
                cslot.confidences[m] = -1.0f;
                null_score += mw * ((1.0f - alpha) + alpha * opts.null_confidence);
            }
        }

        // Check full agreement across all models.
        cslot.agreed = (null_votes == 0 && buckets.size() == 1);

        // Pick best non-null bucket with deterministic tie-breaking:
        //   1. higher score (within 1e-6 tolerance)
        //   2. pivot hypothesis voted for it
        //   3. higher vote count
        //   4. lower first_model index
        std::string best_norm;
        const VoteBucket* best_bucket = nullptr;
        for (const auto& kv : buckets) {
            const auto& cand = kv.second;
            if (!best_bucket) {
                best_norm = kv.first;
                best_bucket = &cand;
                continue;
            }
            const float diff = cand.score - best_bucket->score;
            bool better = false;
            if (diff > 1e-6f) {
                better = true;
            } else if (std::fabs(diff) <= 1e-6f) {
                if (cand.pivot_voted != best_bucket->pivot_voted)
                    better = cand.pivot_voted;
                else if (cand.count != best_bucket->count)
                    better = cand.count > best_bucket->count;
                else
                    better = cand.first_model < best_bucket->first_model;
            }
            if (better) {
                best_norm = kv.first;
                best_bucket = &cand;
            }
        }

        // Determine whether NULL wins:
        //   - If pivot is NULL (an insertion by non-pivot model(s)), skip
        //     unless a strict majority of models (> M/2) agree on a non-null word.
        //   - Otherwise, NULL wins if its score strictly beats best_bucket, or
        //     ties when pivot voted NULL.
        const bool pivot_is_null = !nslot.entries[pivot].present;
        bool null_wins = (!best_bucket);
        if (!null_wins && pivot_is_null && non_null_votes * 2 <= n_models) {
            null_wins = true;
        }
        if (!null_wins && null_votes > 0) {
            const float diff = null_score - best_bucket->score;
            if (diff > 1e-6f) {
                null_wins = true;
            } else if (std::fabs(diff) <= 1e-6f && pivot_is_null) {
                null_wins = true;
            }
        }

        if (null_wins) {
            cslot.winner = "";
            cslot.score = null_score;
        } else {
            cslot.winner = best_bucket->surface;
            cslot.score = best_bucket->score;

            // Compute consensus word timestamp & confidence from agreeing voters.
            int64_t sum_t0 = 0;
            int64_t sum_t1 = 0;
            size_t n_timed = 0;
            float sum_prob = 0.0f;
            size_t n_prob = 0;
            for (size_t m = 0; m < n_models; ++m) {
                const auto& e = nslot.entries[m];
                if (e.present && e.norm == best_norm) {
                    if (e.word.t0 >= 0 && e.word.t1 >= e.word.t0) {
                        sum_t0 += e.word.t0;
                        sum_t1 += e.word.t1;
                        ++n_timed;
                    }
                    if (e.word.prob >= 0.0f && !std::isnan(e.word.prob)) {
                        sum_prob += std::min(1.0f, e.word.prob);
                        ++n_prob;
                    }
                }
            }
            // Fallback to any timed model in the slot if agreeing voters lacked timestamps.
            if (n_timed == 0) {
                for (size_t m = 0; m < n_models; ++m) {
                    const auto& e = nslot.entries[m];
                    if (e.present && e.word.t0 >= 0 && e.word.t1 >= e.word.t0) {
                        sum_t0 += e.word.t0;
                        sum_t1 += e.word.t1;
                        ++n_timed;
                    }
                }
            }

            EnsembleWord cw;
            cw.text = cslot.winner;
            if (n_timed > 0) {
                cw.t0 = sum_t0 / (int64_t)n_timed;
                cw.t1 = std::max(cw.t0, sum_t1 / (int64_t)n_timed);
            }
            if (n_prob > 0)
                cw.prob = sum_prob / (float)n_prob;

            cslot.t0 = cw.t0;
            cslot.t1 = cw.t1;
            result.consensus_words.push_back(std::move(cw));
        }
        result.slots.push_back(std::move(cslot));
    }

    // 4. Enforce monotonic timestamps on consensus_words (and mirror to slots).
    int64_t prev_end = 0;
    bool have_prev = false;
    size_t cw_idx = 0;
    for (auto& slot : result.slots) {
        if (slot.winner.empty())
            continue;
        auto& w = result.consensus_words[cw_idx++];
        if (w.t0 >= 0) {
            if (have_prev && w.t0 < prev_end)
                w.t0 = prev_end;
            if (w.t1 < w.t0)
                w.t1 = w.t0;
            prev_end = w.t1;
            have_prev = true;
            slot.t0 = w.t0;
            slot.t1 = w.t1;
        }
    }

    result.consensus_text = join_words(result.consensus_words);

    // 5. Pairwise word-agreement rates over the confusion network.
    if (n_models >= 2) {
        double sum_rates = 0.0;
        for (size_t a = 0; a < n_models; ++a) {
            for (size_t b = a + 1; b < n_models; ++b) {
                PairwiseAgreement pa;
                pa.model_a = a;
                pa.model_b = b;
                for (const auto& nslot : net) {
                    const auto& ea = nslot.entries[a];
                    const auto& eb = nslot.entries[b];
                    if (!ea.present && !eb.present)
                        continue;
                    ++pa.total_slots;
                    if (ea.present && eb.present && ea.norm == eb.norm)
                        ++pa.matched_words;
                }
                pa.agreement_rate = pa.total_slots > 0 ? (double)pa.matched_words / (double)pa.total_slots : 1.0;
                sum_rates += pa.agreement_rate;
                result.pairwise.push_back(pa);
            }
        }
        result.mean_agreement_rate = result.pairwise.empty() ? 1.0 : sum_rates / (double)result.pairwise.size();
    }

    return result;
}

// ---------------------------------------------------------------------------
// Deterministic comparison JSON builder
// ---------------------------------------------------------------------------

inline std::string json_escape(const std::string& raw) {
    const std::string s = sanitize_utf8(raw);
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
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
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

inline std::string format_fixed4(double v) {
    if (std::isnan(v) || std::isinf(v))
        return "0.0000";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", v);
    return buf;
}

inline std::string build_comparison_json(const std::vector<EnsembleHypothesis>& hypotheses, const RoverResult& result,
                                         const CascadeInfo* cascade = nullptr) {
    std::string out;
    out.reserve(1024 + result.slots.size() * 96);

    out += "{\n";
    out += "  \"pivot_index\": " + std::to_string(result.pivot_index) + ",\n";
    if (!result.model_posteriors.empty()) {
        out += "  \"model_posteriors\": [";
        for (size_t i = 0; i < result.model_posteriors.size(); ++i) {
            out += format_fixed4(result.model_posteriors[i]);
            if (i + 1 < result.model_posteriors.size())
                out += ", ";
        }
        out += "],\n";
    }
    if (cascade != nullptr) {
        out += "  \"cascade\": {\n";
        out += "    \"enabled\": " + std::string(cascade->enabled ? "true" : "false") + ",\n";
        out += "    \"early_exit\": " + std::string(cascade->early_exit ? "true" : "false") + ",\n";
        out += "    \"agree_threshold\": " + format_fixed4(cascade->agree_threshold) + ",\n";
        out += "    \"stage1_agreement\": " + format_fixed4(cascade->stage1_agreement) + ",\n";
        out += "    \"models_configured\": " + std::to_string(cascade->models_configured) + ",\n";
        out += "    \"models_executed\": " + std::to_string(cascade->models_executed) + "\n";
        out += "  },\n";
    }

    // models
    out += "  \"models\": [\n";
    for (size_t i = 0; i < hypotheses.size(); ++i) {
        const size_t wc =
            hypotheses[i].words.empty() ? tokenize_text(hypotheses[i].text).size() : hypotheses[i].words.size();
        out += "    {\"index\": " + std::to_string(i) + ", \"model\": \"" + json_escape(hypotheses[i].model) +
               "\", \"text\": \"" + json_escape(hypotheses[i].text) + "\", \"word_count\": " + std::to_string(wc) + "}";
        if (i + 1 < hypotheses.size())
            out += ",";
        out += "\n";
    }
    out += "  ],\n";

    // pairwise_agreement
    out += "  \"pairwise_agreement\": [\n";
    for (size_t i = 0; i < result.pairwise.size(); ++i) {
        const auto& p = result.pairwise[i];
        const std::string ma = p.model_a < hypotheses.size() ? hypotheses[p.model_a].model : "";
        const std::string mb = p.model_b < hypotheses.size() ? hypotheses[p.model_b].model : "";
        out += "    {\"model_a\": \"" + json_escape(ma) + "\", \"model_b\": \"" + json_escape(mb) +
               "\", \"matched_words\": " + std::to_string(p.matched_words) +
               ", \"total_slots\": " + std::to_string(p.total_slots) +
               ", \"agreement_rate\": " + format_fixed4(p.agreement_rate) + "}";
        if (i + 1 < result.pairwise.size())
            out += ",";
        out += "\n";
    }
    out += "  ],\n";
    out += "  \"mean_agreement_rate\": " + format_fixed4(result.mean_agreement_rate) + ",\n";

    // consensus
    out += "  \"consensus\": {\n";
    out += "    \"text\": \"" + json_escape(result.consensus_text) + "\",\n";
    out += "    \"words\": [\n";
    for (size_t i = 0; i < result.consensus_words.size(); ++i) {
        const auto& w = result.consensus_words[i];
        out += "      {\"text\": \"" + json_escape(w.text) + "\", \"t0_cs\": " + std::to_string(w.t0) +
               ", \"t1_cs\": " + std::to_string(w.t1) + ", \"prob\": " + format_fixed4(w.prob) + "}";
        if (i + 1 < result.consensus_words.size())
            out += ",";
        out += "\n";
    }
    out += "    ]\n";
    out += "  },\n";

    // confusion-network slots
    out += "  \"slots\": [\n";
    for (size_t s = 0; s < result.slots.size(); ++s) {
        const auto& slot = result.slots[s];
        out += "    {\"index\": " + std::to_string(s) + ", \"candidates\": [";
        for (size_t m = 0; m < slot.candidates.size(); ++m) {
            out += "\"" + json_escape(slot.candidates[m]) + "\"";
            if (m + 1 < slot.candidates.size())
                out += ", ";
        }
        out += "], \"winner\": \"" + json_escape(slot.winner) + "\", \"agreed\": " + (slot.agreed ? "true" : "false") +
               ", \"t0_cs\": " + std::to_string(slot.t0) + ", \"t1_cs\": " + std::to_string(slot.t1) + "}";
        if (s + 1 < result.slots.size())
            out += ",";
        out += "\n";
    }
    out += "  ]\n";

    out += "}\n";
    return out;
}

// ---------------------------------------------------------------------------
// Segment / speaker timing transfer (Issue #712 Part 1)
// ---------------------------------------------------------------------------

// Parse a timestamp token ("MM:SS.ss", "HH:MM:SS.ss", or "SS.ss") into
// centiseconds, or -1 if invalid.
inline int64_t parse_timestamp_cs(const std::string& raw) {
    const std::string s = trim_whitespace(raw);
    if (s.empty())
        return -1;
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= s.size()) {
        const size_t colon = s.find(':', start);
        if (colon == std::string::npos) {
            parts.push_back(s.substr(start));
            break;
        }
        parts.push_back(s.substr(start, colon - start));
        start = colon + 1;
    }
    if (parts.empty() || parts.size() > 3)
        return -1;

    auto parse_double = [](const std::string& p, double& out) -> bool {
        if (p.empty())
            return false;
        char* end = nullptr;
        out = std::strtod(p.c_str(), &end);
        return end != p.c_str() && *end == '\0' && std::isfinite(out) && out >= 0.0;
    };

    double sec = 0.0;
    if (parts.size() == 1) {
        if (!parse_double(parts[0], sec))
            return -1;
    } else if (parts.size() == 2) {
        double m = 0.0, s_val = 0.0;
        if (!parse_double(parts[0], m) || !parse_double(parts[1], s_val))
            return -1;
        sec = m * 60.0 + s_val;
    } else {
        double h = 0.0, m = 0.0, s_val = 0.0;
        if (!parse_double(parts[0], h) || !parse_double(parts[1], m) || !parse_double(parts[2], s_val))
            return -1;
        sec = h * 3600.0 + m * 60.0 + s_val;
    }
    return (int64_t)std::llround(sec * 100.0);
}

// Parse MOSS-Transcribe-Diarize style lines:
//   "[00:00.00-00:03.50] S1: Hello there"
//   "[0.00-3.50] S2: Hi!"
inline std::vector<SpeakerTurn> parse_moss_diarize_turns(const std::string& transcript) {
    std::vector<SpeakerTurn> turns;
    size_t pos = 0;
    while (pos < transcript.size()) {
        size_t eol = transcript.find('\n', pos);
        if (eol == std::string::npos)
            eol = transcript.size();
        const std::string line = trim_whitespace(transcript.substr(pos, eol - pos));
        pos = eol + 1;
        if (line.empty() || line[0] != '[')
            continue;
        const size_t rb = line.find(']');
        if (rb == std::string::npos)
            continue;
        const std::string span = line.substr(1, rb - 1);
        const size_t dash = span.find('-');
        if (dash == std::string::npos)
            continue;
        const int64_t t0 = parse_timestamp_cs(span.substr(0, dash));
        const int64_t t1 = parse_timestamp_cs(span.substr(dash + 1));
        if (t0 < 0 || t1 <= t0)
            continue;
        const std::string rest = trim_whitespace(line.substr(rb + 1));
        const size_t colon = rest.find(':');
        if (colon == std::string::npos)
            continue;
        SpeakerTurn turn;
        turn.t0 = t0;
        turn.t1 = t1;
        turn.speaker = trim_whitespace(rest.substr(0, colon));
        turn.text = trim_whitespace(rest.substr(colon + 1));
        if (!turn.speaker.empty())
            turns.push_back(std::move(turn));
    }
    return turns;
}

inline size_t token_overlap_score(const std::vector<std::string>& a, const std::vector<std::string>& b) {
    if (a.empty() || b.empty())
        return 0;
    // Count multiset intersection deterministically via sorted copies.
    std::vector<std::string> sa = a;
    std::vector<std::string> sb = b;
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    size_t i = 0, j = 0, hits = 0;
    while (i < sa.size() && j < sb.size()) {
        if (sa[i] == sb[j]) {
            ++hits;
            ++i;
            ++j;
        } else if (sa[i] < sb[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return hits;
}

// Transfer speaker labels and turn boundaries from reference_turns (e.g. from
// MOSS-Transcribe-Diarize) onto target_segments (from another ASR model):
//   - Timed target segments (t0 >= 0 && t1 > t0): assign the speaker of the
//     reference turn with maximum time overlap (>= min_overlap_cs). Unmatched
//     silence keeps an empty speaker label.
//   - Untimed target segments (t0 < 0 || t1 <= t0): project monotonically onto
//     reference turns via normalized text-anchor overlap (falling back to
//     monotonic proportional turn mapping when no text overlap exists),
//     transferring both speaker label and turn boundaries [t0, t1].
//   - Target ASR text is always preserved verbatim; word-level timestamps are
//     never fabricated.
//   - Output segment timestamps are guaranteed monotonic (t0 <= t1 and
//     out[i].t0 >= out[i-1].t0 for all timed segments).
inline std::vector<TargetSegment> transfer_speaker_turns(const std::vector<SpeakerTurn>& reference_turns,
                                                         const std::vector<TargetSegment>& target_segments,
                                                         const TransferOptions& opts = {}) {
    std::vector<TargetSegment> out = target_segments;
    for (auto& seg : out)
        seg.speaker.clear();

    // Filter and sort valid reference turns chronologically.
    std::vector<SpeakerTurn> turns;
    turns.reserve(reference_turns.size());
    for (const auto& t : reference_turns) {
        if (t.t0 >= 0 && t.t1 > t.t0 && !t.speaker.empty())
            turns.push_back(t);
    }
    std::stable_sort(turns.begin(), turns.end(), [](const SpeakerTurn& a, const SpeakerTurn& b) {
        return a.t0 != b.t0 ? a.t0 < b.t0 : a.t1 < b.t1;
    });

    if (turns.empty() || out.empty())
        return out;

    // Pre-tokenize reference turn text for untimed monotonic text-anchor projection.
    std::vector<std::vector<std::string>> turn_tokens(turns.size());
    for (size_t i = 0; i < turns.size(); ++i) {
        const auto ws = tokenize_text(turns[i].text);
        turn_tokens[i].reserve(ws.size());
        for (const auto& w : ws) {
            const std::string nt = normalize_token(w.text);
            if (!nt.empty())
                turn_tokens[i].push_back(nt);
        }
    }

    size_t untimed_total = 0;
    for (const auto& seg : out) {
        if (seg.t0 < 0 || seg.t1 <= seg.t0)
            ++untimed_total;
    }

    size_t cursor_turn = 0;
    size_t untimed_seen = 0;
    int64_t prev_t0 = 0;
    bool have_prev_t0 = false;

    for (auto& seg : out) {
        const bool is_timed = (seg.t0 >= 0 && seg.t1 > seg.t0);
        if (is_timed) {
            int64_t best_ov = 0;
            size_t best_idx = std::string::npos;
            for (size_t ti = 0; ti < turns.size(); ++ti) {
                const int64_t lo = std::max(seg.t0, turns[ti].t0);
                const int64_t hi = std::min(seg.t1, turns[ti].t1);
                const int64_t ov = hi - lo;
                if (ov > best_ov) {
                    best_ov = ov;
                    best_idx = ti;
                }
            }
            if (best_idx != std::string::npos && best_ov >= opts.min_overlap_cs) {
                seg.speaker = turns[best_idx].speaker;
                if (best_idx > cursor_turn)
                    cursor_turn = best_idx;
            }
        } else {
            // Untimed segment: monotonic text-anchor projection first, then
            // proportional turn index fallback.
            const auto ws = tokenize_text(seg.text);
            std::vector<std::string> seg_tokens;
            seg_tokens.reserve(ws.size());
            for (const auto& w : ws) {
                const std::string nt = normalize_token(w.text);
                if (!nt.empty())
                    seg_tokens.push_back(nt);
            }

            size_t best_idx = std::string::npos;
            size_t best_hits = 0;
            if (!seg_tokens.empty()) {
                for (size_t ti = cursor_turn; ti < turns.size(); ++ti) {
                    const size_t hits = token_overlap_score(seg_tokens, turn_tokens[ti]);
                    if (hits > best_hits) {
                        best_hits = hits;
                        best_idx = ti;
                    }
                }
            }
            if (best_idx == std::string::npos) {
                const size_t prop = untimed_total > 0 ? (untimed_seen * turns.size()) / untimed_total : cursor_turn;
                best_idx = std::min(turns.size() - 1, std::max(cursor_turn, prop));
            }
            seg.speaker = turns[best_idx].speaker;
            seg.t0 = turns[best_idx].t0;
            seg.t1 = turns[best_idx].t1;
            cursor_turn = best_idx;
            ++untimed_seen;
        }

        // Preserve monotonic segment start timestamps.
        if (seg.t0 >= 0) {
            if (have_prev_t0 && seg.t0 < prev_t0)
                seg.t0 = prev_t0;
            if (seg.t1 < seg.t0)
                seg.t1 = seg.t0;
            prev_t0 = seg.t0;
            have_prev_t0 = true;
        }
    }

    return out;
}

// ---------------------------------------------------------------------------
// CLI helper: parse comma-separated `--ensemble-models` specs
// ---------------------------------------------------------------------------

struct ModelSpec {
    std::string backend; // empty = auto-detect from GGUF or use default
    std::string model;
};

// Parse `<spec1,spec2,...>` where each spec is either `<model_path>` or
// `<backend>:<model_path>` (carefully preserving Windows drive letters like
// `C:\models\foo.gguf` where the prefix before `:` is only 1 character).
inline std::vector<ModelSpec> parse_ensemble_model_specs(const std::string& csv) {
    std::vector<ModelSpec> specs;
    size_t start = 0;
    while (start <= csv.size()) {
        const size_t comma = csv.find(',', start);
        const std::string raw =
            trim_whitespace(comma == std::string::npos ? csv.substr(start) : csv.substr(start, comma - start));
        if (!raw.empty()) {
            ModelSpec spec;
            const size_t colon = raw.find(':');
            // Treat `prefix:rest` as `backend:model` only when prefix has >= 2
            // chars and contains no path separator (so Windows `C:\...` and
            // paths with colons in later directories stay intact).
            if (colon != std::string::npos && colon >= 2 && raw.find('/') > colon && raw.find('\\') > colon) {
                spec.backend = trim_whitespace(raw.substr(0, colon));
                spec.model = trim_whitespace(raw.substr(colon + 1));
            } else {
                spec.model = raw;
            }
            if (!spec.model.empty())
                specs.push_back(std::move(spec));
        }
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    return specs;
}

// ---------------------------------------------------------------------------
// ENS04: Constrained Span-Level Generative Error Correction (GER)
// ---------------------------------------------------------------------------
// Arbitrates ONLY contiguous disagreeing confusion-network spans (with local
// context and optional user glossary/hotwords) rather than unconstrained
// full-transcript rewriting. Output parsing is strictly constrained to the
// candidate set (plus optional glossary), falling back to the ROVER winner on
// any out-of-set/hallucinated reply.

struct DisagreementSpan {
    size_t slot_begin = 0; // inclusive index in RoverResult::slots
    size_t slot_end = 0;   // exclusive index in RoverResult::slots
    std::string left_context;
    std::string right_context;
    std::vector<std::string> candidates; // deduplicated candidate span strings
    std::string rover_default;           // ROVER winner text for this span
};

inline std::vector<std::string> parse_glossary_csv(const std::string& csv) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= csv.size()) {
        size_t comma = csv.find(',', start);
        const std::string item =
            trim_whitespace(comma == std::string::npos ? csv.substr(start) : csv.substr(start, comma - start));
        if (!item.empty())
            out.push_back(item);
        if (comma == std::string::npos)
            break;
        start = comma + 1;
    }
    return out;
}

inline std::string normalize_phrase(const std::string& phrase) {
    const auto toks = tokenize_text(phrase);
    std::string out;
    for (const auto& t : toks) {
        const std::string n = normalize_token(t.text);
        if (n.empty())
            continue;
        if (!out.empty())
            out.push_back(' ');
        out += n;
    }
    return out;
}

inline std::vector<DisagreementSpan> extract_disagreement_spans(const RoverResult& rover, size_t context_words = 3) {
    std::vector<DisagreementSpan> spans;
    const size_t n_slots = rover.slots.size();
    size_t i = 0;
    while (i < n_slots) {
        if (rover.slots[i].agreed) {
            ++i;
            continue;
        }
        const size_t begin = i;
        while (i < n_slots && !rover.slots[i].agreed)
            ++i;
        const size_t end = i;

        DisagreementSpan sp;
        sp.slot_begin = begin;
        sp.slot_end = end;

        // Collect up to `context_words` non-empty consensus winners on each side.
        std::vector<EnsembleWord> left_w;
        for (size_t k = begin; k > 0 && left_w.size() < context_words; --k) {
            if (!rover.slots[k - 1].winner.empty()) {
                EnsembleWord ew;
                ew.text = rover.slots[k - 1].winner;
                left_w.push_back(std::move(ew));
            }
        }
        std::reverse(left_w.begin(), left_w.end());
        sp.left_context = join_words(left_w);

        std::vector<EnsembleWord> right_w;
        for (size_t k = end; k < n_slots && right_w.size() < context_words; ++k) {
            if (!rover.slots[k].winner.empty()) {
                EnsembleWord ew;
                ew.text = rover.slots[k].winner;
                right_w.push_back(std::move(ew));
            }
        }
        sp.right_context = join_words(right_w);

        // ROVER default text for this span.
        std::vector<EnsembleWord> def_w;
        for (size_t k = begin; k < end; ++k) {
            if (!rover.slots[k].winner.empty()) {
                EnsembleWord ew;
                ew.text = rover.slots[k].winner;
                def_w.push_back(std::move(ew));
            }
        }
        sp.rover_default = join_words(def_w);

        // Build deduplicated candidate list across models (putting rover_default first if non-empty).
        std::vector<std::string> seen_norms;
        auto push_cand = [&](const std::string& text) {
            const std::string t = trim_whitespace(text);
            const std::string n = normalize_phrase(t);
            if (std::find(seen_norms.begin(), seen_norms.end(), n) != seen_norms.end())
                return;
            seen_norms.push_back(n);
            sp.candidates.push_back(t);
        };

        if (!sp.rover_default.empty())
            push_cand(sp.rover_default);

        const size_t n_models = rover.slots[begin].candidates.size();
        for (size_t m = 0; m < n_models; ++m) {
            std::vector<EnsembleWord> mw;
            for (size_t k = begin; k < end; ++k) {
                if (m < rover.slots[k].candidates.size() && !rover.slots[k].candidates[m].empty()) {
                    EnsembleWord ew;
                    ew.text = rover.slots[k].candidates[m];
                    mw.push_back(std::move(ew));
                }
            }
            push_cand(join_words(mw));
        }

        if (sp.candidates.size() >= 2)
            spans.push_back(std::move(sp));
    }
    return spans;
}

inline std::string build_span_ger_prompt(const DisagreementSpan& span, const std::vector<std::string>& glossary = {}) {
    std::string out;
    out += "Select the most accurate ASR candidate for the bracketed span.\n";
    out += "Context: ";
    if (!span.left_context.empty())
        out += span.left_context + " ";
    out += "[???]";
    if (!span.right_context.empty())
        out += " " + span.right_context;
    out += "\nCandidates:\n";
    for (size_t i = 0; i < span.candidates.size(); ++i) {
        out += "[" + std::to_string(i) + "] " + (span.candidates[i].empty() ? "<omit>" : span.candidates[i]) + "\n";
    }
    if (!glossary.empty()) {
        out += "Glossary: ";
        for (size_t i = 0; i < glossary.size(); ++i) {
            if (i > 0)
                out += ", ";
            out += glossary[i];
        }
        out += "\n";
    }
    out += "Reply with ONLY the candidate index number";
    if (!glossary.empty())
        out += " or an exact Glossary term";
    out += ".";
    return out;
}

// Strictly constrained parser for span GER output:
// accepts ONLY a valid candidate index `0..K-1`, an exact normalized match to
// one of `span.candidates`, or an exact normalized match to `glossary`.
// Any hallucinated or out-of-set output falls back to `span.rover_default`.
inline std::string parse_span_ger_choice(const std::string& llm_output, const DisagreementSpan& span,
                                         const std::vector<std::string>& glossary = {}) {
    const std::string raw = trim_whitespace(llm_output);
    if (raw.empty() || span.candidates.empty())
        return span.rover_default;

    // 1. Leading index syntax: "1", "[1]", "1.", "Option 1"
    size_t pos = 0;
    while (pos < raw.size() && (raw[pos] == '[' || raw[pos] == '(' || raw[pos] == ' '))
        ++pos;
    if (pos < raw.size() && raw[pos] >= '0' && raw[pos] <= '9') {
        size_t idx = 0;
        size_t p = pos;
        while (p < raw.size() && raw[p] >= '0' && raw[p] <= '9') {
            idx = idx * 10 + (size_t)(raw[p] - '0');
            if (idx >= span.candidates.size())
                break;
            ++p;
        }
        // Accept if followed by end, closing bracket, punctuation, or whitespace.
        const bool clean_end = (p == raw.size() || raw[p] == ']' || raw[p] == ')' || raw[p] == '.' || raw[p] == ':' ||
                                raw[p] == '\n' || raw[p] == ' ');
        if (clean_end && idx < span.candidates.size())
            return span.candidates[idx];
    }

    // 2. Exact normalized match against user-supplied glossary (enforces
    //    canonical glossary spelling/casing over raw ASR candidate casing).
    const std::string norm_out = normalize_phrase(raw);
    for (const auto& g : glossary) {
        if (!g.empty() && normalize_phrase(g) == norm_out)
            return g;
    }

    // 3. Exact normalized match against allowed candidates.
    for (const auto& c : span.candidates) {
        if (!c.empty() && normalize_phrase(c) == norm_out)
            return c;
    }

    // 4. Reject out-of-set / hallucinated text.
    return span.rover_default;
}

inline RoverResult apply_span_ger_overrides(const RoverResult& rover, const std::vector<DisagreementSpan>& spans,
                                            const std::vector<std::string>& chosen_texts,
                                            TokenizerMode tok_mode = TokenizerMode::Auto) {
    RoverResult out = rover;
    if (spans.empty() || spans.size() != chosen_texts.size())
        return out;

    out.consensus_words.clear();
    size_t span_idx = 0;
    size_t s = 0;
    while (s < out.slots.size()) {
        if (span_idx < spans.size() && s == spans[span_idx].slot_begin) {
            const size_t begin = spans[span_idx].slot_begin;
            const size_t end = std::min(out.slots.size(), spans[span_idx].slot_end);
            int64_t span_t0 = -1;
            int64_t span_t1 = -1;
            for (size_t k = begin; k < end; ++k) {
                if (out.slots[k].t0 >= 0) {
                    if (span_t0 < 0)
                        span_t0 = out.slots[k].t0;
                    span_t1 = std::max(span_t1, out.slots[k].t1);
                }
            }
            const auto toks = tokenize_text(chosen_texts[span_idx], tok_mode);
            for (auto w : toks) {
                if (span_t0 >= 0) {
                    w.t0 = span_t0;
                    w.t1 = std::max(span_t0, span_t1);
                }
                out.consensus_words.push_back(std::move(w));
            }
            s = end;
            ++span_idx;
        } else {
            if (!out.slots[s].winner.empty()) {
                EnsembleWord ew;
                ew.text = out.slots[s].winner;
                ew.t0 = out.slots[s].t0;
                ew.t1 = out.slots[s].t1;
                out.consensus_words.push_back(std::move(ew));
            }
            ++s;
        }
    }

    // Preserve monotonic timestamps.
    int64_t prev_end = 0;
    bool have_prev = false;
    for (auto& w : out.consensus_words) {
        if (w.t0 >= 0) {
            if (have_prev && w.t0 < prev_end)
                w.t0 = prev_end;
            if (w.t1 < w.t0)
                w.t1 = w.t0;
            prev_end = w.t1;
            have_prev = true;
        }
    }
    out.consensus_text = join_words(out.consensus_words);
    return out;
}

} // namespace core_ensemble
