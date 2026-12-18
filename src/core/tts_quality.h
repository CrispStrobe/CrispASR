// tts_quality.h — Native model-free text/audio quality scorer for verified
// long-form TTS (PLAN VT02).
//
// Header-only, zero external dependencies. Evaluates a synthesized TTS segment
// against its reference text and an ASR back-transcription:
//   - Locale-aware spoken-text normalization that preserves numbers, negations,
//     intra-word apostrophes/contractions, and Unicode letters (including Latin
//     diacritics and CJK codepoints).
//   - Exact word-level (WER) and Unicode-codepoint-level (CER) Levenshtein
//     alignment counts: substitutions, insertions, and deletions.
//   - Consecutive n-gram repetition loop detection.
//   - Audio signal checks: non-finite samples, RMS level / silence, leading,
//     trailing, and maximum internal silence, and speaking-rate duration
//     outliers.
//   - Explicit termination check and ASR-uncertainty diagnostic (uncertainty is
//     recorded as a diagnostic flag, never treated as proof of correct or
//     incorrect speech).
//   - Stable per-segment machine-readable JSON diagnostics.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace core_tts_quality {

// ---------------------------------------------------------------------------
// UTF-8 decoding / encoding helpers
// ---------------------------------------------------------------------------

inline std::vector<uint32_t> utf8_decode(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            out.push_back(b0);
            ++i;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                out.push_back(((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu));
                i += 2;
            } else {
                out.push_back(0xFFFDu);
                ++i;
            }
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                out.push_back(((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu));
                i += 3;
            } else {
                out.push_back(0xFFFDu);
                ++i;
            }
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                out.push_back(((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu));
                i += 4;
            } else {
                out.push_back(0xFFFDu);
                ++i;
            }
        } else {
            out.push_back(0xFFFDu);
            ++i;
        }
    }
    return out;
}

inline void utf8_append(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

inline bool is_cjk_codepoint(uint32_t cp) {
    return (cp >= 0x3040 && cp <= 0x30FF) || // Hiragana + Katakana
           (cp >= 0x3400 && cp <= 0x4DBF) || // CJK Ext A
           (cp >= 0x4E00 && cp <= 0x9FFF) || // CJK Unified Ideographs
           (cp >= 0xAC00 && cp <= 0xD7AF);   // Hangul Syllables
}

inline bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' || cp == 0x00A0 ||
           cp == 0x3000;
}

inline uint32_t to_lower_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z')
        return cp + 32;
    // Latin-1 Supplement uppercase letters (À-Ö, Ø-Þ)
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE))
        return cp + 32;
    // Cyrillic uppercase (А-Я)
    if (cp >= 0x0410 && cp <= 0x042F)
        return cp + 32;
    if (cp == 0x0401)
        return 0x0451; // Ё -> ё
    // Fullwidth ASCII uppercase
    if (cp >= 0xFF21 && cp <= 0xFF3A)
        return cp - 0xFF21 + 'a';
    // Fullwidth digits -> ASCII digits
    if (cp >= 0xFF10 && cp <= 0xFF19)
        return cp - 0xFF10 + '0';
    return cp;
}

inline bool is_word_char(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9'))
        return true;
    if ((cp >= 0x00DF && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF))
        return true; // Latin-1 lowercase + ß
    if (cp >= 0x0100 && cp <= 0x024F)
        return true; // Latin Extended-A/B
    if (cp >= 0x0430 && cp <= 0x045F)
        return true; // Cyrillic lowercase
    if (is_cjk_codepoint(cp))
        return true;
    return false;
}

inline bool is_apostrophe(uint32_t cp) {
    return cp == '\'' || cp == 0x2019 || cp == 0x2018;
}

// ---------------------------------------------------------------------------
// Locale-aware spoken-text normalization
// ---------------------------------------------------------------------------

// Normalizes spoken text while preserving numbers (including decimals like
// "3.14"), negations/contractions ("don't", "nicht", "kein"), and Unicode
// letters. Punctuation outside words is converted to whitespace; CJK
// codepoints are preserved intact.
inline std::string normalize_spoken_text(const std::string& utf8, const std::string& /*lang*/ = "") {
    const std::vector<uint32_t> cps = utf8_decode(utf8);
    std::string out;
    out.reserve(utf8.size());
    bool prev_space = true;

    for (size_t i = 0; i < cps.size(); ++i) {
        const uint32_t cp = to_lower_cp(cps[i]);
        const uint32_t prev = i > 0 ? to_lower_cp(cps[i - 1]) : 0;
        const uint32_t next = i + 1 < cps.size() ? to_lower_cp(cps[i + 1]) : 0;

        if (is_word_char(cp)) {
            utf8_append(out, cp);
            prev_space = false;
        } else if (is_apostrophe(cp) && is_word_char(prev) && is_word_char(next)) {
            // Preserve intra-word contractions/negations ("don't", "can't", "l'eau").
            out.push_back('\'');
            prev_space = false;
        } else if ((cp == '.' || cp == ',') && (prev >= '0' && prev <= '9') && (next >= '0' && next <= '9')) {
            // Preserve decimal/numeric separators ("3.14", "1,000").
            out.push_back(static_cast<char>(cp));
            prev_space = false;
        } else if (cp == '-' && is_word_char(prev) && is_word_char(next)) {
            // Split hyphenated compounds into separate words consistently.
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else if (is_unicode_space(cp) || !is_word_char(cp)) {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        }
    }
    while (!out.empty() && out.back() == ' ')
        out.pop_back();
    return out;
}

inline std::vector<std::string> split_words(const std::string& normalized) {
    std::vector<std::string> words;
    size_t i = 0;
    while (i < normalized.size()) {
        while (i < normalized.size() && normalized[i] == ' ')
            ++i;
        if (i >= normalized.size())
            break;
        size_t j = i;
        while (j < normalized.size() && normalized[j] != ' ')
            ++j;
        words.push_back(normalized.substr(i, j - i));
        i = j;
    }
    return words;
}

inline std::vector<uint32_t> nonspace_codepoints(const std::string& normalized) {
    const std::vector<uint32_t> cps = utf8_decode(normalized);
    std::vector<uint32_t> out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        if (!is_unicode_space(cp))
            out.push_back(cp);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Edit-distance alignment counts (WER / CER)
// ---------------------------------------------------------------------------

struct EditCounts {
    int substitutions = 0;
    int insertions = 0;
    int deletions = 0;
    int ref_len = 0;
    int hyp_len = 0;
    double rate = 0.0;
};

template <typename Seq> inline EditCounts compute_edit_counts(const Seq& ref, const Seq& hyp) {
    EditCounts ec;
    ec.ref_len = static_cast<int>(ref.size());
    ec.hyp_len = static_cast<int>(hyp.size());
    if (ec.ref_len == 0) {
        ec.insertions = ec.hyp_len;
        ec.rate = ec.hyp_len == 0 ? 0.0 : 1.0;
        return ec;
    }
    const size_t n = ref.size();
    const size_t m = hyp.size();
    // DP table of (cost, op): 0=match, 1=sub, 2=del, 3=ins.
    std::vector<int> dp((n + 1) * (m + 1), 0);
    std::vector<uint8_t> op((n + 1) * (m + 1), 0);
    auto idx = [m](size_t i, size_t j) { return i * (m + 1) + j; };

    for (size_t i = 1; i <= n; ++i) {
        dp[idx(i, 0)] = static_cast<int>(i);
        op[idx(i, 0)] = 2; // deletion
    }
    for (size_t j = 1; j <= m; ++j) {
        dp[idx(0, j)] = static_cast<int>(j);
        op[idx(0, j)] = 3; // insertion
    }
    for (size_t i = 1; i <= n; ++i) {
        for (size_t j = 1; j <= m; ++j) {
            const int sub_cost = dp[idx(i - 1, j - 1)] + (ref[i - 1] == hyp[j - 1] ? 0 : 1);
            const int del_cost = dp[idx(i - 1, j)] + 1;
            const int ins_cost = dp[idx(i, j - 1)] + 1;
            int best = sub_cost;
            uint8_t best_op = (ref[i - 1] == hyp[j - 1]) ? 0 : 1;
            if (del_cost < best) {
                best = del_cost;
                best_op = 2;
            }
            if (ins_cost < best) {
                best = ins_cost;
                best_op = 3;
            }
            dp[idx(i, j)] = best;
            op[idx(i, j)] = best_op;
        }
    }

    size_t i = n;
    size_t j = m;
    while (i > 0 || j > 0) {
        const uint8_t cur = op[idx(i, j)];
        if (cur == 0) {
            --i;
            --j;
        } else if (cur == 1) {
            ++ec.substitutions;
            --i;
            --j;
        } else if (cur == 2) {
            ++ec.deletions;
            --i;
        } else {
            ++ec.insertions;
            --j;
        }
    }
    ec.rate = static_cast<double>(ec.substitutions + ec.insertions + ec.deletions) / static_cast<double>(ec.ref_len);
    return ec;
}

// ---------------------------------------------------------------------------
// Repetition loop detector
// ---------------------------------------------------------------------------

struct RepetitionReport {
    bool detected = false;
    int max_repeat_count = 1;
    std::string repeated_ngram;
};

// Detects consecutive word n-gram loops in `hyp_words` that are NOT already
// present at the same multiplicity in `ref_words` (so intentional repeated
// words in the prompt don't trigger false positives).
inline RepetitionReport detect_repetition(const std::vector<std::string>& hyp_words,
                                          const std::vector<std::string>& ref_words = {}) {
    RepetitionReport rep;
    const size_t n = hyp_words.size();
    if (n < 3)
        return rep;

    auto max_consec_in = [](const std::vector<std::string>& seq, size_t start, size_t ngram_len,
                            const std::vector<std::string>& target) -> int {
        if (target.size() < ngram_len)
            return 0;
        int best = 0;
        for (size_t p = 0; p + ngram_len <= target.size(); ++p) {
            int count = 0;
            size_t q = p;
            while (q + ngram_len <= target.size()) {
                bool eq = true;
                for (size_t k = 0; k < ngram_len; ++k) {
                    if (target[q + k] != seq[start + k]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq)
                    break;
                ++count;
                q += ngram_len;
            }
            if (count > best)
                best = count;
        }
        return best;
    };

    const size_t max_ngram = std::min<size_t>(6, n / 2);
    for (size_t ngram = 1; ngram <= max_ngram; ++ngram) {
        const int threshold = (ngram == 1) ? 3 : 2;
        for (size_t i = 0; i + ngram * static_cast<size_t>(threshold) <= n; ++i) {
            int count = 1;
            size_t j = i + ngram;
            while (j + ngram <= n) {
                bool eq = true;
                for (size_t k = 0; k < ngram; ++k) {
                    if (hyp_words[j + k] != hyp_words[i + k]) {
                        eq = false;
                        break;
                    }
                }
                if (!eq)
                    break;
                ++count;
                j += ngram;
            }
            if (count >= threshold) {
                const int ref_count = max_consec_in(hyp_words, i, ngram, ref_words);
                if (count > ref_count && count > rep.max_repeat_count) {
                    rep.detected = true;
                    rep.max_repeat_count = count;
                    rep.repeated_ngram.clear();
                    for (size_t k = 0; k < ngram; ++k) {
                        if (k > 0)
                            rep.repeated_ngram.push_back(' ');
                        rep.repeated_ngram += hyp_words[i + k];
                    }
                }
            }
        }
    }
    return rep;
}

// ---------------------------------------------------------------------------
// Audio signal diagnostics & configuration
// ---------------------------------------------------------------------------

struct Config {
    double max_wer = 0.25;
    double max_cer = 0.15;
    double min_rms_dbfs = -45.0;
    double silence_frame_dbfs = -42.0;
    double max_internal_silence_s = 2.0;
    double min_chars_per_sec = 4.0;
    double max_chars_per_sec = 32.0;
    int min_chars_for_rate_check = 8;
    double min_asr_confidence = 0.50;
    bool require_clean_termination = true;

    static Config for_language(const std::string& lang) {
        Config c;
        std::string l = lang;
        std::transform(l.begin(), l.end(), l.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        if (l == "zh" || l == "ja" || l == "ko" || l == "zh-cn" || l == "zh-tw") {
            // CJK characters carry more syllables per codepoint than Latin letters.
            c.min_chars_per_sec = 1.5;
            c.max_chars_per_sec = 14.0;
            c.min_chars_for_rate_check = 4;
            // Word boundaries are absent in zh/ja, so gate primarily on CER.
            c.max_wer = 1.0;
            c.max_cer = 0.18;
        }
        return c;
    }
};

struct AudioMetrics {
    double duration_s = 0.0;
    double rms_dbfs = -120.0;
    double peak_abs = 0.0;
    double leading_silence_s = 0.0;
    double trailing_silence_s = 0.0;
    double max_internal_silence_s = 0.0;
    double chars_per_sec = 0.0;
    bool has_non_finite = false;
    bool is_silent = false;
    bool duration_too_short = false;
    bool duration_too_long = false;
    bool excessive_silence = false;
};

inline AudioMetrics analyze_audio(const float* pcm, size_t n_samples, int sample_rate, int expected_chars,
                                  const Config& cfg) {
    AudioMetrics am;
    if (!pcm || n_samples == 0 || sample_rate <= 0) {
        am.is_silent = true;
        return am;
    }
    am.duration_s = static_cast<double>(n_samples) / static_cast<double>(sample_rate);
    double sum_sq = 0.0;
    double peak = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        const float v = pcm[i];
        if (!std::isfinite(v)) {
            am.has_non_finite = true;
            return am;
        }
        const double av = std::fabs(static_cast<double>(v));
        if (av > peak)
            peak = av;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    am.peak_abs = peak;
    const double rms = std::sqrt(sum_sq / static_cast<double>(n_samples));
    am.rms_dbfs = rms > 1e-6 ? 20.0 * std::log10(rms) : -120.0;
    am.is_silent = am.rms_dbfs < cfg.min_rms_dbfs;

    // 20 ms frame energy scan for leading, trailing, and internal silence.
    const size_t frame_len = std::max<size_t>(1, static_cast<size_t>(sample_rate) / 50);
    const size_t n_frames = (n_samples + frame_len - 1) / frame_len;
    const double frame_sec = static_cast<double>(frame_len) / static_cast<double>(sample_rate);
    std::vector<bool> active(n_frames, false);
    for (size_t f = 0; f < n_frames; ++f) {
        const size_t s0 = f * frame_len;
        const size_t s1 = std::min(n_samples, s0 + frame_len);
        double fsq = 0.0;
        for (size_t i = s0; i < s1; ++i)
            fsq += static_cast<double>(pcm[i]) * static_cast<double>(pcm[i]);
        const double frms = std::sqrt(fsq / static_cast<double>(s1 - s0));
        const double fdbfs = frms > 1e-6 ? 20.0 * std::log10(frms) : -120.0;
        active[f] = fdbfs >= cfg.silence_frame_dbfs;
    }

    size_t first_active = n_frames;
    size_t last_active = 0;
    for (size_t f = 0; f < n_frames; ++f) {
        if (active[f]) {
            if (first_active == n_frames)
                first_active = f;
            last_active = f;
        }
    }
    if (first_active == n_frames) {
        am.leading_silence_s = am.duration_s;
        am.trailing_silence_s = am.duration_s;
        am.max_internal_silence_s = am.duration_s;
    } else {
        am.leading_silence_s = static_cast<double>(first_active) * frame_sec;
        am.trailing_silence_s = static_cast<double>(n_frames - 1 - last_active) * frame_sec;
        size_t run = 0;
        size_t max_run = 0;
        for (size_t f = first_active; f <= last_active; ++f) {
            if (!active[f]) {
                ++run;
                if (run > max_run)
                    max_run = run;
            } else {
                run = 0;
            }
        }
        am.max_internal_silence_s = static_cast<double>(max_run) * frame_sec;
    }
    am.excessive_silence = am.max_internal_silence_s > cfg.max_internal_silence_s;

    if (am.duration_s > 0.0 && expected_chars > 0) {
        am.chars_per_sec = static_cast<double>(expected_chars) / am.duration_s;
        if (expected_chars >= cfg.min_chars_for_rate_check) {
            am.duration_too_short = am.chars_per_sec > cfg.max_chars_per_sec;
            am.duration_too_long = am.chars_per_sec < cfg.min_chars_per_sec;
        }
    }
    return am;
}

// ---------------------------------------------------------------------------
// Combined per-segment verdict + machine-readable JSON diagnostics
// ---------------------------------------------------------------------------

struct SegmentReport {
    bool accepted = false;
    bool terminated_cleanly = true;
    bool asr_uncertain = false;
    double asr_mean_confidence = -1.0;
    std::string normalized_ref;
    std::string normalized_asr;
    EditCounts word_edits;
    EditCounts char_edits;
    RepetitionReport repetition;
    AudioMetrics audio;
    std::vector<std::string> reasons;

    std::string to_json() const {
        auto esc = [](const std::string& s) {
            std::string o;
            o.reserve(s.size() + 4);
            for (char c : s) {
                if (c == '\\' || c == '"') {
                    o.push_back('\\');
                    o.push_back(c);
                } else if (c == '\n') {
                    o += "\\n";
                } else if (c == '\r') {
                    o += "\\r";
                } else if (c == '\t') {
                    o += "\\t";
                } else {
                    o.push_back(c);
                }
            }
            return o;
        };
        char num[64];
        auto fmt = [&num](double v) {
            snprintf(num, sizeof(num), "%.4f", v);
            return std::string(num);
        };

        std::ostringstream oss;
        oss << "{\"accepted\":" << (accepted ? "true" : "false")
            << ",\"terminated_cleanly\":" << (terminated_cleanly ? "true" : "false")
            << ",\"asr_uncertain\":" << (asr_uncertain ? "true" : "false")
            << ",\"asr_mean_confidence\":" << fmt(asr_mean_confidence) << ",\"wer\":" << fmt(word_edits.rate)
            << ",\"cer\":" << fmt(char_edits.rate) << ",\"word_edits\":{\"sub\":" << word_edits.substitutions
            << ",\"ins\":" << word_edits.insertions << ",\"del\":" << word_edits.deletions
            << ",\"ref_len\":" << word_edits.ref_len << "}" << ",\"char_edits\":{\"sub\":" << char_edits.substitutions
            << ",\"ins\":" << char_edits.insertions << ",\"del\":" << char_edits.deletions
            << ",\"ref_len\":" << char_edits.ref_len << "}"
            << ",\"repetition\":{\"detected\":" << (repetition.detected ? "true" : "false")
            << ",\"max_repeat_count\":" << repetition.max_repeat_count << ",\"ngram\":\""
            << esc(repetition.repeated_ngram) << "\"}" << ",\"audio\":{\"duration_s\":" << fmt(audio.duration_s)
            << ",\"rms_dbfs\":" << fmt(audio.rms_dbfs)
            << ",\"max_internal_silence_s\":" << fmt(audio.max_internal_silence_s)
            << ",\"chars_per_sec\":" << fmt(audio.chars_per_sec) << "}" << ",\"reasons\":[";
        for (size_t i = 0; i < reasons.size(); ++i) {
            if (i > 0)
                oss << ",";
            oss << "\"" << esc(reasons[i]) << "\"";
        }
        oss << "]}";
        return oss.str();
    }
};

inline SegmentReport score_segment(const std::string& ref_text, const std::string& asr_text, const float* pcm,
                                   size_t n_samples, int sample_rate, bool terminated_cleanly = true,
                                   double asr_mean_confidence = -1.0, const std::string& lang = "",
                                   const Config* custom_cfg = nullptr) {
    const Config cfg = custom_cfg ? *custom_cfg : Config::for_language(lang);
    SegmentReport rep;
    rep.terminated_cleanly = terminated_cleanly;
    rep.asr_mean_confidence = asr_mean_confidence;
    rep.normalized_ref = normalize_spoken_text(ref_text, lang);
    rep.normalized_asr = normalize_spoken_text(asr_text, lang);

    const std::vector<std::string> ref_words = split_words(rep.normalized_ref);
    const std::vector<std::string> hyp_words = split_words(rep.normalized_asr);
    const std::vector<uint32_t> ref_chars = nonspace_codepoints(rep.normalized_ref);
    const std::vector<uint32_t> hyp_chars = nonspace_codepoints(rep.normalized_asr);

    rep.word_edits = compute_edit_counts(ref_words, hyp_words);
    rep.char_edits = compute_edit_counts(ref_chars, hyp_chars);
    rep.repetition = detect_repetition(hyp_words, ref_words);
    rep.audio = analyze_audio(pcm, n_samples, sample_rate, static_cast<int>(ref_chars.size()), cfg);

    // ASR uncertainty is a diagnostic flag, never proof of correct or incorrect speech.
    if (asr_mean_confidence >= 0.0 && asr_mean_confidence < cfg.min_asr_confidence) {
        rep.asr_uncertain = true;
        rep.reasons.push_back("asr_uncertain");
    }

    bool hard_fail = false;
    auto fail = [&](const char* reason) {
        hard_fail = true;
        rep.reasons.push_back(reason);
    };

    if (!pcm || n_samples == 0 || sample_rate <= 0) {
        fail("empty_audio");
    } else if (rep.audio.has_non_finite) {
        fail("non_finite_audio");
    } else {
        if (rep.audio.is_silent)
            fail("silent_audio");
        if (rep.audio.duration_too_short)
            fail("duration_too_short");
        if (rep.audio.duration_too_long)
            fail("duration_too_long");
        if (rep.audio.excessive_silence)
            fail("excessive_silence");
    }

    if (cfg.require_clean_termination && !terminated_cleanly)
        fail("unclean_termination");

    if (!ref_chars.empty() && hyp_chars.empty()) {
        fail("empty_asr");
    } else {
        if (rep.word_edits.rate > cfg.max_wer)
            fail("wer_exceeded");
        if (rep.char_edits.rate > cfg.max_cer)
            fail("cer_exceeded");
        if (rep.repetition.detected)
            fail("repetition_loop");
    }

    rep.accepted = !hard_fail;
    return rep;
}

} // namespace core_tts_quality
