// MIT license; see LICENSE. Bounded, opt-in Haas recovery (#818).
#pragma once

#include "lexical_coverage.h"
#include "parakeet_word_ranges.h"
#include <cmath>

namespace core_haas_recovery {
using core_gap_fill::interval;

// Keep native token ownership, including byte fallback and tied timestamps.
// Units are display words with lexical bounds and their original token ranges.
template <class Segment> std::vector<Segment> units(const Segment& seg) {
    const auto ranges =
        core_parakeet_words::token_ranges((int)seg.tokens.size(), [&](int i) { return seg.tokens[i].text.c_str(); });
    if (ranges.size() != seg.words.size())
        return {};
    const auto mask = core_gap_fill::lexical_mask(seg.tokens);
    std::vector<Segment> out;
    for (size_t wi = 0; wi < ranges.size(); ++wi) {
        Segment unit;
        bool have = false;
        for (int ti = ranges[wi].first; ti < ranges[wi].second; ++ti) {
            const auto& t = seg.tokens[ti];
            unit.tokens.push_back(t);
            unit.text += t.text;
            if (!mask[ti])
                continue;
            if (t.t0 < 0 || t.t1 < t.t0)
                return {}; // Cannot safely attribute incomplete timings.
            if (!have) {
                unit.t0 = t.t0;
                unit.t1 = t.t1;
            } else {
                unit.t0 = std::min(unit.t0, t.t0);
                unit.t1 = std::max(unit.t1, t.t1);
            }
            have = true;
        }
        if (!have)
            continue;
        // A delayed punctuation token belongs to this display word. Once
        // words are interleaved with a recovery it must not jump past that
        // recovery in JSON/karaoke. Lexical evidence retains its exact times.
        for (size_t ti = 0; ti < unit.tokens.size(); ++ti) {
            auto& t = unit.tokens[ti];
            if (!mask[(size_t)ranges[wi].first + ti] && t.t0 >= 0) {
                t.t0 = std::clamp(t.t0, unit.t0, unit.t1);
                t.t1 = std::clamp(t.t1, t.t0, unit.t1);
            }
        }
        unit.words.push_back(seg.words[wi]);
        unit.words[0].t0 = unit.t0;
        unit.words[0].t1 = unit.t1;
        out.push_back(std::move(unit));
    }
    return out;
}

template <class Segment> bool confident(const std::vector<Segment>& run, float threshold) {
    double sum = 0;
    size_t count = 0;
    for (const auto& s : run) {
        const auto mask = core_gap_fill::lexical_mask(s.tokens);
        for (size_t ti = 0; ti < s.tokens.size(); ++ti)
            if (mask[ti]) {
                const auto& t = s.tokens[ti];
                // Haas supplies probabilities: missing/nonfinite values must
                // not turn a speculative retry into an accepted transcript.
                if (!std::isfinite(t.p) || t.p < 0 || t.p > 1)
                    return false;
                sum += t.p;
                ++count;
            }
    }
    return count && sum / count >= threshold;
}

// Only contiguous agreement across two changed inputs is admissible. A
// different phrase or an unmatched word breaks a run. Repetitions within one
// decode are retained; matching is monotone and one-to-one.
template <class Segment>
std::vector<Segment> agreement(const std::vector<Segment>& a, const std::vector<Segment>& b, float threshold) {
    std::vector<Segment> out, ra, rb;
    const auto flush = [&] {
        // Bare numeric sequences can agree with high confidence on game
        // sounds (#818). Require lexical letters, not just digit agreement.
        size_t letters = 0;
        for (const auto& s : ra)
            for (size_t i = 0; i < s.text.size();) {
                const auto cp = core_unicode::utf8_next(s.text.data(), s.text.size(), i);
                letters += core_unicode::is_letter(core_unicode::category(cp));
            }
        if (letters >= 4 && confident(ra, threshold) && confident(rb, threshold))
            out.insert(out.end(), ra.begin(), ra.end());
        ra.clear();
        rb.clear();
    };
    size_t j = 0;
    for (const auto& s : a) {
        size_t k = j;
        while (k < b.size()) {
            if (std::abs(s.t0 - b[k].t0) <= 24 && std::abs(s.t1 - b[k].t1) <= 24 &&
                core_gap_fill::norm_word(s.text) == core_gap_fill::norm_word(b[k].text))
                break;
            ++k;
        }
        if (k == b.size()) {
            flush();
            continue;
        }
        if (k != j || (!ra.empty() && (s.t0 - ra.back().t1 > 65 || b[k].t0 - rb.back().t1 > 65)))
            flush();
        ra.push_back(s);
        rb.push_back(b[k]);
        j = k + 1;
    }
    flush();
    return out;
}

// One snapshot, no recursive repair and no full-file alternate pass. At most
// six <=12 s windows (plus 200 ms real context on either side), two decodes per
// window, for the entire orchestrator input (the full file without external
// VAD slicing). Largest gaps get the budget first. Padding
// shifts feature phase without deleting any samples from the selected window.
// The decoder callback consumes local samples and returns absolute cs times.
template <class Segment, class Decode>
int repair(const float* samples, int n, int64_t offset, std::vector<Segment>& segs, Decode decode) {
    if (!core_gap_fill::enabled(false) || !samples || n <= 0)
        return 0;
    constexpr int sr = 16000;
    const int64_t end = offset + (int64_t)n * 100 / sr;
    int64_t min_gap = 200;
    if (const char* e = std::getenv("CRISPASR_GAP_FILL_MIN_CS"))
        min_gap = std::max<int64_t>(30, std::atoi(e));
    std::vector<interval> coverage;
    std::vector<std::pair<int64_t, std::string>> seam;
    for (const auto& s : segs) {
        const auto iv = core_gap_fill::lexical_coverage(s);
        coverage.insert(coverage.end(), iv.begin(), iv.end());
        for (const auto& w : s.words)
            seam.push_back({w.t0, core_gap_fill::norm_word(w.text)});
    }
    coverage = core_gap_fill::merge_coverage(std::move(coverage));
    std::vector<interval> gaps;
    int64_t cursor = offset;
    for (const auto& iv : coverage) {
        if (iv.first - cursor >= min_gap)
            gaps.push_back({cursor, std::min(end, iv.first)});
        cursor = std::max(cursor, iv.second);
    }
    if (end - cursor >= min_gap)
        gaps.push_back({cursor, end});
    std::stable_sort(gaps.begin(), gaps.end(),
                     [](interval a, interval b) { return a.second - a.first > b.second - b.first; });

    std::vector<Segment> additions;
    int windows = 0;
    for (const auto& gap : gaps) {
        for (int64_t lo = gap.first; lo < gap.second && windows < 6; lo += 1200) {
            const int64_t hi = std::min(lo + 1200, gap.second);
            if (hi - lo < min_gap)
                continue;
            const int s0 = (int)(std::max(offset, lo - 20) - offset) * 160;
            const int s1 = hi + 20 >= end ? n : (int)(hi + 20 - offset) * 160;
            if (std::all_of(samples + s0, samples + s1, [](float v) { return v == 0.0f; }))
                continue;
            ++windows;
            std::vector<Segment> candidates[2];
            for (int attempt = 0; attempt < 2; ++attempt) {
                // Constant total padding, different leading phase; exact PCM
                // origins are converted to public centiseconds only once.
                const int lead = attempt == 0 ? 880 : 1040; // 55 / 65 ms
                std::vector<float> padded((size_t)(s1 - s0) + 3840, 0.0f);
                std::copy(samples + s0, samples + s1, padded.begin() + lead);
                const int64_t origin = offset + (int64_t)(s0 - lead) * 100 / sr;
                for (const auto& decoded : decode(padded.data(), (int)padded.size(), origin)) {
                    for (auto& u : units(decoded)) {
                        if (u.t0 < lo || u.t1 > hi || core_gap_fill::overlaps({u.t0, u.t1}, coverage) ||
                            core_gap_fill::is_seam_duplicate(u.t0, core_gap_fill::norm_word(u.text), seam))
                            continue;
                        // Punctuation cannot stretch an accepted display word
                        // beyond its lexical interval or beyond the real audio.
                        for (auto& t : u.tokens) {
                            t.t0 = std::clamp(t.t0, u.t0, u.t1);
                            t.t1 = std::clamp(t.t1, t.t0, u.t1);
                        }
                        candidates[attempt].push_back(std::move(u));
                    }
                }
            }
            auto accepted = agreement(candidates[0], candidates[1], core_gap_fill::min_run_confidence());
            for (auto& u : accepted) {
                seam.push_back({u.t0, core_gap_fill::norm_word(u.text)});
                additions.push_back(std::move(u));
            }
        }
    }
    if (additions.empty())
        return 0;
    // Repack only when something was gained. Each original lexical word and
    // lexical token survives unchanged; punctuation follows its display word.
    std::vector<Segment> packed;
    for (const auto& s : segs) {
        auto original = units(s);
        if (original.empty() && !s.text.empty())
            return 0; // transactional fallback for unmappable originals
        packed.insert(packed.end(), original.begin(), original.end());
    }
    const int recovered = (int)additions.size();
    packed.insert(packed.end(), additions.begin(), additions.end());
    std::stable_sort(packed.begin(), packed.end(), [](const Segment& a, const Segment& b) { return a.t0 < b.t0; });
    segs.clear();
    for (auto& u : packed) {
        if (segs.empty() || u.t0 - segs.back().t1 >= 60 || u.t1 - segs.back().t0 > 1200) {
            segs.push_back(std::move(u));
        } else {
            auto& s = segs.back();
            s.text += u.text;
            s.t1 = std::max(s.t1, u.t1);
            s.words.insert(s.words.end(), u.words.begin(), u.words.end());
            s.tokens.insert(s.tokens.end(), u.tokens.begin(), u.tokens.end());
        }
    }
    for (auto& s : segs)
        if (!s.text.empty() && s.text.front() == ' ')
            s.text.erase(0, 1);
    return recovered;
}
} // namespace core_haas_recovery
