// Bounded forced-alignment windows from measured transcript anchors (#668).
// Text is partitioned only at directly matched native word boundaries. No
// duration-proportional word allocation or interpolated time is an anchor.
#pragma once

#include "transcript_anchors.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace core_anchored_alignment {

struct window {
    size_t text_begin = 0;
    size_t text_end = 0;
    int start = 0; // absolute sample indices in the caller's audio buffer
    int end = 0;
    int64_t offset_cs = 0;
};

inline std::vector<window> plan(const core_transcript::projection& text, int range_start, int range_end,
                                int64_t offset_cs) {
    if (range_start < 0 || range_end <= range_start || text.total_speech == 0 ||
        text.matched_speech != text.total_speech || text.text.find("\xEF\xBF\xBD") != std::string::npos)
        return {};

    struct group {
        size_t text_begin;
        size_t word_index;
        int64_t t0;
        int64_t t1;
    };
    std::vector<group> groups;
    const int64_t end_cs = offset_cs + (int64_t)(range_end - range_start) * 100 / 16000;
    for (const auto& unit : text.units) {
        if (!unit.speech)
            continue;
        if (!unit.matched || unit.t1 < unit.t0 || unit.t0 < offset_cs || unit.t1 > end_cs + 8)
            return {};
        if (!groups.empty() && groups.back().word_index == unit.word_index) {
            groups.back().t1 = std::max(groups.back().t1, unit.t1);
            continue;
        }
        if (!groups.empty() && unit.t0 < groups.back().t1)
            return {};
        groups.push_back({unit.begin, unit.word_index, unit.t0, unit.t1});
    }
    if (groups.empty())
        return {};
    for (const auto& group : groups) {
        if (group.t1 <= group.t0)
            return {};
    }

    // Keep 200 ms of context where there is room. At short gaps use the
    // midpoint so adjacent windows cannot overlap. Long silence is skipped,
    // never charged against the text of the next spoken passage.
    constexpr int64_t context_cs = 20;
    constexpr int64_t max_window_cs = 6000;
    std::vector<window> out;
    size_t text_begin = 0;
    for (size_t first = 0; first < groups.size();) {
        int64_t start_cs = std::max(offset_cs, groups[first].t0 - context_cs);
        if (first > 0)
            start_cs = std::max(start_cs, groups[first - 1].t1 + (groups[first].t0 - groups[first - 1].t1) / 2);
        size_t last = first;
        while (last + 1 < groups.size() && groups[last + 1].t1 - start_cs + context_cs <= max_window_cs)
            ++last;
        int64_t stop_cs = std::min(end_cs, groups[last].t1 + context_cs);
        if (last + 1 < groups.size())
            stop_cs = std::min(stop_cs, groups[last].t1 + (groups[last + 1].t0 - groups[last].t1) / 2);
        if (stop_cs <= start_cs || stop_cs - start_cs > max_window_cs)
            return {};

        const size_t text_end = last + 1 < groups.size() ? groups[last + 1].text_begin : text.text.size();
        const int start = range_start + (int)((start_cs - offset_cs) * 160);
        const int end = std::min(range_end, range_start + (int)((stop_cs - offset_cs) * 160));
        if (text_end <= text_begin || start < range_start || end <= start || end > range_end)
            return {};
        out.push_back({text_begin, text_end, start, end, start_cs});
        text_begin = text_end;
        first = last + 1;
    }
    return out;
}

} // namespace core_anchored_alignment
