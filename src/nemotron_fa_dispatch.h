#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace nemotron_fa {

// Match the existing shared grouping splitter's ASCII separators, but retain
// explicitly supplied whole units (including punctuation and CJK words).
inline bool split_explicit_units(const std::string& text, std::vector<std::string>& output) {
    if (text.empty() || text.size() > 1024 * 1024 || text.find('\0') != std::string::npos)
        return false;
    std::vector<std::string> units;
    size_t i = 0;
    while ((i = text.find_first_not_of(" \t\r\n", i)) != std::string::npos) {
        const size_t end = text.find_first_of(" \t\r\n", i);
        if (units.size() == 3000)
            return false;
        units.push_back(text.substr(i, end == std::string::npos ? end : end - i));
        if (end == std::string::npos)
            break;
        i = end;
    }
    if (units.empty())
        return false;
    output = std::move(units);
    return true;
}

constexpr int original_min_samples = 160;
constexpr int original_max_samples = 120 * 16000;

// Convert measured seconds to the existing public centisecond grid. Do not
// fabricate durations for intervals that collapse on that grid. All results
// stay on the physical clip, even for an incomplete final centisecond.
inline bool round_original_intervals(const std::vector<std::pair<double, double>>& intervals, int samples,
                                     int64_t offset, std::vector<std::pair<int64_t, int64_t>>& output) {
    if (samples < original_min_samples || samples > original_max_samples || intervals.empty())
        return false;
    const int64_t limit = samples / 160;
    if (offset > std::numeric_limits<int64_t>::max() - limit)
        return false;
    const double duration = double(samples) / 16000.0;
    double previous = 0;
    int64_t previous_cs = 0;
    std::vector<std::pair<int64_t, int64_t>> rounded;
    rounded.reserve(intervals.size());
    for (const auto& interval : intervals) {
        const auto start = interval.first, end = interval.second;
        if (!std::isfinite(start) || !std::isfinite(end) || start < previous || start >= end || end > duration)
            return false;
        const int64_t a = std::llround(start * 100), b = std::llround(end * 100);
        const int64_t t0 = a < limit ? a : limit, t1 = b < limit ? b : limit;
        if (t0 < previous_cs || t0 >= t1)
            return false;
        rounded.emplace_back(offset + t0, offset + t1);
        previous = end;
        previous_cs = t1;
    }
    output = std::move(rounded);
    return true;
}

} // namespace nemotron_fa
