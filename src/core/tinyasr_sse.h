#pragma once

#include <string>

namespace core_tinyasr {

struct StreamUpdate {
    std::string text;
    bool replace;
    bool changed;
};

// TinyASR supplies a cumulative hypothesis that can shorten or change.
inline StreamUpdate stream_update(const std::string& previous, const std::string& next) {
    if (previous == next)
        return {{}, false, false};
    if (next.compare(0, previous.size(), previous) == 0)
        return {next.substr(previous.size()), false, true};
    return {next, true, true};
}

} // namespace core_tinyasr
