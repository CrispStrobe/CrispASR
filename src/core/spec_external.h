#pragma once

// Independent external transcript adapter. Tokenizer IDs are never transferred
// between models. All non-roundtrippable or special-token drafts become empty.
#include "spec_decode.h"

#include <algorithm>
#include <chrono>
#include <string>

namespace core_spec_external {
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline std::string trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

template <class Encode, class Allowed, class Decode>
bool retokenize(const std::string& input, size_t max_ids, Encode encode, Allowed allowed, Decode decode,
                core_spec_decode::Tokens& out) {
    out.clear();
    if (input.size() > 32768 || input.find('\0') != std::string::npos)
        return false;
    const auto text = trim(input);
    if (text.empty())
        return true;
    auto ids = encode(text);
    if (ids.empty() || ids.size() > max_ids || !std::all_of(ids.begin(), ids.end(), allowed) ||
        decode(ids) != text)
        return false;
    out.swap(ids);
    return true;
}
} // namespace core_spec_external
