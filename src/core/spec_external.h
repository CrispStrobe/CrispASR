#pragma once

// Independent external transcript adapter. Tokenizer IDs are never transferred
// between models. All non-roundtrippable or special-token drafts become empty.
#include "spec_decode.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <unordered_map>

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

// Cohere can use the normal standalone SentencePiece space as decoder start.
// Encode that space as a byte instead. Keep the start ID forbidden and let
// retokenize check every replacement and the complete decoded text as usual.
inline void escape_start_space(core_spec_decode::Tokens& ids, int32_t start, const std::vector<std::string>& vocab,
                               const std::vector<int64_t>& types, const std::unordered_map<std::string, int32_t>& bpe) {
    auto matches = [&](int32_t id, int64_t type, const char* piece) {
        return id >= 0 && (size_t)id < vocab.size() && (size_t)id < types.size() && types[id] == type &&
               vocab[id] == piece;
    };
    if (!matches(start, 1, "\xE2\x96\x81") || std::find(ids.begin(), ids.end(), start) == ids.end())
        return;
    const auto space = bpe.find("<0x20>");
    if (space != bpe.end() && matches(space->second, 6, "<0x20>"))
        std::replace(ids.begin(), ids.end(), start, space->second);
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
    if (ids.empty() || ids.size() > max_ids || !std::all_of(ids.begin(), ids.end(), allowed) || decode(ids) != text)
        return false;
    out.swap(ids);
    return true;
}
} // namespace core_spec_external
