#pragma once

// Identity of a local teacher GGUF and its exact token-ID alphabet. The
// existing public-domain SHA-256 implementation is already a repo submodule.
#include "crispasr_sha256.h"

#include <array>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace core_cohere_spec_fingerprint {
inline std::string hex(crispasr::sha::Sha256& hash) {
    uint8_t bytes[32];
    hash.final(bytes);
    constexpr char digits[] = "0123456789abcdef";
    std::string result(64, '0');
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        result[2 * i] = digits[bytes[i] >> 4];
        result[2 * i + 1] = digits[bytes[i] & 15];
    }
    return result;
}

inline std::string file(const char* path) {
    if (!path || !*path)
        return {};
    struct CloseFile {
        void operator()(FILE* f) const { std::fclose(f); }
    };
    std::unique_ptr<FILE, CloseFile> f(std::fopen(path, "rb"));
    if (!f)
        return {};
    crispasr::sha::Sha256 hash;
    hash.init();
    std::vector<uint8_t> block(1024 * 1024);
    size_t n;
    while ((n = std::fread(block.data(), 1, block.size(), f.get())) != 0)
        hash.update(block.data(), n);
    return std::ferror(f.get()) ? std::string{} : hex(hash);
}

inline void u32le(crispasr::sha::Sha256& h, uint32_t v) {
    const uint8_t bytes[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
    h.update(bytes, sizeof(bytes));
}

// SHA256(u32le(count) || [u32le(byte_length) || bytes] in token-ID order).
// Not a hash of text concatenation: empty pieces, bytes and order matter.
inline std::string vocab(const std::vector<std::string>& tokens) {
    if (tokens.empty() || tokens.size() > std::numeric_limits<uint32_t>::max())
        return {};
    crispasr::sha::Sha256 hash;
    hash.init();
    u32le(hash, (uint32_t)tokens.size());
    for (const auto& token : tokens) {
        if (token.size() > std::numeric_limits<uint32_t>::max())
            return {};
        u32le(hash, (uint32_t)token.size());
        hash.update(reinterpret_cast<const uint8_t*>(token.data()), token.size());
    }
    return hex(hash);
}
} // namespace core_cohere_spec_fingerprint
