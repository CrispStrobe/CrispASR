// SPDX-License-Identifier: MIT
#include "decode.h"
#include "core/ctc.h"
#include "core/utf8.h"
#include "gguf.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace granite5 {
namespace {

constexpr int vocab = 16384;

int64_t dictionary(const gguf_context* model, const char* name, gguf_type type) {
    const int64_t key = gguf_find_key(model, name);
    if (key < 0 || gguf_get_kv_type(model, key) != GGUF_TYPE_ARRAY || gguf_get_arr_type(model, key) != type ||
        gguf_get_arr_n(model, key) != vocab)
        throw std::runtime_error(std::string("invalid Granite dictionary: ") + name);
    return key;
}

bool valid_utf8(const std::string& text) {
    for (size_t i = 0; i < text.size();) {
        const auto n = core_utf8::sequence_length(text, i);
        if (!n)
            return false;
        i += n;
    }
    return true;
}

// IBM's ByteFallback decodes a run as a whole. A failed UTF-8 conversion
// replaces every byte in that run, including any otherwise valid prefix.
void flush_bytes(std::string& text, std::string& bytes) {
    if (valid_utf8(bytes)) {
        text += bytes;
    } else {
        for (size_t i = 0; i < bytes.size(); ++i)
            text += "\xef\xbf\xbd";
    }
    bytes.clear();
}

char byte_value(std::string_view token) {
    unsigned value = 0;
    if (token.size() == 6 && token.substr(0, 3) == "<0x" && token[5] == '>') {
        const auto parsed = std::from_chars(token.data() + 3, token.data() + 5, value, 16);
        if (parsed.ec == std::errc{} && parsed.ptr == token.data() + 5)
            return static_cast<char>(value);
    }
    throw std::runtime_error("invalid Granite byte token");
}

} // namespace

std::string decode(const gguf_context* gguf, const float* logits, int frames) {
    if (!gguf || !logits || frames <= 0)
        throw std::invalid_argument("missing Granite CTC inputs");
    for (const char* name : {"stt.granite5_ctc.blank_id", "tokenizer.ggml.blank_token_id"}) {
        const auto key = gguf_find_key(gguf, name);
        if (key < 0 || gguf_get_kv_type(gguf, key) != GGUF_TYPE_UINT32 || gguf_get_val_u32(gguf, key) != 0)
            throw std::runtime_error("unsupported Granite CTC blank");
    }
    const auto tokens = dictionary(gguf, "tokenizer.ggml.tokens", GGUF_TYPE_STRING);
    const auto types = dictionary(gguf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32);
    const auto* data = static_cast<const unsigned char*>(gguf_get_arr_data(gguf, types));
    for (size_t i = 0; i < size_t(frames) * vocab; ++i)
        if (!std::isfinite(logits[i]))
            throw std::runtime_error("non-finite Granite CTC logit");

    // The pinned multilingual vocabulary uses unshifted IDs. The 255
    // special tokens are type 2, the byte fallback alphabet is type 6.
    std::string text, bytes;
    for (int id : core_ctc::greedy_decode_with_blank(logits, frames, vocab, 0, 0)) {
        int32_t type;
        std::memcpy(&type, data + size_t(id) * sizeof(type), sizeof(type));
        if (type == 2)
            continue;
        const std::string_view piece = gguf_get_arr_str(gguf, tokens, id);
        if (type == 6) {
            bytes += byte_value(piece);
            continue;
        }
        if (type != 1 || piece.empty())
            throw std::runtime_error("invalid Granite vocabulary piece");
        flush_bytes(text, bytes);
        // Replace the SentencePiece marker before ByteFallback. In particular,
        // the three bytes E2 96 81 as separate tokens remain a literal U+2581.
        constexpr std::string_view marker = "\xe2\x96\x81";
        size_t start = 0;
        for (size_t at = piece.find(marker); at != piece.npos; at = piece.find(marker, start)) {
            text += piece.substr(start, at - start);
            text += ' ';
            start = at + marker.size();
        }
        text += piece.substr(start);
    }
    flush_bytes(text, bytes);
    if (!valid_utf8(text) || text.find('\0') != std::string::npos)
        throw std::runtime_error("invalid Granite transcript");
    if (!text.empty() && text.front() == ' ')
        text.erase(0, 1); // Strip just one initial space, preserving internal and trailing whitespace.
    return text;
}

} // namespace granite5
