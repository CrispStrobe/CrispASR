#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace core_spec_ctc {

// Compact CTC label vocabulary omits blank; label IDs above it therefore
// index one position earlier. First maximum wins ties, as in greedy_decode.
inline bool collapse(const std::vector<float>& logits, int frames, int vocab, int blank,
                     const std::vector<std::string>& labels, std::vector<std::string>& pieces) {
    pieces.clear();
    if (frames < 0 || vocab <= 0 || blank < 0 || blank >= vocab ||
        labels.size() != (size_t)vocab - 1 || logits.size() % (size_t)vocab ||
        logits.size() / (size_t)vocab != (size_t)frames)
        return false;
    int previous = -1;
    for (int t = 0; t < frames; ++t) {
        const float* row = logits.data() + (size_t)t * vocab;
        int best = 0;
        for (int v = 0; v < vocab; ++v) {
            if (!std::isfinite(row[v])) {
                pieces.clear();
                return false;
            }
            if (row[v] > row[best])
                best = v;
        }
        // A blank separates otherwise identical consecutive labels: collapse
        // repeated argmax IDs BEFORE removing blanks.
        if (best != previous && best != blank) {
            const auto& label = labels[best - (best > blank)];
            // Unknown has no reversible spelling. Do not manufacture a token.
            if (label.empty() || label == "<unk>") {
                pieces.clear();
                return false;
            }
            pieces.push_back(label);
        }
        previous = best;
    }
    return true;
}

// CTC and AR token IDs are not interchangeable. Even the piece vocabularies
// differ: the CTC head casefolds and strips punctuation. Round-trip through
// text with the model's SentencePiece byte decoder and target BPE. A missing
// byte-fallback mapping or control token makes this candidate unusable.
template <class DecodePieces, class EncodeText, class ValidToken, class DecodeTokens>
bool make_draft(const std::vector<float>& logits, int frames, int vocab, int blank,
                const std::vector<std::string>& labels, DecodePieces decode_pieces, EncodeText encode_text,
                ValidToken valid_token, DecodeTokens decode_tokens, std::vector<int32_t>& ids, std::string& text) {
    ids.clear();
    text.clear();
    std::vector<std::string> pieces;
    if (!collapse(logits, frames, vocab, blank, labels, pieces))
        return false;
    text = decode_pieces(pieces);
    if (text.empty())
        return pieces.empty(); // all blanks is a valid, empty draft
    auto proposed = encode_text(text);
    if (proposed.empty())
        return false;
    for (int32_t id : proposed)
        if (!valid_token(id))
            return false;
    if (decode_tokens(proposed) != text)
        return false;
    ids.swap(proposed);
    return true;
}

} // namespace core_spec_ctc
