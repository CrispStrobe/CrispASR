// tada_prompt.h — the transcript of a TADA voice reference as token ids.
//
// A reference holds one row of acoustic values for each token of its transcript,
// but neither the ids nor how the text was split. The ids must come out as many
// as the rows, or the prompt and the text to speak shift against each other: the
// end of the transcript is spoken, or the start of the text is lost.
//
// Files made before 2026-12-25 counted the tokens of tokenize_simple(), which
// differ from the published tokenizer's around punctuation and digits.
#pragma once

#include "bpe.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace core_tada {

// The ids of `text` that fit `n_rows`: split as the published tokenizer does, or
// else as older files were. Empty when neither fits; the caller then fills the
// rows with padding, as for a reference without a transcript.
inline std::vector<int32_t> prompt_text_ids(const std::unordered_map<std::string, int32_t>& token_to_id,
                                            const std::unordered_map<std::string, int32_t>& merge_rank,
                                            const std::string& text, int n_rows) {
    auto ids = core_bpe::tokenize_qwen_text(token_to_id, merge_rank, text, 3);
    if ((int)ids.size() == n_rows)
        return ids;
    ids = core_bpe::tokenize_simple(token_to_id, merge_rank, text);
    if ((int)ids.size() != n_rows)
        ids.clear();
    return ids;
}

} // namespace core_tada
