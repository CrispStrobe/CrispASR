#pragma once

#include "nemotron_fa_ctc.h"

#include <functional>
#include <string>
#include <vector>

namespace nemotron_fa {

// Model-independent contract for the pinned Original per-unit tokenizer.
// The actual model must use SentencePiece; the interface permits small
// deterministic controls without bringing a model or optional libraries.
class unit_tokenizer {
public:
    virtual ~unit_tokenizer() = default;
    virtual int piece_count() const = 0;
    virtual int unknown_id() const = 0;
    virtual int spacing_id() const = 0;
    virtual bool encode(const std::string& text, std::vector<int>& ids) const = 0;
};

using unit_cleaner = std::function<bool(const std::string&, std::string&, std::string&)>;

struct tokenized_units {
    int blank = -1;
    std::vector<int> ids;
    std::vector<word_cut> cuts;
    std::vector<std::string> cleaned;
};

// Original requires independent explicit units, then exact identity with
// SentencePiece encoding of the cleaned, space-joined transcript. Original
// unit strings remain unchanged; cleaned strings are diagnostic only.
bool tokenize_units(const unit_tokenizer& model, const unit_cleaner& clean, const std::vector<std::string>& units,
                    tokenized_units& output, std::string& error);

} // namespace nemotron_fa
