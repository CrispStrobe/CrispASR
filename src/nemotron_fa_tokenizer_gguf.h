#pragma once

#include "nemotron_fa_tokenizer.h"

#include <memory>

namespace nemotron_fa {

// Exact serialized SentencePiece model from the pinned unquantized reference
// GGUF. Only the small tokenizer tensor is loaded; no acoustic weights.
class gguf_unit_tokenizer final : public unit_tokenizer {
public:
    gguf_unit_tokenizer();
    ~gguf_unit_tokenizer() override;
    bool load(const char* path, std::string& error);
    int piece_count() const override;
    int unknown_id() const override;
    int spacing_id() const override;
    bool encode(const std::string& text, std::vector<int>& ids) const override;

private:
    struct impl;
    std::unique_ptr<impl> data_;
};

} // namespace nemotron_fa
