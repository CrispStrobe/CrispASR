#pragma once

#include "nemotron_fa_original.h"

#include <memory>

namespace nemotron_fa {

// Internal all-native Original CPU model. Reuses the verified independent
// loaders; a model instance is not reentrant. No architecture dispatch yet.
class gguf_original {
public:
    gguf_original();
    ~gguf_original();
    bool load(const char* path, int threads, std::string& error, bool allow_encoder_candidate = false);
    bool align(const std::vector<float>& audio, const std::vector<std::string>& units, const original_options& options,
               original_alignment& output, std::string& error) const;

private:
    struct impl;
    std::unique_ptr<impl> data_;
};

} // namespace nemotron_fa
