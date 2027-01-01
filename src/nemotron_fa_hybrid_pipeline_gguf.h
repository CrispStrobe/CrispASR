#pragma once

#include "nemotron_fa_hybrid_pipeline.h"

#include <memory>

namespace nemotron_fa {

// Two verified GGUF reference bundles, one native CPU diagnostic. Not
// production V2; no CUDA BF16 or quantization. Explicit diagnostic dispatch only.
class gguf_hybrid_diagnostic {
public:
    gguf_hybrid_diagnostic();
    ~gguf_hybrid_diagnostic();
    bool load(const char* original, const char* hybrid, int threads, std::string& error);
    bool align(const std::vector<float>& audio, const std::vector<std::string>& units, int head_batch_size,
               hybrid_diagnostic_alignment& output, std::string& error) const;

private:
    struct impl;
    std::unique_ptr<impl> data_;
};

} // namespace nemotron_fa
