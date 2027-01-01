#pragma once

#include "nemotron_fa_acoustic.h"

#include <memory>

namespace nemotron_fa {

// Reads the pinned reference bundle with GGML CPU matmul. Experimental
// encoder-only quantization requires explicit internal opt-in; default F32.
// An instance is not reentrant; use a separate instance per concurrent call.
class gguf_acoustic final : public acoustic_weights {
public:
    gguf_acoustic();
    ~gguf_acoustic() override;
    bool load(const char* path, int threads, std::string& error, bool allow_encoder_candidate = false);
    const float* get(const std::string& name, std::initializer_list<int> shape) const override;
    bool linear(const std::string& name, const std::vector<float>& input, int rows, int in, int out, bool bias,
                bool pointwise, std::vector<float>& output) const override;

private:
    struct impl;
    std::unique_ptr<impl> data_;
};

} // namespace nemotron_fa
