#pragma once

#include "nemotron_fa_acoustic.h"

#include <memory>

namespace nemotron_fa {

// Reads the lossless reference bundle via the existing core GGUF loader and
// uses GGML CPU matrix multiplication. No model dispatch or quantization.
// An instance is not reentrant; use a separate instance per concurrent call.
class gguf_acoustic final : public acoustic_weights {
public:
    gguf_acoustic();
    ~gguf_acoustic() override;
    bool load(const char* path, int threads, std::string& error);
    const float* get(const std::string& name, std::initializer_list<int> shape) const override;
    bool linear(const std::string& name, const std::vector<float>& input, int rows, int in, int out, bool bias,
                bool pointwise, std::vector<float>& output) const override;

private:
    struct impl;
    std::unique_ptr<impl> data_;
};

} // namespace nemotron_fa
