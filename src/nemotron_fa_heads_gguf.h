#pragma once

#include "nemotron_fa_heads.h"

#include <memory>

namespace nemotron_fa {

// Load only the two local heads from the verified reference bundle. No
// acoustic model allocation, production dispatch, quantization or GPU.
class gguf_local_heads final : public local_head_weights {
public:
    gguf_local_heads();
    ~gguf_local_heads() override;
    bool load(const char* path, int threads, std::string& error);
    const float* get(const std::string& name, std::initializer_list<int> shape) const override;
    bool project(const std::string& weight, const std::string& bias, const std::vector<float>& input, int rows, int in,
                 int out, int kernel, std::vector<float>& output) const override;

private:
    struct impl;
    std::unique_ptr<impl> data_;
};
} // namespace nemotron_fa
