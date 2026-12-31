#pragma once

#include "nemotron_fa_dense.h"

#include <memory>

namespace nemotron_fa {

// Separate verified-reference hybrid bundle, native F32 CPU matrices only.
// The instance is not reentrant and cannot be advertised as CUDA BF16 V2.
class gguf_hybrid final : public local_head_weights {
public:
    gguf_hybrid();
    ~gguf_hybrid() override;
    bool load(const char* path, int threads, std::string& error);
    bool fusion_method(int endpoint, hybrid_fusion_method& method) const;
    const float* get(const std::string& name, std::initializer_list<int> shape) const override;
    bool project(const std::string& weight, const std::string& bias, const std::vector<float>& input,
                 int rows, int in, int out, int kernel, std::vector<float>& output) const override;

private:
    struct impl;
    std::unique_ptr<impl> data_;
};

} // namespace nemotron_fa
