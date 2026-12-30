#pragma once

#include "nemotron_fa_features.h"

#include <initializer_list>

namespace nemotron_fa {

// Read-only Original-head tensors in row-major PyTorch order. project() maps
// [rows, in*kernel] to [rows, out], using [out, in, kernel] or [out, in].
// Bias can be empty. Production CPU provider uses the shared GGML kernel.
class local_head_weights {
public:
    virtual ~local_head_weights() = default;
    virtual const float* get(const std::string& name, std::initializer_list<int> shape) const = 0;
    virtual bool project(const std::string& weight, const std::string& bias, const std::vector<float>& input,
                         int rows, int in, int out, int kernel, std::vector<float>& output) const = 0;
};

struct start_logits {
    std::vector<float> offsets;  // [words, 33], -160..160 ms
    std::vector<float> activity; // [words, 49]
};

// Single-scale pinned Original heads, F32 CPU, eval mode. Batches max 64;
// the caller handles preparation, chunking, and final interval projection.
bool start_head_forward(const local_head_weights& weights, const start_features& prepared, start_logits& output,
                        std::string& error);
bool end_head_forward(const local_head_weights& weights, const end_features& features, std::vector<float>& logits,
                      std::string& error);

// Expected shift of the physically valid offsets, not argmax. END falls
// back to the repaired baseline when all candidates are invalid.
bool decode_start_logits(const start_features& batch, const start_logits& logits, std::vector<double>& starts,
                         std::string& error);
bool decode_end_logits(const end_features& batch, const std::vector<float>& logits, std::vector<double>& ends,
                       std::string& error);

namespace head_detail {
bool convolution(const local_head_weights& weights, const std::string& prefix, const std::vector<float>& input,
                 int words, int frames, int in, int out, int kernel, int dilation,
                 std::vector<float>& output);
bool attention(const local_head_weights& weights, const std::string& prefix, const std::vector<float>& query,
               const std::vector<float>& values, const std::vector<uint8_t>& valid,
               int words, int frames, std::vector<float>& output);
} // namespace head_detail

} // namespace nemotron_fa
