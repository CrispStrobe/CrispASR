// SPDX-License-Identifier: MIT
#pragma once

#include <string>

struct gguf_context;

namespace granite5 {

// Row-major [valid frames, 16384]. Exclude any padding before calling.
std::string decode(const gguf_context* gguf, const float* logits, int frames);

} // namespace granite5
