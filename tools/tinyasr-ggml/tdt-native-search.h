#pragma once

#include "core/tinyasr_tdt.h"

bool compare_native_search(ggml_context* storage, ggml_tensor* frames, const core_tinyasr::FindWeight& find,
                           const char* trace, bool korean = false, bool decode_only = false);
