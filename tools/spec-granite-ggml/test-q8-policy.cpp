// SPDX-License-Identifier: MIT
#include "core/granite_q8_policy.h"
#include <cstdio>
#include <cstring>

#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            std::fprintf(stderr, "failed: %s\n", #expr);                                                               \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

static int32_t hint(const ggml_tensor* t) {
    int32_t value = 0;
    std::memcpy(&value, reinterpret_cast<const uint8_t*>(t->op_params) + sizeof(int32_t), sizeof(value));
    return value;
}

int main() {
    CHECK(!core_granite_q8::enabled(nullptr, true));
    CHECK(!core_granite_q8::enabled("", true));
    CHECK(!core_granite_q8::enabled("0", true));
    CHECK(!core_granite_q8::enabled("1", false));
    CHECK(!core_granite_q8::enabled("true", true));
    CHECK(core_granite_q8::enabled("1", true));
    auto* c = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
    CHECK(c);
    auto* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, 4);
    auto* q8 = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, 256, 8);
    auto* q4 = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, 256, 8);
    auto* f16 = ggml_new_tensor_2d(c, GGML_TYPE_F16, 256, 8);
    auto* a = ggml_mul_mat(c, q8, x);
    auto* b = ggml_mul_mat(c, q4, x);
    auto* d = ggml_mul_mat(c, f16, x);
    auto* out = ggml_add(c, ggml_add(c, a, b), d);
    auto* g = ggml_new_graph(c);
    ggml_build_forward_expand(g, out);
    CHECK(hint(a) == GGML_HINT_NONE && hint(b) == GGML_HINT_NONE && hint(d) == GGML_HINT_NONE);
    CHECK(core_granite_q8::mark_stable_q8_matmuls(g) == 1);
    CHECK(hint(a) == GGML_HINT_CPU_AVX512_Q8_FALLBACK);
    CHECK(hint(b) == GGML_HINT_NONE && hint(d) == GGML_HINT_NONE && hint(out) == 0);
    ggml_free(c);
    return 0;
}
