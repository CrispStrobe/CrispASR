#include "nemotron_fa_quantization.h"

#include <cassert>
#include <string>

int main() {
    using namespace nemotron_fa;
    const char* leaves[] = {"attn.w_qkv.weight", "attn.out_proj.weight", "ffn.net.0.weight", "ffn.net.3.weight"};
    const int widths[][2] = {{1280, 3840}, {1280, 1280}, {1280, 5120}, {5120, 1280}};
    int count = 0;
    for (int i = 0; i < 32; ++i) {
        const auto prefix = "enc.layers." + std::to_string(i) + ".";
        for (int j = 0; j < 4; ++j) {
            const auto shape = encoder_quant_matrix(prefix + leaves[j]);
            assert(shape.in == widths[j][0] && shape.out == widths[j][1]);
            assert(shape.in % 256 == 0);
            ++count;
        }
    }
    assert(count == encoder_quant_matrix_count);
    const char* excluded[] = {
        "enc.layers.32.attn.w_qkv.weight",
        "enc.layers.00.attn.w_qkv.weight",
        "enc.layers.-1.attn.w_qkv.weight",
        "enc.layers.1x.attn.w_qkv.weight",
        "enc.layers.1.attn.w_qkv.weight.extra",
        "enc.layers.0.attn.out_proj.bias",
        "enc.layers.0.norm1.weight",
        "enc.layers.0.attn.q_norm.weight",
        "enc.pre_encode.proj.weight",
        "adapter.block.layers.0.attn.w_qkv.weight",
        "adapter.ctc.weight",
        "start.net.0.weight",
        "end.net.0.weight",
        "tokenizer.model_proto",
        "dense.hidden.weight",
        "fusion.start.net.0.weight",
    };
    for (const auto* name : excluded)
        assert(encoder_quant_matrix(name).in == 0);
}
