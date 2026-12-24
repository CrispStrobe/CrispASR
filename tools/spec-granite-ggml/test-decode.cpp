// SPDX-License-Identifier: MIT
#include "decode.h"
#include "gguf.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr int vocab = 16384;
using Model = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

void check(bool ok) {
    if (!ok)
        throw std::runtime_error("Granite CTC assertion failed");
}

template <typename F> void rejects(F run) {
    try {
        run();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("accepted invalid Granite CTC input");
}

void fixtures() {
    Model model(gguf_init_empty(), gguf_free);
    auto* g = model.get();
    std::vector<const char*> pieces(vocab, ".");
    std::vector<int32_t> types(vocab, 1);
    types[0] = types[1] = 2;
    pieces[1] = "<|nospeech|>";
    pieces[2] = "▁Grü";
    pieces[3] = "ße";
    pieces[4] = "▁";
    pieces[5] = "▁世界";
    int byte = 6;
    for (const char* piece : {"<0xC3>", "<0xB6>", "<0x41>", "<0xE2>", "<0x96>", "<0x81>", "<0x00>", "<0xZY>"}) {
        pieces[byte] = piece;
        types[byte++] = 6;
    }
    types[14] = -1;
    gguf_set_val_u32(g, "stt.granite5_ctc.blank_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.blank_token_id", 0);
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", pieces.data(), pieces.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    auto transcript = [&](std::initializer_list<int> ids) {
        std::vector<float> logits(vocab * ids.size(), -2.0f);
        size_t row = 0;
        for (int id : ids)
            logits[vocab * row++ + id] = -1.0f;
        return granite5::decode(g, logits.data(), int(ids.size()));
    };
    check(transcript({0, 0, 1, 0}).empty());
    check(transcript({0, 2, 2, 3, 0, 3, 1, 3, 5, vocab - 1}) == "Grüßeßeße 世界.");
    check(transcript({4, 2, 3, 4, 5, 4}) == " Grüße  世界 ");
    check(transcript({6, 1, 7, 9, 10, 11}) == "ö▁");
    check(transcript({8, 6, 5}) == "�� 世界");
    for (int id : {12, 13, 14})
        rejects([&] { transcript({id}); });

    std::vector<float> tied(vocab, 0.0f);
    tied[2] = tied[3] = 1.0f;
    check(granite5::decode(g, tied.data(), 1) == "Grü");
    rejects([&] { granite5::decode(g, nullptr, 1); });
    rejects([&] { granite5::decode(g, tied.data(), -1); });
    tied.back() = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { granite5::decode(g, tied.data(), 1); });
    gguf_set_val_u32(g, "tokenizer.ggml.blank_token_id", 1);
    rejects([&] { transcript({2}); });
    gguf_set_val_u32(g, "tokenizer.ggml.blank_token_id", 0);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), 1);
    rejects([&] { transcript({2}); });
    gguf_set_val_str(g, "tokenizer.ggml.tokens", "invalid");
    rejects([&] { transcript({2}); });
}

} // namespace

int main(int argc, char** argv) {
    try {
        fixtures();
        if (argc == 1)
            return 0;
        if (argc != 3)
            throw std::invalid_argument("expected optional MODEL.gguf dec.ctc_logits.f32");
        Model model(gguf_init_from_file(argv[1], {true, nullptr}), gguf_free);
        std::ifstream input(argv[2], std::ios::binary | std::ios::ate);
        const std::streamoff size = input.tellg();
        constexpr std::streamoff row_bytes = vocab * sizeof(float);
        check(model && size > 0 && size <= 512 * row_bytes && size % row_bytes == 0);
        std::vector<float> logits(size / sizeof(float));
        input.seekg(0);
        check(bool(input.read(reinterpret_cast<char*>(logits.data()), size)));
        std::cout << granite5::decode(model.get(), logits.data(), int(size / row_bytes)) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
