// test-plamo3-tokenizer.cpp — PLaMo-3 tokenizer in the vendored llama.cpp
// (#745; ported from ggml-org/llama.cpp PRs #30045, #29734, #29580, #30090).
//
// Weight-free: a tiny `tokenizer.ggml.model = plamo3` vocabulary is built in
// memory and loaded vocab-only through llama_model_init_from_user. The special
// tokens sit at the ids and carry the types of pfnet's official GGUF
// (plamo-3-translate-0.8b-Q4_K_M.gguf), so the checks are about that file:
//   - the vocab type is accepted (it was rejected as "unknown tokenizer"),
//   - BOS is prepended (add_bos_token = true),
//   - <|plamo:...|> markup is parsed into single control tokens,
//   - runs of >= 4 equal characters / >= 2 spaces are cut out before the DP,
//     exactly as the HF Plamo3Tokenizer's boundary regexes do,
//   - a leading U+FEFF is kept (PLaMo-3) rather than dropped (PLaMo-2),
//   - generation ends on <|plamo:tag|> (EOT) and <|plamo:bos|> (EOS), and
//     "</s>" is an ordinary token, neither EOG nor control.

#include "gguf.h"
#include "llama.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

enum { T_NORMAL = 1, T_UNKNOWN = 2, T_CONTROL = 3, T_BYTE = 6 };

struct tok {
    std::string text;
    float score;
    int type;
};

struct built_vocab {
    std::vector<tok> toks;
    int id(const std::string& t) const {
        for (size_t i = 0; i < toks.size(); ++i)
            if (toks[i].text == t)
                return (int)i;
        return -1;
    }
};

built_vocab make_vocab() {
    built_vocab v;
    auto& t = v.toks;
    // ids 0..31 as in pfnet's GGUF
    const char* specials[] = {"<|plamo:unk|>", "<|plamo:bos|>", "<|plamo:eos|>",
                              "<|plamo:pad|>", "<|plamo:op|>",  "<|plamo:file_separator|>",
                              "<|plamo:boh|>"};
    for (int i = 0; i < 7; ++i)
        t.push_back({specials[i], 0.0f, i == 0 ? T_UNKNOWN : T_CONTROL});
    for (char c : std::string("\a\b\t\n\v\f\r"))
        t.push_back({std::string(1, c), -99.993f, T_NORMAL});
    const char* specials2[] = {"<|plamo:bom|>",  "<|plamo:eom|>",        "<|plamo:tag|>",        "<|plamo:key|>",
                               "<|plamo:val|>",  "<|plamo:msg|>",        "<|plamo:index|>",      "<|plamo:item|>",
                               "<|plamo:sep|>",  "<|plamo:fim_prefix|>", "<|plamo:fim_suffix|>", "<|plamo:fim_middle|>",
                               "<|plamo:bool|>", "<|plamo:choice|>",     "<|plamo:score|>",      "<|plamo:begin|>",
                               "<|plamo:end|>",  "<|plamo:constrain|>"};
    for (const char* s : specials2)
        t.push_back({s, 0.0f, T_CONTROL});
    for (int b = 0; b < 256; ++b) {
        char hex[8];
        snprintf(hex, sizeof(hex), "<0x%02X>", b);
        t.push_back({hex, 0.0f, T_BYTE});
    }
    // Normal pieces (DP cost = -score). The scores make the segmented and the
    // unsegmented DP disagree: "xaaaa" is "xa"+"aaa" (cost 2) unsegmented but
    // "x"+"aa"+"aa" once the run is cut out; "b  c" is "b "+" c" (2.5) vs
    // "b"+"  "+"c".
    const tok normal[] = {
        {"dataset", -1.0f, T_NORMAL}, {"translation", -1.0f, T_NORMAL}, {"input", -1.0f, T_NORMAL},
        {"output", -1.0f, T_NORMAL},  {"lang", -1.0f, T_NORMAL},        {"en", -1.0f, T_NORMAL},
        {"Hello", -1.0f, T_NORMAL},   {" world", -1.0f, T_NORMAL},      {"x", -5.0f, T_NORMAL},
        {"a", -5.0f, T_NORMAL},       {"xa", -1.0f, T_NORMAL},          {"aa", -1.0f, T_NORMAL},
        {"aaa", -1.0f, T_NORMAL},     {"aaaa", -3.0f, T_NORMAL},        {"b", -5.0f, T_NORMAL},
        {"c", -5.0f, T_NORMAL},       {"b ", -1.0f, T_NORMAL},          {" c", -1.5f, T_NORMAL},
        {"  ", -9.0f, T_NORMAL},      {" ", -6.0f, T_NORMAL},           {"</s>", -2.0f, T_NORMAL},
    };
    for (const auto& n : normal)
        t.push_back(n);
    return v;
}

struct model_deleter {
    void operator()(llama_model* m) const { llama_model_free(m); }
};

std::unique_ptr<llama_model, model_deleter> load_vocab_only(const built_vocab& v) {
    gguf_context* g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "plamo3");
    gguf_set_val_str(g, "tokenizer.ggml.model", "plamo3");
    gguf_set_val_str(g, "tokenizer.ggml.pre", "default");
    std::vector<const char*> texts;
    std::vector<float> scores;
    std::vector<int32_t> types;
    for (const auto& t : v.toks) {
        texts.push_back(t.text.c_str());
        scores.push_back(t.score);
        types.push_back(t.type);
    }
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", texts.data(), texts.size());
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    // As in pfnet/plamo-3-translate-0.8b-GGUF.
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.padding_token_id", 3);
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);
    gguf_set_val_u32(g, "tokenizer.ggml.eot_token_id", 16);
    gguf_set_val_u32(g, "tokenizer.ggml.eom_token_id", 2);
    gguf_set_val_bool(g, "tokenizer.ggml.add_space_prefix", false);
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(g, "tokenizer.ggml.add_eos_token", false);

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* m = llama_model_init_from_user(g, nullptr, nullptr, mp);
    gguf_free(g);
    return std::unique_ptr<llama_model, model_deleter>(m);
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text, bool add_special,
                                  bool parse_special) {
    std::vector<llama_token> out(text.size() * 4 + 8);
    const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), out.data(), (int32_t)out.size(),
                                     add_special, parse_special);
    REQUIRE(n >= 0);
    out.resize((size_t)n);
    return out;
}

std::string piece(const llama_vocab* vocab, llama_token t, bool special) {
    char buf[64];
    const int32_t n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, special);
    REQUIRE(n >= 0);
    return std::string(buf, (size_t)n);
}

} // namespace

TEST_CASE("plamo3 vocab: loads and tokenizes like the HF Plamo3Tokenizer", "[unit][plamo]") {
    const built_vocab v = make_vocab();
    auto model = load_vocab_only(v);
    REQUIRE(model);
    const llama_vocab* vocab = llama_model_get_vocab(model.get());
    REQUIRE(llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_PLAMO3);
    REQUIRE(llama_vocab_n_tokens(vocab) == (int32_t)v.toks.size());
    REQUIRE(llama_vocab_get_add_bos(vocab));
    REQUIRE_FALSE(llama_vocab_get_add_eos(vocab));
    REQUIRE(llama_vocab_bos(vocab) == 1);

    SECTION("BOS is prepended and PFML3 markup becomes single control tokens") {
        const auto ids = tokenize(vocab, "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input", true, true);
        const std::vector<llama_token> expected = {1, 16, v.id("dataset"), 19, v.id("translation"), 16, v.id("input")};
        REQUIRE(ids == expected);
        REQUIRE(tokenize(vocab, "<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>", false, true) ==
                std::vector<llama_token>{17, v.id("lang"), 18, v.id("en"), 19});
    }

    SECTION("markup is segmented out of raw text too (HF _sp_token_matcher)") {
        // Without special-token parsing the pre-segmentation still isolates
        // the markup, and the DP then picks the whole token: same ids.
        REQUIRE(tokenize(vocab, "Hello<|plamo:tag|> world", false, false) ==
                std::vector<llama_token>{v.id("Hello"), 16, v.id(" world")});
    }

    SECTION("runs of >= 4 equal characters are cut out before the DP") {
        REQUIRE(tokenize(vocab, "xaaaa", false, false) == std::vector<llama_token>{v.id("x"), v.id("aa"), v.id("aa")});
        // Three are not a run: the global DP is free to split across them.
        REQUIRE(tokenize(vocab, "xaaa", false, false) == std::vector<llama_token>{v.id("xa"), v.id("aa")});
    }

    SECTION("runs of >= 2 spaces are cut out before the DP") {
        REQUIRE(tokenize(vocab, "b  c", false, false) == std::vector<llama_token>{v.id("b"), v.id("  "), v.id("c")});
        REQUIRE(tokenize(vocab, "b c", false, false) == std::vector<llama_token>{v.id("b "), v.id("c")});
    }

    SECTION("a leading U+FEFF is kept as bytes, not dropped") {
        const auto ids = tokenize(vocab, "\xEF\xBB\xBFx", false, false);
        REQUIRE(ids == std::vector<llama_token>{v.id("<0xEF>"), v.id("<0xBB>"), v.id("<0xBF>"), v.id("x")});
    }

    SECTION("end of generation: <|plamo:tag|> and <|plamo:bos|>, not </s>") {
        REQUIRE(llama_vocab_is_eog(vocab, 16));
        REQUIRE(llama_vocab_is_eog(vocab, 1));
        REQUIRE_FALSE(llama_vocab_is_eog(vocab, 19)); // <|plamo:msg|>
        const llama_token s = v.id("</s>");
        REQUIRE_FALSE(llama_vocab_is_eog(vocab, s));
        REQUIRE_FALSE(llama_vocab_is_control(vocab, s));
        REQUIRE(piece(vocab, s, false) == "</s>");
        REQUIRE(tokenize(vocab, "</s>", false, true) == std::vector<llama_token>{s});
        // Control tokens render only on request.
        REQUIRE(piece(vocab, 16, false).empty());
        REQUIRE(piece(vocab, 16, true) == "<|plamo:tag|>");
    }
}
