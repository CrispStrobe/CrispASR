// A language must not change the text for a Chatterbox without language tokens (Turbo, Nano, Kartoffelbox): it got
// lower case and accents split off, which only the multilingual model was trained on.
#include "../src/chatterbox.cpp"

#include <catch2/catch_test_macros.hpp>

namespace {

std::vector<int32_t> tokens(chatterbox_context& ctx, const char* language, const char* text) {
    chatterbox_set_language(&ctx, language);
    int n = 0;
    int32_t* ids = chatterbox_dump_text_tokens(&ctx, text, &n);
    REQUIRE(ids != nullptr);
    std::vector<int32_t> out(ids, ids + n);
    free(ids);
    return out;
}

} // namespace

TEST_CASE("Chatterbox lowercases for a tokenizer with language tokens only", "[unit][chatterbox][text-prep]") {
    chatterbox_context ctx;
    ctx.tokenizer.token_to_id = {{"J", 1}, {"j", 2}, {"a", 3}, {".", 4}, {" ", 5}};

    ctx.hp.arch = "chatterbox_turbo";
    REQUIRE(tokens(ctx, "de", "Ja") == std::vector<int32_t>{1, 3, 4});
    REQUIRE(tokens(ctx, nullptr, "Ja") == std::vector<int32_t>{1, 3, 4});

    ctx.hp.arch = "chatterbox";
    ctx.tokenizer.token_to_id["[en]"] = 6;
    ctx.tokenizer.token_to_id["[de]"] = 7;
    REQUIRE(tokens(ctx, "de", "Ja") == std::vector<int32_t>{7, 2, 3, 4});
    REQUIRE(tokens(ctx, "xx", "Ja") == std::vector<int32_t>{2, 3, 4}); // a language it does not know
}
