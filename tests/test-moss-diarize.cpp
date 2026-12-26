#include <catch2/catch_test_macros.hpp>
#include "core/bpe.h"
#include "moss_diarize_diff.h"
#include <cstdlib>
#include <memory>
#include <limits>

TEST_CASE("MOSS speaker examples respect Qwen punctuation boundaries", "[unit][moss-diarize]") {
    std::unordered_map<std::string, int32_t> vocab;
    for (int b = 0; b < 256; ++b) {
        const char byte = (char)b;
        vocab.emplace(core_bpe::bytes_to_unicode(&byte, 1), b);
    }
    vocab["[S"] = 42474;
    const std::unordered_map<std::string, int32_t> merges{{"[ S", 0}};
    const std::string examples = "（[S01]、[S02]、[S03]…）";
    const std::vector<uint8_t> bytes(examples.begin(), examples.end());
    const std::vector<int32_t> expected(bytes.begin(), bytes.end());
    CHECK(core_bpe::tokenize_qwen(vocab, merges, examples) == expected);
    // The same merge is valid when the opening bracket begins the string.
    CHECK(core_bpe::tokenize_qwen(vocab, merges, "[S01]") == std::vector<int32_t>{42474, '0', '1', ']'});
}

TEST_CASE("Japanese MOSS v1.1 uses the upstream token IDs", "[live][moss-diarize]") {
    const char* model = std::getenv("CRISPASR_MOSS_JA_MODEL");
    if (!model || !*model)
        SKIP("set CRISPASR_MOSS_JA_MODEL to a Japanese MOSS v1.1 GGUF");
    auto p = moss_diarize_default_params();
    p.use_gpu = false;
    p.verbosity = 0;
    std::unique_ptr<moss_diarize_context, decltype(&moss_diarize_free)> ctx(moss_diarize_init_from_file(model, p),
                                                                            moss_diarize_free);
    REQUIRE(ctx);
    // jaykwok v1.1, 5b2a5a19, add_special_tokens=False
    auto check = [&](const char* text, const std::vector<int32_t>& ids) {
        INFO(text);
        std::vector<int32_t> actual(256);
        const int n = moss_diarize_tokenize(ctx.get(), text, actual.data(), (int)actual.size());
        REQUIRE(n >= 0);
        actual.resize(n);
        CHECK(actual == ids);
    };
    check("（[S01]、[S02]、[S03]…）",
          {9909, 58, 50, 15, 16, 60, 5373, 58, 50, 15, 17, 60, 5373, 58, 50, 15, 18, 60, 1940, 7552});
    check("[S01]", {42474, 15, 16, 60});
    check("<|im_start|>user\n", {151644, 872, 198});
    check("年末年始", {109702, 7948, 26606});
    check("S100", {50, 16, 15, 15});
    check("A [S01]", {32, 508, 50, 15, 16, 60});

    moss_diarize_diff::Trace trace;
    const float silence = 0;
    CHECK_FALSE(moss_diarize_diff::replay(ctx.get(), &silence, 1, {-1}, trace));
    CHECK_FALSE(moss_diarize_diff::replay(ctx.get(), &silence, 1, {151936}, trace));
}

TEST_CASE("MOSS decoder trajectory rejects invalid reference IDs before casting", "[unit][moss-diarize]") {
    std::vector<int32_t> ids;
    const float ref[] = {0, 151645};
    REQUIRE(moss_diarize_diff::read_trajectory(ref, 2, ids));
    CHECK(ids == std::vector<int32_t>{0, 151645});
    CHECK_FALSE(moss_diarize_diff::read_trajectory(nullptr, 1, ids));
    CHECK_FALSE(moss_diarize_diff::read_trajectory(ref, 0, ids));
    CHECK_FALSE(moss_diarize_diff::read_trajectory(ref, 1025, ids));
    for (float id :
         {-1.0f, 0.5f, 16777216.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
        CHECK_FALSE(moss_diarize_diff::read_trajectory(&id, 1, ids));
}
