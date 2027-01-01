#include <catch2/catch_test_macros.hpp>
#include "core/bpe.h"
#include "core/loop_guard.h"
#include "core/moss_diarize_segments.h"
#include "moss_diarize_diff.h"
#include <climits>
#include <cstdlib>
#include <cstring>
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

TEST_CASE("MOSS token limit follows the length of the recording", "[unit][moss-diarize]") {
    CHECK(moss_diarize_token_budget(16000 * 10, 16000) == 1024);
    CHECK(moss_diarize_token_budget(16000 * 600, 16000) == 7200);
    CHECK(moss_diarize_token_budget(INT_MAX, 16000) == 131072);
}

TEST_CASE("MOSS loop guard catches an endless sound, not repeated lines", "[unit][moss-diarize]") {
    const int32_t eos = 151645;
    core_loop_guard::Guard guard;
    // Normal text, then "あ、" without end: what the Japanese fine-tune writes when it is stuck.
    for (int32_t t = 0; t < 300; t++)
        REQUIRE((guard.accept(1000 + t, eos) && guard.ban < 0));
    int n = 0;
    while (guard.ban < 0 && n < 1000)
        REQUIRE(guard.accept(n++ % 2 ? 5373 : 30440, eos));
    CHECK(n == core_loop_guard::Guard::kWindow); // the decode stops here

    // The same short line again and again is speech: its time stamps move on.
    core_loop_guard::Guard lines;
    for (int32_t i = 0; i < 200; i++)
        for (int32_t t : {58, 15 + i / 100, 13, 15 + i / 10 % 10, 15 + i % 10, 1457, 50, 15, 16, 60, 5373, 30440})
            REQUIRE((lines.accept(t, eos) && lines.ban < 0));
}

TEST_CASE("MOSS windows keep the time of the whole recording", "[unit][moss-diarize]") {
    std::string all;
    moss_diarize_append_window(all, "[0.5][S01] a [2][S02] b [S] [3.25]", 0.0);
    moss_diarize_append_window(all, "[0.5][S01] in [S02] 1999 [2]", 590.4);
    CHECK(all == "[0.5][S01] a [2][S02] b [S] [3.25][590.90][S01] in [S02] 1999 [592.40]");
    const auto segs = moss_diarize_parse_output("[0.5][S01] a [2.0]" + all.substr(all.find("[590")));
    REQUIRE(segs.size() == 2);
    CHECK(segs[1].t0_cs == 59090);
    CHECK(segs[1].t1_cs == 59240);
}

TEST_CASE("MOSS segments keep text that is longer than one buffer", "[unit][moss-diarize]") {
    std::string cjk, words;
    for (int i = 0; i < 1000; i++) {
        cjk += "日";
        words += "word" + std::to_string(i) + " ";
    }
    words.pop_back();
    auto segs = moss_diarize_parse_output("[1.0][S03]" + cjk + "[9.0]");
    REQUIRE(segs.size() == 3);
    std::string joined;
    for (const auto& s : segs) {
        CHECK(strlen(s.text) % 3 == 0);
        CHECK(s.speaker_id == 3);
        CHECK(s.t0_cs == 100);
        CHECK(s.t1_cs == 900);
        joined += s.text;
    }
    CHECK(joined == cjk);
    joined.clear();
    for (const auto& s : moss_diarize_parse_output("[1.0][S01] " + words + " [9.0]"))
        joined += (joined.empty() ? "" : " ") + std::string(s.text);
    CHECK(joined == words);
    CHECK(moss_diarize_parse_output("[1.0][S01][2.0]").size() == 1);
    // A segment without its closing time, long enough to overflow a recursive matcher.
    CHECK(moss_diarize_parse_output("[1.0][S01]" + std::string(400000, 'x')).empty());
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
