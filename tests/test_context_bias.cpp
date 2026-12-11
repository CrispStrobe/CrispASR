// tests/test_context_bias.cpp — Catch2 unit tests for CTC-WS phrase-boost trie.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "core/asr_context_bias.h"
#include "cohere_v2_hotwords.h"

#include <algorithm>
#include <numeric>
#include <vector>
#include <string>

using namespace core_context_bias;

// ── Helpers ──────────────────────────────────────────────────────────

// Trivial "tokenizer": each character maps to its ASCII value.
static std::vector<int32_t> char_tokenize(const std::string& s) {
    std::vector<int32_t> ids;
    for (char c : s)
        ids.push_back((int32_t)(unsigned char)c);
    return ids;
}

// ── Trie construction ────────────────────────────────────────────────

TEST_CASE("empty trie", "[context_bias]") {
    Trie trie;
    REQUIRE(trie.empty());

    MatchState st;
    std::vector<float> logits(256, 0.0f);
    apply_bias(trie, st, logits.data(), 256, 2.0f);
    // All logits should remain zero — no bias applied
    float sum = std::accumulate(logits.begin(), logits.end(), 0.0f);
    REQUIRE(sum == 0.0f);
}

TEST_CASE("single hotword insert + match", "[context_bias]") {
    Trie trie;
    // Insert "cat" as token IDs [99, 97, 116]
    trie.insert({99, 97, 116}, 5.0f);
    trie.build_failure_links();
    REQUIRE_FALSE(trie.empty());

    MatchState st;
    const int V = 256;
    const float boost = 2.0f;

    // At root: only token 99 ('c') should be boosted
    std::vector<float> logits(V, 0.0f);
    apply_bias(trie, st, logits.data(), V, boost);
    REQUIRE(logits[99] > 0.0f);  // 'c' boosted
    REQUIRE(logits[97] == 0.0f); // 'a' not boosted yet
    REQUIRE(logits[0] == 0.0f);  // unrelated token

    // Advance with 'c' (99)
    advance(trie, st, 99);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost);
    REQUIRE(logits[97] > 0.0f); // 'a' boosted (continues "ca")
    // 'c' is also boosted via failure link → root → 'c' (new "cat" start)
    REQUIRE(logits[99] > 0.0f);

    // Advance with 'a' (97)
    advance(trie, st, 97);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost);
    // 't' (116) should get boost + endpoint boost (5.0)
    REQUIRE(logits[116] >= boost + 5.0f);

    // Advance with 't' — hotword complete, back to root-ish
    advance(trie, st, 116);
}

TEST_CASE("multiple hotwords with overlap", "[context_bias]") {
    Trie trie;
    // "ab" and "abc"
    trie.insert({1, 2}, 3.0f);
    trie.insert({1, 2, 3}, 5.0f);
    trie.build_failure_links();

    MatchState st;
    const int V = 10;
    const float boost = 1.0f;

    // Root: token 1 ('a') should be boosted
    std::vector<float> logits(V, 0.0f);
    apply_bias(trie, st, logits.data(), V, boost);
    REQUIRE(logits[1] > 0.0f);

    advance(trie, st, 1);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost);
    // Token 2 ('b') should be boosted
    REQUIRE(logits[2] > 0.0f);

    advance(trie, st, 2);
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias(trie, st, logits.data(), V, boost);
    // Token 3 ('c') should be boosted (continues "abc")
    REQUIRE(logits[3] > 0.0f);
}

TEST_CASE("mismatch resets via failure links", "[context_bias]") {
    Trie trie;
    trie.insert({1, 2, 3}, 5.0f);
    trie.build_failure_links();

    MatchState st;

    // Match prefix "1, 2"
    advance(trie, st, 1);
    advance(trie, st, 2);

    // Now mismatch with token 9 — should reset
    advance(trie, st, 9);
    REQUIRE(st.node == 0); // back at root

    // Token 1 should still be boostable from root
    std::vector<float> logits(10, 0.0f);
    apply_bias(trie, st, logits.data(), 10, 1.0f);
    REQUIRE(logits[1] > 0.0f);
}

TEST_CASE("failure link suffix match", "[context_bias]") {
    Trie trie;
    // "abc" and "bc"
    trie.insert({1, 2, 3}, 5.0f);
    trie.insert({2, 3}, 3.0f);
    trie.build_failure_links();

    MatchState st;
    // Start matching "a, b"
    advance(trie, st, 1); // in "a" prefix
    advance(trie, st, 2); // in "ab" prefix

    // Now mismatch with 9 — should fall back.
    // But "b" is a prefix of "bc", so via failure links we might land
    // at the "b" node of the "bc" pattern.
    advance(trie, st, 9);
    // After mismatch, we should be back at root
    // (9 is not a child of any node in the "bc" path either)
}

// ── parse_hotwords ───────────────────────────────────────────────────

TEST_CASE("parse_hotwords basic", "[context_bias]") {
    auto hw = parse_hotwords("Acme Corp, Sandra Berenz, GPU-PB");
    REQUIRE(hw.size() == 3);
    REQUIRE(hw[0] == "Acme Corp");
    REQUIRE(hw[1] == "Sandra Berenz");
    REQUIRE(hw[2] == "GPU-PB");
}

TEST_CASE("parse_hotwords with boost suffix", "[context_bias]") {
    auto hw = parse_hotwords("Berenz^5.0, NVIDIA^3.0, plain");
    REQUIRE(hw.size() == 3);
    REQUIRE(hw[0] == "Berenz^5.0");
    REQUIRE(hw[1] == "NVIDIA^3.0");
    REQUIRE(hw[2] == "plain");
}

TEST_CASE("parse_hotwords empty and whitespace", "[context_bias]") {
    REQUIRE(parse_hotwords("").empty());
    REQUIRE(parse_hotwords("  ,  ,  ").empty());
    auto hw = parse_hotwords("  foo  ,  bar  ");
    REQUIRE(hw.size() == 2);
    REQUIRE(hw[0] == "foo");
    REQUIRE(hw[1] == "bar");
}

// ── build_trie convenience ───────────────────────────────────────────

TEST_CASE("build_trie with char tokenizer", "[context_bias]") {
    auto trie = build_trie({"cat", "car"}, char_tokenize, 2.0f);
    REQUIRE_FALSE(trie.empty());
    // Should have nodes for: root → c → a → t, and c → a → r
    // At least 5 nodes: root, c, a, t, r
    REQUIRE(trie.nodes.size() >= 5);
}

TEST_CASE("build_trie with boost suffix", "[context_bias]") {
    auto trie = build_trie({"cat^10.0"}, char_tokenize, 2.0f);
    REQUIRE_FALSE(trie.empty());

    MatchState st;
    advance(trie, st, 'c');
    advance(trie, st, 'a');

    // At "ca" node, 't' should get boost + 10.0 endpoint
    std::vector<float> logits(256, 0.0f);
    apply_bias(trie, st, logits.data(), 256, 1.5f);
    REQUIRE(logits['t'] >= 11.5f); // 1.5 prefix + 10.0 endpoint
}

// ── edge cases ───────────────────────────────────────────────────────

TEST_CASE("single-token hotword", "[context_bias]") {
    Trie trie;
    trie.insert({42}, 5.0f);
    trie.build_failure_links();

    MatchState st;
    std::vector<float> logits(100, 0.0f);
    apply_bias(trie, st, logits.data(), 100, 1.0f);
    // Token 42 should be boosted with prefix_boost + endpoint_boost
    REQUIRE(logits[42] >= 6.0f); // 1.0 + 5.0
}

TEST_CASE("token ID out of vocab range ignored", "[context_bias]") {
    Trie trie;
    trie.insert({999}, 5.0f); // token 999 > vocab size 100
    trie.build_failure_links();

    MatchState st;
    std::vector<float> logits(100, 0.0f);
    apply_bias(trie, st, logits.data(), 100, 1.0f);
    // Should not crash, and no logit should be modified
    float sum = std::accumulate(logits.begin(), logits.end(), 0.0f);
    REQUIRE(sum == 0.0f);
}

TEST_CASE("repeated advance and reset", "[context_bias]") {
    Trie trie;
    trie.insert({1, 2, 3}, 5.0f);
    trie.build_failure_links();

    MatchState st;

    // Match full sequence twice
    for (int rep = 0; rep < 2; rep++) {
        advance(trie, st, 1);
        advance(trie, st, 2);
        advance(trie, st, 3);
    }

    // Manual reset
    st.reset();
    REQUIRE(st.node == 0);
}

// ── apply_bias_ar: start vs continue boost (cohere_v2 greedy decoding) ──

TEST_CASE("apply_bias_ar on an empty trie is a no-op", "[context_bias]") {
    Trie trie;
    MatchState st;
    std::vector<float> logits(256, 1.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    for (float x : logits)
        REQUIRE(x == 1.0f);
}

TEST_CASE("apply_bias_ar: start boost at the root, continue boost inside a match", "[context_bias]") {
    auto trie = build_trie({"cat"}, char_tokenize, 0.0f);
    MatchState st;
    std::vector<float> logits(256, 0.0f);

    // Nothing started: only the first token of the hotword, by the start boost.
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['c'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
    REQUIRE(logits['a'] == 0.0f);
    REQUIRE(logits['t'] == 0.0f);

    // After "c": "a" continues it (continue boost), and "c" can still start a
    // new one from the root (start boost).
    advance(trie, st, 'c');
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['a'], Catch::Matchers::WithinAbs(4.0f, 1e-6f));
    REQUIRE_THAT(logits['c'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
    REQUIRE(logits['t'] == 0.0f);

    // A token that leaves the hotword drops back to the root.
    advance(trie, st, 'x');
    REQUIRE(st.node == 0);
}

TEST_CASE("apply_bias_ar gives a weak first token no start boost", "[context_bias]") {
    auto trie = build_trie({"cat", "dog"}, char_tokenize, 0.0f);
    trie.nodes[trie.nodes[0].children.at('c')].weak_start = true;
    MatchState st;
    std::vector<float> logits(256, 0.0f);

    // Only "dog" gets the start boost.
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE(logits['c'] == 0.0f);
    REQUIRE_THAT(logits['d'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));

    // Once the decoder writes "c" on its own, "a" still gets the continue boost.
    advance(trie, st, 'c');
    std::fill(logits.begin(), logits.end(), 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['a'], Catch::Matchers::WithinAbs(4.0f, 1e-6f));
    REQUIRE(logits['c'] == 0.0f);
}

TEST_CASE("apply_bias_ar adds a word's own ^weight on the completing token", "[context_bias]") {
    auto trie = build_trie({"ab^1.5"}, char_tokenize, 0.0f);
    MatchState st;
    advance(trie, st, 'a');
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['b'], Catch::Matchers::WithinAbs(4.0f + 1.5f, 1e-6f));
}

TEST_CASE("apply_bias_ar ignores token ids outside the vocabulary", "[context_bias]") {
    Trie trie;
    trie.insert({300, 5}, 0.0f);
    trie.build_failure_links();
    MatchState st;
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f); // id 300 >= n_vocab: must not write
    for (float x : logits)
        REQUIRE(x == 0.0f);
}

TEST_CASE("apply_bias_ar follows failure links into a suffix hotword", "[context_bias]") {
    // "ab" and "bc": after "a","b" the state is inside "ab" (complete), and its
    // failure link points into "bc", so "c" continues that one.
    auto trie = build_trie({"ab", "bc"}, char_tokenize, 0.0f);
    MatchState st;
    advance(trie, st, 'a');
    advance(trie, st, 'b');
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 2.0f, 4.0f);
    REQUIRE_THAT(logits['c'], Catch::Matchers::WithinAbs(4.0f, 1e-6f));
    REQUIRE_THAT(logits['a'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
    REQUIRE_THAT(logits['b'], Catch::Matchers::WithinAbs(2.0f, 1e-6f));
}

// Cohere Transcribe 2 / Nano. Exercise the same BPE merges and classification
// as the setter with a small vocabulary and synthetic logits (#659).
TEST_CASE("Cohere hotwords leave a one-letter start to the decoder", "[context_bias]") {
    const std::string marker = "\xE2\x96\x81";
    const std::vector<std::string> vocab = {marker + "G", "G", "U", "F", marker + "g", marker + "Go"};
    const std::unordered_map<std::string, int32_t> ids = {{vocab[0], 0}, {"G", 1},      {"U", 2},
                                                          {"F", 3},      {vocab[4], 4}, {vocab[5], 5}};
    const auto trie = cohere_v2_hotwords::build({"GGUF", "Go"}, vocab, ids, {{marker + " G", 0}, {marker + "G o", 1}});
    MatchState st;
    std::vector<float> logits = {0, 0, 0, 0, 2, -5};
    apply_bias_ar(trie, st, logits.data(), (int)logits.size(), 3.0f, 6.0f);
    CHECK(logits[0] == 0.0f); // "▁G" must not win over "▁g" in "guten".
    CHECK(std::max_element(logits.begin(), logits.end()) == logits.begin() + 4);
    CHECK(logits[5] == -2.0f); // "▁Go" still gets the start boost.

    for (int id = 0; id < 3; ++id) {
        advance(trie, st, id);
        std::fill(logits.begin(), logits.end(), 0.0f);
        apply_bias_ar(trie, st, logits.data(), (int)logits.size(), 3.0f, 6.0f);
        CHECK(logits[id + 1] == 6.0f); // G, U, F
        CHECK(logits[0] == 0.0f);
    }
}

TEST_CASE("Cohere counts Unicode letters and numbers in SentencePiece starts", "[context_bias]") {
    using cohere_v2_hotwords::weak_start;
    CHECK(weak_start(""));
    CHECK(weak_start("\xE2\x96\x81")); // bare ▁
    CHECK(weak_start("T-"));
    CHECK(weak_start("G\xE2\x80\x94")); // em dash
    CHECK(weak_start("e\xCC\x81"));     // combining acute
    CHECK(weak_start("\xC3\xA9"));      // precomposed é
    CHECK(weak_start("\xE7\x8C\xAB"));  // 猫
    CHECK_FALSE(weak_start("A7"));
    CHECK_FALSE(weak_start("1-2"));
    CHECK_FALSE(weak_start("\xC3\xA9t"));
    CHECK_FALSE(weak_start("\xE7\x8C\xAB\xE7\x8C\xAB"));
    CHECK_FALSE(weak_start("X\xD9\xA3")); // Arabic-Indic digit three
}

TEST_CASE("Cohere byte fallback is one byte regardless of its printed spelling", "[context_bias]") {
    // Without a dedicated ▁ token, BPE encodes it as three separate bytes.
    const auto trie = cohere_v2_hotwords::build({"Q"}, {"<0xE2>", "<0x96>", "<0x81>", "Q"},
                                                {{"<0xE2>", 0}, {"<0x96>", 1}, {"<0x81>", 2}, {"Q", 3}}, {});
    MatchState st;
    float logits[4] = {};
    apply_bias_ar(trie, st, logits, 4, 3.0f, 6.0f);
    CHECK(logits[0] == 0.0f);
    advance(trie, st, 0);
    apply_bias_ar(trie, st, logits, 4, 3.0f, 6.0f);
    CHECK(logits[1] == 6.0f);
}

TEST_CASE("Cohere applies a weak hotword weight once when it also completes a phrase", "[context_bias]") {
    const std::string marker = "\xE2\x96\x81";
    const auto trie =
        cohere_v2_hotwords::build({"Go G^2", "G^1.5"}, {marker + "Go", marker + "G"},
                                  {{marker + "Go", 0}, {marker + "G", 1}}, {{marker + " G", 0}, {marker + "G o", 1}});
    MatchState st;
    float start[2] = {};
    apply_bias_ar(trie, st, start, 2, 3.0f, 6.0f);
    CHECK(start[1] == 1.5f); // only the explicit weight
    float ctc[2] = {};
    apply_bias(trie, st, ctc, 2, 3.0f);
    CHECK(ctc[1] == 4.5f); // CTC ignores the weak-start flag.

    advance(trie, st, 0);
    float end[2] = {};
    apply_bias_ar(trie, st, end, 2, 3.0f, 6.0f);
    CHECK(end[1] == 6.0f + 2.0f + 1.5f);
}

TEST_CASE("apply_bias_ar preserves all matching edges and counts each endpoint once", "[context_bias]") {
    const auto trie = build_trie({"abc^2", "bc^4", "c^1"}, char_tokenize, 0.0f);
    MatchState st;
    advance(trie, st, 'a');
    advance(trie, st, 'b');
    std::vector<float> logits(256, 0.0f);
    apply_bias_ar(trie, st, logits.data(), 256, 3.0f, 6.0f);
    CHECK(logits['c'] == (6.0f + 2.0f) + (6.0f + 4.0f) + (3.0f + 1.0f));
}
