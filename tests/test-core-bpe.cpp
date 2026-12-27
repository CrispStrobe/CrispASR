// test-core-bpe.cpp — unit tests for core/bpe.h GPT-2 byte-level BPE.
//
// Verifies: byte_encoder table properties, utf8_encode, bytes_to_unicode,
// bpe_one (greedy merge), token_bytes_to_utf8, detokenize, per-byte
// fallback. No model load, pure CPU.

#include <catch2/catch_test_macros.hpp>

#include "core/bpe.h"
#include "core/tada_prompt.h"

#include <string>
#include <unordered_map>
#include <vector>

// ── byte_encoder table ─────────────────────────────────────────────────────

TEST_CASE("bpe — byte_encoder has 256 entries", "[unit][bpe]") {
    const auto& enc = core_bpe::byte_encoder();
    REQUIRE(enc.size() == 256);
}

TEST_CASE("bpe — byte_encoder maps all 256 values to unique codepoints", "[unit][bpe]") {
    const auto& enc = core_bpe::byte_encoder();
    std::unordered_map<int, int> seen;
    for (int b = 0; b < 256; b++) {
        REQUIRE(seen.find(enc[b]) == seen.end()); // must be unique
        seen[enc[b]] = b;
    }
    REQUIRE(seen.size() == 256);
}

TEST_CASE("bpe — printable ASCII bytes map to themselves", "[unit][bpe]") {
    const auto& enc = core_bpe::byte_encoder();
    // GPT-2 table: bytes 0x21..0x7E map to themselves (identity)
    for (int b = 0x21; b <= 0x7E; b++) {
        REQUIRE(enc[b] == b);
    }
}

// ── utf8_encode ────────────────────────────────────────────────────────────

TEST_CASE("bpe — utf8_encode ASCII", "[unit][bpe]") {
    std::string out;
    core_bpe::utf8_encode('A', out);
    REQUIRE(out == "A");
}

TEST_CASE("bpe — utf8_encode 2-byte", "[unit][bpe]") {
    std::string out;
    core_bpe::utf8_encode(0x00E9, out); // e-acute
    REQUIRE(out.size() == 2);
    REQUIRE((unsigned char)out[0] == 0xC3);
    REQUIRE((unsigned char)out[1] == 0xA9);
}

TEST_CASE("bpe — utf8_encode 3-byte", "[unit][bpe]") {
    std::string out;
    core_bpe::utf8_encode(0x4E16, out); // CJK character '世'
    REQUIRE(out.size() == 3);
}

// ── bytes_to_unicode ───────────────────────────────────────────────────────

TEST_CASE("bpe — bytes_to_unicode for ASCII printable", "[unit][bpe]") {
    // Printable ASCII maps to itself in the byte_encoder, so bytes_to_unicode
    // of "Hi" should produce "Hi" (identity)
    std::string result = core_bpe::bytes_to_unicode("Hi", 2);
    REQUIRE(result == "Hi");
}

TEST_CASE("bpe — bytes_to_unicode for null byte", "[unit][bpe]") {
    // Byte 0x00 is NOT in the printable range, so it maps to a non-ASCII
    // codepoint (256 or higher), producing a multi-byte UTF-8 string.
    char zero = '\0';
    std::string result = core_bpe::bytes_to_unicode(&zero, 1);
    REQUIRE(result.size() >= 2); // must be multi-byte UTF-8
}

// ── byte_decoder round-trip ────────────────────────────────────────────────

TEST_CASE("bpe — byte_decoder inverts byte_encoder", "[unit][bpe]") {
    const auto& enc = core_bpe::byte_encoder();
    const auto& dec = core_bpe::byte_decoder();
    REQUIRE(dec.size() == 256);
    for (int b = 0; b < 256; b++) {
        auto it = dec.find((uint32_t)enc[b]);
        REQUIRE(it != dec.end());
        REQUIRE(it->second == (uint8_t)b);
    }
}

// ── token_bytes_to_utf8 ────────────────────────────────────────────────────

TEST_CASE("bpe — token_bytes_to_utf8 round-trips ASCII", "[unit][bpe]") {
    // "hello" in byte-encoded form = "hello" (ASCII maps to itself)
    std::string result = core_bpe::token_bytes_to_utf8("hello");
    REQUIRE(result == "hello");
}

// ── bpe_one ────────────────────────────────────────────────────────────────

TEST_CASE("bpe — bpe_one whole-token lookup", "[unit][bpe]") {
    // Build a tiny vocab where "hello" is a single token
    std::unordered_map<std::string, int32_t> token_to_id = {{"h", 0}, {"e", 1}, {"l", 2}, {"o", 3}, {"hello", 10}};
    std::unordered_map<std::string, int32_t> merge_rank = {
        {"h e", 0},
        {"he l", 1},
        {"hel l", 2},
        {"hell o", 3},
    };

    // Byte-encode "hello" first (all printable ASCII → identity)
    std::string be = core_bpe::bytes_to_unicode("hello", 5);
    std::vector<int32_t> ids;
    core_bpe::bpe_one(token_to_id, merge_rank, be, ids);
    REQUIRE(ids.size() == 1);
    REQUIRE(ids[0] == 10); // merged all the way to "hello"
}

TEST_CASE("bpe — bpe_one partial merge", "[unit][bpe]") {
    // Vocab has "ab" and "c" but not "abc"
    std::unordered_map<std::string, int32_t> token_to_id = {{"a", 0}, {"b", 1}, {"c", 2}, {"ab", 10}};
    std::unordered_map<std::string, int32_t> merge_rank = {
        {"a b", 0},
    };

    std::string be = core_bpe::bytes_to_unicode("abc", 3);
    std::vector<int32_t> ids;
    core_bpe::bpe_one(token_to_id, merge_rank, be, ids);
    REQUIRE(ids.size() == 2);
    REQUIRE(ids[0] == 10); // "ab"
    REQUIRE(ids[1] == 2);  // "c"
}

TEST_CASE("bpe — bpe_one no merges (empty merge table)", "[unit][bpe]") {
    // Without merges, each byte-encoded codepoint is its own symbol
    std::unordered_map<std::string, int32_t> token_to_id = {{"h", 0}, {"i", 1}};
    std::unordered_map<std::string, int32_t> merge_rank; // empty

    std::string be = core_bpe::bytes_to_unicode("hi", 2);
    std::vector<int32_t> ids;
    core_bpe::bpe_one(token_to_id, merge_rank, be, ids);
    REQUIRE(ids.size() == 2);
    REQUIRE(ids[0] == 0); // "h"
    REQUIRE(ids[1] == 1); // "i"
}

TEST_CASE("bpe — bpe_one empty input", "[unit][bpe]") {
    std::unordered_map<std::string, int32_t> token_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<int32_t> ids;
    core_bpe::bpe_one(token_to_id, merge_rank, "", ids);
    REQUIRE(ids.empty());
}

TEST_CASE("bpe — Qwen pretokenizer preserves prompt punctuation and newline", "[unit][bpe][qwen]") {
    const auto pieces = core_bpe::qwen_pretokenize("audio, content\n");
    REQUIRE(pieces == std::vector<std::string>{"audio", ",", " content", "\n"});
}

// ── detokenize ─────────────────────────────────────────────────────────────

TEST_CASE("bpe — detokenize simple ASCII tokens", "[unit][bpe]") {
    // Token strings in the GGUF are stored in byte-encoded form. For
    // printable ASCII (0x21..0x7E), byte-encoded == raw text. But space
    // (0x20) is NOT in the printable range and maps to a non-identity
    // codepoint. So we byte-encode the space first.
    std::string space_encoded = core_bpe::bytes_to_unicode(" ", 1);
    std::vector<std::string> id_to_token = {"Hello", space_encoded + "world"};
    std::vector<int32_t> ids = {0, 1};
    std::string result = core_bpe::detokenize(id_to_token, ids.data(), ids.size());
    REQUIRE(result == "Hello world");
}

TEST_CASE("bpe — detokenize skips out-of-range IDs", "[unit][bpe]") {
    std::vector<std::string> id_to_token = {"ok"};
    std::vector<int32_t> ids = {0, 999, -1};
    std::string result = core_bpe::detokenize(id_to_token, ids.data(), ids.size());
    REQUIRE(result == "ok");
}

// ── SentencePiece BPE (Gemma / T5Gemma2), core_bpe::tokenize_spm_bpe ───────
//
// #412. This is a DIFFERENT algorithm from tokenize_simple(), not a variant of
// it, and the difference is invisible at a glance: both "tokenize text with
// BPE". Breeze TTS 2 shipped with the wrong one and produced a 208-token
// prompt where the reference had 185, which surfaced only as a parity failure
// three stages downstream.
//
// The vocabulary here is synthetic and tiny on purpose: these pin the
// ALGORITHM (▁ substitution, rank-ordered merging across the whole string,
// fallback) rather than any model's tokens, so they keep working when no
// checkpoint is present. The real-vocabulary check is exact equality against
// the Breeze fixture's prompt ids, which needs a 262k vocab and lives with the
// diff harness.

namespace {

// ▁ is U+2581, three UTF-8 bytes. Spelled out so a stray editor normalisation
// cannot silently turn it into a plain space and make these tests vacuous.
const std::string kLower = "\xe2\x96\x81";

struct SpmFixture {
    std::unordered_map<std::string, int32_t> vocab;
    std::unordered_map<std::string, int32_t> merges;
    SpmFixture() {
        vocab = {{"a", 1},   {"b", 2}, {"c", 3}, {kLower, 10}, {kLower + "a", 11}, {"ab", 20}, {kLower + "ab", 21},
                 {"abc", 30}};
        // "left right", lowest rank merges first.
        merges = {{kLower + " a", 0}, {"a b", 1}, {kLower + "a b", 2}, {"ab c", 3}};
    }
};

} // namespace

TEST_CASE("spm-bpe — a space becomes U+2581 and changes the result", "[unit][bpe][spm]") {
    SpmFixture f;
    // No space: a+b merge to "ab".
    REQUIRE(core_bpe::tokenize_spm_bpe(f.vocab, f.merges, "ab") == std::vector<int32_t>{20});
    // Leading space: the ▁ participates in merging and yields a DIFFERENT id.
    // If the normalizer were dropped, or a space were left as a space, this
    // would collapse onto the line above.
    REQUIRE(core_bpe::tokenize_spm_bpe(f.vocab, f.merges, " ab") == std::vector<int32_t>{21});
}

TEST_CASE("spm-bpe — merging runs across the whole string, not per word", "[unit][bpe][spm]") {
    SpmFixture f;
    // "a b" normalises to a ▁ b. No pair in the table matches, so all three
    // symbols survive — which is only observable because merging is NOT
    // confined within whitespace-delimited words.
    REQUIRE(core_bpe::tokenize_spm_bpe(f.vocab, f.merges, "a b") == std::vector<int32_t>{1, 10, 2});
}

TEST_CASE("spm-bpe — merges apply in rank order, not left to right", "[unit][bpe][spm]") {
    SpmFixture f;
    // " a" -> ▁ a, and rank 0 merges it to ▁a.
    REQUIRE(core_bpe::tokenize_spm_bpe(f.vocab, f.merges, " a") == std::vector<int32_t>{11});
}

TEST_CASE("spm-bpe — unknown symbols fall back per codepoint", "[unit][bpe][spm]") {
    SpmFixture f;
    // 'z' is in neither vocab nor merges: it must not abort the tokenization
    // or swallow the neighbouring tokens.
    const auto ids = core_bpe::tokenize_spm_bpe(f.vocab, f.merges, "az");
    REQUIRE(ids.size() == 1);
    REQUIRE(ids[0] == 1); // 'a' survives; 'z' has no id and is dropped
}

TEST_CASE("spm-bpe — empty input yields no tokens", "[unit][bpe][spm]") {
    SpmFixture f;
    REQUIRE(core_bpe::tokenize_spm_bpe(f.vocab, f.merges, "").empty());
}

TEST_CASE("spm-bpe — is NOT interchangeable with tokenize_simple", "[unit][bpe][spm]") {
    // The regression guard that matters. Both functions have the same
    // signature and both "do BPE", so the cheapest wrong refactor is to alias
    // one to the other. On a vocabulary built for SentencePiece they must
    // disagree: tokenize_simple byte-encodes through bytes_to_unicode() and
    // splits on whitespace, so it cannot produce the ▁-joined token at all.
    SpmFixture f;
    const auto spm = core_bpe::tokenize_spm_bpe(f.vocab, f.merges, " ab");
    const auto simple = core_bpe::tokenize_simple(f.vocab, f.merges, " ab");
    REQUIRE(spm == std::vector<int32_t>{21});
    REQUIRE(spm != simple);
}

// Pieces generated by Python `regex.findall` with the published patterns:
// Qwen2/3 (\p{N}) and Llama-3 / granite-4 (\p{N}{1,3}). Pins the \s+(?!\S) rule
// (a space run before a word leaves its last space to that word) and digit
// grouping - both differed from the tokenizers before the granite prompt fix.
TEST_CASE("qwen_pretokenize matches the Qwen2 / Llama-3 regex", "[bpe][pretokenize]") {
    using V = std::vector<std::string>;
    struct C {
        const char* in;
        V qwen, llama3;
    };
    const C cases[] = {
        {"format?\n ASSISTANT:", {"format", "?\n", " ASSISTANT", ":"}, {"format", "?\n", " ASSISTANT", ":"}},
        {"hello   world  foo", {"hello", "  ", " world", " ", " foo"}, {"hello", "  ", " world", " ", " foo"}},
        {"a  1", {"a", " ", " ", "1"}, {"a", " ", " ", "1"}},
        {"  leading", {" ", " leading"}, {" ", " leading"}},
        {"trailing   ", {"trailing", "   "}, {"trailing", "   "}},
        {"Numbers 12345 and 7",
         {"Numbers", " ", "1", "2", "3", "4", "5", " and", " ", "7"},
         {"Numbers", " ", "123", "45", " and", " ", "7"}},
        {"don't split   these\n\n x",
         {"don", "'t", " split", "  ", " these", "\n\n", " x"},
         {"don", "'t", " split", "  ", " these", "\n\n", " x"}},
    };
    for (const auto& c : cases) {
        INFO(c.in);
        CHECK(core_bpe::qwen_pretokenize(c.in) == c.qwen);
        CHECK(core_bpe::qwen_pretokenize(c.in, 3) == c.llama3);
    }
}

// Pieces from the published Qwen3 tokenizer.json (Hugging Face `tokenizers`).
// The byte version joins the punctuation, digits and marks below to the word
// before them, which gave MOSS-TTS other prompt ids than the original.
TEST_CASE("qwen_pretokenize splits non-ASCII text like the Qwen regex", "[bpe][pretokenize]") {
    using V = std::vector<std::string>;
    const std::pair<const char*, V> cases[] = {
        {"不行了。\n</user_inst>", {"不行了", "。\n", "</", "user", "_inst", ">"}},
        {"「大」、了", {"「大", "」、", "了"}},
        {"„Größe“ – 5 €", {"„Größe", "“", " –", " ", "5", " €"}},
        {"２０年", {"２", "０", "年"}},
        {"حالك؟", {"حالك", "؟"}},
        {"a  \n \n  b", {"a", "  \n \n", " ", " b"}},
        {"I'LL don't 'x", {"I", "'LL", " don", "'t", " '", "x"}},
        {"tail  ", {"tail", "  "}},
        {"", {}},
    };
    for (const auto& c : cases) {
        INFO(c.first);
        CHECK(core_bpe::qwen_pretokenize(c.first) == c.second);
    }
}

TEST_CASE("tokenize_qwen_text cleans whitespace and splits like the published tokenizers", "[bpe][pretokenize]") {
    // Every byte is a token; "9," and "2" + "0" exist as merges a real tokenizer
    // cannot reach across its split points.
    std::unordered_map<std::string, int32_t> vocab, merges;
    for (int b = 0; b < 256; b++) {
        const char ch = (char)b;
        vocab.emplace(core_bpe::bytes_to_unicode(&ch, 1), b);
    }
    vocab["0,"] = 1000;
    vocab["19"] = 1001;
    vocab["20"] = 1002;
    vocab["\xc4\xa0"
          "ab"] = 1003; // " ab"
    merges["0 ,"] = 0;
    merges["2 0"] = 1;
    merges["1 9"] = 2;
    merges["a b"] = 3;
    merges["\xc4\xa0 ab"] = 4;
    vocab["ab"] = 1004;

    using ids = std::vector<int32_t>;
    CHECK(core_bpe::tokenize_simple(vocab, merges, "20,") == ids{'2', 1000});
    CHECK(core_bpe::tokenize_qwen_text(vocab, merges, "20,", 3) == ids{1002, ','});
    CHECK(core_bpe::tokenize_qwen_text(vocab, merges, "1920", 3) == ids{1001, '2', '0'}); // 192|0
    CHECK(core_bpe::tokenize_qwen_text(vocab, merges, "1920") == ids{'1', '9', '2', '0'});
    CHECK(core_bpe::tokenize_qwen_text(vocab, merges, " \t ab\n\n  ab \n") == ids{1004, 1003});
    CHECK(core_bpe::tokenize_qwen_text(vocab, merges, " \n").empty());
}

TEST_CASE("tokenize_spm_bpe keeps spaces and newlines as Gemma does", "[bpe][spm]") {
    std::unordered_map<std::string, int32_t> vocab = {{"a", 1},
                                                      {"b", 2},
                                                      {"\xe2\x96\x81", 3},
                                                      {"\xe2\x96\x81"
                                                       "b",
                                                       4},
                                                      {"\n", 5}};
    std::unordered_map<std::string, int32_t> merges = {{"\xe2\x96\x81 b", 0}};
    CHECK(core_bpe::tokenize_spm_bpe(vocab, merges, "a b\nb") == std::vector<int32_t>{1, 4, 5, 2});
}

TEST_CASE("tokenize_spm_vocab takes the merge order from the token ids", "[bpe][spm]") {
    const std::unordered_map<std::string, int32_t> vocab = {{"<0xC3>", 1},
                                                            {"<0xA9>", 2},
                                                            {"ab", 10},
                                                            {"bc", 11},
                                                            {"\xe2\x96\x81"
                                                             "ab",
                                                             12},
                                                            {"abc", 13},
                                                            {"\n\n", 14},
                                                            {"a", 20},
                                                            {"b", 21},
                                                            {"c", 22},
                                                            {"\n", 23},
                                                            {"\xe2\x96\x81", 24}};
    using ids = std::vector<int32_t>;
    CHECK(core_bpe::tokenize_spm_vocab(vocab, "").empty());
    // "ab" has the lower id than "bc", then "abc" can form.
    CHECK(core_bpe::tokenize_spm_vocab(vocab, "abc") == ids{13});
    CHECK(core_bpe::tokenize_spm_vocab(vocab, "bcab") == ids{11, 10});
    CHECK(core_bpe::tokenize_spm_vocab(vocab, " ab\n\nc") == ids{12, 14, 22});
    // Leftmost pair first among equals.
    CHECK(core_bpe::tokenize_spm_vocab(vocab, "\n\n\n") == ids{14, 23});
    // Not in the vocabulary: byte tokens.
    CHECK(core_bpe::tokenize_spm_vocab(vocab, "a\xc3\xa9") == ids{20, 1, 2});
}

TEST_CASE("gpt2_pretokenize splits as tokenizers' ByteLevel does", "[bpe][unit][granite]") {
    using pieces = std::vector<std::string>;
    CHECK(core_bpe::gpt2_pretokenize("I can't, 'S 2023x") == pieces{"I", " can", "'t", ",", " '", "S", " 2023", "x"});
    CHECK(core_bpe::gpt2_pretokenize("a  b\n") == pieces{"a", " ", " b", "\n"});
    CHECK(core_bpe::gpt2_pretokenize("\n") == pieces{"\n"});
    CHECK(core_bpe::gpt2_pretokenize("x \n y?\n") == pieces{"x", " \n", " y", "?", "\n"});
    CHECK(core_bpe::gpt2_pretokenize("\ncan you") == pieces{"\n", "can", " you"});
    CHECK(core_bpe::gpt2_pretokenize("").empty());
}

TEST_CASE("a TADA transcript is split into as many tokens as its reference has rows", "[bpe][tada]") {
    // "\xc4\xa0" is the space of GPT-2's alphabet.
    const std::unordered_map<std::string, int32_t> vocab = {{"a", 1},
                                                            {"b", 2},
                                                            {",", 3},
                                                            {"b,", 4},
                                                            {"\xc4\xa0", 5},
                                                            {"c", 6},
                                                            {"\xc4\xa0"
                                                             "c",
                                                             7}};
    const std::unordered_map<std::string, int32_t> merges = {{"b ,", 0}, {"\xc4\xa0 c", 1}};
    using ids = std::vector<int32_t>;
    // As the published tokenizer does it: the comma is a piece of its own.
    CHECK(core_tada::prompt_text_ids(vocab, merges, "ab, c", 4) == ids{1, 2, 3, 7});
    // As files made before were counted: split at spaces only.
    CHECK(core_tada::prompt_text_ids(vocab, merges, "ab, c", 3) == ids{1, 4, 7});
    // Another text, or another tokenizer.
    CHECK(core_tada::prompt_text_ids(vocab, merges, "ab, c", 5).empty());
    CHECK(core_tada::prompt_text_ids(vocab, merges, "", 5).empty());
}

TEST_CASE("merges_from_vocab recovers the merges from the order of the tokens", "[bpe][unit][lfm2]") {
    // "abcd" was made of "ab" and "cd"; "xyz" of "xy" and "z", as "yz" is younger.
    const std::vector<std::string> vocab = {"a",  "b",  "c",    "d",  "x",   "y",         "z",
                                            "ab", "cd", "abcd", "xy", "xyz", "<|audio|>", "yz"};
    std::unordered_map<std::string, int32_t> ids;
    for (size_t i = 0; i < vocab.size(); i++)
        ids[vocab[i]] = (int32_t)i;
    const auto merges = core_bpe::merges_from_vocab(vocab, ids);
    CHECK(merges == std::vector<std::string>{"a b", "c d", "ab cd", "x y", "xy z", "y z"});

    std::unordered_map<std::string, int32_t> rank;
    for (size_t i = 0; i < merges.size(); i++)
        rank[merges[i]] = (int32_t)i;
    std::vector<int32_t> out;
    core_bpe::bpe_one(ids, rank, "abcdxyz", out);
    CHECK(out == std::vector<int32_t>{9, 11});
    CHECK(core_bpe::merges_from_vocab({}, {}).empty());
}
