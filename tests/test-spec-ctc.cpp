#include "../src/core/spec_ctc.h"
#include "../src/core/spm_bpe.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using namespace core_spec_ctc;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

static std::vector<float> logits_for(const std::vector<int>& path, int v) {
    std::vector<float> logits(path.size() * v, -5.f);
    for (size_t t = 0; t < path.size(); ++t)
        logits[t * v + path[t]] = 5.f;
    return logits;
}

int main() {
    // IDs and label strings intentionally do not correspond to AR IDs.
    const std::vector<std::string> labels = {"<unk>", "a", "b", "c"};
    std::vector<std::string> pieces;
    auto logits = logits_for({4, 1, 1, 4, 1, 2, 2, 4}, 5);
    CHECK(collapse(logits, 8, 5, 4, labels, pieces));
    CHECK((pieces == std::vector<std::string>{"a", "a", "b"}));
    CHECK(collapse(logits_for({4, 4}, 5), 2, 5, 4, labels, pieces) && pieces.empty());
    CHECK(collapse({}, 0, 5, 4, labels, pieces) && pieces.empty());
    CHECK(collapse(logits_for({2, 0, 2, 3}, 5), 4, 5, 0, labels, pieces));
    CHECK((pieces == std::vector<std::string>{"a", "a", "b"}));
    CHECK(!collapse(logits_for({1, 0}, 5), 2, 5, 4, labels, pieces) && pieces.empty());
    CHECK(!collapse(logits, 7, 5, 4, labels, pieces));
    CHECK(!collapse(logits, 8, 4, 4, labels, pieces));
    CHECK(!collapse(logits, 8, 0, 4, labels, pieces));
    auto nan = logits;
    nan[2] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!collapse(nan, 8, 5, 4, labels, pieces) && pieces.empty());
    auto tie = logits_for({2}, 5);
    tie[1] = tie[2];
    CHECK(collapse(tie, 1, 5, 4, labels, pieces) && pieces == std::vector<std::string>{"a"});

    std::vector<int32_t> ids;
    std::string text;
    auto decode_pieces = [](const auto& ps) {
        std::string s;
        for (const auto& p : ps)
            s += p;
        return s;
    };
    auto encode = [](const auto& s) {
        return s == "aab" ? std::vector<int32_t>{71, 8} : std::vector<int32_t>{};
    };
    auto valid = [](int32_t id) { return id == 71 || id == 8; };
    auto decode_ids = [](const auto& tokens) {
        return tokens == std::vector<int32_t>{71, 8} ? "aab" : "";
    };
    CHECK(make_draft(logits, 8, 5, 4, labels, decode_pieces, encode, valid, decode_ids, ids, text));
    CHECK((ids == std::vector<int32_t>{71, 8}) && text == "aab");
    CHECK(make_draft(logits_for({4,4}, 5), 2, 5, 4, labels, decode_pieces, encode, valid, decode_ids, ids, text));
    CHECK(ids.empty() && text.empty());
    auto invalid_encode = [](const auto&) { return std::vector<int32_t>{-1}; };
    CHECK(!make_draft(logits, 8, 5, 4, labels, decode_pieces, invalid_encode, valid, decode_ids, ids, text));
    CHECK(ids.empty());
    auto loses_byte = [](const auto&) { return std::vector<int32_t>{71}; };
    CHECK(!make_draft(logits, 8, 5, 4, labels, decode_pieces, loses_byte, valid, decode_ids, ids, text));
    CHECK(ids.empty());

    // Actual native BPE: CTC emits smaller normalized labels at different
    // IDs, while the AR vocabulary merges them into a single token.
    const std::string ws = "\xE2\x96\x81";
    const std::vector<std::string> lower_labels = {ws + "h", "a", "l", "o"};
    const std::unordered_map<std::string,int32_t> vocab = {{ws + "hallo", 71}};
    const std::unordered_map<std::string,int32_t> merges =
        {{ws + " h", 0}, {ws + "h a", 1}, {ws + "ha l", 2}, {ws + "hal l", 3}, {ws + "hall o", 4}};
    auto decode_lower = [&](const auto& ps) {
        auto result = decode_pieces(ps);
        if (result.compare(0, ws.size(), ws) == 0)
            result.erase(0, ws.size());
        return result;
    };
    auto encode_bpe = [&](const std::string& str) {
        return core_spm_bpe::bpe_merge(ws + str, vocab, merges);
    };
    auto decode_bpe = [](const auto& tokens) {
        return tokens == std::vector<int32_t>{71} ? "hallo" : "";
    };
    auto is_vocab = [](int32_t id) { return id == 71; };
    CHECK(make_draft(logits_for({0,0,1,2,4,2,3}, 5), 7, 5, 4, lower_labels,
                     decode_lower, encode_bpe, is_vocab, decode_bpe, ids, text));
    CHECK(ids == std::vector<int32_t>{71} && text == "hallo");
}
