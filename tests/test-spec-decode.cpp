#include "../src/core/spec_decode.h"
#include "../src/core/spec_external.h"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>

using namespace core_spec_decode;

#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                                                    \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

// A wrong cached prefix poisons every subsequent prediction. Write even
// rejected inputs, as the real multi-position decoder does.
static Stats check(const Tokens& target, const Tokens& draft, size_t k, size_t limit) {
    constexpr size_t prompt = 3;
    Tokens kv(prompt + limit, -1), output;
    Stats stats;
    auto verify = [&](const Tokens& ids, size_t past, Tokens& predictions) {
        CHECK(past >= prompt && past + ids.size() <= kv.size());
        CHECK(!output.empty() && past == prompt + output.size() - 1);
        CHECK(!ids.empty() && ids.size() <= k);
        for (size_t j = 0; j < ids.size(); ++j) {
            kv[past + j] = ids[j];
            const size_t pos = past + j + 1 - prompt;
            const bool valid =
                pos <= target.size() && std::equal(kv.begin() + prompt, kv.begin() + past + j + 1, target.begin());
            predictions.push_back(!valid ? 99 : pos == target.size() ? 0 : target[pos]);
        }
        return true;
    };
    CHECK(run(target.empty() ? 0 : target[0], 0, prompt, limit, k, draft, verify, output, stats));
    CHECK(output == Tokens(target.begin(), target.begin() + std::min(limit, target.size())));
    CHECK(stats.eos == (limit > target.size()));
    CHECK(stats.accepted + stats.corrections <= stats.proposed);
    CHECK(stats.passes <= limit);
    return stats;
}

static void check_external_spaces() {
    using namespace core_spec_external;
    // The standalone space before "ändert" in de_de/test 1990 collided
    // with decoder start. Only an explicit byte-space can replace it.
    std::vector<std::string> vocab = {"<pad>", "das", "\xE2\x96\x81", "ändert", "<0x20>"};
    std::vector<int64_t> types = {3, 1, 1, 1, 6};
    std::unordered_map<std::string, int32_t> bpe = {{"<0x20>", 4}};
    auto encode = [&](const std::string&) {
        Tokens ids = {1, 2, 3};
        escape_start_space(ids, 2, vocab, types, bpe);
        return ids;
    };
    auto allowed = [](int32_t id) { return id == 1 || id == 3 || id == 4; };
    auto decode = [](const Tokens& ids) { return ids == Tokens{1, 4, 3} ? "das ändert" : ""; };
    Tokens out;
    CHECK(retokenize(" das ändert ", 3, encode, allowed, decode, out));
    CHECK((out == Tokens{1, 4, 3}));
    CHECK(!retokenize("dasändert", 3, encode, allowed, decode, out) && out.empty());
    CHECK(!retokenize("das ändert", 2, encode, allowed, decode, out) && out.empty());
    CHECK(!retokenize("das ändert", 3, encode, [](int32_t id) { return id != 4; }, decode, out));
    auto rejected = [&]() { return !retokenize("das ändert", 3, encode, allowed, decode, out) && out.empty(); };
    types[2] = 3;
    CHECK(rejected());
    types[2] = 1;
    types[4] = 1;
    CHECK(rejected());
    types[4] = 6;
    bpe["<0x20>"] = 100;
    CHECK(rejected());
    bpe.clear();
    CHECK(rejected());
    types.clear();
    CHECK(rejected());
}

int main() {
    check_external_spaces();
    const Tokens ref = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(check(ref, ref, 4, 12).passes == 3);
    const auto early_eos = check({1, 2}, ref, 8, 12); // EOS before the draft ends
    CHECK(early_eos.passes == 1 && early_eos.corrections == 1 && early_eos.accepted == 1);
    const auto proposed_eos = check({1, 2}, {1, 2, 0, 7}, 8, 12); // EOS is accepted, not emitted
    CHECK(proposed_eos.passes == 1 && proposed_eos.corrections == 0 && proposed_eos.accepted == 2);
    const auto wrong_eos = check({1, 2, 3}, {1, 0, 3}, 8, 12);
    CHECK(wrong_eos.corrections == 1);
    CHECK(check(ref, ref, 1, 12).passes == ref.size());
    CHECK(check(ref, ref, 1, 12).proposed == 0);
    CHECK(!check(ref, ref, 4, ref.size()).eos);
    CHECK(check(ref, {1, 42, 3, 4, 5, 6, 7, 8, 9}, 8, 12).accepted >= 4);
    CHECK(check(ref, {}, 4, 12).passes == ref.size());
    CHECK(check({}, ref, 4, 12).passes == 0);
    CHECK(check(ref, ref, 4, 1).passes == 0);
    for (size_t i = 1; i < ref.size(); ++i) {
        auto wrong = ref;
        wrong[i] = 42;
        CHECK(check(ref, wrong, 9, 12).corrections == 1);
        auto missing = ref;
        missing.erase(missing.begin() + i);
        check(ref, missing, 5, 12);
        auto extra = ref;
        extra.insert(extra.begin() + i, 42);
        check(ref, extra, 5, 12);
    }
    CHECK(align_suffix({2, 3}, {1, 2, 3, 2, 3, 4}, 3) == 3); // two matches: the nearest
    CHECK(align_suffix({2, 3}, {1, 2, 3, 2, 3, 4}, 5) == 5);
    CHECK(align_suffix({1, 2, 3}, {1, 2, 3, 2, 3, 4}, 5) == 3);
    CHECK(align_suffix({2, 3}, {1, 42, 2, 3, 4}, 3) == 4);
    CHECK(align_suffix({1, 9}, {1, 2, 3, 4}, 2) == 2);       // substitution: carry on
    CHECK(align_suffix({1, 3}, {1, 2, 3, 4, 5}, 2) == 3);    // the draft has an extra token
    CHECK(align_suffix({1, 9, 2}, {1, 2, 3, 4, 5}, 3) == 2); // the draft misses one
    CHECK(align_suffix({1, 9}, {1, 2}, 2) == 2);
    CHECK(align_suffix(ref, ref, std::numeric_limits<size_t>::max()) == ref.size());
    Stats stats;
    Tokens out;
    for (bool ok : {false, true}) {
        auto broken = [ok](const Tokens&, size_t, Tokens&) { return ok; };
        CHECK(!run(1, 0, 3, 8, 4, ref, broken, out, stats));
        CHECK(out.empty() && stats.passes == 0 && stats.proposed == 0 && !stats.eos);
        CHECK(!run(1, 0, 3, 8, 0, ref, broken, out, stats));
    }
    for (int mode = 0; mode < 3; ++mode) {
        int calls = 0;
        auto late_failure = [&](const Tokens& ids, size_t past, Tokens& predictions) {
            CHECK(ids.size() == 2);
            if (++calls == 1) {
                CHECK(past == 3);
                predictions = {2, 3};
                return true;
            }
            CHECK(past == 5);
            predictions = mode == 2 ? Tokens{4, 5, 6} : Tokens{4};
            return mode != 0;
        };
        CHECK(!run(1, 0, 3, 8, 2, ref, late_failure, out, stats));
        CHECK(calls == 2);
        CHECK(out.empty() && stats.passes == 0 && stats.proposed == 0 && stats.accepted == 0 &&
              stats.corrections == 0 && !stats.eos);
    }
    auto never_verify = [](const Tokens&, size_t, Tokens&) -> bool {
        CHECK(false);
        return false;
    };
    const size_t max_size = std::numeric_limits<size_t>::max();
    CHECK(!run(1, 0, max_size, 1, 1, ref, never_verify, out, stats));
    CHECK(!run(1, 0, max_size - 1, 2, 1, ref, never_verify, out, stats));
    CHECK(run(1, 0, max_size - 1, 1, 1, ref, never_verify, out, stats));
    CHECK(out == Tokens{1});
    CHECK(!run(1, 0, 3, 1, 1, out, never_verify, out, stats));
    CHECK(out.empty());
    CHECK(run(0, 0, 3, 0, 1, ref, never_verify, out, stats));
    CHECK(out.empty() && !stats.eos);
    CHECK(run(0, 0, 3, 1, 1, ref, never_verify, out, stats));
    CHECK(out.empty() && stats.eos);
    // A perfect draft should achieve the theoretical number of block
    // forwards, including the final EOS verification if not length-capped.
    for (size_t len = 0; len < 25; ++len) {
        Tokens target(len);
        for (size_t i = 0; i < len; ++i)
            target[i] = static_cast<int32_t>(i + 1);
        for (size_t k = 1; k <= 32; ++k) {
            for (size_t limit = 0; limit <= len + 1; ++limit) {
                const size_t predicted_after_prefill = limit ? std::min(len, limit - 1) : 0;
                CHECK(check(target, target, k, limit).passes == (predicted_after_prefill + k - 1) / k);
            }
        }
    }
    std::mt19937 rng(12345);
    for (int i = 0; i < 10000; ++i) {
        Tokens target(rng() % 40), draft(rng() % 50);
        for (auto& t : target)
            t = 1 + rng() % 4;
        for (auto& t : draft)
            t = rng() % 5; // a draft may erroneously propose EOS
        const size_t k = 1 + rng() % 32;
        check(target, draft, k, rng() % 52);
    }
}
