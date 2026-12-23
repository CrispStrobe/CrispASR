#include "../src/core/spec_decode.h"

#include <cstdio>
#include <cstdlib>
#include <random>

using namespace core_spec_decode;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); std::abort(); } } while (0)

// A wrong cached prefix poisons every subsequent prediction. Write even
// rejected inputs, as the real multi-position decoder does.
static Stats check(const Tokens& target, const Tokens& draft, size_t k, size_t limit) {
    constexpr size_t prompt = 3;
    Tokens kv(prompt + limit, -1), output;
    Stats stats;
    auto verify = [&](const Tokens& ids, size_t past, Tokens& predictions) {
        CHECK(past >= prompt && past + ids.size() <= kv.size());
        CHECK(!ids.empty() && ids.size() <= k);
        for (size_t j = 0; j < ids.size(); ++j) {
            kv[past + j] = ids[j];
            const size_t pos = past + j + 1 - prompt;
            const bool valid = pos <= target.size() && std::equal(kv.begin() + prompt, kv.begin() + past + j + 1,
                                                                  target.begin());
            predictions.push_back(!valid ? 99 : pos == target.size() ? 0 : target[pos]);
        }
        return true;
    };
    CHECK(run(target.empty() ? 0 : target[0], 0, prompt, limit, k, draft, verify, output, stats));
    CHECK(output == Tokens(target.begin(), target.begin() + std::min(limit, target.size())));
    CHECK(stats.eos == (limit > target.size()));
    CHECK(stats.accepted <= stats.proposed);
    CHECK(stats.passes <= limit);
    return stats;
}

int main() {
    const Tokens ref = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(check(ref, ref, 4, 12).passes == 3);
    CHECK(check({1, 2}, ref, 8, 12).passes == 1); // EOS before the draft ends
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
    CHECK(align_suffix({2, 3}, {1, 2, 3, 2, 3, 4}, 3) == 6);
    CHECK(align_suffix({1, 2, 3}, {1, 2, 3, 2, 3, 4}, 5) == 3);
    CHECK(align_suffix({2, 3}, {1, 42, 2, 3, 4}, 3) == 4);
    Stats stats;
    Tokens out;
    for (bool ok : {false, true}) {
        auto broken = [ok](const Tokens&, size_t, Tokens&) { return ok; };
        CHECK(!run(1, 0, 3, 8, 4, ref, broken, out, stats));
        CHECK(!run(1, 0, 3, 8, 0, ref, broken, out, stats));
    }
    std::mt19937 rng(12345);
    for (int i = 0; i < 10000; ++i) {
        Tokens target(rng() % 40), draft(rng() % 50);
        for (auto& t : target)
            t = 1 + rng() % 4;
        for (auto& t : draft)
            t = 1 + rng() % 4;
        const size_t k = 1 + rng() % 32;
        check(target, draft, k, rng() % 52);
    }
}
