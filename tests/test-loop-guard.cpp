// test-loop-guard.cpp — Catch2 unit tests for core_loop_guard::Guard, which
// stops a decoder's repetition loop while it is decoded.
//
// No model load: token streams are fed to the guard the way a decode loop does,
// one picked token at a time, and the bans it asks for are recorded.

#include <catch2/catch_test_macros.hpp>

#include "core/loop_guard.h"

#include <cstdint>
#include <vector>

using core_loop_guard::Guard;

static constexpr int32_t kEos = 2;

// `n` tokens of an ever-changing stream starting at `from`: no cycle at all.
static std::vector<int32_t> clean(int n, int32_t from = 1000) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; i++)
        v.push_back(from + (i * 7919) % 5003);
    return v;
}

// `cycle` repeated `times` times.
static std::vector<int32_t> loop(const std::vector<int32_t>& cycle, int times) {
    std::vector<int32_t> v;
    for (int i = 0; i < times; i++)
        v.insert(v.end(), cycle.begin(), cycle.end());
    return v;
}

// Feeds `seq` until the guard asks for a ban; returns the number of bans (0 or 1).
static int feed_until_ban(Guard& g, const std::vector<int32_t>& seq) {
    for (int32_t t : seq) {
        REQUIRE(g.accept(t, kEos));
        if (g.ban >= 0)
            return 1;
    }
    return 0;
}

TEST_CASE("loop guard: clean text and short real repetitions are left alone", "[loop-guard]") {
    // "ja, ja, ja, ja" and a repeated half-sentence, well under a 192-token
    // window, between clean stretches long enough to make the tail trim itself.
    std::vector<int32_t> seq = clean(3000);
    for (const auto& part :
         {loop({11, 12}, 8), clean(300, 2000), loop({21, 22, 23, 24, 25, 26, 27, 28, 29, 30}, 5), clean(300, 3000)})
        seq.insert(seq.end(), part.begin(), part.end());
    Guard g;
    REQUIRE(feed_until_ban(g, seq) == 0);
    REQUIRE(g.kicks == 0);
    REQUIRE(g.accept(kEos, kEos)); // end of text without a ban is a clean end
}

TEST_CASE("loop guard: a loop gets the token that continues it banned", "[loop-guard]") {
    // A 3-token word repeated: once 192 tokens are periodic the guard bans the
    // token one cycle back, which is the one the loop would decode next.
    Guard g;
    feed_until_ban(g, clean(100));
    const std::vector<int32_t> cycle = {5, 6, 7};
    int i = 0;
    while (g.ban < 0 && i < 300)
        REQUIRE(g.accept(cycle[(size_t)i++ % 3], kEos));
    REQUIRE(g.ban == cycle[(size_t)i % 3]);
    REQUIRE(g.kicks == 1);
    // The decoder obeys and writes something else: the ban is lifted.
    REQUIRE(g.accept(9999, kEos));
    REQUIRE(g.ban == -1);
}

TEST_CASE("loop guard: end of text under a ban stops the decode", "[loop-guard]") {
    Guard g;
    REQUIRE(feed_until_ban(g, loop({5, 6, 7}, 80)) == 1);
    REQUIRE_FALSE(g.accept(kEos, kEos));
}

TEST_CASE("loop guard: a loop that keeps coming back makes it give up", "[loop-guard]") {
    // Each time the decoder obeys the ban with one token off the cycle and
    // then falls back into it. The fourth ban would be one too many.
    Guard g;
    for (int episode = 0; episode < Guard::kMaxKicks; episode++) {
        REQUIRE(feed_until_ban(g, loop({5, 6, 7}, 80)) == 1);
        REQUIRE(g.accept(9000 + episode, kEos));
    }
    bool stopped = false;
    for (int32_t t : loop({5, 6, 7}, 80))
        if (!g.accept(t, kEos)) {
            stopped = true;
            break;
        }
    REQUIRE(stopped);
    REQUIRE(g.kicks == Guard::kMaxKicks + 1);
}

// Feeds `cycle` repeatedly; returns how many tokens went in before the first ban
// (0 if none came within `limit` tokens).
static int tokens_until_ban(Guard& g, const std::vector<int32_t>& cycle, int limit) {
    for (int i = 0; i < limit; i++) {
        REQUIRE(g.accept(cycle[(size_t)i % cycle.size()], kEos));
        if (g.ban >= 0)
            return i + 1;
    }
    return 0;
}

static std::vector<int32_t> cycle_of(int period, int32_t from = 100) {
    std::vector<int32_t> c;
    for (int i = 0; i < period; i++)
        c.push_back(from + i);
    return c;
}

TEST_CASE("loop guard: the window must be full and fully periodic", "[loop-guard]") {
    // One token repeated: no ban at 191 tokens, a ban at exactly the 192nd.
    Guard g;
    REQUIRE(tokens_until_ban(g, {42}, 1000) == Guard::kWindow);
    REQUIRE(g.ban == 42);

    // A cycle that starts after clean text is caught only once its own
    // repeats fill the whole window, not as soon as they start.
    Guard h;
    REQUIRE(feed_until_ban(h, clean(500)) == 0);
    REQUIRE(tokens_until_ban(h, {5, 6, 7}, 1000) == Guard::kWindow);
}

TEST_CASE("loop guard: cycles up to kMaxPeriod tokens are caught, longer ones are not", "[loop-guard]") {
    for (int period : {1, 2, 7, Guard::kMaxPeriod}) {
        INFO("period " << period);
        Guard g;
        const auto c = cycle_of(period);
        const int n = tokens_until_ban(g, c, 2000);
        REQUIRE(n == Guard::kWindow);
        // The banned token is the one the cycle would continue with.
        REQUIRE(g.ban == c[(size_t)n % c.size()]);
    }
    Guard g;
    REQUIRE(tokens_until_ban(g, cycle_of(Guard::kMaxPeriod + 1), 2000) == 0);
    REQUIRE(g.kicks == 0);
}

TEST_CASE("loop guard: one differing token inside the window keeps it quiet", "[loop-guard]") {
    // 64 repeats of a 3-token word with one token changed in the middle: a
    // near-loop that real speech can produce must not be cut.
    std::vector<int32_t> seq = loop({5, 6, 7}, 64);
    seq[100] = 8;
    Guard g;
    REQUIRE(feed_until_ban(g, seq) == 0);
}

TEST_CASE("loop guard: a loop after a long clean stretch is still found", "[loop-guard]") {
    // The tail is trimmed in batches; detection must not depend on where a
    // trim happened.
    for (int lead : {Guard::kWindow - 1, Guard::kWindow, 2 * Guard::kWindow - 1, 2 * Guard::kWindow, 5000}) {
        INFO("lead " << lead);
        Guard g;
        REQUIRE(feed_until_ban(g, clean(lead)) == 0);
        REQUIRE(tokens_until_ban(g, {5, 6, 7}, 1000) == Guard::kWindow);
    }
}
