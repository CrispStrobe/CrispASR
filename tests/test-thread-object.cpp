// core_tls::object: one object per thread, destroyed intact when the thread ends.
#include <catch2/catch_test_macros.hpp>

#include "core/thread_object.h"

#include <atomic>
#include <thread>
#include <vector>

namespace {

std::atomic<int> intact{0}, damaged{0};

struct probe {
    std::vector<int> v;
    ~probe() {
        if (v.empty())
            return; // the empty objects made on the way
        bool ok = v.size() == 1000;
        for (size_t i = 0; ok && i < v.size(); ++i)
            ok = v[i] == (int)i;
        ++(ok ? intact : damaged);
    }
};

probe& scratch() {
    static thread_local core_tls::object<probe> tls;
    return *tls;
}

int seeded(int seed) {
    static thread_local core_tls::object<std::vector<int>> tls;
    return tls.get([&] { return std::vector<int>{seed}; })[0];
}

} // namespace

TEST_CASE("thread_object: every thread has its own, destroyed intact", "[unit][thread-object]") {
    intact = damaged = 0;
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([] {
            for (int i = 0; i < 1000; ++i)
                scratch().v.push_back(i); // the same object on every call
        });
    }
    for (auto& t : threads)
        t.join();
    REQUIRE(damaged == 0);
    REQUIRE(intact == 8);
}

TEST_CASE("thread_object: get() creates once per thread", "[unit][thread-object]") {
    REQUIRE(seeded(1) == 1);
    REQUIRE(seeded(2) == 1);
    int other = 0;
    std::thread([&] { other = seeded(3) * 10 + seeded(4); }).join();
    REQUIRE(other == 33);
}
