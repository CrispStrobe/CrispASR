// MIT license; see LICENSE. Model-free #818 contracts, independent of reporter text.
#include "core/haas_recovery.h"
#include "parakeet_orchestrate.h"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
int checks = 0;
void check(bool ok) {
    ++checks;
    if (!ok)
        throw std::runtime_error("check " + std::to_string(checks) + " failed");
}
void env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value)
        setenv(key, value, 1);
    else
        unsetenv(key);
#endif
}
parakeet_seg word(std::string text, int64_t lo, int64_t hi, float p = 0.99f) {
    parakeet_seg s;
    s.text = text;
    s.t0 = lo;
    s.t1 = hi;
    s.words.push_back({text, lo, hi, p});
    s.tokens.push_back({text, 1, lo, hi, p});
    return s;
}
} // namespace

int main() {
    using namespace core_gap_fill;
    using namespace core_haas_recovery;
    env("CRISPASR_GAP_FILL", nullptr);
    env("CRISPASR_GAP_FILL_MIN_CONF", nullptr);
    env("CRISPASR_GAP_FILL_MIN_CS", nullptr);
    auto first = word("hello", 10, 20);
    first.words[0].text += ".";
    first.words[0].t1 = first.t1 = 400;
    first.tokens.push_back({".", 2, 390, 400, 1.f});
    check(lexical_coverage(first) == std::vector<interval>{{10, 20}});
    check(units(first)[0].t1 == 20);
    auto zero = word("あ", 22, 22);
    check(lexical_coverage(zero) == std::vector<interval>{{22, 23}});
    auto untimed = first;
    untimed.tokens[0].t0 = -1;
    check(lexical_coverage(untimed) == std::vector<interval>{{10, 400}});
    auto punctuation = word("。", 40, 100);
    check(lexical_coverage(punctuation).empty());
    check(!lexical("…—・　！"));
    check(lexical("々ーé１２"));
    auto bytes = word("。", 100, 400);
    bytes.tokens = {{"\xe3", 1, 100, 100, .99f}, {"\x80", 2, 100, 100, .99f}, {"\x82", 3, 390, 400, .99f}};
    check(lexical_coverage(bytes).empty());
    bytes.text = bytes.words[0].text = "骨";
    bytes.tokens[0].text = "\xe9";
    bytes.tokens[1].text = "\xaa";
    bytes.tokens[2].text = "\xa8";
    check(lexical_mask(bytes.tokens) == std::vector<bool>{true, true, true});
    auto missing = word("hello", 10, 20, -1);
    check(!confident(std::vector<parakeet_seg>{missing}, .85f));
    missing.tokens[0].p = std::numeric_limits<float>::quiet_NaN();
    check(!confident(std::vector<parakeet_seg>{missing}, .85f));
    auto a = word("hello", 100, 120), b = word("hello", 102, 122);
    check(agreement(std::vector<parakeet_seg>{a}, {b}, .85f).size() == 1);
    check(agreement(std::vector<parakeet_seg>{a}, {word("invented", 102, 122)}, .85f).empty());
    check(agreement(std::vector<parakeet_seg>{a}, {word("hello", 140, 160)}, .85f).empty());
    check(agreement(std::vector<parakeet_seg>{word("hi", 100, 120)}, {word("hi", 100, 120)}, .85f).empty());
    check(agreement(std::vector<parakeet_seg>{a}, {word("hello", 100, 120, .2f)}, .85f).empty());
    check(agreement(std::vector<parakeet_seg>{a, word("hello", 130, 150)}, {b, word("hello", 132, 152)}, .85f).size() ==
          2);
    check(agreement(std::vector<parakeet_seg>{a, word("extra", 130, 150)}, {b}, .85f).size() == 1);
    check(agreement(std::vector<parakeet_seg>{word("123456", 100, 150)}, {word("123456", 100, 150)}, .85f).empty());
    std::vector<float> pcm(8 * 16000, .01f);
    int calls = 0;
    auto decode = [&](const float* input, int n, int64_t origin) {
        ++calls;
        check(n == (int)pcm.size() + 3840);
        const int lead = calls % 2 ? 880 : 1040;
        check(input[lead - 1] == 0 && input[lead] == .01f);
        check(origin == (calls % 2 ? -5 : -6));
        return std::vector<parakeet_seg>{word("hello", 100, 120)};
    };
    std::vector<parakeet_seg> segs;
    check(repair(pcm.data(), (int)pcm.size(), 0, segs, decode) == 0 && calls == 0);
    env("CRISPASR_GAP_FILL", "0");
    check(repair(pcm.data(), (int)pcm.size(), 0, segs, decode) == 0 && calls == 0);
    env("CRISPASR_GAP_FILL", "1");
    check(repair(pcm.data(), (int)pcm.size(), 0, segs, decode) == 1 && calls == 2);
    check(segs.size() == 1 && segs[0].text == "hello");
    std::fill(pcm.begin(), pcm.end(), 0);
    segs.clear();
    check(repair(pcm.data(), (int)pcm.size(), 0, segs, decode) == 0 && calls == 2);
    std::fill(pcm.begin(), pcm.end(), .01f);
    segs = {first};
    calls = 0;
    auto tail = [&](const float*, int, int64_t) {
        ++calls;
        return std::vector<parakeet_seg>{word("world", 100, 120), word("hello", 25, 30)};
    };
    check(repair(pcm.data(), (int)pcm.size(), 0, segs, tail) == 1);
    check(segs.size() == 2 && segs[0].words[0].text == "hello." && segs[1].text == "world");
    check(segs[0].tokens.size() == 2 && segs[0].tokens[1].t0 == 20);
    check(segs[0].tokens[0].t0 == 10 && segs[0].tokens[0].t1 == 20);
    check(segs[0].t1 <= segs[1].t0);
    calls = 0;
    pcm.resize(100 * 16000, .01f);
    segs.clear();
    auto empty = [&](const float*, int n, int64_t) {
        ++calls;
        check(n <= (int)(12.64 * 16000));
        return std::vector<parakeet_seg>{};
    };
    check(repair(pcm.data(), (int)pcm.size(), 0, segs, empty) == 0 && calls == 12);
    env("CRISPASR_GAP_FILL", nullptr);
    std::cout << checks << " checks passed\n";
}
