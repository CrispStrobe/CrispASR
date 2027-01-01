#include "core/tinyasr_tdt_search.h"

#include <iostream>
#include <limits>

namespace {
using namespace core_tinyasr;

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

void greedy_floors_blank_and_caps_repeat() {
    std::vector<TdtTransition> steps;
    const auto tokens = tdt_search(
        3, {0, 9, 15}, 1,
        [](size_t frame, const auto& history) {
            if (frame == 0) {
                require(history.size() < 5, "fifth zero-duration emission did not advance");
                return TdtScores{{-10, 4, 4}, {10, 2, 1, 0, -1}};
            }
            require(frame == 1 && history.size() == 5, "blank scoring saw the wrong frame or prefix");
            return TdtScores{{6, -2, -3}, {20, 2, 3, 5, 1}};
        },
        [&](const auto& step) { steps.push_back(step); });
    require(tokens.size() == 5 && steps.size() == 6, "wrong greedy transition count");
    for (const auto& token : tokens)
        require(token.id == 9 && token.frame == 0, "greedy token tie or timestamp is wrong");
    require(steps[4].duration == 0 && steps[4].destination == 1, "zero-duration limit was ignored");
    require(steps[5].token == 0 && steps[5].duration == 3 && steps[5].destination == 4,
            "blank chose zero duration or lost the jump past the end");
}

void beam_merges_histories_without_replacing_times() {
    size_t steps = 0;
    const auto tokens = tdt_search(
        2, {0, 11}, 4,
        [](size_t frame, const auto& history) {
            const std::array<float, 5> duration = {-150, 0, 0, -150, -150};
            if (frame == 0)
                return TdtScores{{0, 0}, duration};
            return TdtScores{history.empty() ? std::vector<float>{-10, 10} : std::vector<float>{10, -20}, duration};
        },
        [&](const auto& step) {
            ++steps;
            require(step.token != 0 || step.duration > 0, "beam admitted a zero-duration blank");
        });
    require(steps == 12 && tokens.size() == 1 && tokens[0].id == 11 && tokens[0].frame == 0,
            "beam lost the first representative after merging paths");
}

void reject_nonfinite_scores() {
    try {
        tdt_search(
            1, {0}, 1,
            [](size_t, const auto&) { return TdtScores{{std::numeric_limits<float>::infinity()}, {0, 0, 0, 0, 0}}; },
            [](const auto&) {});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("search accepted a nonfinite logit");
}
} // namespace

int main() {
    try {
        greedy_floors_blank_and_caps_repeat();
        beam_merges_histories_without_replacing_times();
        reject_nonfinite_scores();
        std::cout << "PASS: 3 TinyASR duration-search controls\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
