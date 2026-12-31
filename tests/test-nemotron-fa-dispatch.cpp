#include "nemotron_fa_dispatch.h"

#include <iostream>

#define CHECK(condition)                                                                                                \
    do {                                                                                                               \
        if (!(condition)) {                                                                                            \
            std::cerr << "dispatch control failed at line " << __LINE__ << ": " #condition << '\n';                     \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (false)

int main() {
    using namespace nemotron_fa;
    std::vector<std::string> units{"unchanged"};
    CHECK(!split_explicit_units(" \r\n\t", units));
    CHECK(units == std::vector<std::string>{"unchanged"});
    CHECK(!split_explicit_units(std::string("a\0b", 3), units));
    CHECK(!split_explicit_units(std::string(1024 * 1024 + 1, 'a'), units));
    CHECK(split_explicit_units("  Hello,\t日本語  です。\r\nnext", units));
    CHECK((units == std::vector<std::string>{"Hello,", "日本語", "です。", "next"}));
    std::string too_many;
    for (int i = 0; i < 3001; ++i)
        too_many += "a ";
    CHECK(!split_explicit_units(too_many, units));
    CHECK(split_explicit_units(too_many.substr(0, 6000), units));
    CHECK(units.size() == 3000);

    using interval = std::pair<int64_t, int64_t>;
    std::vector<interval> rounded{{7, 9}};
    CHECK(round_original_intervals({{0.003, 0.024}, {0.024, 0.075}}, 1201, 123, rounded));
    CHECK((rounded == std::vector<interval>{{123, 125}, {125, 130}}));
    const auto saved = rounded;
    CHECK(!round_original_intervals({{0.001, 0.002}}, 160, 0, rounded));
    CHECK(!round_original_intervals({{0, 0.03}, {0.029, 0.05}}, 1600, 0, rounded));
    CHECK(!round_original_intervals({{0, 0.11}}, 1600, 0, rounded));
    CHECK(!round_original_intervals({{0, 0.01}}, 159, 0, rounded));
    CHECK(!round_original_intervals({{0, 0.01}}, original_max_samples + 1, 0, rounded));
    CHECK(!round_original_intervals({{0, 0.01}}, 160, std::numeric_limits<int64_t>::max(), rounded));
    CHECK(!round_original_intervals({{0, std::numeric_limits<double>::quiet_NaN()}}, 160, 0, rounded));
    CHECK(!round_original_intervals({{-0.001, 0.01}}, 160, 0, rounded));
    CHECK(rounded == saved);
    CHECK(round_original_intervals({{0, 0.01}}, 160, std::numeric_limits<int64_t>::min(), rounded));
    CHECK(rounded[0].first == std::numeric_limits<int64_t>::min());
    CHECK(rounded[0].second == std::numeric_limits<int64_t>::min() + 1);
    std::cout << "Nemotron explicit units and centisecond controls passed\n";
    return 0;
}
