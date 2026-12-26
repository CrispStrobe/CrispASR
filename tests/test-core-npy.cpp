// core/npy.h: integer arrays in .npy files, in either memory order
#include <catch2/catch_test_macros.hpp>

#include "core/npy.h"

#include <cstring>
#include <string>
#include <vector>

namespace {
template <class T>
std::vector<uint8_t> npy(const std::string& descr, const std::string& order, const std::string& shape,
                         const std::vector<T>& values) {
    std::string h = "{'descr': '" + descr + "', 'fortran_order': " + order + ", 'shape': (" + shape + "), }";
    h.resize(118, ' ');
    std::vector<uint8_t> f = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 118, 0};
    f.insert(f.end(), h.begin(), h.end());
    const auto* p = reinterpret_cast<const uint8_t*>(values.data());
    f.insert(f.end(), p, p + values.size() * sizeof(T));
    return f;
}

template <class T>
std::vector<int32_t> read(const std::string& descr, const std::string& order, const std::string& shape,
                          const std::vector<T>& values, std::vector<int>& dims) {
    const auto f = npy(descr, order, shape, values);
    return core_npy::to_int32(f.data(), f.size(), dims);
}
} // namespace

TEST_CASE("npy: C and Fortran order give the same array", "[unit][npy]") {
    std::vector<int> dims;
    const std::vector<int32_t> want = {1, 2, 3, 4, 5, 6};
    REQUIRE(read<int64_t>("<i8", "False", "2, 3", {1, 2, 3, 4, 5, 6}, dims) == want);
    REQUIRE(read<int64_t>("<i8", "True", "2, 3", {1, 4, 2, 5, 3, 6}, dims) == want);
    REQUIRE(dims == std::vector<int>{2, 3});
    // three axes: element (a, b, c) = 100a + 10b + c
    std::vector<int32_t> fortran, c_order;
    for (int c = 0; c < 2; c++)
        for (int b = 0; b < 3; b++)
            for (int a = 0; a < 4; a++)
                fortran.push_back(100 * a + 10 * b + c);
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 3; b++)
            for (int c = 0; c < 2; c++)
                c_order.push_back(100 * a + 10 * b + c);
    REQUIRE(read<int32_t>("<i4", "True", "4, 3, 2", fortran, dims) == c_order);
}

TEST_CASE("npy: integer types, and files that are refused", "[unit][npy]") {
    std::vector<int> dims;
    REQUIRE(read<int16_t>("<i2", "True", "3,", {-1, 0, 300}, dims) == std::vector<int32_t>{-1, 0, 300});
    REQUIRE(read<uint16_t>("<u2", "False", "2,", {65535, 1}, dims) == std::vector<int32_t>{65535, 1});
    REQUIRE(read<int8_t>("|i1", "False", "2,", {-5, 5}, dims) == std::vector<int32_t>{-5, 5});
    REQUIRE(read<float>("<f4", "False", "2,", {1.0f, 2.0f}, dims).empty());
    REQUIRE(read<int32_t>(">i4", "False", "2,", {1, 2}, dims).empty());
    REQUIRE(read<int32_t>("<i4", "False", "3,", {1, 2}, dims).empty()); // too short
    REQUIRE(read<int32_t>("<i4", "False", "2147483647, 2147483647, 2147483647", {1, 2}, dims).empty());
}
