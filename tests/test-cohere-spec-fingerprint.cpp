#include "../src/core/cohere_spec_fingerprint.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "check failed at %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

int main() {
    using namespace core_cohere_spec_fingerprint;
    CHECK(vocab({"", "a", std::string("\0b", 2), "\xc3\xa4"}) ==
          "083aeaba8b5823d3f1868d3beca646c10885faf656b8188819cd09477972e7bb");
    CHECK(vocab({"a", "bc"}) == "cc99f350d7a7f4b99a76ffb35397de57126064e025842d669d9ef5cf7e39c869");
    CHECK(vocab({"ab", "c"}) == "b50c3d2739fd1e990d63833bb2f689748c77015dc36f68da6bc25825f6c48522");
    CHECK(vocab({}).empty());
    // Deliberately create a private unique test directory, not a shared filename.
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() / ("cohere-fingerprint-" + std::to_string(nonce));
    CHECK(std::filesystem::create_directory(dir));
    const auto path = dir / "data.bin";
    { std::ofstream out(path, std::ios::binary); out.write("abc", 3); CHECK(out.good()); }
    CHECK(file(path.string().c_str()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(file((dir / "missing").string().c_str()).empty());
    CHECK(file(nullptr).empty());
    std::filesystem::remove_all(dir);
}
