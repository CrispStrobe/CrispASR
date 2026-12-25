// Model-free loader tests, an optional synthetic export fixture and a
// separate --parity mode driven by tools/check_cohere_spec_head.py.
#include "../src/core/cohere_spec_head.h"
#include "../src/core/ggml_cpu_backend.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using core_cohere_spec_head::Model;
const std::string teacher(64, '1'), tokenizer(64, '2'), provenance(64, '3');
constexpr char prefix[] = "cohere-spec-draft.";

#define CHECK(condition)                                                                                               \
    do {                                                                                                               \
        if (!(condition)) {                                                                                            \
            std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #condition);                                \
            return false;                                                                                              \
        }                                                                                                              \
    } while (false)

struct TempDir {
    fs::path path;
    TempDir() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            path = fs::temp_directory_path() / ("cohere-head-" + std::to_string(now) + "-" + std::to_string(i));
            if (fs::create_directory(path)) {
                return;
            }
        }
        throw std::runtime_error("could not create fixture directory");
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

enum class Defect { none, license, dimensions, blank, digest, shape, nonfinite, overflowing };

constexpr std::array<float, 8> projection{1, 0, 0, 0, 0, 1, 0, 0};
constexpr std::array<float, 4> projection_bias{0, 1, 0, 1};
constexpr std::array<float, 2> norm{1.f, .8f};
constexpr std::array<float, 6> dw{.1f, .2f, -.05f, -.13f, .12f, .08f};
constexpr std::array<float, 2> dw_bias{.1f, -.03f};
constexpr std::array<float, 4> pw{.2f, .5f, -.4f, .3f};
constexpr std::array<float, 2> pw_bias{.05f, -.02f};
constexpr std::array<float, 6> output{1, 0, -1, 0, 0, 0};
constexpr std::array<float, 3> output_bias{0, 0, .5f};

bool make_head(const fs::path& path, Defect defect, const char* language = "en") {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({32 * ggml_tensor_overhead() + 4096, nullptr, false}), ggml_free);
    CHECK(g && ctx);
    auto* f = g.get();
    auto u32 = [&](const char* name, uint32_t v) { gguf_set_val_u32(f, (std::string(prefix) + name).c_str(), v); };
    auto str = [&](const char* name, const std::string& v) {
        gguf_set_val_str(f, (std::string(prefix) + name).c_str(), v.c_str());
    };
    gguf_set_val_str(f, "general.architecture", "cohere-spec-draft");
    gguf_set_val_str(f, "general.license", defect == Defect::license ? "CC-BY-NC-4.0" : "MIT");
    u32("version", 1);
    u32("input_dim", defect == Defect::dimensions ? 100000 : 2);
    u32("hidden_dim", 2);
    u32("layers", 1);
    u32("kernel_size", 3);
    u32("upsample", 2);
    u32("vocab_size", 2);
    u32("blank_id", defect == Defect::blank ? 0 : 2);
    gguf_set_val_f32(f, (std::string(prefix) + "rms_eps").c_str(), 1e-5f);
    str("teacher_sha256", teacher);
    str("tokenizer_sha256", tokenizer);
    str("provenance_sha256", defect == Defect::digest ? std::string(64, 'Z') : provenance);
    str("tap", "final_norm");
    str("language", language);
    str("mode", "verbatim");
    u32("synthetic_only", 1);
    auto tensor = [&](const char* name, int64_t n0, int64_t n1, const auto& weights) {
        auto* t = n1 == 1 ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n0)
                          : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        std::copy(weights.begin(), weights.end(), static_cast<float*>(t->data));
        gguf_add_tensor(f, t);
    };
    auto p = projection;
    if (defect == Defect::nonfinite) {
        p[0] = std::numeric_limits<float>::quiet_NaN();
    }
    if (defect == Defect::overflowing) {
        p[0] = std::numeric_limits<float>::max();
    }
    tensor("input.weight", 2, 4, p);
    tensor("input.bias", 4, 1, projection_bias);
    tensor("blk.0.norm.weight", 2, 1, norm);
    tensor("blk.0.dw.weight", 3, 2, dw);
    tensor("blk.0.dw.bias", 2, 1, dw_bias);
    tensor("blk.0.pw.weight", 2, 2, pw);
    tensor("blk.0.pw.bias", 2, 1, pw_bias);
    if (defect == Defect::shape) {
        tensor("output.weight", 3, 3, std::array<float, 9>{});
    } else {
        tensor("output.weight", 2, 3, output);
    }
    tensor("output.bias", 3, 1, output_bias);
    CHECK(gguf_write_to_file(f, path.string().c_str(), false));
    return true;
}

bool near(float a, float b) {
    return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= 5e-5f * (1.f + std::abs(b));
}

// Independently implement one layer with scalar loops. In particular check
// phase interleave, per-channel symmetric zero padding, RMS, biases and SiLU.
std::vector<float> reference(const std::array<float, 8>& features) {
    constexpr int time = 8, h = 2, classes = 3;
    float x[time][h] = {};
    float z[time][h] = {};
    for (int t = 0; t < time; ++t) {
        x[t][0] = features[t];
        x[t][1] = 1.f;
        const float r = std::sqrt((x[t][0] * x[t][0] + x[t][1] * x[t][1]) / 2.f + 1e-5f);
        for (int j = 0; j < h; ++j) {
            z[t][j] = x[t][j] * norm[j] / r;
        }
    }
    std::vector<float> logits;
    for (int t = 0; t < time; ++t) {
        float a[h] = {};
        for (int j = 0; j < h; ++j) {
            float y = dw_bias[j];
            for (int k = 0; k < 3; ++k) {
                const int src = t + k - 1;
                if (src >= 0 && src < time) {
                    y += dw[j * 3 + k] * z[src][j];
                }
            }
            a[j] = y / (1.f + std::exp(-y));
        }
        for (int j = 0; j < h; ++j) {
            x[t][j] += pw_bias[j] + pw[j * h] * a[0] + pw[j * h + 1] * a[1];
        }
        for (int j = 0; j < classes; ++j) {
            logits.push_back(output_bias[j] + output[j * h] * x[t][0] + output[j * h + 1] * x[t][1]);
        }
    }
    return logits;
}

bool compare(const std::vector<float>& logits, const std::vector<float>& expected) {
    CHECK(logits.size() == expected.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!near(logits[i], expected[i])) {
            std::fprintf(stderr, "logits[%zu] = %.9g, expected %.9g\n", i, logits[i], expected[i]);
            return false;
        }
    }
    return true;
}

bool self_test(ggml_backend_t cpu) {
    TempDir tmp;
    const auto path = tmp.path / "head.gguf";
    const auto file = path.string();
    Model model;
    std::string error;
    std::vector<int32_t> ids{7};
    std::vector<float> logits{7};
    const std::array<float, 8> features{3, 2, 0, 2, -3, -2, 0, -5};
    CHECK(!model.ready());
    CHECK(!model.infer(features.data(), 4, ids, error, &logits));
    CHECK(!error.empty() && ids.empty() && logits.empty());
    CHECK(make_head(path, Defect::none));
    CHECK(model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error) ||
          (std::fprintf(stderr, "load: %s\n", error.c_str()), false));
    CHECK(model.ready() && error.empty());
    CHECK(model.supports("en") && !model.supports("de"));
    CHECK(make_head(path, Defect::none, "de"));
    CHECK(model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
    CHECK(model.supports("de") && !model.supports("en"));
    CHECK(make_head(path, Defect::none, "fr"));
    CHECK(!model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
    CHECK(!model.ready() && !model.supports("fr") && !model.supports("de"));
    CHECK(make_head(path, Defect::none));
    CHECK(model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
    CHECK(model.infer(features.data(), 4, ids, error, &logits) ||
          (std::fprintf(stderr, "infer: %s\n", error.c_str()), false));
    CHECK(error.empty());
    CHECK(compare(logits, reference(features)));
    const std::vector<int32_t> expected_ids{0, 0, 1, 1};
    CHECK(ids == expected_ids);
    ids.clear();
    CHECK(model.infer(features.data(), 4, ids, error));
    CHECK(ids == expected_ids);
    CHECK(model.infer(nullptr, 0, ids, error, &logits) && ids.empty() && logits.empty());
    for (const int frames : {-1, 1, 1025}) {
        ids.push_back(7);
        logits.push_back(7);
        CHECK(!model.infer(nullptr, frames, ids, error, &logits));
        CHECK(!error.empty() && ids.empty() && logits.empty());
    }
    auto invalid_features = features;
    invalid_features[1] = std::numeric_limits<float>::infinity();
    CHECK(!model.infer(invalid_features.data(), 4, ids, error));
    invalid_features[1] = std::numeric_limits<float>::max();
    CHECK(!model.infer(invalid_features.data(), 4, ids, error));
    CHECK(!model.load(file.c_str(), cpu, 2, 2, tokenizer, tokenizer, error));
    CHECK(!model.ready() && !error.empty());
    CHECK(!model.load(file.c_str(), cpu, 2, 2, teacher, teacher, error));
    CHECK(!model.load(file.c_str(), cpu, 3, 2, teacher, tokenizer, error));
    CHECK(!model.load(file.c_str(), cpu, 2, 3, teacher, tokenizer, error));
    CHECK(!model.load(file.c_str(), nullptr, 2, 2, teacher, tokenizer, error));
    for (auto defect : {Defect::license, Defect::dimensions, Defect::blank, Defect::digest, Defect::shape,
                        Defect::nonfinite, Defect::overflowing}) {
        CHECK(make_head(path, defect));
        CHECK(!model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
        CHECK(!error.empty() && !model.ready());
    }
    CHECK(make_head(path, Defect::none));
    fs::resize_file(path, fs::file_size(path) / 2);
    CHECK(!model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
    CHECK(!model.ready() && !error.empty());
    CHECK(make_head(path, Defect::none));
    // Keep an otherwise valid file but overwrite the GGUF tensor count.
    // The loader must reject it before the general parser allocates metadata.
    {
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        const std::array<unsigned char, 8> excessive{255, 255, 255, 255, 255, 255, 255, 255};
        f.seekp(8);
        f.write(reinterpret_cast<const char*>(excessive.data()), excessive.size());
        CHECK(f.good());
    }
    CHECK(!model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
    CHECK(!model.ready());
    CHECK(make_head(path, Defect::none));
    CHECK(model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
    model.reset();
    CHECK(!model.ready());
    return true;
}

bool read_f32(const fs::path& path, std::vector<float>& data, size_t count) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    data.resize(count);
    f.read(reinterpret_cast<char*>(data.data()), std::streamsize(count * sizeof(float)));
    CHECK(f.good() && f.peek() == std::char_traits<char>::eof());
    return true;
}

bool exported_test(ggml_backend_t cpu, const fs::path& fixture) {
    Model model;
    std::string error;
    std::vector<float> features, reference_logits, logits;
    std::vector<int32_t> reference_ids, ids;
    CHECK(read_f32(fixture / "features.f32", features, 5 * 4));
    CHECK(read_f32(fixture / "logits.f32", reference_logits, 10 * 6));
    std::ifstream f(fixture / "ids.txt");
    CHECK(f.good());
    int32_t id = 0;
    while (f >> id) {
        reference_ids.push_back(id);
    }
    CHECK(f.eof() && !reference_ids.empty());
    CHECK(model.load((fixture / "head.gguf").string().c_str(), cpu, 4, 5, teacher, tokenizer, error) ||
          (std::fprintf(stderr, "exported load: %s\n", error.c_str()), false));
    CHECK(model.infer(features.data(), 5, ids, error, &logits) ||
          (std::fprintf(stderr, "exported infer: %s\n", error.c_str()), false));
    CHECK(compare(logits, reference_logits));
    CHECK(ids == reference_ids);
    return true;
}

bool bounded(const char* s, int maximum, int& value) {
    const char* end = s + std::strlen(s);
    auto result = std::from_chars(s, end, value);
    return result.ec == std::errc{} && result.ptr == end && value >= 1 && value <= maximum;
}

// Check every exported logit at the same tolerance as exported_test. GGML
// and NumPy can use different F32 reduction orders. CTC IDs stay exact.
bool check_parity(ggml_backend_t cpu, char** args) {
    const fs::path fixture(args[0]), head(args[1]);
    const std::string language(args[4]);
    int input = 0, vocab = 0, frames = 0;
    CHECK(bounded(args[5], 4096, input) && bounded(args[6], 65536, vocab) && bounded(args[7], 1024, frames));
    const size_t count = size_t(2 * frames) * (vocab + 1);
    CHECK(count <= 32 * 1024 * 1024);
    CHECK(language == "en" || language == "de");
    const auto id_file = fixture / "ids.i32";
    CHECK(fs::is_regular_file(head) && fs::is_regular_file(id_file) && fs::is_regular_file(fixture / "features.f32") &&
          fs::is_regular_file(fixture / "logits.f32"));
    const auto n_bytes = fs::file_size(id_file);
    CHECK(n_bytes % sizeof(int32_t) == 0 && n_bytes <= size_t(2 * frames) * sizeof(int32_t));
    std::vector<int32_t> expected_ids(n_bytes / sizeof(int32_t));
    std::ifstream stream(id_file, std::ios::binary);
    if (n_bytes) {
        stream.read(reinterpret_cast<char*>(expected_ids.data()), std::streamsize(n_bytes));
    }
    CHECK(stream.good() && stream.peek() == std::char_traits<char>::eof());
    CHECK(std::all_of(expected_ids.begin(), expected_ids.end(), [vocab](int32_t id) { return id >= 0 && id < vocab; }));
    std::vector<float> features, expected, actual;
    CHECK(read_f32(fixture / "features.f32", features, size_t(input) * frames));
    CHECK(read_f32(fixture / "logits.f32", expected, count));
    std::string error;
    Model model;
    CHECK(model.load(head.string().c_str(), cpu, input, vocab, args[2], args[3], error));
    CHECK(model.supports(language));
    std::vector<int32_t> ids;
    CHECK(model.infer(features.data(), frames, ids, error, &actual) && actual.size() == count);
    double peak = 0, relative = 0, scaled = 0;
    size_t errors = 0;
    for (size_t i = 0; i < count; ++i) {
        CHECK(std::isfinite(expected[i]) && std::isfinite(actual[i]));
        const double diff = std::abs(double(actual[i]) - expected[i]);
        const double ref = std::abs(double(expected[i]));
        peak = std::max(peak, diff);
        if (ref > 0) {
            relative = std::max(relative, diff / ref);
        }
        scaled = std::max(scaled, diff / (1.0 + ref));
        errors += !near(actual[i], expected[i]);
    }
    std::printf("{\"logits\":%zu,\"max_abs\":%.17g,\"max_relative_nonzero\":%.17g,"
                "\"max_scaled\":%.17g,\"outside_tolerance\":%zu,\"native_ids\":%zu,\"ids_exact\":%s}\n",
                count, peak, relative, scaled, errors, ids.size(), ids == expected_ids ? "true" : "false");
    return errors == 0 && ids == expected_ids;
}

// A head wide enough for the packed Q8_0 output layer, which is used when the
// caller does not ask for logits. Every class has its own sign pattern and each
// frame shows one of them, so both layers must read the same tokens.
bool wide_test(ggml_backend_t cpu) {
    constexpr int dim = 32, vocab = 40, classes = vocab + 1;
    std::vector<float> codes(size_t(classes) * dim), bias(classes, 0.f);
    uint32_t state = 1;
    for (float& v : codes) {
        state = state * 1664525u + 1013904223u;
        v = state >> 31 ? 1.f : -1.f;
    }
    for (int c : {3, 17, 18}) { // rows the loader drops, as in heads trained on fewer tokens
        std::fill_n(codes.begin() + c * dim, dim, 0.f);
        bias[c] = -1024.f;
    }
    std::vector<float> identity(size_t(2 * dim) * dim);
    for (int i = 0; i < 2 * dim; ++i)
        identity[size_t(i) * dim + i % dim] = 1.f;

    TempDir dir;
    const auto path = (dir.path / "wide.gguf").string();
    {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({1 << 20, nullptr, false}), ggml_free);
        CHECK(g && ctx);
        auto name = [](const char* key) { return std::string(prefix) + key; };
        gguf_set_val_str(g.get(), "general.architecture", "cohere-spec-draft");
        gguf_set_val_str(g.get(), "general.license", "MIT");
        for (const auto& [key, value] : std::vector<std::pair<const char*, uint32_t>>{{"version", 1},
                                                                                      {"input_dim", dim},
                                                                                      {"hidden_dim", dim},
                                                                                      {"layers", 1},
                                                                                      {"kernel_size", 3},
                                                                                      {"upsample", 2},
                                                                                      {"vocab_size", vocab},
                                                                                      {"blank_id", vocab}})
            gguf_set_val_u32(g.get(), name(key).c_str(), value);
        gguf_set_val_f32(g.get(), name("rms_eps").c_str(), 1e-5f);
        for (const auto& [key, value] :
             std::vector<std::pair<const char*, std::string>>{{"teacher_sha256", teacher},
                                                              {"tokenizer_sha256", tokenizer},
                                                              {"provenance_sha256", provenance},
                                                              {"tap", "final_norm"},
                                                              {"language", "en"},
                                                              {"mode", "verbatim"}})
            gguf_set_val_str(g.get(), name(key).c_str(), value.c_str());
        auto tensor = [&](const char* key, int64_t n0, int64_t n1, const std::vector<float>& x) {
            auto* t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n0, n1);
            ggml_set_name(t, key);
            std::fill_n(static_cast<float*>(t->data), ggml_nelements(t), 0.f); // missing values are zero
            std::copy(x.begin(), x.end(), static_cast<float*>(t->data));
            gguf_add_tensor(g.get(), t);
        };
        const std::vector<float> zeros(size_t(dim) * dim);
        tensor("input.weight", dim, 2 * dim, identity);
        tensor("input.bias", 2 * dim, 1, {});
        tensor("blk.0.norm.weight", dim, 1, std::vector<float>(dim, 1.f));
        tensor("blk.0.dw.weight", 3, dim, std::vector<float>(3 * dim, .1f));
        tensor("blk.0.dw.bias", dim, 1, {});
        tensor("blk.0.pw.weight", dim, dim, zeros); // the block adds nothing
        tensor("blk.0.pw.bias", dim, 1, {});
        tensor("output.weight", dim, classes, codes);
        tensor("output.bias", classes, 1, bias);
        CHECK(gguf_write_to_file(g.get(), path.c_str(), false));
    }
    const std::vector<int32_t> spoken{5, 5, vocab, 5, 39, 0, 16, 19, vocab, vocab, 2, 4};
    const std::vector<int32_t> expected{5, 5, 39, 0, 16, 19, 2, 4};
    std::vector<float> features;
    for (int32_t c : spoken)
        features.insert(features.end(), codes.begin() + c * dim, codes.begin() + (c + 1) * dim);

    Model model;
    std::string error;
    CHECK(model.load(path.c_str(), cpu, dim, vocab, teacher, tokenizer, error));
    for (const int threads : {1, 3}) {
        core_cpu_backend::set_n_threads(cpu, threads);
        std::vector<int32_t> fast, exact;
        std::vector<float> logits;
        CHECK(model.infer(features.data(), int(spoken.size()), fast, error));
        CHECK(model.infer(features.data(), int(spoken.size()), exact, error, &logits));
        CHECK(fast == expected && exact == expected && logits.size() == 2 * spoken.size() * classes);
        CHECK(logits[3] == -1024.f && near(logits[5], dim));
    }
    core_cpu_backend::set_n_threads(cpu, 1);
    return true;
}
} // namespace

int main(int argc, char** argv) {
    const bool parity = argc > 1 && std::strcmp(argv[1], "--parity") == 0;
    if (parity ? argc != 10 : argc > 2) {
        std::fprintf(stderr, "usage: test-cohere-spec-head [exported-fixture-dir]\n"
                             "       test-cohere-spec-head --parity DIR HEAD TEACHER_SHA TOKENIZER_SHA "
                             "LANG DIM VOCAB FRAMES\n");
        return 2;
    }
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(core_cpu_backend::init(), ggml_backend_free);
    if (!cpu) {
        std::fprintf(stderr, "cannot initialize CPU backend\n");
        return 1;
    }
    core_cpu_backend::set_n_threads(cpu.get(), 1);
    if (parity) {
        try {
            return check_parity(cpu.get(), argv + 2) ? 0 : 1;
        } catch (const std::exception&) {
            std::fputs("invalid parity inputs\n", stderr);
            return 1;
        }
    }
    const bool ok = self_test(cpu.get()) && wide_test(cpu.get()) && (argc == 1 || exported_test(cpu.get(), argv[1]));
    if (ok) {
        std::puts("Cohere draft head tests passed");
    }
    return ok ? 0 : 1;
}
