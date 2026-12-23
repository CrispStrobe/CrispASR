// Model-free native GGUF loader and inference regression. Optional argument:
// fixture directory emitted by tools/cohere_spec_draft.py fixture.
#include "../src/core/cohere_spec_head.h"
#include "../src/core/ggml_cpu_backend.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using core_cohere_spec_head::Model;
const std::string teacher(64, '1'), tokenizer(64, '2'), provenance(64, '3');
constexpr char prefix[] = "cohere-spec-draft.";

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #condition); \
        return false; \
    } \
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

bool make_head(const fs::path& path, Defect defect) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({32 * ggml_tensor_overhead() + 4096, nullptr, false}), ggml_free);
    CHECK(g && ctx);
    auto* f = g.get();
    auto u32 = [&](const char* name, uint32_t v) {
        gguf_set_val_u32(f, (std::string(prefix) + name).c_str(), v);
    };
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
    str("language", "en");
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
    CHECK(!model.load(file.c_str(), cpu, 2, 2, tokenizer, tokenizer, error));
    CHECK(!model.ready() && !error.empty());
    CHECK(!model.load(file.c_str(), cpu, 2, 2, teacher, teacher, error));
    CHECK(!model.load(file.c_str(), cpu, 3, 2, teacher, tokenizer, error));
    CHECK(!model.load(file.c_str(), cpu, 2, 3, teacher, tokenizer, error));
    CHECK(!model.load(file.c_str(), nullptr, 2, 2, teacher, tokenizer, error));
    for (auto defect : {Defect::license, Defect::dimensions, Defect::blank,
                        Defect::digest, Defect::shape, Defect::nonfinite}) {
        CHECK(make_head(path, defect));
        CHECK(!model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
        CHECK(!error.empty() && !model.ready());
    }
    CHECK(make_head(path, Defect::overflowing));
    CHECK(model.load(file.c_str(), cpu, 2, 2, teacher, tokenizer, error));
    CHECK(!model.infer(features.data(), 4, ids, error, &logits));
    CHECK(ids.empty() && logits.empty() && !error.empty());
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
} // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::fprintf(stderr, "usage: %s [exported-fixture-dir]\n", argv[0]);
        return 2;
    }
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(core_cpu_backend::init(), ggml_backend_free);
    if (!cpu) {
        std::fprintf(stderr, "cannot initialize CPU backend\n");
        return 1;
    }
    core_cpu_backend::set_n_threads(cpu.get(), 1);
    const bool ok = self_test(cpu.get()) && (argc == 1 || exported_test(cpu.get(), argv[1]));
    if (ok) {
        std::puts("Cohere draft head tests passed");
    }
    return ok ? 0 : 1;
}
