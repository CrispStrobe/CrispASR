#include "nemotron_fa_hybrid_gguf.h"

#include "core/cpu_ops.h"
#include "core/gguf_loader.h"
#include "core/ggml_cpu_backend.h"

#include <cstring>
#include <unordered_map>
#include <utility>

namespace nemotron_fa {
namespace {

bool include_hybrid(const char* name, void*) {
    return std::strncmp(name, "dense.", 6) == 0 || std::strncmp(name, "fusion.", 7) == 0;
}

ggml_tensor* find_tensor(const core_gguf::tensor_map& tensors, const std::string& name,
                         std::initializer_list<int> shape) {
    auto it = tensors.find(name);
    if (it == tensors.end())
        return nullptr;
    auto* tensor = it->second;
    if (!tensor || tensor->type != GGML_TYPE_F32 || !tensor->data || !ggml_is_contiguous(tensor) ||
        shape.size() > GGML_MAX_DIMS)
        return nullptr;
    int dim = 0;
    for (auto i = shape.end(); i != shape.begin();)
        if (tensor->ne[dim++] != *--i)
            return nullptr;
    for (; dim < GGML_MAX_DIMS; ++dim)
        if (tensor->ne[dim] != 1)
            return nullptr;
    return tensor;
}
} // namespace

struct gguf_hybrid::impl {
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    core_gguf::WeightLoad weights;
    ggml_context* views = nullptr;
    std::unordered_map<std::string, ggml_tensor*> matrices;
    mutable std::vector<uint8_t> compute_meta;
    hybrid_fusion_method methods[2] = {};

    ~impl() {
        if (sched)
            ggml_backend_sched_free(sched);
        if (views)
            ggml_free(views);
        core_gguf::free_weights(weights);
        if (cpu)
            ggml_backend_free(cpu);
    }
};

gguf_hybrid::gguf_hybrid() = default;
gguf_hybrid::~gguf_hybrid() = default;

bool gguf_hybrid::load(const char* path, int threads, std::string& error) {
    data_.reset();
    error.clear();
    if (!path || !*path || threads <= 0) {
        error = "invalid hybrid GGUF path or threads";
        return false;
    }
    auto* metadata = core_gguf::open_metadata(path);
    if (!metadata) {
        error = "cannot read hybrid GGUF metadata";
        return false;
    }
    const std::string arch = "nemotron-fa-hybrid-reference";
    const bool valid = core_gguf::kv_str(metadata, "general.architecture", "") == arch &&
                       core_gguf::kv_str(metadata, (arch + ".source_revision").c_str(), "") ==
                           "9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1" &&
                       core_gguf::kv_str(metadata, (arch + ".dense_sha256").c_str(), "") ==
                           "f8665ac8f696cdec449a69128f62e1cdde19f40603d7bd8ecdddbe138cb3a11d" &&
                       core_gguf::kv_str(metadata, (arch + ".fusion_sha256").c_str(), "") ==
                           "0c4d57c5ebbeacc8acc165ff29cac26291413f15b12e05e1e1b08d38b1d8e169" &&
                       core_gguf::kv_u32(metadata, (arch + ".sample_rate").c_str(), 0) == 16000;
    const auto start = core_gguf::kv_str(metadata, (arch + ".fusion.start.method").c_str(), "");
    const auto end = core_gguf::kv_str(metadata, (arch + ".fusion.end.method").c_str(), "");
    core_gguf::free_metadata(metadata);
    if (!valid || (start != "mean" && start != "median") || (end != "mean" && end != "median")) {
        error = "unsupported hybrid reference metadata";
        return false;
    }
    auto model = std::make_unique<impl>();
    model->methods[0] = start == "mean" ? hybrid_fusion_method::mean : hybrid_fusion_method::median;
    model->methods[1] = end == "mean" ? hybrid_fusion_method::mean : hybrid_fusion_method::median;
    model->cpu = core_cpu_backend::init();
    if (!model->cpu) {
        error = "cannot initialize hybrid CPU backend";
        return false;
    }
    core_cpu_backend::set_n_threads(model->cpu, threads);
    if (!core_gguf::load_weights_filtered(path, model->cpu, include_hybrid, nullptr, "nemotron-fa-hybrid",
                                          model->weights) || model->weights.tensors.size() != 32) {
        error = "cannot load exact hybrid reference tensors";
        return false;
    }
    const auto& tensors = model->weights.tensors;
    auto tensor = [&](const std::string& name, std::initializer_list<int> shape) {
        return find_tensor(tensors, name, shape) != nullptr;
    };
    auto linear = [&](const std::string& name, int out, int in) {
        return tensor(name + ".weight", {out, in}) && tensor(name + ".bias", {out});
    };
    if (!tensor("dense.mean", {80}) || !tensor("dense.std", {80}) || !linear("dense.mel", 128, 80) ||
        !linear("dense.hidden", 256, 1280) || !linear("dense.fuse", 128, 192) || !linear("dense.q", 64, 1280)) {
        error = "invalid Dense reference shapes";
        return false;
    }
    for (const std::string prefix : {"fusion.start.", "fusion.end."})
        if (!tensor(prefix + "static", {4}) || !linear(prefix + "net.0", 32, 15) ||
            !linear(prefix + "net.2", 4, 32)) {
            error = "invalid Fusion reference shapes";
            return false;
        }
    model->views = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    if (!model->views) {
        error = "cannot allocate Dense convolution views";
        return false;
    }
    auto add_conv = [&](const std::string& name, int out, int kernel) {
        auto* w = find_tensor(tensors, name + ".weight", {out, 128, kernel});
        if (!w || !tensor(name + ".bias", {out}))
            return false;
        model->matrices.emplace(name + ".weight", ggml_reshape_2d(model->views, w, 128 * kernel, out));
        return true;
    };
    for (int i = 0; i < 4; ++i)
        if (!add_conv("dense.conv." + std::to_string(i), 128, 5)) {
            error = "invalid Dense dilated convolution";
            return false;
        }
    if (!add_conv("dense.out", 2, 1) || !add_conv("dense.k", 64, 1)) {
        error = "invalid Dense output convolution";
        return false;
    }
    ggml_backend_t backends[] = {model->cpu};
    model->sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, false);
    if (!model->sched) {
        error = "cannot allocate hybrid CPU scheduler";
        return false;
    }
    model->compute_meta.resize(64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false));
    data_ = std::move(model);
    return true;
}

bool gguf_hybrid::fusion_method(int endpoint, hybrid_fusion_method& method) const {
    if (!data_ || (endpoint != 0 && endpoint != 1))
        return false;
    method = data_->methods[endpoint];
    return true;
}

const float* gguf_hybrid::get(const std::string& name, std::initializer_list<int> shape) const {
    if (!data_)
        return nullptr;
    auto* t = find_tensor(data_->weights.tensors, name, shape);
    return t ? static_cast<const float*>(t->data) : nullptr;
}

bool gguf_hybrid::project(const std::string& weight, const std::string& bias, const std::vector<float>& input,
                          int rows, int in, int out, int kernel, std::vector<float>& output) const {
    output.clear();
    if (!data_ || rows <= 0 || rows > 12000 || in <= 0 || in > 1280 || out <= 0 || out > 256 ||
        (kernel != 1 && kernel != 5) || input.size() != size_t(rows) * in * kernel)
        return false;
    const bool pointwise = weight == "dense.out.weight" || weight == "dense.k.weight";
    auto* w = kernel != 1 || pointwise ? find_tensor(data_->weights.tensors, weight, {out, in, kernel})
                                        : find_tensor(data_->weights.tensors, weight, {out, in});
    auto* b = bias.empty() ? nullptr : find_tensor(data_->weights.tensors, bias, {out});
    if (!w || (!bias.empty() && !b))
        return false;
    if (kernel != 1 || pointwise) {
        const auto it = data_->matrices.find(weight);
        if (it == data_->matrices.end() || !it->second)
            return false;
        w = it->second;
    }
    output.resize(size_t(rows) * out);
    if (!core_cpu::matmul(data_->compute_meta, data_->sched, output.data(), input.data(), in * kernel, rows, w, b,
                          out)) {
        output.clear();
        return false;
    }
    return true;
}

} // namespace nemotron_fa
