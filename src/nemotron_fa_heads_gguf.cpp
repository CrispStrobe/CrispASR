#include "nemotron_fa_heads_gguf.h"

#include "core/cpu_ops.h"
#include "core/gguf_loader.h"
#include "core/ggml_cpu_backend.h"

#include <cstring>
#include <unordered_map>
#include <utility>

namespace nemotron_fa {
namespace {

bool include_heads(const char* name, void*) {
    return std::strncmp(name, "start.", 6) == 0 || std::strncmp(name, "end.", 4) == 0;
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

struct gguf_local_heads::impl {
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    core_gguf::WeightLoad weights;
    ggml_context* views = nullptr;
    std::unordered_map<std::string, ggml_tensor*> conv_views;
    mutable std::vector<uint8_t> compute_meta;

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

gguf_local_heads::gguf_local_heads() = default;
gguf_local_heads::~gguf_local_heads() = default;

bool gguf_local_heads::load(const char* path, int threads, std::string& error) {
    data_.reset();
    error.clear();
    if (!path || !*path || threads <= 0) {
        error = "invalid local-head GGUF path or threads";
        return false;
    }
    auto* metadata = core_gguf::open_metadata(path);
    if (!metadata) {
        error = "cannot read local-head GGUF metadata";
        return false;
    }
    const bool valid = core_gguf::kv_str(metadata, "general.architecture", "") == "nemotron-fa-reference" &&
                       core_gguf::kv_str(metadata, "nemotron-fa-reference.source_revision", "") ==
                           "9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1" &&
                       core_gguf::kv_u32(metadata, "nemotron-fa-reference.sample_rate", 0) == 16000;
    core_gguf::free_metadata(metadata);
    if (!valid) {
        error = "unsupported local-head reference metadata";
        return false;
    }
    auto model = std::make_unique<impl>();
    model->cpu = core_cpu_backend::init();
    if (!model->cpu) {
        error = "cannot initialize CPU backend";
        return false;
    }
    core_cpu_backend::set_n_threads(model->cpu, threads);
    if (!core_gguf::load_weights_filtered(path, model->cpu, include_heads, nullptr, "nemotron-fa-heads",
                                          model->weights) ||
        model->weights.tensors.size() != 50) {
        error = "cannot load the exact 50 local-head weights";
        return false;
    }
    const auto& tensors = model->weights.tensors;
    auto tensor = [&](const std::string& name, std::initializer_list<int> shape) {
        return find_tensor(tensors, name, shape) != nullptr;
    };
    auto linear = [&](const std::string& name, int out, int in, bool bias) {
        return tensor(name + ".weight", {out, in}) && (!bias || tensor(name + ".bias", {out}));
    };
    auto attention = [&](const std::string& name) {
        return tensor(name + ".in_proj_weight", {768, 256}) && tensor(name + ".in_proj_bias", {768}) &&
               linear(name + ".out_proj", 256, 256, true);
    };
    if (!tensor("start.normalizer.mean", {91}) || !tensor("start.normalizer.std", {91}) ||
        !linear("start.context_projection", 256, 1280, true) || !attention("start.context_attention") ||
        !linear("start.peak_projection", 256, 1, false) || !tensor("start.query_norm.weight", {256}) ||
        !tensor("start.query_norm.bias", {256}) || !linear("start.activity_query", 256, 256, false) ||
        !linear("start.offset_query", 256, 256, false) || !tensor("start.activity_bias", {1}) ||
        !tensor("start.offset_bias", {33}) || !tensor("end.mean", {91}) || !tensor("end.std", {91}) ||
        !tensor("end.bias", {61}) || !linear("end.context.0", 96, 1280, true) ||
        !linear("end.score.0", 128, 512, true) || !linear("end.score.3", 1, 128, true)) {
        error = "invalid local-head weight dimensions";
        return false;
    }
    for (int i = 0; i < 3; ++i)
        if (!attention("start.audio_attention." + std::to_string(i))) {
            error = "invalid START audio attention weights";
            return false;
        }
    model->views = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    if (!model->views) {
        error = "cannot allocate convolution views";
        return false;
    }
    auto add_conv = [&](const std::string& name, int out, int in) {
        auto* w = find_tensor(tensors, name + ".weight", {out, in, 5});
        if (!w || !tensor(name + ".bias", {out}))
            return false;
        model->conv_views.emplace(name + ".weight", ggml_reshape_2d(model->views, w, in * 5, out));
        return true;
    };
    for (int i = 0; i < 4; ++i)
        if (!add_conv("start.audio." + std::to_string(i * 3), 256, i ? 256 : 93)) {
            error = "invalid START convolution weights";
            return false;
        }
    for (int i = 0; i < 3; ++i)
        if (!add_conv("end.net." + std::to_string(i * 2), 128, i ? 128 : 98)) {
            error = "invalid END convolution weights";
            return false;
        }
    ggml_backend_t backends[] = {model->cpu};
    model->sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, false);
    if (!model->sched) {
        error = "cannot allocate local-head CPU scheduler";
        return false;
    }
    model->compute_meta.resize(64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false));
    data_ = std::move(model);
    return true;
}

const float* gguf_local_heads::get(const std::string& name, std::initializer_list<int> shape) const {
    if (!data_)
        return nullptr;
    auto* t = find_tensor(data_->weights.tensors, name, shape);
    return t ? static_cast<const float*>(t->data) : nullptr;
}

bool gguf_local_heads::project(const std::string& weight, const std::string& bias, const std::vector<float>& input,
                               int rows, int in, int out, int kernel, std::vector<float>& output) const {
    output.clear();
    if (!data_ || rows <= 0 || rows > 64 * local_end_frames || in <= 0 || in > 1280 || out <= 0 || out > 768 ||
        (kernel != 1 && kernel != 5) || input.size() != size_t(rows) * in * kernel)
        return false;
    auto* w = kernel == 1 ? find_tensor(data_->weights.tensors, weight, {out, in})
                          : find_tensor(data_->weights.tensors, weight, {out, in, kernel});
    auto* b = bias.empty() ? nullptr : find_tensor(data_->weights.tensors, bias, {out});
    if (!w || (!bias.empty() && !b))
        return false;
    if (kernel != 1) {
        auto it = data_->conv_views.find(weight);
        if (it == data_->conv_views.end() || !it->second)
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
