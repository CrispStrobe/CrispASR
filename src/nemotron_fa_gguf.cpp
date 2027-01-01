#include "nemotron_fa_gguf.h"

#include "core/cpu_ops.h"
#include "core/gguf_loader.h"
#include "core/ggml_cpu_backend.h"

#include <cstring>
#include <utility>

namespace nemotron_fa {
namespace {

bool include_acoustic(const char* name, void*) {
    return std::strncmp(name, "enc.", 4) == 0 || std::strncmp(name, "frontend.", 9) == 0 ||
           std::strncmp(name, "adapter.", 8) == 0;
}

ggml_tensor* find_tensor(const core_gguf::tensor_map& tensors, const std::string& name,
                         std::initializer_list<int> shape, ggml_type type = GGML_TYPE_F32) {
    auto it = tensors.find(name);
    if (it == tensors.end())
        return nullptr;
    auto* t = it->second;
    if (!t || t->type != type || !t->data || !ggml_is_contiguous(t) || shape.size() > GGML_MAX_DIMS)
        return nullptr;
    int dim = 0;
    for (auto i = shape.end(); i != shape.begin();)
        if (t->ne[dim++] != *--i)
            return nullptr;
    for (; dim < GGML_MAX_DIMS; ++dim)
        if (t->ne[dim] != 1)
            return nullptr;
    return t;
}

} // namespace

struct gguf_acoustic::impl {
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    core_gguf::WeightLoad weights;
    ggml_context* views = nullptr;
    ggml_tensor* ctc_matrix = nullptr;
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

gguf_acoustic::gguf_acoustic() = default;
gguf_acoustic::~gguf_acoustic() = default;

bool gguf_acoustic::load(const char* path, int threads, std::string& error) {
    data_.reset();
    error.clear();
    if (!path || !*path || threads <= 0) {
        error = "invalid GGUF path or thread count";
        return false;
    }
    auto* metadata = core_gguf::open_metadata(path);
    if (!metadata) {
        error = "cannot read GGUF metadata";
        return false;
    }
    const auto arch = core_gguf::kv_str(metadata, "general.architecture", "");
    const auto rev = core_gguf::kv_str(metadata, "nemotron-fa-reference.source_revision", "");
    const auto rate = core_gguf::kv_u32(metadata, "nemotron-fa-reference.sample_rate", 0);
    const auto blank = core_gguf::kv_u32(metadata, "nemotron-fa-reference.blank_id", 0);
    const auto vocab = core_gguf::kv_u32(metadata, "nemotron-fa-reference.ctc_vocab_size", 0);
    const bool valid = arch == "nemotron-fa-reference" && rev == "9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1" &&
                       rate == 16000 && blank == acoustic_vocab - 1 && vocab == acoustic_vocab;
    core_gguf::free_metadata(metadata);
    if (!valid) {
        error = "unsupported Nemotron reference metadata";
        return false;
    }

    auto model = std::make_unique<impl>();
    model->cpu = core_cpu_backend::init();
    if (!model->cpu) {
        error = "cannot initialize CPU backend";
        return false;
    }
    core_cpu_backend::set_n_threads(model->cpu, threads);
    if (!core_gguf::load_weights_filtered(path, model->cpu, include_acoustic, nullptr, "nemotron-fa", model->weights)) {
        error = "cannot load acoustic GGUF weights";
        return false;
    }
    auto* factor = find_tensor(model->weights.tensors, "adapter.upsample_factor", {1}, GGML_TYPE_I64);
    auto* projection = find_tensor(model->weights.tensors, "adapter.ctc.weight", {acoustic_vocab, acoustic_width, 1});
    if (!factor || *static_cast<const int64_t*>(factor->data) != 2 || !projection) {
        error = "invalid CTC upsampling factor or projection";
        return false;
    }
    model->views = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    if (!model->views) {
        error = "cannot allocate CTC matrix view";
        return false;
    }
    model->ctc_matrix = core_gguf::pointwise_matrix(model->views, projection);
    ggml_backend_t backends[] = {model->cpu};
    model->sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, false);
    if (!model->sched) {
        error = "cannot allocate CPU scheduler";
        return false;
    }
    model->compute_meta.resize(64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false));
    data_ = std::move(model);
    return true;
}

const float* gguf_acoustic::get(const std::string& name, std::initializer_list<int> shape) const {
    if (!data_)
        return nullptr;
    auto* t = find_tensor(data_->weights.tensors, name, shape);
    return t ? static_cast<const float*>(t->data) : nullptr;
}

bool gguf_acoustic::linear(const std::string& name, const std::vector<float>& input, int rows, int in, int out,
                           bool bias, bool pointwise, std::vector<float>& output) const {
    output.clear();
    if (!data_ || rows <= 0 || in <= 0 || out <= 0 || input.size() != size_t(rows) * in)
        return false;
    auto* w = pointwise ? find_tensor(data_->weights.tensors, name + ".weight", {out, in, 1})
                        : find_tensor(data_->weights.tensors, name + ".weight", {out, in});
    auto* b = bias ? find_tensor(data_->weights.tensors, name + ".bias", {out}) : nullptr;
    if (!w || (bias && !b))
        return false;
    if (pointwise) {
        if (name != "adapter.ctc")
            return false;
        w = data_->ctc_matrix;
    }
    output.resize(size_t(rows) * out);
    if (!core_cpu::matmul(data_->compute_meta, data_->sched, output.data(), input.data(), in, rows, w, b, out)) {
        output.clear();
        return false;
    }
    return true;
}

} // namespace nemotron_fa
