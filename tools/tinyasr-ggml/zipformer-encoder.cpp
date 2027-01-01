#include "core/tinyasr_zipformer_encoder.h"
#include "crispasr_diff.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <memory>

namespace {

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

int config(const gguf_context* model, const std::string& key, uint32_t max) {
    const auto full_key = "tinyasr." + key;
    const auto index = gguf_find_key(model, full_key.c_str());
    require(index >= 0 && gguf_get_kv_type(model, index) == GGUF_TYPE_UINT32, "missing integer " + full_key);
    const auto value = gguf_get_val_u32(model, index);
    require(value > 0 && value <= max, "invalid " + full_key);
    return static_cast<int>(value);
}

std::string value(const gguf_context* file, const char* key) {
    const auto index = gguf_find_key(file, key);
    require(index >= 0 && gguf_get_kv_type(file, index) == GGUF_TYPE_STRING, std::string("missing string ") + key);
    return gguf_get_val_str(file, index);
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: tinyasr-zipformer-encoder-diff model.gguf reference.gguf");
        ggml_context* weight_context = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(
            gguf_init_from_file(argv[1], {false, &weight_context}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(weight_context, ggml_free);
        require(model && weights && value(model.get(), "general.architecture") == "tinyasr" &&
                    value(model.get(), "tinyasr.encoder_type") == "zipformer",
                "expected full TinyASR Zipformer weights");
        ggml_context* reference_context = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(argv[2], {true, &reference_context}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(reference_context, ggml_free);
        require(file && metadata &&
                    value(model.get(), "tinyasr.source_sha256") ==
                        value(file.get(), "crispasr.ref.tinyasr_source_sha256"),
                "model pack and reference source digest differ");
        crispasr_diff::Ref reference;
        require(reference.load(argv[2]), "could not load TinyASR encoder reference");

        const auto stack_count = config(model.get(), "n_stacks", 16);
        const auto position_width = config(model.get(), "pos_dim", 1024);
        std::vector<core_tinyasr::ZipformerStackShape> stacks;
        int layers = 0;
        for (int s = 0; s < stack_count; ++s) {
            const auto suffix = "." + std::to_string(s);
            const auto get = [&](const char* key, uint32_t max) { return config(model.get(), key + suffix, max); };
            const auto count = get("num_encoder_layers", 64);
            layers += count;
            stacks.push_back({
                {get("encoder_dim", 4096), get("num_heads", 64), get("query_head_dim", 1024), get("pos_head_dim", 1024),
                 get("value_head_dim", 1024), get("cnn_module_kernel", 255), position_width},
                count,
                get("downsampling_factor", 64),
            });
        }
        require(layers <= 32, "encoder comparison is limited to 32 layers");
        const auto* expected_input = ggml_get_tensor(metadata.get(), "encoder_input");
        require(expected_input && expected_input->ne[0] == stacks.front().layer.width && expected_input->ne[1] > 0 &&
                    expected_input->ne[1] <= core_tinyasr::zipformer_max_diagnostic_frames &&
                    expected_input->ne[2] == 1 && expected_input->ne[3] == 1,
                "invalid recorded encoder input");
        const auto source = reference.get_f32("encoder_input");
        require(source.first && source.second == static_cast<size_t>(ggml_nelements(expected_input)),
                "could not read recorded encoder input");
        constexpr size_t arena_size = 1536ull * 1024 * 1024;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(ggml_init({arena_size, nullptr, false}), ggml_free);
        require(graph != nullptr, "could not allocate the encoder diagnostic");
        auto* input = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, expected_input->ne[0], expected_input->ne[1]);
        std::memcpy(input->data, source.first, ggml_nbytes(input));
        const auto find = [&](const std::string& name) { return ggml_get_tensor(weights.get(), name.c_str()); };
        const auto positions = [&](int64_t frames, int width) {
            const auto values = core_tinyasr::zipformer_relative_encoding(frames, width);
            auto* tensor = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, width, 2 * frames - 1);
            std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
            return tensor;
        };
        const auto encoder = core_tinyasr::build_zipformer_encoder(graph.get(), input, find, stacks, positions);
        auto* operations = ggml_new_graph_custom(graph.get(), static_cast<size_t>(2048 * layers), false);
        const auto stage_name = [layers](int i) {
            return i == layers ? std::string("encoder_output") : "encoder_layer_" + std::to_string(i);
        };
        const auto tensor = [&](int i) { return i == layers ? encoder.output : encoder.layers.at(i); };
        for (int i = 0; i <= layers; ++i) {
            const auto name = stage_name(i);
            auto* actual = tensor(i);
            const auto* expected = ggml_get_tensor(metadata.get(), name.c_str());
            require(expected && std::equal(std::begin(expected->ne), std::end(expected->ne), actual->ne) &&
                        ggml_is_contiguous(actual),
                    "encoder stage shape or layout mismatch: " + name);
            ggml_set_output(actual);
            ggml_build_forward_expand(operations, actual);
        }
        require(ggml_graph_compute_with_ctx(graph.get(), operations, 2) == GGML_STATUS_SUCCESS,
                "encoder compute failed");
        for (int i = 0; i <= layers; ++i) {
            const auto name = stage_name(i);
            auto* actual = tensor(i);
            const auto report = reference.compare(name, static_cast<const float*>(actual->data), ggml_nelements(actual),
                                                  crispasr_diff::Ref::COS_FIRST_DIM);
            require(report.found && report.n_nonfinite == 0 && report.n_elem == (size_t)ggml_nelements(actual),
                    "invalid encoder comparison " + name);
            std::printf("%s %zu max_abs=%.8g rms=%.8g cos_min=%.8g cos_mean=%.8g norm_ratio=%.8g\n", name.c_str(),
                        report.n_elem, report.max_abs, report.rms, report.cos_min, report.cos_mean, report.norm_ratio);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TinyASR Zipformer encoder: %s\n", e.what());
        return 1;
    }
}
