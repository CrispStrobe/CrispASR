#include "core/tinyasr_zapformer_encoder.h"
#include "core/tinyasr_zipformer_encoder.h"
#include "crispasr_diff.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>

namespace {

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

int config(const gguf_context* model, const std::string& key, uint32_t max, uint32_t min = 1) {
    const auto full_key = "tinyasr." + key;
    const auto index = gguf_find_key(model, full_key.c_str());
    require(index >= 0 && gguf_get_kv_type(model, index) == GGUF_TYPE_UINT32, "missing integer " + full_key);
    const auto value = gguf_get_val_u32(model, index);
    require(value >= min && value <= max, "invalid " + full_key);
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
        require(argc >= 3 && argc <= 5,
                std::string("usage: ") + argv[0] + " model.gguf reference.gguf [--depthwise=ssm] [--benchmark]");
        auto depthwise = core_tinyasr::DepthwiseKernel::taps;
        bool benchmark = false;
        for (int i = 3; i < argc; ++i) {
            const std::string_view flag(argv[i]);
            if (flag == "--depthwise=ssm" && depthwise == core_tinyasr::DepthwiseKernel::taps)
                depthwise = core_tinyasr::DepthwiseKernel::ssm;
            else if (flag == "--benchmark" && !benchmark)
                benchmark = true;
            else
                throw std::invalid_argument("unexpected argument " + std::string(flag));
        }
        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point from) {
            return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
        };
        const auto load_start = Clock::now();
        ggml_context* weight_context = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(
            gguf_init_from_file(argv[1], {false, &weight_context}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(weight_context, ggml_free);
        const double load_ms = elapsed_ms(load_start);
        require(model && weights && value(model.get(), "general.architecture") == "tinyasr",
                "expected full TinyASR encoder weights");
        const auto family = value(model.get(), "tinyasr.encoder_type");
        require(family == "zipformer" || family == "zapformer", "unsupported TinyASR encoder");
        const bool zapformer = family == "zapformer";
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
        const auto position_width =
            zapformer ? core_tinyasr::zapformer_basis_width : config(model.get(), "pos_dim", 1024);
        const auto first_width = config(model.get(), "encoder_dim.0", 4096);
        std::vector<core_tinyasr::ZipformerStackShape> zip_stacks;
        std::vector<core_tinyasr::ZapformerStackShape> zap_stacks;
        int layers = 0;
        for (int s = 0; s < stack_count; ++s) {
            const auto suffix = "." + std::to_string(s);
            const auto get = [&](const char* key, uint32_t max, uint32_t min = 1) {
                return config(model.get(), key + suffix, max, min);
            };
            const auto count = get("num_encoder_layers", 64);
            layers += count;
            const auto width = get("encoder_dim", 4096);
            const auto heads = get("num_heads", 64);
            const auto query = get("query_head_dim", 1024);
            const auto position = get("pos_head_dim", 1024);
            const auto value_width = get("value_head_dim", 1024);
            const auto kernel = get("cnn_module_kernel", 255, zapformer ? 0 : 1);
            const auto ds = get("downsampling_factor", 64);
            if (zapformer)
                zap_stacks.push_back({{width, heads, query, position, value_width, kernel}, count, ds});
            else
                zip_stacks.push_back({{width, heads, query, position, value_width, kernel, position_width}, count, ds});
        }
        require(layers <= 32, "encoder comparison is limited to 32 layers");
        const auto* expected_input = ggml_get_tensor(metadata.get(), "encoder_input");
        require(expected_input && expected_input->ne[0] == first_width && expected_input->ne[1] > 0 &&
                    expected_input->ne[1] <= core_tinyasr::zipformer_max_diagnostic_frames &&
                    expected_input->ne[2] == 1 && expected_input->ne[3] == 1,
                "invalid recorded encoder input");
        const auto source = reference.get_f32("encoder_input");
        require(source.first && source.second == static_cast<size_t>(ggml_nelements(expected_input)),
                "could not read recorded encoder input");
        const auto build_start = Clock::now();
        constexpr size_t arena_size = 1536ull * 1024 * 1024;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(ggml_init({arena_size, nullptr, false}), ggml_free);
        require(graph != nullptr, "could not allocate the encoder diagnostic");
        auto* input = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, expected_input->ne[0], expected_input->ne[1]);
        std::memcpy(input->data, source.first, ggml_nbytes(input));
        const auto find = [&](const std::string& name) { return ggml_get_tensor(weights.get(), name.c_str()); };
        const auto positions = [&](int64_t frames, int width) {
            const auto values = zapformer ? core_tinyasr::zapformer_relative_encoding(frames)
                                          : core_tinyasr::zipformer_relative_encoding(frames, width);
            auto* tensor = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, width, 2 * frames - 1);
            std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
            return tensor;
        };
        std::vector<ggml_tensor*> encoder_layers;
        ggml_tensor* encoder_output = nullptr;
        if (zapformer) {
            const bool has_output_ds = gguf_find_key(model.get(), "tinyasr.output_downsampling_factor") >= 0;
            const auto output_ds = has_output_ds ? config(model.get(), "output_downsampling_factor", 16) : 2;
            const auto zap_positions = [&](int64_t frames) { return positions(frames, position_width); };
            auto encoder = core_tinyasr::build_zapformer_encoder(graph.get(), input, find, zap_stacks, output_ds,
                                                                 zap_positions, depthwise);
            encoder_layers = std::move(encoder.layers);
            encoder_output = encoder.output;
        } else {
            auto encoder =
                core_tinyasr::build_zipformer_encoder(graph.get(), input, find, zip_stacks, positions, depthwise);
            encoder_layers = std::move(encoder.layers);
            encoder_output = encoder.output;
        }
        auto* operations = ggml_new_graph_custom(graph.get(), static_cast<size_t>(2048 * layers), false);
        const auto stage_name = [layers](int i) {
            return i == layers ? std::string("encoder_output") : "encoder_layer_" + std::to_string(i);
        };
        const auto tensor = [&](int i) { return i == layers ? encoder_output : encoder_layers.at(i); };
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
        if (benchmark) {
            auto plan = ggml_graph_plan(operations, 2, nullptr);
            plan.work_data = static_cast<uint8_t*>(ggml_new_buffer(graph.get(), plan.work_size));
            std::printf("timing load_ms=%.6f build_ms=%.6f graph_bytes=%zu nodes=%d\n", load_ms,
                        elapsed_ms(build_start), ggml_used_mem(graph.get()), ggml_graph_n_nodes(operations));
            for (int run = 0; run < 4; ++run) {
                const auto compute_start = Clock::now();
                require(ggml_graph_compute(operations, &plan) == GGML_STATUS_SUCCESS, "encoder compute failed");
                std::printf("timing run=%d compute_ms=%.6f\n", run, elapsed_ms(compute_start));
            }
        } else {
            require(ggml_graph_compute_with_ctx(graph.get(), operations, 2) == GGML_STATUS_SUCCESS,
                    "encoder compute failed");
        }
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
        std::fprintf(stderr, "TinyASR encoder: %s\n", e.what());
        return 1;
    }
}
