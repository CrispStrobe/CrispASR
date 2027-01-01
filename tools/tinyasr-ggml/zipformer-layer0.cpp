#include "core/tinyasr_zapformer.h"
#include "core/tinyasr_zipformer.h"
#include "crispasr_diff.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>

namespace {

void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

std::string value(const gguf_context* file, const char* key) {
    const auto index = gguf_find_key(file, key);
    require(index >= 0 && gguf_get_kv_type(file, index) == GGUF_TYPE_STRING, std::string("missing string ") + key);
    return gguf_get_val_str(file, index);
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, std::string("usage: ") + argv[0] + " model.gguf reference.gguf");
        ggml_context* raw_weights = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_from_file(argv[1], {false, &raw_weights}),
                                                                  gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(raw_weights, ggml_free);
        require(model && weights && value(model.get(), "general.architecture") == "tinyasr",
                "could not load TinyASR weights");
        const auto family = value(model.get(), "tinyasr.encoder_type");
        require(family == "zipformer" || family == "zapformer", "unsupported TinyASR encoder");
        const bool zapformer = family == "zapformer";
        const int width = zapformer ? 256 : 192;
        crispasr_diff::Ref reference;
        require(reference.load(argv[2]), "could not load TinyASR reference");
        ggml_context* raw_metadata = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_from_file(argv[2], {true, &raw_metadata}),
                                                                 gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(raw_metadata, ggml_free);
        require(file && metadata &&
                    value(model.get(), "tinyasr.source_sha256") ==
                        value(file.get(), "crispasr.ref.tinyasr_source_sha256"),
                "model pack and reference source digest differ");
        const auto* expected_input = ggml_get_tensor(metadata.get(), "l0_input");
        require(expected_input && expected_input->ne[0] == width && expected_input->ne[1] > 0 &&
                    expected_input->ne[1] <= core_tinyasr::zipformer_max_diagnostic_frames &&
                    expected_input->ne[2] == 1 && expected_input->ne[3] == 1,
                "invalid layer-zero reference input");
        const auto source = reference.get_f32("l0_input");
        require(source.first && source.second == static_cast<size_t>(ggml_nelements(expected_input)),
                "missing layer-zero reference data");
        const auto frames = expected_input->ne[1];
        std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(ggml_init({512u * 1024u * 1024u, nullptr, false}),
                                                                  ggml_free);
        require(graph != nullptr, "could not allocate layer graph");
        auto* input = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, expected_input->ne[0], frames);
        std::memcpy(input->data, source.first, ggml_nbytes(input));
        const auto encoding = zapformer ? core_tinyasr::zapformer_relative_encoding(frames)
                                        : core_tinyasr::zipformer_relative_encoding(frames);
        const auto position_width =
            zapformer ? core_tinyasr::zapformer_basis_width : core_tinyasr::zipformer_position_width;
        auto* pe = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, position_width, 2 * frames - 1);
        std::memcpy(pe->data, encoding.data(), ggml_nbytes(pe));
        const auto find = [&](const std::string& name) { return ggml_get_tensor(weights.get(), name.c_str()); };
        std::vector<std::pair<const char*, ggml_tensor*>> stages;
        if (zapformer) {
            const auto layer = core_tinyasr::build_zapformer_layer0(graph.get(), input, pe, find);
            for (size_t i = 0; i < layer.size(); ++i)
                stages.emplace_back(core_tinyasr::zapformer_layer0_stages[i], layer[i]);
        } else {
            const auto layer = core_tinyasr::build_zipformer_layer0(graph.get(), input, pe, find);
            for (size_t i = 0; i < layer.stages.size(); ++i)
                stages.emplace_back(core_tinyasr::zipformer_layer0_stages[i], layer.stages[i]);
            stages.emplace_back("encoder_layer_0", layer.output);
        }
        auto* operations = ggml_new_graph(graph.get());
        for (const auto& [name, stage] : stages) {
            const auto* expected = ggml_get_tensor(metadata.get(), name);
            require(expected && std::equal(std::begin(expected->ne), std::end(expected->ne), stage->ne) &&
                        ggml_is_contiguous(stage),
                    std::string("layer stage shape or layout mismatch: ") + name);
            ggml_set_output(stage);
            ggml_build_forward_expand(operations, stage);
        }
        require(ggml_graph_compute_with_ctx(graph.get(), operations, 2) == GGML_STATUS_SUCCESS, "layer compute failed");
        for (const auto& [name, stage] : stages) {
            const auto report = reference.compare(name, static_cast<const float*>(stage->data), ggml_nelements(stage),
                                                  crispasr_diff::Ref::COS_FIRST_DIM);
            require(report.found && report.n_nonfinite == 0 && report.n_elem == (size_t)ggml_nelements(stage),
                    std::string("invalid layer stage comparison: ") + name);
            std::printf("%s %zu max_abs=%.8g rms=%.8g cos_min=%.8g cos_mean=%.8g norm_ratio=%.8g\n", name,
                        report.n_elem, report.max_abs, report.rms, report.cos_min, report.cos_mean, report.norm_ratio);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TinyASR layer 0: %s\n", e.what());
        return 1;
    }
}
