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

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "usage: tinyasr-zipformer-layer0-diff model.gguf reference.gguf");
        ggml_context* raw_weights = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_from_file(argv[1], {false, &raw_weights}),
                                                                  gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(raw_weights, ggml_free);
        require(model && weights, "could not load TinyASR weights");
        crispasr_diff::Ref reference;
        require(reference.load(argv[2]), "could not load TinyASR reference");
        ggml_context* raw_metadata = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_from_file(argv[2], {true, &raw_metadata}),
                                                                 gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(raw_metadata, ggml_free);
        require(file && metadata, "could not load reference tensor shapes");
        const auto* expected_input = ggml_get_tensor(metadata.get(), "l0_input");
        require(expected_input && expected_input->ne[0] == 192 && expected_input->ne[1] > 0 &&
                    expected_input->ne[1] <= core_tinyasr::zipformer_max_diagnostic_frames &&
                    expected_input->ne[2] == 1 && expected_input->ne[3] == 1,
                "invalid Zipformer layer-zero reference input");
        const auto source = reference.get_f32("l0_input");
        require(source.first && source.second == static_cast<size_t>(ggml_nelements(expected_input)),
                "missing Zipformer layer-zero reference data");
        const auto frames = expected_input->ne[1];
        std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(ggml_init({512u * 1024u * 1024u, nullptr, false}),
                                                                  ggml_free);
        require(graph != nullptr, "could not allocate Zipformer layer graph");
        auto* input = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, expected_input->ne[0], frames);
        std::memcpy(input->data, source.first, ggml_nbytes(input));
        const auto encoding = core_tinyasr::zipformer_relative_encoding(frames);
        auto* pe =
            ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, core_tinyasr::zipformer_position_width, 2 * frames - 1);
        std::memcpy(pe->data, encoding.data(), ggml_nbytes(pe));
        const auto find = [&](const std::string& name) { return ggml_get_tensor(weights.get(), name.c_str()); };
        const auto layer = core_tinyasr::build_zipformer_layer0(graph.get(), input, pe, find);

        const auto& names = core_tinyasr::zipformer_layer0_stages;
        std::array<std::pair<const char*, ggml_tensor*>, names.size() + 1> stages{};
        for (size_t i = 0; i < names.size(); ++i)
            stages[i] = {names[i], layer.stages[i]};
        stages.back() = {"encoder_layer_0", layer.output};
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
        std::fprintf(stderr, "TinyASR Zipformer layer 0: %s\n", e.what());
        return 1;
    }
}
