#include "core/tinyasr_tdt.h"
#include "crispasr_diff.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "tdt-native-search.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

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

void require_korean_preset(const gguf_context* model, const gguf_context* reference) {
    const auto number = [&](const char* key) {
        const auto index = gguf_find_key(model, key);
        require(index >= 0 && gguf_get_kv_type(model, index) == GGUF_TYPE_UINT32, std::string("missing uint32 ") + key);
        return gguf_get_val_u32(model, index);
    };
    const auto vocab = gguf_find_key(model, "tokenizer.ggml.tokens");
    require(
        value(model, "tinyasr.source_sha256") == "e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b" &&
            value(reference, "crispasr.ref.tinyasr_revision") == "c2e03f26442ab2e4b9e14c3919a85eede2f86d84" &&
            value(model, "tinyasr.source_format") == "TZF7" && value(model, "tinyasr.encoder_type") == "zapformer" &&
            value(model, "tinyasr.lang.0") == "ko" && value(model, "tinyasr.lang.0.units") == "char" &&
            number("tinyasr.n_langs") == 1 && number("tinyasr.context") == 6 && number("tinyasr.dec_conv2_k") == 4 &&
            number("tinyasr.lang_size") == 0 && number("tinyasr.shared") == core_tinyasr::tdt_vocabulary &&
            vocab >= 0 && gguf_get_kv_type(model, vocab) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(model, vocab) == GGUF_TYPE_STRING &&
            gguf_get_arr_n(model, vocab) == core_tinyasr::tdt_vocabulary,
        "expected the pinned Korean TinyASR decoder preset");
}

struct TestCase {
    const char* name;
    std::vector<int32_t> emitted;
};

ggml_type matrix_type(const std::string& name) {
    if (name == "f32") return GGML_TYPE_F32;
    if (name == "f16") return GGML_TYPE_F16;
    if (name == "q8_0") return GGML_TYPE_Q8_0;
    if (name == "q4_k") return GGML_TYPE_Q4_K;
    throw std::invalid_argument("expected f32, f16, q8_0 or q4_k");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc >= 2 ? argv[1] : "";
        const bool decode_only = mode == "--decode";
        const bool search = mode == "--search" || decode_only;
        const int base = search ? 2 : 1;
        const int trace_arg = base + 2;
        const int type_arg = trace_arg + search;
        require(argc >= type_arg,
                "usage: tinyasr-tdt-diff [--search|--decode] model.gguf reference.gguf "
                "[trace.tsv (search only)] [matrix_type [matrix=type ...]]");
        const auto type = matrix_type(argc > type_arg ? argv[type_arg] : "f32");
        ggml_context* weight_context = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(
            gguf_init_from_file(argv[base], {false, &weight_context}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(weight_context, ggml_free);
        require(model && weights && value(model.get(), "general.architecture") == "tinyasr",
                "expected TinyASR predictor and TDT weights");
        ggml_context* reference_context = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> ref_file(
            gguf_init_from_file(argv[base + 1], {true, &reference_context}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(reference_context, ggml_free);
        require(ref_file && metadata, "could not load TinyASR reference metadata");
        const auto language = value(ref_file.get(), "crispasr.ref.tinyasr_language");
        const bool korean = language == "ko";
        require((language == "en" || (search && korean)) &&
                    value(model.get(), "tinyasr.source_sha256") ==
                        value(ref_file.get(), "crispasr.ref.tinyasr_source_sha256"),
                "TinyASR pack and reference language or source differ");
        if (korean) {
            require(type == GGML_TYPE_F32 && argc <= type_arg + 1, "Korean search requires F32 weights");
            require_korean_preset(model.get(), ref_file.get());
        }
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({128u * 1024u * 1024u, nullptr, false}),
                                                                ggml_free);
        require(ctx != nullptr, "could not allocate TDT diagnostic");

        constexpr int width = core_tinyasr::tdt_width;
        constexpr int rows = 3;
        crispasr_diff::Ref reference;
        require(reference.load(argv[base + 1]), "could not load TinyASR reference");
        const char* input_name = search ? "encoder_output" : "decoder_encoder_input";
        const auto* encoder_shape = ggml_get_tensor(metadata.get(), input_name);
        require(encoder_shape && encoder_shape->ne[0] == width && encoder_shape->ne[1] > 0 &&
                    encoder_shape->ne[1] <= 4096 && encoder_shape->ne[2] == 1 && encoder_shape->ne[3] == 1 &&
                    (search || encoder_shape->ne[1] == rows) &&
                    (!korean || encoder_shape->type == GGML_TYPE_F32),
                "invalid encoder frame shape");
        const auto encoder = reference.get_f32(input_name);
        require(encoder.first && encoder.second == size_t(ggml_nelements(encoder_shape)),
                "invalid encoder frame input");
        auto* frames = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, encoder_shape->ne[1]);
        std::memcpy(frames->data, encoder.first, ggml_nbytes(frames));
        if (korean) {
            const auto find = [&](const std::string& name) {
                auto* weight = ggml_get_tensor(weights.get(), name.c_str());
                require(weight && weight->type == GGML_TYPE_F32, "missing Korean F32 tensor " + name);
                return weight;
            };
            return compare_native_search(ctx.get(), frames, find, argv[trace_arg], true, decode_only) ? 0 : 2;
        }
        auto* zero = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
        std::memset(zero->data, 0, ggml_nbytes(zero));
        const auto indices = [&](const int32_t* ids, size_t count) {
            auto* tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, count);
            std::memcpy(tensor->data, ids, ggml_nbytes(tensor));
            return tensor;
        };
        // Change only matrix precision. Keep embeddings, convolution, biases,
        // the scalar gate and the replayed encoder activations identical.
        const std::array<const char*, 7> matrices = {
            "decoder.lstm.weight_ih_l0", "decoder.lstm.weight_hh_l0", "decoder.lstm_proj.weight",
            "joiner.encoder_proj.weight", "joiner.decoder_proj.weight",
            "joiner.output_linear.weight", "joiner.duration_linear.weight",
        };
        std::unordered_map<std::string, ggml_type> precision;
        for (int i = type_arg + 1; i < argc; ++i) {
            const std::string option = argv[i];
            const auto eq = option.find('=');
            require(eq != std::string::npos, "expected matrix=type, got " + option);
            const auto name = option.substr(0, eq);
            require(std::find(matrices.begin(), matrices.end(), name) != matrices.end(),
                    "unknown diagnostic matrix " + name);
            require(precision.emplace(name, matrix_type(option.substr(eq + 1))).second,
                    "duplicate precision for " + name);
        }
        std::unordered_map<std::string, ggml_tensor*> overrides;
        size_t matrix_bytes = 0;
        for (const char* name : matrices) {
            auto* tensor = ggml_get_tensor(weights.get(), name);
            require(tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                        ggml_n_dims(tensor) == 2 && tensor->ne[0] == width,
                    std::string("invalid diagnostic F32 matrix ") + name);
            const auto override_type = precision.find(name);
            const auto selected = override_type == precision.end() ? type : override_type->second;
            if (selected != GGML_TYPE_F32) {
                auto* quantized = ggml_new_tensor_2d(ctx.get(), selected, tensor->ne[0], tensor->ne[1]);
                const auto bytes = ggml_quantize_chunk(selected, static_cast<const float*>(tensor->data),
                                                       quantized->data, 0, tensor->ne[1], tensor->ne[0], nullptr);
                require(bytes == ggml_nbytes(quantized), std::string("matrix packing failed: ") + name);
                tensor = quantized;
                overrides.emplace(name, tensor);
            }
            matrix_bytes += ggml_nbytes(tensor);
            std::printf("matrix %s %s bytes=%zu\n", name, ggml_type_name(selected), ggml_nbytes(tensor));
        }
        std::printf("matrix_type %s tensors=%zu bytes=%zu\n", ggml_type_name(type), matrices.size(), matrix_bytes);
        const auto find = [&](const std::string& name) {
            const auto iter = overrides.find(name);
            return iter == overrides.end() ? ggml_get_tensor(weights.get(), name.c_str()) : iter->second;
        };
        if (search)
            return compare_native_search(ctx.get(), frames, find, argv[trace_arg], false, decode_only) ? 0 : 2;

        const auto row_ids = reference.get_f32("decoder_encoder_row_ids");
        constexpr std::array<float, rows> expected_rows = {0, 136, 272};
        require(row_ids.first && row_ids.second == rows &&
                    std::equal(expected_rows.begin(), expected_rows.end(), row_ids.first),
                "unexpected teacher-forced encoder rows");
        const auto allowed = reference.get_f32("decoder_allowed_ids");
        require(allowed.first && allowed.second > 1 && allowed.second <= 1056, "invalid English vocabulary size");
        std::vector<int32_t> ids;
        for (size_t i = 0; i < allowed.second; ++i) {
            const float id = allowed.first[i];
            require(std::isfinite(id) && id >= 0.0f && id < 1056.0f && std::floor(id) == id &&
                        (ids.empty() ? id == 0.0f : id > ids.back()),
                    "invalid ordered English allowed-ID map");
            ids.push_back(static_cast<int32_t>(id));
        }
        const auto joiner = core_tinyasr::prepare_tdt_joiner(ctx.get(), frames, indices(ids.data(), ids.size()), find);
        const std::array<TestCase, 6> cases = {{{"start", {}},
                                                {"blank", {0}},
                                                {"emit1", {32}},
                                                {"emit2", {32, 33}},
                                                {"suffix_a", {32, 33, 34}},
                                                {"suffix_b", {35, 33, 34}}}};
        std::vector<std::pair<std::string, ggml_tensor*>> stages = {{"decoder_encoder_proj", joiner.encoder}};
        for (const auto& test : cases) {
            const auto prefix = std::string("decoder_") + test.name + "_";
            std::array<int32_t, 2> context = {0, 0};
            std::vector<int32_t> history = {0};
            for (const auto id : test.emitted) {
                if (id == 0)
                    continue;
                context = {context[1], id};
                history.push_back(id);
            }
            const auto expected = reference.get_f32((prefix + "context").c_str());
            require(expected.first && expected.second == 2 && expected.first[0] == context[0] &&
                        expected.first[1] == context[1],
                    "incorrect teacher-forced context " + prefix);
            const auto predictor =
                core_tinyasr::build_tdt_predictor(ctx.get(), indices(history.data(), history.size()),
                                                  indices(context.data(), context.size()), zero, zero, find);
            const auto logits = core_tinyasr::build_tdt_logits(ctx.get(), joiner, predictor.projected);
            stages.emplace_back(prefix + "grouped_conv", predictor.convolution);
            stages.emplace_back(prefix + "lstm_gates", predictor.gates);
            stages.emplace_back(prefix + "lstm_h", predictor.hidden);
            stages.emplace_back(prefix + "lstm_c", predictor.cell);
            stages.emplace_back(prefix + "mixed_predictor", predictor.mixed);
            stages.emplace_back(prefix + "decoder_proj", predictor.projected);
            stages.emplace_back(prefix + "joiner_hidden", logits[0]);
            stages.emplace_back(prefix + "token_logits", logits[1]);
            stages.emplace_back(prefix + "duration_logits", logits[2]);
        }
        auto* graph = ggml_new_graph(ctx.get());
        for (const auto& [name, stage] : stages) {
            const auto* expected = ggml_get_tensor(metadata.get(), name.c_str());
            require(expected && std::equal(std::begin(expected->ne), std::end(expected->ne), stage->ne) &&
                        ggml_is_contiguous(stage),
                    "teacher-forced stage shape or layout mismatch: " + name);
            ggml_set_output(stage);
            ggml_build_forward_expand(graph, stage);
        }
        require(ggml_graph_compute_with_ctx(ctx.get(), graph, 2) == GGML_STATUS_SUCCESS, "TDT graph compute failed");
        for (const auto& [name, stage] : stages) {
            const auto* scores = static_cast<const float*>(stage->data);
            const auto report =
                reference.compare(name, scores, ggml_nelements(stage), crispasr_diff::Ref::COS_FIRST_DIM);
            require(report.found && report.n_nonfinite == 0 && report.n_elem == (size_t)ggml_nelements(stage),
                    "invalid teacher-forced comparison: " + name);
            std::printf("%s %zu max_abs=%.8g rms=%.8g cos_min=%.8g cos_mean=%.8g norm_ratio=%.8g\n", name.c_str(),
                        report.n_elem, report.max_abs, report.rms, report.cos_min, report.cos_mean, report.norm_ratio);
            if (name.find("_logits") == std::string::npos)
                continue;
            const auto expected = reference.get_f32(name.c_str());
            require(expected.first && expected.second == static_cast<size_t>(ggml_nelements(stage)),
                    "missing logits in teacher-forced reference: " + name);
            const auto columns = stage->ne[0];
            const bool token_logits = name.find("_token_logits") != std::string::npos;
            const auto id = [&](size_t i) { return token_logits ? ids.at(i) : static_cast<int32_t>(i); };
            const auto margin = [columns](const float* logits, int64_t best) {
                float second = logits[best == 0 ? 1 : 0];
                for (int64_t column = 1; column < columns; ++column) {
                    if (column != best)
                        second = std::max(second, logits[column]);
                }
                return logits[best] - second;
            };
            int matches = 0;
            for (int64_t row = 0; row < stage->ne[1]; ++row) {
                const auto* actual = scores + row * columns;
                const auto* prior = expected.first + row * columns;
                const auto best = std::max_element(actual, actual + columns) - actual;
                const auto expected_best = std::max_element(prior, prior + columns) - prior;
                std::printf("rank %s %lld %d %d reference_margin=%.8g native_margin=%.8g\n", name.c_str(),
                            static_cast<long long>(row), id(expected_best), id(best),
                            margin(prior, expected_best), margin(actual, best));
                if (best == expected_best) {
                    ++matches;
                } else {
                    std::printf("mismatch %s %lld %d %d reference_gap=%.8g native_gap=%.8g\n", name.c_str(),
                                static_cast<long long>(row), id(expected_best), id(best),
                                prior[expected_best] - prior[best], actual[best] - actual[expected_best]);
                }
            }
            std::printf("argmax %s %d/%lld\n", name.c_str(), matches, static_cast<long long>(stage->ne[1]));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TinyASR hybrid TDT: %s\n", e.what());
        return 1;
    }
}
