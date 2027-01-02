#include "core/gguf_loader.h"
#include "core/tinyasr_zapformer_encoder.h"
#include "core/tinyasr_zipformer_encoder.h"
#include "crispasr_diff.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "wav-fbank.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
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
        require(argc >= 3, std::string("usage: ") + argv[0] +
                               " model.gguf reference.gguf [--depthwise=ssm|taps|cpu] [--allocator=sched|arena] "
                               "[--attention=materialized|fused-softmax|flash] [--benchmark [--verify-repeats]] "
                               "[--wav audio.wav] [--export-output encoder.gguf [--output-only]]");
        using core_tinyasr::AttentionKernel;
        using core_tinyasr::DepthwiseKernel;
        std::optional<DepthwiseKernel> depthwise_flag;
        std::optional<AttentionKernel> attention_flag;
        std::optional<bool> scheduled_flag;
        bool benchmark = false;
        bool verify_repeats = false;
        bool output_only = false;
        const char* wav = nullptr;
        const char* output = nullptr;
        for (int i = 3; i < argc; ++i) {
            const std::string_view flag(argv[i]);
            if (!depthwise_flag && (flag == "--depthwise=ssm" || flag == "--depthwise=taps"))
                depthwise_flag = flag == "--depthwise=ssm" ? DepthwiseKernel::ssm : DepthwiseKernel::taps;
            else if (!depthwise_flag && flag == "--depthwise=cpu")
                depthwise_flag = DepthwiseKernel::cpu;
            else if (!scheduled_flag && (flag == "--allocator=sched" || flag == "--allocator=arena"))
                scheduled_flag = flag == "--allocator=sched";
            else if (!attention_flag && flag == "--attention=materialized")
                attention_flag = AttentionKernel::materialized;
            else if (!attention_flag && flag == "--attention=fused-softmax")
                attention_flag = AttentionKernel::fused_softmax;
            else if (!attention_flag && flag == "--attention=flash")
                attention_flag = AttentionKernel::flash;
            else if (flag == "--benchmark" && !benchmark)
                benchmark = true;
            else if (flag == "--verify-repeats" && !verify_repeats)
                verify_repeats = true;
            else if (flag == "--wav" && !wav && i + 1 < argc)
                wav = argv[++i];
            else if (flag == "--export-output" && !output && i + 1 < argc)
                output = argv[++i];
            else if (flag == "--output-only" && !output_only)
                output_only = true;
            else
                throw std::invalid_argument("unexpected argument " + std::string(flag));
        }
        const auto depthwise = depthwise_flag.value_or(DepthwiseKernel::ssm);
        const auto attention = attention_flag.value_or(AttentionKernel::materialized);
        const bool scheduled = scheduled_flag.value_or(true);
        require(!verify_repeats || benchmark, "--verify-repeats requires --benchmark");
        require(!output_only || (wav && output && !verify_repeats),
                "--output-only requires --wav and --export-output without --verify-repeats");
        using Clock = std::chrono::steady_clock;
        const auto elapsed_ms = [](Clock::time_point from) {
            return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
        };
        const auto load_start = Clock::now();
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_from_file(argv[1], {true, nullptr}),
                                                                  gguf_free);
        require(model && value(model.get(), "general.architecture") == "tinyasr",
                "expected full TinyASR encoder weights");
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_cpu_init(), ggml_backend_free);
        require(backend != nullptr, "could not initialize CPU backend");
        constexpr int threads = 2;
        ggml_backend_cpu_set_n_threads(backend.get(), threads);
        core_gguf::WeightLoad weights;
        const auto free_weights = [](core_gguf::WeightLoad* loaded) { core_gguf::free_weights(*loaded); };
        const std::unique_ptr<core_gguf::WeightLoad, decltype(free_weights)> weight_owner(&weights, free_weights);
        require(core_gguf::load_weights(argv[1], backend.get(), "TinyASR encoder", weights),
                "could not load TinyASR encoder weights");
        const double load_ms = elapsed_ms(load_start);
        const auto family = value(model.get(), "tinyasr.encoder_type");
        require(family == "zipformer" || family == "zapformer", "unsupported TinyASR encoder");
        const bool zapformer = family == "zapformer";
        require(attention != AttentionKernel::flash || (zapformer && scheduled),
                "--attention=flash requires the Zapformer CPU scheduler path");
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
        const size_t graph_size = 2048 * static_cast<size_t>(layers);
        constexpr size_t arena_size = 1536ull * 1024 * 1024;
        const size_t metadata_size =
            2 * graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(
            ggml_init({scheduled ? metadata_size : arena_size, nullptr, scheduled}), ggml_free);
        require(graph != nullptr, "could not allocate the encoder diagnostic");
        const auto find = [&](const std::string& name) { return ggml_get_tensor(weights.ctx, name.c_str()); };
        ggml_tensor* input = nullptr;
        ggml_tensor* graph_input = nullptr;
        std::vector<float> fbank;
        if (wav) {
            const auto* expected_mel = ggml_get_tensor(metadata.get(), "mel_spectrogram");
            require(expected_mel && expected_mel->ne[0] == 80 && expected_mel->ne[1] >= 9 &&
                        expected_mel->ne[1] <= 1500 && expected_mel->ne[2] == 1 && expected_mel->ne[3] == 1,
                    "invalid reference fbank shape");
            const auto language = reference.get_f32("language_id");
            const auto languages = config(model.get(), "n_langs", 16);
            require(language.first && language.second == 1 && std::isfinite(*language.first) &&
                        *language.first >= 0.0f && *language.first < languages && std::floor(*language.first) == *language.first,
                    "invalid reference language ID");
            fbank = tinyasr_wav_fbank(wav, expected_mel->ne[1]);
            graph_input = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, 80, expected_mel->ne[1]);
            input = core_tinyasr::build_frontend(graph.get(), graph_input, find, zapformer,
                                                 static_cast<unsigned>(*language.first), languages).stages.back();
            require(std::equal(std::begin(expected_input->ne), std::end(expected_input->ne), input->ne) &&
                        ggml_is_contiguous(input),
                    "native frontend output has a different encoder input shape");
            if (!output_only)
                ggml_set_output(input);
        } else {
            graph_input = input =
                ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, expected_input->ne[0], expected_input->ne[1]);
        }
        ggml_set_input(graph_input);
        std::vector<std::pair<ggml_tensor*, std::vector<float>>> position_inputs;
        const auto positions = [&](int64_t frames, int width) {
            auto values = zapformer ? core_tinyasr::zapformer_relative_encoding(frames)
                                    : core_tinyasr::zipformer_relative_encoding(frames, width);
            auto* tensor = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, width, 2 * frames - 1);
            ggml_set_input(tensor);
            position_inputs.emplace_back(tensor, std::move(values));
            return tensor;
        };
        std::vector<ggml_tensor*> encoder_layers;
        ggml_tensor* encoder_output = nullptr;
        if (zapformer) {
            const bool has_output_ds = gguf_find_key(model.get(), "tinyasr.output_downsampling_factor") >= 0;
            const auto output_ds = has_output_ds ? config(model.get(), "output_downsampling_factor", 16) : 2;
            const auto zap_positions = [&](int64_t frames) { return positions(frames, position_width); };
            auto encoder = core_tinyasr::build_zapformer_encoder(graph.get(), input, find, zap_stacks, output_ds,
                                                                 zap_positions, depthwise, attention);
            encoder_layers = std::move(encoder.layers);
            encoder_output = encoder.output;
        } else {
            auto encoder =
                core_tinyasr::build_zipformer_encoder(graph.get(), input, find, zip_stacks, positions, depthwise,
                                                      attention == AttentionKernel::fused_softmax);
            encoder_layers = std::move(encoder.layers);
            encoder_output = encoder.output;
        }
        auto* operations = ggml_new_graph_custom(graph.get(), graph_size, false);
        const auto stage_name = [layers](int i) {
            return i == layers ? std::string("encoder_output") : "encoder_layer_" + std::to_string(i);
        };
        const auto tensor = [&](int i) { return i == layers ? encoder_output : encoder_layers.at(i); };
        for (int i = output_only ? layers : 0; i <= layers; ++i) {
            const auto name = stage_name(i);
            auto* actual = tensor(i);
            const auto* expected = ggml_get_tensor(metadata.get(), name.c_str());
            require(expected && std::equal(std::begin(expected->ne), std::end(expected->ne), actual->ne) &&
                        ggml_is_contiguous(actual),
                    "encoder stage shape or layout mismatch: " + name);
            ggml_set_output(actual);
            if (actual->view_src)
                ggml_set_output(actual->view_src);
            ggml_build_forward_expand(operations, actual);
        }

        // Keep weights on the CPU backend and reuse only the scheduled activation buffer.
        std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> scheduler(nullptr,
                                                                                          ggml_backend_sched_free);
        ggml_cplan plan = {};
        size_t sched_bytes = 0;
        if (scheduled) {
            auto* cpu = backend.get();
            scheduler.reset(ggml_backend_sched_new(&cpu, nullptr, 1, graph_size, false, false));
            require(scheduler != nullptr && ggml_backend_sched_alloc_graph(scheduler.get(), operations),
                    "could not schedule encoder graph");
            sched_bytes = ggml_backend_sched_get_buffer_size(scheduler.get(), cpu);
        } else {
            plan = ggml_graph_plan(operations, threads, nullptr);
            if (plan.work_size)
                plan.work_data = static_cast<uint8_t*>(ggml_new_buffer(graph.get(), plan.work_size));
        }
        if (benchmark) {
            const size_t ctx_bytes = ggml_used_mem(graph.get());
            std::printf("timing load_ms=%.6f build_ms=%.6f graph_bytes=%zu nodes=%d ctx_bytes=%zu sched_bytes=%zu\n",
                        load_ms, elapsed_ms(build_start), ctx_bytes + sched_bytes, ggml_graph_n_nodes(operations),
                        ctx_bytes, sched_bytes);
            if (depthwise == DepthwiseKernel::cpu)
                std::printf("depthwise_frame %s\n", core_cpu_depthwise::frame_kernel_name());
        }
        std::vector<float> readback;
        const auto read = [&](const ggml_tensor* actual) {
            if (scheduled) {
                readback.resize(ggml_nelements(actual));
                ggml_backend_tensor_get(actual, readback.data(), 0, ggml_nbytes(actual));
                return static_cast<const float*>(readback.data());
            }
            return static_cast<const float*>(actual->data);
        };
        const auto compare_tensor = [&](const std::string& name, const ggml_tensor* actual) {
            const auto count = static_cast<size_t>(ggml_nelements(actual));
            const auto report = reference.compare(name, read(actual), count, crispasr_diff::Ref::COS_FIRST_DIM);
            require(report.found && report.n_nonfinite == 0 && report.n_elem == count,
                    "invalid encoder comparison " + name);
            std::printf("%s %zu max_abs=%.8g rms=%.8g cos_min=%.8g cos_mean=%.8g norm_ratio=%.8g\n", name.c_str(),
                        report.n_elem, report.max_abs, report.rms, report.cos_min, report.cos_mean, report.norm_ratio);
        };
        const auto compare = [&] {
            if (wav)
                compare_tensor("encoder_input", input);
            for (int i = 0; i <= layers; ++i)
                compare_tensor(stage_name(i), tensor(i));
        };
        const auto set_input = [&](ggml_tensor* dst, const float* values) {
            if (scheduled)
                ggml_backend_tensor_set(dst, values, 0, ggml_nbytes(dst));
            else
                std::memcpy(dst->data, values, ggml_nbytes(dst));
        };
        for (int run = 0; run < (benchmark ? 4 : 1); ++run) {
            // The scheduler can reuse the storage of inputs after their final use.
            set_input(graph_input, wav ? fbank.data() : source.first);
            for (const auto& entry : position_inputs)
                set_input(entry.first, entry.second.data());
            const auto compute_start = Clock::now();
            const auto status = scheduled ? ggml_backend_sched_graph_compute(scheduler.get(), operations)
                                          : ggml_graph_compute(operations, &plan);
            require(status == GGML_STATUS_SUCCESS, "encoder compute failed");
            if (benchmark)
                std::printf("timing run=%d compute_ms=%.6f\n", run, elapsed_ms(compute_start));
            if (verify_repeats) {
                std::printf("verification run=%d\n", run);
                compare();
            }
        }
        if (!verify_repeats && !output_only)
            compare();
        if (output) {
            std::unique_ptr<gguf_context, decltype(&gguf_free)> captured(gguf_init_empty(), gguf_free);
            require(captured != nullptr, "could not allocate native encoder output metadata");
            for (const char* key : {"crispasr.ref.tinyasr_language", "crispasr.ref.tinyasr_source_sha256",
                                    "crispasr.ref.tinyasr_revision"})
                gguf_set_val_str(captured.get(), key, value(file.get(), key).c_str());
            gguf_set_val_str(captured.get(), "crispasr.ref.tinyasr_encoder_input", wav ? "wav" : "reference");
            ggml_set_name(encoder_output, "encoder_output");
            gguf_add_tensor(captured.get(), encoder_output);
            gguf_set_tensor_data(captured.get(), "encoder_output", read(encoder_output));
            require(gguf_write_to_file(captured.get(), output, false), "could not write native encoder output");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TinyASR encoder: %s\n", e.what());
        return 1;
    }
}
