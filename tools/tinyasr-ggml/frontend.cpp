#include "core/kaldi_fbank.h"
#include "core/tinyasr_frontend.h"
#include "core/wav_reader.h"
#include "crispasr_diff.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>
#include <vector>

namespace {

void require(bool ok, const std::string& why) {
    if (!ok)
        throw std::runtime_error(why);
}

} // namespace

int main(int argc, char** argv) {
    try {
        require(argc >= 3, "usage: tinyasr-frontend-diff model.gguf reference.gguf [--wav audio.wav] "
                           "[--conv-f16 | --f16-kernel {conv0,conv1,conv2,convnext}]");
        const char* wav = nullptr;
        std::bitset<4> round_weights;
        constexpr std::array<std::string_view, 4> kernels = {"conv0", "conv1", "conv2", "convnext"};
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--wav" && !wav && i + 1 < argc)
                wav = argv[++i];
            else if (flag == "--conv-f16" && round_weights.none())
                round_weights.set();
            else if (flag == "--f16-kernel" && i + 1 < argc) {
                const auto kernel = std::find(kernels.begin(), kernels.end(), argv[++i]);
                require(kernel != kernels.end(), "unknown F16 kernel");
                const auto index = static_cast<size_t>(kernel - kernels.begin());
                require(!round_weights.test(index), "kernel already selected for F16");
                round_weights.set(index);
            } else
                throw std::invalid_argument("invalid argument: " + flag);
        }
        ggml_context* raw_weights = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> model(gguf_init_from_file(argv[1], {false, &raw_weights}),
                                                                  gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> weights(raw_weights, ggml_free);
        require(model && weights, "could not load TinyASR model");
        const auto arch = gguf_find_key(model.get(), "general.architecture");
        const auto family = gguf_find_key(model.get(), "tinyasr.encoder_type");
        const auto language_count = gguf_find_key(model.get(), "tinyasr.n_langs");
        require(arch >= 0 && gguf_get_kv_type(model.get(), arch) == GGUF_TYPE_STRING &&
                    std::strcmp(gguf_get_val_str(model.get(), arch), "tinyasr") == 0 && family >= 0 &&
                    gguf_get_kv_type(model.get(), family) == GGUF_TYPE_STRING && language_count >= 0 &&
                    gguf_get_kv_type(model.get(), language_count) == GGUF_TYPE_UINT32,
                "unexpected model architecture metadata");
        const std::string type = gguf_get_val_str(model.get(), family);
        require(type == "zipformer" || type == "zapformer", "unsupported TinyASR encoder");
        const auto languages = gguf_get_val_u32(model.get(), language_count);

        crispasr_diff::Ref reference;
        require(reference.load(argv[2]), "could not load TinyASR reference");
        ggml_context* raw_metadata = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> reference_file(
            gguf_init_from_file(argv[2], {true, &raw_metadata}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> metadata(raw_metadata, ggml_free);
        require(reference_file && metadata, "could not load exact reference dimensions");
        const auto tensor_dimensions = [&](const char* name) {
            const auto* tensor = ggml_get_tensor(metadata.get(), name);
            require(tensor != nullptr, std::string("missing reference stage: ") + name);
            std::array<int64_t, 4> shape{};
            std::copy(std::begin(tensor->ne), std::end(tensor->ne), shape.begin());
            return shape;
        };
        const auto shape = tensor_dimensions("mel_spectrogram");
        const auto mel = reference.get_f32("mel_spectrogram");
        const auto language = reference.get_f32("language_id");
        require(shape[0] == 80 && shape[1] >= 9 && shape[1] <= 1500 && shape[2] == 1 && shape[3] == 1 && mel.first &&
                    mel.second == static_cast<size_t>(shape[0] * shape[1]),
                "expected one bounded fbank clip in the reference");
        require(language.first && language.second == 1 && std::isfinite(*language.first) && *language.first >= 0.0f &&
                    *language.first < languages && std::floor(*language.first) == *language.first,
                "invalid reference language ID");

        std::unique_ptr<ggml_context, decltype(&ggml_free)> graph(ggml_init({512u * 1024u * 1024u, nullptr, false}),
                                                                  ggml_free);
        require(graph != nullptr, "could not allocate frontend graph");
        auto* input = ggml_new_tensor_2d(graph.get(), GGML_TYPE_F32, shape[0], shape[1]);
        if (wav) {
            std::vector<float> pcm;
            int sample_rate = 0;
            require(crispasr::core::read_wav_mono_pcm16(wav, pcm, sample_rate) && sample_rate == 16000 &&
                        !pcm.empty() && pcm.size() <= static_cast<size_t>(shape[1]) * 160 + 79,
                    "expected a bounded 16 kHz PCM16 WAV");
            core_kaldi::FbankParams params;
            params.high_freq = -400.0f;
            params.snip_edges = false;
            int frames = 0;
            const auto features = core_kaldi::compute_fbank(pcm.data(), static_cast<int>(pcm.size()), params, frames);
            require(frames == shape[1] && features.size() == mel.second, "WAV does not match reference frame count");
            std::memcpy(input->data, features.data(), ggml_nbytes(input));
        } else {
            std::memcpy(input->data, mel.first, ggml_nbytes(input));
        }
        const auto find = [&](const std::string& name) { return ggml_get_tensor(weights.get(), name.c_str()); };
        const auto frontend =
            core_tinyasr::build_frontend(graph.get(), input, find, type == "zapformer",
                                         static_cast<unsigned>(*language.first), languages, round_weights);
        const std::array<const char*, 7> names = {"conv0",      "conv1", "conv2",        "convnext",
                                                  "projection", "embed", "encoder_input"};
        auto* operations = ggml_new_graph(graph.get());
        for (size_t i = 0; i < names.size(); ++i) {
            const auto expected = tensor_dimensions(names[i]);
            auto* stage = frontend.stages[i];
            require(std::equal(expected.begin(), expected.end(), stage->ne) && ggml_is_contiguous(stage),
                    std::string("stage shape or layout mismatch: ") + names[i]);
            ggml_set_output(stage);
            ggml_build_forward_expand(operations, stage);
        }
        require(ggml_graph_compute_with_ctx(graph.get(), operations, 2) == GGML_STATUS_SUCCESS, "graph compute failed");
        const auto compare = [&](const char* name, ggml_tensor* stage) {
            const auto report = reference.compare(name, static_cast<const float*>(stage->data), ggml_nelements(stage),
                                                  crispasr_diff::Ref::COS_FIRST_DIM);
            require(report.found && report.n_nonfinite == 0 && report.n_elem == (size_t)ggml_nelements(stage),
                    std::string("invalid comparison: ") + name);
            std::printf("%s %zu max_abs=%.8g rms=%.8g cos_min=%.8g cos_mean=%.8g "
                        "norm_ratio=%.8g rms_ref=%.8g rms_data=%.8g\n",
                        name, report.n_elem, report.max_abs, report.rms, report.cos_min, report.cos_mean,
                        report.norm_ratio, report.rms_ref, report.rms_data);
        };
        if (wav)
            compare("mel_spectrogram", input);
        for (size_t i = 0; i < names.size(); ++i)
            compare(names[i], frontend.stages[i]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TinyASR frontend: %s\n", e.what());
        return 1;
    }
}
