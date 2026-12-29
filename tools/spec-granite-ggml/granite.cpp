// SPDX-License-Identifier: MIT
// Qualification-only implementation of IBM GraniteSpeech5ForCTC (470M).
// Single sequence, Q8_0, CPU. No dependency on the external reference runtime.
#include "granite.h"
#include "decode.h"
#include "depthwise.h"
#include "frontend.h"

#include "core/gguf_loader.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using Tensor = ggml_tensor*;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Arena = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;
constexpr int hidden = 1024, heads = 8, dim = 128, window = 128, vocab = 16384;
constexpr size_t nodes = 4096;

struct Model {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file{nullptr, gguf_free};
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu{nullptr, ggml_backend_free};
    // gallocr may reuse a previous reservation based on graph sizes, not
    // output flags or topology. Keep one bounded timed reservation per
    // layout and invalidate it on shape changes. Inspection is isolated.
    Arena timed_arenas[4] = {{nullptr, ggml_gallocr_free}, {nullptr, ggml_gallocr_free},
                             {nullptr, ggml_gallocr_free}, {nullptr, ggml_gallocr_free}};
    int timed_frames = 0;
    struct Weights {
        core_gguf::WeightLoad load;
        ~Weights() { core_gguf::free_weights(load); }
    } weights;
    int repacked = 0;
    int threads;
    std::string result;

    Model(const char* path, int n) : threads(n) {
        if (!path || n < 1 || n > 64 || std::ifstream(path, std::ios::binary | std::ios::ate).tellg() != 505663136)
            throw std::invalid_argument("expected the pinned multilingual Q8_0 model and 1..64 threads");
        file.reset(core_gguf::open_metadata(path));
        if (!file || gguf_get_n_tensors(file.get()) != 520)
            throw std::runtime_error("invalid Granite GGUF");
        auto key = gguf_find_key(file.get(), "general.architecture");
        if (key < 0 || gguf_get_kv_type(file.get(), key) != GGUF_TYPE_STRING ||
            std::strcmp(gguf_get_val_str(file.get(), key), "granite_speech5_ctc") != 0)
            throw std::runtime_error("wrong architecture");
        cpu.reset(ggml_backend_cpu_init());
        if (!cpu)
            throw std::runtime_error("CPU initialization failed");
        ggml_backend_cpu_set_n_threads(cpu.get(), n);
        // Only 2-D linear operands are safe to repack. In particular Shaw's
        // Q8 table is read by get_rows and must retain its original layout.
        auto linear_only = [](const char* name, void*) {
            const std::string key(name);
            if (key == "enc.input_linear.weight" || key == "enc.ctc_proj.weight" || key == "enc.ctc_bypass.weight")
                return true;
            if (key.rfind("enc.blocks.", 0) != 0)
                return false;
            for (const char* suffix : {".linear1.weight", ".linear2.weight", ".attn.q.weight", ".attn.kv.weight",
                                       ".attn.out.weight", ".conv.pointwise1.weight", ".conv.pointwise2.weight"}) {
                const size_t n = std::strlen(suffix);
                if (key.size() >= n && key.compare(key.size() - n, n, suffix) == 0)
                    return true;
            }
            return false;
        };
        if (!core_gguf::load_weights_repack(path, cpu.get(), linear_only, nullptr, "granite5", weights.load, &repacked))
            throw std::runtime_error("Granite weights failed to load");
    }

    Tensor get(const std::string& name, int a, int b = 1, int c = 1, ggml_type type = GGML_TYPE_F32) const {
        auto it = weights.load.tensors.find(name);
        auto* t = it == weights.load.tensors.end() ? nullptr : it->second;
        if (!t || !t->data || t->type != type || t->ne[0] != a || t->ne[1] != b || t->ne[2] != c || t->ne[3] != 1)
            throw std::runtime_error("missing or incompatible tensor " + name);
        return t;
    }
};

struct Encoder {
    Model& model;
    Context meta{ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true}),
                 ggml_free};
    ggml_context* ctx = meta.get();
    std::vector<std::pair<int, Tensor>> distance_tables;
    std::vector<std::pair<Tensor, int>> masks;
    std::vector<std::pair<std::string, Tensor>> stages;
    const char* dump;
    const bool padded_attention;
    const bool direct_depthwise;

    static bool padded_attention_requested() {
        const char* value = std::getenv("CRISPASR_SPEC_GRANITE_PADDED_ATTENTION");
        return value && std::strcmp(value, "1") == 0;
    }

    static bool direct_depthwise_requested() {
        const char* value = std::getenv("CRISPASR_SPEC_GRANITE_DIRECT_DW");
        return value && std::strcmp(value, "1") == 0;
    }

    Encoder(Model& m, const char* directory)
        : model(m), dump(directory), padded_attention(padded_attention_requested()),
          direct_depthwise(direct_depthwise_requested()) {
        if (!ctx)
            throw std::bad_alloc();
    }

    void mark(const std::string& name, Tensor t) {
        if (dump) {
            ggml_set_output(t);
            stages.emplace_back(name, t);
        }
    }

    Tensor linear(const std::string& name, Tensor x, int size, bool bias = true) {
        auto w = model.get(name + ".weight", x->ne[0], size, 1, GGML_TYPE_Q8_0);
        auto y = ggml_mul_mat(ctx, w, x);
        return bias ? ggml_add(ctx, y, model.get(name + ".bias", size)) : y;
    }

    Tensor norm(const std::string& name, Tensor x) {
        auto y = ggml_norm(ctx, x, 1e-5f);
        y = ggml_mul(ctx, y, model.get(name + ".weight", hidden));
        return ggml_add(ctx, y, model.get(name + ".bias", hidden));
    }

    Tensor feed_forward(const std::string& block, const std::string& half, Tensor x) {
        auto y = norm(block + "norm_" + half, x);
        y = ggml_silu(ctx, linear(block + half + ".linear1", y, 4096));
        y = linear(block + half + ".linear2", y, hidden);
        return ggml_add(ctx, x, ggml_scale(ctx, y, 0.5f));
    }

    Tensor distances(int width) {
        for (auto [w, table] : distance_tables)
            if (w == width) return table;
        auto table = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, width * width);
        ggml_set_input(table);
        distance_tables.emplace_back(width, table);
        return table;
    }

    // Compute a batch of equal-width local windows. q/kv are channel-major
    // projections over real frames; offset selects the first window. Shaw's
    // position difference is unchanged by removing the masked tail padding.
    Tensor attention_windows(Tensor q, Tensor kv, Tensor table, int offset, int width, int groups) {
        auto split = [&](Tensor t, size_t channel_offset) {
            auto a = ggml_view_4d(ctx, t, dim, heads, width, groups, dim * sizeof(float), t->nb[1],
                                  width * t->nb[1], offset * t->nb[1] + channel_offset);
            return ggml_permute(ctx, a, 0, 2, 1, 3);
        };
        auto scores = ggml_mul_mat(ctx, split(kv, 0), split(q, 0));
        auto relative = ggml_reshape_3d(ctx, ggml_get_rows(ctx, table, distances(width)), dim, width, width);
        auto queries = ggml_view_4d(ctx, q, dim, heads, width, groups, dim * sizeof(float), q->nb[1],
                                    width * q->nb[1], offset * q->nb[1]);
        queries = ggml_cont_3d(ctx, ggml_permute(ctx, queries, 0, 1, 3, 2), dim, heads * groups, width);
        auto bias = ggml_mul_mat(ctx, relative, queries);
        bias = ggml_reshape_4d(ctx, bias, width, heads, groups, width);
        bias = ggml_permute(ctx, bias, 0, 2, 3, 1);
        scores = ggml_scale(ctx, ggml_add(ctx, scores, bias), 1.0f / std::sqrt(float(dim)));
        auto values = ggml_cont(ctx, ggml_transpose(ctx, split(kv, hidden * sizeof(float))));
        auto mix = ggml_mul_mat(ctx, values, ggml_soft_max(ctx, scores));
        return ggml_cont_2d(ctx, ggml_permute(ctx, mix, 0, 2, 1, 3), hidden, width * groups);
    }

    Tensor attention(const std::string& block, Tensor x) {
        const int frames = x->ne[1];
        if (padded_attention || frames % window == 0)
            return attention_padded(block, x);
        const auto prefix = block + "attn.";
        auto y = norm(block + "norm_attn", x);
        auto q = linear(prefix + "q", y, hidden, false);
        auto kv = linear(prefix + "kv", y, 2 * hidden, false);
        auto table = model.get(prefix + "rel_pos_emb.weight", dim, 1025, 1, GGML_TYPE_Q8_0);
        const int full = frames / window, tail = frames % window;
        auto mix = attention_windows(q, kv, table, full * window, tail, 1);
        if (full) {
            auto first = attention_windows(q, kv, table, 0, window, full);
            mix = ggml_concat(ctx, first, mix, 1);
        }
        return ggml_add(ctx, x, linear(prefix + "out", mix, hidden));
    }

    Tensor attention_padded(const std::string& block, Tensor x) {
        const int frames = x->ne[1];
        const int groups = (frames + window - 1) / window;
        const int padded = groups * window;
        auto y = norm(block + "norm_attn", x);
        if (padded != frames)
            y = ggml_pad(ctx, y, 0, padded - frames, 0, 0);
        const auto prefix = block + "attn.";
        auto q = linear(prefix + "q", y, hidden, false);
        auto kv = linear(prefix + "kv", y, 2 * hidden, false);
        // Each 128-frame group has its own eight attention heads. KV is
        // concatenated on channels, so the two views share the time stride.
        auto split = [&](Tensor t, size_t offset) {
            auto a = ggml_view_4d(ctx, t, dim, heads, window, groups, dim * sizeof(float), t->nb[1],
                                  window * t->nb[1], offset);
            return ggml_permute(ctx, a, 0, 2, 1, 3);
        };
        auto scores = ggml_mul_mat(ctx, split(kv, 0), split(q, 0));

        // Shaw bias q[t,h] dot E[t-s]. Gather a single [dim,key,query]
        // table for all groups, then batch heads and groups for each query.
        auto table = model.get(prefix + "rel_pos_emb.weight", dim, 1025, 1, GGML_TYPE_Q8_0);
        auto relative = ggml_reshape_3d(ctx, ggml_get_rows(ctx, table, distances(window)), dim, window, window);
        auto queries = ggml_reshape_4d(ctx, q, dim, heads, window, groups);
        queries = ggml_cont_3d(ctx, ggml_permute(ctx, queries, 0, 1, 3, 2), dim, heads * groups, window);
        auto bias = ggml_mul_mat(ctx, relative, queries);
        bias = ggml_reshape_4d(ctx, bias, window, heads, groups, window);
        bias = ggml_permute(ctx, bias, 0, 2, 3, 1);
        scores = ggml_scale(ctx, ggml_add(ctx, scores, bias), 1.0f / std::sqrt(float(dim)));
        if (frames != padded) {
            if (masks.empty() || masks.back().second != frames) {
                auto mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, window, 1, 1, groups);
                ggml_set_input(mask);
                masks.emplace_back(mask, frames);
            }
            scores = ggml_add(ctx, scores, masks.back().first);
        }
        auto values = ggml_cont(ctx, ggml_transpose(ctx, split(kv, hidden * sizeof(float))));
        auto mix = ggml_mul_mat(ctx, values, ggml_soft_max(ctx, scores));
        mix = ggml_cont_2d(ctx, ggml_permute(ctx, mix, 0, 2, 1, 3), hidden, padded);
        auto valid = ggml_view_2d(ctx, mix, hidden, frames, mix->nb[1], 0);
        return ggml_add(ctx, x, linear(prefix + "out", valid, hidden));
    }

    Tensor convolution(const std::string& block, Tensor x, int stride) {
        constexpr int channels = 2048;
        const auto prefix = block + "conv.";
        const int frames = x->ne[1], out_frames = frames / stride;
        auto up = linear(prefix + "pointwise1", norm(block + "norm_conv", x), 2 * channels);
        auto signal = ggml_view_2d(ctx, up, channels, frames, up->nb[1], 0);
        auto gate = ggml_view_2d(ctx, up, channels, frames, up->nb[1], channels * sizeof(float));
        auto glu = ggml_mul(ctx, ggml_cont(ctx, signal), ggml_sigmoid(ctx, ggml_cont(ctx, gate)));
        auto kernel = model.get(prefix + "depthwise.weight", 7, 1, channels);
        auto conv = granite5::depthwise(ctx, kernel, glu, stride, direct_depthwise);
        auto bn = [&](const char* suffix) { return model.get(prefix + "bn." + suffix, channels); };
        auto sigma = ggml_sqrt(ctx, ggml_add(ctx, bn("running_var"), epsilon));
        auto scale = ggml_div(ctx, bn("weight"), sigma);
        auto shift = ggml_sub(ctx, bn("bias"), ggml_mul(ctx, bn("running_mean"), scale));
        conv = ggml_add(ctx, ggml_mul(ctx, conv, scale), shift);
        conv = linear(prefix + "pointwise2", ggml_silu(ctx, conv), hidden);
        if (stride == 2) {
            auto pairs = [&](int i) { return ggml_view_2d(ctx, x, hidden, out_frames, 2 * x->nb[1], i * x->nb[1]); };
            x = ggml_scale(ctx, ggml_add(ctx, pairs(0), pairs(1)), 0.5f);
        }
        return ggml_add(ctx, x, conv);
    }

    Tensor epsilon = nullptr;
    std::string run(const std::vector<float>& features) {
        epsilon = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_set_input(epsilon);
        auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 320, features.size() / 320);
        ggml_set_input(input);
        mark("mel.in", input);
        auto x = linear("enc.input_linear", input, hidden);
        mark("enc.input_linear.out", x);
        for (int i = 0; i < 16; ++i) {
            const auto block = "enc.blocks." + std::to_string(i) + ".";
            const auto stage = "enc.block." + std::to_string(i) + ".";
            x = feed_forward(block, "ff1", x);
            mark(stage + "post_ff1", x);
            x = attention(block, x);
            mark(stage + "post_attn", x);
            x = convolution(block, x, i < 2 ? 2 : 1);
            mark(stage + "post_conv", x);
            x = norm(block + "norm_out", feed_forward(block, "ff2", x));
            mark(stage + "out", x);
            if (i == 7) {
                auto mid = linear("enc.ctc_proj", x, vocab);
                mark("enc.ctc.mid_logits", mid);
                auto injection = linear("enc.ctc_bypass", ggml_soft_max(ctx, mid), hidden);
                mark("enc.ctc.mid_injection", injection);
                x = ggml_add(ctx, x, injection);
            }
        }
        auto logits = linear("enc.ctc_proj", x, vocab);
        mark("dec.ctc_logits", logits);
        auto graph = ggml_new_graph_custom(ctx, nodes, false);
        ggml_build_forward_expand(graph, logits);
        Arena inspect_arena{nullptr, ggml_gallocr_free};
        const int frames = input->ne[1], layout = (padded_attention ? 1 : 0) + (direct_depthwise ? 2 : 0);
        // Release all prior-shape reservations before a different shape's
        // inspection or timing. Never retain two shapes plus the dump arena.
        if (model.timed_frames != frames) {
            for (auto& cached : model.timed_arenas) cached.reset();
            model.timed_frames = frames;
        }
        ggml_gallocr* allocator;
        if (dump) {
            inspect_arena.reset(ggml_gallocr_new(ggml_backend_cpu_buffer_type()));
            allocator = inspect_arena.get();
        } else {
            auto& cached = model.timed_arenas[layout];
            if (!cached) cached.reset(ggml_gallocr_new(ggml_backend_cpu_buffer_type()));
            allocator = cached.get();
        }
        if (!allocator || !ggml_gallocr_alloc_graph(allocator, graph))
            throw std::runtime_error("graph allocation failed");
        std::memcpy(input->data, features.data(), features.size() * sizeof(float));
        *static_cast<float*>(epsilon->data) = 1e-5f;
        for (auto [width, table] : distance_tables)
            for (int t = 0; t < width; ++t)
                for (int s = 0; s < width; ++s)
                    static_cast<int32_t*>(table->data)[t * width + s] = 512 + t - s;
        for (auto [mask, frames] : masks) {
            auto data = static_cast<float*>(mask->data);
            for (int i = 0; i < ggml_nelements(mask); ++i)
                data[i] = i < frames ? 0.0f : -std::numeric_limits<float>::infinity();
        }
        if (ggml_backend_graph_compute(model.cpu.get(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Granite CPU graph failed");
        for (const auto& [name, t] : stages) {
            std::ofstream out(std::string(dump) + "/" + name + ".f32", std::ios::binary);
            if (!out.write(static_cast<const char*>(t->data), ggml_nbytes(t)) || !out.flush())
                throw std::runtime_error("cannot write " + name);
        }
        return granite5::decode(model.file.get(), static_cast<float*>(logits->data), logits->ne[1]);
    }
};

std::string infer(Model& m, const float* pcm, int n, const char* dump) {
    if (!pcm || n < 1120 || n > 35 * 16000)
        throw std::invalid_argument("expected short 16 kHz PCM");
    auto filters = static_cast<float*>(m.get("frontend.mel_filterbank", 257, 80)->data);
    auto win = static_cast<float*>(m.get("frontend.window", 400)->data);
    auto features = granite5::frontend({pcm, pcm + n}, filters, win, m.threads);
    return Encoder(m, dump).run(features);
}
} // namespace

extern "C" void* granite5_open(const char* path, int threads) {
    try {
        return new Model(path, threads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "granite5_open: %s\n", e.what());
        return nullptr;
    }
}

extern "C" int granite5_repacked(void* handle) {
    return handle ? static_cast<Model*>(handle)->repacked : -1;
}

extern "C" void granite5_close(void* handle) {
    delete static_cast<Model*>(handle);
}

extern "C" const char* granite5_inspect(void* handle, const float* pcm, int count, const char* dump) {
    if (!handle)
        return nullptr;
    try {
        auto& m = *static_cast<Model*>(handle);
        m.result = infer(m, pcm, count, dump);
        return m.result.c_str();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "granite5_transcribe: %s\n", e.what());
        return nullptr;
    }
}

extern "C" const char* granite5_transcribe(void* handle, const float* pcm, int count) {
    return granite5_inspect(handle, pcm, count, nullptr);
}
