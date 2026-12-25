#include "cohere_spec_head.h"

#include "ggml-alloc.h"
#include "core/conv_channels_first.h"
#include "core/env_gate.h"
#include "core/ggml_cpu_backend.h"
#include "core/gguf_loader.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <set>
#include <utility>

namespace core_cohere_spec_head {
namespace {

constexpr char arch[] = "cohere-spec-draft";
constexpr float eps = 1e-5f;
constexpr uint32_t max_input = 4096;
constexpr uint32_t max_hidden = 2048;
constexpr uint32_t max_layers = 8;
constexpr uint32_t max_kernel = 15;
constexpr uint32_t max_vocab = 65536;
constexpr int max_frames = 1024;
constexpr size_t max_logits = 32 * 1024 * 1024;
constexpr size_t max_file_size = 512 * 1024 * 1024;
constexpr size_t max_metadata_size = 1024 * 1024;
constexpr size_t max_tensors = 4 + 5 * max_layers;
// GGML's F32 RMSNorm asserts if its squared inputs overflow. Merely checking
// that inputs/weights are finite is insufficient. The conservative magnitude
// bound, together with the dimensional caps, keeps even worst-case residual
// values below ~1.3e16 (RMS-normalized channels are <= sqrt(max_hidden)
// before their scale weights), so both squares and logits stay finite.
constexpr float max_abs = 1024.f;

bool safe_value(float x) {
    return std::isfinite(x) && std::abs(x) <= max_abs;
}

struct CloseFile {
    void operator()(FILE* f) const { std::fclose(f); }
};
using File = std::unique_ptr<FILE, CloseFile>;
using GGUF = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

bool fail(std::string& error, const std::string& msg) {
    error = msg;
    return false;
}

bool digest(const std::string& s) {
    return s.size() == 64 &&
           std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

std::string key(const char* field) {
    return std::string(arch) + "." + field;
}

bool get_u32(const gguf_context* gguf, const char* field, uint32_t& result) {
    const auto id = gguf_find_key(gguf, key(field).c_str());
    if (id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_UINT32) {
        return false;
    }
    result = gguf_get_val_u32(gguf, id);
    return true;
}

std::string get_string(const gguf_context* gguf, const std::string& name) {
    const auto id = gguf_find_key(gguf, name.c_str());
    if (id < 0 || gguf_get_kv_type(gguf, id) != GGUF_TYPE_STRING) {
        return {};
    }
    return gguf_get_val_str(gguf, id);
}

// Check the small, scalar-only v1 metadata header before calling the general
// GGUF parser. In particular, hostile counts, strings and tensor dimensions
// must not cause unbounded allocations or operations on invalid dimensions.
class Header {
public:
    explicit Header(FILE* f) : f_(f) {}
    template <class T> bool read(T& v) { return bytes(&v, sizeof(v)); }
    bool bytes(void* b, size_t n) {
        if (n > max_metadata_size - size_) {
            return false;
        }
        size_ += n;
        return std::fread(b, 1, n, f_) == n;
    }
    bool str(std::string& s) {
        uint64_t n = 0;
        if (!read(n) || n > 4096) {
            return false;
        }
        s.resize(static_cast<size_t>(n));
        return bytes(s.data(), s.size()) && s.find('\0') == std::string::npos;
    }

private:
    FILE* f_;
    size_t size_ = 0;
};

bool check_header(FILE* f, size_t file_size) {
    // The v1 exporter writes little-endian GGUF v3/F32. No native big-endian
    // conversion is implemented.
    const uint16_t endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1) {
        return false;
    }
    Header h(f);
    char magic[4];
    uint32_t version = 0;
    uint64_t tensors = 0, entries = 0;
    if (!h.bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !h.read(version) || version != 3 ||
        !h.read(tensors) || tensors < 9 || tensors > max_tensors || !h.read(entries) || entries > 128) {
        return false;
    }
    std::set<std::string> seen;
    for (uint64_t i = 0; i < entries; ++i) {
        std::string name;
        uint32_t type = 0;
        if (!h.str(name) || name.empty() || !seen.insert(name).second || !h.read(type)) {
            return false;
        }
        if (name == "general.alignment") {
            uint32_t a = 0;
            if (type != GGUF_TYPE_UINT32 || !h.read(a) || !a || a > 4096 || (a & (a - 1))) {
                return false;
            }
            continue;
        }
        if (type == GGUF_TYPE_STRING) {
            std::string value;
            if (!h.str(value)) {
                return false;
            }
            continue;
        }
        uint64_t ignored = 0;
        size_t n = 0;
        switch (type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            n = 1;
            break;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            n = 2;
            break;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            n = 4;
            break;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            n = 8;
            break;
        default:
            return false;
        }
        if (!h.bytes(&ignored, n) || (type == GGUF_TYPE_BOOL && ignored > 1)) {
            return false;
        }
    }
    seen.clear();
    for (uint64_t i = 0; i < tensors; ++i) {
        std::string name;
        uint32_t dims = 0, type = 0;
        uint64_t offset = 0, elements = 1;
        if (!h.str(name) || name.empty() || name.size() >= GGML_MAX_NAME || !seen.insert(name).second ||
            !h.read(dims) || dims < 1 || dims > 2) {
            return false;
        }
        for (uint32_t j = 0; j < dims; ++j) {
            uint64_t ne = 0;
            if (!h.read(ne) || !ne || ne > max_vocab + 1) {
                return false;
            }
            elements *= ne;
        }
        if (!h.read(type) || type != GGML_TYPE_F32 || !h.read(offset) || offset > file_size ||
            elements * sizeof(float) > file_size - offset) {
            return false;
        }
    }
    return std::fseek(f, 0, SEEK_SET) == 0;
}

ggml_tensor* linear(ggml_context* g, ggml_tensor* x, ggml_tensor* w, ggml_tensor* b) {
    return ggml_add(g, ggml_mul_mat(g, w, x), b);
}

} // namespace

struct Model::Impl {
    struct Layer {
        ggml_tensor* norm = nullptr;
        ggml_tensor* dw = nullptr;
        ggml_tensor* dw_bias = nullptr;
        ggml_tensor* pw = nullptr;
        ggml_tensor* pw_bias = nullptr;
    };
    ggml_backend_t backend = nullptr;
    Context weights{nullptr, ggml_free};
    ggml_backend_buffer_t buffer = nullptr;
    uint32_t input = 0, hidden = 0, kernel = 0, vocab = 0;
    ggml_tensor* input_w = nullptr;
    ggml_tensor* input_b = nullptr;
    ggml_tensor* output_w = nullptr;
    ggml_tensor* output_b = nullptr;
    std::vector<Layer> layers;
    std::string language;
    std::vector<int32_t> row_ids;
    // Packed Q8_0 output layer for drafting: output_w's active rows, padded with
    // rows that never win. Null when this CPU has no packed kernel for it.
    ggml_tensor* fast_w = nullptr;
    ggml_tensor* fast_b = nullptr;
    Context fast_bias{nullptr, ggml_free};
    ggml_backend_buffer_t fast_bias_buffer = nullptr;
    ggml_context* fast_ctx = nullptr;
    ggml_backend_buffer_t fast_buffer = nullptr;

    void quantize_output() {
        const int64_t active = row_ids.empty() ? output_w->ne[1] : int64_t(row_ids.size());
        const int64_t rows = (active + 31) / 32 * 32; // AMX and the 4- and 8-row kernels
        if (core_env::explicitly_off("CRISPASR_COHERE_V2_SPEC_HEAD_Q8") || hidden % 32 != 0 ||
            !core_gguf::repack_buft_accepts(GGML_TYPE_Q8_0, hidden, rows, /*amx=*/true))
            return;
        std::vector<float> w(size_t(rows) * hidden), b(size_t(rows), -max_abs);
        ggml_backend_tensor_get(output_w, w.data(), 0, size_t(active) * hidden * sizeof(float));
        ggml_backend_tensor_get(output_b, b.data(), 0, size_t(active) * sizeof(float));
        Context plain(ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free);
        fast_bias.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!plain || !fast_bias)
            return;
        auto* q = ggml_new_tensor_2d(plain.get(), GGML_TYPE_Q8_0, hidden, rows);
        auto* bias = ggml_new_tensor_1d(fast_bias.get(), GGML_TYPE_F32, rows);
        ggml_backend_buffer_t q_buffer = ggml_backend_alloc_ctx_tensors(plain.get(), backend);
        fast_bias_buffer = ggml_backend_alloc_ctx_tensors(fast_bias.get(), backend);
        if (q_buffer && fast_bias_buffer) {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, w.data(), q->data, 0, rows, hidden, nullptr);
            ggml_backend_tensor_set(bias, b.data(), 0, ggml_nbytes(bias));
            fast_w = core_gguf::packed_copy(q, backend, /*prefer_amx=*/true, fast_ctx, fast_buffer);
            fast_b = bias;
        }
        if (q_buffer)
            ggml_backend_buffer_free(q_buffer);
    }

    // Compact training exports a standard full-vocabulary v1 head. Skip only
    // rows proven to have a constant -1024 logit. Preserve the first sentinel
    // in the original order for exact argmax ties, even for extreme inputs.
    void pack_output() {
        std::vector<float> bias(vocab + 1);
        ggml_backend_tensor_get(output_b, bias.data(), 0, bias.size() * sizeof(float));
        if (std::count(bias.begin(), bias.end(), -max_abs) < 2)
            return;
        std::vector<float> row(hidden);
        const size_t bytes = hidden * sizeof(float);
        bool seen = false;
        for (size_t i = 0; i < bias.size(); ++i) {
            ggml_backend_tensor_get(output_w, row.data(), i * bytes, bytes);
            if (bias[i] == -max_abs && std::all_of(row.begin(), row.end(), [](float x) { return x == 0; })) {
                if (seen)
                    continue;
                seen = true;
            }
            // Write strictly behind the input cursor in privately owned CPU storage.
            if (row_ids.size() < i) {
                ggml_backend_tensor_set(output_w, row.data(), row_ids.size() * bytes, bytes);
                ggml_backend_tensor_set(output_b, &bias[i], row_ids.size() * sizeof(float), sizeof(float));
            }
            row_ids.push_back(int32_t(i));
        }
        if (row_ids.size() == bias.size())
            row_ids.clear();
    }

    ~Impl() {
        if (fast_buffer) {
            ggml_backend_buffer_free(fast_buffer);
        }
        if (fast_ctx) {
            ggml_free(fast_ctx);
        }
        if (fast_bias_buffer) {
            ggml_backend_buffer_free(fast_bias_buffer);
        }
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
    }
};

Model::Model() = default;
Model::~Model() = default;
bool Model::ready() const {
    return bool(impl_);
}
bool Model::supports(const std::string& language) const {
    return impl_ && impl_->language == language;
}
void Model::reset() {
    impl_.reset();
}

bool Model::load(const char* path, ggml_backend_t cpu_backend, int input_dim, int vocab_size,
                 const std::string& teacher_sha256, const std::string& tokenizer_sha256, std::string& error) {
    reset();
    error.clear();
    try {
        if (!path || !*path || !core_cpu_backend::is_cpu(cpu_backend)) {
            return fail(error, "draft head requires a file and CPU backend");
        }
        if (input_dim < 1 || uint32_t(input_dim) > max_input || vocab_size < 1 || uint32_t(vocab_size) > max_vocab ||
            !digest(teacher_sha256) || !digest(tokenizer_sha256)) {
            return fail(error, "invalid teacher dimensions or identity");
        }
        File file(std::fopen(path, "rb"));
        if (!file || std::fseek(file.get(), 0, SEEK_END) != 0) {
            return fail(error, "cannot open draft head");
        }
        const long end = std::ftell(file.get());
        if (end < 24 || static_cast<unsigned long>(end) > max_file_size || std::fseek(file.get(), 0, SEEK_SET) != 0 ||
            !check_header(file.get(), size_t(end))) {
            return fail(error, "invalid or oversized v1 draft GGUF header");
        }
        GGUF meta(gguf_init_from_file_ptr(file.get(), {true, nullptr}), gguf_free);
        if (!meta || gguf_get_version(meta.get()) != 3) {
            return fail(error, "cannot parse draft GGUF v3");
        }
        const auto* gguf = meta.get();
        const auto language = get_string(gguf, key("language"));
        if (get_string(gguf, "general.architecture") != arch || get_string(gguf, key("tap")) != "final_norm" ||
            (language != "en" && language != "de") || get_string(gguf, key("mode")) != "verbatim") {
            return fail(error, "unsupported draft architecture, encoder tap, language or mode");
        }
        const auto license = get_string(gguf, "general.license");
        if (license != "MIT" && license != "Apache-2.0" && license != "BSD-2-Clause" && license != "BSD-3-Clause") {
            return fail(error, "unsupported/missing draft license declaration");
        }
        if (get_string(gguf, key("teacher_sha256")) != teacher_sha256 ||
            get_string(gguf, key("tokenizer_sha256")) != tokenizer_sha256 ||
            !digest(get_string(gguf, key("provenance_sha256")))) {
            return fail(error, "draft teacher/tokenizer identity mismatch or missing provenance digest");
        }

        auto m = std::make_unique<Impl>();
        m->backend = cpu_backend;
        m->language = language;
        uint32_t version = 0, layers = 0, upsample = 0, blank = 0;
        if (!get_u32(gguf, "version", version) || version != 1 || !get_u32(gguf, "input_dim", m->input) ||
            m->input != uint32_t(input_dim) || !get_u32(gguf, "hidden_dim", m->hidden) || !m->hidden ||
            m->hidden > max_hidden || !get_u32(gguf, "layers", layers) || !layers || layers > max_layers ||
            !get_u32(gguf, "kernel_size", m->kernel) || !m->kernel || m->kernel > max_kernel || m->kernel % 2 == 0 ||
            !get_u32(gguf, "upsample", upsample) || upsample != 2 || !get_u32(gguf, "vocab_size", m->vocab) ||
            m->vocab != uint32_t(vocab_size) || !get_u32(gguf, "blank_id", blank) || blank != m->vocab) {
            return fail(error, "unsupported or incompatible draft dimensions/version");
        }
        const auto eps_id = gguf_find_key(gguf, key("rms_eps").c_str());
        if (eps_id < 0 || gguf_get_kv_type(gguf, eps_id) != GGUF_TYPE_FLOAT32 ||
            gguf_get_val_f32(gguf, eps_id) != eps) {
            return fail(error, "unsupported RMS epsilon");
        }
        const size_t count = 4 + 5 * layers;
        if (gguf_get_n_tensors(gguf) != int64_t(count)) {
            return fail(error, "unexpected draft tensor count");
        }
        m->weights.reset(ggml_init({count * ggml_tensor_overhead(), nullptr, true}));
        if (!m->weights) {
            return fail(error, "cannot allocate draft tensor metadata");
        }
        const size_t file_size = size_t(end);
        const size_t base = gguf_get_data_offset(gguf);
        if (base > file_size) {
            return fail(error, "draft GGUF data offset exceeds file length");
        }

        struct Weight {
            ggml_tensor* tensor;
            size_t offset, size;
        };
        std::vector<Weight> weights;
        auto create = [&](ggml_tensor*& target, const std::string& name, int64_t ne0, int64_t ne1 = 1) {
            const auto tid = gguf_find_tensor(gguf, name.c_str());
            if (tid < 0 || gguf_get_tensor_type(gguf, tid) != GGML_TYPE_F32) {
                return fail(error, "missing/non-F32 draft tensor: " + name);
            }
            const auto* ne = gguf_get_tensor_ne(gguf, tid);
            const size_t size = size_t(ne0) * size_t(ne1) * sizeof(float);
            const size_t offset = gguf_get_tensor_offset(gguf, tid);
            if (ne[0] != ne0 || ne[1] != ne1 || ne[2] != 1 || ne[3] != 1 || gguf_get_tensor_size(gguf, tid) != size ||
                offset > file_size - base || size > file_size - base - offset) {
                return fail(error, "invalid draft tensor shape/size: " + name);
            }
            target = ggml_new_tensor_2d(m->weights.get(), GGML_TYPE_F32, ne0, ne1);
            ggml_set_name(target, name.c_str());
            weights.push_back({target, base + offset, size});
            return true;
        };
        const auto h = m->hidden;
        if (!create(m->input_w, "input.weight", m->input, 2 * h) || !create(m->input_b, "input.bias", 2 * h)) {
            return false;
        }
        m->layers.resize(layers);
        for (uint32_t i = 0; i < layers; ++i) {
            auto& L = m->layers[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            if (!create(L.norm, p + "norm.weight", h) || !create(L.dw, p + "dw.weight", m->kernel, h) ||
                !create(L.dw_bias, p + "dw.bias", h) || !create(L.pw, p + "pw.weight", h, h) ||
                !create(L.pw_bias, p + "pw.bias", h)) {
                return false;
            }
        }
        if (!create(m->output_w, "output.weight", h, m->vocab + 1) ||
            !create(m->output_b, "output.bias", m->vocab + 1)) {
            return false;
        }
        std::sort(weights.begin(), weights.end(), [](const Weight& a, const Weight& b) { return a.offset < b.offset; });
        size_t previous_end = base;
        for (const auto& w : weights) {
            if (w.offset < previous_end) {
                return fail(error, "overlapping draft GGUF tensors");
            }
            previous_end = w.offset + w.size;
        }
        m->buffer = ggml_backend_alloc_ctx_tensors(m->weights.get(), cpu_backend);
        if (!m->buffer) {
            return fail(error, "cannot allocate draft weights");
        }
        ggml_backend_buffer_set_usage(m->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::array<float, 4096> chunk{};
        for (const auto& w : weights) {
            if (std::fseek(file.get(), long(w.offset), SEEK_SET) != 0) {
                return fail(error, "cannot seek draft tensor");
            }
            for (size_t read = 0; read < w.size;) {
                const size_t n = std::min(chunk.size(), (w.size - read) / sizeof(float));
                if (std::fread(chunk.data(), sizeof(float), n, file.get()) != n ||
                    !std::all_of(chunk.begin(), chunk.begin() + n, safe_value)) {
                    return fail(error, "truncated, nonfinite or out-of-range draft weights");
                }
                ggml_backend_tensor_set(w.tensor, chunk.data(), read, n * sizeof(float));
                read += n * sizeof(float);
            }
        }
        m->pack_output();
        m->quantize_output();
        impl_ = std::move(m);
        return true;
    } catch (const std::exception& e) {
        return fail(error, std::string("draft load failed: ") + e.what());
    }
}

// Index of the first maximum, or -1 if any value is not finite. Written in lanes
// so that compilers vectorise it: there is one call per frame over the vocabulary.
static int64_t first_max(const float* x, size_t n) {
    constexpr size_t lanes = 16, block = 512;
    float best = -INFINITY;
    size_t from = 0;
    for (size_t i = 0; i < n; i += block) {
        const size_t len = std::min(block, n - i);
        float top[lanes], bad[lanes] = {};
        std::fill(top, top + lanes, -INFINITY);
        size_t j = 0;
        for (; j + lanes <= len; j += lanes)
            for (size_t k = 0; k < lanes; ++k) {
                const float v = x[i + j + k];
                top[k] = v > top[k] ? v : top[k];
                bad[k] += v * 0.0f; // NaN for NaN and infinities
            }
        for (size_t k = 0; j + k < len; ++k) {
            const float v = x[i + j + k];
            top[k] = v > top[k] ? v : top[k];
            bad[k] += v * 0.0f;
        }
        for (size_t k = 0; k < lanes; ++k) {
            if (bad[k] != 0.0f)
                return -1;
            if (top[k] > best) {
                best = top[k];
                from = i;
            }
        }
    }
    return std::find(x + from, x + n, best) - x;
}

// Custom op: dst[t] = first_max of column t of the logits, one frame range per thread.
static void frame_max(ggml_tensor* dst, int ith, int nth, void*) {
    const ggml_tensor* y = dst->src[0];
    const int64_t n = y->ne[0], frames = y->ne[1];
    const auto* scores = static_cast<const float*>(y->data);
    auto* best = static_cast<int32_t*>(dst->data);
    for (int64_t t = frames * ith / nth; t < frames * (ith + 1) / nth; ++t)
        best[t] = int32_t(first_max(scores + t * n, size_t(n)));
}

bool Model::infer(const float* features, int frames, std::vector<int32_t>& draft, std::string& error,
                  std::vector<float>* logits) const {
    error.clear();
    draft.clear();
    if (logits) {
        logits->clear();
    }
    try {
        if (!impl_) {
            return fail(error, "draft head is not loaded");
        }
        const auto& m = *impl_;
        if (frames < 0 || frames > max_frames || (frames && !features)) {
            return fail(error, "invalid draft feature length");
        }
        if (frames == 0) {
            return true;
        }
        const auto h = m.hidden;
        const int time = 2 * frames;
        const size_t classes = m.vocab + 1;
        const size_t n_logits = size_t(time) * classes;
        const size_t n_features = size_t(frames) * m.input;
        if (n_logits > max_logits) {
            return fail(error, "draft logits exceed v1 workspace bound");
        }
        if (!std::all_of(features, features + n_features, safe_value)) {
            return fail(error, "nonfinite or out-of-range draft features");
        }

        constexpr size_t graph_nodes = 512;
        Context g(ggml_init({graph_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_nodes, false),
                             nullptr, true}),
                  ggml_free);
        if (!g) {
            return fail(error, "cannot allocate draft graph");
        }
        auto* ctx = g.get();
        auto* input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m.input, frames);
        ggml_set_input(input);
        // Input rows contain phase 0 then phase 1; reshape interleaves
        // chronological subframes, preserving each phase's H channels.
        auto* x = ggml_reshape_2d(ctx, linear(ctx, input, m.input_w, m.input_b), h, time);
        for (const auto& L : m.layers) {
            auto* z = ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), L.norm);
            z = core_conv_cf::depthwise(ctx, ggml_reshape_4d(ctx, L.dw, m.kernel, 1, 1, h),
                                        ggml_reshape_3d(ctx, z, h, time, 1), 1, (m.kernel - 1) / 2, 0);
            z = ggml_reshape_2d(ctx, z, h, time);
            z = ggml_silu(ctx, ggml_add(ctx, z, L.dw_bias));
            x = ggml_add(ctx, x, linear(ctx, z, L.pw, L.pw_bias));
        }
        const auto active = m.row_ids.empty() ? classes : m.row_ids.size();
        auto* weight = m.output_w;
        auto* bias = m.output_b;
        if (active < classes) {
            weight = ggml_view_2d(ctx, weight, h, active, weight->nb[1], 0);
            bias = ggml_view_1d(ctx, bias, active, 0);
        }
        if (!logits && m.fast_w) { // callers that ask for logits compare them, so they get the exact ones
            weight = m.fast_w;
            bias = m.fast_b;
        }
        auto* y = linear(ctx, x, weight, bias);
        ggml_set_output(y);
        auto* top = ggml_custom_4d(ctx, GGML_TYPE_I32, time, 1, 1, 1, &y, 1, frame_max, GGML_N_TASKS_MAX, nullptr);
        ggml_set_output(top);
        auto* graph = ggml_new_graph_custom(ctx, graph_nodes, false);
        ggml_build_forward_expand(graph, top);
        Allocator alloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(m.backend)), ggml_gallocr_free);
        if (!alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph)) {
            return fail(error, "cannot allocate draft graph buffers");
        }
        ggml_backend_tensor_set(input, features, 0, n_features * sizeof(float));
        if (ggml_backend_graph_compute(m.backend, graph) != GGML_STATUS_SUCCESS) {
            return fail(error, "draft graph inference failed");
        }
        const auto* scores = static_cast<const float*>(y->data); // CPU buffer
        const auto* winners = static_cast<const int32_t*>(top->data);
        std::vector<float> result_logits;
        if (logits) {
            result_logits.resize(n_logits, -max_abs);
        }
        std::vector<int32_t> result;
        result.reserve(time);
        int32_t prev = -1;
        for (int t = 0; t < time; ++t) {
            const float* row = scores + size_t(t) * active;
            const int32_t best = winners[t];
            if (best < 0) {
                return fail(error, "nonfinite draft logits");
            }
            const int32_t id = size_t(best) >= active ? int32_t(m.vocab) : m.row_ids.empty() ? best : m.row_ids[best];
            if (id != prev && id != int32_t(m.vocab)) {
                result.push_back(id);
            }
            prev = id;
            if (logits) {
                auto dst = result_logits.begin() + size_t(t) * classes;
                if (m.row_ids.empty())
                    std::copy(row, row + active, dst);
                else
                    for (size_t i = 0; i < active; ++i)
                        dst[m.row_ids[i]] = row[i];
            }
        }
        draft.swap(result);
        if (logits) {
            logits->swap(result_logits);
        }
        return true;
    } catch (const std::exception& e) {
        return fail(error, std::string("draft inference failed: ") + e.what());
    }
}

} // namespace core_cohere_spec_head
