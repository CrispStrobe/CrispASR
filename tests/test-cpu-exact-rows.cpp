// Verification blocks must keep the bits of one-row steps (core/cpu_exact_rows.h,
// KvSelfAttnParams::rowwise). Runs on whatever kernels this build and CPU have:
// the check may answer "no", but a "yes" has to hold for every block size.
#include "core/attention.h"
#include "core/cpu_exact_rows.h"
#include "core/ggml_cpu_backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
int failures = 0;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                                               \
            ++failures;                                                                                                \
        }                                                                                                              \
    } while (0)

std::mt19937 rng(7);

std::vector<float> noise(size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> x(n);
    for (float& v : x)
        v = dist(rng);
    return x;
}

ggml_backend_buffer_type_t extra_type(const char* name) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto fn = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                                                                    "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t* b = fn ? fn(dev) : nullptr; b && *b; ++b)
        if (std::strstr(ggml_backend_buft_name(*b), name))
            return *b;
    return nullptr;
}

void check_blocks(ggml_backend_t backend, ggml_type type, ggml_backend_buffer_type_t buft, int n, int m) {
    ggml_init_params ip = {ggml_tensor_overhead(), nullptr, true};
    ggml_context* g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(g, type, n, m);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(g, buft);
    if (buft == extra_type("REPACK") && !w->extra) { // this CPU has no packed layout for the type and shape
        ggml_backend_buffer_free(buf);
        ggml_free(g);
        return;
    }
    const auto values = noise((size_t)n * m, 0.05f);
    std::vector<char> data(ggml_nbytes(w));
    if (type == GGML_TYPE_F32)
        std::memcpy(data.data(), values.data(), data.size());
    else if (type == GGML_TYPE_F16)
        ggml_fp32_to_fp16_row(values.data(), (ggml_fp16_t*)data.data(), (int64_t)n * m);
    else
        ggml_quantize_chunk(type, values.data(), data.data(), 0, m, n, nullptr);
    ggml_backend_tensor_set(w, data.data(), 0, data.size());

    const bool match = core_cpu_exact_rows::blocks_match(backend, {nullptr, w});
    const int allowed = core_cpu_exact_rows::block_rows(backend, {w}, "CRISPASR_TEST_UNSET_SPEC_ROWS");
    const auto x = noise((size_t)n * core_cpu_exact_rows::kBlockRows, 1.0f);
    int differ = 0;
    for (int rows = 1; rows <= core_cpu_exact_rows::kBlockRows; rows++) {
        const auto block = core_cpu_exact_rows::mul_rows(backend, w, x.data(), rows);
        CHECK(block.size() == (size_t)m * rows);
        for (int i = 0; i < rows && block.size() == (size_t)m * rows; i++) {
            const auto one = core_cpu_exact_rows::mul_rows(backend, w, x.data() + (size_t)i * n, 1);
            const bool same = one.size() == (size_t)m &&
                              std::memcmp(one.data(), block.data() + (size_t)i * m, m * sizeof(float)) == 0;
            differ += !same;
            CHECK(same || rows > allowed);
        }
    }
    std::printf("%s %dx%d %s: %d rows allowed, %d differing rows\n", ggml_type_name(type), n, m,
                ggml_backend_buft_name(buft), allowed, differ);
    CHECK(!match || differ == 0);
    ggml_backend_buffer_free(buf);
    ggml_free(g);
}

// ggml computes with fewer threads while another program needs a core, so their number must not change a result.
void check_threads(ggml_backend_t backend, ggml_type type, int n, int m) {
    ggml_init_params ip = {ggml_tensor_overhead(), nullptr, true};
    ggml_context* g = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(g, type, n, m);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, backend);
    const auto values = noise((size_t)n * m, 0.05f);
    std::vector<char> data(ggml_nbytes(w));
    ggml_quantize_chunk(type, values.data(), data.data(), 0, m, n, nullptr);
    ggml_backend_tensor_set(w, data.data(), 0, data.size());
    for (const int rows : {1, 2, 8, 9, 33}) {
        const auto x = noise((size_t)n * rows, 1.0f);
        std::vector<float> one;
        for (int threads = 1; threads <= 4; threads++) {
            core_cpu_backend::set_n_threads(backend, threads);
            const auto y = core_cpu_exact_rows::mul_rows(backend, w, x.data(), rows);
            if (threads == 1)
                one = y;
            if (y.size() != (size_t)m * rows || y != one) {
                std::printf("%s %dx%d, %d rows: %d threads differ from one\n", ggml_type_name(type), n, m, rows,
                            threads);
                ++failures;
            }
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(g);
}

struct Attention {
    static constexpr int hd = 32, heads = 4, kv_heads = 2, d = hd * heads, ctx = 64;
    ggml_backend_t backend;
    ggml_context* g = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *q, *k, *v, *o, *kv_k, *kv_v;

    explicit Attention(ggml_backend_t b) : backend(b) {
        ggml_init_params ip = {6 * ggml_tensor_overhead(), nullptr, true};
        g = ggml_init(ip);
        q = ggml_new_tensor_2d(g, GGML_TYPE_Q8_0, d, d);
        k = ggml_new_tensor_2d(g, GGML_TYPE_Q8_0, d, hd * kv_heads);
        v = ggml_new_tensor_2d(g, GGML_TYPE_Q8_0, d, hd * kv_heads);
        o = ggml_new_tensor_2d(g, GGML_TYPE_Q8_0, d, d);
        kv_k = ggml_new_tensor_4d(g, GGML_TYPE_F16, hd, ctx, kv_heads, 2);
        kv_v = ggml_new_tensor_4d(g, GGML_TYPE_F16, hd, ctx, kv_heads, 2);
        buf = ggml_backend_alloc_ctx_tensors(g, backend);
        for (ggml_tensor* t : {q, k, v, o}) {
            const auto x = noise((size_t)ggml_nelements(t), 0.1f);
            std::vector<char> data(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, x.data(), data.data(), 0, t->ne[1], t->ne[0], nullptr);
            ggml_backend_tensor_set(t, data.data(), 0, data.size());
        }
    }
    ~Attention() {
        ggml_backend_buffer_free(buf);
        ggml_free(g);
    }

    std::vector<float> run(const float* x, int T, int n_past, bool eager, bool view) {
        ggml_init_params ip = {2048 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context* c = ggml_init(ip);
        ggml_cgraph* gf = ggml_new_graph(c);
        ggml_tensor* in = ggml_new_tensor_2d(c, GGML_TYPE_F32, d, T);
        ggml_tensor* pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, T);
        core_attn::KvSelfAttnParams p{};
        p.n_heads = heads;
        p.n_kv_heads = kv_heads;
        p.head_dim = hd;
        p.n_kv_grp = heads / kv_heads;
        p.rope_theta = 10000.0f;
        p.attn_scale = 1.0f / std::sqrt((float)hd);
        p.qk_norm_eps = 1e-6f;
        p.gqa_mode = !view ? core_attn::GQA_MANUAL_CONT : eager ? core_attn::GQA_BROADCAST : core_attn::GQA_NATIVE;
        p.eager_f32_attn = eager;
        p.eager_view_kv = p.fa_view_kv = view;
        p.rowwise = true;
        ggml_tensor* y = core_attn::kv_self_attn(c, gf, in, q, k, v, o, nullptr, nullptr, pos, nullptr, kv_k, kv_v,
                                                 /*il=*/1, n_past, p);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, backend);
        std::vector<int32_t> ids(T);
        for (int i = 0; i < T; i++)
            ids[i] = n_past + i;
        ggml_backend_tensor_set(in, x, 0, ggml_nbytes(in));
        ggml_backend_tensor_set(pos, ids.data(), 0, ggml_nbytes(pos));
        std::vector<float> out((size_t)d * T);
        CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        ggml_backend_buffer_free(b);
        ggml_free(c);
        return out;
    }
};

void check_attention(ggml_backend_t backend) {
    // Three rows keep the projections on one-row kernels in every build.
    constexpr int T = core_cpu_exact_rows::kSafeRows, steps = 30;
    for (const bool eager : {true, false})
        for (const bool view : {true, false}) {
            std::vector<float> out[2];
            for (const int rows : {1, T}) {
                rng.seed(7); // the same weights and inputs for both, each with its own cache
                Attention a(backend);
                const auto x = noise((size_t)a.d * steps, 1.0f);
                for (int i = 0; i < steps; i += rows) {
                    const auto y = a.run(x.data() + (size_t)i * a.d, rows, i, eager, view);
                    out[rows > 1].insert(out[rows > 1].end(), y.begin(), y.end());
                }
            }
            CHECK(out[0].size() == (size_t)Attention::d * steps && out[0].size() == out[1].size() &&
                  std::memcmp(out[0].data(), out[1].data(), out[0].size() * sizeof(float)) == 0);
        }
}

// attend_rows over T queries, one at a time or together, against the plain product for a lone query.
std::vector<float> run_rows(ggml_backend_t backend, ggml_type type, int Tk, const std::vector<float>& qs, bool plain) {
    constexpr int hd = 128, H = 8;
    const int T = (int)(qs.size() / (hd * H));
    ggml_init_params ip = {64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    ggml_context* c = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph(c);
    ggml_tensor* q = ggml_new_tensor_3d(c, GGML_TYPE_F32, hd, H, T);
    ggml_tensor* k = ggml_new_tensor_3d(c, type, hd, Tk, H);
    ggml_tensor* vt = ggml_new_tensor_3d(c, type, Tk, hd, H);
    const float scale = 1.0f / std::sqrt((float)hd);
    ggml_tensor* y;
    if (plain) {
        GGML_ASSERT(T == 1);
        ggml_tensor* s = ggml_mul_mat(c, k, ggml_reshape_3d(c, q, hd, 1, H));
        y = ggml_mul_mat(c, vt, ggml_soft_max_ext(c, s, nullptr, scale, 0.0f));
    } else {
        y = core_attn::attend_rows(c, q, k, vt, scale);
    }
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, backend);
    rng.seed(11); // the same keys and values on every call
    for (ggml_tensor* t : {k, vt}) {
        const auto x = noise((size_t)ggml_nelements(t), 1.0f);
        std::vector<char> data(ggml_nbytes(t));
        ggml_quantize_chunk(type, x.data(), data.data(), 0, t->ne[1] * t->ne[2], t->ne[0], nullptr);
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
    }
    ggml_backend_tensor_set(q, qs.data(), 0, ggml_nbytes(q));
    std::vector<float> out(qs.size());
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    ggml_backend_buffer_free(b);
    ggml_free(c);
    return out;
}

void check_attend_rows(ggml_backend_t backend) {
    constexpr size_t row = 128 * 8;
    constexpr int T = 9;
    rng.seed(5);
    const auto q = noise(row * T, 1.0f);
    for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16})
        for (const int Tk : {1, 7, 50, 135, 289}) {
            const auto together = run_rows(backend, type, Tk, q, false);
            for (int i = 0; i < T; i++) {
                const std::vector<float> qi(q.begin() + i * row, q.begin() + (i + 1) * row);
                for (const bool plain : {false, true}) {
                    const auto alone = run_rows(backend, type, Tk, qi, plain);
                    CHECK(std::memcmp(alone.data(), &together[i * row], row * sizeof(float)) == 0);
                }
            }
        }
}
} // namespace

int main() {
    ggml_backend_t backend = core_cpu_backend::init();
    if (!backend)
        return 1;
    for (const int threads : {1, 4}) {
        core_cpu_backend::set_n_threads(backend, threads);
        for (const auto type : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
            check_blocks(backend, type, core_cpu_backend::buffer_type(), 256, 72);
            if (ggml_backend_buffer_type_t repack = ggml_is_quantized(type) ? extra_type("REPACK") : nullptr) {
                check_blocks(backend, type, repack, 256, 72);
                check_blocks(backend, type, repack, 1024, 256);
                check_blocks(backend, type, repack, 96, 36); // four columns left over beside a wider kernel
            }
            if (ggml_backend_buffer_type_t amx = ggml_is_quantized(type) ? extra_type("AMX") : nullptr) {
                check_blocks(backend, type, amx, 256, 64);
                check_blocks(backend, type, amx, 1024, 256);
            }
        }
        check_attention(backend);
        check_attend_rows(backend);
    }
    for (const auto type :
         {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K})
        for (const int m : {16, 31, 48, 63, 64, 72, 100, 128, 200})
            check_threads(backend, type, 256, m);
    ggml_backend_free(backend);
    if (!failures)
        std::puts("cpu-exact-rows: ok");
    return failures != 0;
}
