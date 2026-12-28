#include <catch2/catch_test_macros.hpp>
#include "core/cpu_exact_rows.h"
#include "core/model_weight_usage.h"
#include "ggml-cann/weight_layout.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Null removes the variable.
static void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    value ? setenv(name, value, 1) : unsetenv(name);
#endif
}

TEST_CASE("CANN names are bounded suffixes and cover fused projections", "[unit][weight-usage]") {
    ggml_context* ctx = ggml_init({16384, nullptr, true});
    REQUIRE(ctx);
    auto* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 32, 48);
    for (const char* name :
         {"output.weight", "blk.0.attn_q.weight", "audio.blk.0.attn.q.weight", "model.layers.0.attn.qkv.weight",
          "blk.1.attn_qkv.weight", "llm.lm_head.weight", "model.layers.0.ffn.down.weight"}) {
        ggml_set_name(t, name);
        INFO(name);
        CHECK(ggml_cann_nz_candidate(t));
    }
    for (const char* name : {"token_embd.weight", "output.weight.bias", "notoutput.weight", "attn.q.weight.extra",
                             "myattn.q.weight", "blk.0.attn.q.bias", "norm.weight", "conv.weight"}) {
        ggml_set_name(t, name);
        INFO(name);
        CHECK_FALSE(ggml_cann_nz_candidate(t));
    }
    ggml_set_name(t, "arbitrary.name");
    t->flags = GGML_TENSOR_FLAG_WEIGHT_MATMUL_ONLY;
    CHECK(ggml_cann_nz_candidate(t));
    t->flags |= GGML_TENSOR_FLAG_WEIGHT_GENERAL;
    CHECK_FALSE(ggml_cann_nz_candidate(t));
    t->flags = GGML_TENSOR_FLAG_WEIGHT_MATMUL_ONLY;
    t->type = GGML_TYPE_BF16;
    CHECK_FALSE(ggml_cann_nz_candidate(t));
    t->type = GGML_TYPE_Q8_0;
    CHECK_FALSE(ggml_cann_nz_candidate(t));
    t->type = GGML_TYPE_F16;
    t->ne[2] = 2;
    CHECK_FALSE(ggml_cann_nz_candidate(t));
    t->ne[2] = 1;
    t->view_src = t;
    CHECK_FALSE(ggml_cann_nz_candidate(t));
    t->view_src = nullptr;
    t->op = GGML_OP_MUL_MAT;
    CHECK_FALSE(ggml_cann_nz_candidate(t));
    ggml_free(ctx);
}

TEST_CASE("Model policies exclude embeddings and support current and legacy MiMo", "[unit][weight-usage]") {
    using core_gguf::WeightUsage;
    for (const char* name : {"model.layers.0.attn.qkv.weight", "model.layers.3.attn.q.weight",
                             "audio.blk.2.ffn.gate.weight", "llm.lm_head.weight"})
        CHECK(core_gguf::mimo_weight_usage(name, nullptr) == WeightUsage::MatmulOnly);
    for (const char* name : {"llm.embed.weight", "audio.emb.0.weight", "model.layers.0.attn.q.bias",
                             "llm.codebook_head.0.weight", "audio.hidden_proj.weight", "model.layers.x.attn.q.weight"})
        CHECK(core_gguf::mimo_weight_usage(name, nullptr) == WeightUsage::General);
    for (const char* name : {"encoder.layers.0.attn.q.weight", "decoder.layers.2.cross_attn.k.weight",
                             "decoder.layers.0.ffn.fc1.weight", "decoder.output.weight"})
        CHECK(core_gguf::moonshine_weight_usage(name, nullptr) == WeightUsage::MatmulOnly);
    for (const char* name : {"decoder.embed_tokens.weight", "encoder.conv1.weight", "decoder.output_norm.weight"})
        CHECK(core_gguf::moonshine_weight_usage(name, nullptr) == WeightUsage::General);
}

TEST_CASE("Usage is applied across GGUF loader paths without renaming or changing bytes", "[unit][weight-usage]") {
    const char* path = "weight-usage-test.gguf";
    ggml_context* ctx = ggml_init({16384, nullptr, false});
    REQUIRE(ctx);
    auto* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    auto* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
    ggml_set_name(a, "arbitrary.linear");
    ggml_set_name(b, "decoder.embed_tokens.weight");
    for (int i = 0; i < 16; ++i) {
        ((float*)a->data)[i] = float(i);
        ((float*)b->data)[i] = float(100 + i);
    }
    gguf_context* g = gguf_init_empty();
    gguf_add_tensor(g, a);
    gguf_add_tensor(g, b);
    REQUIRE(gguf_write_to_file(g, path, false));
    gguf_free(g);
    ggml_backend_t backend = ggml_backend_cpu_init();
    REQUIRE(backend);
    core_gguf::WeightUsagePolicy policy{[](const char* name, void*) {
                                            return std::strcmp(name, "arbitrary.linear") == 0
                                                       ? core_gguf::WeightUsage::MatmulOnly
                                                       : core_gguf::WeightUsage::General;
                                        },
                                        nullptr};
    for (int mode = 0; mode < 5; ++mode) {
        core_gguf::WeightLoad wl;
        bool ok = false;
        if (mode == 0)
            ok = core_gguf::load_weights(path, backend, "usage-test", wl, policy);
        if (mode == 1)
            ok = core_gguf::load_weights_filtered(
                path, backend, [](const char*, void*) { return true; }, nullptr, "usage-test", wl, policy);
        if (mode == 2)
            ok = core_gguf::load_weights_split(
                path, backend, backend,
                [](const char* name, void*) { return std::strcmp(name, "arbitrary.linear") == 0; }, nullptr,
                "usage-test", wl, policy);
        if (mode == 3)
            ok = core_gguf::load_weights_fit(path, backend, backend, "usage-test", wl, nullptr, policy);
        if (mode == 4)
            ok = core_gguf::load_weights_repack(
                path, backend, [](const char* name, void*) { return std::strcmp(name, "arbitrary.linear") == 0; },
                nullptr, "usage-test", wl);
        INFO(mode);
        REQUIRE(ok);
        REQUIRE(wl.tensors.size() == 2);
        CHECK(wl.tensors.at("arbitrary.linear")->flags & GGML_TENSOR_FLAG_WEIGHT_MATMUL_ONLY);
        CHECK(wl.tensors.at("decoder.embed_tokens.weight")->flags & GGML_TENSOR_FLAG_WEIGHT_GENERAL);
        float data[16];
        ggml_backend_tensor_get(wl.tensors.at("arbitrary.linear"), data, 0, sizeof(data));
        CHECK(std::memcmp(data, a->data, sizeof(data)) == 0);
        ggml_backend_tensor_get(wl.tensors.at("decoder.embed_tokens.weight"), data, 0, sizeof(data));
        CHECK(std::memcmp(data, b->data, sizeof(data)) == 0);
        core_gguf::free_weights(wl);
    }
    ggml_backend_free(backend);
    ggml_free(ctx);
    std::remove(path);
}

TEST_CASE("CANN chunk coverage rejects holes, overlap counts and invalid ranges", "[unit][weight-usage]") {
    ggml_cann_upload_coverage coverage;
    CHECK_FALSE(coverage.add(50, 50, 100));
    CHECK_FALSE(coverage.add(50, 50, 100));
    CHECK_FALSE(coverage.add(0, 25, 100));
    CHECK_FALSE(coverage.add(20, 10, 100));
    CHECK_FALSE(coverage.add(101, 1, 100));
    CHECK_FALSE(coverage.add(99, 2, 100));
    CHECK_FALSE(coverage.add(0, 0, 100));
    CHECK(coverage.add(30, 20, 100));
    coverage.clear();
    CHECK_FALSE(coverage.add(0, 99, 100));
    CHECK(coverage.add(99, 1, 100));
}

// The weights that are not packed are used where they are in the file. Without mmap they are copied.
TEST_CASE("The plain part of a repack load is mapped, and right without mmap too", "[unit][weight-usage]") {
    const char* path = "weight-repack-map-test.gguf";
    ggml_context* ctx = ggml_init({1 << 20, nullptr, false});
    REQUIRE(ctx);
    gguf_context* g = gguf_init_empty();
    for (const char* name : {"packed", "plain"}) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 64);
        ggml_set_name(t, name);
        std::vector<float> x((size_t)ggml_nelements(t));
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = std::sin((name[1] == 'l' ? 0.21f : 0.37f) * (float)i);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, x.data(), t->data, 0, 64, 256, nullptr);
        gguf_add_tensor(g, t);
    }
    REQUIRE(gguf_write_to_file(g, path, false));
    gguf_free(g);

    ggml_backend_t backend = ggml_backend_cpu_init();
    REQUIRE(backend);
    const auto matmul = [](const char* name, void*) { return std::strcmp(name, "packed") == 0; };
    const char* before = std::getenv("CRISPASR_GGUF_MMAP");
    const std::string saved = before ? before : "";
    for (const char* mmap : {"1", "0"}) {
        INFO("CRISPASR_GGUF_MMAP=" << mmap);
        set_env("CRISPASR_GGUF_MMAP", mmap);
        core_gguf::WeightLoad wl;
        int n = 0;
        REQUIRE(core_gguf::load_weights_repack(path, backend, matmul, nullptr, "map-test", wl, &n));
        const ggml_tensor* want = ggml_get_tensor(ctx, "plain");
        std::vector<char> got(ggml_nbytes(want));
        ggml_backend_tensor_get(wl.tensors.at("plain"), got.data(), 0, got.size());
        CHECK(std::memcmp(got.data(), want->data, got.size()) == 0);
        if (n == 1) { // this CPU has a packed layout
            REQUIRE(wl.buf_cpu);
            // A buffer over the file covers all of it, a copy only its own tensor.
            const bool whole_file = ggml_backend_buffer_get_size(wl.buf_cpu) >= 2 * got.size();
            CHECK(whole_file == (mmap[0] == '1'));
        }
        core_gguf::free_weights(wl);
        CHECK(wl.buf == nullptr);
        CHECK(wl.buf_cpu == nullptr);
    }
    set_env("CRISPASR_GGUF_MMAP", before ? saved.c_str() : nullptr);
    ggml_backend_free(backend);
    ggml_free(ctx);
    std::remove(path);
}

// A packed weight that ggml then cannot multiply is read as an ordinary one.
TEST_CASE("Repacked weights multiply like plain ones, whatever their shape", "[unit][weight-usage]") {
    const char* path = "weight-repack-test.gguf";
    ggml_context* ctx = ggml_init({1 << 20, nullptr, false});
    REQUIRE(ctx);
    gguf_context* g = gguf_init_empty();
    std::vector<std::string> names;
    for (const ggml_type type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q1_0})
        for (const int64_t rows : {64, 40, 6}) {
            ggml_tensor* t = ggml_new_tensor_2d(ctx, type, 256, rows);
            names.push_back(std::string(ggml_type_name(type)) + "." + std::to_string(rows));
            ggml_set_name(t, names.back().c_str());
            std::vector<float> x((size_t)ggml_nelements(t));
            for (size_t i = 0; i < x.size(); ++i)
                x[i] = std::sin(0.37f * (float)i) * 0.1f;
            ggml_quantize_chunk(type, x.data(), t->data, 0, rows, 256, nullptr);
            gguf_add_tensor(g, t);
        }
    REQUIRE(gguf_write_to_file(g, path, false));
    gguf_free(g);
    ggml_free(ctx);

    ggml_backend_t backend = ggml_backend_cpu_init();
    REQUIRE(backend);
    std::vector<float> x(256 * 5);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::cos(0.11f * (float)i);
    const auto matmul = [](const char*, void*) { return true; };
    core_gguf::WeightLoad plain;
    REQUIRE(core_gguf::load_weights(path, backend, "plain", plain));
    for (const bool amx : {false, true}) {
        core_gguf::WeightLoad packed;
        REQUIRE(core_gguf::load_weights_repack(path, backend, matmul, nullptr, "packed", packed, nullptr, amx));
        for (const std::string& name : names)
            for (const int n : {1, 5}) {
                INFO(name << " rows " << n << " amx " << amx);
                const auto a = core_cpu_exact_rows::mul_rows(backend, plain.tensors.at(name), x.data(), n);
                const auto b = core_cpu_exact_rows::mul_rows(backend, packed.tensors.at(name), x.data(), n);
                REQUIRE(a.size() == b.size());
                float worst = 0, plain_err = 0, packed_err = 0;
                size_t at = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const size_t rows = a.size() / (size_t)n;
                    double exact = 0; // of the weights before quantization
                    for (size_t k = 0; k < 256; ++k)
                        exact += std::sin(0.37f * (float)(i % rows * 256 + k)) * 0.1f * (double)x[i / rows * 256 + k];
                    plain_err = std::max(plain_err, (float)std::fabs(a[i] - exact));
                    packed_err = std::max(packed_err, (float)std::fabs(b[i] - exact));
                    if (std::fabs(a[i] - b[i]) > worst) {
                        worst = std::fabs(a[i] - b[i]);
                        at = i;
                    }
                }
                INFO("at " << at << ": plain " << a[at] << " packed " << b[at] << "; largest error plain " << plain_err
                           << " packed " << packed_err);
                CHECK(worst < 0.02f);
            }

        // The same through a second copy, which leaves its source alone. Packed one at a time, it has the bytes of the
        // loader's, which packs several tensors at once.
        for (const std::string& name : names) {
            INFO(name << " copy, amx " << amx);
            const ggml_tensor* src = plain.tensors.at(name);
            ggml_context* copy_ctx = nullptr;
            ggml_backend_buffer_t copy_buf = nullptr;
            ggml_tensor* copy = core_gguf::packed_copy(src, backend, amx, copy_ctx, copy_buf);
            CHECK((copy != nullptr) == core_gguf::repack_buft_accepts(src->type, src->ne[0], src->ne[1], amx));
            CHECK((copy != nullptr) == (copy_ctx && copy_buf));
            if (!copy)
                continue;
            CHECK(std::memcmp(copy->data, packed.tensors.at(name)->data, ggml_nbytes(copy)) == 0);
            const auto a = core_cpu_exact_rows::mul_rows(backend, plain.tensors.at(name), x.data(), 5);
            const auto b = core_cpu_exact_rows::mul_rows(backend, copy, x.data(), 5);
            REQUIRE(a.size() == b.size());
            float worst = 0;
            for (size_t i = 0; i < a.size(); ++i)
                worst = std::max(worst, std::fabs(a[i] - b[i]));
            CHECK(worst < 0.02f);
            ggml_backend_buffer_free(copy_buf);
            ggml_free(copy_ctx);
        }
        core_gguf::free_weights(packed);
    }
    core_gguf::free_weights(plain);
    ggml_backend_free(backend);
    std::remove(path);
}

// Published encoders in F32: a CPU converts their matrices while loading.
TEST_CASE("Unquantized matrices become Q8_0 ones that multiply the same", "[unit][weight-usage]") {
    ggml_backend_t backend = ggml_backend_cpu_init();
    REQUIRE(backend);
    ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead(), nullptr, true});
    REQUIRE(ctx);
    ggml_tensor* f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 40);
    ggml_tensor* f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 64);
    ggml_tensor* kernel = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 256, 64);
    ggml_tensor* kernel_2d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);
    ggml_tensor* odd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 100, 8);
    ggml_tensor* conv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 64, 64);
    ggml_tensor* q4 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 256, 64);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buf);
    for (ggml_tensor* t : {f32, f16, kernel, kernel_2d, odd, conv, q4}) {
        std::vector<float> w((size_t)ggml_nelements(t));
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = std::sin(0.37f * (float)i) * 0.1f;
        if (t->type == GGML_TYPE_F32)
            std::memcpy(t->data, w.data(), ggml_nbytes(t));
        else
            ggml_quantize_chunk(t->type, w.data(), t->data, 0, t->ne[1], t->ne[0], nullptr);
    }
    std::vector<float> x(256 * 5);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::cos(0.11f * (float)i);

    const char* before = std::getenv("CRISPASR_GGUF_REPACK");
    const std::string saved = before ? before : "";
    for (const char* repack : {"0", "1"})
        for (const int threads : {1, 3}) {
            INFO("CRISPASR_GGUF_REPACK=" << repack << " threads " << threads);
            set_env("CRISPASR_GGUF_REPACK", repack);
            ggml_tensor *a = f32, *b = f16, *c = kernel, *d = odd, *e = conv, *f = q4, *missing = nullptr;
            ggml_context* q8_ctx = nullptr;
            ggml_backend_buffer_t q8_buf = nullptr;
            CHECK(core_gguf::quantize_matrices_q8({&a, &b, &c, &d, &e, &f, &missing}, backend, true, threads, q8_ctx,
                                                  q8_buf) == 3);
            REQUIRE(q8_ctx);
            REQUIRE(q8_buf);
            CHECK(d == odd);
            CHECK(e == conv);
            CHECK(f == q4);
            CHECK(missing == nullptr);
            const std::pair<ggml_tensor*, ggml_tensor*> pairs[] = {{f32, a}, {f16, b}, {kernel_2d, c}};
            for (const auto& [plain, q8] : pairs) {
                CHECK(q8->type == GGML_TYPE_Q8_0);
                REQUIRE(ggml_are_same_shape(plain, q8));
                const auto want = core_cpu_exact_rows::mul_rows(backend, plain, x.data(), 5);
                const auto got = core_cpu_exact_rows::mul_rows(backend, q8, x.data(), 5);
                REQUIRE(want.size() == got.size());
                float worst = 0;
                for (size_t i = 0; i < want.size(); ++i)
                    worst = std::max(worst, std::fabs(want[i] - got[i]));
                CHECK(worst < 0.02f);
                CHECK(worst > 0.0f); // the copy was used, not the source
            }
            ggml_backend_buffer_free(q8_buf);
            ggml_free(q8_ctx);
        }

    // A matrix that is most of the work is shared out by rows, with the same result as on one thread.
    set_env("CRISPASR_GGUF_REPACK", "0");
    for (ggml_tensor* plain : {f32, f16}) {
        ggml_tensor *alone = plain, *shared = plain;
        ggml_context *ctx1 = nullptr, *ctx3 = nullptr;
        ggml_backend_buffer_t buf1 = nullptr, buf3 = nullptr;
        REQUIRE(core_gguf::quantize_matrices_q8({&alone}, backend, false, 1, ctx1, buf1) == 1);
        REQUIRE(core_gguf::quantize_matrices_q8({&shared}, backend, false, 3, ctx3, buf3) == 1);
        REQUIRE(ggml_nbytes(alone) == ggml_nbytes(shared));
        CHECK(std::memcmp(alone->data, shared->data, ggml_nbytes(alone)) == 0);
        ggml_backend_buffer_free(buf1);
        ggml_backend_buffer_free(buf3);
        ggml_free(ctx1);
        ggml_free(ctx3);
    }
    set_env("CRISPASR_GGUF_REPACK", before ? saved.c_str() : nullptr);

    ggml_context* none_ctx = nullptr;
    ggml_backend_buffer_t none_buf = nullptr;
    CHECK(core_gguf::quantize_matrices_q8({&odd, &q4}, backend, true, 2, none_ctx, none_buf) == 0);
    CHECK(none_ctx == nullptr);
    CHECK(none_buf == nullptr);

    // What the models call: not for a file with an unquantized language model, not with the variable at 0, and only once.
    {
        const char* env = "CRISPASR_TEST_ENC_Q8";
        core_gguf::Q8Copies copies;
        ggml_tensor *a = f16, *c = kernel;
        set_env(env, nullptr);
        copies.convert({&a, &c}, f16, backend, 2, env, "test", false);
        copies.convert({&a, &c}, nullptr, backend, 2, env, "test", false);
        set_env(env, "0");
        copies.convert({&a, &c}, q4, backend, 2, env, "test", false);
        CHECK(copies.ctx == nullptr);
        CHECK(a == f16);
        CHECK(c == kernel);
        set_env(env, nullptr);
        copies.convert({&a, &c}, q4, backend, 2, env, "test", false);
        CHECK(a->type == GGML_TYPE_Q8_0);
        CHECK(c->type == GGML_TYPE_Q8_0);
        ggml_tensor* const once = a;
        a = f16;
        copies.convert({&a}, q4, backend, 2, env, "test", false);
        CHECK(a == f16);

        ggml_context* g = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
        CHECK(core_gguf::pointwise_matrix(g, once) == once);
        ggml_tensor* as_matrix = core_gguf::pointwise_matrix(g, kernel);
        CHECK(ggml_n_dims(as_matrix) == 2);
        CHECK(as_matrix->ne[0] == 256);
        CHECK(as_matrix->ne[1] == 64);
        ggml_free(g);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// The originals in a mapped file give their pages back. Whoever reads them again still gets the values.
TEST_CASE("The originals of Q8_0 copies can still be read from the file", "[unit][weight-usage]") {
    const char* path = "test-weight-usage-q8.gguf";
    gguf_context* g = gguf_init_empty();
    ggml_context* ctx = ggml_init({4 << 20, nullptr, false});
    REQUIRE(ctx);
    std::vector<ggml_tensor*> made;
    for (const char* name : {"before", "converted", "after"}) {
        ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 300); // 150 KB: starts and ends inside a page
        ggml_set_name(t, name);
        std::vector<float> w((size_t)ggml_nelements(t));
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = std::sin(0.37f * (float)i + (float)made.size());
        ggml_fp32_to_fp16_row(w.data(), (ggml_fp16_t*)t->data, (int64_t)w.size());
        gguf_add_tensor(g, t);
        made.push_back(t);
    }
    REQUIRE(gguf_write_to_file(g, path, false));
    gguf_free(g);

    ggml_backend_t backend = ggml_backend_cpu_init();
    REQUIRE(backend);
    core_gguf::WeightLoad file;
    REQUIRE(core_gguf::load_weights(path, backend, "q8", file));
    ggml_tensor* slot = file.tensors.at("converted");
    ggml_context* q8_ctx = nullptr;
    ggml_backend_buffer_t q8_buf = nullptr;
    CHECK(core_gguf::quantize_matrices_q8({&slot}, backend, false, 2, q8_ctx, q8_buf) == 1);
    CHECK(slot != file.tensors.at("converted"));
    for (const ggml_tensor* t : made) {
        INFO(t->name);
        CHECK(std::memcmp(file.tensors.at(t->name)->data, t->data, ggml_nbytes(t)) == 0);
    }
    ggml_backend_buffer_free(q8_buf);
    ggml_free(q8_ctx);
    core_gguf::free_weights(file);
    ggml_backend_free(backend);
    ggml_free(ctx);
    std::remove(path);
}
