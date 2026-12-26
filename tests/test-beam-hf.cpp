// test-beam-hf.cpp - core_beam_decode's HF semantics vs REAL transformers
// generate(num_beams=...), token for token.
//
// tests/fixtures/beam_hf_cases.h comes from tools/gen_beam_hf_fixtures.py: a toy
// decoder whose logits are a fixed table row picked by an integer hash of the
// sequence, run through transformers 4.57.3 beam search over beam width,
// length_penalty, early_stopping (False/True/"never"), max/min new tokens, one
// or two EOS ids and repetition_penalty (a post-log_softmax processor in beam
// search). The same toy runs here through both KV strategies - replay-from-
// prefix and branched snapshots - and must give transformers' exact sequence.
#include <catch2/catch_test_macros.hpp>

#include "core/beam_decode.h"
#include "core/kv_slots.h"
#include "fixtures/beam_hf_cases.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace {

using namespace beam_hf_fixture;

uint64_t seq_hash(const std::vector<int>& ids) {
    uint64_t h = 1469598103ull;
    for (int t : ids)
        h = (h * 1000003ull + (uint64_t)t + 7ull) % 2147483648ull;
    return h;
}

float* toy_logits(const std::vector<int>& seq) {
    float* lg = (float*)std::malloc(sizeof(float) * V);
    std::memcpy(lg, TABLE[seq_hash(seq) % R], sizeof(float) * V);
    return lg;
}

// transformers RepetitionPenaltyLogitsProcessor on log-probs: once per distinct token
void rep_penalty(float* lp, const int32_t* toks, int n, const std::vector<int>& prompt, float p) {
    std::vector<int> ids(prompt.begin(), prompt.end());
    ids.insert(ids.end(), toks, toks + n);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for (int t : ids)
        lp[t] = lp[t] < 0.0f ? lp[t] * p : lp[t] / p;
}

// Null removes the variable.
void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    value ? setenv(name, value, 1) : unsetenv(name);
#endif
}

core_beam_decode::Config make_cfg(const Case& c) {
    core_beam_decode::Config cfg;
    cfg.semantics = core_beam_decode::Semantics::HF;
    cfg.vocab_size = V;
    cfg.beam_size = c.beams;
    cfg.max_new_tokens = c.max_new;
    cfg.min_new_tokens = c.min_new;
    cfg.eos_ids = c.eos;
    cfg.prompt_len = (int)c.prompt.size();
    cfg.length_penalty = c.lp;
    cfg.early_stopping = (core_beam_decode::EarlyStopping)c.early;
    cfg.length_offset = c.forced >= 0 ? 1 : 0; // the prompt's last token is the forced BOS HF generated
    if (c.rep != 1.0f) {
        const std::vector<int> prompt = c.prompt;
        const float p = c.rep;
        cfg.logprob_processor = [prompt, p](float* lp, const int32_t* t, int n) { rep_penalty(lp, t, n, prompt, p); };
    }
    return cfg;
}

} // namespace

// A cache as a model has it: it holds the prompt and what was decoded after it, and a call overwrites from n_past on.
struct ReplayedText {
    std::vector<int> prompt, cache;
    int calls = 0, decoded = 0;
    float* operator()(ReplayedText*, const int32_t* toks, int n, int n_past) {
        REQUIRE(n >= 1);
        REQUIRE(n_past >= (int)prompt.size());
        REQUIRE(n_past <= (int)cache.size());
        cache.resize((size_t)n_past);
        cache.insert(cache.end(), toks, toks + n);
        // tokens points into the beam's own text, whose beginning the cache holds
        const int shared = n_past - (int)prompt.size();
        REQUIRE(std::equal(toks - shared, toks + n, cache.begin() + (ptrdiff_t)prompt.size()));
        calls++;
        decoded += n;
        return toy_logits(cache);
    }
};

TEST_CASE("HF beam semantics reproduce transformers generate(): replay strategy", "[beam]") {
    enum { SHARED, FULL, KEPT };
    int decoded[3] = {0, 0, 0}, calls[3] = {0, 0, 0};
    for (const int mode : {SHARED, FULL, KEPT}) {
        set_env("CRISPASR_BEAM_FULL_REPLAY", mode == FULL ? "1" : nullptr);
        int checked = 0;
        for (const Case& c : CASES) {
            if (c.beams < 2)
                continue; // num_beams=1 is transformers' greedy path, not beam search
            auto cfg = make_cfg(c);
            float* prefill = toy_logits(c.prompt);
            ReplayedText model{c.prompt, c.prompt};
            if (mode == KEPT) {
                cfg.save_word = [&](int pos, std::vector<uint8_t>& out) {
                    out.assign(1, (uint8_t)model.cache.at((size_t)pos));
                };
                cfg.load_word = [&](int pos, const std::vector<uint8_t>& in) {
                    model.cache.resize(std::max(model.cache.size(), (size_t)pos + 1));
                    model.cache[(size_t)pos] = in.at(0);
                };
            }
            auto replay = [&](ReplayedText* m, const int32_t* toks, int n, int n_past) {
                return (*m)(m, toks, n, n_past);
            };
            auto r = core_beam_decode::run_with_probs(&model, prefill, replay, cfg);
            std::free(prefill);
            const std::vector<int> got(r.tokens.begin(), r.tokens.end());
            INFO("beams=" << c.beams << " lp=" << c.lp << " early=" << c.early << " max_new=" << c.max_new);
            CHECK(got == c.expect);
            checked++;
            decoded[mode] += model.decoded;
            calls[mode] += model.calls;
        }
        REQUIRE(checked > 100);
    }
    set_env("CRISPASR_BEAM_FULL_REPLAY", nullptr);
    CHECK(calls[SHARED] == calls[FULL]);
    CHECK(calls[KEPT] == calls[FULL]);
    CHECK(decoded[SHARED] < decoded[FULL]);
    CHECK(decoded[KEPT] == calls[KEPT]); // one word a time
}

TEST_CASE("the cache of a word can be taken out and put back", "[beam]") {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_context* g = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    // one tensor for all layers, and one of a cache with a tensor per layer
    const std::vector<ggml_tensor*> kv = {ggml_new_tensor_4d(g, GGML_TYPE_F16, 4, 6, 3, 2),
                                          ggml_new_tensor_3d(g, GGML_TYPE_F32, 4, 6, 3)};
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g, cpu);
    const auto fill = [](ggml_tensor* t, int seed) {
        for (size_t i = 0; i < ggml_nbytes(t); i++)
            ((uint8_t*)t->data)[i] = (uint8_t)(i * 7 + i / 251 + (size_t)seed);
    };
    for (ggml_tensor* t : kv)
        fill(t, 1);
    core_beam_decode::Config cfg;
    core_kv_slots::keep_words(cfg, kv);
    REQUIRE(cfg.save_word);
    std::vector<uint8_t> word;
    cfg.save_word(4, word);
    CHECK(word.size() == 4 * 3 * (2 * 2 + 4));
    std::vector<std::vector<uint8_t>> want;
    for (ggml_tensor* t : kv) {
        const std::vector<uint8_t> old((uint8_t*)t->data, (uint8_t*)t->data + ggml_nbytes(t));
        fill(t, 99);
        want.emplace_back((uint8_t*)t->data, (uint8_t*)t->data + ggml_nbytes(t));
        for (size_t i = 0; i < old.size(); i++)
            if (i / t->nb[1] % 6 == 4)
                want.back()[i] = old[i];
    }
    cfg.load_word(4, word);
    for (size_t k = 0; k < kv.size(); k++)
        CHECK(std::memcmp(kv[k]->data, want[k].data(), want[k].size()) == 0);

    core_beam_decode::Config none;
    core_kv_slots::keep_words(none, {kv[0], nullptr});
    CHECK_FALSE(none.save_word);
    ggml_backend_buffer_free(buf);
    ggml_free(g);
    ggml_backend_free(cpu);
}

TEST_CASE("replay decodes only what differs from the text in the cache", "[beam]") {
    const std::vector<int32_t> a = {1, 2, 3, 4}, b = {1, 2, 5}, c = {1, 2, 3, 4, 6}, none;
    core_beam_decode::Config cfg;
    cfg.vocab_size = V;
    cfg.prompt_len = 2;
    std::vector<std::pair<int, int>> calls; // (tokens, n_past)
    int fail_at = -1;
    auto replay = [&](int*, const int32_t*, int n, int n_past) -> float* {
        calls.push_back({n, n_past});
        return (int)calls.size() == fail_at ? nullptr : (float*)std::calloc(V, sizeof(float));
    };
    using Calls = std::vector<std::pair<int, int>>;
    std::vector<std::vector<float>> logits;
    core_beam_decode::detail::ReplayState state;
    std::vector<int32_t>& held = state.held;
    held = {1, 2, 3, 4};
    // c continues the cache and goes first; then a, whose last word is decoded again for its logits; b shares two words.
    core_beam_decode::detail::replay_texts((int*)nullptr, replay, cfg, state, {&b, nullptr, &a, &c, &none}, logits);
    CHECK(calls == Calls{{1, 6}, {1, 5}, {1, 4}});
    CHECK(held == b);
    REQUIRE(logits.size() == 5);
    CHECK(logits[0].size() == (size_t)V);
    CHECK(logits[1].empty());
    CHECK(logits[4].empty());

    // After a failure the cache is good only for what was shared before it.
    calls.clear();
    fail_at = 1;
    core_beam_decode::detail::replay_texts((int*)nullptr, replay, cfg, state, {&a, &c}, logits);
    CHECK(calls == Calls{{2, 4}, {3, 4}});
    CHECK(logits[0].empty());
    CHECK(held == c);
}

TEST_CASE("HF beam semantics reproduce transformers generate(): branched strategy", "[beam]") {
    int checked = 0;
    for (const Case& c : CASES) {
        if (c.beams < 2)
            continue;
        const auto cfg = make_cfg(c);
        float* prefill = toy_logits(c.prompt);
        // "KV state" = the sequence fed so far
        struct Ctx {
            std::vector<int> seq;
        } ctx{c.prompt};
        auto save = [](Ctx* x) { return new std::vector<int>(x->seq); };
        auto restore = [](Ctx* x, std::vector<int>* s) { x->seq = *s; };
        auto snap_free = [](std::vector<int>* s) { delete s; };
        auto step = [](Ctx* x, int32_t tok, int n_past) {
            REQUIRE((int)x->seq.size() == n_past);
            x->seq.push_back(tok);
            return toy_logits(x->seq);
        };
        auto r = core_beam_decode::run_with_probs_branched(&ctx, prefill, save, restore, snap_free, step, cfg);
        std::free(prefill);
        const std::vector<int> got(r.tokens.begin(), r.tokens.end());
        INFO("beams=" << c.beams << " lp=" << c.lp << " early=" << c.early << " max_new=" << c.max_new);
        CHECK(got == c.expect);
        checked++;
    }
    REQUIRE(checked > 100);
}

TEST_CASE("HF beam semantics reproduce transformers generate(): all beams at once", "[beam]") {
    int checked = 0;
    for (const Case& c : CASES) {
        if (c.beams < 2)
            continue;
        const auto cfg = make_cfg(c);
        float* prefill = toy_logits(c.prompt);
        // "KV state" = the sequence fed so far, in a cache with one slot per beam
        const int len = (int)c.prompt.size() + c.max_new;
        std::unique_ptr<ggml_context, void (*)(ggml_context*)> ctx(ggml_init({(size_t)1 << 20, nullptr, false}),
                                                                   ggml_free);
        ggml_tensor* kv = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, 1, len, 1, c.beams);
        std::vector<uint8_t> tmp;
        auto at = [&](int slot, int pos) -> int32_t& { return ((int32_t*)kv->data)[slot * len + pos]; };
        for (size_t i = 0; i < c.prompt.size(); i++)
            at(0, (int)i) = c.prompt[i];
        auto step = [&](const std::vector<int>& src, const std::vector<int32_t>& toks, const std::vector<char>& skip,
                        int n_past, std::vector<std::vector<float>>& logits) {
            core_kv_slots::reorder(kv, c.beams, src, n_past, tmp);
            for (size_t b = 0; b < toks.size(); b++) {
                at((int)b, n_past) = toks[b];
                if (skip[b])
                    continue;
                std::vector<int> seq;
                for (int i = 0; i <= n_past; i++)
                    seq.push_back(at((int)b, i));
                float* lg = toy_logits(seq);
                logits[b].assign(lg, lg + V);
                std::free(lg);
            }
            return true;
        };
        auto r = core_beam_decode::run_hf_batched(prefill, cfg, step);
        std::free(prefill);
        const std::vector<int> got(r.tokens.begin(), r.tokens.end());
        INFO("beams=" << c.beams << " lp=" << c.lp << " early=" << c.early << " max_new=" << c.max_new);
        CHECK(got == c.expect);
        checked++;
    }
    REQUIRE(checked > 100);
}

TEST_CASE("beam slots: histories move between slots, layer by layer and head by head", "[beam]") {
    const int hd = 2, len = 5, heads = 3, layers = 2, slots = 4, n_past = 3;
    std::unique_ptr<ggml_context, void (*)(ggml_context*)> ctx(ggml_init({(size_t)1 << 20, nullptr, false}), ggml_free);
    ggml_tensor* kv = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, hd, len, heads, layers * slots);
    float* d = (float*)kv->data;
    const int64_t n = ggml_nelements(kv);
    for (int64_t i = 0; i < n; i++)
        d[i] = (float)i;
    const std::vector<int> src = {1, 0, 1}; // a swap, and a second child of slot 1; slot 3 is unused
    std::vector<uint8_t> tmp;
    core_kv_slots::reorder(kv, slots, src, n_past, tmp);
    const int64_t head = hd * len, slot = head * heads;
    int64_t wrong = 0;
    for (int64_t i = 0; i < n; i++) {
        const int64_t b = i / slot % slots, pos = i % head / hd;
        const int64_t from = b < (int64_t)src.size() && pos < n_past ? src[(size_t)b] : b;
        wrong += d[i] != (float)(i + (from - b) * slot);
    }
    REQUIRE(wrong == 0);
}
