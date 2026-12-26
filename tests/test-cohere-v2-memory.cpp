// #664: exercise the real decoder and its error exits without a checkpoint or GPU.
// The allocation hook exists only in this standalone test executable.
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "core/ggml_cpu_backend.h"
#include "../src/core/attention.h" // keep the hooks below out of shared beam-search helpers
#include <atomic>
#include <new>

static std::atomic<bool> fail_next{false};
static std::atomic<bool> throw_next{false};
static std::atomic<int> live_kv_buffers{0};
static int released_backends = 0;

static void test_backend_free(ggml_backend_t backend) {
    ++released_backends;
    ggml_backend_free(backend);
}

static ggml_backend_buffer_t test_alloc(ggml_context* ctx, ggml_backend_t backend) {
    if (throw_next.exchange(false))
        throw std::bad_alloc();
    if (fail_next.exchange(false))
        return nullptr;
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf)
        ++live_kv_buffers;
    return buf;
}

static void test_free(ggml_backend_buffer_t buf) {
    if (buf)
        --live_kv_buffers;
    ggml_backend_buffer_free(buf);
}

#define ggml_backend_alloc_ctx_tensors test_alloc
#define ggml_backend_buffer_free test_free
#define ggml_backend_free test_backend_free
#include "../src/cohere_v2.cpp"
#undef ggml_backend_free
#undef ggml_backend_buffer_free
#undef ggml_backend_alloc_ctx_tensors

#include "fixtures/cohere-v2-overlap.cpp"

static void check_chunks() {
    GGML_ASSERT(chunk_seconds(nullptr, 35) == 35);
    for (const char* v : {"", "0", "-1", "1.5", "12s", "35", "36", "999999999999999999999999"})
        GGML_ASSERT(chunk_seconds(v, 35) == 35);
    GGML_ASSERT(chunk_seconds("15", 35) == 15);
    GGML_ASSERT(chunk_seconds("15", 10) == 10);

    constexpr int sr = 16000, n = 36 * sr;
    const std::vector<float> silence(n);
    for (int window : {1, 3, 5, 35}) {
        const int limit = window * sr;
        GGML_ASSERT(chunks(silence.data(), limit, sr, window, 5).size() == 1);
        const auto spans = chunks(silence.data(), n, sr, window, 5);
        int next = 0;
        for (auto span : spans) {
            GGML_ASSERT(span.first == next && span.second > next && span.second <= next + limit);
            GGML_ASSERT(span.second == n || span.second - next >= limit / 2);
            next = span.second;
        }
        GGML_ASSERT(next == n);
        if (window == 35)
            GGML_ASSERT(spans.front().second == 30 * sr);
    }
    const auto overlap = chunks(silence.data(), n, sr, 35, 5, 4 * sr);
    GGML_ASSERT(overlap.size() == 2 && overlap[0].first == 0 && overlap.back().second == n);
    GGML_ASSERT(overlap[1].first == overlap[0].second - 4 * sr);
    GGML_ASSERT(overlap[1].second - overlap[1].first <= 35 * sr);

    std::vector<float> speech(n, 0.1f);
    const auto continuous = chunks(speech.data(), n, sr, 35, 5, 4 * sr);
    GGML_ASSERT(continuous.size() == 2 && continuous.front().second == 30 * sr);
    GGML_ASSERT(continuous[1].first == 26 * sr);

    // The nearer gap qualifies even though the farther one has lower energy.
    std::fill(speech.begin() + 25 * sr, speech.begin() + 25 * sr + sr / 5, 0.01f);
    std::fill(speech.begin() + 24 * sr, speech.begin() + 24 * sr + sr / 5, 0.0f);
    const auto adjusted = chunks(speech.data(), n, sr, 35, 5, 4 * sr);
    GGML_ASSERT(adjusted.size() == 2 && adjusted.front() == continuous.front());
    GGML_ASSERT(adjusted[1].first >= 25 * sr && adjusted[1].first < 25 * sr + sr / 5);
    GGML_ASSERT(adjusted[1].second == n && adjusted[1].second - adjusted[1].first <= 35 * sr);
}

static void check_word_timestamps() {
    cohere_v2_context c{};
    ggml_tensor head{};
    head.ne[1] = 3;
    c.m.ctc_w = &head;
    c.m.vocab = {kSpmWord, "a", "b"};
    c.m.spm_tok2id = {{kSpmWord, 0}, {"a", 1}, {"b", 2}};
    c.m.ctc_vocab = {{"a", 0}, {"b", 1}};
    c.m.ctc_blank = 2;
    std::vector<word_time> words;
    std::string error;
    auto align = [&](const char* text, int mel, bool refine) {
        const int frames = (mel + 7) / 8;
        error.clear();
        return align_words(&c, text, "en", nullptr, mel, std::vector<float>(3 * frames), std::vector<float>(2 * mel),
                           frames, refine, words, error);
    };

    // The repeated label needs a blank even across a word boundary.
    GGML_ASSERT(align("a a", 16, false) && words.size() == 2 && words[1].t0 == 0.08);
    GGML_ASSERT(align("a a", 24, false) && words.size() == 2 && words[1].t0 == 0.16);
    GGML_ASSERT(align("a a", 16, true) && error.empty() && words.size() == 2 && words[0].t1 == 0.06);
    GGML_ASSERT(!align("a a a", 16, false) && words.empty() && !error.empty());

    // Two 60 ms minimum durations cannot fit. Keep CTC times up to the last valid frame.
    GGML_ASSERT(align("a b", 8, false) && words.size() == 2 && words[0].t1 == 0.04 && words[1].t1 == 0.08);
    GGML_ASSERT(align("a b", 7, true) && words.size() == 2 && !error.empty());
    GGML_ASSERT(words[1].t0 == 0.04 && words[1].t1 == 0.07);
    GGML_ASSERT(align("a b", 9, true) && words.size() == 2 && !error.empty());
    GGML_ASSERT(words[1].t0 == 0.08 && words[1].t1 == 0.09);
    for (bool refine : {false, true})
        GGML_ASSERT(!align("a b", 4, refine) && words.empty() && !error.empty());

    // The best path takes 'a' from one utterance and 'b' from another.
    auto blanks = [](int frames) {
        std::vector<float> logits(frames * 3, -20.f);
        for (int t = 0; t < frames; ++t)
            logits[3 * t + 2] = 0;
        return logits;
    };
    auto gap = [&](int frames, float early_b, float late_a, float peak = 6.f) {
        auto logits = blanks(frames);
        logits[0] = logits[3 * (frames - 1) + 1] = peak;
        logits[3 * 1 + 1] = early_b;
        logits[3 * (frames - 2)] = late_a;
        return logits;
    };
    auto check = [&](const char* text, const std::vector<float>& logits, double start, double end) {
        const int frames = (int)logits.size() / 3;
        for (bool refine : {false, true}) {
            error.clear();
            GGML_ASSERT(align_words(&c, text, "en", nullptr, frames * 8, logits, std::vector<float>(16 * frames),
                                    frames, refine, words, error));
            GGML_ASSERT(error.empty() && words.size() == 1 && words[0].word == text);
            GGML_ASSERT(words[0].t0 == start && words[0].t1 == end);
        }
    };
    const auto late = gap(20, -8, -2);
    check("ab", late, 1.44, 1.60);
    check("ab", gap(20, -2, -8), 0.00, 0.16);
    check("ab", gap(20, -8, -8), 0.00, 1.60); // tie
    // One supported label is insufficient when the whole path loses to blank.
    check("ab", gap(20, -18, -14), 0.00, 1.60);
    check("ab", gap(20, -14, -18), 0.00, 1.60);
    check("ab", gap(20, -12, -6), 0.00, 1.60); // winning path ties blank
    check("ab", gap(20, -6, -12), 0.00, 1.60);
    // If both paths beat blank, only a unique complete match can disambiguate them.
    check("ab", gap(20, -4, -2), 0.00, 1.60);
    check("ab", gap(20, 1, 2), 0.00, 1.60);
    check("ab", gap(20, -4, 2), 1.44, 1.60);
    check("ab", gap(20, 2, -4), 0.00, 0.16);
    check("ab", gap(20, -8, -2, -1), 0.00, 1.60); // blank wins everywhere
    check("ab", gap(14, -8, -2), 0.00, 1.12);     // exactly two windows
    check("ab", gap(16, -8, -2), 0.00, 1.28);     // complete paths' windows touch
    check("ab", gap(17, -8, -2), 1.20, 1.36);     // one frame between windows
    auto repeated = gap(20, -8, -2);
    repeated[3 * 19] = 6;
    repeated[3 * 17] = -1;
    check("aa", repeated, 1.36, 1.60); // frame 18 must be blank
    auto multiple = gap(29, -8, -2);
    multiple[3 * 14 + 1] = 6;
    multiple[3 * 28] = 6;
    check("aba", multiple, 0.00, 2.32);

    GGML_ASSERT(align_words(&c, "a b", "en", nullptr, 160, late, {}, 20, false, words, error));
    GGML_ASSERT(words.size() == 2 && words[0].t1 == 0.08 && words[1].t0 == 1.52);
    std::vector<float> wb(320, -10.f);
    wb[145] = wb[160 + 158] = 10;
    GGML_ASSERT(align_words(&c, "ab", "en", nullptr, 160, late, wb, 20, true, words, error));
    GGML_ASSERT(words.size() == 1 && words[0].t0 == 1.45 && words[0].t1 == 1.58);

    // Reusing an output vector must not carry corrections into a later call.
    for (bool refine : {false, true}) {
        std::vector<std::pair<int, int>> deferred{{144, 160}};
        error.clear();
        GGML_ASSERT(align_words(&c, "a b", "en", nullptr, 160, late, wb, 20, refine, words, error, &deferred));
        GGML_ASSERT(deferred.empty() && words.size() == 2 && error.empty());
        deferred = {{144, 160}};
        GGML_ASSERT(align_words(&c, "", "en", nullptr, 160, late, wb, 20, refine, words, error, &deferred));
        GGML_ASSERT(deferred.empty() && words.empty() && error.empty());
        deferred = {{144, 160}};
        GGML_ASSERT(!align_words(&c, "a a a", "en", nullptr, 16, std::vector<float>(6), std::vector<float>(32), 2,
                                 refine, words, error, &deferred));
        GGML_ASSERT(deferred.empty() && words.empty() && !error.empty());
    }

    // Both chunks decode the same two words but favor opposite ends of
    // the first one. Timestamp recovery must not change the splice.
    auto piece = [&](int offset, int seconds, int first, bool early, bool refine) {
        decoded_piece p{100 * seconds, "ab a", {0, 1, 2, 0, 1}, {-1, -2, -3, -4, -5}, {}, ""};
        p.a = offset * c.m.hp.sample_rate;
        p.b = (offset + seconds) * c.m.hp.sample_rate;
        const int frames = (p.frames + 7) / 8;
        auto logits = blanks(frames);
        auto ab = early ? gap(33, -2, -8) : gap(33, -8, -2);
        std::copy(ab.begin(), ab.end(), logits.begin() + 3 * first);
        logits[3 * (first + 34)] = 6;
        GGML_ASSERT(align_words(&c, p.text, "en", nullptr, p.frames, logits, std::vector<float>(2 * p.frames), frames,
                                refine, p.words, p.align_error, &p.deferred));
        return p;
    };
    for (bool refine : {false, true})
        for (bool early : {false, true}) {
            auto prev = piece(0, 30, 329, early, refine);
            auto next = piece(26, 35, 4, !early, refine);
            prev.lp[1] = -9;
            const auto ids = next.ids;
            const auto lp = next.lp;
            GGML_ASSERT(stitch_overlap(c.m, prev, next, false));
            auto* r = assemble_result(c.m.hp, {{prev, next}}, "en", true, true);
            GGML_ASSERT(r && std::string(r->text) == "ab a" && r->n_words == 2 && r->n_tokens == 5);
            GGML_ASSERT(std::equal(ids.begin(), ids.end(), r->tokens) &&
                        std::equal(lp.begin(), lp.end(), r->token_logprobs));
            GGML_ASSERT(r->words[0].t0 == (early ? 28.80f : 26.32f) && r->words[0].t1 == (early ? 28.96f : 26.48f));
            GGML_ASSERT(r->words[1].t0 == 29.04f && r->words[1].t1 == 29.12f);
            cohere_v2_result_free(r);
        }
}

// Zero weights give deterministic token 0 on every step. Use the subsampler,
// one encoder and decoder layer and a tiny vocabulary. Share equal-shaped weights.
static cohere_v2_context* fixture() {
    auto* c = new cohere_v2_context{};
    c->backend = c->backend_cpu = core_cpu_backend::init();
    GGML_ASSERT(c->backend);
    core_cpu_backend::set_n_threads(c->backend, 1);
    c->compute_meta.resize(ggml_tensor_overhead() * kGraphNodes + ggml_graph_overhead_custom(kGraphNodes, false));
    c->params = cohere_v2_context_default_params();
    c->params.max_new_tokens = 2;
    c->batch = 2;
    c->graph_cache = true;
    c->step_cache.enabled = false;
    auto& m = c->m;
    auto& hp = m.hp;
    constexpr int d = 16;
    hp.n_mels = hp.enc_d = hp.dec_d = hp.dec_hd = d;
    hp.enc_layers = 1;
    hp.dec_layers = hp.enc_heads = hp.dec_heads = hp.dec_kv_heads = 1;
    hp.max_clip_s = 1;
    hp.max_length = 16;
    hp.vocab = 4;
    m.vocab = {"a", "b", "c", "<|eos|>"};
    m.prompt_template = {"b"};
    m.tok2id["b"] = 1;
    m.window.assign(hp.win, 1.f);
    m.mel_fb.assign((hp.n_fft / 2 + 1) * hp.n_mels, 1.f);
    m.ctx = ggml_init({32 * ggml_tensor_overhead(), nullptr, true});
    auto w = [&](int a, int b = 1, int channels = 1, int out = 1) {
        return ggml_new_tensor_4d(m.ctx, GGML_TYPE_F32, a, b, channels, out);
    };
    m.pre_w[0] = m.pre_w[2] = m.pre_w[5] = w(3, 3, 1, 4);
    m.pre_w[3] = m.pre_w[6] = w(1, 1, 4, 4);
    for (int i : {0, 2, 3, 5, 6})
        m.pre_b[i] = w(4);
    m.pre_out_w = w(4 * d / 8, d);
    m.pre_out_b = m.enc_out_norm = m.dec_out_norm = w(d);
    m.emb = w(d, hp.vocab);
    m.enc.resize(1);
    auto& e = m.enc.front();
    e.ff1_norm = e.ff2_norm = e.attn_norm = e.conv_norm = e.q_norm = e.k_norm = w(d);
    e.ff1_gu_w = e.ff2_gu_w = e.pw1_w = w(d, 2 * d);
    e.ff1_down_w = e.ff2_down_w = e.pw2_w = e.o_w = w(d, d);
    e.qkv_w = w(d, 3 * d);
    e.dw_w = w(hp.conv_k, d);
    e.dw_b = w(d);
    m.dec.resize(1);
    auto& l = m.dec.front();
    l.attn_norm = l.cross_norm = l.ffn_norm = l.q_norm = l.k_norm = l.cq_norm = l.ck_norm = w(d);
    l.q_w = l.k_w = l.v_w = l.o_w = l.cq_w = l.ck_w = l.cv_w = l.co_w = m.bridge_w = w(d, d);
    l.gate_w = l.up_w = l.down_w = w(d, d);
    m.buf = ggml_backend_alloc_ctx_tensors(m.ctx, c->backend);
    GGML_ASSERT(m.buf);
    ggml_backend_buffer_clear(m.buf, 0);
    return c;
}

static void check_batch_order() {
    // Later batch finishes first. Silence and untimed speech still move the clock.
    std::vector<std::vector<decoded_piece>> batches(2);
    batches[1] = {{25, "last", {3}, {-0.5f}, {{"last", 0.02, 0.12}}, ""}};
    batches[0] = {{10, "first", {1}, {-0.25f}, {}, "missing"},
                  {15, "", {}, {}, {}, ""},
                  {30, "middle", {2}, {-1.f}, {}, "unaligned"}};
    auto* r = assemble_result(hparams{}, batches, "en", true);
    GGML_ASSERT(r && std::string(r->text) == "first middle last");
    GGML_ASSERT(r->n_tokens == 3 && r->tokens[0] == 1 && r->tokens[2] == 3 && r->token_logprobs[2] == -0.5f);
    GGML_ASSERT(r->n_words == 1 && r->words[0].t0 == 0.57f && r->words[0].t1 == 0.67f);
    GGML_ASSERT(r->align_error && std::string(r->align_error) == "missing unaligned");
    cohere_v2_result_free(r);
    r = assemble_result(hparams{}, batches, "ja", false);
    GGML_ASSERT(r && std::string(r->text) == "firstmiddlelast" && !r->words && !r->align_error);
    cohere_v2_result_free(r);
}

static void check_overlap_merge() {
    model m;
    m.vocab = {"\xE2\x96\x81wir",
               "\xE2\x96\x81in",
               "\xE2\x96\x81"
               "einem",
               "\xE2\x96\x81Netzwerk",
               ".",
               ",",
               "\xE2\x96\x81"
               "das",
               "\xE2\x96\x81"
               "hie\xC3\x9F",
               "\xE2\x96\x81ja",
               "\xE2\x96\x81heute"};
    const int sr = m.hp.sample_rate;
    decoded_piece a{3500,
                    "wir in einem Netzwerk.",
                    {0, 1, 2, 3, 4},
                    {-1, -2, -3, -4, -5},
                    {{"wir", 30.0, 30.5}, {"in", 31.5, 31.7}, {"einem", 32.6, 32.8}, {"Netzwerk.", 33.6, 34.0}},
                    "",
                    0,
                    35 * sr};
    decoded_piece b{
        3500,
        "in einem Netzwerk, das hie\xC3\x9F",
        {1, 2, 3, 5, 6, 7},
        {-2, -3, -4, -5, -6, -7},
        {{"in", 0.5, 0.7}, {"einem", 1.6, 1.8}, {"Netzwerk,", 2.6, 3.0}, {"das", 4.2, 4.4}, {"hie\xC3\x9F", 4.5, 4.8}},
        "",
        31 * sr,
        66 * sr};
    b.deferred.resize(b.words.size());
    b.deferred[2] = {270, 310}; // follows "Netzwerk," through the splice, capped at its original end
    auto clipped_a = a, clipped_b = b;
    clipped_a.words[1].t1 = 32.7;
    clipped_a.deferred.resize(clipped_a.words.size());
    clipped_a.deferred[1] = {3265, 3270}; // entirely beyond the splice-shortened end
    clipped_a.deferred[2] = {3270, 3280}; // discarded with the previous chunk's suffix
    GGML_ASSERT(stitch_overlap(m, a, b, false));
    GGML_ASSERT(a.text == "wir in" && b.text == "einem Netzwerk, das hie\xC3\x9F");
    auto* r = assemble_result(m.hp, {{a, b}}, "de", true, true);
    GGML_ASSERT(r && std::string(r->text) == "wir in einem Netzwerk, das hie\xC3\x9F");
    GGML_ASSERT(r->n_words == 6 && r->words[2].t0 == 32.6f && r->words[4].t0 == 35.2f);
    GGML_ASSERT(r->words[3].t0 == 33.7f && r->words[3].t1 == 34.f);
    GGML_ASSERT(r->n_tokens == 7 && r->tokens[4] == 5 && r->token_logprobs[4] == -5.f);
    GGML_ASSERT(stitch_overlap(m, clipped_a, clipped_b, false));
    GGML_ASSERT(clipped_a.words.back().t1 == 32.6 && clipped_a.deferred.size() == clipped_a.words.size());
    auto* clipped = assemble_result(m.hp, {{clipped_a, clipped_b}}, "de", true, true);
    GGML_ASSERT(clipped && std::string(clipped->text) == r->text && clipped->n_words == r->n_words &&
                clipped->n_tokens == r->n_tokens);
    GGML_ASSERT(std::equal(r->tokens, r->tokens + r->n_tokens, clipped->tokens) &&
                std::equal(r->token_logprobs, r->token_logprobs + r->n_tokens, clipped->token_logprobs));
    GGML_ASSERT(clipped->words[1].t0 == 31.5f && clipped->words[1].t1 == 32.6f);
    for (int i = 0; i < clipped->n_words; ++i) {
        GGML_ASSERT(clipped->words[i].t0 < clipped->words[i].t1);
        if (i != 1)
            GGML_ASSERT(clipped->words[i].t0 == r->words[i].t0 && clipped->words[i].t1 == r->words[i].t1);
    }
    cohere_v2_result_free(clipped);
    cohere_v2_result_free(r);

    // Two instances of the same word are distinguished by their times.
    a = {3500,
         "ja ja heute",
         {8, 8, 9},
         {-1, -1, -1},
         {{"ja", 31.3, 31.5}, {"ja", 32.1, 32.3}, {"heute", 33.1, 33.4}},
         "",
         0,
         35 * sr};
    b = {3500, "ja heute", {8, 9}, {-1, -1}, {{"ja", 1.1, 1.3}, {"heute", 2.1, 2.4}}, "", 31 * sr, 66 * sr};
    GGML_ASSERT(stitch_overlap(m, a, b, false));
    GGML_ASSERT(a.text + " " + b.text == "ja ja heute");

    // No reliable word match and no shared silence in the middle: retry.
    a = {3500, "wir", {0}, {-1}, {{"wir", 32.8, 33.2}}, "", 0, 35 * sr};
    b = {3500, "heute", {9}, {-1}, {{"heute", 1.8, 2.2}}, "", 31 * sr, 66 * sr};
    GGML_ASSERT(!stitch_overlap(m, a, b, false));

    // Both decodes have silence in the middle; no lexical anchor is needed.
    a = {3500, "wir", {0}, {-1}, {{"wir", 31.7, 32.0}}, "", 0, 35 * sr};
    b = {3500, "heute", {9}, {-1}, {{"heute", 3.1, 3.4}}, "", 31 * sr, 66 * sr};
    GGML_ASSERT(stitch_overlap(m, a, b, false));
    GGML_ASSERT(a.text == "wir" && b.text == "heute");
}

static void check_top_level_overlap_retry() {
    auto* c = fixture();
    const int sr = c->m.hp.sample_rate;
    auto& m = c->m;
    m.hp.ctc_layer = m.hp.wb_layer = 0;
    // Valid zero-weight timestamp heads, all views of existing fixture weights.
    // No CTC vocabulary intentionally makes alignment unavailable and forces retry.
    m.ctc_w = m.emb;
    m.ctc_b = m.pre_b[0];
    m.wb_enc_w = ggml_view_2d(m.ctx, m.emb, 16, 2, m.emb->nb[1], 0);
    m.wb_enc_b = ggml_view_1d(m.ctx, m.pre_b[0], 2, 0);
    m.wb_sub = ggml_reshape_3d(m.ctx, m.pre_w[3], 2, 8, 1);
    m.wb_mel_w = ggml_reshape_3d(m.ctx, m.wb_enc_w, 1, 16, 2);
    m.wb_mel_b = m.wb_enc_b;
    m.wb_out_w = ggml_reshape_2d(m.ctx, m.pre_b[0], 2, 2);
    m.wb_out_b = m.wb_enc_b;
    c->params.word_timestamps = true;
    c->overlap_s = 0.25f;
    c->batch = 2;
    c->trim = true;
    const std::vector<float> silence(2 * sr);
    auto* r = cohere_v2_transcribe_ex(c, silence.data(), 2 * sr, nullptr, nullptr);
    GGML_ASSERT(r && r->n_tokens == 6);
    GGML_ASSERT(c->overlap_s == 0.25f);
    GGML_ASSERT(c->params.word_timestamps && c->batch == 2);
    for (int i = 0; i < r->n_tokens; ++i)
        GGML_ASSERT(r->tokens[i] == 0);
    GGML_ASSERT(!c->sched && !c->dec_cache.sched && !c->kv_buf && !c->kv_ctx);
    GGML_ASSERT(!c->cross_ctx && !c->cross_buf);
    cohere_v2_result_free(r);
    cohere_v2_free(c);
    GGML_ASSERT(live_kv_buffers == 0);
}

int main() {
    check_chunks();
    check_batch_order();
    check_overlap_merge();
    check_overlap_regressions();
    check_word_timestamps();
    auto* c = fixture();
    const int sr = c->m.hp.sample_rate;
    const std::vector<float> silence(2 * sr);
    auto run_clip = [&](int n, int tokens) {
        auto* r = cohere_v2_transcribe_ex(c, silence.data(), n, nullptr, nullptr);
        GGML_ASSERT(!fail_next);
        GGML_ASSERT(tokens ? r && r->n_tokens == tokens : !r);
        for (int i = 0; i < tokens; ++i)
            GGML_ASSERT(r->tokens[i] == 0);
        cohere_v2_result_free(r);
        GGML_ASSERT(live_kv_buffers == (c->kv_buf ? 1 : 0));
        GGML_ASSERT(!c->cross_ctx && !c->cross_buf && c->cross_k.empty() && c->cross_vt.empty());
        GGML_ASSERT(!c->bt.ctx && !c->bt.buf && c->bt.ck.empty() && c->bt.cvt.empty());
        GGML_ASSERT(!c->dec_cache.g && !c->dec_cache.gf && c->step_cache.entries.empty());
        if (c->trim)
            GGML_ASSERT(!c->sched && !c->dec_cache.sched && !c->kv_buf && !c->kv_ctx);
    };

    fail_next = true; // self KV
    run_clip(sr, 0);
    GGML_ASSERT(!c->kv_ctx && !c->kv_buf && !c->kv_k && !c->kv_v);
    run_clip(sr, 2);
    GGML_ASSERT(c->kv_buf && c->kv_k->data && c->kv_v->data && c->sched && c->dec_cache.sched);
    fail_next = true; // cross KV, with the self KV already allocated
    run_clip(sr, 0);
    run_clip(sr, 2);
    c->trim = true;
    fail_next = true; // batch allocation
    run_clip(2 * sr, 0);
    run_clip(sr + sr / 2, 4); // batch only
    run_clip(2 * sr, 6);      // two half-second chunks in a batch, one single-chunk tail
    cohere_v2_set_batch_workers(c, 4);
    run_clip(sr + sr / 2, 4);
    GGML_ASSERT(released_backends == 0);
    run_clip(2 * sr, 6);
    GGML_ASSERT(released_backends == 1); // only two groups, including the caller
    fail_next = true;
    run_clip(2 * sr, 0); // no partial result on a worker error
    run_clip(2 * sr, 6);
    c->step_cache.enabled = true;
    run_clip(2 * sr, 6); // direct gallocr paths stay serial
    c->step_cache.enabled = false;
    cohere_v2_set_batch_workers(c, 0);
    run_clip(2 * sr, 6);
    GGML_ASSERT(released_backends == 3);
    {
        std::vector<int32_t> ids(183, 0);
        std::vector<float> lp;
        throw_next = true;
        try {
            retry_repetitive_decode(c, nullptr, 1, {1}, ids, lp);
            GGML_ABORT("expected retry allocation failure");
        } catch (const std::bad_alloc&) {
            GGML_ASSERT(c->params.beam_size == 1);
        }
        free_kv(c);
    }
    cohere_v2_set_batch_workers(c, 2);
    throw_next = true;
    run_clip(2 * sr, 0);
    GGML_ASSERT(!throw_next);
    run_clip(2 * sr, 6);
    cohere_v2_set_batch_workers(c, 1);
    {
        // A one-chunk tail must not silently switch to the persistent decoder.
        auto worker = make_batch_worker(c, 1);
        auto* tail = cohere_v2_transcribe_ex(worker.get(), silence.data(), sr, nullptr, nullptr);
        GGML_ASSERT(tail && worker->step_cache.n_builds == 0);
        cohere_v2_result_free(tail);
    }
    c->step_cache.enabled = true;
    run_clip(sr, 2);
    GGML_ASSERT(c->step_cache.n_builds > 0);
    c->kstep = 2;
    run_clip(sr, 2);
    GGML_ASSERT(c->kstep_cache.n_builds > 0 && c->kstep_cache.entries.empty());
    cohere_v2_free(c);
    GGML_ASSERT(live_kv_buffers == 0);
    check_top_level_overlap_retry();
    return 0;
}
