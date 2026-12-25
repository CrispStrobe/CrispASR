// Qualification-only native backend bridge. The Granite reference is driven
// outside this library. Nothing in the shipped CLI/API uses these entry points.
#include "../src/cohere_v2.h"
#include "../src/parakeet.h"
#include "../src/qwen3_asr.h"
#include "../src/core/bpe.h"
#include "../src/core/qwen3_prompt.h"
#include "../src/core/spec_external.h"
#include "../src/core/spec_external_result.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace {
using namespace core_spec_external;
using Tokens = core_spec_decode::Tokens;
template <class T> using Mem = std::unique_ptr<T, decltype(&std::free)>;

Tokens tokenize(qwen3_asr_context* c, const std::string& str) {
    int n = 0;
    Mem<int32_t> ids(qwen3_asr_tokenize(c, str.c_str(), &n), std::free);
    return ids && n > 0 ? Tokens(ids.get(), ids.get() + n) : Tokens{};
}

int special(qwen3_asr_context* c, const char* text) {
    const auto ids = tokenize(c, text);
    return ids.size() == 1 && std::string(qwen3_asr_token_text(c, ids[0])) == text ? ids[0] : -1;
}

int32_t pick(const float* logits, int vocab) {
    int32_t best = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i]))
            return -1;
        if (logits[i] > logits[best])
            best = i;
    }
    return best;
}

bool qwen_shadow(qwen3_asr_context* c, const float* pcm, int n, const char* lang, const char* text,
                 int width, crispasr_spec_external_result& r) {
    constexpr int limit = 512;
    const int vocab = qwen3_asr_lm_head_dim(c);
    if (vocab < 100000 || qwen3_asr_is_raon_speech(c))
        return false;
    const int eos = special(c, "<|im_end|>"), pad = special(c, "<|audio_pad|>");
    if (eos < 0 || eos >= vocab || pad < 0 || pad >= vocab)
        return false;
    auto started = Clock::now();
    Tokens draft;
    auto allowed = [&](int32_t id) {
        if (id < 0 || id >= vocab || id == eos || id == pad)
            return false;
        const std::string piece = qwen3_asr_token_text(c, id);
        return !piece.empty() && !(piece.front() == '<' && piece.back() == '>') &&
               piece.compare(0, 4, "[PAD") != 0;
    };
    auto decode = [&](const Tokens& ids) {
        std::string out;
        for (auto id : ids)
            out += core_bpe::token_bytes_to_utf8(qwen3_asr_token_text(c, id));
        return out;
    };
    r.usable = retokenize(text, limit, [&](const std::string& t) { return tokenize(c, t); }, allowed, decode, draft);
    r.draft_tokens = (int)draft.size();
    r.tokenize_ms = ms(started, Clock::now());

    started = Clock::now();
    int nm = 0, tm = 0, frames = 0, dim = 0;
    Mem<float> mel(qwen3_asr_compute_mel(c, pcm, n, &nm, &tm), std::free);
    if (!mel || nm <= 0 || tm <= 0)
        return false;
    Mem<float> enc(qwen3_asr_run_encoder(c, mel.get(), nm, tm, &frames, &dim), std::free);
    if (!enc || frames <= 0 || frames > 2048 || dim <= 0 || dim > 4096)
        return false;
    r.encoder_ms = ms(started, Clock::now());

    started = Clock::now();
    const auto prompt = tokenize(c, core_qwen3_prompt::build(frames, "", "",
                                  std::string("language ") + (std::strcmp(lang, "de") == 0 ? "German" : "English") +
                                  "<asr_text>", ""));
    if (prompt.empty() || prompt.size() > 4096 ||
        !std::all_of(prompt.begin(), prompt.end(), [&](int32_t id) { return id >= 0 && id < vocab; }))
        return false;
    Mem<float> embeds(qwen3_asr_embed_tokens(c, prompt.data(), (int)prompt.size()), std::free);
    if (!embeds || std::count(prompt.begin(), prompt.end(), pad) != frames)
        return false;
    int spliced = 0;
    for (size_t i = 0; i < prompt.size(); ++i)
        if (prompt[i] == pad)
            std::memcpy(embeds.get() + i * dim, enc.get() + (size_t)spliced++ * dim, dim * sizeof(float));
    enc.reset();
    mel.reset();
    if (!qwen3_asr_kv_init(c, std::max(4096, (int)prompt.size() + limit + 16)))
        return false;

    auto prefill = [&]() -> int32_t {
        qwen3_asr_kv_reset(c);
        int nt = 0, v = 0;
        Mem<float> logits(qwen3_asr_run_llm_kv(c, embeds.get(), (int)prompt.size(), 0, &nt, &v), std::free);
        if (!logits || nt != 1 || v != vocab)
            return -1;
        return pick(logits.get() + (size_t)(nt - 1) * v, v);
    };
    auto verify = [&](const Tokens& ids, size_t past, Tokens& predictions) {
        Mem<float> e(qwen3_asr_embed_tokens(c, ids.data(), (int)ids.size()), std::free);
        if (!e)
            return false;
        int nt = 0, v = 0;
        Mem<float> logits(qwen3_asr_run_llm_kv_rows(c, e.get(), (int)ids.size(), (int)past, &nt, &v), std::free);
        if (!logits || nt != (int)ids.size() || v != vocab)
            return false;
        for (int i = 0; i < nt; ++i) {
            const int32_t id = pick(logits.get() + (size_t)i * v, v);
            if (id < 0)
                return false;
            predictions.push_back(id);
        }
        return true;
    };
    int32_t first = prefill();
    r.prefill_ms = ms(started, Clock::now());
    if (first < 0)
        return false;
    core_spec_decode::Stats base, spec;
    Tokens baseline, replay;
    started = Clock::now();
    if (!core_spec_decode::run(first, eos, prompt.size(), limit, 1, {}, verify, baseline, base))
        return false;
    r.greedy_ms = ms(started, Clock::now());
    started = Clock::now();
    const int32_t second = prefill();
    r.replay_prefill_ms = ms(started, Clock::now());
    if (second < 0)
        return false;
    started = Clock::now();
    if (!core_spec_decode::run(second, eos, prompt.size(), limit, (size_t)width, draft, verify, replay, spec))
        return false;
    r.replay_ms = ms(started, Clock::now());
    r.exact = baseline == replay && base.eos == spec.eos;
    r.eos = base.eos && spec.eos;
    r.tokens = (int)baseline.size();
    r.forwards = (int)spec.passes;
    r.proposed = (int)spec.proposed;
    r.accepted = (int)spec.accepted;
    r.corrections = (int)spec.corrections;
    return r.exact && r.eos;
}

// Verification rows must equal one-row greedy logits bit for bit, not just in
// argmax. Fixed text is enough: the rows cross 512 cache positions, where ggml's
// CPU attention changes strategy for a lone query. Returns differing rows or -1.
int qwen_row_mismatches(qwen3_asr_context* c) {
    constexpr int past = 500, rows = 32;
    const int vocab = qwen3_asr_lm_head_dim(c);
    Tokens ids;
    for (const Tokens piece = tokenize(c, "The quick brown fox jumps over the lazy dog. "); ids.size() < past + rows;) {
        if (piece.empty())
            return -1;
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    if (!qwen3_asr_kv_init(c, 4096))
        return -1;
    std::vector<float> want((size_t)rows * vocab);
    int bad = 0;
    for (const int width : {1, 3, 16, 32}) {
        int nt = 0, v = 0;
        qwen3_asr_kv_reset(c);
        Mem<float> prompt(qwen3_asr_embed_tokens(c, ids.data(), past), std::free);
        if (!prompt || !Mem<float>(qwen3_asr_run_llm_kv(c, prompt.get(), past, 0, &nt, &v), std::free) || v != vocab)
            return -1;
        for (int i = 0; i < rows; i += width) {
            const int n = std::min(width, rows - i);
            Mem<float> e(qwen3_asr_embed_tokens(c, ids.data() + past + i, n), std::free);
            if (!e)
                return -1;
            Mem<float> got(qwen3_asr_run_llm_kv_rows(c, e.get(), n, past + i, &nt, &v), std::free);
            if (!got || nt != n || v != vocab)
                return -1;
            for (int j = 0; j < n; ++j) {
                float* ref = want.data() + (size_t)(i + j) * vocab;
                const float* row = got.get() + (size_t)j * vocab;
                if (width == 1)
                    std::memcpy(ref, row, vocab * sizeof(float));
                else
                    bad += std::memcmp(ref, row, vocab * sizeof(float)) != 0;
            }
        }
    }
    return bad;
}

struct Target {
    cohere_v2_context* cohere = nullptr;
    qwen3_asr_context* qwen = nullptr;
    ~Target() {
        if (cohere)
            cohere_v2_free(cohere);
        if (qwen)
            qwen3_asr_free(qwen);
    }
};
} // namespace

extern "C" void* spec_external_open_target(const char* kind, const char* path, int threads) try {
    if (!kind || !path || threads <= 0)
        return nullptr;
    auto target = std::make_unique<Target>();
    if (std::strcmp(kind, "cohere") == 0) {
        auto p = cohere_v2_context_default_params();
        p.n_threads = threads;
        p.use_gpu = false;
        p.word_timestamps = false;
        p.beam_size = 1;
        p.verbosity = 1;
        target->cohere = cohere_v2_init_from_file(path, p);
    } else if (std::strcmp(kind, "qwen") == 0) {
        auto p = qwen3_asr_context_default_params();
        p.n_threads = threads;
        p.use_gpu = false;
        p.verbosity = 1;
        target->qwen = qwen3_asr_init_from_file(path, p);
    }
    return target->cohere || target->qwen ? target.release() : nullptr;
} catch (...) {
    return nullptr;
}

extern "C" int spec_external_qwen_row_mismatches(void* ptr) try {
    auto* t = static_cast<Target*>(ptr);
    return t && t->qwen ? qwen_row_mismatches(t->qwen) : -1;
} catch (...) {
    return -1;
}

extern "C" void spec_external_close_target(void* ptr) { delete static_cast<Target*>(ptr); }

extern "C" bool spec_external_run(void* ptr, const float* pcm, int n, const char* lang, const char* text,
                                  int width, crispasr_spec_external_result* result) try {
    if (!result)
        return false;
    *result = {};
    auto* t = static_cast<Target*>(ptr);
    if (!t || !pcm || n <= 0 || n > 35 * 16000 || !lang || !text || width < 2 || width > 32 ||
        (std::strcmp(lang, "en") && std::strcmp(lang, "de")))
        return false;
    if (t->cohere)
        return cohere_v2_spec_external(t->cohere, pcm, n, lang, text, width, result);
    return t->qwen && qwen_shadow(t->qwen, pcm, n, lang, text, width, *result);
} catch (...) {
    return false;
}

extern "C" void* spec_external_open_parakeet(const char* path, int threads) try {
    if (!path || threads <= 0)
        return nullptr;
    auto p = parakeet_context_default_params();
    p.n_threads = threads;
    p.use_gpu = false;
    p.verbosity = 1;
    return parakeet_init_from_file(path, p);
} catch (...) {
    return nullptr;
}
extern "C" char* spec_external_parakeet(void* ptr, const float* pcm, int n) try {
    if (!ptr || !pcm || n <= 0 || n > 35 * 16000)
        return nullptr;
    return parakeet_transcribe(static_cast<parakeet_context*>(ptr), pcm, n);
} catch (...) {
    return nullptr;
}
extern "C" void spec_external_close_parakeet(void* ptr) {
    if (ptr)
        parakeet_free(static_cast<parakeet_context*>(ptr));
}
extern "C" void spec_external_free_text(char* ptr) { std::free(ptr); }
