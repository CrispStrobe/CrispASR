// dots_scribe.cpp — dots-studio/dots.scribe-mini on the Qwen3-ASR runtime.
// See dots_scribe.h for the pipeline and core/dots_scribe_format.h for the
// prompt layout, grammar, loop suppression and parser.

#include "dots_scribe.h"

#include "core/audio_chunking.h"
#include "core/bpe.h"
#include "core/crispasr_env.h"
#include "core/dots_scribe_format.h"
#include "core/gguf_loader.h"
#include "qwen3_asr.h"

#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace fmt = core_dots_scribe;

constexpr int kSampleRate = 16000;
constexpr int kPrefillBatch = 2048;    // keeps the causal mask small on hour-scale prompts
constexpr int kEncoderWindows = 8;     // attention windows per encoder call (64 s of audio)
constexpr int kKvTokensPerSecond = 12; // first KV size; typical meetings need fewer, the cache grows if not

bool bench_enabled() {
    static const bool on = crispasr_env::truthy("CRISPASR_DOTS_SCRIBE_BENCH");
    return on;
}

struct bench_stage {
    const char* name;
    std::chrono::steady_clock::time_point t0;
    explicit bench_stage(const char* n) : name(n), t0(std::chrono::steady_clock::now()) {}
    ~bench_stage() {
        if (!bench_enabled())
            return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "  dots_scribe_bench: %-22s %.2f ms\n", name, ms);
    }
};

struct free_deleter {
    void operator()(void* p) const { std::free(p); }
};
using floats = std::unique_ptr<float, free_deleter>;

bool read_ids(gguf_context* meta, const char* key, std::vector<int32_t>& out) {
    const int64_t k = gguf_find_key(meta, key);
    if (k < 0 || gguf_get_kv_type(meta, k) != GGUF_TYPE_ARRAY || gguf_get_arr_type(meta, k) != GGUF_TYPE_INT32)
        return false;
    const int32_t* data = (const int32_t*)gguf_get_arr_data(meta, k);
    out.assign(data, data + gguf_get_arr_n(meta, k));
    return !out.empty();
}

} // namespace

struct dots_scribe_context {
    dots_scribe_params params{};
    qwen3_asr_context* lm = nullptr;

    std::vector<int32_t> prompt_prefix, prompt_suffix, digit_ids;
    int marker_interval_s = 2;
    int encoder_window = 800; // mel frames per encoder attention window
    int max_context = 81920;
    int32_t audio_pad_id = 151676;
    int32_t text_key = -1, speaker_key = -1, separator = -1;
    std::vector<std::string> pieces; // bytes of each token; empty = never allowed in the answer

    int max_new_tokens = 0; // <= 0: fmt::default_max_new_tokens
};

namespace {

// The public struct plus what its pointers refer to.
struct result_impl : dots_scribe_result {
    std::vector<dots_scribe_segment> rows;
    std::vector<std::string> texts;
    std::string answers;
    result_impl() : dots_scribe_result{} {}
};

bool load_metadata(dots_scribe_context* ctx, const char* path) {
    gguf_context* meta = core_gguf::open_metadata(path);
    if (!meta)
        return false;
    bool ok = core_gguf::kv_str(meta, "general.architecture", "") == "dots_scribe";
    if (!ok)
        fprintf(stderr, "dots_scribe: '%s' is not a dots_scribe GGUF\n", path);
    ok = ok && read_ids(meta, "dots_scribe.prompt_prefix_ids", ctx->prompt_prefix) &&
         read_ids(meta, "dots_scribe.prompt_suffix_ids", ctx->prompt_suffix) &&
         read_ids(meta, "dots_scribe.digit_ids", ctx->digit_ids) && ctx->digit_ids.size() == 10;
    ctx->marker_interval_s = (int)core_gguf::kv_u32(meta, "dots_scribe.marker_interval_s", 2);
    ctx->encoder_window = (int)core_gguf::kv_u32(meta, "qwen3asr.n_window_infer", 800);
    ctx->max_context = (int)core_gguf::kv_u32(meta, "qwen3asr.llm.max_pos", 81920);
    ctx->audio_pad_id = (int32_t)core_gguf::kv_u32(meta, "qwen3asr.audio_pad_token_id", 151676);
    const size_t first_special = core_gguf::kv_u32(meta, "dots_scribe.first_special_id", 151643);
    // The encoder may only be run in pieces if its attention is windowed.
    ok = ok && core_gguf::kv_u32(meta, "qwen3asr.audio.attn_window_mode", 0) == 1 && ctx->encoder_window > 0 &&
         ctx->encoder_window % fmt::kMelFramesPerSecond == 0 && ctx->marker_interval_s > 0;

    std::vector<std::string> tokens = core_gguf::kv_str_array(meta, "tokenizer.ggml.tokens");
    core_gguf::free_metadata(meta);
    if (!ok || tokens.size() <= first_special) {
        fprintf(stderr, "dots_scribe: missing or invalid prompt metadata; reconvert with "
                        "models/convert-dots-scribe-to-gguf.py\n");
        return false;
    }
    ctx->pieces.resize(tokens.size());
    for (size_t i = 0; i < first_special; i++) {
        if (tokens[i] == "text")
            ctx->text_key = (int32_t)i;
        else if (tokens[i] == "speaker")
            ctx->speaker_key = (int32_t)i;
        else if (tokens[i] == "\":\"")
            ctx->separator = (int32_t)i;
        ctx->pieces[i] = core_bpe::token_bytes_to_utf8(tokens[i]);
    }
    return true;
}

// Runs the prompt through the LLM and returns the next-token logits.
floats prefill(dots_scribe_context* ctx, const std::vector<int32_t>& ids, const float* audio, int n_audio, int dim,
               int* out_vocab) {
    bench_stage bench("prefill");
    qwen3_asr_kv_reset(ctx->lm);
    floats logits;
    int next_audio = 0;
    for (size_t at = 0; at < ids.size(); at += kPrefillBatch) {
        const int n = (int)std::min(ids.size() - at, (size_t)kPrefillBatch);
        floats embeds(qwen3_asr_embed_tokens(ctx->lm, ids.data() + at, n));
        if (!embeds)
            return nullptr;
        for (int i = 0; i < n; i++) {
            if (ids[at + (size_t)i] != ctx->audio_pad_id)
                continue;
            if (next_audio >= n_audio)
                return nullptr;
            std::memcpy(embeds.get() + (size_t)i * dim, audio + (size_t)next_audio * dim, (size_t)dim * sizeof(float));
            next_audio++;
        }
        logits.reset(qwen3_asr_run_llm_kv(ctx->lm, embeds.get(), n, (int)at, nullptr, out_vocab));
        if (!logits)
            return nullptr;
    }
    if (next_audio != n_audio) {
        fprintf(stderr, "dots_scribe: %d audio frames for %d placeholders\n", n_audio, next_audio);
        return nullptr;
    }
    return logits;
}

// CRISPASR_DOTS_SCRIBE_DRAFT=0 decodes one token per pass.
bool draft_enabled() {
    const char* v = crispasr_env::get("CRISPASR_DOTS_SCRIBE_DRAFT");
    return !v || std::strcmp(v, "0") != 0;
}

// One pass over at most kMaxSeconds of audio. Returns the JSON text.
bool decode_window(dots_scribe_context* ctx, const float* samples, int n_samples, std::string& json) {
    json.clear();
    const double seconds = (double)n_samples / kSampleRate;
    int n_mels = 0, T = 0, n_audio = 0, dim = 0;
    floats mel, audio;
    {
        bench_stage bench("mel");
        mel.reset(dots_scribe_compute_mel(ctx, samples, n_samples, &n_mels, &T));
    }
    if (!mel || T <= 0)
        return false;
    {
        bench_stage bench("encoder");
        audio.reset(dots_scribe_encode(ctx, mel.get(), n_mels, T, &n_audio, &dim));
    }
    mel.reset();
    if (!audio)
        return false;

    const std::vector<int32_t> ids = fmt::build_prompt(ctx->prompt_prefix, ctx->prompt_suffix, ctx->digit_ids,
                                                       ctx->audio_pad_id, T, ctx->marker_interval_s);
    const int n_prompt = (int)ids.size();
    int max_new = ctx->max_new_tokens > 0 ? ctx->max_new_tokens : fmt::default_max_new_tokens(seconds);
    max_new = std::min(max_new, ctx->max_context - n_prompt);
    if (max_new <= 0) {
        fprintf(stderr, "dots_scribe: a %d-token prompt leaves no room in the %d-token context\n", n_prompt,
                ctx->max_context);
        return false;
    }
    int capacity = n_prompt + std::min(max_new, 512 + (int)(seconds * kKvTokensPerSecond));
    if (!qwen3_asr_kv_init(ctx->lm, capacity))
        return false;

    int vocab = 0;
    floats logits = prefill(ctx, ids, audio.get(), n_audio, dim, &vocab);
    audio.reset();
    if (!logits)
        return false;

    bench_stage bench("decode");
    fmt::Grammar grammar;
    fmt::LoopGuard guard(ctx->text_key, ctx->speaker_key, ctx->separator);
    fmt::Drafter drafter(ctx->pieces);
    const bool drafting = draft_enabled();
    int n_past = n_prompt, n_new = 0, n_passes = 0;
    std::vector<int32_t> batch; // fed in the last pass: the newest token, then drafts of the ones after it
    for (;;) {
        // Row r holds the logits after batch[r]. Take the greedy choice of each
        // row, and go on to the next one only if it is what was drafted there.
        int32_t token = -1;
        bool finished = false;
        for (size_t row = 0;; row++) {
            float* l = logits.get() + row * (size_t)vocab;
            for (const auto& p : guard.penalties())
                l[p.first] -= p.second;
            token = fmt::pick_token(l, vocab, grammar, ctx->pieces);
            if (token < 0) {
                fprintf(stderr, "dots_scribe: no legal continuation after %d tokens\n", n_new);
                return false;
            }
            const std::string& piece = ctx->pieces[(size_t)token];
            grammar.feed(piece);
            guard.advance(token, piece);
            drafter.advance(token, piece);
            json += piece;
            // Only the end-of-turn token may follow a closed object, so stop here.
            n_new++;
            finished = grammar.done() || n_new >= max_new;
            if (finished || row + 1 >= batch.size() || batch[row + 1] != token)
                break;
            n_past++; // the cache already holds this one
        }
        if (finished)
            break;

        batch.assign(1, token);
        if (drafting) {
            fmt::Grammar ahead = grammar;
            for (int32_t t : drafter.draft(grammar.text_closed())) {
                if ((int)batch.size() >= QWEN3_ASR_KV_ROWS_MAX || n_new + (int)batch.size() >= max_new ||
                    !ahead.accepts(ctx->pieces[(size_t)t]))
                    break;
                ahead.feed(ctx->pieces[(size_t)t]);
                batch.push_back(t);
            }
        }
        const int n = (int)batch.size();
        if (n_past + n > capacity) {
            capacity = std::min(std::max(capacity + capacity / 2, n_past + n), n_prompt + max_new);
            if (!qwen3_asr_kv_grow(ctx->lm, capacity)) {
                fprintf(stderr, "dots_scribe: out of memory for the KV cache after %d tokens\n", n_new);
                break; // keep the finished segments
            }
        }
        floats embeds(qwen3_asr_embed_tokens(ctx->lm, batch.data(), n));
        logits.reset(embeds ? qwen3_asr_run_llm_kv_all(ctx->lm, embeds.get(), n, n_past, &vocab) : nullptr);
        if (!logits)
            return false;
        n_past++;
        n_passes++;
    }
    if (bench_enabled())
        fprintf(stderr, "  dots_scribe_bench: prompt %d, generated %d tokens in %d passes\n", n_prompt, n_new,
                n_passes);
    return true;
}

} // namespace

extern "C" dots_scribe_params dots_scribe_default_params(void) {
    dots_scribe_params p = {};
    p.n_threads = 4;
    p.verbosity = 1;
    p.use_gpu = true;
    p.flash_attn = true;
    return p;
}

extern "C" dots_scribe_context* dots_scribe_init_from_file(const char* path, dots_scribe_params params) {
    if (!path)
        return nullptr;
    std::unique_ptr<dots_scribe_context> ctx(new dots_scribe_context());
    ctx->params = params;
    if (!load_metadata(ctx.get(), path))
        return nullptr;
    qwen3_asr_context_params lp = qwen3_asr_context_default_params();
    lp.n_threads = params.n_threads;
    lp.verbosity = params.verbosity;
    lp.use_gpu = params.use_gpu;
    lp.flash_attn = params.flash_attn;
    // A 20-minute meeting is some 30k tokens. Copying that much history on
    // every step cost ~1 s/token at 16k on a 4-core x86; the views cost ~0.13 s.
    lp.view_kv_on_cpu = true;
    ctx->lm = qwen3_asr_init_from_file(path, lp);
    return ctx->lm ? ctx.release() : nullptr;
}

extern "C" void dots_scribe_free(dots_scribe_context* ctx) {
    if (!ctx)
        return;
    qwen3_asr_free(ctx->lm);
    delete ctx;
}

extern "C" void dots_scribe_set_max_new_tokens(dots_scribe_context* ctx, int n) {
    if (ctx)
        ctx->max_new_tokens = n;
}

extern "C" float* dots_scribe_compute_mel(dots_scribe_context* ctx, const float* samples, int n_samples,
                                          int* out_n_mels, int* out_T) {
    return ctx ? qwen3_asr_compute_mel(ctx->lm, samples, n_samples, out_n_mels, out_T) : nullptr;
}

// Convolutions run per second and attention per encoder_window, so whole
// windows can be encoded in separate calls with the same result. That bounds
// the N x N attention mask, which one 40-minute call would grow to 4 GB.
extern "C" float* dots_scribe_encode(dots_scribe_context* ctx, const float* mel, int n_mels, int T, int* out_N,
                                     int* out_dim) {
    if (!ctx || !mel || n_mels <= 0 || T <= 0)
        return nullptr;
    const int step = ctx->encoder_window * kEncoderWindows;
    const int total = fmt::audio_slots(T);
    float* out = nullptr;
    int done = 0, dim = 0;
    std::vector<float> part;
    for (int t0 = 0; t0 < T; t0 += step) {
        const int len = std::min(step, T - t0);
        part.resize((size_t)n_mels * len);
        for (int m = 0; m < n_mels; m++)
            std::memcpy(part.data() + (size_t)m * len, mel + (size_t)m * T + t0, (size_t)len * sizeof(float));
        int n = 0;
        floats enc(qwen3_asr_run_encoder(ctx->lm, part.data(), n_mels, len, &n, &dim));
        if (enc && !out)
            out = (float*)std::malloc((size_t)total * dim * sizeof(float));
        if (!enc || !out || n != fmt::audio_slots(len)) {
            fprintf(stderr, "dots_scribe: encoder failed at mel frame %d\n", t0);
            std::free(out);
            return nullptr;
        }
        std::memcpy(out + (size_t)done * dim, enc.get(), (size_t)n * dim * sizeof(float));
        done += n;
    }
    if (out_N)
        *out_N = done;
    if (out_dim)
        *out_dim = dim;
    return out;
}

extern "C" int32_t* dots_scribe_prompt_ids(dots_scribe_context* ctx, int T, int* out_n) {
    if (!ctx || T <= 0)
        return nullptr;
    const std::vector<int32_t> ids = fmt::build_prompt(ctx->prompt_prefix, ctx->prompt_suffix, ctx->digit_ids,
                                                       ctx->audio_pad_id, T, ctx->marker_interval_s);
    int32_t* out = (int32_t*)std::malloc(ids.size() * sizeof(int32_t));
    if (!out)
        return nullptr;
    std::memcpy(out, ids.data(), ids.size() * sizeof(int32_t));
    if (out_n)
        *out_n = (int)ids.size();
    return out;
}

extern "C" float* dots_scribe_prefill_logits(dots_scribe_context* ctx, const float* audio_embeds, int N, int dim, int T,
                                             int* out_vocab) {
    if (!ctx || !audio_embeds || T <= 0)
        return nullptr;
    const std::vector<int32_t> ids = fmt::build_prompt(ctx->prompt_prefix, ctx->prompt_suffix, ctx->digit_ids,
                                                       ctx->audio_pad_id, T, ctx->marker_interval_s);
    if (!qwen3_asr_kv_init(ctx->lm, (int)ids.size() + 1))
        return nullptr;
    return prefill(ctx, ids, audio_embeds, N, dim, out_vocab).release();
}

extern "C" dots_scribe_result* dots_scribe_transcribe(dots_scribe_context* ctx, const float* samples, int n_samples) {
    if (!ctx || !samples || n_samples <= 0)
        return nullptr;
    std::unique_ptr<result_impl> r(new result_impl());

    std::vector<std::pair<size_t, size_t>> windows;
    if (n_samples <= fmt::kMaxSeconds * kSampleRate)
        windows.emplace_back(0, (size_t)n_samples);
    else
        windows = audio_chunking::split_at_energy_minima(
            samples, (size_t)n_samples, (size_t)fmt::kRecommendedSeconds * kSampleRate, (size_t)30 * kSampleRate);
    if (windows.size() > 1 && ctx->params.verbosity >= 1)
        fprintf(stderr,
                "dots_scribe: %.0f minutes exceed the model's 40-minute limit; transcribing %zu passes. Speakers are "
                "numbered per pass, so one person gets a new number in each\n",
                (double)n_samples / kSampleRate / 60.0, windows.size());

    int first_speaker = 1;
    for (size_t w = 0; w < windows.size(); w++) {
        const size_t begin = windows[w].first, n = windows[w].second - begin;
        if (n < (size_t)kSampleRate / 100) // shorter than one mel frame
            continue;
        std::string json;
        if (!decode_window(ctx, samples + begin, (int)n, json)) {
            if (r->answers.empty())
                return nullptr;
            r->truncated = true;
            fprintf(stderr,
                    "dots_scribe: pass %zu of %zu failed; keeping the passes before it. Nothing after %.0f s "
                    "is transcribed\n",
                    w + 1, windows.size(), (double)begin / kSampleRate);
            break;
        }
        fmt::Transcript t = fmt::parse(json, (double)n / kSampleRate);
        if (!t.complete) {
            r->truncated = true;
            fprintf(stderr,
                    "dots_scribe: the answer was cut off before it finished; %zu complete segments kept. Raise the "
                    "token limit or use shorter audio\n",
                    t.turns.size());
        }
        if (t.out_of_range > 0 && ctx->params.verbosity >= 1)
            fprintf(stderr, "dots_scribe: dropped %d segment(s) placed after the end of the audio\n", t.out_of_range);
        int last_speaker = first_speaker - 1;
        const int64_t offset_cs = (int64_t)(begin * 100 / kSampleRate);
        int late_ends = 0;
        double first_late_s = 0;
        for (fmt::Turn& turn : t.turns) {
            dots_scribe_segment s = {};
            s.t0_cs = turn.t0_cs + offset_cs;
            s.t1_cs = turn.t1_cs + offset_cs;
            s.speaker_id = first_speaker + turn.speaker;
            s.window = (int)w;
            last_speaker = std::max(last_speaker, s.speaker_id);
            if (turn.late_end && late_ends++ == 0)
                first_late_s = (double)s.t0_cs / 100.0;
            r->rows.push_back(s);
            r->texts.push_back(std::move(turn.text));
        }
        if (late_ends > 0 && ctx->params.verbosity >= 1)
            fprintf(stderr,
                    "dots_scribe: warning: %d segment(s) ended more than 1 s after the end of the audio and were "
                    "shortened, the first at %.2f s; the transcript may be wrong there\n",
                    late_ends, first_late_s);
        first_speaker = last_speaker + 1;
        if (!r->answers.empty())
            r->answers += '\n';
        r->answers += json;
    }
    for (size_t i = 0; i < r->rows.size(); i++)
        r->rows[i].text = r->texts[i].c_str();
    r->n_segments = (int)r->rows.size();
    r->segments = r->rows.data();
    r->n_windows = (int)windows.size();
    r->json = r->answers.c_str();
    return r.release();
}

extern "C" void dots_scribe_result_free(dots_scribe_result* result) {
    delete static_cast<result_impl*>(result);
}
