// crispasr_backend_voxtral4b.cpp — adapter for Voxtral-Mini-4B-Realtime-2602.
//
// Note: despite the shared "voxtral" naming, the 4B Realtime variant is a
// STREAMING architecture that does NOT fit the voxtral 3B prompt template.
// Differences from voxtral 3B:
//
//   * Prompt is just BOS + STREAMING_PAD×(32+delay_tokens), not Tekken text
//   * Audio encoder output is ADDED element-wise to token embeddings at
//     each position (not spliced as a replacement)
//   * The decode loop continues to add the next adapter frame to every
//     generated token's embedding — this is the streaming mechanism
//   * Output tokens with id < 1000 are control tokens (STREAMING_PAD,
//     STREAMING_WORD, etc.) and must be filtered from the transcript
//
// Because of these differences, this backend cannot use the shared
// crispasr_llm_pipeline.h template. The pipeline is implemented inline here,
// following examples/voxtral4b-main/main.cpp.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"
#include "core/beam_decode.h"
#include "core/kv_slots.h"
#include "core/greedy_decode.h"

#include "voxtral4b.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

class Voxtral4bBackend : public CrispasrBackend {
public:
    Voxtral4bBackend() = default;
    ~Voxtral4bBackend() override { Voxtral4bBackend::shutdown(); }

    const char* name() const override { return "voxtral4b"; }

    uint32_t capabilities() const override {
        // CAP_TEMPERATURE is REAL here, unlike the 3B voxtral adapter: this
        // adapter runs its OWN decode loop (see transcribe()) and sets
        // dec_cfg.temperature / .seed / .frequency_penalty from params before
        // calling core_greedy_decode::sample_temp. `temperature` not appearing
        // in src/voxtral4b.cpp proves nothing — the loop lives here, not there,
        // and searching only the backend .cpp is how this cap briefly got
        // removed in a7354b7d.
        return CAP_TIMESTAMPS_CTC | CAP_AUTO_DOWNLOAD | CAP_TEMPERATURE | CAP_PUNCTUATION_TOGGLE | CAP_FLASH_ATTN |
               CAP_TOKEN_CONFIDENCE | CAP_BEAM_SEARCH | CAP_DIARIZE | CAP_PARALLEL_PROCESSORS;
    }

    bool init(const whisper_params& p) override {
        auto cp = voxtral4b_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);

        ctx_ = voxtral4b_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[voxtral4b]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;

        // ---- Pad audio for the streaming model ----
        // Each "token" = hop_length * conv_stride * downsample_factor =
        // 160 * 2 * 4 = 1280 samples. The 4B Realtime encoder expects left
        // padding of 32 tokens plus right-alignment + 10 tokens of right
        // padding (matching the reference voxtral.c implementation).
        // right_align ensures T_mel % 8 == 0 (required by the stack-4 projector),
        // so any non-negative N_RIGHT_PAD_TOKENS value is safe.
        constexpr int SAMPLES_PER_TOKEN = 1280;
        constexpr int N_LEFT_PAD_TOKENS = 32;
        constexpr int N_RIGHT_PAD_TOKENS = 10;
        const int left_pad = N_LEFT_PAD_TOKENS * SAMPLES_PER_TOKEN;
        const int right_align = (SAMPLES_PER_TOKEN - (n_samples % SAMPLES_PER_TOKEN)) % SAMPLES_PER_TOKEN;
        const int right_pad = right_align + N_RIGHT_PAD_TOKENS * SAMPLES_PER_TOKEN;

        std::vector<float> padded(left_pad + (size_t)n_samples + right_pad, 0.0f);
        std::memcpy(padded.data() + left_pad, samples, (size_t)n_samples * sizeof(float));

        // ---- Mel ----
        int n_mels = 0, T_mel = 0;
        float* mel = voxtral4b_compute_mel(ctx_, padded.data(), (int)padded.size(), &n_mels, &T_mel);
        if (!mel) {
            fprintf(stderr, "crispasr[voxtral4b]: mel failed\n");
            return out;
        }

        // ---- Encoder ----
        int N_enc = 0, pdim = 0;
        float* audio_embeds = voxtral4b_run_encoder(ctx_, mel, n_mels, T_mel, &N_enc, &pdim);
        free(mel);
        if (!audio_embeds) {
            fprintf(stderr, "crispasr[voxtral4b]: encoder failed\n");
            return out;
        }

        // ---- Prompt: BOS + STREAMING_PAD × (32 + delay_tokens) ----
        // The 4B Realtime encoder produces adapter frames that are ADDED to
        // the prompt token embeddings (and later to the tail embedding each
        // decode step — that's the streaming mechanism).
        const int delay_tokens = 6;                 // 480 ms default
        const int T_prompt = 1 + 32 + delay_tokens; // 39

        std::vector<int32_t> prompt_ids(T_prompt);
        prompt_ids[0] = 1; // BOS
        for (int i = 1; i < T_prompt; i++)
            prompt_ids[i] = 32; // STREAMING_PAD

        float* prompt_embeds = voxtral4b_embed_tokens(ctx_, prompt_ids.data(), T_prompt);
        if (!prompt_embeds) {
            free(audio_embeds);
            fprintf(stderr, "crispasr[voxtral4b]: embed failed\n");
            return out;
        }

        const int n_fill = std::min(N_enc, T_prompt);
        for (int i = 0; i < n_fill; i++) {
            for (int j = 0; j < pdim; j++) {
                prompt_embeds[(size_t)i * pdim + j] += audio_embeds[(size_t)i * pdim + j];
            }
        }

        // ---- KV cache + best-of-N streaming decode ----
        if (!voxtral4b_kv_init(ctx_, 4096)) {
            free(prompt_embeds);
            free(audio_embeds);
            fprintf(stderr, "crispasr[voxtral4b]: kv_init failed\n");
            return out;
        }

        constexpr int EOS = 2;
        core_greedy_decode::Config dec_cfg;
        dec_cfg.max_new_tokens = params.max_new_tokens > 0 ? params.max_new_tokens : 512;
        dec_cfg.eos_id = EOS;
        dec_cfg.temperature = params.temperature;
        dec_cfg.frequency_penalty = params.frequency_penalty;
        dec_cfg.seed = params.seed;

        const int n_runs = (params.temperature > 0.0f && params.best_of > 1) ? params.best_of : 1;
        core_greedy_decode::Result best_dec;
        double best_score = -1.0;

        for (int run = 0; run < n_runs; run++) {
            voxtral4b_kv_reset(ctx_);

            int n_t = 0, vocab = 0;
            float* logits = voxtral4b_run_llm_kv(ctx_, prompt_embeds, T_prompt, 0, &n_t, &vocab);
            if (!logits) {
                free(prompt_embeds);
                free(audio_embeds);
                fprintf(stderr, "crispasr[voxtral4b]: prefill failed (run %d/%d)\n", run + 1, n_runs);
                return out;
            }
            if (run == 0)
                dec_cfg.vocab_size = vocab;

            if (params.beam_size > 1) {
                // Beam search via replay-from-prefix. The replay lambda
                // embeds each suffix token, injects the corresponding
                // audio adapter frame (same offset logic as the pre_hook),
                // and forwards through the LLM.
                auto replay = [&](voxtral4b_context* c, const int32_t* toks, int n, int prompt_len) -> float* {
                    const int d = pdim;
                    std::vector<float> embeds((size_t)n * d);
                    for (int i = 0; i < n; i++) {
                        float* e = voxtral4b_embed_tokens(c, &toks[i], 1);
                        if (!e)
                            return nullptr;
                        std::memcpy(embeds.data() + (size_t)i * d, e, d * sizeof(float));
                        std::free(e);
                        // Inject audio adapter frame at position prompt_len + i
                        int apos = prompt_len + i;
                        if (apos < N_enc) {
                            for (int j = 0; j < d; j++)
                                embeds[(size_t)i * d + j] += audio_embeds[(size_t)apos * d + j];
                        }
                    }
                    float* lg = voxtral4b_run_llm_kv(c, embeds.data(), n, prompt_len, nullptr, nullptr);
                    return lg; // already malloc'd
                };
                core_beam_decode::Config bcfg;
                bcfg.max_new_tokens = dec_cfg.max_new_tokens;
                bcfg.eos_id = EOS;
                bcfg.vocab_size = vocab;
                bcfg.beam_size = params.beam_size;
                bcfg.prompt_len = T_prompt;
                core_kv_slots::keep_words(bcfg, ctx_, voxtral4b_kv_tensors);
                auto br = core_beam_decode::run_with_probs(ctx_, logits, replay, bcfg);
                free(logits);

                // Convert beam result to greedy result format
                core_greedy_decode::Result dec;
                dec.tokens.reserve(br.tokens.size());
                dec.probs.reserve(br.probs.size());
                for (size_t i = 0; i < br.tokens.size(); i++) {
                    dec.tokens.push_back(br.tokens[i]);
                    dec.probs.push_back(br.probs[i]);
                }

                double sum = 0.0;
                int cnt = 0;
                for (size_t i = 0; i < dec.probs.size(); i++) {
                    if ((int32_t)dec.tokens[i] == EOS)
                        break;
                    sum += (double)dec.probs[i];
                    cnt++;
                }
                const double score = (cnt > 0) ? (sum / cnt) : 0.0;
                if (run == 0 || score > best_score) {
                    best_score = score;
                    best_dec = std::move(dec);
                }
            } else {
                int next = 0;
                float next_p = 1.0f;
                if (dec_cfg.temperature > 0.0f) {
                    std::mt19937_64 seed_rng((dec_cfg.seed != 0 ? dec_cfg.seed : (uint64_t)std::random_device{}()) ^
                                             (uint64_t)(run * 0x9E3779B97F4A7C15ull));
                    next = core_greedy_decode::sample_temp(logits, vocab, dec_cfg.temperature, seed_rng);
                } else {
                    next = core_greedy_decode::argmax(logits, vocab);
                }
                next_p = core_greedy_decode::softmax_of(logits, vocab, next, logits[next]);
                free(logits);

                // Streaming pre-forward hook: add the next audio encoder frame
                // to the tail embedding before each LLM forward step.
                int adapter_pos = T_prompt;
                auto pre_hook = [&](int /*step*/, float* tail) -> bool {
                    if (adapter_pos >= N_enc)
                        return false;
                    for (int j = 0; j < pdim; j++)
                        tail[j] += audio_embeds[(size_t)adapter_pos * pdim + j];
                    adapter_pos++;
                    return true;
                };

                auto dec = core_greedy_decode::run_with_probs(ctx_,
                                                              /*first_token=*/next,
                                                              /*first_prob=*/next_p,
                                                              /*initial_n_past=*/T_prompt, voxtral4b_embed_tokens,
                                                              voxtral4b_run_llm_kv, pre_hook, dec_cfg);

                double sum = 0.0;
                int cnt = 0;
                for (size_t i = 0; i < dec.probs.size(); i++) {
                    if ((int32_t)dec.tokens[i] == EOS)
                        break;
                    sum += (double)dec.probs[i];
                    cnt++;
                }
                const double score = (cnt > 0) ? (sum / cnt) : 0.0;
                if (run == 0 || score > best_score) {
                    best_score = score;
                    best_dec = std::move(dec);
                }
            }
        }
        free(prompt_embeds);
        free(audio_embeds);

        if (!params.no_prints && n_runs > 1)
            fprintf(stderr, "crispasr[voxtral4b]: best-of-%d picked score=%.4f\n", n_runs, best_score);

        // ---- Detokenize, filtering streaming control tokens (id < 1000) ----
        std::string transcript;
        std::vector<crispasr_token> tok_vec;
        for (size_t i = 0; i < best_dec.tokens.size(); i++) {
            int32_t id = best_dec.tokens[i];
            if (id == EOS)
                break;
            if (id < 1000)
                continue; // skip STREAMING_PAD / STREAMING_WORD / etc.
            int len = 0;
            const uint8_t* bytes = voxtral4b_token_text(ctx_, id, &len);
            if (bytes && len > 0) {
                std::string piece((const char*)bytes, (size_t)len);
                transcript.append(piece);
                crispasr_token tok;
                tok.id = id;
                tok.text = std::move(piece);
                tok.confidence = (i < best_dec.probs.size()) ? best_dec.probs[i] : -1.0f;
                tok_vec.push_back(std::move(tok));
            }
        }
        while (!transcript.empty() && (transcript.front() == ' ' || transcript.front() == '\t')) {
            transcript.erase(transcript.begin());
        }
        while (!transcript.empty() && (transcript.back() == ' ' || transcript.back() == '\t')) {
            transcript.pop_back();
        }

        crispasr_segment seg;
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs + (int64_t)((double)n_samples / 16000.0 * 100.0);
        seg.text = transcript;
        seg.tokens = std::move(tok_vec);
        out.push_back(std::move(seg));
        return out;
    }

    void transcribe_streaming(const float* samples, int n_samples, int64_t /*t_offset_cs*/,
                              const whisper_params& params, crispasr_stream_callback on_text) override {
        if (!ctx_)
            return;

        // Beam and best-of-N require the full token list before scoring — fall back.
        if (params.beam_size > 1 || (params.temperature > 0.0f && params.best_of > 1)) {
            CrispasrBackend::transcribe_streaming(samples, n_samples, 0, params, on_text);
            return;
        }

        // ---- Pad ----
        constexpr int SAMPLES_PER_TOKEN = 1280;
        constexpr int N_LEFT_PAD_TOKENS = 32;
        constexpr int N_RIGHT_PAD_TOKENS = 10;
        const int left_pad = N_LEFT_PAD_TOKENS * SAMPLES_PER_TOKEN;
        const int right_align = (SAMPLES_PER_TOKEN - (n_samples % SAMPLES_PER_TOKEN)) % SAMPLES_PER_TOKEN;
        const int right_pad = right_align + N_RIGHT_PAD_TOKENS * SAMPLES_PER_TOKEN;
        std::vector<float> padded(left_pad + (size_t)n_samples + right_pad, 0.0f);
        std::memcpy(padded.data() + left_pad, samples, (size_t)n_samples * sizeof(float));

        // ---- Mel → encoder ----
        int n_mels = 0, T_mel = 0;
        float* mel = voxtral4b_compute_mel(ctx_, padded.data(), (int)padded.size(), &n_mels, &T_mel);
        if (!mel)
            return;
        int N_enc = 0, pdim = 0;
        float* audio_embeds = voxtral4b_run_encoder(ctx_, mel, n_mels, T_mel, &N_enc, &pdim);
        free(mel);
        if (!audio_embeds)
            return;

        // ---- Prompt ----
        const int delay_tokens = 6;
        const int T_prompt = 1 + 32 + delay_tokens;
        std::vector<int32_t> prompt_ids(T_prompt);
        prompt_ids[0] = 1; // BOS
        for (int i = 1; i < T_prompt; i++)
            prompt_ids[i] = 32; // STREAMING_PAD
        float* prompt_embeds = voxtral4b_embed_tokens(ctx_, prompt_ids.data(), T_prompt);
        if (!prompt_embeds) {
            free(audio_embeds);
            return;
        }
        const int n_fill = std::min(N_enc, T_prompt);
        for (int i = 0; i < n_fill; i++)
            for (int j = 0; j < pdim; j++)
                prompt_embeds[(size_t)i * pdim + j] += audio_embeds[(size_t)i * pdim + j];

        // ---- Prefill ----
        if (!voxtral4b_kv_init(ctx_, 4096)) {
            free(prompt_embeds);
            free(audio_embeds);
            return;
        }
        constexpr int EOS = 2;
        int n_t = 0, vocab = 0;
        float* logits = voxtral4b_run_llm_kv(ctx_, prompt_embeds, T_prompt, 0, &n_t, &vocab);
        free(prompt_embeds);
        if (!logits) {
            free(audio_embeds);
            return;
        }

        core_greedy_decode::Config dec_cfg;
        dec_cfg.max_new_tokens = params.max_new_tokens > 0 ? params.max_new_tokens : 512;
        dec_cfg.eos_id = EOS;
        dec_cfg.vocab_size = vocab;
        dec_cfg.temperature = params.temperature;
        dec_cfg.frequency_penalty = params.frequency_penalty;
        dec_cfg.seed = params.seed;

        int first_token = 0;
        float first_prob = 1.0f;
        if (params.temperature > 0.0f) {
            std::mt19937_64 rng((params.seed != 0 ? params.seed : (uint64_t)std::random_device{}()));
            first_token = core_greedy_decode::sample_temp(logits, vocab, params.temperature, rng);
        } else {
            first_token = core_greedy_decode::argmax(logits, vocab);
        }
        first_prob = core_greedy_decode::softmax_of(logits, vocab, first_token, logits[first_token]);
        free(logits);

        // ---- Streaming decode with audio adapter injection ----
        int adapter_pos = T_prompt;
        auto pre_hook = [&](int /*step*/, float* tail) -> bool {
            if (adapter_pos >= N_enc)
                return false;
            for (int j = 0; j < pdim; j++)
                tail[j] += audio_embeds[(size_t)adapter_pos * pdim + j];
            adapter_pos++;
            return true;
        };

        std::string accumulated;
        auto token_cb = [&](int32_t id, float /*prob*/) {
            if (id == EOS)
                return;
            if (id < 1000)
                return; // STREAMING_PAD / control tokens
            int len = 0;
            const uint8_t* bytes = voxtral4b_token_text(ctx_, id, &len);
            if (!bytes || len <= 0)
                return;
            accumulated.append((const char*)bytes, (size_t)len);
            on_text(accumulated, false);
        };

        core_greedy_decode::run_with_probs_cb(ctx_, first_token, first_prob, T_prompt, voxtral4b_embed_tokens,
                                              voxtral4b_run_llm_kv, pre_hook, token_cb, dec_cfg);
        free(audio_embeds);

        // Trim leading whitespace
        while (!accumulated.empty() && (accumulated.front() == ' ' || accumulated.front() == '\t'))
            accumulated.erase(accumulated.begin());
        on_text(accumulated, true);
    }

    void shutdown() override {
        if (ctx_) {
            voxtral4b_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    voxtral4b_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_voxtral4b_backend() {
    return std::unique_ptr<CrispasrBackend>(new Voxtral4bBackend());
}
