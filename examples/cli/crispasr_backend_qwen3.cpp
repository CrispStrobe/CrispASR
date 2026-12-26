// crispasr_backend_qwen3.cpp — adapter for Qwen/Qwen3-ASR-0.6B.
//
// Pipeline: mel -> encoder -> ChatML prompt (tokenized via BPE) with
// <|audio_pad|> placeholders -> embed + splice encoder frames -> KV
// prefill -> greedy decode -> GPT-2 byte-encoded detokenize.
//
// Qwen3's token_text() returns GPT-2 byte-encoded strings rather than
// raw bytes — decoded via core_bpe::token_bytes_to_utf8().
//
// Direct port of examples/qwen3-asr-main/main.cpp wrapped in the
// CrispasrBackend interface.

#include "crispasr_backend.h"
#include "core/qwen3_prompt.h"
#include "crispasr_backend_utils.h"
#include "crispasr_lid_cli.h"
#include "whisper_params.h"
#include "core/bpe.h"
#include "core/greedy_decode.h"
#include "core/beam_decode.h"
#include "core/kv_slots.h"
#include "core/ngram_loop_fix.h"
#include "core/gguf_loader.h"
#include "core/qwen3_stream.h"
#include "core/qwen3_stream_model.h"

#include "qwen3_asr.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// Thin alias — delegates to core_bpe::token_bytes_to_utf8().
std::string decode_token(const std::string& s) {
    return core_bpe::token_bytes_to_utf8(s);
}

class Qwen3Backend : public CrispasrBackend {
public:
    explicit Qwen3Backend(bool context_enabled) : context_enabled_(context_enabled) {}
    ~Qwen3Backend() override { Qwen3Backend::shutdown(); }

    const char* name() const override { return "qwen3"; }
    bool honours_context() const override { return context_enabled_; }

    uint32_t capabilities() const override {
        // CAP_LANGUAGE_DETECT: with no language forced, the prompt has no
        // assistant prefill and the model writes its own "language <Name>
        // <asr_text>" header, exactly as qwen_asr's transcribe() does; the
        // detokenizer below strips it and reports the language. Without the
        // cap the CLI ran whisper-tiny LID first and, when that model was
        // not cached, defaulted to "en" and forced "language English" —
        // which makes Qwen3-ASR checkpoints TRANSLATE German/French/
        // Spanish/Arabic speech into English (R2T2 FLEURS check, #445).
        return CAP_LANGUAGE_DETECT | CAP_TIMESTAMPS_CTC | CAP_AUTO_DOWNLOAD | CAP_TEMPERATURE | CAP_PUNCTUATION_TOGGLE |
               CAP_FLASH_ATTN | CAP_TOKEN_CONFIDENCE | CAP_TRANSLATE | CAP_SRC_TGT_LANGUAGE | CAP_DIARIZE |
               CAP_PARALLEL_PROCESSORS | CAP_BEAM_SEARCH;
    }

    bool init(const whisper_params& p) override {
        auto cp = qwen3_asr_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);
        ctx_ = qwen3_asr_init_from_file(p.model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[qwen3]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        if (gguf_context* meta = core_gguf::open_metadata(p.model.c_str())) {
            stream_recipe_ = core_gguf::kv_str(meta, "qwen3asr.streaming_recipe", "");
            gguf_free(meta);
        }
        raon_ = qwen3_asr_is_raon_speech(ctx_);
        return true;
    }

    // #455 Raon-Speech has its own front end (8 s chunks at 24 kHz, per-chunk
    // mel, 12.5 Hz frames, EmbeddingAdaptor); everything else is Qwen3-ASR's.
    float* encode_audio(const float* samples, int n_samples, int* N_enc, int* pdim) {
        if (raon_)
            return qwen3_asr_raon_encode(ctx_, samples, n_samples, N_enc, pdim);
        int n_mels = 0, T_mel = 0;
        float* mel = qwen3_asr_compute_mel(ctx_, samples, n_samples, &n_mels, &T_mel);
        if (!mel)
            return nullptr;
        float* emb = qwen3_asr_run_encoder(ctx_, mel, n_mels, T_mel, N_enc, pdim);
        free(mel);
        return emb;
    }

    // Raon-Speech has no language / translation / hotword conditioning: its
    // STT prompt is fixed (en + ko are recognised automatically). Say so once
    // instead of silently dropping the flags (docs/contributing.md 9b).
    static void warn_raon_ignored_flags(const whisper_params& params) {
        static bool warned = false;
        if (warned || params.no_prints)
            return;
        std::string ignored;
        if (!params.language.empty() && params.language != "auto")
            ignored += " --language " + params.language;
        if (params.translate)
            ignored += " --translate";
        if (!params.hotwords.empty())
            ignored += " --hotwords";
        if (ignored.empty())
            return;
        warned = true;
        fprintf(stderr,
                "crispasr[raon-speech]: the model has no language/translation/hotword conditioning "
                "(English and Korean are recognised automatically); ignored:%s. "
                "Use --ask to change the instruction.\n",
                ignored.c_str());
    }

    // RaonPipeline.stt: no system turn; the instruction follows the audio.
    // --ask replaces the default instruction (the model is instruction-tuned).
    static std::string raon_prompt(int N_enc, const std::string& ask) {
        std::string text = "<|im_start|>user\n<|audio_start|>";
        text.reserve(text.size() + (size_t)N_enc * 13 + 96);
        for (int i = 0; i < N_enc; i++)
            text += "<|audio_pad|>"; // id 151676 (= Raon's <|audio_input_placeholder|>)
        text += "<|audio_end|>";
        text += ask.empty() ? std::string("Transcribe the audio into text") : ask;
        text += "<|im_end|>\n<|im_start|>assistant\n";
        return text;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        force_lang_name_.clear();
        auto out = transcribe_once(samples, n_samples, t_offset_cs, params);
        // Safety net for auto language: a coarsely quantized LLM can write the
        // "language <Name>" header and then no transcript (#445: plain-Q4_K
        // Qwen3-ASR GGUFs). Retry once with that language forced, the same
        // prompt qwen_asr builds for a known language.
        const bool auto_lang = params.language.empty() || params.language == "auto";
        const size_t b0 = last_detected_.find_first_not_of(" \t");
        std::string lc = b0 == std::string::npos ? "" : last_detected_.substr(b0);
        for (auto& c : lc)
            c = (char)std::tolower((unsigned char)c);
        // Force the header in the canonical Title-Case form qwen_asr prompts with ("language Japanese"):
        // the ja-anime fine-tune writes its own header as "language japanese" and, forced back in that
        // lowercase form, runs away on CPU ("2位3位4位..."), while "language Japanese" transcribes.
        std::string lang_name = lc;
        for (size_t i = 0; i < lang_name.size(); i++)
            if (i == 0 || lang_name[i - 1] == ' ')
                lang_name[i] = (char)std::toupper((unsigned char)lang_name[i]);
        bool no_text = true;
        for (const auto& sg : out)
            if (sg.text.find_first_not_of(" \n\t") != std::string::npos)
                no_text = false;
        const bool can_force = auto_lang && !raon_ && params.ask.empty() && !params.translate;
        const bool have_header = !lc.empty() && lc != "none";
        if (can_force && no_text && have_header) {
            if (!params.no_prints)
                fprintf(stderr, "crispasr[qwen3]: empty transcript after 'language %s'; retrying with it forced\n",
                        lang_name.c_str());
            force_lang_name_ = lang_name;
            out = transcribe_once(samples, n_samples, t_offset_cs, params);
            force_lang_name_.clear();
        } else if (can_force && last_ran_out_) {
            // Runaway decode in auto mode: the model used every token without
            // ending ("2位3位4位..." on a Japanese clip from the ja-anime
            // fine-tune on CPU). Fine-tunes trained only on the forced-language
            // prompt are not reliable at writing their own header, and a header
            // from a decode that then ran away is suspect too. Force the
            // language from the external LID this CLI ran for Qwen3 before it
            // declared CAP_LANGUAGE_DETECT; the model's own header only when
            // that LID is off or fails.
            std::string name;
            const char* source = "LID";
            const bool lid_off = params.lid_backend == "off" || params.lid_backend == "none";
            if (!lid_off) {
                crispasr_lid_result lid;
                if (crispasr_detect_language_cli(samples, n_samples, params, lid) && !lid.lang_code.empty())
                    name = crispasr_iso_to_english_lang(lid.lang_code);
            }
            if (name.empty() && have_header) {
                name = lang_name;
                source = "the model's own header";
            }
            if (!name.empty()) {
                if (!params.no_prints)
                    fprintf(stderr,
                            "crispasr[qwen3]: auto-language decode ran out of tokens; retrying with 'language %s' "
                            "(from %s)\n",
                            name.c_str(), source);
                force_lang_name_ = name;
                out = transcribe_once(samples, n_samples, t_offset_cs, params);
                force_lang_name_.clear();
            }
        }
        return out;
    }

    std::vector<crispasr_segment> transcribe_once(const float* samples, int n_samples, int64_t t_offset_cs,
                                                  const whisper_params& params) {
        last_detected_.clear();
        last_ran_out_ = false;
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;

        // ---- Mel + encoder ----
        int N_enc = 0, pdim = 0;
        float* audio_embeds = encode_audio(samples, n_samples, &N_enc, &pdim);
        if (!audio_embeds) {
            fprintf(stderr, "crispasr[qwen3]: encoder failed\n");
            return out;
        }

        // ---- ChatML prompt: <|im_start|>system\n[SYS]<|im_end|>\n
        //                     <|im_start|>user\n<|audio_start|>
        //                     <|audio_pad|> x N
        //                     <|audio_end|><|im_end|>\n
        //                     <|im_start|>assistant\n[PREFILL]
        // Blueprint contract (qwen_asr inference/qwen3_asr.py
        // _build_text_prompt): a forced language is expressed as an
        // ASSISTANT-TURN PREFILL "language <Name><asr_text>" appended
        // after the generation prompt — the model then emits transcript
        // text only and structurally cannot answer "language none"
        // (issue #218's empty-output escape). The system turn carries
        // only the optional context/ask string.
        //
        // For --translate we put a plain English instruction in the
        // SYSTEM turn ("Translate the speech to TGT.") — a CrispASR
        // extension; qwen3-asr honours system-prompt control.
        // ISO-639-1 codes are mapped to plain English names via
        // crispasr_iso_to_english_lang — qwen3 reads the prompt
        // literally and a bare "de" would be read as Spanish ("de" =
        // "of"). CRISPASR_QWEN3_SYSPROMPT_LANG=1 restores the legacy
        // "Transcribe the speech in X." system-turn form.
        const bool legacy_lang_prompt = [] {
            const char* e = getenv("CRISPASR_QWEN3_SYSPROMPT_LANG");
            return e && atoi(e) != 0;
        }();
        std::string sys_instruction;
        std::string assistant_prefill;
        if (!params.ask.empty()) {
            // Note: qwen3-asr is an ASR-specific fine-tune that may
            // ignore arbitrary instructions and transcribe anyway.
            // voxtral 3B is better suited for audio Q&A.
            sys_instruction = params.ask;
        } else if (params.translate) {
            const std::string tgt =
                params.target_lang.empty() ? std::string("English") : crispasr_iso_to_english_lang(params.target_lang);
            sys_instruction = "Translate the speech to " + tgt + ".";
        } else if (!params.language.empty() && params.language != "auto") {
            if (legacy_lang_prompt)
                sys_instruction = "Transcribe the speech in " + crispasr_iso_to_english_lang(params.language) + ".";
            else
                assistant_prefill = "language " + crispasr_iso_to_english_lang(params.language) + "<asr_text>";
        }
        if (!force_lang_name_.empty() && assistant_prefill.empty() && sys_instruction.empty())
            assistant_prefill = "language " + force_lang_name_ + "<asr_text>";
        std::string text = core_qwen3_prompt::build(
            N_enc, core_qwen3_prompt::with_system_prefix(qwen3_asr_system_prefix(ctx_), sys_instruction), "",
            assistant_prefill, params.hotwords, context_enabled_ ? params.context : "");
        if (raon_) {
            warn_raon_ignored_flags(params);
            text = raon_prompt(N_enc, params.ask);
            assistant_prefill.clear();
        }

        int n_prompt = 0;
        int32_t* raw_ids = qwen3_asr_tokenize(ctx_, text.c_str(), &n_prompt);
        if (!raw_ids) {
            fprintf(stderr, "crispasr[qwen3]: tokenize failed\n");
            free(audio_embeds);
            return out;
        }
        std::vector<int32_t> ids(raw_ids, raw_ids + n_prompt);
        free(raw_ids);

        // Look up the audio_pad token id by tokenizing just the special token.
        int n_pad_id = 0;
        int32_t* pad_id_arr = qwen3_asr_tokenize(ctx_, "<|audio_pad|>", &n_pad_id);
        int audio_pad_id = -1;
        if (pad_id_arr && n_pad_id >= 1)
            audio_pad_id = pad_id_arr[0];
        free(pad_id_arr);
        if (audio_pad_id < 0) {
            fprintf(stderr, "crispasr[qwen3]: could not resolve <|audio_pad|> id\n");
            free(audio_embeds);
            return out;
        }

        // ---- Embed + splice ----
        float* text_embeds = qwen3_asr_embed_tokens(ctx_, ids.data(), (int)ids.size());
        if (!text_embeds) {
            fprintf(stderr, "crispasr[qwen3]: embed failed\n");
            free(audio_embeds);
            return out;
        }
        int spliced = 0;
        for (size_t i = 0; i < ids.size() && spliced < N_enc; i++) {
            if (ids[i] == audio_pad_id) {
                std::memcpy(text_embeds + i * pdim, audio_embeds + (size_t)spliced * pdim, pdim * sizeof(float));
                spliced++;
            }
        }
        free(audio_embeds);

        // ---- KV cache + best-of-N decode ----
        // Blueprint default max_new_tokens=512 (qwen_asr Qwen3ASRModel).
        // KV sized to the actual prompt + decode budget — a fixed 4096 caps
        // unchunked audio at ~5 min (12.9 audio tokens/s).
        const int prompt_len = (int)ids.size();
        const int max_new = params.max_new_tokens > 0 ? params.max_new_tokens : 512;
        if (!qwen3_asr_kv_init(ctx_, std::max(4096, prompt_len + max_new + 16))) {
            free(text_embeds);
            fprintf(stderr, "crispasr[qwen3]: kv_init failed\n");
            return out;
        }

        // Qwen3 EOS tokens: <|im_end|> (id unknown — look up via tokenize).
        int eos_id = -1;
        int n_eos = 0;
        int32_t* eos_arr = qwen3_asr_tokenize(ctx_, "<|im_end|>", &n_eos);
        if (eos_arr && n_eos >= 1)
            eos_id = eos_arr[0];
        free(eos_arr);

        // ---- Beam search path ----
        if (params.beam_size > 1) {
            qwen3_asr_kv_reset(ctx_);
            int n_t = 0, vocab = 0;
            float* logits = qwen3_asr_run_llm_kv(ctx_, text_embeds, prompt_len, 0, &n_t, &vocab);
            free(text_embeds);
            if (!logits) {
                fprintf(stderr, "crispasr[qwen3]: prefill failed\n");
                return out;
            }
            if (raon_ && eos_id >= 0 && eos_id < vocab)
                logits[(size_t)(n_t - 1) * vocab + eos_id] = -INFINITY; // disable_eos_on_first_output
            const float* last_logits = logits + (n_t - 1) * vocab;

            auto replay = [this](qwen3_asr_context* /*ctx*/, const int32_t* toks, int n, int pl) -> float* {
                float* emb = qwen3_asr_embed_tokens(ctx_, toks, n);
                if (!emb)
                    return nullptr;
                int nt2 = 0, v2 = 0;
                float* lg = qwen3_asr_run_llm_kv(ctx_, emb, n, pl, &nt2, &v2);
                std::free(emb);
                return lg;
            };

            core_beam_decode::Config cfg;
            cfg.max_new_tokens = max_new;
            cfg.eos_id = eos_id;
            cfg.vocab_size = vocab;
            cfg.beam_size = params.beam_size;
            cfg.prompt_len = prompt_len;

            core_kv_slots::keep_words(cfg, ctx_, qwen3_asr_kv_tensors);
            auto beam_r = core_beam_decode::run_with_probs(ctx_, last_logits, replay, cfg);
            free(logits);

            // Feed beam result into the shared detokenize path below
            core_greedy_decode::Result best_dec;
            best_dec.tokens.assign(beam_r.tokens.begin(), beam_r.tokens.end());
            best_dec.probs = std::move(beam_r.probs);

            const std::vector<int32_t>& gen = best_dec.tokens;
            const std::vector<float>& probs = best_dec.probs;

            std::string transcript;
            std::string detected_language;
            bool capture_language = false;
            std::vector<crispasr_token> out_tokens;
            out_tokens.reserve(gen.size());
            for (size_t i = 0; i < gen.size(); i++) {
                const int32_t id = gen[i];
                if (id == eos_id)
                    break;
                const char* raw_piece = qwen3_asr_token_text(ctx_, id);
                if (!raw_piece || !*raw_piece)
                    continue;
                std::string raw = raw_piece;
                if (raw.size() >= 2 && raw[0] == '<' && raw[1] == '|')
                    continue;
                if (raw.size() >= 2 && raw[0] == '<' && raw.back() == '>')
                    continue;
                if (raw.size() >= 5 && raw[0] == '[' && raw[1] == 'P' && raw[2] == 'A' && raw[3] == 'D')
                    continue;
                std::string txt = decode_token(raw);
                if (!raon_ && assistant_prefill.empty() && raw == "language") {
                    capture_language = true;
                    continue;
                }
                if (capture_language) {
                    detected_language = txt;
                    last_detected_ = txt;
                    capture_language = false;
                    continue;
                }
                transcript += txt;
                crispasr_token tk;
                tk.id = id;
                tk.text = txt;
                tk.confidence = (i < probs.size()) ? probs[i] : 1.0f;
                out_tokens.push_back(std::move(tk));
            }

            crispasr_segment seg;
            size_t start = 0;
            while (start < transcript.size() && transcript[start] == ' ')
                start++;
            seg.text = transcript.substr(start);
            seg.tokens = std::move(out_tokens);
            if (!params.punctuation) {
                crispasr_strip_ascii_punctuation(seg.text);
                crispasr_lowercase_ascii(seg.text);
                for (auto& tk : seg.tokens) {
                    crispasr_strip_ascii_punctuation(tk.text);
                    crispasr_lowercase_ascii(tk.text);
                }
            }
            if (!seg.text.empty())
                out.push_back(std::move(seg));
            return out;
        }

        // ---- Greedy / best-of-N path ----
        core_greedy_decode::Config dec_cfg;
        dec_cfg.max_new_tokens = max_new;
        dec_cfg.eos_id = eos_id;
        dec_cfg.temperature = params.temperature;
        dec_cfg.frequency_penalty = params.frequency_penalty;
        dec_cfg.seed = params.seed;

        const int n_runs = (params.temperature > 0.0f && params.best_of > 1) ? params.best_of : 1;
        core_greedy_decode::Result best_dec;
        double best_score = -1.0;

        for (int run = 0; run < n_runs; run++) {
            qwen3_asr_kv_reset(ctx_);

            int n_t = 0, vocab = 0;
            float* logits = qwen3_asr_run_llm_kv(ctx_, text_embeds, prompt_len, 0, &n_t, &vocab);
            if (!logits) {
                fprintf(stderr, "crispasr[qwen3]: prefill failed (run %d/%d)\n", run + 1, n_runs);
                free(text_embeds);
                return out;
            }
            if (run == 0)
                dec_cfg.vocab_size = vocab;

            const int last_off = (n_t - 1) * vocab;
            if (raon_ && eos_id >= 0 && eos_id < vocab)
                logits[last_off + eos_id] = -INFINITY; // disable_eos_on_first_output
            int next = 0;
            float next_p = 1.0f;
            if (dec_cfg.temperature > 0.0f) {
                std::mt19937_64 seed_rng((dec_cfg.seed != 0 ? dec_cfg.seed : (uint64_t)std::random_device{}()) ^
                                         (uint64_t)(run * 0x9E3779B97F4A7C15ull));
                next = core_greedy_decode::sample_temp(logits + last_off, vocab, dec_cfg.temperature, seed_rng);
            } else {
                next = core_greedy_decode::argmax(logits + last_off, vocab);
            }
            next_p = core_greedy_decode::softmax_of(logits + last_off, vocab, next, logits[last_off + next]);

            free(logits);

            auto dec = core_greedy_decode::run_with_probs(ctx_,
                                                          /*first_token=*/next,
                                                          /*first_prob=*/next_p,
                                                          /*initial_n_past=*/(int)ids.size(), qwen3_asr_embed_tokens,
                                                          qwen3_asr_run_llm_kv, dec_cfg);

            double sum = 0.0;
            int cnt = 0;
            for (size_t i = 0; i < dec.probs.size(); i++) {
                if ((int32_t)dec.tokens[i] == eos_id)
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
        free(text_embeds);

        if (!params.no_prints && n_runs > 1)
            fprintf(stderr, "crispasr[qwen3]: best-of-%d picked score=%.4f\n", n_runs, best_score);

        // R2T2 can end immediately after the "language" token on real speech.
        // Retry this incomplete header once at the transcript marker. Keep
        // complete headers, including "language None", on the normal path.
        if (stream_recipe_ == "r2t2" && !raon_ && (params.language.empty() || params.language == "auto") &&
            params.ask.empty() && !params.translate && dec_cfg.temperature <= 0.0f && best_dec.tokens.size() == 2 &&
            best_dec.tokens.back() == eos_id) {
            const char* first_piece = qwen3_asr_token_text(ctx_, best_dec.tokens.front());
            if (first_piece && std::strcmp(first_piece, "language") == 0) {
                const int32_t tag = special_id("<asr_text>");
                float* tag_embed = tag >= 0 ? qwen3_asr_embed_tokens(ctx_, &tag, 1) : nullptr;
                int n_t = 0, vocab = 0;
                // Overwrite the generated "language" KV entry. The prompt
                // slots still hold the original context and encoded audio.
                float* logits =
                    tag_embed ? qwen3_asr_run_llm_kv(ctx_, tag_embed, 1, prompt_len, &n_t, &vocab) : nullptr;
                free(tag_embed);
                if (logits && n_t == 1 && vocab == dec_cfg.vocab_size) {
                    if (!params.no_prints)
                        fprintf(stderr, "crispasr[qwen3]: retrying incomplete R2T2 language header with <asr_text>\n");
                    const int next = core_greedy_decode::argmax(logits, vocab);
                    const float p = core_greedy_decode::softmax_of(logits, vocab, next, logits[next]);
                    best_dec = core_greedy_decode::run_with_probs(ctx_, next, p, prompt_len + 1, qwen3_asr_embed_tokens,
                                                                  qwen3_asr_run_llm_kv, dec_cfg);
                    assistant_prefill = "<asr_text>";
                }
                free(logits);
            }
        }

        const std::vector<int32_t>& gen = best_dec.tokens;
        const std::vector<float>& probs = best_dec.probs;
        last_ran_out_ = (int)gen.size() >= max_new && gen.back() != eos_id;

        // ---- Detokenize via GPT-2 byte decoder ----
        // Qwen3-ASR emits structured metadata tokens before the transcript:
        // special tokens like <|im_start|>, bracketed tags like <asr_text>,
        // and a "language <name>" prefix. Filter all of that out and keep
        // only the transcript itself.
        std::string transcript;
        std::string detected_language;
        bool capture_language = false;
        std::vector<crispasr_token> out_tokens;
        out_tokens.reserve(gen.size());
        for (size_t i = 0; i < gen.size(); i++) {
            const int32_t id = gen[i];
            if (id == eos_id)
                break;
            const char* raw_piece = qwen3_asr_token_text(ctx_, id);
            if (!raw_piece || !*raw_piece)
                continue;
            std::string raw = raw_piece;

            // Skip Qwen3 special tokens: <|im_start|>, <|audio_pad|>, ...
            if (raw.size() >= 2 && raw[0] == '<' && raw[1] == '|')
                continue;
            // Skip structured tags like <asr_text>, <punc>, ...
            if (raw.size() >= 2 && raw[0] == '<' && raw.back() == '>')
                continue;
            // Skip [PAD...] style placeholders if any leaked through.
            if (raw.size() >= 5 && raw[0] == '[' && raw[1] == 'P' && raw[2] == 'A' && raw[3] == 'D')
                continue;

            std::string txt = decode_token(raw);
            // "language <name>" metadata only appears when the assistant turn
            // was NOT prefilled — with the forced-language prefill the model
            // emits transcript text directly and a literal leading word
            // "language" must not be swallowed.
            if (!raon_ && assistant_prefill.empty() && txt == "language") {
                capture_language = true;
                continue;
            }
            if (capture_language) {
                size_t s = 0;
                while (s < txt.size() && (txt[s] == ' ' || txt[s] == '\t'))
                    s++;
                detected_language = txt.substr(s);
                last_detected_ = detected_language;
                capture_language = false;
                continue;
            }
            transcript += txt;

            crispasr_token ct;
            ct.id = id;
            ct.text = std::move(txt);
            ct.confidence = (i < probs.size()) ? probs[i] : -1.0f;
            out_tokens.push_back(std::move(ct));
        }

        // Trim leading whitespace left over from the prompt template.
        while (!transcript.empty() && (transcript.front() == ' ' || transcript.front() == '\n')) {
            transcript.erase(transcript.begin());
        }

        if (!params.no_prints && !detected_language.empty()) {
            // Map qwen3's English-name back to ISO-639-1 so downstream
            // tooling (test_lid regex, JSON output) sees a stable code.
            // p=1.000 because qwen3's LID is a deterministic LLM-output
            // capture, not a probabilistic classifier — there's no real
            // confidence to report.
            auto english_to_iso = [](const std::string& n) -> std::string {
                std::string s;
                s.reserve(n.size());
                for (char c : n)
                    s += (char)std::tolower((unsigned char)c);
                if (s == "english")
                    return "en";
                if (s == "german")
                    return "de";
                if (s == "french")
                    return "fr";
                if (s == "spanish")
                    return "es";
                if (s == "italian")
                    return "it";
                if (s == "portuguese")
                    return "pt";
                if (s == "russian")
                    return "ru";
                if (s == "japanese")
                    return "ja";
                if (s == "korean")
                    return "ko";
                if (s == "chinese")
                    return "zh";
                if (s == "dutch")
                    return "nl";
                if (s == "polish")
                    return "pl";
                return s; // fall through — caller tolerates unknown
            };
            const std::string code = english_to_iso(detected_language);
            fprintf(stderr, "crispasr[qwen3]: detected '%s' (p=1.000) via model output\n", code.c_str());
        }

        crispasr_segment seg;
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs + (int64_t)((double)n_samples / 16000.0 * 100.0);
        // Apply fix_loops to both text and tokens (#218)
        std::vector<std::string> tok_texts;
        for (auto& tk : out_tokens)
            tok_texts.push_back(tk.text);
        const std::vector<int> keep = core_ngram::fix_loops_keep_indices(tok_texts);
        seg.text = core_ngram::fix_loops(transcript);
        for (int ki : keep) {
            if (ki >= 0 && ki < (int)out_tokens.size())
                seg.tokens.push_back(std::move(out_tokens[ki]));
        }
        out.push_back(std::move(seg));
        return out;
    }

    void transcribe_streaming(const float* samples, int n_samples, int64_t t_offset_cs, const whisper_params& params,
                              crispasr_stream_callback on_text) override {
        (void)t_offset_cs; // For Qwen3 streaming we just stream text output
        if (!ctx_)
            return;

        // ---- Mel + encoder ----
        int N_enc = 0, pdim = 0;
        float* audio_embeds = encode_audio(samples, n_samples, &N_enc, &pdim);
        if (!audio_embeds)
            return;

        // ---- Prompt ---- (same blueprint contract as transcribe() above:
        // forced language = assistant-turn prefill, not a system instruction)
        const bool legacy_lang_prompt = [] {
            const char* e = getenv("CRISPASR_QWEN3_SYSPROMPT_LANG");
            return e && atoi(e) != 0;
        }();
        std::string sys_instruction;
        std::string assistant_prefill;
        if (!params.ask.empty()) {
            sys_instruction = params.ask;
        } else if (params.translate) {
            const std::string tgt =
                params.target_lang.empty() ? std::string("English") : crispasr_iso_to_english_lang(params.target_lang);
            sys_instruction = "Translate the speech to " + tgt + ".";
        } else if (!params.language.empty() && params.language != "auto") {
            if (legacy_lang_prompt)
                sys_instruction = "Transcribe the speech in " + crispasr_iso_to_english_lang(params.language) + ".";
            else
                assistant_prefill = "language " + crispasr_iso_to_english_lang(params.language) + "<asr_text>";
        }
        std::string text = core_qwen3_prompt::build(
            N_enc, core_qwen3_prompt::with_system_prefix(qwen3_asr_system_prefix(ctx_), sys_instruction), "",
            assistant_prefill, params.hotwords, context_enabled_ ? params.context : "");
        if (raon_) {
            warn_raon_ignored_flags(params);
            text = raon_prompt(N_enc, params.ask);
            assistant_prefill.clear();
        }

        int n_prompt = 0;
        int32_t* raw_ids = qwen3_asr_tokenize(ctx_, text.c_str(), &n_prompt);
        if (!raw_ids) {
            free(audio_embeds);
            return;
        }
        std::vector<int32_t> ids(raw_ids, raw_ids + n_prompt);
        free(raw_ids);

        // Look up the audio_pad token id by tokenizing just the special token.
        int n_pad_id = 0;
        int32_t* pad_id_arr = qwen3_asr_tokenize(ctx_, "<|audio_pad|>", &n_pad_id);
        int audio_pad_id = -1;
        if (pad_id_arr && n_pad_id >= 1)
            audio_pad_id = pad_id_arr[0];
        free(pad_id_arr);
        if (audio_pad_id < 0) {
            free(audio_embeds);
            return;
        }

        // ---- Embed + splice ----
        float* text_embeds = qwen3_asr_embed_tokens(ctx_, ids.data(), (int)ids.size());
        if (!text_embeds) {
            free(audio_embeds);
            return;
        }
        int spliced = 0;
        for (size_t i = 0; i < ids.size() && spliced < N_enc; i++) {
            if (ids[i] == audio_pad_id) {
                std::memcpy(text_embeds + i * pdim, audio_embeds + (size_t)spliced * pdim, pdim * sizeof(float));
                spliced++;
            }
        }
        free(audio_embeds);

        const int prompt_len = (int)ids.size();

        // ---- KV init ---- (dynamic sizing, same rationale as transcribe())
        const int stream_max_new = params.max_new_tokens > 0 ? params.max_new_tokens : 512;
        if (!qwen3_asr_kv_init(ctx_, std::max(4096, prompt_len + stream_max_new + 16))) {
            free(text_embeds);
            return;
        }

        int n_t = 0, vocab = 0;
        float* logits = qwen3_asr_run_llm_kv(ctx_, text_embeds, prompt_len, 0, &n_t, &vocab);
        if (!logits) {
            free(text_embeds);
            return;
        }

        int eos_id = -1;
        int n_eos = 0;
        int32_t* eos_arr = qwen3_asr_tokenize(ctx_, "<|im_end|>", &n_eos);
        if (eos_arr && n_eos >= 1)
            eos_id = eos_arr[0];
        free(eos_arr);
        if (eos_id < 0)
            eos_id = 151645; // Fallback

        core_greedy_decode::Config dec_cfg;
        dec_cfg.max_new_tokens = stream_max_new;
        dec_cfg.eos_id = eos_id;
        dec_cfg.vocab_size = vocab;
        dec_cfg.temperature = params.temperature;
        dec_cfg.frequency_penalty = params.frequency_penalty;
        dec_cfg.seed = params.seed;

        int first_token = 0;
        float first_prob = 1.0f;
        const int last_off = (n_t - 1) * vocab;
        if (raon_ && eos_id >= 0 && eos_id < vocab)
            logits[last_off + eos_id] = -INFINITY; // disable_eos_on_first_output
        if (params.temperature > 0.0f) {
            std::mt19937_64 seed_rng((params.seed != 0 ? params.seed : (uint64_t)std::random_device{}()) ^
                                     (uint64_t)0x9E3779B97F4A7C15ull);
            first_token = core_greedy_decode::sample_temp(logits + last_off, vocab, params.temperature, seed_rng);
        } else {
            first_token = core_greedy_decode::argmax(logits + last_off, vocab);
        }
        first_prob =
            core_greedy_decode::softmax_of(logits + last_off, vocab, first_token, logits[last_off + first_token]);
        free(logits);

        std::string accumulated_text;
        bool capture_language = false;

        auto token_cb = [&](int32_t id, float prob) {
            (void)prob;
            if (id == eos_id)
                return;
            const char* raw_piece = qwen3_asr_token_text(ctx_, id);
            if (!raw_piece || !*raw_piece)
                return;
            std::string raw = raw_piece;
            if (raw.size() >= 2 && raw[0] == '<' && raw[1] == '|')
                return;
            if (raw.size() >= 2 && raw[0] == '<' && raw.back() == '>')
                return;
            if (raw.size() >= 5 && raw[0] == '[' && raw[1] == 'P' && raw[2] == 'A' && raw[3] == 'D')
                return;
            std::string txt = decode_token(raw);
            if (!raon_ && txt == "language") {
                capture_language = true;
                return;
            }
            if (capture_language) {
                capture_language = false;
                return;
            }
            accumulated_text += txt;
            if (!accumulated_text.empty()) {
                on_text(accumulated_text, false);
            }
        };

        core_greedy_decode::run_with_probs_cb(ctx_, first_token, first_prob, prompt_len, qwen3_asr_embed_tokens,
                                              qwen3_asr_run_llm_kv, token_cb, dec_cfg);

        // Emit final
        if (!accumulated_text.empty()) {
            on_text(accumulated_text, true);
        } else {
            on_text("", true);
        }
    }

    // ---- Prefix-rollback streaming (#445, Confucius4-R2T2) ----------------
    //
    // One model call of the streaming algorithm (core/qwen3_stream.h): greedy
    // decode over ALL audio so far, with `assistant_suffix` appended after the
    // assistant generation prompt, at most max_new tokens, special tokens
    // skipped. This is the vLLM call in R2T2ASRModel.streaming_transcribe:
    // llm.generate({prompt: prompt_raw + prefix, audio}, temperature=0,
    // max_tokens, skip_special_tokens=True).
    std::string stream_generate(const std::vector<float>& audio, const std::string& assistant_suffix, int max_new) {
        return core_qwen3_stream_model::generate(ctx_, raon_, audio, assistant_suffix, max_new);
    }

    std::vector<int32_t> stream_encode(const std::string& utf8) {
        int n = 0;
        int32_t* a = qwen3_asr_tokenize(ctx_, utf8.c_str(), &n);
        std::vector<int32_t> v(a, a + (a ? n : 0));
        free(a);
        return v;
    }

    std::string stream_decode_bytes(const std::vector<int32_t>& ids) {
        std::string out;
        for (int32_t id : ids) {
            const char* piece = qwen3_asr_token_text(ctx_, id);
            if (piece)
                out += decode_token(piece);
        }
        return out;
    }

    std::unique_ptr<CrispasrRealtimeSession> create_realtime_session(const whisper_params& params) override;

    void shutdown() override {
        if (ctx_) {
            qwen3_asr_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    int special_id(const char* tok) {
        int n = 0;
        int32_t* a = qwen3_asr_tokenize(ctx_, tok, &n);
        const int id = (a && n == 1) ? a[0] : -1;
        free(a);
        return id;
    }

    qwen3_asr_context* ctx_ = nullptr;
    std::string stream_recipe_;   // GGUF qwen3asr.streaming_recipe ("r2t2" or "")
    bool last_ran_out_ = false;   // last greedy decode hit max_new_tokens without EOS
    std::string last_detected_;   // "language <Name>" header of the last decode ("" if none)
    std::string force_lang_name_; // set only for the empty-output retry in transcribe()
    bool raon_ = false;           // #455 Raon-Speech-9B GGUF
    bool context_enabled_;        // CLI context is supported only for Qwen3-ASR.
};

// Realtime session: Confucius4-R2T2's prefix-rollback streaming, driven by the
// example.py schedule. The per-chunk logic lives in core/qwen3_stream.h and is
// unit-tested there; this class only feeds it audio and the model call.
class Qwen3RealtimeSession final : public CrispasrRealtimeSession {
public:
    Qwen3RealtimeSession(Qwen3Backend* be, const whisper_params& p) : be_(be) {
        cfg_.unfixed_chunk_num = env_int("CRISPASR_QWEN3_STREAM_UNFIXED_CHUNKS", 0);
        cfg_.unfixed_token_num = env_int("CRISPASR_QWEN3_STREAM_UNFIXED_TOKENS", 1);
        step_ = 16 * env_int("CRISPASR_QWEN3_STREAM_STEP_MS", 160);
        lookahead_ = 16 * env_int("CRISPASR_QWEN3_STREAM_LOOKAHEAD_MS", 160);
        if (!p.language.empty() && p.language != "auto") {
            const std::string name = crispasr_iso_to_english_lang(p.language);
            std::u32string u;
            if (core_qwen3_stream::utf8_decode(name, u))
                cfg_.force_language = core_qwen3_stream::normalize_language_name(u);
        }
        hooks_.encode = [this](const std::string& s) { return be_->stream_encode(s); };
        hooks_.decode_bytes = [this](const std::vector<int32_t>& ids) { return be_->stream_decode_bytes(ids); };
        hooks_.generate = [this](const std::vector<float>& audio, const std::string& prefix, int max_new) {
            // prompt_raw carries "language X<asr_text>" when the language is forced.
            std::string suffix;
            if (!cfg_.force_language.empty())
                suffix = "language " + core_qwen3_stream::utf8_encode(cfg_.force_language) + "<asr_text>";
            return be_->stream_generate(audio, suffix + prefix, max_new);
        };
        // Qualified: the class is final, so this is the call that happens
        // anyway — spelled non-virtual (cppcheck virtualCallInConstructor).
        // cppcheck-suppress virtualCallInConstructor
        Qwen3RealtimeSession::reset();
    }

    bool append(const float* samples, int n_samples, bool flush, callback on_text) override {
        buffer_.insert(buffer_.end(), samples, samples + std::max(0, n_samples));
        while ((int)buffer_.size() >= sched_.next_chunk_samples()) {
            const int n = sched_.next_chunk_samples();
            const int max_new = sched_.max_new;
            const auto r = core_qwen3_stream::step(st_, hooks_, buffer_.data(), (size_t)n, max_new);
            buffer_.erase(buffer_.begin(), buffer_.begin() + n);
            trace("step", max_new, r);
            sched_.update(r.fixed_text);
            // Append-only, as R2T2's ws_server.py emits it: only the part of
            // the fixed (rolled-back) text beyond what was already committed,
            // measured by length, so a client can concatenate the deltas.
            if (r.fixed_text.size() > committed_.size()) {
                committed_ += r.fixed_text.substr(committed_.size());
                on_text(core_qwen3_stream::utf8_encode(committed_), false);
            }
        }
        if (flush) {
            const auto r = core_qwen3_stream::finish(st_, hooks_, buffer_.data(), buffer_.size(), sched_.first_max_new);
            if (r.counted)
                trace("finish", sched_.first_max_new, r);
            buffer_.clear();
            if (st_.text.size() > committed_.size())
                committed_ += st_.text.substr(committed_.size());
            on_text(core_qwen3_stream::utf8_encode(committed_), true);
        }
        return true;
    }

    void reset() override {
        st_ = core_qwen3_stream::State{};
        st_.cfg = cfg_;
        sched_.init(step_, lookahead_);
        buffer_.clear();
        committed_.clear();
    }

private:
    // CRISPASR_QWEN3_STREAM_TRACE=1: one JSON line per model call on stderr,
    // the same fields tools/kaggle/r2t2-stream-ref logs, for call-by-call diffs.
    void trace(const char* kind, int max_new, const core_qwen3_stream::StepResult& r) const {
        static const bool on = env_int("CRISPASR_QWEN3_STREAM_TRACE", 0) != 0;
        if (!on)
            return;
        auto esc = [](const std::u32string& u) {
            std::string s = core_qwen3_stream::utf8_encode(u), o;
            for (char c : s) {
                if (c == '"' || c == '\\')
                    o.push_back('\\');
                if (c == '\n') {
                    o += "\\n";
                    continue;
                }
                o.push_back(c);
            }
            return o;
        };
        fprintf(stderr,
                "QWEN3_STREAM {\"kind\":\"%s\",\"n_audio\":%zu,\"max_tokens\":%d,\"prefix\":\"%s\",\"gen_text\":\"%s\","
                "\"after_text\":\"%s\",\"after_fixed\":\"%s\",\"after_chunk_id\":%d}\n",
                kind, st_.audio_accum.size(), max_new, esc(r.prefix).c_str(), esc(r.gen_text).c_str(),
                esc(st_.text).c_str(), esc(r.fixed_text).c_str(), st_.chunk_id);
    }

    static int env_int(const char* name, int def) {
        const char* v = getenv(name);
        return (v && *v) ? atoi(v) : def;
    }

    Qwen3Backend* be_;
    core_qwen3_stream::Config cfg_;
    core_qwen3_stream::Hooks hooks_;
    core_qwen3_stream::State st_;
    core_qwen3_stream::Schedule sched_;
    std::vector<float> buffer_;
    std::u32string committed_; // append-only text already emitted
    int step_ = 2560, lookahead_ = 2560;
};

// Streaming is on for GGUFs converted with --streaming-recipe r2t2, or for
// any Qwen3-ASR model when CRISPASR_QWEN3_STREAM=1 (the recipe was tuned for
// R2T2; stock Qwen3-ASR's own streaming defaults differ).
std::unique_ptr<CrispasrRealtimeSession> Qwen3Backend::create_realtime_session(const whisper_params& params) {
    const char* force = getenv("CRISPASR_QWEN3_STREAM");
    const bool on = force ? atoi(force) != 0 : stream_recipe_ == "r2t2";
    if (!ctx_ || !on)
        return nullptr;
    return std::make_unique<Qwen3RealtimeSession>(this, params);
}

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_qwen3_backend(bool context_enabled) {
    return std::unique_ptr<CrispasrBackend>(new Qwen3Backend(context_enabled));
}
