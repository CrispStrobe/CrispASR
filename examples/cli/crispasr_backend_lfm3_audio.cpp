// crispasr_backend_lfm3_audio.cpp — adapter for LiquidAI LFM3-Audio-2B (#743).
//
// Speech in, text out: log-mel → Conv2d downsampler + 17-layer LFM2 encoder →
// projector → 24-layer LFM3 hybrid backbone → greedy text decode. The model is
// steered only by its system prompt ("Perform ASR in German." / "Perform
// ASR."); see lfm3_audio_asr_prompt() in src/lfm3_audio_prompt.cpp.
//
// The session C ABI (src/crispasr_c_api.cpp, `s->lfm3_audio_ctx`) re-implements
// this dispatch inline — keep the prompt precedence below identical there.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "lfm3_audio.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

class Lfm3AudioBackend : public CrispasrBackend {
public:
    Lfm3AudioBackend() = default;
    ~Lfm3AudioBackend() override { Lfm3AudioBackend::shutdown(); }

    const char* name() const override { return "lfm3-audio"; }

    // Capability decisions (each is a claim about CLI post-processing that the
    // diff harness cannot check — HARD RULE 3c):
    //   CAP_PUNCTUATION_NATIVE  the LLM decoder emits punctuated, cased text.
    //       Without it crispasr_should_auto_enable_punctuation() would auto-run
    //       FireRedPunc (Chinese + English only) over German/Arabic/... output.
    //       An explicit --punc-model still works; the cap gates the auto path.
    //   CAP_LANGUAGE_DETECT     with `-l auto` the system prompt is the
    //       language-agnostic "Perform ASR." and the model infers the language
    //       itself, so the CLI must NOT download/run whisper-tiny LID first
    //       (crispasr_run.cpp `has_native_lid`). This is the "detection happens
    //       inside transcribe()" meaning of the cap (crispasr_backend.h), as for
    //       hojo-asr / mimo-asr; params.language stays "auto" and maps to
    //       "Perform ASR." below.
    //   CAP_AUTO_DOWNLOAD       registry entry cstr/lfm3-audio-2b-GGUF.
    // Deliberately NOT declared:
    //   CAP_UNBOUNDED_INPUT     autoregressive decoder whose KV cache grows with
    //       the input; keep the CLI's default 30 s chunking.
    //   timestamps / word timestamps / diarize / translate / beam / temperature
    //       — the runtime API (src/lfm3_audio.h) exposes none of them.
    //   CAP_TTS                 speech output: MaskGIT depth decoder + LiquidCodec
    //       (needs the codec companion GGUF; --codec-model or next to the model).
    uint32_t capabilities() const override {
        return CAP_AUTO_DOWNLOAD | CAP_PUNCTUATION_NATIVE | CAP_LANGUAGE_DETECT | CAP_TTS;
    }

    int tts_sample_rate() const override { return 24000; }

    // TTS: "Perform TTS in <language> using a <female|male> voice." with the model
    // card's sampling settings (temperature 1.0, top-k 128, repetition penalty 1.1).
    // -l picks the language, --voice female|male the voice, --seed the RNG.
    std::vector<float> synthesize(const std::string& text, const whisper_params& params) override {
        if (!ctx_ || text.empty())
            return {};
        if (!params.tts_codec_model.empty())
            lfm3_audio_set_codec_path(ctx_, params.tts_codec_model.c_str());
        lfm3_audio_tts_params tp = lfm3_audio_tts_default_params();
        const bool lang_set = !params.language.empty() && params.language != "auto";
        tp.language = lang_set ? params.language.c_str() : nullptr;
        if (params.tts_voice == "female" || params.tts_voice == "male")
            tp.voice = params.tts_voice.c_str();
        else if (!params.tts_voice.empty())
            fprintf(stderr, "crispasr[lfm3-audio]: --voice must be 'female' or 'male' (got '%s'); using female\n",
                    params.tts_voice.c_str());
        tp.seed = params.seed;
        int n = 0;
        float* pcm = lfm3_audio_synthesize(ctx_, text.c_str(), tp, &n);
        if (!pcm || n <= 0) {
            free(pcm);
            return {};
        }
        std::vector<float> out(pcm, pcm + n);
        free(pcm);
        return out;
    }

    bool init(const whisper_params& p) override {
        lfm3_audio_context_params lp = lfm3_audio_context_default_params();
        lp.n_threads = p.n_threads;
        lp.verbosity = p.no_prints ? 0 : 1;
        lp.use_gpu = crispasr_backend_should_use_gpu(p);

        ctx_ = lfm3_audio_init_from_file(p.model.c_str(), lp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[lfm3-audio]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        return true;
    }

    std::vector<crispasr_segment> transcribe(const float* samples, int n_samples, int64_t t_offset_cs,
                                             const whisper_params& params) override {
        std::vector<crispasr_segment> out;
        if (!ctx_)
            return out;

        // System prompt precedence: explicit --ask (free-form instruction, e.g.
        // a translation or audio-QA request) > language → "Perform ASR in X." >
        // "Perform ASR." (auto / unset: the model infers the language).
        std::string sys;
        if (!params.ask.empty()) {
            sys = params.ask;
        } else {
            const char* lang =
                (params.language.empty() || params.language == "auto") ? nullptr : params.language.c_str();
            char* p = lfm3_audio_asr_prompt(lang);
            if (p) {
                sys = p;
                free(p);
            }
            if (lang && sys == "Perform ASR." && !warned_lang_) {
                fprintf(stderr,
                        "crispasr[lfm3-audio]: language '%s' is not known to the model; using \"Perform ASR.\" "
                        "(the model infers the language)\n",
                        lang);
                warned_lang_ = true;
            }
        }

        // 0 = the runtime's own default (1024); forward --max-new-tokens only
        // when the user set it so the CLI's generic 512 never shrinks it (#292).
        const int max_tokens = params.max_new_tokens_explicit ? params.max_new_tokens : 0;
        char* text = lfm3_audio_transcribe(ctx_, samples, n_samples, sys.empty() ? nullptr : sys.c_str(), max_tokens);
        if (!text)
            return out;

        crispasr_segment seg;
        seg.text = text;
        seg.t0 = t_offset_cs;
        seg.t1 = t_offset_cs + (int64_t)((double)n_samples * 100.0 / 16000.0);
        free(text);

        out.push_back(std::move(seg));
        return out;
    }

    void shutdown() override {
        if (ctx_) {
            lfm3_audio_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    lfm3_audio_context* ctx_ = nullptr;
    bool warned_lang_ = false;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_lfm3_audio_backend() {
    return std::make_unique<Lfm3AudioBackend>();
}
