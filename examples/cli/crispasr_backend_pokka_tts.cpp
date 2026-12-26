// crispasr_backend_pokka_tts.cpp -- adapter for bgub/pokka (Pokka / Pokka Mini TTS, Apache-2.0, 24 kHz).
//
// Single-GGUF runtime (models/convert-pokka-to-gguf.py): Prefix-LM backbone + LSD flow head + Pokka Vocos +
// Mimi encoder + built-in voice presets + tokenizer + English frontend assets. All text handling (normalizer,
// lexicon, chunking, pauses, fades) happens inside pokka_tts_synthesize, so this adapter only maps CLI
// options: -l <lang[-VARIETY]> (e.g. en, en-GB), --voice <preset id | lang | variety | ref.wav>, --seed,
// --temperature. A .wav --voice is resampled to 24 kHz and cloned through the GGUF's Mimi encoder (first 5 s).

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "crispasr_model_mgr_cli.h"
#include "whisper_params.h"

#include "crispasr_cache.h"
#include "pokka_tts.h"

#include "core/audio_resample.h"
#include "core/wav_reader.h"

#include <cctype>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

static bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size())
        return false;
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower((unsigned char)s[s.size() - suffix.size() + i]) != std::tolower((unsigned char)suffix[i]))
            return false;
    }
    return true;
}

class PokkaTTSBackend : public CrispasrBackend {
public:
    PokkaTTSBackend() = default;
    ~PokkaTTSBackend() override { PokkaTTSBackend::shutdown(); }

    const char* name() const override { return "pokka-tts"; }

    uint32_t capabilities() const override { return CAP_TTS | CAP_AUTO_DOWNLOAD | CAP_TEMPERATURE | CAP_VOICE_CLONING; }

    int tts_sample_rate() const override { return 24000; }

    std::vector<crispasr_segment> transcribe(const float* /*samples*/, int /*n_samples*/, int64_t /*t_offset_cs*/,
                                             const whisper_params& /*params*/) override {
        fprintf(stderr, "crispasr[pokka-tts]: transcription is not supported by this backend\n");
        return {};
    }

    bool init(const whisper_params& p) override {
        pokka_tts_context_params cp = pokka_tts_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p); // forward --gpu/--no-gpu (moonshine "encoder gap")
        if (p.seed != 0)
            cp.seed = p.seed; // 0 = keep upstream's default seed 470
        // The CLI's --temperature defaults to 0 (greedy ASR); Pokka's noise temperature defaults to 0.25.
        if (p.temperature > 0.0f)
            cp.temperature = p.temperature;

        std::string model_path =
            crispasr_resolve_model_cli(p.model, p.backend, p.no_prints, p.cache_dir, p.auto_download, "");
        ctx_ = pokka_tts_init_from_file(model_path.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[pokka-tts]: failed to load model '%s'\n", model_path.c_str());
            return false;
        }
        return true;
    }

    // Japanese companions from cstr/pokka-ja-dict: the Open JTalk dictionary (required) and Sudachi (upstream's
    // homograph readings; without it ~0.3 % of spans read differently). Same consent rule as models (#570): cached
    // files are used as-is, missing ones download only with --auto-download or an interactive "yes".
    bool fetch_ja(const whisper_params& p, bool need_dict, bool need_sudachi) {
        struct Companion {
            const char* file;
            const char* size;
            int (*set)(struct pokka_tts_context*, const char*);
            bool need;
            std::string path;
        };
        static const char* kBase = "https://huggingface.co/cstr/pokka-ja-dict/resolve/main/";
        static const char* kTag = "crispasr[pokka-tts]";
        Companion cs[] = {{"pokka-ja-sudachi.gguf", "~193 MB", pokka_tts_set_ja_sudachi, need_sudachi, {}},
                          {"pokka-ja-dict.gguf", "~103 MB", pokka_tts_set_ja_dict, need_dict, {}}};
        std::string missing;
        for (auto& c : cs)
            if (c.need && crispasr_cache::probe_cached_file(c.file, p.cache_dir).empty())
                missing += std::string(missing.empty() ? "" : ", ") + c.file + " (" + c.size + ")";
        bool consent = missing.empty() || p.auto_download;
        if (!consent) {
#ifdef _WIN32
            const bool tty = _isatty(_fileno(stdin)) != 0;
#else
            const bool tty = isatty(fileno(stdin)) != 0;
#endif
            if (tty) {
                fprintf(stderr, "%s: Japanese needs %s, not cached.\n  Download now? [Y/n] ", kTag, missing.c_str());
                fflush(stderr);
                char line[16] = {0};
                consent = fgets(line, sizeof(line), stdin) && (line[0] == '\n' || line[0] == 'y' || line[0] == 'Y');
            }
        }
        for (auto& c : cs) {
            if (!c.need)
                continue;
            if (!crispasr_cache::probe_cached_file(c.file, p.cache_dir).empty() || consent)
                c.path = crispasr_cache::ensure_cached_file(c.file, (std::string(kBase) + c.file).c_str(), p.no_prints,
                                                            kTag, p.cache_dir);
            if (!c.path.empty() && c.set(ctx_, c.path.c_str()) != 0)
                c.path.clear();
        }
        if (need_sudachi && cs[0].path.empty())
            fprintf(stderr,
                    "%s: Sudachi companion %s not available: Japanese readings follow pyopenjtalk-plus without its "
                    "Sudachi pass (CRISPASR_POKKA_JA_SUDACHI, or --auto-download).\n",
                    kTag, cs[0].file);
        if (need_dict && cs[1].path.empty()) {
            fprintf(stderr,
                    "%s: Japanese text needs the Open JTalk dictionary %s. Pass --auto-download to fetch it, or set "
                    "CRISPASR_POKKA_JA_DICT to a downloaded copy (%s%s).\n",
                    kTag, cs[1].file, kBase, cs[1].file);
            return false;
        }
        return true;
    }

    // Sampling settings, voice and the Japanese companions for one synthesis; false = nothing to synthesize.
    bool prepare(const std::string& text, const whisper_params& params, const std::string& lang) {
        if (!ctx_ || text.empty())
            return false;
        if (params.temperature > 0.0f)
            pokka_tts_set_temperature(ctx_, params.temperature);
        if (params.seed != 0)
            pokka_tts_set_seed(ctx_, params.seed);

        if (params.tts_voice != last_voice_key_) {
            int rc = 0;
            if (params.tts_voice.empty()) {
                rc = pokka_tts_set_voice(ctx_, nullptr, nullptr); // per-synthesis language / variety default
            } else if (ends_with_ci(params.tts_voice, ".wav")) {
                std::vector<float> ref;
                int sr = 0;
                if (!crispasr::core::read_wav_mono_pcm16(params.tts_voice, ref, sr) || ref.empty()) {
                    fprintf(stderr, "crispasr[pokka-tts]: failed to read voice reference '%s'\n",
                            params.tts_voice.c_str());
                    return false;
                }
                if (sr != 24000)
                    ref = core_audio::resample_polyphase(ref.data(), (int)ref.size(), sr, 24000);
                rc = pokka_tts_set_voice_pcm(ctx_, ref.data(), (int)ref.size());
            } else {
                rc = pokka_tts_set_voice(ctx_, params.tts_voice.c_str(), nullptr);
            }
            if (rc != 0) {
                fprintf(stderr, "crispasr[pokka-tts]: cannot use voice '%s' (rc=%d)\n", params.tts_voice.c_str(), rc);
                return false;
            }
            last_voice_key_ = params.tts_voice;
        }

        {
            const bool need_dict = pokka_tts_needs_japanese_dict(ctx_, text.c_str(), lang.c_str()) != 0;
            const bool need_sudachi = pokka_tts_needs_japanese_sudachi(ctx_, text.c_str(), lang.c_str()) != 0;
            if ((need_dict || need_sudachi) && !fetch_ja(params, need_dict, need_sudachi))
                return false;
        }
        return true;
    }

    // -l carries language and optional variety ("de", "pt-BR", "en-GB"); "auto" detects it from the text.
    static std::string lang_of(const whisper_params& params) {
        return params.language.empty() ? "auto" : params.language;
    }

    std::vector<float> synthesize(const std::string& text, const whisper_params& params) override {
        const std::string lang = lang_of(params);
        if (!prepare(text, params, lang))
            return {};
        int n = 0;
        float* pcm = pokka_tts_synthesize(ctx_, text.c_str(), lang.c_str(), nullptr, &n);
        if (!pcm || n <= 0)
            return {};
        std::vector<float> out(pcm, pcm + n);
        pokka_tts_pcm_free(pcm);
        return out;
    }

    // --tts-stream: upstream's stream(): audio blocks as the frames are generated (first after ~0.25 s of audio).
    void synthesize_streaming(const std::string& text, const whisper_params& params,
                              crispasr_pcm_stream_callback cb) override {
        const std::string lang = lang_of(params);
        if (!prepare(text, params, lang))
            return;
        pokka_tts_synthesize_stream(
            ctx_, text.c_str(), lang.c_str(), nullptr,
            [](const float* pcm, int n, int is_final, void* u) -> int {
                (*(crispasr_pcm_stream_callback*)u)(pcm, n, is_final != 0);
                return 0;
            },
            &cb);
    }

    void shutdown() override {
        if (ctx_) {
            pokka_tts_free(ctx_);
            ctx_ = nullptr;
        }
        last_voice_key_ = "\x01"; // force voice selection on the next init
    }

private:
    pokka_tts_context* ctx_ = nullptr;
    std::string last_voice_key_ = "\x01";
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_pokka_tts_backend() {
    return std::unique_ptr<CrispasrBackend>(new PokkaTTSBackend());
}
