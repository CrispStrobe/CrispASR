// crispasr_backend_pokka_tts.cpp -- adapter for bgub/pokka (Pokka / Pokka Mini TTS, Apache-2.0, 24 kHz).
//
// Single-GGUF runtime (models/convert-pokka-to-gguf.py): Prefix-LM backbone + LSD flow head + Pokka Vocos +
// Mimi encoder + built-in voice presets + tokenizer + English frontend assets. All text handling (normalizer,
// lexicon, chunking, pauses, fades) happens inside pokka_tts_synthesize, so this adapter only maps CLI
// options: -l <lang[-VARIETY]> (e.g. en, en-GB), --voice <preset id | lang | variety>, --seed, --temperature.
//
// Stage 1 (docs/pokka/PLAN.md): built-in presets only; a .wav --voice (Mimi-encoder cloning) is passed to the
// runtime, which reports an error until cloning is implemented -- CAP_VOICE_CLONING is NOT claimed yet.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "crispasr_model_mgr_cli.h"
#include "whisper_params.h"

#include "pokka_tts.h"

#include "core/audio_resample.h"
#include "core/wav_reader.h"

#include <cctype>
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

    uint32_t capabilities() const override { return CAP_TTS | CAP_AUTO_DOWNLOAD | CAP_TEMPERATURE; }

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

    std::vector<float> synthesize(const std::string& text, const whisper_params& params) override {
        if (!ctx_ || text.empty())
            return {};
        if (params.temperature > 0.0f)
            pokka_tts_set_temperature(ctx_, params.temperature);
        if (params.seed != 0)
            pokka_tts_set_seed(ctx_, params.seed);

        // -l carries language and optional variety ("en", "en-GB"); "auto" means English in stage 1.
        const std::string lang = (params.language.empty() || params.language == "auto") ? "en" : params.language;

        if (params.tts_voice != last_voice_key_) {
            int rc = 0;
            if (params.tts_voice.empty()) {
                rc = pokka_tts_set_voice(ctx_, lang.c_str(), nullptr); // language / variety default preset
            } else if (ends_with_ci(params.tts_voice, ".wav")) {
                std::vector<float> ref;
                int sr = 0;
                if (!crispasr::core::read_wav_mono_pcm16(params.tts_voice, ref, sr) || ref.empty()) {
                    fprintf(stderr, "crispasr[pokka-tts]: failed to read voice reference '%s'\n",
                            params.tts_voice.c_str());
                    return {};
                }
                if (sr != 24000)
                    ref = core_audio::resample_polyphase(ref.data(), (int)ref.size(), sr, 24000);
                rc = pokka_tts_set_voice_pcm(ctx_, ref.data(), (int)ref.size());
            } else {
                rc = pokka_tts_set_voice(ctx_, params.tts_voice.c_str(), nullptr);
            }
            if (rc != 0) {
                fprintf(stderr, "crispasr[pokka-tts]: cannot use voice '%s' (rc=%d)\n", params.tts_voice.c_str(), rc);
                return {};
            }
            last_voice_key_ = params.tts_voice;
        }

        int n = 0;
        float* pcm = pokka_tts_synthesize(ctx_, text.c_str(), lang.c_str(), nullptr, &n);
        if (!pcm || n <= 0)
            return {};
        std::vector<float> out(pcm, pcm + n);
        pokka_tts_pcm_free(pcm);
        return out;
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
