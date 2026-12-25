// crispasr_backend_kokoro.cpp — adapter for hexgrad/Kokoro-82M and
// yl4579/StyleTTS2-LJSpeech (iSTFTNet TTS).
//
// Two-GGUF runtime: the talker GGUF (loaded from --model) and a
// per-voice GGUF (loaded via --voice). The talker carries 5 components
// (text_enc, BERT, predictor, decoder, generator); each voice GGUF
// stores one (style_pred, style_dec) reference vector indexed by
// phoneme length. Phonemizer: espeak-ng shell-out, with --tts-phonemes
// to bypass it.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "crispasr_voice_provenance.h"
#include "core/tts_voice_policy.h"
#include "whisper_params.h"

#include "kokoro.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Per-language model + voice routing lives in src/kokoro.cpp behind the
// crispasr_kokoro_* C ABI so wrappers (Python, Rust, Go, ...) can reuse
// the same policy. The CLI just shells out to those helpers and prints
// friendly messages on the side.

std::string kokoro_resolve_model(const std::string& lang, const std::string& model_path) {
    char out[1024] = {0};
    int rc = crispasr_kokoro_resolve_model_for_lang(model_path.c_str(), lang.c_str(), out, (int)sizeof(out));
    if (rc == 0) {
        fprintf(stderr,
                "crispasr[kokoro]: language 'de' — preferring German-trained "
                "backbone '%s' over '%s' (dida-80b/kokoro-german-hui-"
                "multispeaker-base, Apache-2.0; HUI corpus, CC0; see PLAN "
                "#56 opt 2b)\n",
                out, model_path.c_str());
        return out;
    }
    return model_path;
}

std::string kokoro_resolve_fallback_voice(const std::string& lang, const std::string& model_path,
                                          std::string* out_picked_name = nullptr) {
    char path[1024] = {0};
    char picked[64] = {0};
    int rc = crispasr_kokoro_resolve_fallback_voice(model_path.c_str(), lang.c_str(), path, (int)sizeof(path), picked,
                                                    (int)sizeof(picked));
    if (rc != 0)
        return {};
    if (out_picked_name)
        *out_picked_name = picked;
    return path;
}

// The published voice that speaks `lang` natively, or null. The American af_heart swallows the French r.
const char* native_voice(const std::string& lang) {
    const std::string base = lang.substr(0, lang.find_first_of("-_"));
    return base == "fr" ? "ff_siwis" : base == "es" ? "ef_dora" : nullptr;
}

// KittenTTS runs on this backend with voices of its own; Kokoro's make it babble.
bool is_kitten(const std::string& model_path) {
    const size_t slash = model_path.find_last_of("/\\");
    return model_path.compare(slash == std::string::npos ? 0 : slash + 1, 6, "kitten") == 0;
}

class KokoroBackend : public CrispasrBackend {
public:
    KokoroBackend() = default;
    ~KokoroBackend() override { KokoroBackend::shutdown(); }

    const char* name() const override { return "kokoro"; }

    uint32_t capabilities() const override { return CAP_TTS | CAP_AUTO_DOWNLOAD | CAP_TTS_SPEED; }

    std::vector<crispasr_segment> transcribe(const float* /*samples*/, int /*n_samples*/, int64_t /*t_offset_cs*/,
                                             const whisper_params& /*params*/) override {
        fprintf(stderr, "crispasr[kokoro]: transcription is not supported by this backend\n");
        return {};
    }

    bool init(const whisper_params& p) override {
        shutdown();
        kokoro_context_params cp = kokoro_context_default_params();
        cp.n_threads = p.n_threads;
        cp.verbosity = p.no_prints ? 0 : 1;
        cp.use_gpu = crispasr_backend_should_use_gpu(p);
        // Map -l/--language to the espeak-ng voice. "auto" keeps the default
        // (en-us) since espeak has no auto-detect mode.
        if (!p.language.empty() && p.language != "auto") {
            std::strncpy(cp.espeak_lang, p.language.c_str(), sizeof(cp.espeak_lang) - 1);
            cp.espeak_lang[sizeof(cp.espeak_lang) - 1] = '\0';
        }
        std::string resolved_model = kokoro_resolve_model(p.language, p.model);
        is_german_backbone_ = (resolved_model != p.model);
        ctx_ = kokoro_init_from_file(resolved_model.c_str(), cp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[kokoro]: failed to load model '%s'\n", resolved_model.c_str());
            return false;
        }
        return true;
    }

    std::vector<float> synthesize(const std::string& text, const whisper_params& params) override {
        if (!ctx_ || text.empty())
            return {};

        // Resolve the request independently of the voice already resident in
        // this model context (#634). Use the same bare-name resolver as the
        // server provenance/consent gate, so /v1/voices stems name the same GGUF
        // at both layers. Explicit CLI paths remain unchanged.
        // Resolution order: --voice (explicit) → language fallback → sibling
        // kokoro-voice-ff_siwis.gguf (French), -ef_dora.gguf (Spanish) or
        // -af_heart.gguf (auto-download companions).
        std::string voice_path = crispasr_voice::resolve_voice_path(params.tts_voice, params.tts_voice_dir);
        const bool kitten = is_kitten(params.model);
        if (voice_path.empty() && !kitten && !params.language.empty() && params.language != "auto" &&
            !crispasr_kokoro_lang_has_native_voice(params.language.c_str())) {
            std::string picked;
            voice_path = kokoro_resolve_fallback_voice(params.language, params.model, &picked);
            if (!voice_path.empty() && crispasr_kokoro_lang_is_german(params.language.c_str())) {
                const bool is_kikiri = picked == "df_victoria";
                if (is_german_backbone_) {
                    fprintf(stderr,
                            "crispasr[kokoro]: language 'de' — using %s voicepack on the "
                            "dida-80b German-trained backbone (Apache-2.0%s) — fully native "
                            "German signal path. See PLAN #56 opt 2b.\n",
                            picked.c_str(),
                            is_kikiri ? "; voicepack from kikiri-tts/kikiri-german-victoria"
                                      : "; voicepack from Tundragoon German fine-tune");
                } else {
                    fprintf(stderr,
                            "crispasr[kokoro]: language 'de' — using %s voicepack on the "
                            "official Kokoro-82M backbone. Predictor weights are still the "
                            "English-trained ones; for fully native German prosody, drop "
                            "kokoro-de-hui-base-f16.gguf next to the model. See PLAN #56.\n",
                            picked.c_str());
                }
            } else if (!voice_path.empty()) {
                fprintf(stderr,
                        "crispasr[kokoro]: no native Kokoro-82M voice for language '%s'; "
                        "using %s fallback (French speaker — prosody will sound "
                        "French-accented). See PLAN #56.\n",
                        params.language.c_str(), picked.empty() ? "ff_siwis" : picked.c_str());
            } else {
                fprintf(stderr,
                        "crispasr[kokoro]: no native Kokoro-82M voice for language '%s' "
                        "and no fallback found at '<model_dir>/kokoro-voice-*.gguf'. "
                        "Pass --voice <path> or convert one via "
                        "models/convert-kokoro-voice-to-gguf.py. See PLAN #56.\n",
                        params.language.c_str());
            }
        }
        if (voice_path.empty()) {
            // Last-resort UX fallback for `-m auto` / native-voice languages
            // (en, ja, zh, ...) where the user passed no `--voice` but the
            // registry's auto-download companion sat `kokoro-voice-af_heart.gguf`
            // next to the model. Use that as the default English voice. This
            // matches what users expect from the auto-download flow.
            const std::string& mp = params.model;
            auto slash = mp.find_last_of("/\\");
            std::string dir = (slash == std::string::npos) ? "." : mp.substr(0, slash);
            const std::string prefix = dir + (kitten ? "/kitten-voice-" : "/kokoro-voice-");
            for (const char* name : {native_voice(params.language), kitten ? "bella" : "af_heart"}) {
                std::string candidate = name ? prefix + name + ".gguf" : std::string();
                FILE* tf = name ? fopen(candidate.c_str(), "rb") : nullptr;
                if (tf) {
                    fclose(tf);
                    voice_path = std::move(candidate);
                    break;
                }
            }
        }
        // Never synthesize with a previous request's pack when the current
        // request has no usable default, or its explicitly selected pack fails.
        if (voice_path.empty()) {
            loaded_voice_key_.clear();
            fprintf(stderr, "crispasr[kokoro]: no voice pack found; pass --voice <path> or configure --voice-dir\n");
            return {};
        }
        // Include the file identity so replacing/deleting a pack in a running
        // server does not leave the old voice cached under the same name.
        const std::string voice_key = voice_path + '\x01' + core_tts_voice::reference_file_key(voice_path);
        if (voice_key != loaded_voice_key_) {
            if (kokoro_load_voice_pack(ctx_, voice_path.c_str()) != 0) {
                loaded_voice_key_.clear();
                fprintf(stderr, "crispasr[kokoro]: failed to load voice pack '%s'\n", voice_path.c_str());
                return {};
            }
            loaded_voice_key_ = voice_key;
        }

        // Apply per-request speaking rate / duration scaling. Explicitly reset
        // to 1.0f when tts_speed <= 0.0f or default to prevent state leakage
        // across consecutive requests on the shared context.
        const float length_scale = (params.tts_speed > 0.0f) ? (1.0f / params.tts_speed) : 1.0f;
        kokoro_set_length_scale(ctx_, length_scale);

        // A server request can name another language than the one at start.
        const bool auto_language = params.language.empty() || params.language == "auto";
        kokoro_set_language(ctx_, auto_language ? "en-us" : params.language.c_str());

        // #316: --tts-phonemes drives the acoustic model directly, skipping the
        // G2P. This is the seam a pronunciation bug lives on — feeding another
        // implementation's phoneme string through our model separates "our G2P
        // is wrong" from "our model is wrong" in one run.
        int n = 0;
        float* pcm = params.tts_phonemes.empty() ? kokoro_synthesize(ctx_, text.c_str(), &n)
                                                 : kokoro_synthesize_phonemes(ctx_, params.tts_phonemes.c_str(), &n);
        if (!pcm || n <= 0)
            return {};
        std::vector<float> out(pcm, pcm + n);
        kokoro_pcm_free(pcm);
        return out;
    }

    void shutdown() override {
        if (ctx_) {
            kokoro_free(ctx_);
            ctx_ = nullptr;
        }
        loaded_voice_key_.clear();
    }

private:
    kokoro_context* ctx_ = nullptr;
    std::string loaded_voice_key_;
    bool is_german_backbone_ = false;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_kokoro_backend() {
    return std::unique_ptr<CrispasrBackend>(new KokoroBackend());
}
