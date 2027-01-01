// crispasr_backend_piper.cpp — adapter for rhasspy/piper VITS TTS.
// Single GGUF, 250+ community voices across 30+ languages.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "crispasr_model_registry.h"
#include "whisper_params.h"

#include "piper_tts.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

class PiperBackend : public CrispasrBackend {
public:
    ~PiperBackend() override {
        if (ctx_)
            piper_tts_free(ctx_);
    }

    const char* name() const override { return "piper"; }

    uint32_t capabilities() const override { return CAP_TTS; }

    bool init(const whisper_params& p) override {
        std::string model_path = p.model;
        if (model_path.empty()) {
            fprintf(stderr, "piper: no model path specified (use -m <path.gguf>)\n");
            return false;
        }

        struct piper_tts_params pp = piper_tts_default_params();
        pp.n_threads = p.n_threads;
        // use_gpu deliberately NOT forwarded: piper's tiny VITS graph is
        // launch-bound on GPU — measured 5x slower on M1 Metal (13.5s vs
        // 2.7s CPU) with a correct, roundtrip-verified waveform. Keep CPU
        // until someone needs GPU piper and batches the graph.
        pp.verbosity = p.print_progress ? 2 : 1;
        pp.noise_scale = -1.0f; // use model defaults
        pp.length_scale = -1.0f;
        pp.noise_w = -1.0f;
        // Piper is a stochastic VITS (SDP noise + latent sampling). Forward the
        // seed so --seed makes synthesis reproducible; 0 keeps the historical
        // std::random_device behaviour. Without this the WER regression gate
        // resamples every run and flaps around its threshold.
        pp.seed = (uint32_t)p.seed;

        ctx_ = piper_tts_init_from_file(model_path.c_str(), pp);
        if (!ctx_) {
            fprintf(stderr, "piper: failed to load model: %s\n", model_path.c_str());
            return false;
        }

        // Apply voice/language override (skip "auto" — not a valid espeak voice)
        if (!p.language.empty() && p.language != "auto") {
            piper_tts_set_language(ctx_, p.language.c_str());
        }

        // G2P dictionary source: "olaph" (MIT), "open-dict" (CC-BY-SA), or file path
        if (!p.g2p_dict.empty()) {
            piper_tts_set_g2p_dict(p.g2p_dict.c_str());
        }

        return true;
    }

    std::vector<float> synthesize(const std::string& text, const whisper_params& p) override {
        if (!ctx_)
            return {};

        // Apply per-call parameters
        if (p.tts_speed > 0.0f) {
            piper_tts_set_length_scale(ctx_, 1.0f / p.tts_speed);
        }
        // 75c-opt-2: native piper knobs
        if (p.tts_noise_scale >= 0.0f)
            piper_tts_set_noise_scale(ctx_, p.tts_noise_scale);
        if (p.tts_noise_w >= 0.0f)
            piper_tts_set_noise_w(ctx_, p.tts_noise_w);
        if (!select_speaker(p))
            return {};

        float* pcm = nullptr;
        int sr = 0;

        // #316: --tts-phonemes drives the acoustic model directly. piper's
        // runtime always had this call; the adapter previously reached it only
        // by accident, as a fallback when phonemization failed and the text
        // happened to be non-ASCII.
        if (!p.tts_phonemes.empty()) {
            int np = piper_tts_synthesize_phonemes(ctx_, p.tts_phonemes.c_str(), &pcm, &sr);
            if (np <= 0 || !pcm) {
                fprintf(stderr, "piper: phoneme synthesis failed for '%s'\n", p.tts_phonemes.c_str());
                return {};
            }
            std::vector<float> out(pcm, pcm + np);
            free(pcm);
            return out;
        }

        // Try full text→phoneme→synth (espeak-ng or built-in G2P).
        int n = piper_tts_synthesize(ctx_, text.c_str(), &pcm, &sr);
        if (n <= 0 || !pcm) {
            // Phonemization failed. If input looks like IPA (non-ASCII),
            // try direct phoneme synthesis.
            bool has_ipa_chars = false;
            for (unsigned char c : text) {
                if (c >= 0x80) {
                    has_ipa_chars = true;
                    break;
                }
            }
            if (has_ipa_chars) {
                n = piper_tts_synthesize_phonemes(ctx_, text.c_str(), &pcm, &sr);
            } else {
                fprintf(stderr, "piper: phonemization failed for '%s'\n", text.c_str());
            }
        }
        if (n <= 0 || !pcm)
            return {};

        std::vector<float> out(pcm, pcm + n);
        free(pcm);
        return out;
    }

    int tts_sample_rate() const override { return ctx_ ? piper_tts_sample_rate(ctx_) : 22050; }

    std::vector<crispasr_segment> transcribe(const float* /*pcm*/, int /*n*/, int64_t /*t0*/,
                                             const whisper_params& /*p*/) override {
        return {}; // TTS-only backend
    }

    void shutdown() override {
        if (ctx_) {
            piper_tts_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    // A voice with several speakers: --voice with a number (0 is the first one) or a name, or the server's speaker_id.
    // Without either the first one, also after a request that chose another.
    bool select_speaker(const whisper_params& p) {
        const int n = piper_tts_num_speakers(ctx_);
        piper_tts_set_speaker_id(ctx_, std::max(p.tts_speaker_id, 0));
        const std::string& voice = p.tts_voice;
        if (n <= 1 || voice.empty() || voice == "default")
            return true;
        const bool number = voice.size() < 9 && voice.find_first_not_of("0123456789") == std::string::npos;
        if (number && std::stoi(voice) < n) { // before the names, which are numbers as well in some voices
            piper_tts_set_speaker_id(ctx_, std::stoi(voice));
            return true;
        }
        if (piper_tts_set_speaker_by_name(ctx_, voice.c_str()) == 0)
            return true;
        std::string names;
        for (int i = 0; i < std::min(n, 20) && piper_tts_get_speaker_name(ctx_, i); i++)
            names += std::string(i ? ", " : ": ") + piper_tts_get_speaker_name(ctx_, i);
        fprintf(stderr, "piper: no speaker '%s'; there are 0 to %d%s%s\n", voice.c_str(), n - 1, names.c_str(),
                n > 20 && !names.empty() ? ", ..." : "");
        return false;
    }

    piper_tts_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_piper_backend() {
    return std::unique_ptr<CrispasrBackend>(new PiperBackend());
}
