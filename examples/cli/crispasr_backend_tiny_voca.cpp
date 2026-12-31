// crispasr_backend_tiny_voca.cpp -- adapter for Tiny-Voca v2 TTS
// (oddadmix/tiny-voca-arabic-code-switching, Apache-2.0).
//
// Arabic + English code-switching, two synthetic voices (arcs_male,
// arcs_female), 24 kHz mono. --voice takes a voice name or index; --tts-speed
// scales the predicted durations; --tts-pitch-shift adds to log F0.

#include "crispasr_backend.h"
#include "crispasr_backend_utils.h"
#include "whisper_params.h"

#include "tiny_voca_tts.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

class TinyVocaBackend : public CrispasrBackend {
public:
    ~TinyVocaBackend() override { TinyVocaBackend::shutdown(); }

    const char* name() const override { return "tiny-voca"; }

    uint32_t capabilities() const override { return CAP_TTS | CAP_AUTO_DOWNLOAD; }

    std::vector<crispasr_segment> transcribe(const float* /*samples*/, int /*n_samples*/, int64_t /*t_offset_cs*/,
                                             const whisper_params& /*params*/) override {
        fprintf(stderr, "crispasr[tiny-voca]: transcription is not supported by this backend\n");
        return {};
    }

    bool init(const whisper_params& p) override {
        tiny_voca_params tp = tiny_voca_default_params();
        tp.n_threads = p.n_threads;
        tp.use_gpu = p.use_gpu;
        tp.verbosity = p.no_prints ? 0 : 1;
        if (p.tts_speed > 0.0f)
            tp.speed = p.tts_speed;
        tp.pitch_shift = p.tts_pitch_shift;
        apply_voice(p.tts_voice, tp);

        ctx_ = tiny_voca_init_from_file(p.model.c_str(), tp);
        if (!ctx_) {
            fprintf(stderr, "crispasr[tiny-voca]: failed to load model '%s'\n", p.model.c_str());
            return false;
        }
        if (!p.tts_voice.empty()) {
            int r = tiny_voca_set_speaker_by_name(ctx_, p.tts_voice.c_str());
            if (r < 0) {
                char* end = nullptr;
                long sid = strtol(p.tts_voice.c_str(), &end, 10);
                if (end != p.tts_voice.c_str() && *end == '\0' && sid >= 0)
                    tiny_voca_set_speaker_id(ctx_, (int)sid);
            }
        }
        return true;
    }

    std::vector<float> synthesize(const std::string& text, const whisper_params& p) override {
        if (!ctx_)
            return {};
        if (p.tts_speed > 0.0f)
            tiny_voca_set_speed(ctx_, p.tts_speed);
        tiny_voca_set_pitch_shift(ctx_, p.tts_pitch_shift);
        if (!p.tts_voice.empty()) {
            if (tiny_voca_set_speaker_by_name(ctx_, p.tts_voice.c_str()) < 0) {
                char* end = nullptr;
                long sid = strtol(p.tts_voice.c_str(), &end, 10);
                if (end != p.tts_voice.c_str() && *end == '\0' && sid >= 0)
                    tiny_voca_set_speaker_id(ctx_, (int)sid);
            }
        }
        float* pcm = nullptr;
        int sr = 0;
        int n = tiny_voca_synthesize(ctx_, text.c_str(), &pcm, &sr);
        if (n <= 0 || !pcm)
            return {};
        std::vector<float> result(pcm, pcm + n);
        free(pcm);
        return result;
    }

    int tts_sample_rate() const override { return ctx_ ? tiny_voca_sample_rate(ctx_) : 24000; }

    void shutdown() override {
        if (ctx_) {
            tiny_voca_free(ctx_);
            ctx_ = nullptr;
        }
    }

private:
    static void apply_voice(const std::string& voice, tiny_voca_params& tp) {
        if (voice == "arcs_male")
            tp.speaker_id = 0;
        else if (voice == "arcs_female")
            tp.speaker_id = 1;
    }

    tiny_voca_context* ctx_ = nullptr;
};

} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_tiny_voca_backend() {
    return std::make_unique<TinyVocaBackend>();
}
