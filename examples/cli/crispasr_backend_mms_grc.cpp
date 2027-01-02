#include "crispasr_backend.h"
#include "mms_grc.h"
#include "whisper_params.h"

#include <cstdlib>
#include <memory>

namespace {
class GreekVoice final : public CrispasrBackend {
    std::unique_ptr<mms_grc_context, decltype(&mms_grc_free)> model{nullptr, mms_grc_free};

public:
    const char* name() const override { return "mms-grc"; }
    uint32_t capabilities() const override { return CAP_TTS; }
    int tts_sample_rate() const override { return MMS_GRC_SAMPLE_RATE; }

    bool init(const whisper_params& params) override {
        model.reset(mms_grc_init_from_file(params.model.c_str()));
        return model != nullptr;
    }

    std::vector<float> synthesize(const std::string& text, const whisper_params&) override {
        if (text.find('\0') != std::string::npos)
            return {};
        int count = 0;
        std::unique_ptr<float, decltype(&std::free)> pcm(mms_grc_synthesize(model.get(), text.c_str(), &count),
                                                        std::free);
        if (!pcm)
            return {};
        return {pcm.get(), pcm.get() + count};
    }

    std::vector<crispasr_segment> transcribe(const float*, int, int64_t, const whisper_params&) override { return {}; }

    void shutdown() override { model.reset(); }
};
} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_mms_grc_backend() {
    return std::make_unique<GreekVoice>();
}
