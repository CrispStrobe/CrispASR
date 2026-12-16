// MT-Sidon (#675) uses the shared source-separation surface: `--separate`
// writes <input>_speaker1.wav, <input>_speaker2.wav, ...
#include "crispasr_backend.h"
#include "whisper_params.h"

#include <cstdio>
#include <memory>
#include <vector>

namespace {
class MtSidonBackend : public CrispasrBackend {
public:
    const char* name() const override { return "mtsidon"; }
    uint32_t capabilities() const override { return CAP_SEPARATE | CAP_AUTO_DOWNLOAD | CAP_INTERNAL_CHUNKING; }

    bool init(const whisper_params&) override {
        fprintf(stderr, "crispasr: mtsidon separates the speakers of a recording; run it with --separate\n"
                        "  crispasr --separate --backend mtsidon -m auto -f meeting.wav   # -> _speaker1.wav, "
                        "_speaker2.wav, ...\n");
        return false;
    }
    std::vector<crispasr_segment> transcribe(const float*, int, int64_t, const whisper_params&) override { return {}; }
    void shutdown() override {}
};
} // namespace

std::unique_ptr<CrispasrBackend> crispasr_make_mt_sidon_backend() {
    return std::make_unique<MtSidonBackend>();
}
