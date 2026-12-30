#include "nemotron_fa_ctc.h"

#include <cmath>

namespace nemotron_fa {

bool coarse_spans(const std::vector<float>& log_probs, int frames, int vocab, int blank,
                  const std::vector<int>& tokens, const std::vector<word_cut>& cuts,
                  std::vector<ctc_label_span>& token_spans, std::vector<ctc_label_span>& word_spans) {
    token_spans.clear();
    word_spans.clear();
    if (frames <= 0 || vocab <= 0 || blank < 0 || blank >= vocab || tokens.empty() || cuts.empty() ||
        log_probs.size() / (size_t)vocab != (size_t)frames || log_probs.size() % (size_t)vocab != 0 ||
        tokens.size() > 32000000 || (size_t)frames > 64000000 / (2 * tokens.size() + 1))
        return false;
    size_t minimum = 0;
    int previous = -1;
    for (int id : tokens) {
        if (id < 0 || id >= vocab || id == blank)
            return false;
        minimum += id == previous ? 2 : 1;
        previous = id;
    }
    if (minimum > (size_t)frames)
        return false;
    for (float value : log_probs)
        if (!std::isfinite(value))
            return false;
    int expected = 0;
    for (const auto& cut : cuts) {
        if (cut.begin != expected || cut.end <= cut.begin || (size_t)cut.end > tokens.size() ||
            cut.first_content < cut.begin || cut.first_content >= cut.end)
            return false;
        expected = cut.end;
    }
    if ((size_t)expected != tokens.size())
        return false;
    auto spans = ctc_forced_align_labels(log_probs.data(), frames, vocab, tokens, blank);
    if (spans.size() != tokens.size())
        return false;
    for (const auto& cut : cuts)
        word_spans.push_back({spans[cut.first_content].start, spans[cut.end - 1].end});
    token_spans.swap(spans);
    return true;
}

} // namespace nemotron_fa
