#include "align.h"

#include <cstdio>
#include <limits>
#include <vector>

int main() {
    const int V = 4;
    const int blank = 3;
    // Strong emissions: blank A A B blank B C blank. Explicit words [A B],
    // [B C] require the blank across their cut, independently of text spelling.
    const std::vector<int> best = {blank, 0, 0, 1, blank, 1, 2, blank};
    std::vector<float> logits(best.size() * V, -20.0f);
    for (size_t t = 0; t < best.size(); ++t)
        logits[t * V + best[t]] = 20.0f;
    const int T = (int)best.size();
    const std::vector<std::vector<int>> words = {{0, 1}, {1, 2}};
    auto spans = ctc_forced_align_word_spans(logits, T, V, words, blank);
    if (spans.size() != 2 || spans[0].start != 1 || spans[0].end != 4 || spans[1].start != 5 || spans[1].end != 7) {
        std::fprintf(stderr, "wrong grouped CTC spans\n");
        return 1;
    }
    auto one_word = ctc_forced_align_word_spans(logits, T, V, {{0, 1, 1, 2}}, blank);
    if (one_word.size() != 1 || one_word[0].start != 1 || one_word[0].end != 7)
        return 2;
    std::vector<float> short_logits(4 * V, 0.0f);
    if (!ctc_forced_align_word_spans(short_logits, 4, V, words, blank).empty() ||
        !ctc_forced_align_word_spans(logits, T - 1, V, words, blank).empty() ||
        !ctc_forced_align_word_spans(logits, T, V, {{0}, {}}, blank).empty() ||
        !ctc_forced_align_word_spans(logits, T, V, {{blank}}, blank).empty() ||
        !ctc_forced_align_word_spans(logits, T, V, {{V}}, blank).empty())
        return 3;
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    if (!ctc_forced_align_word_spans(logits, T, V, words, blank).empty())
        return 4;
    return 0;
}
