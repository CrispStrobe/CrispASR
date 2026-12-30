#include "nemotron_fa_ctc.h"

#include <fstream>
#include <limits>
#include <vector>

int main(int argc, char** argv) {
    std::vector<ctc_label_span> token_spans, word_spans;
    if (argc == 3) {
        std::ifstream spec(argv[1]);
        std::ifstream values(argv[2], std::ios::binary | std::ios::ate);
        int T, V, blank, N, W;
        if (!(spec >> T >> V >> blank >> N >> W) || !values || T <= 0 || V <= 0 || N <= 0 || W <= 0 ||
            T > 4000 || V > 30000 || N > 4000 || W > N)
            return 1;
        const auto bytes = values.tellg();
        if (bytes != (std::streamoff)((size_t)T * V * sizeof(float)))
            return 2;
        values.seekg(0);
        std::vector<float> logits((size_t)T * V);
        if (!values.read(reinterpret_cast<char*>(logits.data()), bytes))
            return 3;
        std::vector<int> tokens(N);
        std::vector<nemotron_fa::word_cut> cuts(W);
        std::vector<ctc_label_span> expected(N), expected_words(W);
        for (auto& id : tokens)
            if (!(spec >> id))
                return 4;
        for (auto& cut : cuts)
            if (!(spec >> cut.begin >> cut.end >> cut.first_content))
                return 5;
        for (auto& span : expected)
            if (!(spec >> span.start >> span.end))
                return 6;
        for (auto& span : expected_words)
            if (!(spec >> span.start >> span.end))
                return 7;
        if (!nemotron_fa::coarse_spans(logits, T, V, blank, tokens, cuts, token_spans, word_spans))
            return 8;
        for (size_t i = 0; i < expected.size(); ++i)
            if (token_spans[i].start != expected[i].start || token_spans[i].end != expected[i].end)
                return 9;
        for (size_t i = 0; i < expected_words.size(); ++i)
            if (word_spans[i].start != expected_words[i].start || word_spans[i].end != expected_words[i].end)
                return 10;
        return 0;
    }
    if (argc != 1)
        return 11;
    // The spacing token (0) remains in the Viterbi path but cannot be the
    // word's start. Repeated content IDs must have a blank between them.
    const std::vector<int> labels = {0, 1, 1};
    const std::vector<int> best = {0, 1, 3, 1, 3};
    std::vector<float> scores(best.size() * 4, -10.0f);
    for (size_t t = 0; t < best.size(); ++t)
        scores[t * 4 + best[t]] = 10.0f;
    if (!nemotron_fa::coarse_spans(scores, 5, 4, 3, labels, {{0, 2, 1}, {2, 3, 2}}, token_spans, word_spans) ||
        word_spans.size() != 2 || word_spans[0].start != 1 || word_spans[1].start != 3 ||
        token_spans.front().start != 0)
        return 12;
    if (nemotron_fa::coarse_spans(scores, 5, 4, 3, labels, {{0, 2, 2}, {2, 3, 2}}, token_spans, word_spans))
        return 13;
    scores[0] = std::numeric_limits<float>::quiet_NaN();
    if (nemotron_fa::coarse_spans(scores, 5, 4, 3, labels, {{0, 2, 1}, {2, 3, 2}}, token_spans, word_spans))
        return 14;
    return 0;
}
