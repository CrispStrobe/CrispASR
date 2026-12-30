#pragma once

#include "align.h"

#include <vector>

namespace nemotron_fa {

// Source-reviewed word cuts include explicit standalone SentencePiece spacing
// tokens in the Viterbi path, but the start uses the first non-spacing token.
struct word_cut {
    int begin;
    int end;
    int first_content;
};

bool coarse_spans(const std::vector<float>& log_probs, int frames, int vocab, int blank, const std::vector<int>& tokens,
                  const std::vector<word_cut>& cuts, std::vector<ctc_label_span>& token_spans,
                  std::vector<ctc_label_span>& word_spans);

} // namespace nemotron_fa
