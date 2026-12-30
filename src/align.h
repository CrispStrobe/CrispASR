/**
 * align.h  —  CTC forced alignment using Viterbi DP.
 *
 * Takes pre-computed CTC logits [T × V] and a word sequence, and returns
 * per-word timestamps by constraining the Viterbi path to the given labels.
 *
 * Usage:
 *   std::vector<float> logits = wav2vec2_compute_logits(...);
 *   int T = logits.size() / model.hparams.vocab_size;
 *
 *   auto stamps = ctc_forced_align(
 *       logits.data(), T, model.hparams.vocab_size,
 *       words,                        // vector of words from Cohere
 *       model.vocab,                  // wav2vec2 id → token string
 *       model.hparams.pad_token_id,   // CTC blank
 *       wav2vec2_frame_dur(model));   // seconds per frame (~0.02 s)
 *
 *   for (auto & ws : stamps)
 *       printf("[%.2f --> %.2f]  %s\n", ws.t0, ws.t1, ws.word.c_str());
 */

#pragma once

#include <string>
#include <vector>

// One supported original UTF-8 codepoint, measured on the CTC label path.
// Blanks, separators and codepoints absent from the vocabulary are omitted.
struct ctc_character_stamp {
    std::string character;
    float t0;
    float t1;
};

// Per-word timestamp produced by ctc_forced_align().
struct ctc_word_stamp {
    std::string word; // original word text (not normalised)
    float t0;         // start time, seconds
    float t1;         // end time, seconds (exclusive: start of next frame)
    std::vector<ctc_character_stamp> characters{};
};

/**
 * CTC forced alignment.
 *
 * @param logits     Raw LM-head output, shape [T × V] row-major (log-softmax applied internally).
 * @param T          Number of encoder frames.
 * @param V          Vocabulary size.
 * @param words      Ordered transcript words (as produced by the transcription model).
 * @param vocab      CTC model vocabulary: vocab[id] = token string (e.g. "a", "|", "<pad>").
 * @param blank_id   CTC blank token ID (== pad_token_id from GGUF metadata).
 * @param frame_dur  Duration of one encoder frame in seconds (e.g. 320/16000 = 0.02 s).
 *
 * @return Per-word timestamps, same order as @p words.
 *         Returns an empty vector if the alignment fails (e.g. zero vocab overlap).
 *         Words whose characters are entirely absent from the CTC vocab get t0 == t1 == 0.
 */
std::vector<ctc_word_stamp> ctc_forced_align(const float* logits, int T, int V, const std::vector<std::string>& words,
                                             const std::vector<std::string>& vocab, int blank_id, float frame_dur);

// One CTC label's span on the frames, [start, end) — torchaudio's merge_tokens.
struct ctc_label_span {
    int start;
    int end;
};

/**
 * CTC forced alignment over a ready label sequence (no tokenisation here):
 * the same Viterbi DP as ctc_forced_align(), for models whose labels come from
 * their own tokenizer (Cohere Transcribe 2's word timestamp head).
 *
 * @param logits  Raw CTC logits [T x V] row-major (log-softmax applied internally).
 * @param labels  Label ids (no blanks); adjacent repeats need a blank frame between them.
 * @param split_frames  Score each frame twice and return spans in half-frame steps.
 * @return One span per label, in order, or empty if there is no complete CTC path.
 */
std::vector<ctc_label_span> ctc_forced_align_labels(const float* logits, int T, int V, const std::vector<int>& labels,
                                                    int blank_id, bool split_frames = false);

/**
 * Align explicitly tokenized words using the shared label Viterbi path.
 * The caller supplies one nonempty sequence of model-specific token IDs per
 * word. No vocabulary lookup, normalization or insertion of separators is
 * performed here. Return one half-open frame span per word, or empty on
 * invalid inputs or an infeasible complete path. In particular, adjacent
 * identical IDs across a word boundary still require a CTC blank frame.
 */
std::vector<ctc_label_span> ctc_forced_align_word_spans(const std::vector<float>& logits, int T, int V,
                                                        const std::vector<std::vector<int>>& word_labels, int blank_id);

