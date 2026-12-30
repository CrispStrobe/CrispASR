/**
 * align.cpp  —  CTC forced alignment via Viterbi DP.
 *
 * Algorithm
 * ---------
 * 1. Normalise each word: strip punctuation, lowercase → character sequence.
 *    Word boundaries are represented by the "|" token (same convention as HF
 *    wav2vec2 CTC decoders).
 *
 * 2. Build the CTC expanded sequence:
 *    seq = [blank, c0, blank, c1, ..., blank, cN-1, blank]
 *    Length S = 2*N + 1  (N = total number of label tokens incl. "|")
 *
 * 3. Viterbi DP in log-probability space:
 *    alpha[j] = log-prob of the best path up to current time ending at label j.
 *    Transitions at each time step t:
 *      stay:        alpha[j] ← alpha_prev[j]
 *      advance:     alpha[j] ← alpha_prev[j-1]
 *      skip-blank:  alpha[j] ← alpha_prev[j-2]  (only when seq[j] != blank AND
 *                                                  seq[j] != seq[j-2])
 *    back-pointer back[t][j] records which of stay/advance/skip-blank was best.
 *
 * 4. Traceback from the last valid label position at t = T-1.
 *
 * 5. Map each word's character range in `seq` to frames → word t0/t1.
 *
 * Two execution paths:
 *   baseline (default) — exact original implementation, preserved verbatim for
 *     parity and A/B discipline.
 *   optimized (opt-in) — exact-output optimization gated by environment:
 *     CRISPASR_CTC_ALIGN_OPT=1. Default off until root benchmarks parity. The
 *     optimized arm retains the original full-vocabulary max/sum-exp order and
 *     float arithmetic, stores only required token emissions after identical
 *     normalization, flattens backpointers, and derives word bounds from
 *     existing character/path ranges in one pass. No pruning, banding, or
 *     score shortcuts.
 */

#include "align.h"
#include "core/parallel_for.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// Gate
// ---------------------------------------------------------------------------

static bool align_opt_enabled() {
    const char* e = std::getenv("CRISPASR_CTC_ALIGN_OPT");
    return e && e[0] == '1' && e[1] == '\0';
}

// ---------------------------------------------------------------------------
// Text normalisation helpers
// ---------------------------------------------------------------------------

// Return true if character c is in the wav2vec2 token vocabulary.
// We index the char as a single-char std::string (ascii or UTF-8 continuation).
static int lookup_char(const std::unordered_map<std::string, int>& v2id, unsigned char c) {
    char buf[2] = {(char)c, '\0'};
    auto it = v2id.find(buf);
    return it != v2id.end() ? it->second : -1;
}

// Decode the UTF-8 sequence starting at `word[i]` and return its byte length
// (1–4). Returns 1 for invalid leading bytes (graceful degrade — caller will
// look up that single byte and miss, which is no worse than before).
static int utf8_seq_len(const std::string& word, size_t i) {
    unsigned char b = (unsigned char)word[i];
    if (b < 0x80)
        return 1;
    if ((b & 0xE0) == 0xC0)
        return 2;
    if ((b & 0xF0) == 0xE0)
        return 3;
    if ((b & 0xF8) == 0xF0)
        return 4;
    return 1; // invalid leading byte — fall back to single-byte
}

// Append the CTC token IDs for a single word to `out_chars`.
// Returns false if no characters of the word appear in vocab.
//
// Iterates by UTF-8 codepoint, not byte. For multibyte chars (Japanese/Chinese/
// Korean/accented Latin etc.) the vocab usually carries the full UTF-8 string
// (e.g. "こ" as a 3-byte entry), not individual bytes. Per-byte iteration
// previously made every CJK alignment fail with zero overlap (#32).
static bool word_to_ids(const std::string& word, const std::unordered_map<std::string, int>& v2id, int blank_id,
                        std::vector<int>& out_chars, std::vector<std::string>& out_text) {
    bool any = false;
    for (size_t i = 0; i < word.size();) {
        const int n = utf8_seq_len(word, i);
        // Single ASCII byte — try lowercase first, then raw.
        if (n == 1) {
            const char lc = (char)std::tolower((unsigned char)word[i]);
            int id = lookup_char(v2id, (unsigned char)lc);
            if (id < 0)
                id = lookup_char(v2id, (unsigned char)word[i]);
            if (id >= 0 && id != blank_id) {
                out_chars.push_back(id);
                out_text.push_back(word.substr(i, 1));
                any = true;
            }
        } else if (i + (size_t)n <= word.size()) {
            // Multi-byte UTF-8 codepoint — look up the full sequence.
            std::string cp(word, i, (size_t)n);
            auto it = v2id.find(cp);
            if (it != v2id.end() && it->second != blank_id) {
                out_chars.push_back(it->second);
                out_text.push_back(cp);
                any = true;
            }
        }
        i += (size_t)n;
    }
    return any;
}

// ---------------------------------------------------------------------------
// Baseline implementation — preserved verbatim for A/B parity
// ---------------------------------------------------------------------------

static std::vector<ctc_word_stamp> ctc_forced_align_baseline(const float* logits, int T, int V,
                                                             const std::vector<std::string>& words,
                                                             const std::vector<std::string>& vocab, int blank_id,
                                                             float frame_dur) {
    if (!logits || T <= 0 || V <= 0 || words.empty() || blank_id < 0 || blank_id >= V ||
        vocab.size() > static_cast<size_t>(V) || !std::isfinite(frame_dur) || frame_dur <= 0)
        return {};

    // ------------------------------------------------------------------
    // 1. Build vocab reverse map  token → id
    // ------------------------------------------------------------------
    std::unordered_map<std::string, int> v2id;
    v2id.reserve(vocab.size());
    for (int i = 0; i < (int)vocab.size(); i++)
        v2id[vocab[i]] = i;

    int bar_id = -1;
    {
        auto it = v2id.find("|");
        if (it != v2id.end())
            bar_id = it->second;
    }

    // ------------------------------------------------------------------
    // 2. Build character (label) sequence & track per-word char ranges
    //    chars[cs .. ce] (inclusive) are the CTC labels for word wi.
    //    A "|" separator is inserted before each word (except the first)
    //    but is not included in the word's range.
    // ------------------------------------------------------------------
    struct word_range {
        int cs, ce;
    }; // inclusive, in chars[]

    std::vector<int> chars;
    std::vector<std::string> char_text;
    std::vector<word_range> wranges;

    for (int wi = 0; wi < (int)words.size(); wi++) {
        if (wi > 0 && bar_id >= 0 && bar_id != blank_id) {
            chars.push_back(bar_id);
            char_text.emplace_back();
        }

        int cs = (int)chars.size();
        bool ok = word_to_ids(words[wi], v2id, blank_id, chars, char_text);
        int ce = (int)chars.size() - 1;

        if (!ok || ce < cs) {
            // Word had no recognisable characters — insert a single blank
            // placeholder so the word gets a t0=t1=0 stamp later.
            wranges.push_back({-1, -1});
        } else {
            wranges.push_back({cs, ce});
        }
    }

    int N = (int)chars.size();
    if (N == 0) {
        // Nothing to align; return zeroed stamps
        std::vector<ctc_word_stamp> out;
        for (const auto& w : words)
            out.push_back({w, 0.f, 0.f});
        return out;
    }

    // ------------------------------------------------------------------
    // 3. Build expanded sequence  seq[0..S-1]
    //    Even positions: blank.  Odd positions: chars[j/2].
    // ------------------------------------------------------------------
    int S = 2 * N + 1;
    std::vector<int> seq(S);
    for (int j = 0; j < S; j++)
        seq[j] = (j % 2 == 0) ? blank_id : chars[j / 2];

    // ------------------------------------------------------------------
    // 4. Compute log-softmax for every frame  [T × V]
    // ------------------------------------------------------------------
    std::vector<float> lp(static_cast<size_t>(T) * V);
    for (int t = 0; t < T; t++) {
        const float* src = logits + t * V;
        float* dst = lp.data() + t * V;
        float mx = *std::max_element(src, src + V);
        float s = 0.f;
        for (int i = 0; i < V; i++) {
            dst[i] = src[i] - mx;
            s += expf(dst[i]);
        }
        float ls = logf(std::max(s, 1e-30f));
        for (int i = 0; i < V; i++)
            dst[i] -= ls;
    }

    // ------------------------------------------------------------------
    // 5. Viterbi DP
    //    back[t][j]: 0 = stay, 1 = advance from j-1, 2 = skip-blank from j-2
    // ------------------------------------------------------------------
    const float NEG_INF = -1e30f;

    std::vector<float> alpha(S, NEG_INF), alpha_next(S);
    // back is T × S bytes — for large audio/long transcripts, capped to avoid OOM.
    // Max practical: 5000 frames x 2000 labels = 10 MB.
    std::vector<std::vector<int8_t>> back(T, std::vector<int8_t>(S, 0));

    // Initialise t = 0
    {
        const float* lp0 = lp.data();
        alpha[0] = lp0[seq[0]]; // blank
        if (S > 1)
            alpha[1] = lp0[seq[1]]; // first label
    }

    for (int t = 1; t < T; t++) {
        const float* lpt = lp.data() + t * V;
        std::fill(alpha_next.begin(), alpha_next.end(), NEG_INF);

        for (int j = 0; j < S; j++) {
            int tok = seq[j];

            // Stay
            float best = alpha[j];
            int8_t bsrc = 0;

            // Advance from j-1
            if (j >= 1 && alpha[j - 1] > best) {
                best = alpha[j - 1];
                bsrc = 1;
            }

            // Skip-blank: j-2 → j (only when current label is not blank
            // and differs from j-2, avoiding repeated same-char skips)
            if (j >= 2 && tok != blank_id && seq[j] != seq[j - 2] && alpha[j - 2] > best) {
                best = alpha[j - 2];
                bsrc = 2;
            }

            if (best > NEG_INF) {
                alpha_next[j] = best + lpt[tok];
                back[t][j] = bsrc;
            }
        }
        alpha.swap(alpha_next);
    }

    // ------------------------------------------------------------------
    // 6. Traceback
    // ------------------------------------------------------------------
    std::vector<int> path(T);

    // Start at the last label (S-1 or S-2, whichever is better)
    int j_cur = (alpha[S - 1] >= alpha[S - 2]) ? S - 1 : S - 2;
    if (alpha[j_cur] <= NEG_INF)
        return {}; // No complete CTC path; do not manufacture partial timestamps.

    for (int t = T - 1; t >= 0; t--) {
        path[t] = j_cur;
        if (t > 0) {
            switch (back[t][j_cur]) {
            case 0:
                break; // stay
            case 1:
                j_cur--;
                break;
            case 2:
                j_cur -= 2;
                break;
            }
        }
    }

    // ------------------------------------------------------------------
    // 7. Map path to per-word timestamps
    //    For word wi with char range [cs, ce] (inclusive, in chars[]):
    //      expanded positions: 2*cs+1 .. 2*ce+1 (odd = label positions)
    //    t0 = first frame assigned to any label in that range
    //    t1 = (last such frame + 1)  -> end-exclusive
    // ------------------------------------------------------------------
    // Each odd expanded state identifies one label occurrence. Repeated
    // letters have distinct states separated by a required blank.
    std::vector<int> char_start(N, -1), char_end(N, -1);
    for (int t = 0; t < T; ++t) {
        if (path[t] % 2 == 0)
            continue;
        const int label = path[t] / 2;
        if (char_start[label] < 0)
            char_start[label] = t;
        char_end[label] = t + 1;
    }
    std::vector<ctc_word_stamp> result;
    result.reserve(words.size());

    for (int wi = 0; wi < (int)words.size(); wi++) {
        ctc_word_stamp ws;
        ws.word = words[wi];
        ws.t0 = 0.f;
        ws.t1 = 0.f;

        if (wranges[wi].cs < 0) {
            result.push_back(ws);
            continue;
        }

        int es0 = 2 * wranges[wi].cs + 1; // first odd position in seq for this word
        int es1 = 2 * wranges[wi].ce + 1; // last  odd position

        int t0_frame = -1, t1_frame = -1;
        for (int t = 0; t < T; t++) {
            int j = path[t];
            if (j >= es0 && j <= es1) {
                if (t0_frame < 0)
                    t0_frame = t;
                t1_frame = t;
            }
        }

        if (t0_frame >= 0) {
            ws.t0 = (float)t0_frame * frame_dur;
            ws.t1 = (float)(t1_frame + 1) * frame_dur;
        }
        for (int ci = wranges[wi].cs; ci <= wranges[wi].ce; ++ci) {
            if (char_start[ci] >= 0 && !char_text[ci].empty())
                ws.characters.push_back({char_text[ci], char_start[ci] * frame_dur, char_end[ci] * frame_dur});
        }
        result.push_back(std::move(ws));
    }

    return result;
}

// ---------------------------------------------------------------------------
// Optimized implementation — exact-output, gated opt-in
// ---------------------------------------------------------------------------

static std::vector<ctc_word_stamp> ctc_forced_align_optimized(const float* logits, int T, int V,
                                                              const std::vector<std::string>& words,
                                                              const std::vector<std::string>& vocab, int blank_id,
                                                              float frame_dur) {
    if (!logits || T <= 0 || V <= 0 || words.empty() || blank_id < 0 || blank_id >= V ||
        vocab.size() > static_cast<size_t>(V) || !std::isfinite(frame_dur) || frame_dur <= 0)
        return {};

    // 1. Build vocab reverse map  token → id (identical to baseline)
    std::unordered_map<std::string, int> v2id;
    v2id.reserve(vocab.size());
    for (int i = 0; i < (int)vocab.size(); i++)
        v2id[vocab[i]] = i;

    int bar_id = -1;
    {
        auto it = v2id.find("|");
        if (it != v2id.end())
            bar_id = it->second;
    }

    // 2. Build character (label) sequence & track per-word char ranges
    struct word_range {
        int cs, ce;
    };

    std::vector<int> chars;
    std::vector<std::string> char_text;
    std::vector<word_range> wranges;

    for (int wi = 0; wi < (int)words.size(); wi++) {
        if (wi > 0 && bar_id >= 0 && bar_id != blank_id) {
            chars.push_back(bar_id);
            char_text.emplace_back();
        }

        int cs = (int)chars.size();
        bool ok = word_to_ids(words[wi], v2id, blank_id, chars, char_text);
        int ce = (int)chars.size() - 1;

        if (!ok || ce < cs) {
            wranges.push_back({-1, -1});
        } else {
            wranges.push_back({cs, ce});
        }
    }

    int N = (int)chars.size();
    if (N == 0) {
        std::vector<ctc_word_stamp> out;
        for (const auto& w : words)
            out.push_back({w, 0.f, 0.f});
        return out;
    }

    // 3. Build expanded sequence  seq[0..S-1]
    int S = 2 * N + 1;
    std::vector<int> seq(S);
    for (int j = 0; j < S; j++)
        seq[j] = (j % 2 == 0) ? blank_id : chars[j / 2];

    // 4. Compute log-softmax emitting only required unique tokens.
    //    Retain the original full-vocabulary max/sum-exp order and
    //    float arithmetic: max over all V, sum exp(src[i]-max) over all V,
    //    then store per unique token. Emit is T*U (U = unique token ids),
    //    state_to_col maps expanded state j -> column in emit.
    std::vector<int> uniq_ids;
    std::vector<int> state_to_col(S);
    std::unordered_map<int, int> id_to_col;
    uniq_ids.reserve((size_t)S);
    id_to_col.reserve((size_t)S * 2);
    for (int j = 0; j < S; ++j) {
        int tok = seq[j];
        auto it = id_to_col.find(tok);
        if (it == id_to_col.end()) {
            int col = (int)uniq_ids.size();
            id_to_col.emplace(tok, col);
            uniq_ids.push_back(tok);
            state_to_col[j] = col;
        } else {
            state_to_col[j] = it->second;
        }
    }
    int U = (int)uniq_ids.size();
    std::vector<float> emit;
    const char* serial_env = std::getenv("CRISPASR_CTC_ALIGN_SERIAL");
    const bool force_serial = serial_env && serial_env[0] == '1' && serial_env[1] == '\0';
    {
        size_t total = (size_t)T * (size_t)U;
        if (U != 0 && total / (size_t)U != (size_t)T)
            return {};
        emit.resize(total);
        auto compute_emit_chunk = [&](int t_start, int t_end) {
            for (int t = t_start; t < t_end; t++) {
                const float* src = logits + (size_t)t * (size_t)V;
                float mx = *std::max_element(src, src + V);
                float s = 0.f;
                for (int i = 0; i < V; i++) {
                    float d = src[i] - mx;
                    s += expf(d);
                }
                float ls = logf(std::max(s, 1e-30f));
                float* dst = emit.data() + (size_t)t * (size_t)U;
                for (int k = 0; k < U; ++k) {
                    float v = src[uniq_ids[k]] - mx;
                    v -= ls;
                    dst[k] = v;
                }
            }
        };
        if (force_serial || T < 16) {
            compute_emit_chunk(0, T);
        } else {
            core_parallel::for_each_chunk(T, 0, compute_emit_chunk);
        }
    }

    // 5. Viterbi DP with flattened backpointers
    const float NEG_INF = -1e30f;

    std::vector<float> alpha(S, NEG_INF), alpha_next(S);
    std::vector<int8_t> back;
    {
        size_t total = (size_t)T * (size_t)S;
        if (S != 0 && total / (size_t)S != (size_t)T)
            return {};
        back.assign(total, 0);
    }

    {
        const float* e0 = emit.data();
        alpha[0] = e0[state_to_col[0]];
        if (S > 1)
            alpha[1] = e0[state_to_col[1]];
    }

    if (force_serial) {
        for (int t = 1; t < T; t++) {
            const float* erow = emit.data() + (size_t)t * (size_t)U;
            std::fill(alpha_next.begin(), alpha_next.end(), NEG_INF);
            size_t base = (size_t)t * (size_t)S;

            for (int j = 0; j < S; j++) {
                int tok = seq[j];

                float best = alpha[j];
                int8_t bsrc = 0;

                if (j >= 1 && alpha[j - 1] > best) {
                    best = alpha[j - 1];
                    bsrc = 1;
                }

                if (j >= 2 && tok != blank_id && seq[j] != seq[j - 2] && alpha[j - 2] > best) {
                    best = alpha[j - 2];
                    bsrc = 2;
                }

                if (best > NEG_INF) {
                    alpha_next[j] = best + erow[state_to_col[j]];
                    back[base + (size_t)j] = bsrc;
                }
            }
            alpha.swap(alpha_next);
        }
    } else {
        std::vector<uint8_t> can_skip(S, 0);
        for (int j = 2; j < S; j++) {
            if (seq[j] != blank_id && seq[j] != seq[j - 2]) {
                can_skip[j] = 1;
            }
        }

        for (int t = 1; t < T; t++) {
            const float* erow = emit.data() + (size_t)t * (size_t)U;
            std::fill(alpha_next.begin(), alpha_next.end(), NEG_INF);
            size_t base = (size_t)t * (size_t)S;
            const int j_max = std::min(S, 2 * t + 2);

            for (int j = 0; j < j_max; j++) {
                float best = alpha[j];
                int8_t bsrc = 0;

                if (j >= 1 && alpha[j - 1] > best) {
                    best = alpha[j - 1];
                    bsrc = 1;
                }

                if (can_skip[j] && alpha[j - 2] > best) {
                    best = alpha[j - 2];
                    bsrc = 2;
                }

                if (best > NEG_INF) {
                    alpha_next[j] = best + erow[state_to_col[j]];
                    back[base + (size_t)j] = bsrc;
                }
            }
            alpha.swap(alpha_next);
        }
    }

    // 6. Traceback
    std::vector<int> path(T);

    int j_cur = S >= 2 ? ((alpha[S - 1] >= alpha[S - 2]) ? S - 1 : S - 2) : 0;
    if (alpha[j_cur] <= NEG_INF)
        return {};

    for (int t = T - 1; t >= 0; t--) {
        path[t] = j_cur;
        if (t > 0) {
            int8_t b = back[(size_t)t * (size_t)S + (size_t)j_cur];
            switch (b) {
            case 0:
                break;
            case 1:
                j_cur--;
                break;
            case 2:
                j_cur -= 2;
                break;
            }
        }
    }

    // 7. Map path to per-word timestamps using character ranges.
    //    Baseline rescans the entire path for every word (O(W*T)).
    //    Here we derive word bounds from char_start/char_end already
    //    measured in one pass. For each label c, char_start[c] is first
    //    frame where path==2*c+1 and char_end[c]==last+1. For word wi
    //    covering chars [cs..ce], its span is min/max over those labels,
    //    which equals the baseline's es0..es1 scan because the interval
    //    between first and last label covers exactly the internal blanks
    //    as well, and the baseline's scan endpoints are always label
    //    frames.
    std::vector<int> char_start(N, -1), char_end(N, -1);
    for (int t = 0; t < T; ++t) {
        if (path[t] % 2 == 0)
            continue;
        const int label = path[t] / 2;
        if (char_start[label] < 0)
            char_start[label] = t;
        char_end[label] = t + 1;
    }

    std::vector<ctc_word_stamp> result;
    result.reserve(words.size());

    for (int wi = 0; wi < (int)words.size(); wi++) {
        ctc_word_stamp ws;
        ws.word = words[wi];
        ws.t0 = 0.f;
        ws.t1 = 0.f;

        if (wranges[wi].cs < 0) {
            result.push_back(std::move(ws));
            continue;
        }

        int cs = wranges[wi].cs;
        int ce = wranges[wi].ce;
        int t0 = INT_MAX;
        int t1 = -1;
        for (int ci = cs; ci <= ce; ++ci) {
            if (char_start[ci] >= 0)
                t0 = std::min(t0, char_start[ci]);
            if (char_end[ci] >= 0)
                t1 = std::max(t1, char_end[ci]);
        }

        if (t0 != INT_MAX && t1 >= 0) {
            ws.t0 = (float)t0 * frame_dur;
            ws.t1 = (float)t1 * frame_dur;
        } else {
            // Fallback: extremely rare case where no label of the word
            // was visited (should imply alignment failure, but baseline
            // could still have found an internal blank). Rescan path for
            // this word only to preserve exact output.
            int es0 = 2 * cs + 1;
            int es1 = 2 * ce + 1;
            int t0_frame = -1, t1_frame = -1;
            for (int t = 0; t < T; t++) {
                int j = path[t];
                if (j >= es0 && j <= es1) {
                    if (t0_frame < 0)
                        t0_frame = t;
                    t1_frame = t;
                }
            }
            if (t0_frame >= 0) {
                ws.t0 = (float)t0_frame * frame_dur;
                ws.t1 = (float)(t1_frame + 1) * frame_dur;
            }
        }

        for (int ci = cs; ci <= ce; ++ci) {
            if (char_start[ci] >= 0 && !char_text[ci].empty())
                ws.characters.push_back({char_text[ci], char_start[ci] * frame_dur, char_end[ci] * frame_dur});
        }
        result.push_back(std::move(ws));
    }

    return result;
}

// ---------------------------------------------------------------------------
// Public API — dispatch with A/B gate
// ---------------------------------------------------------------------------

std::vector<ctc_word_stamp> ctc_forced_align(const float* logits, int T, int V, const std::vector<std::string>& words,
                                             const std::vector<std::string>& vocab, int blank_id, float frame_dur) {
    if (align_opt_enabled())
        return ctc_forced_align_optimized(logits, T, V, words, vocab, blank_id, frame_dur);
    return ctc_forced_align_baseline(logits, T, V, words, vocab, blank_id, frame_dur);
}

std::vector<ctc_label_span> ctc_forced_align_labels(const float* logits, int T, int V, const std::vector<int>& labels,
                                                    int blank_id, bool split_frames) {
    const int N = (int)labels.size();
    if (!logits || T <= 0 || V <= 0 || N == 0 || blank_id < 0 || blank_id >= V)
        return {};
    if (split_frames && T > INT_MAX / 2)
        return {};
    const int steps = split_frames ? 2 * T : T;
    for (int l : labels)
        if (l < 0 || l >= V || l == blank_id)
            return {};
    const int S = 2 * N + 1;
    // Only the transcript's labels and the blank are ever read: map them to a compact
    // column set so the per-frame log-softmax table is (T x n_used), not (T x V).
    std::vector<int> col_of(V, -1), cols;
    auto col = [&](int id) {
        if (col_of[id] < 0) {
            col_of[id] = (int)cols.size();
            cols.push_back(id);
        }
        return col_of[id];
    };
    std::vector<int> seq(S);  // class ids (blank tests, repeat tests)
    std::vector<int> seqc(S); // compact columns
    for (int j = 0; j < S; j++) {
        seq[j] = (j % 2 == 0) ? blank_id : labels[j / 2];
        seqc[j] = col(seq[j]);
    }
    const int C = (int)cols.size();

    // log-softmax per frame (log-sum-exp over all V classes), in double for a stable path
    std::vector<double> lp((size_t)T * C);
    for (int t = 0; t < T; t++) {
        const float* src = logits + (size_t)t * V;
        const float mx = *std::max_element(src, src + V);
        double s = 0.0;
        for (int i = 0; i < V; i++)
            s += std::exp((double)src[i] - mx);
        const double ls = mx + std::log(s);
        for (int k = 0; k < C; k++)
            lp[(size_t)t * C + k] = (double)src[cols[k]] - ls;
    }

    // Viterbi; back: 0 stay, 1 from j-1, 2 skip a blank from j-2. Ties keep the
    // earlier choice (stay, then j-1), as in ctc_forced_align().
    const double NEG = -1e300;
    std::vector<double> a(S, NEG), an(S);
    std::vector<int8_t> back((size_t)steps * S, 0);
    a[0] = lp[seqc[0]];
    if (S > 1)
        a[1] = lp[seqc[1]];
    for (int t = 1; t < steps; t++) {
        const double* l = lp.data() + (size_t)(split_frames ? t / 2 : t) * C;
        std::fill(an.begin(), an.end(), NEG);
        for (int j = 0; j < S; j++) {
            double best = a[j];
            int8_t src = 0;
            if (j >= 1 && a[j - 1] > best) {
                best = a[j - 1];
                src = 1;
            }
            if (j >= 2 && seq[j] != blank_id && seq[j] != seq[j - 2] && a[j - 2] > best) {
                best = a[j - 2];
                src = 2;
            }
            if (best > NEG / 2) {
                an[j] = best + l[seqc[j]];
                back[(size_t)t * S + j] = src;
            }
        }
        a.swap(an);
    }
    int j = (S >= 2 && a[S - 2] > a[S - 1]) ? S - 2 : S - 1;
    if (a[j] <= NEG / 2)
        return {};
    std::vector<int> path(steps);
    for (int t = steps - 1; t >= 0; t--) {
        path[t] = j;
        if (t > 0)
            j -= back[(size_t)t * S + j];
    }
    std::vector<ctc_label_span> spans;
    int prev = -1;
    for (int t = 0; t < steps; t++) {
        const int s = path[t];
        if (seq[s] == blank_id) {
            prev = -1;
            continue;
        }
        if (s == prev)
            spans.back().end = t + 1;
        else
            spans.push_back({t, t + 1});
        prev = s;
    }
    if ((int)spans.size() != N)
        return {};
    return spans;
}

std::vector<ctc_label_span> ctc_forced_align_word_spans(const std::vector<float>& logits, int T, int V,
                                                        const std::vector<std::vector<int>>& word_labels,
                                                        int blank_id) {
    if (T <= 0 || V <= 0 || blank_id < 0 || blank_id >= V || word_labels.empty() ||
        logits.size() / (size_t)V != (size_t)T || logits.size() % (size_t)V != 0)
        return {};

    // Validate the full target and its minimum CTC path length before allocating
    // the DP. A repeated label needs a blank even at an explicit word cut.
    size_t min_frames = 0;
    size_t label_count = 0;
    int previous = -1;
    for (const auto& word : word_labels) {
        if (word.empty())
            return {};
        for (int label : word) {
            if (label < 0 || label >= V || label == blank_id)
                return {};
            min_frames += label == previous ? 2 : 1;
            if (min_frames > (size_t)T || ++label_count > (size_t)(INT_MAX - 1) / 2)
                return {};
            previous = label;
        }
    }
    // The DP uses one byte per expanded state/step and double log scores
    // for up to one compact column per label plus blank.
    if ((size_t)T > std::vector<int8_t>().max_size() / (2 * label_count + 1) ||
        (size_t)T > std::vector<double>().max_size() / std::min((size_t)V, label_count + 1))
        return {};
    for (float value : logits)
        if (!std::isfinite(value))
            return {};

    std::vector<int> labels;
    labels.reserve(label_count);
    for (const auto& word : word_labels)
        labels.insert(labels.end(), word.begin(), word.end());
    const auto spans = ctc_forced_align_labels(logits.data(), T, V, labels, blank_id);
    if (spans.size() != label_count)
        return {};

    std::vector<ctc_label_span> words;
    words.reserve(word_labels.size());
    size_t offset = 0;
    for (const auto& word : word_labels) {
        words.push_back({spans[offset].start, spans[offset + word.size() - 1].end});
        offset += word.size();
    }
    return words;
}

