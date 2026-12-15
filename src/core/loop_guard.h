// core/loop_guard.h — catch a decoder's repetition loop while it is decoded.
//
// A greedy decoder can fall into a loop that repeats one token cycle until the
// token cap ("Ja. Ja. Ja. ..." for thousands of tokens). core_ngram::fix_loops
// collapses such a loop in the text afterwards, but by then the decode has run
// to its cap, and the speech after the loop's start is missing from the text.
// The guard watches the token stream instead. When the last kWindow tokens are
// one exact cycle of at most kMaxPeriod tokens, it bans the token that would
// continue the cycle from the next pick. When the decoder answers a ban with
// end of text, or a loop comes back after kMaxKicks bans, the decode should
// stop as looped, so that the caller can retry the audio in another way.
//
// The test is strict on purpose: the whole window must repeat exactly, which
// for a 3-token word means 64 repeats in a row. Real speech, even a repeated
// "ja, ja, ja", differs long before that, so a decode without a loop is
// byte-identical with and without the guard.

#pragma once

#include <cstdint>
#include <vector>

namespace core_loop_guard {

struct Guard {
    static constexpr int kWindow = 192;   // tail tokens that must be one exact cycle
    static constexpr int kMaxPeriod = 32; // longest cycle looked for: 6 cycles fill the window
    static constexpr int kMaxKicks = 3;   // loops repaired before giving up

    int kicks = 0;    // loops caught so far
    int32_t ban = -1; // token to mask from the next pick, or -1

    // Takes the token picked with `ban` masked. Returns false when the decode
    // should stop as looped: the loop came back once too often, or the
    // decoder answered a ban with end of text. That is no repair: the speech
    // after the loop is still missing. Measured on a 346 s window that loops
    // on "Ja.": the first ban ended the decode 51 words short, exactly where
    // the loop began.
    bool accept(int32_t token, int32_t eos_id) {
        if (token == eos_id)
            return ban < 0;
        ban = -1;
        tail_.push_back(token);
        if (tail_.size() >= 2 * (size_t)kWindow) // trim in batches, not on every token
            tail_.erase(tail_.begin(), tail_.end() - kWindow);
        const int p = find_period();
        if (!p)
            return true;
        if (++kicks > kMaxKicks)
            return false;
        ban = tail_[tail_.size() - (size_t)p];
        return true;
    }

private:
    std::vector<int32_t> tail_;

    int find_period() const {
        if (tail_.size() < (size_t)kWindow)
            return 0;
        const int32_t* t = tail_.data() + tail_.size() - kWindow;
        for (int p = 1; p <= kMaxPeriod; p++) {
            int i = p;
            while (i < kWindow && t[i] == t[i - p])
                i++;
            if (i == kWindow)
                return p;
        }
        return 0;
    }
};

} // namespace core_loop_guard
