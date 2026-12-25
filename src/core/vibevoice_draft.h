// core/vibevoice_draft.h — guesses the next tokens of a VibeVoice-ASR answer.
//
// The answer is a JSON array, one object per utterance:
//
//   [{"Start":0.0,"End":2.73,"Speaker":0,"Content":"…"},{"Start":3.97,…}]
//
// so the keys and punctuation are known in advance, and a repetition loop
// inside "Content" repeats what is already there. The decoder feeds the guess
// together with the newest token in one pass and keeps a guessed token only
// where it is the token it would have picked anyway: a wrong guess costs time,
// never text.
//
// Weight-free; tests/test-vibevoice-draft.cpp covers it without a model.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace core_vibevoice {

class AnswerDrafter {
public:
    explicit AnswerDrafter(const std::unordered_map<std::string, int32_t>& token_to_id) {
        const auto id = [&](const char* piece) {
            const auto it = token_to_id.find(piece);
            return it == token_to_id.end() ? -1 : it->second;
        };
        start_ = id("Start");
        end_ = id("End");
        speaker_ = id("Speaker");
        content_ = id("Content");
        colon_ = id("\":");
        colon_quote_ = id("\":\"");
        comma_ = id(",\"");
        for (int d = 0; d < 10; d++)
            digit_[d] = id(std::string(1, (char)('0' + d)).c_str());
    }

    // The next token of the answer, in order. `piece` is its vocabulary entry.
    void accept(int32_t token, const std::string& piece) {
        piece_ = piece;
        if (in_text_) {
            if (piece.find("\"}") != std::string::npos) {
                in_text_ = false;
                key_ = Key::None;
                value_.clear();
            } else {
                text_.push_back(token);
            }
            return;
        }
        if (token == start_)
            set_key(Key::Start);
        else if (token == end_)
            set_key(Key::End);
        else if (token == speaker_)
            set_key(Key::Speaker);
        else if (token == content_)
            set_key(Key::Content);
        else if (key_ == Key::Content && token == colon_quote_) {
            in_text_ = true;
            text_.clear();
        } else if (piece.find_first_not_of("0123456789.") == std::string::npos) {
            value_ += piece;
            if (key_ == Key::Start)
                start_value_ = value_;
        }
    }

    // Likely continuation, possibly empty.
    std::vector<int32_t> draft() const {
        if (in_text_)
            return repeat_text();
        std::vector<int32_t> out;
        if (!piece_.empty() && ends_with(piece_, "{\"")) {
            out = {start_, colon_};
        } else if (piece_ == ",\"") {
            append_next_key(out);
        } else if (value_complete()) {
            out = {comma_};
            append_next_key(out);
        }
        // A vocabulary without one of the pieces: stop at the gap.
        out.erase(std::find(out.begin(), out.end(), -1), out.end());
        return out;
    }

private:
    enum class Key { None, Start, End, Speaker, Content };
    static constexpr size_t kMinRepeat = 4, kMaxDraft = 16;

    static bool ends_with(const std::string& s, const char* tail) {
        const std::string t(tail);
        return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
    }

    void set_key(Key k) {
        key_ = k;
        value_.clear();
    }

    // Times have at most two decimals; speakers are taken as one digit.
    bool value_complete() const {
        if (key_ == Key::Speaker)
            return !value_.empty();
        if (key_ != Key::Start && key_ != Key::End)
            return false;
        const size_t dot = value_.find('.');
        return value_ == "0" || (dot != std::string::npos && value_.size() - dot == 3);
    }

    void append_next_key(std::vector<int32_t>& out) const {
        if (key_ == Key::Start) {
            out.insert(out.end(), {end_, colon_});
            // An utterance rarely crosses a multiple of ten seconds.
            const size_t whole = std::min(start_value_.find('.'), start_value_.size());
            for (size_t i = 0; i + 1 < whole; i++)
                out.push_back(digit_[start_value_[i] - '0']);
        } else if (key_ == Key::End) {
            out.insert(out.end(), {speaker_, colon_});
        } else if (key_ == Key::Speaker) {
            out.insert(out.end(), {content_, colon_quote_});
        }
    }

    // When the last kMinRepeat or more tokens of the text already occurred in
    // it, guess that it goes on as it did then, as far as the match is long.
    std::vector<int32_t> repeat_text() const {
        const size_t n = text_.size();
        size_t best = 0, from = 0;
        for (size_t end = n - std::min<size_t>(n, 1); end >= kMinRepeat; end--) {
            size_t len = 0;
            while (len < end && len < kMaxDraft && text_[end - 1 - len] == text_[n - 1 - len])
                len++;
            if (len > best) {
                best = len;
                from = end;
                if (len == kMaxDraft)
                    break;
            }
        }
        std::vector<int32_t> out;
        if (best < kMinRepeat)
            return out;
        for (size_t i = 0; i < best; i++)
            out.push_back(from + i < n ? text_[from + i] : out[from + i - n]);
        return out;
    }

    int32_t start_ = -1, end_ = -1, speaker_ = -1, content_ = -1, colon_ = -1, colon_quote_ = -1, comma_ = -1;
    int32_t digit_[10];
    Key key_ = Key::None;
    bool in_text_ = false;
    std::string piece_, value_, start_value_;
    std::vector<int32_t> text_;
};

} // namespace core_vibevoice
