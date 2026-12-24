// Prompt layout, constrained decoding and output parsing for dots.scribe-mini
// (dots-studio/dots.scribe-mini, a Qwen3-ASR-1.7B fine-tune).
//
// The model answers with exactly one compact JSON object:
//
//   {"speaker_count":2,"segments":[{"speaker":"speaker_0","start_s":0.42,
//    "end_s":2.18,"text":"..."}, ...]}
//
// Upstream decodes it greedily under a JSON-schema grammar (XGrammar) plus a
// loop suppressor ("AntiRep"/TextGuard); both are part of the published
// inference recipe, and both are reproduced here. Weight-free, unit-tested in
// tests/test-dots-scribe-format.cpp.
//
// Ported from the Apache-2.0 dots_scribe package (Dots Studio) as published in
// the Hugging Face Space hugging-apps/dots-scribe-mini.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace core_dots_scribe {

// ---------------------------------------------------------------------------
// Prompt: second markers interleaved with the audio placeholders ("TM2S")
// ---------------------------------------------------------------------------

constexpr int kMelFramesPerSecond = 100;

// Encoder frames for `mel_frames` 10 ms mel frames: every full second gives 13,
// the partial last one goes through three rounded-up stride-2 convolutions.
inline int audio_slots(int mel_frames) {
    if (mel_frames <= 0)
        return 0;
    return 13 * (mel_frames / kMelFramesPerSecond) + (mel_frames % kMelFramesPerSecond + 7) / 8;
}

struct Marker {
    int slot;   // the marker goes in front of this audio slot
    int second; // its text, a bare decimal integer
};

// Marker for second s sits at slot ceil(s / (duration / slots)); markers at or
// past the end are not written.
inline std::vector<Marker> marker_layout(int mel_frames, int interval_s = 2) {
    std::vector<Marker> out;
    const int64_t slots = audio_slots(mel_frames);
    if (slots <= 0 || interval_s <= 0)
        return out;
    for (int64_t s = 0; s <= mel_frames / kMelFramesPerSecond; s += interval_s) {
        const int64_t slot = (s * kMelFramesPerSecond * slots + mel_frames - 1) / mel_frames;
        if (slot >= slots)
            break;
        out.push_back({(int)slot, (int)s});
    }
    return out;
}

inline std::vector<int32_t> build_prompt(const std::vector<int32_t>& prefix, const std::vector<int32_t>& suffix,
                                         const std::vector<int32_t>& digit_ids, int32_t audio_pad_id, int mel_frames,
                                         int interval_s = 2) {
    const int slots = audio_slots(mel_frames);
    const std::vector<Marker> markers = marker_layout(mel_frames, interval_s);
    std::vector<int32_t> ids = prefix;
    ids.reserve(prefix.size() + (size_t)slots + markers.size() * 4 + suffix.size());
    size_t next = 0;
    for (int i = 0; i < slots; i++) {
        if (next < markers.size() && markers[next].slot == i) {
            // Qwen's pre-tokenizer takes one digit at a time, so a number is
            // always the ids of its digits.
            for (char c : std::to_string(markers[next].second))
                ids.push_back(digit_ids[(size_t)(c - '0')]);
            next++;
        }
        ids.push_back(audio_pad_id);
    }
    ids.insert(ids.end(), suffix.begin(), suffix.end());
    return ids;
}

// ---------------------------------------------------------------------------
// Limits (model card)
// ---------------------------------------------------------------------------

constexpr int kRecommendedSeconds = 20 * 60;
constexpr int kMaxSeconds = 40 * 60;

// Upstream's output budget. It is a ceiling, not an allocation: decoding stops
// when the object closes.
inline int default_max_new_tokens(double seconds) {
    return seconds <= kRecommendedSeconds ? 22000 : 44000;
}

// ---------------------------------------------------------------------------
// Grammar: the one JSON shape above, byte by byte
// ---------------------------------------------------------------------------

// Trivially copyable, so testing a candidate token is a copy plus feed().
class Grammar {
public:
    bool done() const { return step_ == DONE; }
    // A text value has just been closed: "}" comes next.
    bool text_closed() const { return step_ == CLOSE; }

    bool feed(const std::string& bytes) {
        for (unsigned char c : bytes)
            if (!feed(c))
                return false;
        return true;
    }

    // Would `bytes` (one whole token) be a legal continuation?
    bool accepts(const std::string& bytes) const {
        if (bytes.empty() || done())
            return false;
        Grammar g = *this;
        return g.feed(bytes);
    }

    bool feed(unsigned char c) {
        switch (step_) {
        case HEAD:
            return literal(c, "{\"speaker_count\":", COUNT);
        case COUNT:
            return number(c, /*integer=*/true, SEGMENTS);
        case SEGMENTS:
            return literal(c, ",\"segments\":[", FIRST);
        case FIRST:
            return c == '{' ? go(SPEAKER_KEY) : c == ']' ? go(TAIL) : false;
        case SPEAKER_KEY:
            return literal(c, "\"speaker\":\"speaker_", SPEAKER);
        case SPEAKER: // 0..99 without a leading zero
            if (c >= '0' && c <= '9') {
                if (sub_ == 0) {
                    sub_ = c == '0' ? 2 : 1;
                    return true;
                }
                if (sub_ == 1) {
                    sub_ = 2;
                    return true;
                }
                return false;
            }
            return c == '"' && sub_ > 0 ? go(START_KEY) : false;
        case START_KEY:
            return literal(c, ",\"start_s\":", START);
        case START:
            return number(c, false, END_KEY);
        case END_KEY:
            return literal(c, ",\"end_s\":", END);
        case END:
            return number(c, false, TEXT_KEY);
        case TEXT_KEY:
            return literal(c, ",\"text\":\"", TEXT);
        case TEXT:
            return text(c);
        case CLOSE:
            return c == '}' ? go(NEXT) : false;
        case NEXT:
            return c == ',' ? go(OPEN) : c == ']' ? go(TAIL) : false;
        case OPEN:
            return c == '{' ? go(SPEAKER_KEY) : false;
        case TAIL:
            return c == '}' ? go(DONE) : false;
        case DONE:
            return false;
        }
        return false;
    }

private:
    enum Step : uint8_t {
        HEAD,
        COUNT,
        SEGMENTS,
        FIRST,
        SPEAKER_KEY,
        SPEAKER,
        START_KEY,
        START,
        END_KEY,
        END,
        TEXT_KEY,
        TEXT,
        CLOSE,
        NEXT,
        OPEN,
        TAIL,
        DONE,
    };
    // Number sub-states.
    enum : uint8_t { N_BEGIN, N_SIGN, N_ZERO, N_INT, N_DOT, N_FRAC, N_EXP, N_EXP_SIGN, N_EXP_DIGITS };

    bool go(Step next) {
        step_ = next;
        pos_ = 0;
        sub_ = 0;
        return true;
    }

    bool literal(unsigned char c, const char* want, Step next) {
        if (c != (unsigned char)want[pos_])
            return false;
        if (want[++pos_] == '\0')
            return go(next);
        return true;
    }

    // A number ends at the ',' that opens the next key, so that byte is replayed.
    bool number(unsigned char c, bool integer, Step next) {
        const bool digit = c >= '0' && c <= '9';
        switch (sub_) {
        case N_BEGIN:
        case N_SIGN:
            if (c == '-' && sub_ == N_BEGIN) {
                sub_ = N_SIGN;
                return true;
            }
            // XGrammar's integer has no "-0".
            if (!digit || (integer && c == '0' && sub_ == N_SIGN))
                return false;
            sub_ = c == '0' ? N_ZERO : N_INT;
            return true;
        case N_ZERO:
        case N_INT:
            if (digit && sub_ == N_INT)
                return true;
            if (!integer && c == '.') {
                sub_ = N_DOT;
                return true;
            }
            break;
        case N_DOT:
            sub_ = N_FRAC;
            return digit;
        case N_FRAC:
        case N_EXP_DIGITS:
            if (digit)
                return true;
            break;
        case N_EXP:
            if (c == '+' || c == '-') {
                sub_ = N_EXP_SIGN;
                return true;
            }
            sub_ = N_EXP_DIGITS;
            return digit;
        case N_EXP_SIGN:
            sub_ = N_EXP_DIGITS;
            return digit;
        }
        if (!integer && sub_ != N_EXP_DIGITS && (c == 'e' || c == 'E')) {
            sub_ = N_EXP;
            return true;
        }
        return c == ',' && go(next) && feed(c);
    }

    // JSON string body. sub_: 0 plain, 1 after a backslash, 2..5 the \u hex
    // digits. pos_: UTF-8 continuation bytes still owed (a token may end inside
    // a character, but the string may not).
    bool text(unsigned char c) {
        if (pos_ > 0) {
            const bool ok = c >= lo_ && c <= hi_;
            lo_ = 0x80;
            hi_ = 0xBF;
            pos_--;
            return ok;
        }
        if (sub_ == 1) {
            sub_ = c == 'u' ? 2 : 0;
            return c == 'u' || (c != 0 && std::strchr("\"\\/bfnrt", c) != nullptr);
        }
        if (sub_ >= 2) {
            sub_ = sub_ == 5 ? 0 : (uint8_t)(sub_ + 1);
            return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        }
        if (c == '"')
            return go(CLOSE);
        if (c == '\\') {
            sub_ = 1;
            return true;
        }
        if (c < 0x20)
            return false;
        if (c < 0x80)
            return true;
        if (c < 0xC2 || c > 0xF4)
            return false;
        lo_ = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
        hi_ = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
        pos_ = c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
        return true;
    }

    Step step_ = HEAD;
    uint8_t pos_ = 0;
    uint8_t sub_ = 0;
    uint8_t lo_ = 0x80, hi_ = 0xBF;
};

// ---------------------------------------------------------------------------
// Loop suppression ("AntiRep")
// ---------------------------------------------------------------------------

// Logit penalties for the token that would continue a repeating suffix of `t`
// (tokens inside one text value).
inline std::map<int32_t, float> loop_penalties(const int32_t* t, int n) {
    std::map<int32_t, float> out;
    if (n >= 24) {
        const int from = std::max(0, n - 32);
        for (int i = n - 3; i < n; i++)
            if (std::count(t + from, t + n, t[i]) >= 12)
                out[t[i]] = 25.0f;
    }
    for (int period = 1; period <= std::min(16, n / 3); period++) {
        const int copies = period == 1 ? 4 : 3;
        const int span = period * copies;
        if (span > n)
            continue;
        const int32_t* tail = t + n - span;
        bool repeats = true;
        for (int i = period; i < span && repeats; i++)
            repeats = tail[i] == tail[i - period];
        if (repeats)
            out[tail[0]] = 50.0f;
    }
    return out;
}

// Tracks where the decoder is in the JSON by token id. Recurring keys are left
// alone; only text values and exact repeats of a whole segment are penalised.
class LoopGuard {
public:
    // Token ids of `text`, `speaker` and `":"`.
    LoopGuard(int32_t text_key, int32_t speaker_key, int32_t separator)
        : text_key_(text_key), speaker_key_(speaker_key), separator_(separator) {}

    void advance(int32_t token, const std::string& bytes) {
        ids_.push_back(token);
        const int n = (int)ids_.size();
        if (text_start_ >= 0) {
            for (char c : bytes) {
                if (escaped_) {
                    escaped_ = false;
                } else if (c == '\\') {
                    escaped_ = true;
                } else if (c == '"') {
                    text_start_ = -1;
                    break;
                }
            }
        } else if (token == separator_ && n >= 2) {
            if (ids_[(size_t)n - 2] == text_key_)
                text_start_ = n;
            else if (ids_[(size_t)n - 2] == speaker_key_)
                starts_.push_back(n - 2);
        }
    }

    std::map<int32_t, float> penalties() const {
        std::map<int32_t, float> out;
        const int n = (int)ids_.size();
        if (text_start_ >= 0) {
            const int from = std::max(text_start_, n - 48);
            out = loop_penalties(ids_.data() + from, n - from);
        }
        // A third identical segment, timestamps included. The same short reply
        // at another time is a different segment.
        if (starts_.size() >= 3) {
            const int a = starts_[starts_.size() - 3], b = starts_[starts_.size() - 2], c = starts_.back();
            const int len = n - c;
            if (len >= 10 && len < c - b && b - a == c - b &&
                std::equal(ids_.begin() + a, ids_.begin() + b, ids_.begin() + b) &&
                std::equal(ids_.begin() + c, ids_.end(), ids_.begin() + b))
                out[ids_[(size_t)(b + len)]] = 50.0f;
        }
        return out;
    }

private:
    int32_t text_key_, speaker_key_, separator_;
    std::vector<int32_t> ids_;
    std::vector<int> starts_;
    int text_start_ = -1;
    bool escaped_ = false;
};

// Highest-scoring token the grammar allows, or -1 if none is. Modifies `logits`.
// `pieces[id]` holds each token's bytes, empty for ids that must never appear
// (special and padding tokens).
inline int32_t pick_token(float* logits, int vocab, const Grammar& grammar, const std::vector<std::string>& pieces) {
    const int n = std::min(vocab, (int)pieces.size());
    if (n <= 0)
        return -1;
    // The model nearly always proposes a legal token, so check the best few one
    // by one before paying for a scan of the whole vocabulary.
    for (int attempt = 0; attempt < 8; attempt++) {
        const int best = (int)(std::max_element(logits, logits + n) - logits);
        if (!std::isfinite(logits[best]))
            break;
        if (grammar.accepts(pieces[(size_t)best]))
            return best;
        logits[best] = -INFINITY;
    }
    int32_t best = -1;
    for (int i = 0; i < n; i++)
        if (std::isfinite(logits[i]) && (best < 0 || logits[i] > logits[best]) && grammar.accepts(pieces[(size_t)i]))
            best = i;
    return best;
}

// ---------------------------------------------------------------------------
// Drafting: most of an answer is JSON scaffolding
// ---------------------------------------------------------------------------

// Guesses the tokens that come next, so that one forward pass can cover several
// of them. The decoder keeps a drafted token only where it equals its own greedy
// choice, so a wrong guess costs time, not accuracy.
//
// Between two texts an answer reads, one word per token,
//   },{" speaker ":" speaker _ N "," start _s ": S . D D ," end _s ": E . D D ," text ":"
// The speaker and the decimals are the model's news, so a draft ends there. The
// whole seconds are guessed: turns tend to start where the last one ended and
// often end in the second they started.
class Drafter {
public:
    // `pieces[id]` as for pick_token. A vocabulary without one of the pieces
    // above turns drafting off.
    explicit Drafter(const std::vector<std::string>& pieces) {
        auto id = [&](const char* piece) {
            const auto it = std::find(pieces.begin(), pieces.end(), piece);
            ready_ = ready_ && it != pieces.end();
            return (int32_t)(it - pieces.begin());
        };
        const int32_t speaker = id("speaker"), colon_quote = id("\":\""), seconds = id("_s"), colon = id("\":"),
                      comma = id(",\"");
        speaker_ = {speaker, colon_quote, speaker, id("_")};
        start_ = {id("\",\""), id("start"), seconds, colon};
        end_ = {comma, id("end"), seconds, colon};
        text_ = {comma, id("text"), colon_quote};
        next_ = id("},{\"");
        dot_ = id(".");
        for (int d = 0; d < 10; d++)
            digits_[d] = id(std::string(1, (char)('0' + d)).c_str());
    }

    // Call for every token of the answer.
    void advance(int32_t token, const std::string& bytes) {
        head_.push_back(token);
        const size_t n = bytes.size();
        if (n >= 2 && bytes.compare(n - 2, 2, "{\"") == 0) { // a segment opens
            head_.clear();
            in_head_ = true;
        }
    }

    // Likely continuation, possibly empty. `text_closed`: the last token ended
    // a text value and nothing more.
    std::vector<int32_t> draft(bool text_closed) {
        std::vector<int32_t> out;
        if (!ready_)
            return out;
        if (text_closed) {
            out.push_back(next_);
            out.insert(out.end(), speaker_.begin(), speaker_.end());
            return out;
        }
        if (!in_head_)
            return out;

        size_t i = 0; // position in the segment so far
        auto fixed = [&](const std::vector<int32_t>& run) {
            for (int32_t t : run) {
                if (i == head_.size())
                    out.push_back(t);
                else if (head_[i++] != t)
                    return in_head_ = false; // not the usual spelling: leave this segment alone
            }
            return true;
        };
        auto digits = [&](int& value) {
            const size_t from = i;
            for (value = 0; i < head_.size(); i++) {
                const auto d = std::find(digits_, digits_ + 10, head_[i]);
                if (d == digits_ + 10)
                    break;
                value = std::min(value, 1000000) * 10 + (int)(d - digits_);
            }
            return (int)(i - from);
        };
        // True once the number is complete.
        auto number = [&](int guess, int& value) {
            const int n = digits(value);
            if (i == head_.size()) {
                const std::string want = std::to_string(guess);
                const std::string have = n ? std::to_string(value) : std::string();
                if (want.compare(0, have.size(), have) == 0)
                    for (size_t k = have.size(); k < want.size(); k++)
                        out.push_back(digits_[want[k] - '0']);
                out.push_back(dot_);
                return false;
            }
            if (head_[i] != dot_)
                return true;
            i++;
            int decimals = 0;
            return digits(decimals) >= 2 || i < head_.size();
        };
        int speaker = 0, start = 0, end = 0;
        if (!fixed(speaker_) || digits(speaker) == 0 || !fixed(start_) || !number(last_end_, start) || !fixed(end_) ||
            !number(start, end))
            return out;
        last_end_ = end;
        if (fixed(text_) && out.empty())
            in_head_ = false; // inside the text
        return out;
    }

private:
    std::vector<int32_t> speaker_, start_, end_, text_;
    int32_t next_ = -1, dot_ = -1, digits_[10] = {};
    std::vector<int32_t> head_; // tokens since the segment opened
    int last_end_ = 0;
    bool ready_ = true, in_head_ = false;
};

// ---------------------------------------------------------------------------
// Output parsing
// ---------------------------------------------------------------------------

struct Turn {
    int speaker = 0; // speaker_N
    int64_t t0_cs = 0;
    int64_t t1_cs = 0;
    bool late_end = false; // t1 was shortened from over a second past the end of the audio
    std::string text;
};

struct Transcript {
    std::vector<Turn> turns;
    bool complete = false; // the object was closed
    int out_of_range = 0;  // turns dropped because they start after the audio ends
};

namespace detail {

inline void append_utf8(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out += (char)cp;
    } else if (cp < 0x800) {
        out += (char)(0xC0 | (cp >> 6));
        out += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char)(0xE0 | (cp >> 12));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    } else {
        out += (char)(0xF0 | (cp >> 18));
        out += (char)(0x80 | ((cp >> 12) & 0x3F));
        out += (char)(0x80 | ((cp >> 6) & 0x3F));
        out += (char)(0x80 | (cp & 0x3F));
    }
}

// Reads the body of a JSON string from `i` to its closing quote (consumed).
inline bool read_string(const std::string& s, size_t& i, std::string& out) {
    auto hex4 = [&](size_t at, uint32_t& v) {
        if (at + 4 > s.size())
            return false;
        v = 0;
        for (size_t k = at; k < at + 4; k++) {
            const char c = s[k];
            const int d = c >= '0' && c <= '9'   ? c - '0'
                          : c >= 'a' && c <= 'f' ? c - 'a' + 10
                          : c >= 'A' && c <= 'F' ? c - 'A' + 10
                                                 : -1;
            if (d < 0)
                return false;
            v = v * 16 + (uint32_t)d;
        }
        return true;
    };
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"')
            return true;
        if (c != '\\') {
            out += c;
            continue;
        }
        if (i >= s.size())
            return false;
        const char e = s[i++];
        switch (e) {
        case 'b':
            out += '\b';
            break;
        case 'f':
            out += '\f';
            break;
        case 'n':
            out += '\n';
            break;
        case 'r':
            out += '\r';
            break;
        case 't':
            out += '\t';
            break;
        case 'u': {
            uint32_t cp = 0, low = 0;
            if (!hex4(i, cp))
                return false;
            i += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u' &&
                hex4(i + 2, low) && low >= 0xDC00 && low < 0xE000) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                i += 6;
            } else if ((cp >= 0xD800 && cp < 0xE000) || cp == 0) {
                cp = 0xFFFD; // half of a surrogate pair, or a NUL that would end the C string
            }
            append_utf8(cp, out);
            break;
        }
        default:
            out += e; // '"', '\\', '/'
        }
    }
    return false;
}

inline std::string trim(const std::string& s) {
    const char* ws = " \t\r\n";
    const size_t b = s.find_first_not_of(ws);
    return b == std::string::npos ? std::string() : s.substr(b, s.find_last_not_of(ws) - b + 1);
}

} // namespace detail

// Reads the compact object Grammar enforces. A truncated answer yields the
// turns that were finished, with complete = false.
inline Transcript parse(const std::string& raw, double duration_s) {
    Transcript out;
    size_t i = 0;
    auto eat = [&](const char* lit) {
        const size_t n = std::strlen(lit);
        if (raw.compare(i, n, lit) != 0)
            return false;
        i += n;
        return true;
    };
    auto number = [&](double& v) {
        const char* begin = raw.c_str() + i;
        // The grammar admits only [-0-9.eE+]; parse by hand because strtod
        // follows the process locale's decimal point.
        double sign = 1, scale = 1;
        const char* p = begin;
        if (*p == '-') {
            sign = -1;
            p++;
        }
        if (*p < '0' || *p > '9')
            return false;
        v = 0;
        for (; *p >= '0' && *p <= '9'; p++)
            v = v * 10 + (*p - '0');
        if (*p == '.')
            for (p++; *p >= '0' && *p <= '9'; p++) {
                scale /= 10;
                v += (*p - '0') * scale;
            }
        if (*p == 'e' || *p == 'E') {
            char* after = nullptr;
            const long e = std::strtol(p + 1, &after, 10);
            v *= std::pow(10.0, (double)std::max(-400L, std::min(400L, e)));
            p = after;
        }
        v *= sign;
        i += (size_t)(p - begin);
        return std::isfinite(v);
    };

    double count = 0;
    if (!eat("{\"speaker_count\":") || !number(count) || !eat(",\"segments\":["))
        return out;
    const int64_t end_cs = (int64_t)std::llround(duration_s * 100.0);
    while (eat("{\"speaker\":\"speaker_")) {
        double speaker = 0, start = 0, end = 0;
        std::string text;
        if (!number(speaker) || !eat("\",\"start_s\":") || !number(start) || !eat(",\"end_s\":") || !number(end) ||
            !eat(",\"text\":\"") || !detail::read_string(raw, i, text) || !eat("}"))
            break;
        eat(",");
        Turn t;
        t.speaker = (int)speaker;
        t.text = detail::trim(text);
        if (t.text.empty())
            continue;
        // Clamp before scaling: "1e300" is a legal number here.
        t.t0_cs = std::llround(std::max(0.0, std::min(start, 1e9)) * 100.0);
        t.t1_cs = std::llround(std::max(0.0, std::min(end, 1e9)) * 100.0);
        if (t.t0_cs >= end_cs) {
            out.out_of_range++;
            continue;
        }
        // Up to a second over is rounding at the last frame. More suggests that the
        // model lost track of time there.
        t.late_end = t.t1_cs > end_cs + 100;
        // An empty or reversed span keeps its words: 10 ms long instead.
        t.t1_cs = std::max(t.t0_cs + 1, std::min(t.t1_cs, end_cs));
        out.turns.push_back(std::move(t));
    }
    out.complete = raw.compare(i, std::string::npos, "]}") == 0;
    std::stable_sort(out.turns.begin(), out.turns.end(), [](const Turn& a, const Turn& b) {
        return a.t0_cs != b.t0_cs ? a.t0_cs < b.t0_cs : a.t1_cs < b.t1_cs;
    });
    return out;
}

} // namespace core_dots_scribe
