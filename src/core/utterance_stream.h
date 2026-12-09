// Utterance streaming for offline (non-streaming) ASR backends.
//
// Most backends only transcribe a whole clip. They are fast enough to fake a
// live transcript: an energy VAD splits the incoming 16 kHz PCM into
// utterances, the open utterance is re-transcribed every `partial_every_s`
// (a "partial"), and when the speaker pauses it is transcribed once more and
// committed. An utterance that runs past `max_utt_s` is committed up to the
// last word that ends `holdback_s` before the end of the buffer, using the
// backend's word timestamps; the rest of the audio stays open, so no word is
// cut in half. Backends without word timestamps commit the whole buffer.
//
// The published text is the committed transcript plus the current partial;
// partials may still revise their last words. Pure logic, no model: the
// transcription call is injected, so tests can drive it with a fake.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace core_utt_stream {

struct Word {
    std::string text;
    double t0 = 0.0; // seconds, relative to the transcribed buffer
    double t1 = 0.0;
};

struct Result {
    std::string text;
    std::vector<Word> words; // empty when the backend has no word timestamps
};

// Transcribe `n` samples of 16 kHz mono PCM. `want_words` asks for word times
// (only needed for a forced commit). Return false on failure.
using TranscribeFn = std::function<bool(const float* pcm, int n, bool want_words, Result& out)>;

struct Params {
    int sample_rate = 16000;
    int frame = 480;              // 30 ms VAD frames
    double preroll_s = 0.5;       // audio kept from before speech starts
    double end_silence_s = 0.8;   // pause that ends an utterance
    double min_speech_s = 0.25;   // utterances with less speech are dropped
    double partial_every_s = 1.0; // new audio between partial decodes
    double max_utt_s = 20.0;      // forced commit beyond this
    double holdback_s = 2.0;      // on a forced commit, keep the last N s open
    float min_rms = 0.0005f;      // absolute floor (~-66 dBFS): speech is judged against the noise estimate;
                                  // a fixed 0.006 floor dropped quiet recordings (rms 0.002-0.003) as silence
    float noise_mult = 3.0f;      // speech = rms > noise_mult * 10th-percentile rms
};

inline uint32_t first_cp(const std::string& s) {
    if (s.empty())
        return 0;
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    if (p[0] < 0x80)
        return p[0];
    if ((p[0] >> 5) == 0x6 && s.size() >= 2)
        return ((p[0] & 0x1Fu) << 6) | (p[1] & 0x3Fu);
    if ((p[0] >> 4) == 0xE && s.size() >= 3)
        return ((p[0] & 0x0Fu) << 12) | ((p[1] & 0x3Fu) << 6) | (p[2] & 0x3Fu);
    if ((p[0] >> 3) == 0x1E && s.size() >= 4)
        return ((p[0] & 0x07u) << 18) | ((p[1] & 0x3Fu) << 12) | ((p[2] & 0x3Fu) << 6) | (p[3] & 0x3Fu);
    return 0;
}

inline uint32_t last_cp(const std::string& s) {
    size_t i = s.size();
    while (i > 0) {
        --i;
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80)
            return first_cp(s.substr(i));
    }
    return 0;
}

// Chinese / Japanese script: joined without a space.
inline bool is_cjk(uint32_t cp) {
    return (cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x3400 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0xFF66 && cp <= 0xFF9F) || (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF01 && cp <= 0xFF0F);
}

inline std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\t' || s[a] == '\r'))
        ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\t' || s[b - 1] == '\r'))
        --b;
    return s.substr(a, b - a);
}

inline std::string join(const std::string& a_in, const std::string& b_in) {
    const std::string a = trim(a_in), b = trim(b_in);
    if (a.empty())
        return b;
    if (b.empty())
        return a;
    if (is_cjk(last_cp(a)) && is_cjk(first_cp(b)))
        return a + b;
    return a + " " + b;
}

inline bool ends_sentence(const std::string& t_in) {
    const std::string t = trim(t_in);
    if (t.empty())
        return true;
    const uint32_t cp = last_cp(t);
    return cp == '.' || cp == '!' || cp == '?' || cp == 0x3002 /*。*/ || cp == 0xFF01 /*！*/ || cp == 0xFF1F /*？*/ ||
           cp == 0x2026 /*…*/;
}

// Lower-case the first letter of text that continues a sentence cut by a forced
// commit ("Word" -> "word"; leaves "I'm", acronyms and non-ASCII alone).
inline std::string decapitalize(const std::string& t) {
    if (t.size() >= 2 && t[0] >= 'A' && t[0] <= 'Z' && t[1] >= 'a' && t[1] <= 'z' && t.compare(0, 2, "I'") != 0) {
        std::string r = t;
        r[0] = (char)(r[0] - 'A' + 'a');
        return r;
    }
    return t;
}

class Stream {
public:
    Stream(TranscribeFn fn, const Params& p = {}) : fn_(std::move(fn)), p_(p) {}

    // Feed PCM (n may be 0 with flush). Returns 1 if the published text changed,
    // 0 if not, -2 if a transcription failed.
    int feed(const float* pcm, int n, bool flush) {
        if (pcm && n > 0)
            carry_.insert(carry_.end(), pcm, pcm + n);
        const std::string before = text();
        const int F = p_.frame;
        size_t off = 0;
        for (; off + (size_t)F <= carry_.size(); off += F) {
            if (!frame(&carry_[off]))
                return fail();
        }
        carry_.erase(carry_.begin(), carry_.begin() + (std::ptrdiff_t)off);
        if (flush) {
            if (!carry_.empty() && open_) // the tail belongs to the open utterance
                seg_.insert(seg_.end(), carry_.begin(), carry_.end());
            carry_.clear();
            if (open_ && !end_utterance())
                return fail();
        } else if (open_) {
            const double len_s = (double)seg_.size() / p_.sample_rate;
            if (len_s >= p_.max_utt_s) {
                if (!force_commit())
                    return fail();
            } else if ((double)(seg_.size() - last_partial_) / p_.sample_rate >= p_.partial_every_s &&
                       speech_frames_ * (double)F / p_.sample_rate >= p_.min_speech_s) {
                Result r;
                if (!fn_(seg_.data(), (int)seg_.size(), false, r))
                    return fail();
                partial_ = fix(trim(r.text));
                last_partial_ = seg_.size();
            }
        }
        return text() != before ? 1 : 0;
    }

    std::string text() const { return join(committed_, partial_); }
    const std::string& committed() const { return committed_; }
    // Absolute stream time (s) of the end of the audio consumed so far.
    double time_s() const { return (double)total_ / p_.sample_rate; }
    int n_commits() const { return n_commits_; }

private:
    int fail() {
        failed_ = true;
        return -2;
    }

    std::string fix(const std::string& t) const { return continuing_ ? decapitalize(t) : t; }

    bool is_speech(const float* f) {
        double acc = 0.0;
        for (int i = 0; i < p_.frame; ++i)
            acc += (double)f[i] * f[i];
        const float rms = (float)std::sqrt(acc / p_.frame);
        recent_.push_back(rms);
        if (recent_.size() > 100)
            recent_.pop_front();
        std::vector<float> v(recent_.begin(), recent_.end());
        const size_t k = v.size() / 10;
        std::nth_element(v.begin(), v.begin() + (std::ptrdiff_t)k, v.end());
        return rms > std::max(p_.min_rms, v[k] * p_.noise_mult);
    }

    bool frame(const float* f) {
        const bool speech = is_speech(f);
        total_ += p_.frame;
        const size_t preroll_frames = (size_t)std::lround(p_.preroll_s * p_.sample_rate / p_.frame);
        if (!open_) {
            if (speech) {
                open_ = true;
                seg_.clear();
                for (const auto& pf : preroll_)
                    seg_.insert(seg_.end(), pf.begin(), pf.end());
                preroll_.clear();
                seg_.insert(seg_.end(), f, f + p_.frame);
                speech_frames_ = 1;
                silence_frames_ = 0;
                last_partial_ = 0;
            } else {
                preroll_.emplace_back(f, f + p_.frame);
                if (preroll_.size() > preroll_frames)
                    preroll_.pop_front();
            }
            return true;
        }
        seg_.insert(seg_.end(), f, f + p_.frame);
        if (speech) {
            ++speech_frames_;
            silence_frames_ = 0;
        } else if (++silence_frames_ * (double)p_.frame / p_.sample_rate >= p_.end_silence_s) {
            return end_utterance();
        }
        return true;
    }

    // Transcribe the whole open utterance (trailing silence included: quiet
    // words can look like silence to the VAD) and commit it.
    bool end_utterance() {
        bool ok = true;
        if (speech_frames_ * (double)p_.frame / p_.sample_rate >= p_.min_speech_s && !seg_.empty()) {
            Result r;
            ok = fn_(seg_.data(), (int)seg_.size(), false, r);
            if (ok && !trim(r.text).empty()) {
                committed_ = join(committed_, fix(trim(r.text)));
                ++n_commits_;
            }
        }
        open_ = false;
        seg_.clear();
        partial_.clear();
        speech_frames_ = silence_frames_ = 0;
        last_partial_ = 0;
        continuing_ = false;
        return ok;
    }

    bool force_commit() {
        Result r;
        if (!fn_(seg_.data(), (int)seg_.size(), true, r))
            return false;
        const double len_s = (double)seg_.size() / p_.sample_rate;
        const double cutoff = len_s - p_.holdback_s;
        size_t cut = 0;
        std::string text;
        if (!r.words.empty()) {
            double last_end = 0.0;
            for (const auto& w : r.words) {
                if (w.t1 > cutoff || w.t1 <= 0.0)
                    break;
                text = join(text, w.text);
                last_end = w.t1;
            }
            if (!text.empty())
                cut = std::min(seg_.size(), (size_t)std::lround(last_end * p_.sample_rate));
            else // nothing recognisable before the holdback: drop all but the holdback
                cut = seg_.size() - std::min(seg_.size(), (size_t)std::lround(p_.holdback_s * p_.sample_rate));
        } else { // no word times: commit everything, as a plain chunked transcript would
            text = trim(r.text);
            cut = seg_.size();
        }
        if (!text.empty()) {
            committed_ = join(committed_, fix(text));
            ++n_commits_;
            continuing_ = !ends_sentence(text);
        }
        seg_.erase(seg_.begin(), seg_.begin() + (std::ptrdiff_t)cut);
        partial_.clear();
        last_partial_ = 0;
        if (seg_.empty()) {
            open_ = false;
            speech_frames_ = silence_frames_ = 0;
        }
        return true;
    }

    TranscribeFn fn_;
    Params p_;
    std::vector<float> carry_; // samples not yet forming a full frame
    std::deque<std::vector<float>> preroll_;
    std::deque<float> recent_;
    std::vector<float> seg_; // the open utterance
    bool open_ = false;
    int speech_frames_ = 0, silence_frames_ = 0;
    size_t last_partial_ = 0;
    std::string committed_, partial_;
    bool continuing_ = false;
    bool failed_ = false;
    int64_t total_ = 0;
    int n_commits_ = 0;
};

} // namespace core_utt_stream
