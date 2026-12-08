// test-utterance-stream.cpp — core_utt_stream::Stream (src/core/utterance_stream.h), the
// utterance stream behind crispasr_session_stream_open for offline backends (stream kind 4).
//
// Synthetic audio: each "word" is a 0.4 s tone burst whose amplitude encodes its index k
// (0.05 + 0.01 k), separated by short gaps; a fake transcriber turns the bursts of a buffer
// back into "w<k>" with word times. That makes the guarantees checkable: utterances split on
// pauses, partials appear before a commit, and forced commits of a long monologue neither
// lose, duplicate nor cut a word.

#include <catch2/catch_test_macros.hpp>

#include "core/utterance_stream.h"

#include <cmath>
#include <string>
#include <vector>

using core_utt_stream::Params;
using core_utt_stream::Result;
using core_utt_stream::Stream;

namespace {

constexpr int SR = 16000;

void add_silence(std::vector<float>& a, double s) {
    a.insert(a.end(), (size_t)(s * SR), 0.0f);
}

void add_word(std::vector<float>& a, int k, double s = 0.4) {
    const float amp = 0.05f + 0.01f * (float)k;
    const size_t n = (size_t)(s * SR);
    for (size_t i = 0; i < n; ++i)
        a.push_back(amp * (float)std::sin(2.0 * M_PI * 220.0 * (double)i / SR));
}

// Recognise bursts: 10 ms windows whose peak exceeds 0.02 belong to a word.
struct Fake {
    bool with_words = true;
    int calls = 0;
    bool operator()(const float* pcm, int n, bool, Result& out) {
        ++calls;
        out = Result{};
        const int W = SR / 100;
        int start = -1;
        float peak = 0.0f;
        auto close = [&](int end) {
            const int k = (int)std::lround((peak - 0.05f) / 0.01f);
            const std::string w = "w" + std::to_string(k);
            out.text += (out.text.empty() ? "" : " ") + w;
            if (with_words)
                out.words.push_back({w, (double)start / SR, (double)end / SR});
            start = -1;
            peak = 0.0f;
        };
        for (int i = 0; i + W <= n; i += W) {
            float m = 0.0f;
            for (int j = 0; j < W; ++j)
                m = std::max(m, std::fabs(pcm[i + j]));
            if (m > 0.02f) {
                if (start < 0)
                    start = i;
                peak = std::max(peak, m);
            } else if (start >= 0) {
                close(i);
            }
        }
        if (start >= 0)
            close(n - n % W);
        return true;
    }
};

// Feed in 100 ms packets, as a microphone would; flush at the end.
std::vector<std::string> run(Stream& st, const std::vector<float>& a) {
    std::vector<std::string> published;
    const size_t P = SR / 10;
    for (size_t i = 0; i < a.size(); i += P) {
        const int n = (int)std::min(P, a.size() - i);
        REQUIRE(st.feed(a.data() + i, n, false) >= 0);
        published.push_back(st.text());
    }
    REQUIRE(st.feed(nullptr, 0, true) >= 0);
    published.push_back(st.text());
    return published;
}

std::string words(int from, int to) {
    std::string s;
    for (int k = from; k <= to; ++k)
        s += (s.empty() ? "" : " ") + ("w" + std::to_string(k));
    return s;
}

} // namespace

TEST_CASE("utterances split on pauses, with partials before the commit", "[utterance-stream]") {
    std::vector<float> a;
    add_silence(a, 1.0);
    for (int k = 1; k <= 4; ++k) {
        add_word(a, k);
        add_silence(a, 0.15);
    }
    add_silence(a, 1.5); // pause: commits w1..w4
    for (int k = 5; k <= 6; ++k) {
        add_word(a, k);
        add_silence(a, 0.15);
    }
    add_silence(a, 1.0);

    Fake fake;
    Params p;
    p.partial_every_s = 0.5;
    Stream st([&](const float* x, int n, bool ww, Result& r) { return fake(x, n, ww, r); }, p);
    const auto pub = run(st, a);

    CHECK(st.text() == words(1, 6));
    CHECK(st.committed() == words(1, 6));
    CHECK(st.n_commits() == 2);
    // a partial showed w1 before the first utterance was committed
    bool saw_partial = false;
    for (const auto& t : pub)
        saw_partial |= (t.rfind("w1", 0) == 0 && t.find("w4") == std::string::npos);
    CHECK(saw_partial);
}

TEST_CASE("a long monologue is committed at word boundaries without losing or repeating a word", "[utterance-stream]") {
    std::vector<float> a;
    add_silence(a, 0.5);
    for (int k = 1; k <= 40; ++k) { // 40 x 0.6 s = 24 s without a pause
        add_word(a, k);
        add_silence(a, 0.2);
    }
    add_silence(a, 1.2);

    Fake fake;
    Params p;
    p.max_utt_s = 6.0;
    p.holdback_s = 1.5;
    p.partial_every_s = 1.0;
    Stream st([&](const float* x, int n, bool ww, Result& r) { return fake(x, n, ww, r); }, p);
    run(st, a);

    CHECK(st.text() == words(1, 40));
    CHECK(st.n_commits() >= 4); // several forced commits plus the final one
}

TEST_CASE("a quiet speaker after a loud one is still transcribed", "[utterance-stream]") {
    // Words at 1/30 of the usual level (peaks ~0.002-0.005, rms ~0.002), as a quiet or distant
    // recording gives. The fake recognises bursts relative to that level.
    std::vector<float> a;
    add_silence(a, 0.5);
    add_word(a, 1);
    add_silence(a, 1.2);
    for (int k = 2; k <= 4; ++k) {
        std::vector<float> w;
        add_word(w, k);
        for (float& x : w)
            x /= 30.0f;
        a.insert(a.end(), w.begin(), w.end());
        add_silence(a, 0.15);
    }
    add_silence(a, 1.2);
    int quiet_decodes = 0;
    Fake fake;
    Stream st([&](const float* x, int n, bool ww, Result& r) {
        float peak = 0.0f;
        for (int i = 0; i < n; ++i)
            peak = std::max(peak, std::fabs(x[i]));
        if (peak < 0.01f) { // the quiet utterance: scale it up for the fake recogniser
            ++quiet_decodes;
            std::vector<float> y(x, x + n);
            for (float& v : y)
                v *= 30.0f;
            return fake(y.data(), n, ww, r);
        }
        return fake(x, n, ww, r);
    });
    run(st, a);
    CHECK(quiet_decodes > 0);
    CHECK(st.text() == words(1, 4));
}

TEST_CASE("without word times a forced commit takes the whole buffer", "[utterance-stream]") {
    std::vector<float> a;
    for (int k = 1; k <= 20; ++k) {
        add_word(a, k);
        add_silence(a, 0.2);
    }
    add_silence(a, 1.2);

    Fake fake;
    fake.with_words = false;
    Params p;
    p.max_utt_s = 5.0;
    Stream st([&](const float* x, int n, bool ww, Result& r) { return fake(x, n, ww, r); }, p);
    run(st, a);

    // The buffer is cut where the cap falls, so a word may be split across two commits; every
    // word index still appears, in order.
    const std::string t = st.text();
    size_t pos = 0;
    for (int k = 1; k <= 20; ++k) {
        const size_t f = t.find("w" + std::to_string(k), pos);
        REQUIRE(f != std::string::npos);
        pos = f;
    }
}

TEST_CASE("flush commits the open utterance; silence alone publishes nothing", "[utterance-stream]") {
    Fake fake;
    Stream st([&](const float* x, int n, bool ww, Result& r) { return fake(x, n, ww, r); });
    std::vector<float> quiet;
    add_silence(quiet, 2.0);
    run(st, quiet);
    CHECK(st.text().empty());
    CHECK(fake.calls == 0);

    std::vector<float> a;
    add_word(a, 7);
    add_word(a, 8, 0.3);
    run(st, a);                    // no trailing pause: only the flush ends it
    CHECK(st.committed() == "w8"); // the two bursts touch: one word, read from the louder peak
}

TEST_CASE("joining and capitalisation helpers", "[utterance-stream]") {
    using namespace core_utt_stream;
    CHECK(join("hello", "world") == "hello world");
    CHECK(join(" hello ", "") == "hello");
    CHECK(join("你好", "世界") == "你好世界");
    CHECK(join("こんにちは。", "世界") == "こんにちは。世界");
    CHECK(join("hello", "世界") == "hello 世界");
    CHECK(decapitalize("Sentence") == "sentence");
    CHECK(decapitalize("I'm") == "I'm");
    CHECK(decapitalize("NASA") == "NASA");
    CHECK(ends_sentence("done."));
    CHECK(ends_sentence("终于。"));
    CHECK_FALSE(ends_sentence("and then"));
}
