#include "crispasr_aligner.h"
#include "core/anchored_alignment.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

// PRODUCTION_TOKENIZERS

std::vector<std::string> crispasr_tokenise_align_words(const std::string& text) {
    return tokenise_words(text);
}

struct qwen3_asr_context {};
struct qwen3_asr_context_params {
    int n_threads = 0;
    int verbosity = 0;
};
enum class AlignerType { None, Qwen3FA };
static std::mutex g_aligner_cache_mtx;
static void* g_aligner_cache_ctx = nullptr;
static std::string g_aligner_cache_path;
static AlignerType g_aligner_cache_type = AlignerType::None;
static int model_loads = 0;
static int inference_calls = 0;
static int head_rc = 0;
static std::vector<int64_t> head_starts, head_ends;
static constexpr int QWEN3_FA_MAX_CHUNK_SAMPLES = 120 * 16000;
static void aligner_cache_free_locked() {
    g_aligner_cache_ctx = nullptr;
}
static qwen3_asr_context_params qwen3_asr_context_default_params() {
    return {};
}
static qwen3_asr_context* qwen3_asr_init_from_file(const char*, qwen3_asr_context_params) {
    static qwen3_asr_context context;
    ++model_loads;
    return &context;
}
static int qwen3_asr_lm_head_dim(qwen3_asr_context*) {
    return 5000;
}
static int qwen3_asr_align_words(qwen3_asr_context*, const float*, int, const char**, int n, int64_t* starts,
                                 int64_t* ends) {
    ++inference_calls;
    if (head_rc != 0)
        return head_rc;
    check((size_t)n == head_starts.size() && (size_t)n == head_ends.size(), "injected head shape mismatch");
    std::copy(head_starts.begin(), head_starts.end(), starts);
    std::copy(head_ends.begin(), head_ends.end(), ends);
    return 0;
}

// PRODUCTION_WRAPPER

static std::vector<CrispasrAlignedWord> restore(std::vector<CrispasrAlignedWord> words, const std::string& transcript) {
    const auto orig_words = tokenise_words(transcript);
    const auto display_words = tokenise_display_words(transcript);
    // PRODUCTION_RESTORE
    return restore_text(std::move(words));
}

struct crispasr_word {
    std::string text;
    int64_t t0 = 0, t1 = 0;
};
struct crispasr_segment {
    std::string text;
    int64_t t0 = 0, t1 = 0;
    std::vector<crispasr_word> words;
    std::string speaker = "original speaker";
};
struct recorded_call {
    std::string text;
    int samples;
    int64_t offset;
};
static std::vector<recorded_call> calls;
static int failure_call = 0;
static bool cross_segment = false;
static bool coalesce_return = false;

std::vector<CrispasrAlignedWord> crispasr_align_words(const std::string&, const std::string& transcript, const float*,
                                                      int n_samples, int64_t offset_cs, int, bool* load_failed, int) {
    if (load_failed)
        *load_failed = false;
    calls.push_back({transcript, n_samples, offset_cs});
    if ((int)calls.size() == failure_call)
        return {};
    const auto units = tokenise_words(transcript);
    if (cross_segment) {
        CrispasrAlignedWord joined{transcript, offset_cs, offset_cs + 20};
        joined.input_units = units.size();
        return {joined};
    }
    std::vector<CrispasrAlignedWord> out;
    const int64_t span = (int64_t)n_samples * 100 / 16000;
    for (size_t i = 0; i < units.size(); ++i)
        out.push_back({units[i], offset_cs + (int64_t)i * span / (int64_t)units.size(),
                       offset_cs + (int64_t)(i + 1) * span / (int64_t)units.size()});
    if (coalesce_return && out.size() > 2) {
        out[0].text += out[1].text;
        out[0].t1_cs = out[1].t1_cs;
        out[0].input_units = 2;
        out.erase(out.begin() + 1);
    }
    return out;
}

// PRODUCTION_CLI

// PRODUCTION_GROUP

static std::vector<CrispasrAlignedWord> head(std::vector<int64_t> starts, std::vector<int64_t> ends,
                                             int n_samples = 16000) {
    head_starts = std::move(starts);
    head_ends = std::move(ends);
    std::vector<std::string> text(head_starts.size(), "語");
    float sample = 0;
    return align_qwen3_fa_one_chunk(nullptr, text, &sample, n_samples, 500);
}

static crispasr_segment uneven_segment(int64_t offset = 500) {
    crispasr_segment seg;
    seg.t0 = offset;
    seg.t1 = offset + 24000;
    for (int i = 0; i < 10; ++i) {
        seg.text += "前";
        seg.words.push_back({"前", offset + 100 + 10 * i, offset + 110 + 10 * i});
    }
    seg.text += "。";
    for (int i = 0; i < 200; ++i) {
        seg.text += "後";
        seg.words.push_back({"後", offset + 20000 + 10 * i, offset + 20010 + 10 * i});
    }
    seg.text += "！";
    return seg;
}

static bool same_segment(const crispasr_segment& a, const crispasr_segment& b) {
    if (a.text != b.text || a.t0 != b.t0 || a.t1 != b.t1 || a.speaker != b.speaker || a.words.size() != b.words.size())
        return false;
    for (size_t i = 0; i < a.words.size(); ++i) {
        if (a.words[i].text != b.words[i].text || a.words[i].t0 != b.words[i].t0 || a.words[i].t1 != b.words[i].t1)
            return false;
    }
    return true;
}

int main(int argc, char** argv) {
    try {
        check(argc == 2, "case required");
        const std::string mode = argv[1];
        if (mode == "valid") {
            const auto v = head({0, 160}, {80, 240});
            check(v.size() == 2 && v[0].t0_cs == 500 && v[1].t1_cs == 524, "measured spans/offset changed");
            check(v[0].input_units == 1 && v[1].input_units == 1, "normal units changed");
        } else if (mode == "sparse-ties") {
            for (int tied : {1, 2}) {
                std::vector<int64_t> s(1 + tied, 80), e(1 + tied, 80);
                s[0] = 0;
                auto suffix = head(s, e);
                check(suffix.size() == 1 && suffix[0].input_units == (size_t)1 + tied, "suffix ties not grouped");
                check(suffix[0].t0_cs == 500 && suffix[0].t1_cs == 508, "suffix ties invented timestamps");
                s.assign(1 + tied, 0);
                e.assign(1 + tied, 0);
                e.back() = 80;
                auto prefix = head(s, e);
                check(prefix.size() == 1 && prefix[0].input_units == (size_t)1 + tied, "prefix ties not grouped");
                check(prefix[0].t0_cs == 500 && prefix[0].t1_cs == 508, "prefix ties invented timestamps");
            }
        } else if (mode == "collapsed") {
            check(head({0, 80, 80, 80, 80}, {80, 80, 80, 80, 160}).empty(), "long collapsed run accepted");
            check(head({0, 0}, {0, 0}).empty(), "all-zero alignment accepted");
            check(head({0, 160, 240}, {80, 160, 320}).empty(), "isolated tie invented a span");
            check(head({0, 40}, {80, 160}).empty(), "overlapping units accepted");
            check(head({-1}, {80}).empty(), "negative start accepted");
            check(head({0, 0}, {-1, 80}).empty(), "negative raw end rounded into an accepted tie");
            check(head({0, 79}, {80, 160}).empty(), "backward raw start hidden by centisecond rounding");
            check(head({0}, {1200}).empty(), "out-of-clip class accepted");
            head_rc = -1;
            check(head({0}, {80}).empty(), "model failure accepted");
        } else if (mode == "unanchored") {
            float dummy = 0;
            check(align_qwen3_fa("model", {"語"}, &dummy, 120 * 16000 + 1, 0, 1).empty(), "long input accepted");
            check(model_loads == 0 && inference_calls == 0, "unanchored input started model work");
        } else if (mode == "restore") {
            CrispasrAlignedWord joined{"labels", 100, 120};
            joined.input_units = 3;
            auto japanese = restore({joined}, "「寿司」、ね！");
            check(japanese.size() == 1 && japanese[0].text == "「寿司」、ね！", "Japanese display text lost");
            joined.input_units = 2;
            auto latin = restore({joined}, "Hello, world!");
            check(latin.size() == 1 && latin[0].text == "Hello, world!", "Latin spacing/punctuation lost");
            auto digits = restore({joined}, "100m先");
            check(digits.size() == 1 && digits[0].text == "100m先", "spacing invented at Japanese/Latin boundary");
        } else if (mode == "anchored" || mode == "incomplete" || mode == "transaction") {
            std::vector<float> audio(240 * 16000);
            std::vector<crispasr_segment> segs{uneven_segment()};
            if (mode == "incomplete")
                segs[0].words.erase(segs[0].words.begin());
            if (mode == "transaction")
                failure_call = 2;
            const auto original = segs[0];
            coalesce_return = mode == "anchored";
            const bool ok =
                crispasr_align_slice_segments("qwen3-fa.gguf", audio, 0, (int)audio.size(), 500, 1, true, segs);
            if (mode == "anchored") {
                check(ok && calls.size() == 2, "complete native windows not aligned");
                check(tokenise_words(calls[0].text).size() == 10 && tokenise_words(calls[1].text).size() == 200,
                      "transcript assigned by time proportion");
                check(calls[0].offset == 580 && calls[1].offset == 20480, "window ignored measured native starts");
                check(calls[0].samples <= 60 * 16000 && calls[1].samples <= 60 * 16000, "unbounded model window");
                check(segs[0].text == original.text && segs[0].speaker == original.speaker, "segment metadata changed");
                check(segs[0].words.size() == 208, "coalesced unit counts rejected or text units dropped");
            } else {
                check(!ok && same_segment(segs[0], original), "failure partly installed alignment");
                check(calls.size() == (mode == "transaction" ? 2 : 0), "invalid anchors reached model");
                if (mode == "incomplete") {
                    auto corrupt = uneven_segment();
                    corrupt.text += "\xEF\xBF\xBD";
                    segs = {corrupt};
                    check(!crispasr_align_slice_segments("qwen3-fa.gguf", audio, 0, (int)audio.size(), 500, 1, true,
                                                         segs),
                          "replacement glyph accepted as full coverage");
                    check(calls.empty() && same_segment(segs[0], corrupt), "corrupt transcript started model work");
                }
            }
        } else if (mode == "segment-boundary") {
            std::vector<float> audio(16000);
            std::vector<crispasr_segment> segs(2);
            segs[0].text = "前";
            segs[0].t1 = 50;
            segs[1].text = "後";
            segs[1].t0 = 50;
            segs[1].t1 = 100;
            const auto original = segs;
            cross_segment = true;
            check(!crispasr_align_slice_segments("qwen3-fa.gguf", audio, 0, (int)audio.size(), 0, 1, true, segs),
                  "coalesced cross-segment span accepted");
            check(same_segment(segs[0], original[0]) && same_segment(segs[1], original[1]),
                  "cross-span changed output");
        } else if (mode == "grouping") {
            CrispasrAlignedWord joined{"你好", 0, 80};
            joined.input_units = 2;
            const std::vector<CrispasrAlignedWord> words{joined, {"world", 100, 180}};
            const auto v = crispasr_group_aligned_segments({"你好", "world"}, words);
            check(v.size() == 2 && v[0].word_end == 1 && v[1].word_begin == 1 && v[0].t1_cs == 80 && v[1].t0_cs == 100,
                  "coalesced source cues shifted");
            check(crispasr_group_aligned_segments({"你", "好 world"}, words).empty(), "source cue boundary invented");
            const std::vector<CrispasrAlignedWord> ordinary{{"one", 0, 80}, {"two", 100, 180}, {"extra", 200, 280}};
            const auto legacy = crispasr_group_aligned_segments({"one", "two"}, ordinary);
            check(legacy.size() == 2 && legacy[1].word_end == 3, "leftover words no longer extend final cue");
            const auto partial = crispasr_group_aligned_segments({"one two extra", "uncovered"}, ordinary);
            check(partial.size() == 1 && partial[0].word_end == 3, "uncovered tail contract changed");
        } else if (mode == "short-segments") {
            std::vector<float> audio(240 * 16000);
            std::vector<crispasr_segment> segs(2);
            segs[0].text = "前";
            segs[0].t0 = 200;
            segs[0].t1 = 400;
            segs[1].text = "後";
            segs[1].t0 = 20000;
            segs[1].t1 = 20400;
            check(crispasr_align_slice_segments("qwen3-fa.gguf", audio, 0, (int)audio.size(), 0, 1, true, segs),
                  "short native segments rejected");
            check(calls.size() == 2 && calls[0].offset == 200 && calls[0].samples == 2 * 16000 &&
                      calls[1].offset == 20000 && calls[1].samples == 4 * 16000,
                  "native segment bounds ignored");
        } else {
            check(false, "unknown case");
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
