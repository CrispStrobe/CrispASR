#include "nemotron_fa_original.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

class fake_heads final : public nemotron_fa::local_head_weights {
public:
    std::vector<float> ones = std::vector<float>(256, 1.0f);
    std::vector<float> zeros = std::vector<float>(256, 0.0f);
    mutable std::vector<float> start_context, end_context;
    mutable int start_calls = 0, end_calls = 0;
    bool reject = false;

    const float* get(const std::string& name, std::initializer_list<int>) const override {
        if (name == "start.normalizer.std" || name == "start.query_norm.weight" || name == "end.std")
            return ones.data();
        if (name == "start.normalizer.mean" || name == "start.query_norm.bias" || name == "start.activity_bias" ||
            name == "start.offset_bias" || name == "end.mean" || name == "end.bias")
            return zeros.data();
        return nullptr;
    }
    bool project(const std::string& name, const std::string&, const std::vector<float>& input, int rows, int in,
                 int out, int kernel, std::vector<float>& output) const override {
        if (reject || input.size() != size_t(rows) * in * kernel)
            return false;
        output.assign(size_t(rows) * out, 0.0f);
        if (name == "start.context_projection.weight" || name == "end.context.0.weight") {
            if (in != 1280 || kernel != 1 || rows % 4)
                return false;
            const bool start = name == "start.context_projection.weight";
            auto& context = start ? start_context : end_context;
            ++(start ? start_calls : end_calls);
            for (int r = 0; r < rows; ++r)
                context.push_back(input[size_t(r) * in]);
        }
        return true;
    }
    void reset() {
        start_context.clear();
        end_context.clear();
        start_calls = end_calls = 0;
    }
};

class reject_tokenizer final : public nemotron_fa::unit_tokenizer {
public:
    int piece_count() const override { return nemotron_fa::acoustic_vocab - 1; }
    int unknown_id() const override { return 0; }
    int spacing_id() const override { return 123; }
    bool encode(const std::string&, std::vector<int>&) const override { return false; }
};

class no_acoustic final : public nemotron_fa::acoustic_weights {
public:
    mutable bool called = false;
    const float* get(const std::string&, std::initializer_list<int>) const override {
        called = true;
        return nullptr;
    }
};

bool same_words(const nemotron_fa::original_alignment& a, const nemotron_fa::original_alignment& b) {
    if (a.words.size() != b.words.size())
        return false;
    for (size_t i = 0; i < a.words.size(); ++i) {
        const auto& x = a.words[i];
        const auto& y = b.words[i];
        if (x.text != y.text || x.start != y.start || x.end != y.end || x.ctc_start != y.ctc_start ||
            x.ctc_end != y.ctc_end || x.refined_start != y.refined_start || x.repaired != y.repaired)
            return false;
    }
    return true;
}

} // namespace

int main() {
    using namespace nemotron_fa;
    const std::vector<std::string> units{"One,", "two", u8"三", "Four!", "five"};
    const std::vector<float> audio(6 * 640, 0.0f);
    tokenized_units tokens;
    tokens.blank = acoustic_vocab - 1;
    tokens.ids = {1, 2, 3, 4, 5};
    tokens.cuts = {{0, 1, 0}, {1, 2, 1}, {2, 3, 2}, {3, 4, 3}, {4, 5, 4}};
    tokens.cleaned = {"One", "two", u8"三", "Four", "five"};
    acoustic_output acoustic;
    acoustic.ctc_frames = acoustic.hidden_frames = 6;
    acoustic.log_probs.assign(size_t(acoustic.ctc_frames) * acoustic_vocab, -10.0f);
    acoustic.hidden.resize(size_t(acoustic.hidden_frames) * acoustic_width);
    for (int t = 0; t < 6; ++t) {
        const int id = t < 5 ? tokens.ids[t] : tokens.blank;
        acoustic.log_probs[size_t(t) * acoustic_vocab + id] = 0;
        std::fill_n(acoustic.hidden.data() + size_t(t) * acoustic_width, acoustic_width, float(t + 1));
    }
    original_alignment out, one_batch;
    std::string error;
    const original_options coarse{false, false, false, 2};
    if (!original_align_encoded(nullptr, audio, units, tokens, acoustic, coarse, out, error) ||
        out.words.size() != units.size() || out.token_spans.size() != tokens.ids.size())
        return 1;
    for (size_t i = 0; i < out.words.size(); ++i) {
        const auto& word = out.words[i];
        if (word.text != units[i] || word.start != i * .04 || word.end != (i + 1) * .04 ||
            word.ctc_start != word.start || word.ctc_end != word.end || word.repaired)
            return 2;
    }
    fake_heads heads;
    original_options options{true, true, true, 2};
    if (!original_align_encoded(&heads, audio, units, tokens, acoustic, options, out, error) ||
        out.words.size() != units.size() || heads.start_calls != 3 || heads.end_calls != 3)
        return 3;
    // A word at a chunk boundary must still see its real following/previous
    // word, not a zeroed neighbor. END uses the token end as its own anchor.
    const std::vector<float> start_context{1, 1, 0, 2, 2, 2, 1, 3, 3, 3, 2, 4, 4, 4, 3, 5, 5, 5, 4, 0};
    const std::vector<float> end_context{2, 1, 0, 2, 3, 2, 1, 3, 4, 3, 2, 4, 5, 4, 3, 5, 6, 5, 4, 0};
    if (heads.start_context != start_context || heads.end_context != end_context)
        return 4;
    for (size_t i = 0; i < out.words.size(); ++i) {
        const auto& word = out.words[i];
        if (word.text != units[i] || !(word.start >= 0 && word.end > word.start && word.end <= .24) ||
            (i && out.words[i - 1].end > word.start))
            return 5;
    }
    options.head_batch_size = 64;
    heads.reset();
    if (!original_align_encoded(&heads, audio, units, tokens, acoustic, options, one_batch, error) ||
        !same_words(out, one_batch) || heads.start_calls != 1 || heads.end_calls != 1 ||
        heads.start_context != start_context || heads.end_context != end_context)
        return 6;
    heads.reset();
    options.start_head = false;
    if (!original_align_encoded(&heads, audio, units, tokens, acoustic, options, out, error) ||
        heads.start_calls != 0 || heads.end_calls != 1)
        return 7;
    for (size_t i = 0; i < out.words.size(); ++i)
        if (out.words[i].refined_start != out.words[i].ctc_start)
            return 8;
    heads.reset();
    options.start_head = true;
    options.end_head = false;
    options.repair = false;
    if (!original_align_encoded(&heads, audio, units, tokens, acoustic, options, out, error) ||
        heads.start_calls != 1 || heads.end_calls != 0)
        return 9;
    for (const auto& word : out.words)
        if (word.start != word.refined_start || word.end != word.ctc_end || word.repaired)
            return 10;

    // Unrepaired STARTs are emitted, but END still conditions on repaired
    // physical bounds (the pinned Original behavior).
    heads.reset();
    options.end_head = true;
    if (!original_align_encoded(&heads, audio, units, tokens, acoustic, options, out, error))
        return 11;
    for (const auto& word : out.words)
        if (word.start != word.refined_start)
            return 12;

    options.repair = true;
    heads.reject = true;
    if (original_align_encoded(&heads, audio, units, tokens, acoustic, options, out, error) || !out.words.empty() ||
        error.empty())
        return 13;
    if (original_align_encoded(nullptr, audio, units, tokens, acoustic, options, out, error) || !out.words.empty())
        return 14;
    auto bad = tokens;
    bad.ids[0] = bad.blank;
    if (original_align_encoded(nullptr, audio, units, bad, acoustic, coarse, out, error) || !out.words.empty())
        return 15;
    auto pcm = audio;
    pcm[0] = std::numeric_limits<float>::quiet_NaN();
    if (original_align_encoded(nullptr, pcm, units, tokens, acoustic, coarse, out, error))
        return 16;
    reject_tokenizer tokenizer;
    no_acoustic encoder;
    auto identity = [](const std::string& in, std::string& cleaned, std::string&) {
        cleaned = in;
        return true;
    };
    if (original_align(tokenizer, identity, encoder, nullptr, audio, units, coarse, out, error) || encoder.called ||
        !out.words.empty() || error.empty())
        return 17;
    return 0;
}
