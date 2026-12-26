// Independent decoded-output cases for PR #759. Include after the production
// stitching/result functions, or use test_cohere_overlap_regressions.py.
#include <memory>
#include <stdexcept>

namespace overlap_regression {

using batches_type = std::vector<std::vector<decoded_piece>>;
using result_ptr = std::unique_ptr<cohere_v2_result, decltype(&cohere_v2_result_free)>;

static void require(bool ok, const std::string& message) {
    if (!ok)
        throw std::runtime_error(message);
}

static model words_model(std::initializer_list<const char*> words) {
    model m;
    for (const char* word : words)
        m.vocab.push_back(std::string("▁") + word);
    return m;
}

static bool same_piece(const decoded_piece& a, const decoded_piece& b) {
    if (a.text != b.text || a.ids != b.ids || a.lp != b.lp || a.a != b.a || a.b != b.b || a.frames != b.frames ||
        a.align_error != b.align_error || a.words.size() != b.words.size() || a.deferred != b.deferred)
        return false;
    for (size_t i = 0; i < a.words.size(); ++i)
        if (a.words[i].word != b.words[i].word || a.words[i].t0 != b.words[i].t0 || a.words[i].t1 != b.words[i].t1)
            return false;
    return true;
}

static result_ptr check_result(const model& m, const batches_type& batches, const std::string& expected,
                               const std::string& lang = "en") {
    result_ptr r(assemble_result(m.hp, batches, lang, true, true), cohere_v2_result_free);
    require(r && std::string(r->text) == expected,
            "expected '" + expected + "'; actual '" + (r ? r->text : "<null>") + "'");
    std::vector<int32_t> ids(r->tokens, r->tokens + r->n_tokens);
    require(detok(m, ids) == expected, "retained token IDs do not decode to the returned text");
    double previous_end = -1;
    std::string timed_text;
    const std::string sep = no_space_language(lang, expected) ? "" : " ";
    for (int i = 0; i < r->n_words; ++i) {
        const auto& w = r->words[i];
        require(std::isfinite(w.t0) && std::isfinite(w.t1) && w.t0 >= 0 && w.t1 > w.t0, "invalid word interval");
        require(w.t0 + 1e-5 >= previous_end, "retained word timestamps run backwards or overlap");
        previous_end = w.t1;
        timed_text += (i ? sep : "") + std::string(w.text);
    }
    require(timed_text == expected, "timed words disagree with retained transcript");
    for (int i = 0; i < r->n_tokens; ++i)
        require(std::isfinite(r->token_logprobs[i]), "nonfinite retained token probability");
    return r;
}

static void recovered(bool previous, bool safe, bool corrected = false) {
    auto m = words_model({"before", "hello", "again", "later", "tail"});
    const int sr = m.hp.sample_rate;
    batches_type batches;
    if (previous) {
        // The last recovered piece is shorter than the four-second overlap.
        // The original implementation treats 33 s as shared silence even
        // though that time is outside this piece's [34,35) audio.
        decoded_piece a{3400,
                        "before hello again",
                        {0, 1, 2},
                        {-1, -2, -3},
                        {{"before", 30, 30.5}, {"hello", 31.5, 31.8}, {"again", 33.3, 33.8}},
                        "",
                        0,
                        34 * sr};
        decoded_piece b{100, "later", {3}, {-4}, {{"later", .5, .8}}, "", 34 * sr, 35 * sr};
        if (safe) {
            a = {3000, "before", {0}, {-1}, {{"before", 29, 29.5}}, "", 0, 30 * sr};
            b = {500,
                 "hello again later",
                 {1, 2, 3},
                 {-2, -3, -4},
                 {{"hello", 1.5, 1.8}, {"again", 3.3, 3.8}, {"later", 4.5, 4.8}},
                 "",
                 30 * sr,
                 35 * sr};
        }
        decoded_piece c{3500,
                        "hello again later tail",
                        {1, 2, 3, 4},
                        {-5, -6, -7, -8},
                        {{"hello", .5, .8}, {"again", 2.3, 2.8}, {"later", 3.5, 3.8}, {"tail", 5, 5.5}},
                        "",
                        31 * sr,
                        66 * sr};
        batches = {{a, b}, {c}};
    } else {
        // Conversely, the first recovered right piece ends before the
        // supposed 33 s shared midpoint. Speech in the next piece is repeated.
        decoded_piece a{3500,
                        "before hello again later",
                        {0, 1, 2, 3},
                        {-1, -2, -3, -4},
                        {{"before", 30, 30.5}, {"hello", 31.5, 31.8}, {"again", 32.3, 32.8}, {"later", 34.5, 34.8}},
                        "",
                        0,
                        35 * sr};
        decoded_piece b{100, "hello", {1}, {-5}, {{"hello", .5, .8}}, "", 31 * sr, 32 * sr};
        decoded_piece c{3400,
                        "again later tail",
                        {2, 3, 4},
                        {-6, -7, -8},
                        {{"again", .3, .8}, {"later", 2.5, 2.8}, {"tail", 4, 4.5}},
                        "",
                        32 * sr,
                        66 * sr};
        batches = {{a}, {b, c}};
    }
    if (!safe) {
        // A rejected schedule must preserve deferred timing corrections too.
        for (auto& batch : batches)
            for (auto& piece : batch)
                for (const auto& word : piece.words)
                    piece.deferred.emplace_back((int)std::lround(word.t0 * 100) + 5,
                                                (int)std::lround(word.t1 * 100) - 5);
    } else if (corrected) {
        // Keep distinct corrections on both retained and discarded words.
        // Stitch decisions still use the original anchors from each decode.
        batches[0][0].deferred = {{2910, 2940}};
        batches[0][1].deferred = {{160, 170}, {340, 350}, {460, 470}};
        batches[1][0].deferred = {{60, 70}, {240, 260}, {360, 370}, {510, 540}};
    }
    const auto original = batches;
    const bool joined = stitch_overlaps(m, batches, false);
    if (safe)
        require(joined, "safe recovered pieces outside overlap must still stitch");
    // Conservative disjoint retry is valid. A future generalized join must
    // instead preserve the exact words and their monotone absolute times.
    if (!joined) {
        for (size_t i = 0; i < batches.size(); ++i)
            for (size_t j = 0; j < batches[i].size(); ++j)
                require(same_piece(batches[i][j], original[i][j]), "rejected recovery changed decoded state");
        return;
    }
    auto r = check_result(m, batches, "before hello again later tail");
    if (corrected) {
        require(same_piece(batches[0][0], original[0][0]), "disjoint recovered prefix changed");
        require(batches[0][1].deferred == std::vector<std::pair<int, int>>{{160, 170}},
                "discarded left-word corrections survived the splice");
        require(batches[1][0].deferred == std::vector<std::pair<int, int>>{{240, 260}, {360, 370}, {510, 540}},
                "right-word corrections no longer follow the retained words");
        require(r->n_tokens == 5 && r->n_words == 5, "corrected recovery changed output lengths");
        const float expected_lp[] = {-1, -2, -6, -7, -8};
        const float expected_start[] = {29.1f, 31.6f, 33.4f, 34.6f, 36.1f};
        const float expected_end[] = {29.4f, 31.7f, 33.6f, 34.7f, 36.4f};
        for (int i = 0; i < 5; ++i) {
            require(r->tokens[i] == i && r->token_logprobs[i] == expected_lp[i],
                    "timing corrections changed token or probability provenance");
            require(r->words[i].t0 == expected_start[i] && r->words[i].t1 == expected_end[i],
                    "recovered word received the wrong timing correction or absolute offset");
        }
    }
}

static void three_chunks() {
    auto m = words_model({"alpha", "beta", "gamma", "delta", "epsilon", "omega"});
    const int sr = m.hp.sample_rate;
    decoded_piece a{1000,
                    "alpha beta gamma",
                    {0, 1, 2},
                    {-.1f, -.2f, -.3f},
                    {{"alpha", 1, 1.4}, {"beta", 8.3, 8.6}, {"gamma", 9, 9.3}},
                    "",
                    0,
                    10 * sr};
    decoded_piece b{1000,
                    "beta gamma delta epsilon",
                    {1, 2, 3, 4},
                    {-1.2f, -1.3f, -1.4f, -1.5f},
                    {{"beta", .3, .6}, {"gamma", 1, 1.3}, {"delta", 8.3, 8.6}, {"epsilon", 9, 9.3}},
                    "",
                    8 * sr,
                    18 * sr};
    decoded_piece c{1000,
                    "delta epsilon omega",
                    {3, 4, 5},
                    {-2.4f, -2.5f, -2.6f},
                    {{"delta", .3, .6}, {"epsilon", 1, 1.3}, {"omega", 9, 9.4}},
                    "",
                    16 * sr,
                    26 * sr};
    batches_type batches{{a}, {b, c}};
    require(stitch_overlaps(m, batches, false), "three-chunk join rejected");
    auto r = check_result(m, batches, "alpha beta gamma delta epsilon omega");
    require(r->n_tokens == 6 && r->n_words == 6, "wrong three-chunk output lengths");
    const float expected_lp[] = {-.1f, -.2f, -1.3f, -1.4f, -2.5f, -2.6f};
    const float expected_start[] = {1, 8.3f, 9, 16.3f, 17, 25};
    for (int i = 0; i < 6; ++i) {
        require(r->tokens[i] == i && r->token_logprobs[i] == expected_lp[i], "token or probability provenance changed");
        require(std::abs(r->words[i].t0 - expected_start[i]) < 1e-5, "absolute timestamp shifted");
    }
}

static void equal_bounds(bool same_start, bool same_end) {
    auto m = words_model({"before", "hello", "again", "later", "tail"});
    const int sr = m.hp.sample_rate;
    decoded_piece a{3500,
                    "before hello again later",
                    {0, 1, 2, 3},
                    {-1, -2, -3, -4},
                    {{"before", 29, 30}, {"hello", 31.5, 31.8}, {"again", 33.3, 33.8}, {"later", 34.5, 34.8}},
                    "",
                    0,
                    35 * sr};
    decoded_piece b{3500,
                    "hello again later tail",
                    {1, 2, 3, 4},
                    {-5, -6, -7, -8},
                    {{"hello", .5, .8}, {"again", 2.3, 2.8}, {"later", 3.5, 3.8}, {"tail", 5, 5.5}},
                    "",
                    31 * sr,
                    66 * sr};
    batches_type batches(2);
    if (same_start) {
        decoded_piece early{3100, "before", {0}, {-1}, {{"before", 29, 30}}, "", 0, 31 * sr};
        a = {400,
             "hello again later",
             {1, 2, 3},
             {-2, -3, -4},
             {{"hello", .5, .8}, {"again", 2.3, 2.8}, {"later", 3.5, 3.8}},
             "",
             31 * sr,
             35 * sr};
        batches[0].push_back(early);
    }
    batches[0].push_back(a);
    if (same_end) {
        b.b = 35 * sr;
        b.frames = 400;
        b.text = "hello again later";
        b.ids.pop_back();
        b.lp.pop_back();
        b.words.pop_back();
    }
    batches[1].push_back(b);
    if (same_end)
        batches[1].push_back({3100, "tail", {4}, {-8}, {{"tail", 1, 1.5}}, "", 35 * sr, 66 * sr});
    require(stitch_overlaps(m, batches, false), "safe equal-boundary recovered pieces were rejected");
    auto r = check_result(m, batches, "before hello again later tail");
    require(r->n_words == 5 && r->words[4].t0 == 36.0f, "equal-boundary join shifted the tail");
}

static void punctuation() {
    auto m = words_model({"We", "came", "to", "conduct", "To", "interviews", "with", "people"});
    m.vocab.push_back(".");
    const int sr = m.hp.sample_rate;
    decoded_piece a{3500,
                    "We came to conduct.",
                    {0, 1, 2, 3, 8},
                    {-1, -2, -3, -4, -5},
                    {{"We", 25, 25.3}, {"came", 30, 30.5}, {"to", 31.7, 31.9}, {"conduct.", 33.3, 33.8}},
                    "",
                    0,
                    35 * sr};
    decoded_piece b{
        3500,
        "To conduct interviews with people.",
        {4, 3, 5, 6, 7, 8},
        {-6, -7, -8, -9, -10, -11},
        {{"To", .7, .9}, {"conduct", 2.3, 2.8}, {"interviews", 4.5, 4.9}, {"with", 5, 5.2}, {"people.", 5.5, 6}},
        "",
        31 * sr,
        66 * sr};
    batches_type batches{{a, b}};
    require(stitch_overlaps(m, batches, false), "punctuation/casing join rejected");
    auto r = check_result(m, batches, "We came to conduct interviews with people.");
    const std::vector<int32_t> expected_ids{0, 1, 2, 3, 5, 6, 7, 8};
    const std::vector<float> expected_lp{-1, -2, -3, -7, -8, -9, -10, -11};
    require(std::vector<int32_t>(r->tokens, r->tokens + r->n_tokens) == expected_ids,
            "punctuation token selection changed");
    require(std::vector<float>(r->token_logprobs, r->token_logprobs + r->n_tokens) == expected_lp,
            "punctuation token probabilities changed");
}

static void cjk_bytes() {
    model m;
    m.vocab = {"前", "<0xE5>", "<0xAF>", "<0xBF>", "司", "後"};
    const int sr = m.hp.sample_rate;
    decoded_piece a{3500,
                    "前寿司",
                    {0, 1, 2, 3, 4},
                    {-1, -2, -3, -4, -5},
                    {{"前", 29, 29.5}, {"寿", 31.5, 31.8}, {"司", 32.5, 32.8}},
                    "",
                    0,
                    35 * sr};
    decoded_piece b{
        3500, "寿司後", {1, 2, 3, 4, 5}, {-6, -7, -8, -9, -10}, {{"寿", .5, .8}, {"司", 1.5, 1.8}, {"後", 5, 5.5}},
        "",   31 * sr,  66 * sr};
    batches_type batches{{a}, {b}};
    require(stitch_overlaps(m, batches, false), "CJK byte-fallback join rejected");
    auto r = check_result(m, batches, "前寿司後", "ja");
    require(r->n_tokens == 6 && r->n_words == 4, "byte fallback was split or duplicated");
    const float expected_lp[] = {-1, -2, -3, -4, -9, -10};
    for (int i = 0; i < 6; ++i)
        require(r->tokens[i] == i && r->token_logprobs[i] == expected_lp[i], "byte-fallback token provenance changed");
}

static void reject_unchanged(const std::string& which) {
    auto m = words_model({"alpha", "beta"});
    const int sr = m.hp.sample_rate;
    decoded_piece a{3500, "alpha", {0}, {-1}, {{"alpha", 32.8, 33.2}}, "", 0, 35 * sr};
    decoded_piece b{3500, "beta", {1}, {-2}, {{"beta", 1.8, 2.2}}, "", 31 * sr, 66 * sr};
    if (which == "missing_alignment") {
        a.words.clear();
        a.align_error = "controlled missing alignment";
    } else if (which == "cross_word_token") {
        m.vocab = {"▁before▁alpha▁beta", "▁alpha▁beta▁tail"};
        a.text = "before alpha beta";
        a.words = {{"before", 30, 30.5}, {"alpha", 31.5, 31.8}, {"beta", 32.8, 33.2}};
        b.text = "alpha beta tail";
        b.words = {{"alpha", .5, .8}, {"beta", 1.8, 2.2}, {"tail", 4.5, 5}};
    }
    const auto old_a = a, old_b = b;
    require(!stitch_overlap(m, a, b, false), "unsafe join was accepted");
    require(same_piece(a, old_a) && same_piece(b, old_b), "rejected pair mutated caller data");
}

static void timing_clip() {
    auto m = words_model({"lead", "alpha", "beta", "tail"});
    const int sr = m.hp.sample_rate;
    decoded_piece a{3500,
                    "lead alpha beta",
                    {0, 1, 2},
                    {-1, -2, -3},
                    {{"lead", 32.7, 33.02}, {"alpha", 33.04, 33.4}, {"beta", 33.5, 33.8}},
                    "",
                    0,
                    35 * sr};
    decoded_piece b{
        3500, "alpha beta tail", {1, 2, 3}, {-4, -5, -6}, {{"alpha", 2, 2.4}, {"beta", 2.5, 2.8}, {"tail", 4, 4.5}},
        "",   31 * sr,           66 * sr};
    batches_type batches{{a, b}};
    require(stitch_overlaps(m, batches, false), "small timestamp disagreement rejected");
    auto r = check_result(m, batches, "lead alpha beta tail");
    require(r->words[0].t1 == 33.0f && r->words[1].t0 == 33.0f,
            "small overlap was not clipped to the retained right word");
}

static void jitter(bool inside) {
    auto m = words_model({"lead", "alpha", "beta", "tail"});
    const int sr = m.hp.sample_rate;
    const double d = inside ? .34 : .36;
    decoded_piece a{3500,
                    "lead alpha beta",
                    {0, 1, 2},
                    {-1, -2, -3},
                    {{"lead", 30, 30.5}, {"alpha", 32.8, 33.2}, {"beta", 33.3, 33.6}},
                    "",
                    0,
                    35 * sr};
    decoded_piece b{3500,
                    "alpha beta tail",
                    {1, 2, 3},
                    {-4, -5, -6},
                    {{"alpha", 1.8 + d, 2.2 + d}, {"beta", 2.3 + d, 2.6 + d}, {"tail", 4, 4.5}},
                    "",
                    31 * sr,
                    66 * sr};
    batches_type batches{{a, b}};
    require(stitch_overlaps(m, batches, false) == inside, "350 ms matching tolerance violated");
    if (inside)
        check_result(m, batches, "lead alpha beta tail");
    else
        require(same_piece(batches[0][0], a) && same_piece(batches[0][1], b), "failed match mutated input");
}

static void silence(bool empty_middle) {
    auto m = words_model({"alpha", "beta"});
    const int sr = m.hp.sample_rate;
    decoded_piece a{3500, "alpha", {0}, {-1}, {{"alpha", 31.7, 32}}, "", 0, 35 * sr};
    decoded_piece b{3500, "beta", {1}, {-2}, {{"beta", 3.1, 3.4}}, "", 31 * sr, 66 * sr};
    batches_type batches{{a, b}};
    if (empty_middle) {
        a.words = {{"alpha", 29, 30}};
        decoded_piece gap{3500, "", {}, {}, {}, "", 31 * sr, 66 * sr};
        b.a = 62 * sr;
        b.b = 97 * sr;
        batches = {{a}, {gap}, {b}};
    }
    require(stitch_overlaps(m, batches, false), "shared silence rejected");
    auto r = check_result(m, batches, "alpha beta");
    require(r->n_tokens == 2 && r->token_logprobs[0] == -1 && r->token_logprobs[1] == -2,
            "shared silence lost tokens or probabilities");
    require(std::abs(r->words[1].t0 - (empty_middle ? 65.1f : 34.1f)) < 1e-5,
            "empty/silent chunk shifted the next absolute timestamp");
}

} // namespace overlap_regression

static void check_overlap_regression_case(const std::string& name) {
    using namespace overlap_regression;
    if (name == "recovered_previous")
        recovered(true, false);
    else if (name == "recovered_next")
        recovered(false, false);
    else if (name == "safe_recovered")
        recovered(true, true);
    else if (name == "safe_recovered_deferred")
        recovered(true, true, true);
    else if (name == "equal_start")
        equal_bounds(true, false);
    else if (name == "equal_end")
        equal_bounds(false, true);
    else if (name == "equal_interval")
        equal_bounds(true, true);
    else if (name == "three_chunks")
        three_chunks();
    else if (name == "punctuation")
        punctuation();
    else if (name == "cjk_bytes")
        cjk_bytes();
    else if (name == "unmatched" || name == "missing_alignment" || name == "cross_word_token")
        reject_unchanged(name);
    else if (name == "timing_clip")
        timing_clip();
    else if (name == "jitter_inside")
        jitter(true);
    else if (name == "jitter_outside")
        jitter(false);
    else if (name == "shared_silence")
        silence(false);
    else if (name == "empty_middle")
        silence(true);
    else
        throw std::runtime_error("unknown overlap fixture: " + name);
}

static void check_overlap_regressions() {
    for (const char* name :
         {"recovered_previous", "recovered_next", "safe_recovered", "safe_recovered_deferred", "equal_start",
          "equal_end", "equal_interval", "three_chunks", "punctuation", "cjk_bytes", "unmatched", "missing_alignment",
          "cross_word_token", "timing_clip", "jitter_inside", "jitter_outside", "shared_silence", "empty_middle"})
        check_overlap_regression_case(name);
}
