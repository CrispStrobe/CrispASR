// Pure output/alignment regressions derived from issue #668. No model needed.
#include "crispasr_output.h"
#include "core/transcript_anchors.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string joined(const std::vector<crispasr_disp_segment>& cues) {
    std::string text;
    for (const auto& cue : cues)
        text += cue.text;
    return text;
}

size_t characters(const std::string& text) {
    size_t result = 0;
    for (size_t i = 0; i < text.size();) {
        const size_t n = core_transcript::utf8_sequence_length(text, i);
        REQUIRE(n > 0);
        i += n;
        ++result;
    }
    return result;
}

std::string slurp(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    std::ostringstream result;
    result << input.rdbuf();
    return result.str();
}

} // namespace

TEST_CASE("#668 an incidental timed ellipsis cannot drop kanji or split digits", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "寿司を100個。緑茶を11m先で...配膳します。最後です。";
    seg.t1 = 700;
    const std::vector<std::string> labels = {"司", "を", "1",  "00",  "個", "茶",     "を",   "1",   "1",
                                             "m",  "先", "で", "...", "配", "します", "最後", "です"};
    int64_t t = 20;
    for (const auto& label : labels) {
        seg.words.push_back({label, t, t + 20});
        t += 20;
    }
    const auto cues = crispasr_make_disp_segments({seg}, 0, true);
    REQUIRE(cues.size() == 4);
    CHECK(joined(cues) == seg.text);
    CHECK(cues[0].text == "寿司を100個。");
    CHECK(cues[1].text == "緑茶を11m先で...");
    CHECK(cues[2].text == "配膳します。");
}

TEST_CASE("#668 punctuation-free labels retain local timing and silence gaps", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "寿司を食べる。緑茶を飲む。終わり。";
    seg.t0 = 0;
    seg.t1 = 70000;
    seg.words = {{"寿司を食べる", 100, 250}, {"緑茶を飲む", 28618, 28762}, {"終わり", 56866, 57000}};
    const auto cues = crispasr_make_disp_segments({seg}, 0, true);
    REQUIRE(cues.size() == 3);
    CHECK(joined(cues) == seg.text);
    CHECK(cues[0].t0 == 100);
    CHECK(cues[0].t1 == 250);
    CHECK(cues[1].t0 == 28618);
    CHECK(cues[1].t1 == 28762);
    CHECK(cues[2].t0 == 56866);
    CHECK(cues[2].t1 == 57000);
}

TEST_CASE("#668 sparse punctuation is bounded inside a multi-sentence transcript", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "開始。";
    seg.words = {{"開始", 100, 180}};
    for (int i = 0; i < 100; ++i) {
        seg.text += "あ";
        seg.words.push_back({"あ", 1000 + i * 30, 1030 + i * 30});
    }
    seg.text += "終わり。";
    seg.words.push_back({"終わり", 4000, 4100});
    seg.t1 = 4200;
    const auto cues = crispasr_make_disp_segments({seg}, 0, true);
    REQUIRE(cues.size() > 3);
    CHECK(joined(cues) == seg.text);
    for (const auto& cue : cues) {
        CHECK(characters(cue.text) <= 42);
        CHECK(cue.t1 > cue.t0);
        CHECK(cue.t1 - cue.t0 <= 800);
    }
}

TEST_CASE("#668 explicit max-len retains UTF-8 characters and original text", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "日本語の文章を区切ります";
    seg.t1 = 1200;
    seg.words = {{seg.text, 100, 1100}};
    const auto cues = crispasr_make_disp_segments({seg}, 5, false);
    REQUIRE(cues.size() == 3);
    CHECK(joined(cues) == seg.text);
    for (const auto& cue : cues)
        CHECK(characters(cue.text) <= 5);
}

TEST_CASE("#668 explicit max-len also bounds long ASCII runs in Japanese", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "日本語ABCDEFGHIJKLMN";
    seg.t1 = 1800;
    seg.words = {{seg.text, 100, 1700}};
    const auto cues = crispasr_make_disp_segments({seg}, 5, false);
    CHECK(joined(cues) == seg.text);
    for (const auto& cue : cues)
        CHECK(characters(cue.text) <= 5);
}

TEST_CASE("#668 punctuation clusters and closing quotes remain together", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "「寿司！？」次は緑茶...最後。";
    seg.t1 = 1000;
    const auto cues = crispasr_make_disp_segments({seg}, 0, true);
    REQUIRE(cues.size() == 3);
    CHECK(cues[0].text == "「寿司！？」");
    CHECK(cues[1].text == "次は緑茶...");
    CHECK(cues[2].text == "最後。");
    CHECK(joined(cues) == seg.text);
}

TEST_CASE("#668 text-only CJK fallback applies to each long sentence", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "短い文。";
    for (int i = 0; i < 100; ++i)
        seg.text += "文";
    seg.text += "。最後。";
    seg.t1 = 6000;
    const auto cues = crispasr_make_disp_segments({seg}, 0, true);
    REQUIRE(cues.size() == 5);
    CHECK(joined(cues) == seg.text);
    for (const auto& cue : cues)
        CHECK(characters(cue.text) <= 43); // closing punctuation stays attached
}

TEST_CASE("#668 zero-duration alignment cannot create zero-duration CJK cues", "[unit][output][issue-668]") {
    crispasr_segment seg;
    seg.text = "寿司。緑茶。終わり。";
    seg.t1 = 1000;
    seg.words = {{"寿司", 100, 200}, {"緑茶", 200, 200}, {"終わり", 200, 300}};
    const auto cues = crispasr_make_disp_segments({seg}, 0, true);
    CHECK(joined(cues) == seg.text);
    for (const auto& cue : cues)
        CHECK(cue.t1 > cue.t0);
}

TEST_CASE("#668 projection consumes invalid timing words before repeated syllables", "[unit][output][issue-668]") {
    const std::vector<crispasr_word> words = {{"あ", 100, 100}, {"あ", 120, 140}, {"い", 160, 180}};
    const auto mapped = core_transcript::project("ああい", words, 0, 200);
    REQUIRE(mapped.units.size() == 3);
    CHECK_FALSE(mapped.units[0].matched);
    CHECK(mapped.units[1].matched);
    CHECK(mapped.units[1].word_index == 1);
    CHECK(mapped.units[1].t0 == 120);
    CHECK(mapped.matched_words == 2);
    CHECK(mapped.matched_speech == 2);
    CHECK(mapped.total_speech == 3);
}

TEST_CASE("#668 projection normalizes labels without changing original script", "[unit][output][issue-668]") {
    const std::vector<crispasr_word> words = {{"寿司", 10, 30}, {"100", 30, 50}, {"a", 50, 60}};
    const auto mapped = core_transcript::project("寿司１００。Ａ!", words, 0, 100);
    CHECK(mapped.text == "寿司１００。Ａ!");
    CHECK(mapped.matched_speech == 6);
    CHECK(mapped.total_speech == 6);
    CHECK(mapped.unmapped_words == 0);
}

TEST_CASE("#668 malformed decoder bytes are replaced consistently in subtitles and JSON", "[unit][output][issue-668]") {
    const std::string malformed = std::string("寿司") + "\xE5\xE5\xBF\xC0\xAF\xED\xA0\x80\xF0\x9F";
    const std::string expected = crispasr_json_escape(malformed);
    crispasr_segment seg;
    seg.text = malformed;
    seg.t1 = 100;
    const auto cues = crispasr_make_disp_segments({seg}, 0, false);
    REQUIRE(cues.size() == 1);
    CHECK(cues[0].text == expected);
    CHECK(crispasr_segments_to_srt({seg}).find(expected) != std::string::npos);
    CHECK(crispasr_segments_to_vtt({seg}).find(expected) != std::string::npos);

    // The public file writers must also protect callers supplying display
    // segments directly, without passing through the display builder.
    const std::vector<crispasr_disp_segment> raw = {{0, 100, malformed, ""}};
    const std::string srt = "test-issue-668-utf8.srt";
    const std::string vtt = "test-issue-668-utf8.vtt";
    REQUIRE(crispasr_write_srt(srt, raw));
    REQUIRE(crispasr_write_vtt(vtt, raw));
    const std::string srt_text = slurp(srt), vtt_text = slurp(vtt);
    std::remove(srt.c_str());
    std::remove(vtt.c_str());
    CHECK(srt_text.find(expected) != std::string::npos);
    CHECK(vtt_text.find(expected) != std::string::npos);
    CHECK(characters(srt_text) > 0);
    CHECK(characters(vtt_text) > 0);
}

TEST_CASE("#667 duration-capped Japanese cues snap earlier to avoid mid-word splits",
          "[unit][output][issue-668][issue-667]") {
    // 1. Clause break before the 8 s cap: prefer splitting after "、" rather than mid-word.
    {
        crispasr_segment seg;
        seg.text = "今日も雨の街を歩き続けて、選べないまま夜が更けていく";
        seg.t0 = 0;
        seg.t1 = 1000;
        // Character-level timestamps spanning 0..950 cs (hits 800 cs inside "選べないまま").
        int64_t t = 0;
        for (size_t pos = 0; pos < seg.text.size();) {
            const size_t n = core_transcript::utf8_sequence_length(seg.text, pos);
            const std::string ch = seg.text.substr(pos, n);
            if (ch != "、")
                seg.words.push_back({ch, t, t + 38});
            t += 38;
            pos += n;
        }
        const auto cues = crispasr_make_disp_segments({seg}, 0, true);
        REQUIRE(cues.size() == 2);
        CHECK(joined(cues) == seg.text);
        CHECK(cues[0].text == "今日も雨の街を歩き続けて、");
        CHECK(cues[1].text == "選べないまま夜が更けていく");
        for (const auto& cue : cues)
            CHECK(cue.t1 - cue.t0 <= 800);
    }

    // 2. Inter-word pause (>= 150 ms) before the 8 s cap: snap to the pause rather than splitting "忘れてく".
    {
        crispasr_segment seg;
        seg.text = "あの日の約束をずっと胸に抱えて忘れてく";
        seg.t0 = 0;
        seg.t1 = 1000;
        const std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> timed = {
            {"あの", {0, 90}},    {"日の", {95, 190}},    {"約束を", {195, 330}},   {"ずっと", {335, 450}},
            {"胸に", {455, 560}}, {"抱えて", {565, 670}}, {"忘れてく", {705, 860}},
        };
        for (const auto& item : timed)
            seg.words.push_back({item.first, item.second.first, item.second.second});
        const auto cues = crispasr_make_disp_segments({seg}, 0, true);
        REQUIRE(cues.size() == 2);
        CHECK(joined(cues) == seg.text);
        CHECK(cues[0].text == "あの日の約束をずっと胸に抱えて");
        CHECK(cues[1].text == "忘れてく");
        for (const auto& cue : cues)
            CHECK(cue.t1 - cue.t0 <= 800);
    }

    // 3. No punctuation or pause: still avoid splitting kanji stem + hiragana okurigana ("選 / べないまま").
    {
        crispasr_segment seg;
        seg.text = "あいうえおかきくけこさしすせそ選べないまま";
        seg.t0 = 0;
        seg.t1 = 1000;
        // 20 chars × 50 cs = 1000 cs; char 16 ("べ") crosses 800 cs right after kanji "選".
        int64_t t = 0;
        for (size_t pos = 0; pos < seg.text.size();) {
            const size_t n = core_transcript::utf8_sequence_length(seg.text, pos);
            seg.words.push_back({seg.text.substr(pos, n), t, t + 50});
            t += 50;
            pos += n;
        }
        const auto cues = crispasr_make_disp_segments({seg}, 0, true);
        REQUIRE(cues.size() == 2);
        CHECK(joined(cues) == seg.text);
        CHECK(cues[0].text == "あいうえおかきくけこさしすせそ");
        CHECK(cues[1].text == "選べないまま");
        for (const auto& cue : cues)
            CHECK(cue.t1 - cue.t0 <= 800);
    }
}

namespace {

// #771: one segment (Cohere v2 returns a whole recording as one) with English, French and Japanese, word times
// without pauses. Words are the whitespace-separated pieces; CJK text is one word per character.
crispasr_segment mixed_segment() {
    crispasr_segment seg;
    seg.text = "On previous servers, when I would go to the mechanics, I would never pay. "
               "Je suis allé au marché ce matin pour acheter des fruits et des légumes frais. "
               "今日は朝から雨が降っていたので駅まで歩いて行くのはとても大変でしたが友達と会えて嬉しかったです。";
    int64_t t = 0;
    size_t i = 0;
    while (i < seg.text.size()) {
        const unsigned char c = (unsigned char)seg.text[i];
        if (c == ' ') {
            ++i;
            continue;
        }
        size_t j = i;
        if (c < 0x80) { // an ASCII / Latin word up to the next space
            while (j < seg.text.size() && seg.text[j] != ' ')
                ++j;
        } else if ((c & 0xF0) == 0xE0) { // one CJK character (3 bytes)
            j = i + 3;
        } else { // Latin-1 letters inside French words: extend to the next space
            while (j < seg.text.size() && seg.text[j] != ' ')
                ++j;
        }
        seg.words.push_back({seg.text.substr(i, j - i), t, t + 12});
        t += 12;
        i = j;
    }
    seg.t1 = t;
    return seg;
}

bool has_cue(const std::vector<crispasr_disp_segment>& cues, const std::string& text) {
    for (const auto& cue : cues)
        if (cue.text == text)
            return true;
    return false;
}

size_t cues_with_cjk(const std::vector<crispasr_disp_segment>& cues) {
    size_t n = 0;
    for (const auto& cue : cues)
        n += core_transcript::has_unspaced_cjk(cue.text) ? 1 : 0;
    return n;
}

} // namespace

TEST_CASE("#771 non-CJK sentences of a mixed segment split at sentence ends only", "[unit][output][issue-771]") {
    const auto cues = crispasr_make_disp_segments({mixed_segment()}, 0, true);
    // the English and French sentences stay whole (they were cut near 42 characters)
    CHECK(has_cue(cues, "On previous servers, when I would go to the mechanics, I would never pay."));
    CHECK(has_cue(cues, "Je suis allé au marché ce matin pour acheter des fruits et des légumes frais."));
    // the Japanese sentence (55 characters, no clause marks) still gets the CJK 42-character target
    CHECK(cues_with_cjk(cues) == 2);
}

TEST_CASE("#771 --no-cjk-length-split keeps CJK rules without the 42-character target", "[unit][output][issue-771]") {
    const auto cues = crispasr_make_disp_segments({mixed_segment()}, 0, true, true, false);
    CHECK(has_cue(cues, "On previous servers, when I would go to the mechanics, I would never pay."));
    CHECK(cues_with_cjk(cues) == 1);
}

TEST_CASE("#771 --no-split-cjk turns the CJK rules off", "[unit][output][issue-771]") {
    const auto cues = crispasr_make_disp_segments({mixed_segment()}, 0, true, false, true);
    CHECK(has_cue(cues, "On previous servers, when I would go to the mechanics, I would never pay."));
    CHECK(cues_with_cjk(cues) == 1);
}

TEST_CASE("#771 CJK-only segments keep their rules", "[unit][output][issue-771]") {
    crispasr_segment seg;
    seg.text = "今日は朝から雨が降っていたので駅まで歩いて行くのはとても大変でしたが友達と会えて嬉しかったです。";
    seg.t1 = 600; // text-only timing: a zero-duration segment cannot be split into timed cues
    const auto cues = crispasr_make_disp_segments({seg}, 0, true);
    CHECK(cues.size() >= 2);
}

TEST_CASE("#771 --no-split-cjk preserves incomplete alignment text and digits", "[unit][output][issue-771]") {
    crispasr_segment seg;
    seg.text = "寿司を100個。";
    seg.t1 = 220;
    seg.speaker = "speaker_1";
    seg.words = {{"司", 100, 120}, {"を", 120, 140}, {"1", 140, 160}, {"00", 160, 180}, {"個", 180, 200}};

    const auto cues = crispasr_make_disp_segments({seg}, 0, true, false);
    REQUIRE(cues.size() == 1);
    CHECK(cues[0].text == seg.text);
    CHECK(cues[0].t0 == 0);
    CHECK(cues[0].t1 == 200);
    CHECK(cues[0].speaker == seg.speaker);
}

TEST_CASE("#771 --no-split-cjk retains local anchors across mixed sentences", "[unit][output][issue-771]") {
    crispasr_segment seg;
    seg.text = "Sushi is ready. 寿司を100個。 Tea is ready.";
    seg.t1 = 70000;
    seg.words = {{"Sushi is ready", 100, 250}, {"司を100個", 28618, 28762}, {"Tea is ready", 56866, 57000}};

    const auto cues = crispasr_make_disp_segments({seg}, 0, true, false);
    REQUIRE(cues.size() == 3);
    CHECK(cues[0].text == "Sushi is ready.");
    CHECK(cues[1].text == "寿司を100個。");
    CHECK(cues[2].text == "Tea is ready.");
    CHECK(cues[0].t0 == 100);
    CHECK(cues[0].t1 == 250);
    CHECK(cues[1].t1 == 28762);
    CHECK(cues[2].t0 == 56866);
    CHECK(cues[2].t1 == 57000);
}

TEST_CASE("#771 CJK opt-outs control automatic breaks independently", "[unit][output][issue-771]") {
    crispasr_segment seg;
    int64_t t = 100;
    for (int i = 0; i < 50; ++i) {
        if (i == 30)
            t += 150; // measured silence, independent of the character target
        seg.text += "文";
        seg.words.push_back({"文", t, t + 20});
        t += 20;
        if (i == 24)
            seg.text += "、";
    }
    seg.text += "。";
    seg.t1 = t + 100;

    const auto no_cjk = crispasr_make_disp_segments({seg}, 0, true, false);
    REQUIRE(no_cjk.size() == 1);
    CHECK(no_cjk[0].text == seg.text);
    CHECK(no_cjk[0].t0 == 100);
    CHECK(no_cjk[0].t1 == t);

    const auto no_length = crispasr_make_disp_segments({seg}, 0, true, true, false);
    REQUIRE(no_length.size() >= 2);
    CHECK(joined(no_length) == seg.text);
    for (const auto& cue : no_length)
        CHECK(cue.t1 - cue.t0 <= 800);
}

TEST_CASE("#771 --no-split-cjk retains explicit length limits and original text", "[unit][output][issue-771]") {
    crispasr_segment seg;
    seg.text = "寿司を100個注文します";
    seg.t1 = 350;
    seg.words = {{"司", 100, 120}, {"を", 120, 140}, {"100", 140, 170}, {"個", 170, 190}, {"注文します", 190, 300}};
    for (const bool split_on_punct : {false, true}) {
        const auto cues = crispasr_make_disp_segments({seg}, 5, split_on_punct, false);
        CHECK(joined(cues) == seg.text);
        for (const auto& cue : cues) {
            CHECK(characters(cue.text) <= 5);
            CHECK(cue.t1 > cue.t0);
        }
    }
}

TEST_CASE("#771 mixed Latin sentences ignore CJK duration and silence defaults", "[unit][output][issue-771]") {
    auto seg = mixed_segment();
    int64_t t = 1104, english_end = 0;
    for (auto& word : seg.words) {
        word.t0 = t;
        t += core_transcript::has_unspaced_cjk(word.text) ? 12 : 60;
        word.t1 = t;
        if (word.text == "pay.")
            english_end = t;
        if (word.text == "the")
            t += 150; // Latin pause must not activate CJK silence splitting.
    }
    seg.t1 = t;
    const std::string english = "On previous servers, when I would go to the mechanics, I would never pay.";
    const std::string french = "Je suis allé au marché ce matin pour acheter des fruits et des légumes frais.";

    const auto timed = crispasr_make_disp_segments({seg}, 0, true);
    REQUIRE(!timed.empty());
    CHECK(timed[0].text == english);
    CHECK(timed[0].t0 == 1104);
    CHECK(timed[0].t1 == english_end);
    CHECK(timed[0].t1 - timed[0].t0 > 800);
    CHECK(has_cue(timed, french));

    seg.words.clear();
    const auto text_only = crispasr_make_disp_segments({seg}, 0, true);
    CHECK(has_cue(text_only, english));
    CHECK(has_cue(text_only, french));
}
