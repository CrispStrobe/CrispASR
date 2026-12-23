// test-translate-history.cpp — `--translate-history N`: the window of earlier
// (source, translation) pairs (examples/cli/crispasr_translate_history.h),
// how the live-translation sink fills it (crispasr_live_translate_sink.h:
// committed sentences only, never drafts), and the PLaMo 3 Translate prompts
// it produces (crispasr_plamo_translate.h). Weight-free: the translators are
// lambdas.
//
// The expected prompt strings were rendered from the model repository's
// chat_template.jinja (pfnet/plamo-3-translate-0.8b, sha256 633ae24b…) by
// transformers' render_jinja_template — what apply_chat_template calls — with
// the history as alternating user/assistant messages, minus the leading
// <|plamo:bos|> the runtime adds.

#include "crispasr_live_translate_sink.h"
#include "crispasr_plamo_translate.h"
#include "crispasr_translate_history.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <string>
#include <vector>

using crispasr::translate_history;
using crispasr::translate_pair;

namespace {

using pairs_t = std::vector<translate_pair>;

std::string plamo_with(const std::string& text, const std::string& src, const std::string& tgt, const pairs_t& h,
                       crispasr_plamo::options o = crispasr_plamo::options()) {
    o.history.insert(o.history.end(), h.begin(), h.end());
    return crispasr_plamo::translate_prompt(text, src, tgt, o);
}

std::string read_all(FILE* f) {
    rewind(f);
    std::string all;
    char buf[512];
    while (fgets(buf, sizeof(buf), f))
        all += buf;
    return all;
}

} // namespace

// ---- the window ------------------------------------------------------------

TEST_CASE("translate history: N = 0 keeps nothing and the prompt is unchanged", "[unit][translate-history]") {
    translate_history h; // default: off
    REQUIRE_FALSE(h.enabled());
    h.commit("会議は来週です。", "The meeting is next week.");
    REQUIRE(h.pairs().empty());
    translate_history h0(0, 800);
    h0.commit("a", "b");
    REQUIRE(h0.pairs().empty());
    REQUIRE(plamo_with("x", "ja", "en", h0.pairs()) == crispasr_plamo::translate_prompt("x", "ja", "en"));
}

TEST_CASE("translate history: at most N pairs, the oldest leaves first", "[unit][translate-history]") {
    translate_history h(2, 0); // no character bound
    h.commit("s1", "t1");
    REQUIRE(h.pairs() == pairs_t{{"s1", "t1"}});
    h.commit("s2", "t2");
    h.commit("s3", "t3");
    REQUIRE(h.pairs() == pairs_t{{"s2", "t2"}, {"s3", "t3"}});
    h.commit("s4", "t4");
    REQUIRE(h.pairs() == pairs_t{{"s3", "t3"}, {"s4", "t4"}});
    REQUIRE(h.total_chars() == 8);
}

TEST_CASE("translate history: the character budget counts code points, both sides", "[unit][translate-history]") {
    REQUIRE(translate_history::chars("") == 0);
    REQUIRE(translate_history::chars("abc") == 3);
    REQUIRE(translate_history::chars("会議") == 2);  // 6 bytes
    REQUIRE(translate_history::chars("Grüße") == 5); // 7 bytes
    translate_history h(10, 12);
    h.commit("会議です。", "Meeting."); // 5 + 8 = 13 > 12: does not fit at all
    REQUIRE(h.pairs().empty());
    REQUIRE(h.total_chars() == 0);
    h.commit("はい。", "Yes."); // 3 + 4 = 7
    h.commit("犬。", "Dog.");   // 2 + 4 = 6 -> 13 > 12: the oldest goes
    REQUIRE(h.pairs() == pairs_t{{"犬。", "Dog."}});
    REQUIRE(h.total_chars() == 6);
    h.commit("猫。", "Cat."); // 6 + 6 = 12: fits exactly
    REQUIRE(h.pairs() == pairs_t{{"犬。", "Dog."}, {"猫。", "Cat."}});
    REQUIRE(h.total_chars() == 12);
}

TEST_CASE("translate history: a failed or blank translation is not kept", "[unit][translate-history]") {
    translate_history h(4, 0);
    h.commit("s1", "t1");
    const uint64_t g = h.generation();
    h.commit("s2", "");
    h.commit("s3", " \n");
    h.commit("", "t4");
    REQUIRE(h.pairs() == pairs_t{{"s1", "t1"}});
    REQUIRE(h.generation() == g); // nothing changed
}

TEST_CASE("translate history: another language pair or a reset empties it", "[unit][translate-history]") {
    translate_history h(4, 0);
    h.commit("ja", "en", "はい。", "Yes.");
    h.commit("ja", "en", "いいえ。", "No.");
    REQUIRE(h.pairs().size() == 2);
    uint64_t g = h.generation();
    h.set_languages("ja", "en"); // same pair: kept
    REQUIRE(h.pairs().size() == 2);
    REQUIRE(h.generation() == g);
    h.commit("en", "ja", "Yes.", "はい。"); // the other direction: a new window
    REQUIRE(h.pairs() == pairs_t{{"Yes.", "はい。"}});
    REQUIRE(h.generation() > g);
    g = h.generation();
    h.reset();
    REQUIRE(h.pairs().empty());
    REQUIRE(h.generation() > g);
}

TEST_CASE("translate history: segments see the previous segments' pairs", "[unit][translate-history]") {
    translate_history h(2, 0);
    std::vector<pairs_t> seen;
    const auto out = crispasr::translate_in_sequence({"a.", "  ", "b.", "c.", "d."}, h,
                                                     [&](const std::string& text, const pairs_t& hist) {
                                                         seen.push_back(hist);
                                                         return text == "c." ? std::string() : "T(" + text + ")";
                                                     });
    REQUIRE(out == std::vector<std::string>{"T(a.)", "", "T(b.)", "", "T(d.)"});
    REQUIRE(seen.size() == 4); // the blank segment is not translated
    REQUIRE(seen[0].empty());
    REQUIRE(seen[1] == pairs_t{{"a.", "T(a.)"}});
    REQUIRE(seen[2] == pairs_t{{"a.", "T(a.)"}, {"b.", "T(b.)"}});
    REQUIRE(seen[3] == pairs_t{{"a.", "T(a.)"}, {"b.", "T(b.)"}}); // c. failed: not history
    // With history off every segment is translated on its own.
    translate_history off;
    seen.clear();
    crispasr::translate_in_sequence({"a.", "b."}, off, [&](const std::string& t, const pairs_t& hist) {
        seen.push_back(hist);
        return t;
    });
    REQUIRE(seen == std::vector<pairs_t>{{}, {}});
}

// ---- exact PLaMo prompts from the window -----------------------------------

TEST_CASE("translate history: one pair, ja->en (HF template render)", "[unit][translate-history][plamo]") {
    // apply_chat_template([user 昨日、母に電話しました。, assistant I called my mother
    //   yesterday., user 元気そうでした。], source_lang="ja", target_lang="en")
    const std::string expected =
        "<|plamo:tag|>dataset<|plamo:msg|>translation"
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>昨日、母に電話しました。"
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>I called my mother "
        "yesterday."
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>元気そうでした。"
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>";
    translate_history h(2, 800);
    h.commit("ja", "en", "昨日、母に電話しました。", "I called my mother yesterday.");
    REQUIRE(plamo_with("元気そうでした。", "ja", "en", h.pairs()) == expected);
}

TEST_CASE("translate history: two pairs, en->ja (HF template render)", "[unit][translate-history][plamo]") {
    const std::string expected =
        "<|plamo:tag|>dataset<|plamo:msg|>translation"
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>The river overflowed last night."
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>昨夜、川が氾濫しました。"
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>Many houses near the water were damaged."
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>水辺の多くの家が被害を受けました。"
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>The bank was completely flooded."
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>";
    // N = 2 after three commits: the first pair has left the window.
    translate_history h(2, 800);
    h.commit("en", "ja", "It rained all week.", "一週間ずっと雨が降りました。");
    h.commit("en", "ja", "The river overflowed last night.", "昨夜、川が氾濫しました。");
    h.commit("en", "ja", "Many houses near the water were damaged.", "水辺の多くの家が被害を受けました。");
    REQUIRE(plamo_with("The bank was completely flooded.", "en", "ja", h.pairs()) == expected);
}

TEST_CASE("translate history: one pair, no source language (HF template render)", "[unit][translate-history][plamo]") {
    const std::string expected = "<|plamo:tag|>dataset<|plamo:msg|>translation"
                                 "<|plamo:tag|>input<|plamo:msg|>田中さんは新しいノートパソコンを買いました。"
                                 "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>Mr. Tanaka bought a "
                                 "new laptop."
                                 "<|plamo:tag|>input<|plamo:msg|>とても軽いです。"
                                 "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>";
    translate_history h(1, 800);
    h.commit("", "en", "田中さんは新しいノートパソコンを買いました。", "Mr. Tanaka bought a new laptop.");
    REQUIRE(plamo_with("とても軽いです。", "auto", "en", h.pairs()) == expected);
}

TEST_CASE("translate history: two pairs between context and glossary (HF template render)",
          "[unit][translate-history][plamo]") {
    const std::string expected =
        "<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>context<|plamo:msg|>ブログ記事"
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>田中さんは新しいノートパソコンを買いました。"
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>Mr. Tanaka bought a new laptop."
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>とても軽いです。"
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>It is very light."
        "<|plamo:tag|>glossary<|plamo:index|>ノートパソコン<|plamo:item|>notebook"
        "<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>毎日持ち歩いています。"
        "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>";
    crispasr_plamo::options o;
    o.context = "ブログ記事";
    o.glossary = {{"ノートパソコン", "notebook"}};
    translate_history h(3, 800);
    h.commit("ja", "en", "田中さんは新しいノートパソコンを買いました。", "Mr. Tanaka bought a new laptop.");
    h.commit("ja", "en", "とても軽いです。", "It is very light.");
    REQUIRE(plamo_with("毎日持ち歩いています。", "ja", "en", h.pairs(), o) == expected);
}

// ---- the live sink: committed sentences only -------------------------------

namespace {
struct recorded {
    std::string text;
    pairs_t history;
};

crispasr::lt_sink_config json_cfg(FILE* f) {
    crispasr::lt_sink_config cfg;
    cfg.output = crispasr::lt_output::json;
    cfg.src_lang = "de";
    cfg.tgt_lang = "en";
    cfg.sync = true;
    cfg.out = f;
    cfg.log = nullptr;
    return cfg;
}
} // namespace

TEST_CASE("translate history: live drafts never enter the window; commits do", "[unit][translate-history]") {
    FILE* f = tmpfile();
    REQUIRE(f != nullptr);
    std::vector<recorded> calls;
    pairs_t final_window;
    {
        crispasr::lt_sink sink(json_cfg(f), [](const std::string& s, const crispasr::lt_sink::progress_fn&) {
            return "PLAIN<" + s + ">"; // must not be used once history is on
        });
        sink.set_history(
            [&](const std::string& s, const pairs_t& h, const crispasr::lt_sink::progress_fn&) {
                calls.push_back({s, h});
                return "EN<" + s + ">";
            },
            2, 800);
        const auto now = crispasr::lt_sink::clock::now();
        // Draft of the open text (3+ agreed words) — display only.
        sink.on_partial(1, "Wir haben heute", 0.5, now);
        sink.on_partial(1, "Wir haben heute drei", 0.8, now);
        REQUIRE_FALSE(calls.empty());
        REQUIRE(sink.history_pairs().empty()); // drafts are not history
        // "…Tagesordnung." is finished and followed by text: translated ahead…
        sink.on_partial(1, "Wir haben heute drei Punkte auf der Tagesordnung. Erstens", 1.5, now);
        // …and committed on the next partial, reusing that translation (same window).
        const size_t n_before = calls.size();
        sink.on_partial(1, "Wir haben heute drei Punkte auf der Tagesordnung. Erstens das", 2.0, now);
        REQUIRE(calls.size() == n_before); // reused, not translated again
        REQUIRE(sink.history_pairs() == pairs_t{{"Wir haben heute drei Punkte auf der Tagesordnung.",
                                                 "EN<Wir haben heute drei Punkte auf der Tagesordnung.>"}});
        // The next sentence is translated with the first one as history,
        // drafts included.
        sink.on_partial(1, "Wir haben heute drei Punkte auf der Tagesordnung. Erstens das Budget. Zweitens", 2.5, now);
        REQUIRE(calls.back().text == "Erstens das Budget.");
        REQUIRE(calls.back().history.size() == 1);
        sink.on_final(1, "Wir haben heute drei Punkte auf der Tagesordnung. Erstens das Budget. Zweitens die Reise.",
                      3.0, now);
        final_window = sink.history_pairs();
    }
    // Every translation saw only committed sentences.
    for (const auto& c : calls)
        for (const auto& p : c.history)
            REQUIRE(p.second == "EN<" + p.first + ">");
    // Three commits, window of two: the first has left.
    REQUIRE(final_window == pairs_t{{"Erstens das Budget.", "EN<Erstens das Budget.>"},
                                    {"Zweitens die Reise.", "EN<Zweitens die Reise.>"}});
    const std::string all = read_all(f);
    fclose(f);
    REQUIRE(all.find("PLAIN<") == std::string::npos);
    // The translation event says how many pairs the translation saw.
    REQUIRE(all.find("\"translation\":\"EN<Wir haben heute drei Punkte auf der Tagesordnung.>\"") != std::string::npos);
    REQUIRE(all.find("\"history\":0}") != std::string::npos);
    REQUIRE(all.find("\"translation\":\"EN<Zweitens die Reise.>\",\"source_lang\":\"de\",\"target_lang\":\"en\"") !=
            std::string::npos);
    REQUIRE(all.find("\"history\":2}") != std::string::npos);
}

TEST_CASE("translate history: a draft made with another window is not reused for the commit",
          "[unit][translate-history]") {
    FILE* f = tmpfile();
    REQUIRE(f != nullptr);
    std::vector<recorded> calls;
    {
        crispasr::lt_sink sink(json_cfg(f), [](const std::string& s, const crispasr::lt_sink::progress_fn&) {
            return "PLAIN<" + s + ">";
        });
        int n = 0;
        sink.set_history(
            [&](const std::string& s, const pairs_t& h, const crispasr::lt_sink::progress_fn&) {
                calls.push_back({s, h});
                return "EN" + std::to_string(++n) + "<" + s + ">";
            },
            4, 0);
        const auto now = crispasr::lt_sink::clock::now();
        sink.on_partial(1, "Guten Morgen. Ich", 1.0, now); // "Guten Morgen." translated ahead (EN1)
        REQUIRE(calls.size() == 1);
        sink.reset_history(); // the window changed since that draft
        sink.on_partial(1, "Guten Morgen. Ich bin", 1.5, now);
        // Translated again at commit time, with the current window.
        REQUIRE(calls.size() == 2);
        REQUIRE(calls[1].text == "Guten Morgen.");
        REQUIRE(sink.history_pairs() == pairs_t{{"Guten Morgen.", "EN2<Guten Morgen.>"}});
    }
    const std::string all = read_all(f);
    fclose(f);
    REQUIRE(all.find("\"type\":\"translation\",\"utterance_id\":1,\"sentence_id\":0,\"text\":\"Guten Morgen.\","
                     "\"translation\":\"EN2<Guten Morgen.>\"") != std::string::npos);
}

TEST_CASE("translate history: N = 0 leaves the sink as it was", "[unit][translate-history]") {
    FILE* f = tmpfile();
    REQUIRE(f != nullptr);
    bool history_called = false;
    {
        crispasr::lt_sink sink(
            json_cfg(f), [](const std::string& s, const crispasr::lt_sink::progress_fn&) { return "EN<" + s + ">"; });
        sink.set_history(
            [&](const std::string&, const pairs_t&, const crispasr::lt_sink::progress_fn&) {
                history_called = true;
                return std::string("X");
            },
            0, 800);
        const auto now = crispasr::lt_sink::clock::now();
        sink.on_partial(1, "Guten Morgen. Ich", 1.0, now);
        sink.on_final(1, "Guten Morgen. Ich bin da.", 2.0, now);
        REQUIRE(sink.history_pairs().empty());
    }
    const std::string all = read_all(f);
    fclose(f);
    REQUIRE_FALSE(history_called);
    REQUIRE(all.find("\"history\"") == std::string::npos); // event format unchanged
    REQUIRE(all.find("\"translation\":\"EN<Ich bin da.>\"") != std::string::npos);
}
