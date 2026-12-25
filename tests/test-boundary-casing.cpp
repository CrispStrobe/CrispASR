// test-boundary-casing.cpp — src/core/boundary_casing.h, the text half of the
// Cohere Transcribe 2 chunk-boundary casing repair (#746).
//
// Long audio is decoded in independent <= 35 s chunks with the same prompt, so
// the first word of a chunk is written as a sentence start even when the cut
// fell into a pause in the middle of a sentence ("in einem Netzwerk, Das hieß").
// The runtime re-decodes a short window across such a cut and takes the
// casing of the same word from there. Everything here is weight-free: which
// boundaries qualify, which word in the overlap is "the same word", and that
// the repair changes letter case and nothing else.

#include <catch2/catch_test_macros.hpp>

#include "core/boundary_casing.h"

#include <string>
#include <vector>

using namespace core_boundary_casing;

namespace {

// Decoded UTF-8 codepoints, for the "only case changed" invariant.
std::vector<uint32_t> cps(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp = c;
        size_t len = 1;
        if (c >= 0xF0) {
            len = 4;
            cp = c & 0x07;
        } else if (c >= 0xE0) {
            len = 3;
            cp = c & 0x0F;
        } else if (c >= 0xC0) {
            len = 2;
            cp = c & 0x1F;
        }
        for (size_t k = 1; k < len && i + k < s.size(); k++)
            cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        out.push_back(cp);
        i += len;
    }
    return out;
}

// The repair may only swap a letter for its other-case partner, position by position.
bool only_case_differs(const std::string& a, const std::string& b) {
    const auto x = cps(a), y = cps(b);
    if (x.size() != y.size())
        return false;
    for (size_t i = 0; i < x.size(); i++)
        if (x[i] != y[i] && to_lower(x[i]) != to_lower(y[i]))
            return false;
    return true;
}

std::string boundary(const std::string& next, const std::string& prev, const std::string& overlap) {
    return adopt_boundary_casing(split_words(next), split_words(prev), split_words(overlap));
}

} // namespace

TEST_CASE("simple case mapping covers Latin, Greek and Cyrillic, and leaves caseless scripts alone",
          "[unit][boundary-casing]") {
    CHECK(to_lower('D') == 'd');
    CHECK(to_upper('d') == 'D');
    CHECK(to_lower(0x00C4) == 0x00E4); // Ä ä
    CHECK(to_lower(0x00DC) == 0x00FC); // Ü ü
    CHECK(to_lower(0x00C9) == 0x00E9); // É é
    CHECK(to_upper(0x00E4) == 0x00C4);
    CHECK(to_lower(0x00D7) == 0x00D7); // × is not a letter
    CHECK(to_upper(0x00DF) == 0x00DF); // ß has no single-codepoint capital
    CHECK(to_lower(0x1E9E) == 0x00DF); // ẞ -> ß
    CHECK(to_lower(0x0160) == 0x0161); // Š š
    CHECK(to_lower(0x0141) == 0x0142); // Ł ł
    CHECK(to_lower(0x0178) == 0x00FF); // Ÿ ÿ
    CHECK(to_lower(0x0130) == 0x0130); // İ: no simple 1:1 lower, leave it
    CHECK(to_lower(0x0394) == 0x03B4); // Δ δ
    CHECK(to_lower(0x0386) == 0x03AC); // Ά ά
    CHECK(to_upper(0x03C2) == 0x03A3); // ς -> Σ
    CHECK(to_lower(0x042D) == 0x044D); // Э э
    CHECK(to_lower(0x0401) == 0x0451); // Ё ё
    CHECK(to_upper(0x0491) == 0x0490); // ґ Ґ
    CHECK(to_lower(0x6771) == 0x6771); // 東
    CHECK(to_lower(0x3042) == 0x3042); // あ
    // Every mapped pair round-trips: a typo in one table entry breaks this.
    for (uint32_t c = 0x41; c < 0x0530; c++) {
        const uint32_t l = to_lower(c);
        if (l != c) {
            INFO("U+" << std::hex << c);
            CHECK(to_upper(l) == c);
        }
    }
}

TEST_CASE("ends_sentence: terminal punctuation, also behind closing quotes and brackets", "[unit][boundary-casing]") {
    CHECK_FALSE(ends_sentence("Ich war da in einem Netzwerk,"));
    CHECK_FALSE(ends_sentence("Ich war da in einem Netzwerk"));
    CHECK_FALSE(ends_sentence("und dann sagte er:"));
    CHECK_FALSE(ends_sentence("bei 3"));
    CHECK(ends_sentence("Das hieß Solinetz."));
    CHECK(ends_sentence("Wirklich?  "));
    CHECK(ends_sentence("Ja!"));
    CHECK(ends_sentence("und dann\xE2\x80\xA6")); // …
    CHECK(ends_sentence("er sagte: \xE2\x80\x9E"
                        "Komm.\xE2\x80\x9C")); // „Komm.“
    CHECK(ends_sentence("(siehe oben.)"));
    CHECK(ends_sentence("\xC2\xAB"
                        "Oui.\xC2\xBB")); // «Oui.»
    CHECK(ends_sentence("\xE6\x9D\xB1\xE4\xBA\xAC\xE3\x81\xAB\xE8\xA1\x8C\xE3\x81\x8D\xE3\x81\xBE\xE3\x81\x97\xE3\x81"
                        "\x9F\xE3\x80\x82"));                     // 東京に行きました。
    CHECK(ends_sentence("\xE6\x9C\xAC\xE5\xBD\x93\xEF\xBC\x9F")); // 本当？
    CHECK(ends_sentence("\xE6\x9C\xAC\xE5\xBD\x93\xEF\xBC\x81")); // 本当！
    // Nothing before the cut (silence): nothing to continue, so no repair.
    CHECK(ends_sentence(""));
    CHECK(ends_sentence("   "));
}

TEST_CASE("starts_capitalized: first letter after opening punctuation, cased scripts only", "[unit][boundary-casing]") {
    CHECK(starts_capitalized("Das hie\xC3\x9F Solinetz."));
    CHECK_FALSE(starts_capitalized("das hie\xC3\x9F Solinetz."));
    CHECK(starts_capitalized("\xE2\x80\x9E"
                             "Das")); // „Das
    CHECK(starts_capitalized(" (Das"));
    CHECK(starts_capitalized("\xC3\x9C"
                             "ber alles")); // Über
    CHECK_FALSE(starts_capitalized("\xC3\xBC"
                                   "ber"));                              // über
    CHECK(starts_capitalized("\xC3\x84rger"));                           // Ärger
    CHECK(starts_capitalized("\xC3\x89lan"));                            // Élan
    CHECK(starts_capitalized("\xD0\xAD\xD1\x82\xD0\xBE"));               // Это
    CHECK_FALSE(starts_capitalized("\xD1\x8D\xD1\x82\xD0\xBE"));         // это
    CHECK(starts_capitalized("\xCE\x91\xCF\x85\xCF\x84\xCF\x8C"));       // Αυτό
    CHECK_FALSE(starts_capitalized("\xCE\xB1\xCF\x85\xCF\x84\xCF\x8C")); // αυτό
    CHECK_FALSE(starts_capitalized("\xE6\x9D\xB1\xE4\xBA\xAC"));         // 東京
    CHECK_FALSE(starts_capitalized("\xE3\x81\x9D\xE3\x82\x8C"));         // それ
    CHECK_FALSE(starts_capitalized("123 Leute"));
    CHECK_FALSE(starts_capitalized(""));
}

TEST_CASE("equal_ignoring_case compares NFC letters without case", "[unit][boundary-casing]") {
    CHECK(equal_ignoring_case("Das", "das"));
    CHECK(equal_ignoring_case("\xC3\x84RGER", "\xC3\xA4rger"));  // ÄRGER / ärger
    CHECK(equal_ignoring_case("A\xCC\x88rger", "\xC3\xA4rger")); // A + U+0308 / ärger (NFD vs NFC)
    CHECK(equal_ignoring_case("\xC3\x89lan", "e\xCC\x81lan"));   // Élan / e + U+0301 lan
    CHECK(equal_ignoring_case("\xCE\xA3\xCE\x9F\xCE\xA6\xCE\x9F\xCE\xA3",
                              "\xCF\x83\xCE\xBF\xCF\x86\xCE\xBF\xCF\x82")); // ΣΟΦΟΣ / σοφος
    CHECK_FALSE(equal_ignoring_case("Das", "Dass"));
    CHECK_FALSE(equal_ignoring_case("Das", "da\xC3\x9F")); // daß: a different letter, not a case variant
    CHECK_FALSE(equal_ignoring_case("Netz", "Netzwerk"));
    CHECK_FALSE(equal_ignoring_case("", "a"));
}

TEST_CASE("adopt_casing changes letter case and nothing else", "[unit][boundary-casing]") {
    CHECK(adopt_casing("Das", "das") == "das");
    CHECK(adopt_casing("Das,", "das") == "das,"); // the original's punctuation stays
    CHECK(adopt_casing("\xE2\x80\x9E"
                       "Das",
                       "das,") == "\xE2\x80\x9E"
                                  "das");                                  // „Das + das, -> „das
    CHECK(adopt_casing("\xC3\x84rger", "\xC3\xA4rger") == "\xC3\xA4rger"); // Ärger -> ärger
    CHECK(adopt_casing("\xC3\x9C"
                       "ber",
                       "\xC3\xBC"
                       "ber") == "\xC3\xBC"
                                 "ber");                                // Über -> über
    CHECK(adopt_casing("\xC3\x89lan", "\xC3\xA9lan") == "\xC3\xA9lan"); // Élan -> élan
    // A decomposed original keeps its own normalization form; only the base letter is recased.
    CHECK(adopt_casing("A\xCC\x88rger", "\xC3\xA4rger") == "a\xCC\x88rger");
    CHECK(adopt_casing("\xD0\xAD\xD1\x82\xD0\xBE", "\xD1\x8D\xD1\x82\xD0\xBE") ==
          "\xD1\x8D\xD1\x82\xD0\xBE"); // Это -> это
    // Not the same word: never rewrite letters.
    CHECK(adopt_casing("Das", "Dass") == "Das");
    CHECK(adopt_casing("Das", "da\xC3\x9F") == "Das");
    CHECK(adopt_casing("Das", "") == "Das");
    const std::vector<std::pair<std::string, std::string>> pairs = {
        {"Das", "das"},
        {"Netzwerk,", "netzwerk"},
        {"\xC3\x84rger", "\xC3\xA4RGER"},
        {"A\xCC\x88rger", "\xC3\xA4rger"},
        {"Das", "Dass"},
        {"\xC3\x9F", "SS"},
        {"Sie", "sie"},
        {"I'm", "i'm"},
    };
    for (const auto& [o, r] : pairs) {
        INFO(o << " <- " << r);
        CHECK(only_case_differs(o, adopt_casing(o, r)));
    }
}

TEST_CASE("word splitting is Unicode-whitespace aware", "[unit][boundary-casing]") {
    const auto w = split_words("  Ich war\xE3\x80\x80"
                               "da\xC2\xA0in  einem\tNetzwerk, ");
    REQUIRE(w.size() == 6);
    CHECK(w[0] == "Ich");
    CHECK(w[2] == "da");
    CHECK(w[5] == "Netzwerk,");
    CHECK(first_word("  Das hie\xC3\x9F Solinetz.") == "Das");
    CHECK(last_word("in einem Netzwerk, ") == "Netzwerk,");
    CHECK(first_word("") == "");
    CHECK(last_word("   ") == "");
}

TEST_CASE("adopt_boundary_casing: the issue's mid-sentence 'Das' becomes 'das'", "[unit][boundary-casing]") {
    // #746: chunk A "... in einem Netzwerk," | chunk B "Das hieß Solinetz."
    CHECK(boundary("Das", "Netzwerk,", "Ich war da in einem Netzwerk, das hie\xC3\x9F Solinetz.") == "das");
    // The overlap window starts mid-utterance; its own spurious first-word capital must not matter.
    CHECK(boundary("Das", "Netzwerk,", "Einem Netzwerk, das hie\xC3\x9F Solinetz.") == "das");
}

TEST_CASE("adopt_boundary_casing keeps nouns, names and formal pronouns capitalized", "[unit][boundary-casing]") {
    CHECK(boundary("Netzwerk,", "einem", "ich war da in einem Netzwerk, das hie\xC3\x9F") == "Netzwerk,");
    CHECK(boundary("Solinetz.", "hie\xC3\x9F", "in einem Netzwerk, das hie\xC3\x9F Solinetz.") == "Solinetz.");
    CHECK(boundary("Sie", "haben", "und haben Sie das gesehen?") == "Sie");
    CHECK(boundary("\xC3\x84rger", "viel", "wir hatten viel \xC3\x84rger damit") == "\xC3\x84rger"); // Ärger
}

TEST_CASE("adopt_boundary_casing changes nothing when the overlap disagrees or cannot be anchored",
          "[unit][boundary-casing]") {
    // The overlap itself ends the sentence before the word: keep the capital.
    CHECK(boundary("Das", "Netzwerk", "in einem Netzwerk. Das hie\xC3\x9F Solinetz.") == "Das");
    // A different word in the overlap: no change.
    CHECK(boundary("Das", "Netzwerk,", "in einem Netzwerk, dass hie\xC3\x9F") == "Das");
    // The previous chunk's last word is not in the overlap: no anchor, no change.
    CHECK(boundary("Das", "Netzwerk,", "in einem Netz, das hie\xC3\x9F") == "Das");
    // Two anchored candidates that disagree: ambiguous, no change.
    CHECK(boundary("Die", "und", "und die Katze und Die Hunde") == "Die");
    // Two anchored candidates that agree: fine.
    CHECK(boundary("Die", "und", "und die Katze und die Hunde") == "die");
    CHECK(boundary("Das", "Netzwerk,", "") == "Das");
    CHECK(boundary("", "Netzwerk,", "Netzwerk, das") == "");
}

TEST_CASE("adopt_boundary_casing handles multi-byte letters and non-Latin cased scripts", "[unit][boundary-casing]") {
    CHECK(boundary("\xC3\x9C"
                   "ber",
                   "war",
                   "das war \xC3\xBC"
                   "ber alles") == "\xC3\xBC"
                                   "ber"); // Über -> über
    CHECK(boundary("\xC3\x89t\xC3\xA9", "cet", "pendant cet \xC3\xA9t\xC3\xA9 l\xC3\xA0") ==
          "\xC3\xA9t\xC3\xA9"); // Été -> été
    CHECK(boundary("\xD0\xAD\xD1\x82\xD0\xBE", "\xD1\x81\xD0\xBA\xD0\xB0\xD0\xB7\xD0\xB0\xD0\xBB,",
                   "\xD0\xBE\xD0\xBD \xD1\x81\xD0\xBA\xD0\xB0\xD0\xB7\xD0\xB0\xD0\xBB, \xD1\x8D\xD1\x82\xD0\xBE "
                   "\xD0\xBF\xD1\x80\xD0\xB0\xD0\xB2\xD0\xB4\xD0\xB0") ==
          "\xD1\x8D\xD1\x82\xD0\xBE"); // он сказал, это правда: Это -> это
}

TEST_CASE("boundary casing tolerates one edit immediately before the target", "[unit][boundary-casing]") {
    // The overlap inserted a pronoun or article.
    CHECK(boundary("Das selbst machen können", "selbstständig sein kann, dass",
                   "sein kann, dass sie das selbst machen können") == "das");
    CHECK(boundary("Bisschen mehr als", "ich glaube jetzt,", "ich glaube jetzt, ein bisschen mehr als") == "bisschen");
    // The overlap shortened a false start or removed a repeated article.
    CHECK(boundary("Die Möglichkeit nutzen", "der Austausch oder der Partizipation",
                   "oder der Parti die Möglichkeit nutzen") == "die");
    CHECK(boundary("Einen eigenen Verein gründen", "zusammen mit Jugendlichen ein",
                   "mit Jugendlichen einen eigenen Verein gründen") == "einen");
    CHECK(boundary("Schule besuchen können", "und dann die", "und dann vielleicht die Schule besuchen können") ==
          "Schule");
    CHECK(boundary("Schule besuchen können", "und dann", "und dann die Schule besuchen können") == "Schule");
    CHECK(boundary("Das, selbst machen", "sein kann, dass", "sein kann, dass sie das selbst machen") == "das,");
}

TEST_CASE("boundary casing fallback requires context on both sides and an unambiguous target",
          "[unit][boundary-casing]") {
    // The overlap deleted the target altogether.
    CHECK(boundary("Ja, ein Gespräch führen", "und dann", "und dann ein Gespräch führen") == "Ja,");
    // The overlap lacks two matching words on either side or has two intervening edits.
    CHECK(boundary("Das selbst machen", "dass", "dass sie das selbst machen") == "Das");
    CHECK(boundary("Das selbst machen", "sein kann, dass", "sein kann, dass sie das selbst") == "Das");
    CHECK(boundary("Das selbst machen", "sein kann, dass", "sein kann, dass sie also das selbst machen") == "Das");
    CHECK(boundary("Das selbst machen", "sein kann, dass", "sein kann, dass sie dass selbst machen") == "Das");
    // Two qualifying occurrences disagree, so no change.
    CHECK(boundary("Das selbst machen", "sein kann, dass",
                   "sein kann, dass sie das selbst machen, sein kann, dass sie Das selbst machen") == "Das");
    // A confident adjacent match takes precedence over a fallback match.
    CHECK(boundary("Das selbst machen", "sein kann, dass",
                   "sein kann, dass Das selbst machen, sein kann, dass sie das selbst machen") == "Das");
    CHECK(boundary("Das ist gut", "der zweite Punkt war,", "der zweite Punkt war: Das ist gut") == "Das");
    CHECK(boundary("Die kommen wieder", "die Leute, die kommen,", "die Leute, die kommen. Die kommen wieder") ==
          "Die");
    CHECK(boundary("Ist eben schwierig", "das aber nicht gut ist,", "das aber nicht. Ist eben schwierig") == "Ist");
}

TEST_CASE("adopt_boundary_casing never touches scripts without case", "[unit][boundary-casing]") {
    // Japanese: no case, nothing to adopt, the word comes back byte-identical.
    const std::string ja = "\xE6\x9D\xB1\xE4\xBA\xAC\xE3\x81\xAB"; // 東京に
    CHECK(boundary(ja, "\xE3\x81\xAF", "\xE3\x81\xAF " + ja) == ja);
    CHECK(adopt_casing(ja, ja) == ja);
}

TEST_CASE("recase_prefix maps a leading token piece onto the repaired word", "[unit][boundary-casing]") {
    CHECK(recase_prefix("Da", "Das", "das") == "da");
    CHECK(recase_prefix("Das", "Das", "das") == "das");
    CHECK(recase_prefix("\xC3\x9C",
                        "\xC3\x9C"
                        "ber",
                        "\xC3\xBC"
                        "ber") == "\xC3\xBC");        // Ü -> ü
    CHECK(recase_prefix("Dass", "Das", "das") == ""); // not a prefix
    CHECK(recase_prefix("", "Das", "das") == "");
}
