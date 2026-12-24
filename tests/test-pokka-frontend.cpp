// test-pokka-frontend.cpp -- Pokka text frontend (src/pokka_frontend.*, pokka_normalize.cpp, pokka_regex.*,
// pokka_unicode.*): hermetic unit tests (no model, no assets).
//
// The diff harness starts at the token ids, so everything here is invisible to it: a normalizer slip
// ("3:45 PM" -> "three forty-five P M") changes WHAT is said with numerically perfect stages. Expected
// strings are the upstream Rust unit tests (rust/pokka-core/src/normalizer/mod.rs, chunking.rs,
// pos_tagger.rs @ cc510aed) -- the same code the oracle (pokka._native) runs. Token-id parity on a 300+
// sentence corpus against the real oracle is tools/pokka_frontend_parity.py (needs the frontend GGUF).

#include "pokka_frontend.h"
#include "pokka_regex.h"
#include "pokka_unicode.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::string norm_en(const std::string& s) {
    return pokka_fe::normalize_text(s, "en", [](const std::string&) { return false; }, "en-US", true);
}

std::u32string U(const std::string& s) {
    return pokka_uc::from_utf8(s);
}

} // namespace

TEST_CASE("pokka normalizer: unit codes, alphanumerics, ordinals, units (mod.rs)", "[unit][pokka][frontend]") {
    CHECK(norm_en("Dr. Chen scheduled the follow-up at 3:45 PM on Oct. 14, 2026 in Suite 402B.") ==
          "Doctor Chen scheduled the follow-up at three forty-five P M on October fourteenth, twenty twenty-six in "
          "Suite four oh two B.");
    CHECK(norm_en("Apt 12A") == "Apt twelve A");
    CHECK(norm_en("Apt. 4B") == "Apt. four B");
    CHECK(norm_en("Apartment 3C") == "Apartment three C");
    CHECK(norm_en("Room 101A") == "Room one oh one A");
    CHECK(norm_en("Room 400B") == "Room four hundred B");
    CHECK(norm_en("Room 412B") == "Room four twelve B");
    CHECK(norm_en("Room 05A") == "Room oh five A");
    CHECK(norm_en("Unit 7B") == "Unit seven B");
    CHECK(norm_en("Gate 14B") == "Gate fourteen B");
    CHECK(norm_en("Gate B14") == "Gate B fourteen");
    CHECK(norm_en("Building 4A") == "Building four A");
    CHECK(norm_en("Bldg. 2C") == "Bldg. two C");
    CHECK(norm_en("Floor 5B") == "Floor five B");
    CHECK(norm_en("Terminal 2E") == "Terminal two E");
    CHECK(norm_en("Section 108C") == "Section one oh eight C");
    CHECK(norm_en("Lot 42A") == "Lot forty-two A");
    CHECK(norm_en("Box 19B") == "Box nineteen B");
    CHECK(norm_en("No. 402B") == "Number four oh two B");
    CHECK(norm_en("Flight 1204B") == "Flight twelve oh four B");
    CHECK(norm_en("Flight 1200A") == "Flight twelve hundred A");
    CHECK(norm_en("Flight 2000A") == "Flight two thousand A");
    CHECK(norm_en("Suite 32B") == "Suite thirty-two B");
    CHECK(norm_en("3D 4K 8K 5G 4G MP3") == "three D four K eight K five G four G M P three");
    CHECK(norm_en("1080p 720p H264") == "1080p 720p H264");
    CHECK(norm_en("1st 2nd 3rd 4th 21st") == "first second third fourth twenty-first");
    CHECK(norm_en("100ms 24kHz 3.5kg 50mg 10km 2GB 16MB 48GB") ==
          "one hundred milliseconds twenty-four kilohertz three point five kilograms fifty milligrams ten kilometers "
          "two gigabytes sixteen megabytes forty-eight gigabytes");
    CHECK(norm_en("a 32B parameter model") == "a 32B parameter model");
    CHECK(norm_en("32B") == "32B");
    CHECK(norm_en("10am and 3pm in the 2020s") == "ten A M and three P M in the twenty twenties");
    CHECK(
        norm_en("Q3 revenue was $1,482.50, up 37.5%.") ==
        "Q three revenue was one thousand four hundred eighty-two dollars and fifty cents, up thirty-seven point five "
        "percent.");
    CHECK(norm_en("Suite 402BC") == "Suite 402BC");
}

TEST_CASE("pokka normalizer: calendar abbreviations and dates (mod.rs)", "[unit][pokka][frontend]") {
    CHECK(norm_en("Meeting on Mon, Oct. 15, 2026 at 3:30 PM.") ==
          "Meeting on Monday, October fifteenth, twenty twenty-six at three thirty P M");
    CHECK(norm_en("Meeting on Mon Oct 15 at 3pm.") == "Meeting on Monday October fifteenth at three P M");
    CHECK(norm_en("Born Jan 3rd, 1998 and graduated Dec 2026.") ==
          "Born January third, nineteen ninety-eight and graduated December twenty twenty-six.");
    CHECK(norm_en("Submitted on 15 Oct 2026 and 3rd Jan.") ==
          "Submitted on fifteen October twenty twenty-six and third January.");
    CHECK(norm_en("See you in Oct. We will review in Jan.") == "See you in October. We will review in January.");
    CHECK(norm_en("Q4 runs Oct–Dec; Q1 runs Jan-Mar.") ==
          "Q four runs October through December; Q one runs January through March.");
    CHECK(norm_en("Open Mon-Fri, 9am to 5pm; closed Sat–Sun.") ==
          "Open Monday through Friday, nine A M to five P M; closed Saturday through Sunday.");
    CHECK(norm_en("Due by Fri at 5pm; let's meet on Wed or next Sun.") ==
          "Due by Friday at five P M; let's meet on Wednesday or next Sunday.");
    CHECK(norm_en("Tues. at noon works, or Thurs. morning.") == "Tuesday at noon works, or Thursday morning.");
    CHECK(norm_en("October 1, 2026 and May 2026.") == "October first, twenty twenty-six and May twenty twenty-six.");
    CHECK(norm_en("The Sun rose while Jan Smith and Jun Takahashi sat quietly.") ==
          "The Sun rose while Jan Smith and Jun Takahashi sat quietly.");
    CHECK(norm_en("Rate is 5.9% APR and do not mar the finish.") ==
          "Rate is five point nine percent APR and do not mar the finish.");
    CHECK(norm_en("He met Jan. They will wed in the sun.") == "He met Jan. They will wed in the sun.");
}

TEST_CASE("pokka normalizer: hard English text (mod.rs)", "[unit][pokka][frontend]") {
    CHECK(norm_en("Order 48213907 ships on 14/03 and arrives in 3-5 days.") ==
          "Order four eight two one three nine zero seven ships on March fourteenth and arrives in three to five "
          "days.");
    CHECK(norm_en("Call 020 7946 0018 between 9-5 to confirm booking AB-4471-Z.") ==
          "Call zero two zero, seven nine four six, zero zero one eight between nine to five to confirm booking A B, "
          "four four seven one, Z.");
    CHECK(norm_en("Refund of €42 for order #773102 was issued on 09/10.") ==
          "Refund of forty-two euros for order number seven seven three one zero two was issued on October ninth.");
    CHECK(norm_en("Your flight BA-2490 departs at 07:05 from gate B12.") ==
          "Your flight B A, two four nine zero departs at seven oh five from gate B twelve.");
    CHECK(norm_en("Version 2.4.1 adds 3 fixes and 12 new icons.") ==
          "Version two point four point one adds three fixes and twelve new icons.");
    CHECK(norm_en("The speed limit is 80-100 km/h on that road.") ==
          "The speed limit is eighty to one hundred kilometers per hour on that road.");
    CHECK(norm_en("The sum 12 + 8 = 20 is correct.") == "The sum twelve plus eight equals twenty is correct.");
    CHECK(norm_en("The train leaves at 14:30 from platform 3 and takes 2h 15.") ==
          "The train leaves at fourteen thirty from platform three and takes two hours fifteen.");
    CHECK(norm_en("Check report_final_v3.pdf at status.example.com.") ==
          "Check report underscore final underscore V three dot P D F at status dot example dot com.");
    CHECK(norm_en("Add 3/4 cup and 1/2 teaspoon.") == "Add three quarters cup and one half teaspoon.");
    CHECK(norm_en("This is not even a date.It's just two people.") == "This is not even a date.It's just two people.");
}

TEST_CASE("pokka normalizer: clean_text, variety, digits, stash", "[unit][pokka][frontend]") {
    // smart quotes -> ASCII apostrophe for latin languages; emoji removed; controls dropped; NFC
    CHECK(pokka_fe::clean_text("It’s  fine \U0001F600\tok", "en") == "It's fine ok");
    CHECK(pokka_fe::clean_text("été", "en") == "été");
    // en-GB / en-AU read negatives as "minus"
    auto gb = pokka_fe::normalize_text("-5 degrees", "en", [](const std::string&) { return false; }, "en-GB", false);
    CHECK(gb == "minus five degrees");
    CHECK(norm_en("-5 degrees") == "negative five degrees");
    // non-ASCII decimal digits are read as numbers (ascii_decimal)
    CHECK(norm_en("٣ apples") == "three apples");
    // reserved tags survive untouched
    CHECK(norm_en("say <en:h> 5 times") == "say <en:h> five times");
    // the known-word test keeps a lexicon word in capitals; without it a vowelless word is spelled out
    auto known =
        pokka_fe::normalize_text("BRB later", "en", [](const std::string& w) { return w == "brb"; }, "", false);
    CHECK(known == "BRB later");
    CHECK(norm_en("BRB later") == "B R B later");
    // non-English normalizers (expected strings from pokka._native 1.0.5; full corpora:
    // tools/pokka_normalizer_parity.py)
    auto no_en = [](const std::string&) { return false; };
    CHECK(pokka_fe::normalize_text("Am 3. März 2024 kostete es 4,50 €.", "de", no_en, "", true) ==
          "Am dritten März zweitausendvierundzwanzig kostete es vier Euro fünfzig.");
    CHECK(pokka_fe::normalize_text("Le 3 mars, il a payé 12 €.", "fr", no_en, "", true) ==
          "Le trois mars, il a payé douze euros.");
    CHECK(pokka_fe::normalize_text("Tengo 25 años.", "es", no_en, "", true) == "Tengo veinticinco años.");
    CHECK(pokka_fe::normalize_text("今天是2024年3月3日。", "zh", no_en, "", true) == "今天是二零二四年三月三日。");
}

TEST_CASE("pokka number words (en.rs)", "[unit][pokka][frontend]") {
    CHECK(pokka_fe::en_int_to_words("0") == "zero");
    CHECK(pokka_fe::en_int_to_words("115") == "one hundred fifteen");
    CHECK(pokka_fe::en_int_to_words("1000001") == "one million one");
    CHECK(pokka_fe::en_int_to_words("-42") == "negative forty-two");
    CHECK(pokka_fe::en_int_to_words("-42", "minus") == "minus forty-two");
    // beyond trillion the Rust scale table has no word: chunks are juxtaposed
    CHECK(pokka_fe::en_int_to_words("2000000000000000") == "two");
    // i128 overflow parses as 0 (unwrap_or(0))
    CHECK(pokka_fe::en_int_to_words("999999999999999999999999999999999999999999") == "zero");
    CHECK(pokka_fe::en_ordinal_to_words("21") == "twenty-first");
    CHECK(pokka_fe::en_ordinal_to_words("40") == "fortieth");
    CHECK(pokka_fe::en_ordinal_to_words("112") == "one hundred twelfth");
    CHECK(pokka_fe::en_decimal_to_words("3.05") == "three point zero five");
    CHECK(pokka_fe::en_decimal_to_words(".5") == "zero point five");
    CHECK(pokka_fe::en_decimal_to_words("+1,200") == "plus one thousand two hundred");
    CHECK(pokka_fe::en_year_to_words(1998) == "nineteen ninety-eight");
    CHECK(pokka_fe::en_year_to_words(2005) == "two thousand five");
    CHECK(pokka_fe::en_year_to_words(1900) == "nineteen hundred");
    CHECK(pokka_fe::en_year_to_words(1805) == "eighteen oh five");
    CHECK(pokka_fe::en_digits_to_words("0217") == "zero two one seven");
}

TEST_CASE("pokka chunking: sentences, abbreviations, quotes, long words (chunking.rs)", "[unit][pokka][frontend]") {
    auto chars = [](const std::string& s) { return pokka_uc::from_utf8(s).size(); };
    auto plan = pokka_fe::split_text("Dr. Lu said “Yes!” Next.\n一二三四五六七"
                                     "八九十。",
                                     18, true, 0, chars);
    REQUIRE(plan.size() >= 2);
    CHECK(plan[0] == std::make_pair(std::string("Dr. Lu said “Yes!”"), false));
    CHECK(plan[1] == std::make_pair(std::string("Next."), true));
    const std::string longs = "one 這是一個非常長的句子 two";
    auto plan2 = pokka_fe::split_text(longs, 4, true, 0, chars);
    std::string joined, want;
    for (const auto& c : plan2) {
        CHECK(!c.first.empty());
        CHECK(chars(c.first) <= 4);
        joined += c.first;
    }
    for (char c : longs) {
        if (c != ' ') {
            want.push_back(c);
        }
    }
    CHECK(joined == want);
    // short sentences merge below min_tokens; a paragraph break is reported
    auto plan3 = pokka_fe::split_text("Hi. Yes.\nAnother paragraph here.", 280, true, 25, chars);
    REQUIRE(plan3.size() == 2);
    CHECK(plan3[0] == std::make_pair(std::string("Hi. Yes."), true));
    CHECK(plan3[1].first == "Another paragraph here.");
    CHECK(pokka_fe::default_max_tokens("en") == 280);
    CHECK(pokka_fe::default_max_tokens("yue") == 110);
}

TEST_CASE("pokka POS heteronym rules (pos_tagger.rs)", "[unit][pokka][frontend]") {
    using E = pokka_fe::HeteronymEntry;
    E read_e = {{"DEFAULT", "ɹˈid"}, {"ADJ", "ɹˈɛd"}, {"VBD", "ɹˈɛd"}, {"VBN", "ɹˈɛd"}, {"VBP", "ɹˈɛd"}};
    CHECK(pokka_fe::resolve_en_heteronym("read", read_e, "VBD", nullptr) == std::optional<std::string>("ɹˈɛd"));
    CHECK(pokka_fe::resolve_en_heteronym("read", read_e, "VBN", nullptr) == std::optional<std::string>("ɹˈɛd"));
    CHECK(pokka_fe::resolve_en_heteronym("read", read_e, "JJ", nullptr) == std::optional<std::string>("ɹˈɛd"));
    CHECK(pokka_fe::resolve_en_heteronym("read", read_e, "VBP", nullptr) == std::optional<std::string>("ɹˈid"));
    CHECK(pokka_fe::resolve_en_heteronym("read", read_e, "VB", nullptr) == std::optional<std::string>("ɹˈid"));
    E used_e = {{"DEFAULT", "jˈuzd"}, {"VBD", "jˈust"}};
    std::string to = "to", TO = "TO", a = "a";
    CHECK(pokka_fe::resolve_en_heteronym("used", used_e, "VBD", &to) == std::optional<std::string>("jˈust"));
    CHECK(pokka_fe::resolve_en_heteronym("used", used_e, "VBD", &TO) == std::optional<std::string>("jˈust"));
    CHECK(pokka_fe::resolve_en_heteronym("used", used_e, "VBD", &a) == std::optional<std::string>("jˈuzd"));
    CHECK(pokka_fe::resolve_en_heteronym("used", used_e, "VBD", nullptr) == std::optional<std::string>("jˈuzd"));
    E polish_e = {{"ADJ", "pˈOlɪʃ"}, {"VERB", "pˈɑlɪʃ"}};
    CHECK(pokka_fe::resolve_en_heteronym("Polish", polish_e, "JJ", nullptr) == std::optional<std::string>("pˈOlɪʃ"));
    CHECK(pokka_fe::resolve_en_heteronym("Polish", polish_e, "NNP", nullptr) == std::optional<std::string>("pˈOlɪʃ"));
    CHECK(pokka_fe::resolve_en_heteronym("Polish", polish_e, "VB", nullptr) == std::optional<std::string>("pˈɑlɪʃ"));
    CHECK(pokka_fe::resolve_en_heteronym("polish", polish_e, "NN", nullptr) == std::optional<std::string>("pˈɑlɪʃ"));
    E aa_e = {{"DEFAULT", "ˈɑˌɑ"}, {"NOUN", std::nullopt}};
    CHECK(pokka_fe::resolve_en_heteronym("AA", aa_e, "NNP", nullptr) == std::nullopt);
    CHECK(pokka_fe::resolve_en_heteronym("AA", aa_e, "UH", nullptr) == std::optional<std::string>("ˈɑˌɑ"));
    E the_e = {{"CONSONANT", "ðə"}, {"VOWEL", "ði"}};
    CHECK(!pokka_fe::is_resolvable_heteronym(the_e));
    CHECK(pokka_fe::resolve_en_heteronym("the", the_e, "DT", nullptr) == std::nullopt);
    E have_e = {{"DEFAULT", "hæv"}, {"None", "hˈæv"}};
    CHECK(!pokka_fe::is_resolvable_heteronym(have_e));
}

TEST_CASE("pokka POS tagger: PPOS v1 round trip (pos_tagger.rs)", "[unit][pokka][frontend]") {
    std::vector<uint8_t> raw = {'P', 'P', 'O', 'S', 1, 0, 2, 0};
    for (const char* cls : {"NN", "VB"}) {
        raw.push_back((uint8_t)std::strlen(cls));
        raw.insert(raw.end(), cls, cls + std::strlen(cls));
    }
    raw.insert(raw.end(), {1, 0, 0, 0, 3, 0, 'c', 'a', 't'});
    raw.insert(raw.end(), {1, 0, 0, 0});
    const char* f = "w0:run";
    raw.push_back((uint8_t)std::strlen(f));
    raw.push_back(0);
    raw.push_back(1);
    raw.insert(raw.end(), f, f + std::strlen(f));
    raw.push_back(1);
    raw.push_back((uint8_t)10);
    pokka_fe::EnPosTagger t;
    std::string err;
    REQUIRE(t.load(raw.data(), raw.size(), &err));
    CHECK(t.tag({"cat", "run"}) == std::vector<std::string>{"NN", "VB"});
    raw[0] = 'X';
    CHECK(!t.load(raw.data(), raw.size(), &err));
}

TEST_CASE("pokka BPE: byte-level pre-tokenization and merge order", "[unit][pokka][frontend]") {
    // byte-level alphabet: printable ASCII maps to itself, ' ' -> U+0120 'Ġ'
    std::vector<std::string> toks = {"a",
                                     "b",
                                     "c",
                                     "\xC4\xA0",
                                     "ab",
                                     "abc",
                                     "\xC4\xA0"
                                     "a",
                                     "1",
                                     "2",
                                     "!",
                                     "'s"};
    pokka_fe::BpeTokenizer bpe;
    bpe.init(toks, {"a b", "ab c", "\xC4\xA0 a", "' s"});
    // "abc" -> merges a+b (rank 0) then ab+c (rank 1) -> one token
    CHECK(bpe.encode_literal("abc") == std::vector<int32_t>{5});
    // " a" is one pre-token (leading space joins the letter run) -> "Ġa"
    CHECK(bpe.encode_literal(" a") == std::vector<int32_t>{6});
    // digits and punctuation are separate pre-tokens; unknown pieces are dropped (no unk)
    CHECK(bpe.encode_literal("12!") == std::vector<int32_t>{7, 8, 9});
    CHECK(bpe.encode_literal("ab's") == std::vector<int32_t>{4, 10});
    CHECK(bpe.encode_literal("") == std::vector<int32_t>{});
    CHECK(bpe.token_to_id("ab") == 4);
    CHECK(bpe.token_to_id("zz") == -1);
}

TEST_CASE("pokka regex: Rust regex-crate semantics", "[unit][pokka][regex]") {
    using pokka_re::Match;
    using pokka_re::Regex;
    // Unicode word boundary: an accented letter is a word char
    Regex wb(R"(\bcaf\b)");
    CHECK(!wb.is_match(U("café")));
    CHECK(wb.is_match(U("a caf b")));
    // captures_at keeps haystack context for \b and ^
    Regex re_b(R"(\bab)");
    Match m;
    CHECK(!re_b.search(U("xab"), 1, m));
    Regex caret("^a");
    CHECK(!caret.search(U("aa"), 1, m));
    // leftmost-first alternation, scoped and global (?i), counted repetition
    Regex alt("(million|m)");
    REQUIRE(alt.search(U("5 million"), 0, m));
    CHECK(m.str(U("5 million"), 1) == U"million");
    Regex ci("(?i)a\\.?m\\.?");
    CHECK(ci.is_match(U("P A.M.")));
    Regex sci("x(?i:ab)y");
    CHECK(sci.is_match(U("xABy")));
    CHECK(!sci.is_match(U("XABY")));
    Regex rep(R"(\d{2,4})");
    REQUIRE(rep.search(U("a 123456"), 0, m));
    CHECK(m.start() == 2);
    CHECK(m.end() == 6);
    // classes with escapes, negation, and \s / \d inside
    Regex cls(R"([^>\s]{1,3}>)");
    CHECK(cls.is_match(U("<en:a>")));
    Regex frac(R"(\b([1-9])/(2|3|4|5|6|8|10)\b)");
    REQUIRE(frac.search(U("x 3/10 y"), 0, m));
    CHECK(m.str(U("x 3/10 y"), 2) == U"10");
    // optional group that did not participate
    Regex opt("(a)?b");
    REQUIRE(opt.search(U("b"), 0, m));
    CHECK(!m.has(1));
    // replace_all with empty matches: Rust skips an empty match at the end of the previous one
    Regex star("a*");
    CHECK(star.replace_all(U("baaac"), U"-") == U"-b-c-");
    // unsupported syntax throws instead of mis-parsing
    CHECK_THROWS(Regex("(?=a)"));
    CHECK_THROWS(Regex("\\p{Greek}"));
}

TEST_CASE("pokka unicode: NFC, lowercase, predicates", "[unit][pokka][unicode]") {
    CHECK(pokka_uc::nfc(U("Å")) == U("Å"));
    CHECK(pokka_uc::nfc(U("각")) == U("각"));        // Hangul LVT
    CHECK(pokka_uc::nfc(U("Å")) == U("Å"));            // singleton decomposition
    CHECK(pokka_uc::to_lower(U("İ")) == U("i̇"));       // full mapping
    CHECK(pokka_uc::to_lower(U("ΟΔΟΣ")) == U("οδος")); // final sigma
    CHECK(pokka_uc::to_lower(U("ΣΟ")) == U("σο"));
    CHECK(pokka_uc::is_alphabetic(0x00E9));
    CHECK(!pokka_uc::is_alphabetic('1'));
    CHECK(pokka_uc::is_numeric(0x00BD)); // No
    CHECK(pokka_uc::is_whitespace(0x00A0));
    CHECK(!pokka_uc::is_whitespace(0x200B)); // ZWSP is Cf, not White_Space
    CHECK(pokka_uc::is_format(0x200B));
    CHECK(pokka_uc::is_word(0x0301)); // combining mark
    CHECK(pokka_uc::is_extended_pictographic(0x1F600));
    CHECK(pokka_uc::simple_fold(0x212A) == 'k'); // Kelvin sign
}

TEST_CASE("pokka post-processing: trim_chunk_silence and edge fades (frontend.rs)", "[unit][pokka][frontend]") {
    std::vector<float> pcm(24000, 0.0f);
    for (size_t i = 9600; i < 14400; i++) {
        pcm[i] = 0.3f * std::sin((float)i * 0.05f);
    }
    auto t = pokka_fe::trim_chunk_silence(pcm.data(), pcm.size());
    // first active hop 40 -> start 40*240-720; last active hop 59 -> end 60*240+1200
    CHECK(t.size() == (size_t)(60 * 240 + 1200 - (40 * 240 - 720)));
    std::vector<float> silent(4800, 0.0f);
    CHECK(pokka_fe::trim_chunk_silence(silent.data(), silent.size()).size() == silent.size());
    std::vector<float> ones(1000, 1.0f);
    pokka_fe::apply_edge_fade(ones.data(), ones.size(), 120);
    CHECK(ones[0] == 0.0f);
    CHECK(ones[999] == 0.0f);
    CHECK(ones[500] == 1.0f);
    CHECK(std::fabs(ones[119] - 1.0f) < 1e-6f);
}

TEST_CASE("pokka: the language of a text, short ones included", "[pokka]") {
    using pokka_fe::text_language;
    // Upstream's rule comes first.
    for (const char* t : {"Raum 12 ist frei und kostet 25 Euro pro Monat.", "The cat sat on the mat with a hat.",
                          "Hola, \u00bfqu\u00e9 tal?", "\u4f60\u597d\u4e16\u754c", ""})
        CHECK(std::string(text_language(t)) == pokka_fe::detect_language(t));
    // Without a stop word it finds nothing.
    CHECK(pokka_fe::detect("Guten Morgen!") == nullptr);
    CHECK(std::string(text_language("Guten Morgen!")) == "de");
    CHECK(std::string(text_language("Hola amigo, tengo 25 perros.")) == "es");
    CHECK(std::string(text_language("Bonjour, Marie arrive demain.")) == "fr");
    CHECK(std::string(text_language("Ciao Marco!")) == "it");
    // English, and what could be either of two languages.
    for (const char* t : {"Hello there.", "Good morning!", "OK", "Call me at 5.", "Hallo!", "Tag 12"})
        CHECK(std::string(text_language(t)) == "en");
}
