// Frequent words inside a sentence: core/g2p_sentence_forms.h and its use in the built-in G2Ps, without dictionaries.

#include <catch2/catch_test_macros.hpp>

#include "core/g2p_de.h"
#include "core/g2p_en.h"
#include "core/g2p_es.h"
#include "core/g2p_fr.h"

#include <string>

namespace {
bool has(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}
template <class Context> Context sentence_context() {
    Context ctx;
    ctx.emit_punctuation = true;
    ctx.sentence_forms = true;
    return ctx;
}
} // namespace

TEST_CASE("sentence forms: English", "[unit][g2p-sentence]") {
    g2p_en::context ctx;
    g2p_en::style st;
    st.emit_punctuation = true;
    st.sentence_forms = true;
    REQUIRE(g2p_en::text_to_ipa(ctx, "The dog", st).rfind("ðə ", 0) == 0);
    REQUIRE(g2p_en::text_to_ipa(ctx, "the apple", st).rfind("ðɪ", 0) == 0);
    REQUIRE(has(g2p_en::text_to_ipa(ctx, "one of the dogs", st), " ʌvðə ")); // one word for espeak
    REQUIRE(has(g2p_en::text_to_ipa(ctx, "one of, the dogs", st), ", ðə ")); // not across a mark
    st.sentence_forms = false;
    REQUIRE_FALSE(has(g2p_en::text_to_ipa(ctx, "one of the dogs", st), "ʌvðə"));
}

TEST_CASE("sentence forms: German", "[unit][g2p-sentence]") {
    const auto ctx = sentence_context<g2p_de::context>();
    REQUIRE(has(g2p_de::text_to_ipa(ctx, "Das ist auch gut."), "das ɪst ˌaʊx "));
}

// "ç" as "c" and a cedilla is for Piper only, which does that itself; other models would hear a "c".
TEST_CASE("sentence forms: one letter for one sound", "[unit][g2p-sentence]") {
    for (const auto* table :
         {&core_g2p_sentence::en(), &core_g2p_sentence::de(), &core_g2p_sentence::fr(), &core_g2p_sentence::es()}) {
        for (const auto& entry : *table)
            for (const char* form : {entry.second.before_consonant, entry.second.before_vowel, entry.second.last})
                REQUIRE_FALSE(has(form, "c\u0327"));
    }
}

TEST_CASE("sentence forms: French elision and liaison", "[unit][g2p-sentence]") {
    const auto ctx = sentence_context<g2p_fr::context>();
    REQUIRE(g2p_fr::text_to_ipa(ctx, "C'est bon").rfind("sɛ ", 0) == 0);
    REQUIRE(g2p_fr::text_to_ipa(ctx, "c'est ici").rfind("sɛt ", 0) == 0);
    REQUIRE(has(g2p_fr::text_to_ipa(ctx, "près d'une table"), " dyn "));
    REQUIRE(has(g2p_fr::text_to_ipa(ctx, "il faut qu'il parle"), " kil "));
    REQUIRE(g2p_fr::text_to_ipa(ctx, "les amis").rfind("le-z ", 0) == 0);
    REQUIRE(g2p_fr::text_to_ipa(ctx, "les tables").rfind("le- ", 0) == 0);
    REQUIRE(g2p_fr::text_to_ipa(ctx, "École") == g2p_fr::text_to_ipa(ctx, "école"));
}

TEST_CASE("sentence forms: Spanish sounds between words", "[unit][g2p-sentence]") {
    const auto ctx = sentence_context<g2p_es::context>();
    REQUIRE(has(g2p_es::text_to_ipa(ctx, "la casa de Ana"), " ðe "));
    REQUIRE(g2p_es::text_to_ipa(ctx, "de Ana").rfind("de ", 0) == 0);   // after a pause
    REQUIRE(has(g2p_es::text_to_ipa(ctx, "la casa, de Ana"), ", de ")); // as well
    REQUIRE(has(g2p_es::text_to_ipa(ctx, "en paz"), "em "));
    REQUIRE(has(g2p_es::text_to_ipa(ctx, "en casa"), "en "));
}

TEST_CASE("sentence forms: nothing to say", "[unit][g2p-sentence]") {
    REQUIRE(g2p_de::text_to_ipa(sentence_context<g2p_de::context>(), "").empty());
    REQUIRE(g2p_es::text_to_ipa(sentence_context<g2p_es::context>(), "").empty());
    REQUIRE(g2p_fr::text_to_ipa(sentence_context<g2p_fr::context>(), "' '").empty());
    REQUIRE(g2p_fr::text_to_ipa(sentence_context<g2p_fr::context>(), "l'").find_first_of(".,'") == std::string::npos);
}
