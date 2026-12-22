// src/lfm3_audio_prompt.cpp — ASR system prompt for LFM3-Audio (#743).
//
// The model is conditioned only through its system prompt:
//   "Perform ASR in <English language name>."   (language pinned)
//   "Perform ASR."                              (model infers the language)
// (docs/lfm3-audio/PLAN.md, "Prompt"). Weight-free and table-driven so the
// mapping is unit-testable without a model (tests/test-lfm3-audio-prompt.cpp,
// HARD RULE 3b: a typo here yields byte-identical logits for the *given*
// prompt and silently wrong conditioning for the user).

#include "lfm3_audio.h"

#include "core/lang_names.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

struct Lfm3Lang {
    const char* code; // ISO-639-1
    const char* name; // English name exactly as the prompt spells it
};

// The model card's supported speech languages. English covers both the
// British and American variants (region subtags are stripped below).
constexpr Lfm3Lang k_langs[] = {
    {"ar", "Arabic"}, {"da", "Danish"},     {"de", "German"},  {"el", "Greek"},    {"en", "English"}, {"fi", "Finnish"},
    {"fr", "French"}, {"he", "Hebrew"},     {"it", "Italian"}, {"ja", "Japanese"}, {"ko", "Korean"},  {"nl", "Dutch"},
    {"pl", "Polish"}, {"pt", "Portuguese"}, {"es", "Spanish"}, {"sv", "Swedish"},  {"tr", "Turkish"}, {"zh", "Chinese"},
};

std::string lower_trim(const char* s) {
    std::string out;
    for (const char* p = s; *p; ++p)
        out.push_back((char)std::tolower((unsigned char)*p));
    const size_t b = out.find_first_not_of(" \t\r\n");
    if (b == std::string::npos)
        return "";
    const size_t e = out.find_last_not_of(" \t\r\n");
    return out.substr(b, e - b + 1);
}

bool ieq(const std::string& lower, const char* name) {
    const size_t n = std::strlen(name);
    if (lower.size() != n)
        return false;
    for (size_t i = 0; i < n; ++i)
        if (lower[i] != (char)std::tolower((unsigned char)name[i]))
            return false;
    return true;
}

char* dup(const std::string& s) {
    char* out = (char*)std::malloc(s.size() + 1);
    if (out)
        std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

// English name for `lang`, or "" when the language is unknown / auto.
std::string resolve_name(const char* lang) {
    if (!lang)
        return "";
    std::string l = lower_trim(lang);
    if (l.empty() || l == "auto")
        return "";
    // English names ("German", "german", "GERMAN").
    for (const auto& e : k_langs)
        if (ieq(l, e.name))
            return e.name;
    // Strip a region subtag: "en-US", "en_GB", "pt-BR", "zh-CN" -> base code.
    const size_t sep = l.find_first_of("-_");
    if (sep != std::string::npos && sep > 0)
        l.resize(sep);
    if (l == "iw") // legacy ISO-639-1 code for Hebrew
        l = "he";
    for (const auto& e : k_langs)
        if (l == e.code)
            return e.name;
    // Outside the model card's list: still pass the spelled-out name when the
    // shared ISO table knows the code (the model may cope, and the user asked
    // for that language explicitly). core_lang::iso_to_english returns its
    // input unchanged for codes it does not know — never send a raw code or an
    // arbitrary string into the prompt (a bare "de" reads as the word "of"),
    // so fall back to the language-agnostic prompt instead.
    const std::string name = core_lang::iso_to_english(l);
    if (name != l)
        return name;
    return "";
}

} // namespace

extern "C" char* lfm3_audio_asr_prompt(const char* lang) {
    const std::string name = resolve_name(lang);
    if (name.empty())
        return dup("Perform ASR.");
    return dup("Perform ASR in " + name + ".");
}
