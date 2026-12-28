// core/spell_out.h: numbers, amounts, units, times and dates as words, for TTS models that take plain text.
//
// Such a model has seen "$3.50" or "12/24/2025" too rarely to read it: CosyVoice 3 said a date in Chinese, Chatterbox
// "three by cent pixed dollars", VibeVoice "kilometer hard" for "km/h". In words, all of them read the same text right.
// Plain English numbers and years they read well as figures, so an English text is only changed where it has more than
// those. In German both CosyVoice 3 and Chatterbox misread years and thousands: there, and in French, Spanish, Italian and
// Portuguese, every number becomes words. Any other language comes back unchanged.
// CRISPASR_TTS_SPELL_OUT=0 hands the text to the model as written.

#pragma once

#include "core/crispasr_env.h"
#include "core/g2p_alnum.h"
#include "core/num2words_de.h"
#include "core/num2words_en.h"
#include "core/num2words_es.h"
#include "core/num2words_fr.h"
#include "core/num2words_it.h"
#include "core/num2words_pt.h"
#include "core/tts_lang.h"
#include "core/written_quantities.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace core_spell_out {

// The end of a tag that starts at `i`, or `i` without one: "[laughs]", "<|endofprompt|>", "<break time="1s">", and the
// "Speaker 1:" that VibeVoice and KugelAudio have in front of what a person says.
inline size_t tag_end(const std::string& t, size_t i) {
    if (t.compare(i, 8, "Speaker ") == 0 && (i == 0 || std::isspace((unsigned char)t[i - 1]))) {
        const size_t colon = t.find_first_not_of("0123456789", i + 8);
        return colon != std::string::npos && colon > i + 8 && t[colon] == ':' ? colon + 1 : i;
    }
    if (t[i] != '[' && t[i] != '<')
        return i;
    const bool opens = i + 1 < t.size() && (t[i] == '[' || std::strchr("|/", t[i + 1]) ||
                                            std::isalpha((unsigned char)t[i + 1])); // not "3 < 5"
    const size_t end = opens ? t.find(t[i] == '[' ? ']' : '>', i) : std::string::npos;
    return end == std::string::npos ? i : end + 1;
}

inline std::string words(const std::string& text, const std::string& lang) {
    std::string t = core_g2p_alnum::split_letters_digits(core_quantities::read(text, lang));
    return lang == "de"   ? core_num2words_de::expand(t)
           : lang == "fr" ? core_num2words_fr::expand(t)
           : lang == "es" ? core_num2words_es::expand(t)
           : lang == "it" ? core_num2words_it::expand(t)
           : lang == "pt" ? core_num2words_pt::expand(t)
                          : core_num2words_en::expand(t);
}

// Does an English text have amounts, units, dates or times, not only plain numbers?
inline bool has_quantities(const std::string& text) {
    return core_quantities::read(text, "en") != core_symbols::read(text, "en");
}

// The language of a text too short for core_tts_lang, by words only one of them has: "Open until 17:45". "" with none,
// with words of two languages, or with one that says it is another language.
inline std::string short_text_language(const std::string& text) {
    static const std::vector<std::pair<std::string, std::vector<std::string>>> table = {
        {"en",
         {"at",    "until", "except", "your",     "our",  "its",   "she",   "if",    "only",   "before", "between",
          "every", "each",  "today",  "tomorrow", "cost", "costs", "price", "hours", "weighs", "speed"}},
        {"de", {"bis",      "uhr",   "vom",    "beim",  "im",    "nur",     "heute",   "gestern",
                "zwischen", "seit",  "kostet", "jede",  "jeden", "jeder",   "unser",   "unsere",
                "mein",     "bitte", "etwa",   "wiegt", "preis", "stunden", "geöffnet"}},
        {"fr",
         {"jusqu", "chez", "depuis", "heures", "coûte", "coûtent", "seulement", "aujourd", "demain", "votre", "notre",
          "ouvert", "environ", "pèse", "chaque", "au", "nous"}},
        {"es",
         {"hasta", "cuesta", "cuestan", "hoy", "mañana", "ayer", "precio", "nuestro", "nuestra", "abierto", "unos",
          "reunión", "el"}},
        {"it", {"che",    "gli",    "della",  "sono",   "è",    "più",  "fino",   "alle",  "dalle",  "ore",    "oggi",
                "domani", "aperto", "prezzo", "nostro", "mese", "mesi", "giorni", "metri", "minuti", "nostra", "ogni"}},
        {"pt",
         {"uma", "ao", "às", "até", "não", "é", "hoje", "amanhã", "ontem", "preço", "nosso", "nossa", "aberto", "horas",
          "custam", "custa", "mês", "são"}},
        {"",
         {"og", "det", "af", "til", "som", "att", "och", "het", "een", "niet", "voor", "tot", "się", "jest", "od",
          "bir"}},
    };
    std::string found;
    std::vector<std::string> words = core_tts_lang::words_lower(text);
    for (const auto& row : table) {
        for (const std::string& w : row.second) {
            if (std::find(words.begin(), words.end(), w) == words.end())
                continue;
            if (row.first.empty() || (!found.empty() && found != row.first))
                return "";
            found = row.first;
        }
    }
    return found;
}

// The language of the words decides, `lang` ("en", "de-DE", "auto", "") only where they do not tell.
inline std::string language(const std::string& text, const std::string& lang) {
    std::string found = core_tts_lang::script_language(text);
    if (found.empty())
        found = core_tts_lang::latin_language(text, 2);
    if (found.empty())
        found = core_tts_lang::norm(lang);
    return found.empty() ? short_text_language(text) : found;
}

inline std::string apply(const std::string& text, const std::string& lang) {
    if (text.find_first_of("0123456789") == std::string::npos)
        return text;
    const char* off = crispasr_env::get("CRISPASR_TTS_SPELL_OUT");
    if (off && off[0] == '0')
        return text;

    std::string plain; // without the tags, whose words may be in another language
    for (size_t i = 0; i < text.size();) {
        const size_t end = tag_end(text, i);
        if (end == i)
            plain += text[i++];
        i = end > i ? end : i;
    }
    const std::string l = language(plain, lang);
    if (l != "en" && l != "de" && l != "fr" && l != "es" && l != "it" && l != "pt")
        return text;

    if (l == "en" && !has_quantities(plain))
        return text;

    std::string out, part;
    auto flush = [&] {
        out += part.find_first_of("0123456789") == std::string::npos ? part : words(part, l);
        part.clear();
    };
    for (size_t i = 0; i < text.size();) {
        const size_t end = tag_end(text, i);
        if (end == i) {
            part += text[i++];
            continue;
        }
        flush();
        out += text.substr(i, end - i);
        i = end;
    }
    flush();
    return out;
}

} // namespace core_spell_out
