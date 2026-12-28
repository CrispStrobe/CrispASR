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
#include "core/num2words_ru.h"
#include "core/tts_lang.h"
#include "core/written_quantities.h"
#include "core/written_quantities_ru.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>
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
    if (lang == "ru")
        return core_num2words_ru::expand(core_g2p_alnum::split_letters_digits(core_quantities_ru::read(text)));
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
        {"en", {"at",      "until", "except",  "your",  "our",      "its",   "she",   "if",    "only",   "before",
                "between", "every", "each",    "today", "tomorrow", "cost",  "costs", "price", "hours",  "weighs",
                "speed",   "their", "people",  "after", "said",     "these", "into",  "while", "during", "two",
                "very",    "them",  "because", "years", "should",   "then",  "since", "three", "now",    "high",
                "could",   "know",  "right",   "how",   "great",    "near"}},
        {"de", {"bis",    "uhr",     "vom",      "beim",    "im",    "nur",    "heute", "gestern", "zwischen", "seit",
                "kostet", "jede",    "jeden",    "jeder",   "unser", "unsere", "mein",  "bitte",   "etwa",     "wiegt",
                "preis",  "stunden", "geöffnet", "zu",      "dass",  "wurde",  "einer", "bei",     "einen",    "können",
                "ihre",   "während", "keine",    "sollten", "zeit",  "gegen",  "zwei",  "oft",     "ohne",     "jahr",
                "jahre",  "stadt",   "ab",       "unter",   "erste", "drei",   "neue"}},
        {"fr",
         {"jusqu",  "chez",   "depuis",  "heures",    "coûte",  "coûtent", "seulement", "aujourd", "demain",  "votre",
          "notre",  "ouvert", "environ", "pèse",      "chaque", "au",      "nous",      "comme",   "ces",     "même",
          "fait",   "était",  "été",     "personnes", "où",     "pendant", "vers",      "moins",   "avant",   "selon",
          "années", "contre", "près",    "plusieurs", "trois",  "deux",    "jour",      "mois",    "toujours"}},
        {"es", {"hasta",   "cuesta", "cuestan", "hoy",   "mañana",  "ayer",   "precio", "nuestro",  "nuestra",
                "abierto", "unos",   "reunión", "el",    "puede",   "pueden", "fue",    "personas", "años",
                "año",     "donde",  "luego",   "hacia", "después", "ciudad", "hace",   "noche",    "según"}},
        {"it",
         {"che",    "gli",    "della",  "sono",   "è",       "più",     "fino",    "alle",  "dalle",  "ore",    "oggi",
          "domani", "aperto", "prezzo", "nostro", "mese",    "mesi",    "giorni",  "metri", "minuti", "nostra", "ogni",
          "dell",   "delle",  "dal",    "può",    "possono", "persone", "secondo", "dopo",  "dalla",  "città",  "anni",
          "questa", "sulla",  "nell",   "senza",  "ancora",  "molti",   "oltre",   "nelle", "tutti",  "già"}},
        {"pt",
         {"uma",    "ao",    "às",     "até",   "não", "é",     "hoje",  "amanhã",  "ontem", "preço", "nosso", "nossa",
          "aberto", "horas", "custam", "custa", "mês", "são",   "você",  "pessoas", "foram", "sem",   "pela",  "após",
          "depois", "há",    "muitos", "ainda", "têm", "vezes", "então", "milhões", "três",  "dias",  "dois"}},
        {"",
         {"og", "det", "af", "til", "som", "att", "och", "het", "een", "niet", "voor", "tot", "się", "jest", "od",
          "bir"}},
    };
    std::string found;
    std::vector<std::string> words = core_tts_lang::words_lower(text);
    // "L'auto pesa 1.250 kg e va a 120 km/h": French has "et" and Catalan "i".
    const auto has = [&](const char* w) { return std::find(words.begin(), words.end(), w) != words.end(); };
    if (has("e") && (text.find("l'") != std::string::npos || text.find("L'") != std::string::npos ||
                     text.find("l’") != std::string::npos || text.find("L’") != std::string::npos))
        found = "it";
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

// Is a text in Cyrillic letters Russian? 1: it has a letter or word that the others hardly have. -1: it has one that
// Russian does not have. 0: it does not tell ("В 14:30").
inline int russian(const std::string& text) {
    for (const char* other :
         {"і", "ї", "є", "ґ", "ј", "љ", "њ", "ђ", "ћ", "џ", "ѓ", "ќ", "ѕ", "ў", "ә", "ғ", "қ", "ң", "ө",
          "ұ", "ү", "һ", "ӯ", "ҳ", "ҷ", "ӣ", "І", "Ї", "Є", "Ґ", "Ј", "Ў", "Ә", "Қ", "Ө", "Ү", "Ҳ", "Ҷ"})
        if (text.find(other) != std::string::npos)
            return -1;
    const std::vector<std::string> found = core_tts_lang::words_lower(text);
    const auto any = [&](std::initializer_list<const char*> words) {
        for (const char* w : words)
            if (std::find(found.begin(), found.end(), w) != found.end())
                return true;
        return false;
    };
    if (any({"е",   "се",   "са",  "си",    "ще",   "съм",    "това",   "като", "които", "който", "която", "той",
             "тя",  "беше", "във", "със",   "през", "година", "години", "сум",  "што",   "ги",    "жана",  "менен",
             "бир", "деп",  "нь",  "байна", "бол",  "болон",  "гэж",    "ва",   "дар",   "аз"}))
        return -1;
    for (const char* letter : {"ы", "э", "ё", "Э"})
        if (text.find(letter) != std::string::npos)
            return 1;
    if (text.find("ъ") != std::string::npos) // hardly a word in Russian
        return 0;
    for (const std::string& w : found) // "приходит", "новое": endings that the others hardly have
        for (const char* ending : {"ит", "ут", "ют", "тся", "ая", "ую", "ое", "ее", "его", "ть"})
            if (w.size() >= 10 && w.compare(w.size() - std::strlen(ending), std::string::npos, ending) == 0)
                return 1;
    return any({"что",     "он",   "это",  "был",     "было",  "его",   "для",  "чтобы", "стоит", "весит",
                "также",   "году", "года", "только",  "после", "можно", "из",   "месяц", "часов", "рублей",
                "открыто", "но",   "лет",  "человек", "цена",  "или",   "к",    "у",     "со",    "от",
                "она",     "они",  "как",  "так",     "есть",  "уже",   "более"})
               ? 1
               : 0;
}

// Is a text in Latin letters in a language that has no words here, "și", "och", "això"? Romanian passes for French
// otherwise, Danish for German, and would get its numbers in that language.
inline bool other_latin_language(const std::string& text) {
    static const std::vector<std::string> words = {
        "els",     "és",     "amb",   "més",    "dels",   "són",    "aquest", "aquesta", "això",    "també",
        "després", "perquè", "quan",  "molt",
        "seva", // Catalan
        "unha",    "máis",   "tamén", "dun",    "dunha",  "súa",    "coa",    "aínda",   "persoas", "ata",
        "despois", // Galician
        "og",      "det",    "af",    "til",    "på",     "ikke",   "eller",  "fra",     "være",    "blev",
        "ble",     "jeg",    "også",  "hvor",   "som",    "mellem", "efter",  "etter",   "ved", // Danish, Norwegian
        "och",     "att",    "är",    "för",    "från",   "inte",   "ett",    "efter",   "när",     "till", // Swedish
        "în",      "și",     "şi",    "cu",     "pentru", "din",    "să",     "că",      "sunt",    "sau",
        "după",    "fost",   "este",  "lună",                                                                // Romanian
        "bir",     "için",   "bu",    "daha",   "olarak", "çok",    "veya",   "ile",     "ve",      "sonra", // Turkish
        "že",      "které",  "jako",  "jsou",   "může",   "být",    "jsem",   "nebo",    "ale",     "ktoré",
        "ako",     "sú",     "alebo",                                                          // Czech, Slovak
        "koji",    "što",    "koje",  "nije",   "kao",    "nakon",  "koja",   "može",    "iz", // Croatian
        "és",      "hogy",   "egy",   "vagy",   "nem",    "meg",                               // Hungarian
        "tai",     "ovat",   "että",  "oli",    "ja",     "mutta",  "kuin",   "joka",          // Finnish
        "yang",    "untuk",  "dari",  "dengan", "tidak",  "dalam",  "atau",   "adalah",        // Indonesian
        "và",      "có",     "của",   "được",   "các",    "là",                                // Vietnamese
    };
    static const char* letters[] = {"ă", "ș", "ț", "ş", "ţ", "ğ", "ı", "å", "ø", "č", "š", "ž",
                                    "ř", "ě", "ů", "ő", "ű", "đ", "ơ", "ư", "ạ", "ấ", "ế", "ộ",
                                    "ľ", "ť", "ď", "Ș", "Ț", "Å", "Ø", "Č", "Š", "Ž"};
    const std::vector<std::string> found = core_tts_lang::words_lower(text);
    size_t signs = 0;
    for (const std::string& w : found)
        signs += std::find(words.begin(), words.end(), w) != words.end() ||
                 std::any_of(std::begin(letters), std::end(letters),
                             [&](const char* l) { return w.find(l) != std::string::npos; });
    return signs > 1 || (signs == 1 && found.size() < 8); // one name in a long sentence does not count
}

// The language of the words decides, `lang` ("en", "de-DE", "auto", "") only where they do not tell.
inline std::string language(const std::string& text, const std::string& lang) {
    std::string found = core_tts_lang::script_language(text);
    if (found == "ru") { // or another language with Cyrillic letters
        const std::string named = core_tts_lang::norm(lang);
        for (const char* other : {"uk", "be", "bg", "sr", "mk", "kk", "ky", "mn", "tg", "tt"})
            if (named == other)
                return named;
        const int known = russian(text);
        if (known < 1)
            return named == "ru" && known < 0 ? "" : named;
    }
    if (found.empty()) {
        const std::string named = core_tts_lang::norm(lang);
        for (const char* other : {"ro", "da", "sv", "no", "nb", "nn", "ca", "gl", "tr", "cs", "sk", "hr", "sl", "bs",
                                  "hu", "fi", "et", "lv", "lt", "id", "ms", "vi", "is", "eu", "af", "sw", "tl", "sq"})
            if (named == other)
                return named;
        if (other_latin_language(text))
            return "";
        found = core_tts_lang::latin_language(text, 2);
    }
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
    if (l != "en" && l != "de" && l != "fr" && l != "es" && l != "it" && l != "pt" && l != "ru")
        return text;

    if (l == "en" && !has_quantities(plain))
        return text;
    // Bare Russian numbers stay: their case is the model's to know.
    const auto spoken = [&](const std::string& part) {
        return l == "ru" ? core_quantities_ru::read(part) : words(part, l);
    };

    std::string out, part;
    auto flush = [&] {
        out += part.find_first_of("0123456789") == std::string::npos ? part : spoken(part);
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

// A text for espeak-ng, whose voice names the language ("de", "en-us"). It knows numbers but reads "25 m²" as "25 m two",
// "$3.50" as "dollar three point five zero", 1987 as "nineteen hundred and eighty seven" and "06.01.2026" with the points. Without *markup*, too, in any language.
inline std::string for_espeak(const std::string& text, const std::string& voice) {
    const std::string plain = core_symbols::without_markup(text);
    const std::string l = voice.size() == 2 || (voice.size() > 2 && voice[2] == '-') ? voice.substr(0, 2) : "";
    const char* off = crispasr_env::get("CRISPASR_TTS_SPELL_OUT");
    if ((off && off[0] == '0') || plain.find_first_of("0123456789") == std::string::npos)
        return plain;
    if (l == "ru")
        return core_quantities_ru::read(plain);
    return l == "en" || l == "de" || l == "fr" || l == "es" || l == "it" || l == "pt" ? words(plain, l) : plain;
}

} // namespace core_spell_out
