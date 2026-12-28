// core/g2p_letters.h — "EU", "BMW" and "SNCF" letter by letter in German, French and Spanish.
//
// espeak-ng, which wrote the phonemes these voices were trained with, spells a word in capitals when it has at
// most three letters or cannot be pronounced. The built-in rules looked it up in lower case instead and said
// "eu" as "oi" and "usa" as "oosah". Words that are only stressed by capitals ("NIE") and the short names that
// people say as words ("UNO") are listed here. Letter names: `espeak-ng -v <lang> -q --ipa <letter>`.

#pragma once

#include <cstring>
#include <string>

namespace core_g2p_letters {

struct language {
    const char* names[26];
    const char* words; // of up to three letters, between spaces
};

inline const language* find(const std::string& lang) {
    static const language de = {
        {"ˈɑː", "bˈeː", "tsˈeː", "dˈeː", "ˈeː", "ˈɛf", "ɡˈeː", "hˈɑː", "ˈiː",  "jˈɔt", "kˈɑː", "ˈɛl",       "ˈɛm",
         "ˈɛn", "ˈoː",  "pˈeː",  "kˈuː", "ˈɛɾ", "ˈɛs", "tˈeː", "ˈuː",  "fˈaʊ", "vˈeː", "ˈɪks", "ˈʏpsɪlˌɔn", "tsˈɛt"},
        " ab ach alt am amt an arm art auf aus bei bin bis bus da das dax dem den der des dich die dir du ehe ein eis"
        " er es gar gau gib gut hat hau her hin hof ich ihm ihn ihr im in ist ja je los mal man mir mit mut nah neu"
        " nie not nun nur ob oft oh ohr ok ort pin rad ram rat raus rom rot ruf see sei sie sim so tag tat tee tod tor"
        " tot tu tun uhr um una und uno uns uwe vom von vor war was weg weh wem wen wer wie wir wo wut zeh zip zu zug"
        " zum zur "};
    static const language fr = {
        {"ˈa",  "bˈe", "sˈe", "dˈe", "ˈə",  "ˈɛf", "ʒˈe", "ˈaʃ", "ˈi",  "ʒˈi",      "kˈa",  "ˈɛl",    "ˈɛm",
         "ˈɛn", "ˈo",  "pˈe", "kˈy", "ˈɛʁ", "ˈɛs", "tˈe", "ˈy",  "vˈe", "dubləvˈe", "ˈiks", "iɡʁˈɛk", "zˈɛd"},
        " ah ai air ait ami an art as au aux bac bas bon but car ce ces cet ci clé de des dit dix dos du eau eh elu en"
        " es est et eu eut eux fer feu fil fin fis fou gaz ici il ils jeu job jus la les le loi lui ma mal me mer mes"
        " mis moi mon mot mur ne nez ni nom non nos nu nue nul oh ok on ont onu or os ou oui par pas peu peur pin plu"
        " pot pur qu que qui ram riz roi rue sa sac san se sec sel ses si sim six soi sol son sud sur ta tas te tel tes"
        " toi ton tot tu un une va van ver vie vif vin vis voit vos vu vue zep zip "};
    static const language es = {
        {"ˈa",   "bˈe", "θˈe", "dˈe", "ˈe",   "ˈɛfe", "xˈe", "ˈatʃe", "ˈi",   "xˈota",      "kˈa",   "ˈɛle", "ˈɛme",
         "ˈɛne", "ˈo",  "pˈe", "kˈu", "ˈɛɾe", "ˈɛse", "tˈe", "ˈu",    "ˈuβe", "ˌuβeðˈoβle", "ˈɛkis", "ˈi",   "θˈɛta"},
        " ah al ama ana aro aun ave ay bar bus cal casi con da dar de del den di dia dio don dos duo eh el en era es"
        " esa ese eso fe fin fue gas ha han has haz he hoy ida ir iva joe la las le les ley lo los luz mal mar mas me"
        " mes mi mil mio mis muy ni no nos o oh oir oja ojo ok onu os oso oye par pan paz pez pie pin por pan que ram"
        " red rey rio sal san se sea ser si sid sim sin sol son soy su sur sus tal tan te tia tio tos tu un una uno"
        " uso uva va van ve ven ver ves vez via vio voy voz ya yo zip "};
    return lang == "de" ? &de : lang == "fr" ? &fr : lang == "es" ? &es : nullptr;
}

inline bool vowel(char c) {
    return c && std::strchr("AEIOUY", c);
}

// Whether nobody could say the capitals as a word: no vowel, three consonants in a row, or two at the end that
// do not go together (RATP, ISBN; but SPORT).
inline bool unpronounceable(const std::string& w) {
    bool any = false;
    size_t run = 0, longest = 0;
    for (const char c : w) {
        any = any || vowel(c);
        run = vowel(c) ? 0 : run + 1;
        longest = run > longest ? run : longest;
    }
    return !any || longest >= 3 || (run == 2 && !std::strchr("LMNRS", w[w.size() - 2]));
}

// Length of the capitals to spell at the start of `word` ("PCs" -> 2), 0 for a word. `known`: the dictionary
// has it. Not for text that is all in capitals; the caller checks that.
inline size_t spelled_length(const std::string& word, const std::string& lang, bool known) {
    const language* l = find(lang);
    if (!l)
        return 0;
    size_t n = word.size();
    if (n >= 3 && word[n - 1] == 's')
        n--; // plural
    if (n == 0 || n > 6)
        return 0;
    std::string lower;
    for (size_t i = 0; i < n; i++) {
        if (word[i] < 'A' || word[i] > 'Z')
            return 0;
        lower += (char)(word[i] + 32);
    }
    if (n == 1) // "Plan B"; a vowel can be a word, and its name is its sound
        return vowel(word[0]) ? 0 : 1;
    if (n <= 3)
        return std::strstr(l->words, (" " + lower + " ").c_str()) ? 0 : n;
    if (lang == "de" && lower == "adac")
        return n;
    return !known && unpronounceable(word.substr(0, n)) ? n : 0;
}

// The letters' names, the main stress on the last one.
inline std::string spell(const std::string& capitals, const std::string& lang) {
    const language* l = find(lang);
    std::string out;
    for (size_t i = 0; l && i < capitals.size(); i++) {
        std::string name = l->names[capitals[i] - 'A'];
        const size_t stress = name.find("ˈ");
        if (i + 1 < capitals.size() && stress != std::string::npos)
            name.replace(stress, std::strlen("ˈ"), "ˌ");
        out += name;
    }
    return out;
}

// Whether capitals mean something in this text: it has lower case too, or is a single word.
inline bool applies(const std::string& text) {
    for (const char c : text)
        if (c >= 'a' && c <= 'z')
            return true;
    return text.find(' ') == std::string::npos;
}

} // namespace core_g2p_letters
