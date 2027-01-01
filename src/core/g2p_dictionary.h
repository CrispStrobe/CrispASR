// core/g2p_dictionary.h - reads the pronunciation dictionaries of the built-in G2P: "word<TAB>/IPA/, /IPA/" per line.
#pragma once

#include <cstdio>
#include <cstring>
#include <string>

namespace core_g2p_dictionary {

// "(en)tˈiːm(de)": espeak-ng marks words that it reads by the rules of another language. Nobody can say the marks (#169).
inline void strip_language_marks(std::string& ipa) {
    size_t out = 0;
    size_t len = ipa.size();
    for (size_t i = 0; i < len;) {
        if (ipa[i] == '(' && i + 3 < len) {
            size_t j = i + 1;
            size_t alpha_start = j;
            while (j < len && j - alpha_start < 3 && ipa[j] >= 'a' && ipa[j] <= 'z')
                j++;
            if (j - alpha_start >= 2) {
                size_t before_region = j;
                if (j < len && ipa[j] == '-') {
                    j++;
                    size_t reg_start = j;
                    while (j < len && j - reg_start < 4 &&
                           ((ipa[j] >= 'a' && ipa[j] <= 'z') || (ipa[j] >= 'A' && ipa[j] <= 'Z') ||
                            (ipa[j] >= '0' && ipa[j] <= '9')))
                        j++;
                    if (j - reg_start < 2)
                        j = before_region;
                }
                if (j < len && ipa[j] == ')') {
                    j++;
                    if (j < len && ipa[j] == ' ')
                        j++;
                    i = j;
                    continue;
                }
            }
        }
        ipa[out++] = ipa[i++];
    }
    ipa.resize(out);
}

// Also "Ä" to "Þ" and "Œ": German nouns and French words keep them at the start.
inline std::string lower_latin(std::string word) {
    for (size_t i = 0; i < word.size(); i++) {
        char& c = word[i];
        if (c >= 'A' && c <= 'Z')
            c = (char)(c + 32);
        else if ((unsigned char)c == 0xC3 && i + 1 < word.size()) { // "À" to "Þ"
            const unsigned char d = (unsigned char)word[++i];
            if (d >= 0x80 && d <= 0x9E && d != 0x97)
                word[i] = (char)(d + 0x20);
        } else if ((unsigned char)c == 0xC5 && i + 1 < word.size() && (unsigned char)word[i + 1] == 0x92) // "Œ"
            word[++i] = (char)0x93;
    }
    return word;
}

// Adds the words that dict does not have yet, each with its first pronunciation. Returns how many.
template <class Dictionary> int load(Dictionary& dict, const std::string& path) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f)
        return 0;
    char line[1024];
    int count = 0;
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#' || line[0] == '\n')
            continue;
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = 0;
        char* tab = strchr(line, '\t');
        if (!tab)
            continue;
        *tab = 0;
        const std::string word = lower_latin(line);
        if (word.empty() || dict.entries.count(word))
            continue;
        const char* p = tab + 1;
        while (*p == '/' || *p == ' ')
            p++;
        std::string ipa;
        for (; *p && *p != '/' && *p != ','; p++)
            ipa += *p;
        strip_language_marks(ipa);
        while (!ipa.empty() && ipa.back() == ' ')
            ipa.pop_back();
        if (!ipa.empty()) {
            dict.entries[word] = ipa;
            count++;
        }
    }
    fclose(f);
    dict.loaded = dict.loaded || count > 0;
    return count;
}

} // namespace core_g2p_dictionary
