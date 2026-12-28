// core/g2p_fr.h — French grapheme-to-phoneme (text → IPA).
//
// Rule-based French G2P. French orthography is fairly regular for
// reading (more predictable than English, less than German/Spanish).
// Main challenges: silent final consonants, nasal vowels, liaison.
//
// Covers standard metropolitan French pronunciation.

#pragma once

#include "core/g2p_sentence_forms.h"
#include "core/g2p_letters.h"
#include "core/num2words_fr.h" // #316: spell digits out before phonemizing
#include "core/g2p_alnum.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace g2p_fr {

// ── Dictionary ──────────────────────────────────────────────────────

struct dictionary {
    std::map<std::string, std::string> entries; // word → IPA
    bool loaded = false;
};

// Load open-dict-data format: "word\t/IPA1/, /IPA2/\n"
inline int load_ipa_dict_file(dictionary& dict, const std::string& path) {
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
        std::string word = line;
        for (auto& c : word)
            c = (char)tolower((unsigned char)c);
        if (dict.entries.count(word))
            continue;
        char* ipa_start = tab + 1;
        while (*ipa_start == '/' || *ipa_start == ' ')
            ipa_start++;
        std::string ipa;
        for (char* p = ipa_start; *p && *p != '/' && *p != ','; p++)
            ipa += *p;
        while (!ipa.empty() && (ipa.back() == ' ' || ipa.back() == '/'))
            ipa.pop_back();
        if (!ipa.empty() && !word.empty()) {
            dict.entries[word] = ipa;
            count++;
        }
    }
    fclose(f);
    dict.loaded = count > 0;
    return count;
}

// ── Rule-based French G2P ───────────────────────────────────────────

inline std::string lts_word_to_ipa(const std::string& word) {
    std::string ipa;
    std::string w;
    for (char c : word)
        w += (char)tolower((unsigned char)c);
    int len = (int)w.size();

    for (int i = 0; i < len;) {
        auto at = [&](int offset) -> char {
            int idx = i + offset;
            return (idx >= 0 && idx < len) ? w[idx] : 0;
        };
        // UTF-8 helper: check for 2-byte accented chars (C3 xx)
        auto is_utf8_2 = [&](int offset, unsigned char byte2) -> bool {
            int idx = i + offset;
            return (idx + 1 < len && (unsigned char)w[idx] == 0xC3 && (unsigned char)w[idx + 1] == byte2);
        };
        (void)is_utf8_2;
        char c = at(0), c1 = at(1), c2 = at(2), c3 = at(3);

        // --- 4-char ---
        if (c == 't' && c1 == 'i' && c2 == 'o' && c3 == 'n') {
            // -tion → sjɔ̃ (before end or consonant)
            if (i + 4 == len || (i + 4 < len && !strchr("aeiouy", at(4)))) {
                ipa += "sj\xC9\x94\xCC\x83";
                i += 4;
                continue; // sjɔ̃
            }
        }

        // --- 3-char ---
        if (c == 'e' && c1 == 'a' && c2 == 'u') {
            ipa += "o";
            i += 3;
            continue;
        } // eau → o
        if (c == 'o' && c1 == 'u' && c2 == 'i') {
            ipa += "wi";
            i += 3;
            continue;
        } // oui → wi
        if (c == 'a' && c1 == 'i' && c2 == 'n') {
            if (i + 3 == len || (at(3) != 'e' && !strchr("aeiouy", at(3)))) {
                ipa += "\xC9\x9B\xCC\x83";
                i += 3;
                continue; // ain → ɛ̃
            }
        }
        if (c == 'e' && c1 == 'i' && c2 == 'n') {
            if (i + 3 == len || !strchr("aeiouy", at(3))) {
                ipa += "\xC9\x9B\xCC\x83";
                i += 3;
                continue; // ein → ɛ̃
            }
        }
        if (c == 'o' && c1 == 'i' && c2 == 'n') {
            if (i + 3 == len || !strchr("aeiouy", at(3))) {
                ipa += "w\xC9\x9B\xCC\x83";
                i += 3;
                continue; // oin → wɛ̃
            }
        }

        // --- 2-char ---
        if (c == 'c' && c1 == 'h') {
            ipa += "\xCA\x83";
            i += 2;
            continue;
        } // ch → ʃ
        if (c == 'p' && c1 == 'h') {
            ipa += "f";
            i += 2;
            continue;
        }
        if (c == 'g' && c1 == 'n') {
            ipa += "\xC9\xB2";
            i += 2;
            continue;
        } // gn → ɲ
        if (c == 'q' && c1 == 'u') {
            ipa += "k";
            i += 2;
            continue;
        }
        if (c == 'g' && c1 == 'u') {
            if (i + 2 < len && strchr("eiy", at(2))) {
                ipa += "\xC9\xA1";
                i += 2;
                continue;
            } // gu+e/i → ɡ
        }
        if (c == 'o' && c1 == 'u') {
            ipa += "u";
            i += 2;
            continue;
        }
        if (c == 'o' && c1 == 'i') {
            ipa += "wa";
            i += 2;
            continue;
        } // oi → wa
        if (c == 'a' && c1 == 'u') {
            ipa += "o";
            i += 2;
            continue;
        } // au → o
        if (c == 'a' && c1 == 'i') {
            ipa += "\xC9\x9B";
            i += 2;
            continue;
        } // ai → ɛ
        if (c == 'e' && c1 == 'i') {
            ipa += "\xC9\x9B";
            i += 2;
            continue;
        } // ei → ɛ
        if (c == 'e' && c1 == 'u') {
            ipa += "\xC3\xB8";
            i += 2;
            continue;
        } // eu → ø
        if (c == 'a' && c1 == 'n') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x91\xCC\x83";
                i += 2;
                continue; // an → ɑ̃
            }
        }
        if (c == 'e' && c1 == 'n') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x91\xCC\x83";
                i += 2;
                continue; // en → ɑ̃
            }
        }
        if (c == 'e' && c1 == 'm') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x91\xCC\x83";
                i += 2;
                continue; // em → ɑ̃
            }
        }
        if (c == 'a' && c1 == 'm') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x91\xCC\x83";
                i += 2;
                continue; // am → ɑ̃
            }
        }
        if (c == 'o' && c1 == 'n') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x94\xCC\x83";
                i += 2;
                continue; // on → ɔ̃
            }
        }
        if (c == 'o' && c1 == 'm') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x94\xCC\x83";
                i += 2;
                continue; // om → ɔ̃
            }
        }
        if (c == 'i' && c1 == 'n') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x9B\xCC\x83";
                i += 2;
                continue; // in → ɛ̃
            }
        }
        if (c == 'i' && c1 == 'm') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC9\x9B\xCC\x83";
                i += 2;
                continue; // im → ɛ̃
            }
        }
        if (c == 'u' && c1 == 'n') {
            if (i + 2 == len || !strchr("aeiouy", at(2))) {
                ipa += "\xC5\x93\xCC\x83";
                i += 2;
                continue; // un → œ̃
            }
        }
        if (c == 'l' && c1 == 'l') {
            // ill → j (after vowel)
            ipa += "l";
            i += 2;
            continue;
        }
        if (c == 's' && c1 == 's') {
            ipa += "s";
            i += 2;
            continue;
        }
        if (c == 't' && c1 == 't') {
            ipa += "t";
            i += 2;
            continue;
        }
        if (c == 'n' && c1 == 'n') {
            ipa += "n";
            i += 2;
            continue;
        }
        if (c == 'r' && c1 == 'r') {
            ipa += "\xCA\x81";
            i += 2;
            continue;
        } // rr → ʁ
        if (c == 'c' && c1 == 'c') {
            ipa += "ks";
            i += 2;
            continue;
        }

        // é = C3 A9
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xA9) {
            ipa += "e";
            i += 2;
            continue;
        }
        // è = C3 A8
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xA8) {
            ipa += "\xC9\x9B";
            i += 2;
            continue;
        }
        // ê = C3 AA
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xAA) {
            ipa += "\xC9\x9B";
            i += 2;
            continue;
        }
        // ë = C3 AB
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xAB) {
            ipa += "\xC9\x9B";
            i += 2;
            continue;
        }
        // à = C3 A0
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xA0) {
            ipa += "a";
            i += 2;
            continue;
        }
        // â = C3 A2
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xA2) {
            ipa += "\xC9\x91";
            i += 2;
            continue;
        } // ɑ
        // ù = C3 B9
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xB9) {
            ipa += "y";
            i += 2;
            continue;
        }
        // û = C3 BB
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xBB) {
            ipa += "y";
            i += 2;
            continue;
        }
        // ô = C3 B4
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xB4) {
            ipa += "o";
            i += 2;
            continue;
        }
        // î = C3 AE
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xAE) {
            ipa += "i";
            i += 2;
            continue;
        }
        // ç = C3 A7
        if ((unsigned char)c == 0xC3 && (unsigned char)c1 == 0xA7) {
            ipa += "s";
            i += 2;
            continue;
        }

        // --- Silent final consonants ---
        if (i == len - 1 && (c == 's' || c == 't' || c == 'd' || c == 'x' || c == 'z' || c == 'p' || c == 'g')) {
            i++;
            continue; // silent
        }

        // Final -e is mute (schwa dropped in most positions)
        if (c == 'e' && i == len - 1) {
            i++;
            continue;
        }
        // Final -es is silent
        if (c == 'e' && c1 == 's' && i + 2 == len) {
            i += 2;
            continue;
        }
        // Final -ent (3rd person plural) is silent
        if (c == 'e' && c1 == 'n' && c2 == 't' && i + 3 == len) {
            i += 3;
            continue;
        }

        // --- Single characters ---
        if (c == 'a') {
            ipa += "a";
            i++;
            continue;
        }
        if (c == 'b') {
            ipa += "b";
            i++;
            continue;
        }
        if (c == 'c') {
            if (c1 == 'e' || c1 == 'i' || c1 == 'y') {
                ipa += "s";
                i++;
                continue;
            }
            ipa += "k";
            i++;
            continue;
        }
        if (c == 'd') {
            ipa += "d";
            i++;
            continue;
        }
        if (c == 'e') {
            ipa += "\xC9\x99";
            i++;
            continue;
        } // schwa ə
        if (c == 'f') {
            ipa += "f";
            i++;
            continue;
        }
        if (c == 'g') {
            if (c1 == 'e' || c1 == 'i' || c1 == 'y') {
                ipa += "\xCA\x92";
                i++;
                continue;
            } // ʒ
            ipa += "\xC9\xA1";
            i++;
            continue; // ɡ
        }
        if (c == 'h') {
            i++;
            continue;
        } // always silent in French
        if (c == 'i') {
            ipa += "i";
            i++;
            continue;
        }
        if (c == 'j') {
            ipa += "\xCA\x92";
            i++;
            continue;
        } // ʒ
        if (c == 'k') {
            ipa += "k";
            i++;
            continue;
        }
        if (c == 'l') {
            ipa += "l";
            i++;
            continue;
        }
        if (c == 'm') {
            ipa += "m";
            i++;
            continue;
        }
        if (c == 'n') {
            ipa += "n";
            i++;
            continue;
        }
        if (c == 'o') {
            ipa += "\xC9\x94";
            i++;
            continue;
        } // ɔ
        if (c == 'p') {
            ipa += "p";
            i++;
            continue;
        }
        if (c == 'r') {
            ipa += "\xCA\x81";
            i++;
            continue;
        } // ʁ
        if (c == 's') {
            // s between vowels → z
            if (i > 0 && i + 1 < len) {
                char prev = w[i - 1];
                if (strchr("aeiouy", prev) && strchr("aeiouy", c1)) {
                    ipa += "z";
                    i++;
                    continue;
                }
            }
            ipa += "s";
            i++;
            continue;
        }
        if (c == 't') {
            ipa += "t";
            i++;
            continue;
        }
        if (c == 'u') {
            ipa += "y";
            i++;
            continue;
        } // French u → y
        if (c == 'v') {
            ipa += "v";
            i++;
            continue;
        }
        if (c == 'w') {
            ipa += "w";
            i++;
            continue;
        }
        if (c == 'x') {
            ipa += "ks";
            i++;
            continue;
        }
        if (c == 'y') {
            ipa += "i";
            i++;
            continue;
        }
        if (c == 'z') {
            ipa += "z";
            i++;
            continue;
        }

        i++; // skip unknown
    }
    return ipa;
}

// ── Context ─────────────────────────────────────────────────────────

struct context {
    dictionary dict;

    // #316 round 2: carry punctuation through into the phoneme string. Kokoro's
    // 178-symbol vocabulary contains `,.;:!?…—"«»“”` — they are how the model
    // knows to pause, and dropping them delivers a paragraph in one breath.
    // English proved it (misaki emits them and we did not); this is the same
    // defect in the same shape. Off by default, the caller sets it. See
    // g2p_en::style.
    bool emit_punctuation = false;

    // Read frequent words as espeak-ng does inside a sentence, see core/g2p_sentence_forms.h.
    bool sentence_forms = false;
};

inline std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (size_t i = 0; i < text.size(); i++) {
        char c = text[i];
        if (c == ' ' || c == '/' || c == ',' || c == '.' || c == '!' || c == '?' || c == ';' || c == ':' || c == '-' ||
            c == '\n' || c == '"' || c == '(' || c == ')' || c == '[' || c == ']' || c == '\'') {
            if (!cur.empty()) {
                tokens.push_back(cur);
                cur.clear();
            }
            if (c != ' ' && c != '/')
                tokens.push_back(std::string(1, c));
        } else {
            cur += c;
        }
    }
    if (!cur.empty())
        tokens.push_back(cur);
    return tokens;
}

inline std::string to_lower_latin(std::string word) {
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

inline std::string word_to_ipa(const context& ctx, const std::string& word) {
    const std::string lower = to_lower_latin(word);
    if (ctx.dict.loaded) {
        auto it = ctx.dict.entries.find(lower);
        if (it != ctx.dict.entries.end())
            return it->second;
    }
    return lts_word_to_ipa(lower);
}

// What is left of "le", "de", "que" ... before an apostrophe, nullptr for other words.
inline const char* elided(const std::string& lower) {
    static const std::map<std::string, const char*> t = {
        {"l", "l"},          {"d", "d"},          {"j", "ʒ"},        {"m", "m"},  {"t", "t"},
        {"s", "s"},          {"n", "n"},          {"c", "s"},        {"qu", "k"}, {"jusqu", "ʒysk"},
        {"lorsqu", "lɔʁsk"}, {"puisqu", "pyisk"}, {"quelqu", "kɛlk"}};
    const auto it = t.find(lower);
    return it == t.end() ? nullptr : it->second;
}

inline std::string text_to_ipa(const context& ctx, const std::string& text) {
    // #316: spell numbers out FIRST. Digits are in no pronunciation dictionary
    // and no letter-to-sound rule, so a numeric token phonemized to the EMPTY
    // string and vanished from the audio. Must run before tokenize(), which
    // splits on ',' and '.' — the decimal mark and thousands separator.
    auto words = tokenize(core_num2words_fr::expand(core_g2p_alnum::split_letters_digits(text)));
    // A mark that the consumer wants goes flush against the word before it and
    // is followed by a space, the way misaki emits English. A mark it does not
    // want still separates its neighbours — with ONE space, not the two the old
    // loop produced around every comma. `-` is a separator only: it is in no
    // TTS vocabulary here.
    const bool capitals = core_g2p_letters::applies(text);
    std::vector<std::string> parts(words.size()); // pronunciations, none for marks
    std::vector<bool> is_mark(words.size());
    std::vector<std::string> prefix(words.size());
    for (size_t n = 0; n < words.size(); n++) {
        const std::string& w = words[n];
        is_mark[n] = w.size() == 1 && strchr(",.!?;:-\"()[]'", w[0]) != nullptr;
        if (is_mark[n])
            continue;
        // "SNCF", "UE": letter by letter; the s of a plural is silent
        std::string& ph = parts[n];
        // "C'est" is not the letter C.
        if (capitals && !(w.size() == 1 && n + 1 < words.size() && words[n + 1] == "'")) {
            const bool known = ctx.dict.loaded && ctx.dict.entries.count(to_lower_latin(w)) > 0;
            const size_t len = core_g2p_letters::spelled_length(w, "fr", known);
            if (len > 0)
                ph = core_g2p_letters::spell(w.substr(0, len), "fr");
        }
        if (ph.empty())
            ph = word_to_ipa(ctx, w);
    }
    if (ctx.sentence_forms) {
        // "d'une", "c'est": the letter before the apostrophe is the start of the next word.
        for (size_t n = 0; n + 2 < words.size(); n++) {
            if (words[n + 1] != "'" || is_mark[n] || is_mark[n + 2])
                continue;
            const std::string whole = to_lower_latin(words[n] + "'" + words[n + 2]);
            const auto known = ctx.dict.entries.find(whole); // "aujourd'hui"
            const char* const start = elided(to_lower_latin(words[n]));
            const bool frequent = core_g2p_sentence::fr().count(to_lower_latin(words[n + 2])) > 0;
            if (known != ctx.dict.entries.end() && !(start && frequent)) {
                parts[n + 2] = known->second;
                words[n + 2] = whole;
            } else if (start)
                prefix[n + 2] = start;
            else
                continue;
            parts[n].clear();
            is_mark[n + 1] = false; // no space, no mark
        }
    }
    if (ctx.sentence_forms) {
        std::vector<std::string> lower;
        for (const auto& w : words)
            lower.push_back(to_lower_latin(w));
        core_g2p_sentence::apply(core_g2p_sentence::fr(), lower, is_mark, parts, prefix);
    }

    std::string ipa;
    bool pending_space = false;
    for (size_t n = 0; n < words.size(); n++) {
        const std::string& w = words[n];
        if (is_mark[n] && (!ctx.emit_punctuation || w[0] == '-' || w[0] == '\'')) {
            if (!ipa.empty())
                pending_space = true;
            continue;
        }
        if (is_mark[n]) {
            ipa += w; // attaches to the word before it
            pending_space = true;
            continue;
        }
        if (parts[n].empty())
            continue;
        if (!ipa.empty() && (pending_space || ipa.back() != ' '))
            ipa += ' ';
        pending_space = false;
        ipa += prefix[n] + parts[n];
    }
    return ipa;
}

} // namespace g2p_fr
