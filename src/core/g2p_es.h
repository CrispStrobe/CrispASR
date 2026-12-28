// core/g2p_es.h — Spanish grapheme-to-phoneme (text → IPA).
//
// Spanish has nearly phonemic orthography — rules are very accurate
// (~98% for native words). Latin American seseo (c/z → s) by default.
// Main features: b/d/g allophonic lenition, ñ, ll→ʝ (yeísmo),
// ch→tʃ, silent h, stress rules.

#pragma once

#include "core/g2p_sentence_forms.h"
#include "core/g2p_letters.h"
#include "core/num2words_es.h" // #316: spell digits out before phonemizing
#include "core/g2p_alnum.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace g2p_es {

struct dictionary {
    std::map<std::string, std::string> entries;
    bool loaded = false;
};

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

// ── Rule-based Spanish G2P ──────────────────────────────────────────

inline std::string lts_word_to_ipa(const std::string& word) {
    std::string ipa;
    std::string w;
    for (size_t i = 0; i < word.size(); i++) {
        unsigned char c = (unsigned char)word[i];
        // Lowercase ASCII
        if (c >= 'A' && c <= 'Z')
            w += (char)(c + 32);
        // Lowercase accented (C3 xx range)
        else if (c == 0xC3 && i + 1 < word.size()) {
            unsigned char c2 = (unsigned char)word[i + 1];
            // Á→á, É→é, Í→í, Ó→ó, Ú→ú, Ñ→ñ, Ü→ü
            if (c2 >= 0x80 && c2 <= 0x9E) {
                w += (char)c;
                w += (char)(c2 + 0x20);
                i++;
            } else {
                w += word[i];
            }
        } else
            w += word[i];
    }
    int len = (int)w.size();

    // Helper: check if position i is at a vowel
    auto is_vowel = [](char c) -> bool { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u'; };
    // Check if previous char was a vowel (for lenition)
    auto prev_vowel = [&](int pos) -> bool { return pos > 0 && is_vowel(w[pos - 1]); };
    (void)prev_vowel;
    // Check if word-initial or after nasal (for stop vs fricative)
    auto is_stop_context = [&](int pos) -> bool {
        if (pos == 0)
            return true;
        char prev = w[pos - 1];
        return prev == 'n' || prev == 'm' || prev == 'l';
    };

    for (int i = 0; i < len;) {
        auto at = [&](int offset) -> char {
            int idx = i + offset;
            return (idx >= 0 && idx < len) ? w[idx] : 0;
        };
        char c = at(0), c1 = at(1), c2 = at(2);

        // UTF-8 2-byte sequences (C3 xx)
        if ((unsigned char)c == 0xC3 && i + 1 < len) {
            unsigned char c2b = (unsigned char)w[i + 1];
            // ñ = C3 B1
            if (c2b == 0xB1) {
                ipa += "\xC9\xB2";
                i += 2;
                continue;
            } // ɲ
            // á = C3 A1
            if (c2b == 0xA1) {
                ipa += "a";
                i += 2;
                continue;
            }
            // é = C3 A9
            if (c2b == 0xA9) {
                ipa += "e";
                i += 2;
                continue;
            }
            // í = C3 AD
            if (c2b == 0xAD) {
                ipa += "i";
                i += 2;
                continue;
            }
            // ó = C3 B3
            if (c2b == 0xB3) {
                ipa += "o";
                i += 2;
                continue;
            }
            // ú = C3 BA
            if (c2b == 0xBA) {
                ipa += "u";
                i += 2;
                continue;
            }
            // ü = C3 BC
            if (c2b == 0xBC) {
                ipa += "w";
                i += 2;
                continue;
            }
            i += 2;
            continue; // skip unknown accented
        }

        // --- Multi-char ---
        if (c == 'c' && c1 == 'h') {
            ipa += "t\xCA\x83";
            i += 2;
            continue;
        } // ch → tʃ
        if (c == 'l' && c1 == 'l') {
            ipa += "\xCA\x9D";
            i += 2;
            continue;
        } // ll → ʝ (yeísmo)
        if (c == 'r' && c1 == 'r') {
            ipa += "r";
            i += 2;
            continue;
        } // rr → r (trill)
        if (c == 'q' && c1 == 'u') {
            ipa += "k";
            i += 2;
            continue;
        }
        if (c == 'g' && c1 == 'u') {
            // gu before e/i: silent u
            if (c2 == 'e' || c2 == 'i') {
                if (is_stop_context(i))
                    ipa += "\xC9\xA1"; // ɡ
                else
                    ipa += "\xC9\xA3"; // ɣ
                i += 2;
                continue;
            }
        }

        // --- Single chars ---
        if (c == 'a') {
            ipa += "a";
            i++;
            continue;
        }
        if (c == 'b' || c == 'v') {
            // Stop after pause/nasal/l, fricative elsewhere
            if (is_stop_context(i))
                ipa += "b";
            else
                ipa += "\xCE\xB2"; // β
            i++;
            continue;
        }
        if (c == 'c') {
            if (c1 == 'e' || c1 == 'i') {
                ipa += "s";
                i++;
                continue;
            } // seseo
            ipa += "k";
            i++;
            continue;
        }
        if (c == 'd') {
            if (is_stop_context(i))
                ipa += "d";
            else
                ipa += "\xC3\xB0"; // ð
            i++;
            continue;
        }
        if (c == 'e') {
            ipa += "e";
            i++;
            continue;
        }
        if (c == 'f') {
            ipa += "f";
            i++;
            continue;
        }
        if (c == 'g') {
            if (c1 == 'e' || c1 == 'i') {
                ipa += "x";
                i++;
                continue;
            } // jota
            if (is_stop_context(i))
                ipa += "\xC9\xA1"; // ɡ
            else
                ipa += "\xC9\xA3"; // ɣ
            i++;
            continue;
        }
        if (c == 'h') {
            i++;
            continue;
        } // silent
        if (c == 'i') {
            ipa += "i";
            i++;
            continue;
        }
        if (c == 'j') {
            ipa += "x";
            i++;
            continue;
        } // jota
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
            ipa += "o";
            i++;
            continue;
        }
        if (c == 'p') {
            ipa += "p";
            i++;
            continue;
        }
        if (c == 'r') {
            if (i == 0)
                ipa += "r"; // trill word-initial
            else
                ipa += "\xC9\xBE"; // ɾ tap
            i++;
            continue;
        }
        if (c == 's') {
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
            ipa += "u";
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
            if (i == len - 1)
                ipa += "i"; // word-final y → vowel
            else
                ipa += "\xCA\x9D"; // ʝ
            i++;
            continue;
        }
        if (c == 'z') {
            ipa += "s";
            i++;
            continue;
        } // seseo
        i++; // skip unknown
    }
    return ipa;
}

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
            c == '\n' || c == '"' || c == '(' || c == ')' || c == '[' || c == ']') {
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

// Sounds that change next to the word before or after, if there is no mark between them: "de" is ðe after a vowel, "en
// paz" is em. As espeak-ng has it.
inline void across_words(std::vector<std::string>& parts, const std::vector<bool>& is_mark) {
    const auto starts = [](const std::string& s, const char* x) { return s.compare(0, strlen(x), x) == 0; };
    const auto ends = [](const std::string& s, const char* x) {
        return s.size() >= strlen(x) && s.compare(s.size() - strlen(x), std::string::npos, x) == 0;
    };
    for (size_t n = 1; n < parts.size(); n++) {
        std::string& before = parts[n - 1];
        std::string& word = parts[n];
        if (is_mark[n] || is_mark[n - 1] || before.empty() || word.empty())
            continue;
        size_t at = 0; // after the stress marks
        while (starts(word.substr(at), "ˈ") || starts(word.substr(at), "ˌ"))
            at += strlen("ˈ");
        const std::string sound = word.substr(at);
        const bool nasal = ends(before, "n") || ends(before, "m") || ends(before, "ŋ");
        if (ends(before, "n")) {
            if (starts(sound, "b") || starts(sound, "p"))
                before.replace(before.size() - 1, 1, "m");
            else if (starts(sound, "ɡ"))
                before.replace(before.size() - 1, 1, "ŋ");
        }
        if (nasal)
            continue;
        if (starts(sound, "b"))
            word.replace(at, 1, "β");
        else if (starts(sound, "d") && !ends(before, "l"))
            word.replace(at, 1, "ð");
        else if (starts(sound, "ɡ"))
            word.replace(at, strlen("ɡ"), "ɣ");
    }
}

inline std::string text_to_ipa(const context& ctx, const std::string& text) {
    // #316: spell numbers out FIRST. Digits are in no pronunciation dictionary
    // and no letter-to-sound rule, so a numeric token phonemized to the EMPTY
    // string and vanished from the audio. Must run before tokenize(), which
    // splits on ',' and '.' — the decimal mark and thousands separator.
    auto words = tokenize(core_num2words_es::expand(core_g2p_alnum::split_letters_digits(text)));
    // A mark that the consumer wants goes flush against the word before it and
    // is followed by a space, the way misaki emits English. A mark it does not
    // want still separates its neighbours — with ONE space, not the two the old
    // loop produced around every comma. `-` is a separator only: it is in no
    // TTS vocabulary here.
    const bool capitals = core_g2p_letters::applies(text);
    std::vector<std::string> parts(words.size()); // pronunciations, none for marks
    std::vector<bool> is_mark(words.size());
    for (size_t n = 0; n < words.size(); n++) {
        const std::string& w = words[n];
        is_mark[n] = w.size() == 1 && strchr(",.!?;:-\"()[]'", w[0]) != nullptr;
        if (is_mark[n])
            continue;
        // "EU", "BMW": letter by letter
        std::string& ph = parts[n];
        if (capitals) {
            const bool known = ctx.dict.loaded && ctx.dict.entries.count(to_lower_latin(w)) > 0;
            const size_t len = core_g2p_letters::spelled_length(w, "es", known);
            if (len > 0)
                ph = core_g2p_letters::spell(w.substr(0, len), "es") + (len < w.size() ? "s" : "");
        }
        if (ph.empty())
            ph = word_to_ipa(ctx, w);
    }
    if (ctx.sentence_forms) {
        std::vector<std::string> lower;
        for (const auto& w : words)
            lower.push_back(to_lower_latin(w));
        core_g2p_sentence::apply(core_g2p_sentence::es(), lower, is_mark, parts);
    }
    if (ctx.sentence_forms)
        across_words(parts, is_mark);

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
        ipa += parts[n];
    }
    return ipa;
}

} // namespace g2p_es
