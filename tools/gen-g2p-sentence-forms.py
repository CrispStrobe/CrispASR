#!/usr/bin/env python3
"""Regenerate src/core/g2p_sentence_forms.h: how espeak-ng reads frequent words inside a sentence.

The pronunciation dictionaries (espeak_en_us.tsv and others) were made one word at a time, but voices were trained on
whole sentences, where espeak-ng leaves small words unstressed or shortens them: "the" is ðˈə alone, ðə before a
consonant and ðɪ before a vowel. This script reads sentences with espeak-ng, aligns words and phonemes, and keeps the
words of which one form is clearly the most frequent and differs from the dictionary.

    pip install piper-tts        # brings its own espeak-ng, the one Piper's voices are used with
    python tools/gen-g2p-sentence-forms.py --sentences DIR --dictionaries ~/.cache/crispasr \\
        > src/core/g2p_sentence_forms.h

DIR holds one text file for each language, en.txt, fr.txt, es.txt and de.txt, with a sentence on each line. The table in
the repository was made with the training sentences of FLEURS (google/fleurs on Hugging Face, column 3). Only
pronunciations of single words go into the table, no text.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import sys
import unicodedata

VOICES = {"en": ("en-us", "espeak_en_us.tsv"), "de": ("de", "espeak_de.tsv"),
          "fr": ("fr", "espeak_fr.tsv"), "es": ("es", "espeak_es.tsv")}
VOWELS = set("aeiouɑɒæɐəɛɜɪɔʊʌœøyɚɨɯʏᵻ")
WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
BEFORE_CONSONANT, BEFORE_VOWEL, LAST = range(3)


def dictionary(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, _, ipa = line.rstrip("\n").partition("\t")
            out.setdefault(word.lower(), ipa.strip("/"))
    return out


def count(phonemizer, voice: str, sentences: list[str]):
    seen: dict[str, list[collections.Counter]] = {}
    for text in sentences:
        if re.search(r"\d", text):
            continue
        words = WORD.findall(text.lower())
        ipa = " ".join("".join(s).strip() for s in phonemizer.phonemize(voice, text))
        tokens = ipa.split()
        if len(words) != len(tokens):
            continue  # espeak joined or divided words
        for i, (word, token) in enumerate(zip(words, tokens)):
            # Piper writes "ç" as "c" and a cedilla; the dictionaries and the other models as one letter
            form = unicodedata.normalize("NFC", token.rstrip(".,;:!?"))
            if voice == "es" and form.lstrip("ˈˌ")[:1] in "βðɣ":
                # A rule and not a property of the word, see g2p_es.h
                form = re.sub("[βðɣ]", lambda m: {"β": "b", "ð": "d", "ɣ": "ɡ"}[m[0]], form, count=1)
            if token[-1:] in ".,;:!?" or i + 1 == len(tokens):
                where = LAST
            else:
                where = BEFORE_VOWEL if tokens[i + 1].lstrip("ˈˌ")[:1] in VOWELS else BEFORE_CONSONANT
            seen.setdefault(word, [collections.Counter() for _ in range(3)])[where][form] += 1
    return seen


def forms(seen, words: dict[str, str]):
    out = {}
    for word, counters in seen.items():
        if sum(sum(c.values()) for c in counters) < 6 or "'" in word or "’" in word:
            continue
        chosen = []
        for c in counters:
            total = sum(c.values())
            form, n = c.most_common(1)[0] if c else ("", 0)
            chosen.append(form if n >= 3 and n >= 0.7 * total else "")
        consonant, vowel, last = chosen
        if not consonant and not vowel:
            continue
        consonant = consonant or vowel
        vowel = vowel or consonant
        alone = words.get(word, "")
        last = last or alone or consonant
        # A neighbour's phonemes in a wrong alignment have nothing in common with the word.
        plain = [re.sub("[ˈˌ]", "", x) for x in (alone, consonant, vowel)]
        if alone and not set(plain[0]) & set(plain[1]) and len(plain[0]) > 2:
            continue
        if (consonant, vowel, last) != (alone,) * 3:
            out[word] = (consonant, vowel, last)
    return out


def pairs(phonemizer, voice: str, sentences: list[str], known):
    """Two frequent words that espeak-ng reads as one: "of the" is ʌvðə."""
    seen: collections.Counter = collections.Counter()
    for text in sentences:
        words = WORD.findall(text.lower())
        seen.update(zip(words, words[1:]))
    # What follows starts with a consonant or with a vowel; the numbers are the words around the pair.
    frames = {"en": ("we saw {} big dogs", "we saw {} old dogs"), "de": ("Hans {} Kinder", "Hans {} Affen"),
              "fr": ("Paul {} grand chat", "Paul {} ancien chat"), "es": ("Juan {} gran perro", "Juan {} otro perro")}
    out = {}
    for (a, b), n in seen.items():
        if n < 5 or a not in known or b not in known or "'" in a + b or "’" in a + b:
            continue
        both = []
        for frame in frames[voice[:2]]:
            before, after = (len(x.split()) for x in frame.split("{}"))
            tokens = "".join(phonemizer.phonemize(voice, frame.format(f"{a} {b}"))[0]).split()
            if len(tokens) != before + 1 + after:
                break
            both.append(tokens[before])
        if len(both) == 2:
            out[f"{a} {b}"] = (both[0], both[1], both[0])
    return out


HEADER = '''// core/g2p_sentence_forms.h - how espeak-ng reads frequent words inside a sentence.
//
// GENERATED by tools/gen-g2p-sentence-forms.py, do not edit by hand.
//
// The dictionaries hold the form of a word on its own. Voices were trained on whole sentences, where "the" is ðə before
// a consonant and ðɪ before a vowel, not ðˈə. Some pairs are read as one word: "of the" is ʌvðə.
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace core_g2p_sentence {

enum class Next { Consonant, Vowel, Nothing };

struct Forms {
    const char* before_consonant;
    const char* before_vowel;
    const char* last; // before a mark or at the end
};

using Table = std::unordered_map<std::string, Forms>;
'''

FOOTER = '''
// Does the pronunciation start with a vowel?
inline bool starts_with_vowel(const std::string& ipa) {
    static const char* const vowels[] = {"a", "e", "i", "o", "u", "ɑ", "ɒ", "æ", "ɐ", "ə", "ɛ", "ɜ", "ɪ", "ɔ",
                                         "ʊ", "ʌ", "œ", "ø", "y", "ɚ", "ɨ", "ɯ", "ʏ", "ᵻ"};
    size_t at = 0;
    while (ipa.compare(at, 2, "ˈ") == 0 || ipa.compare(at, 2, "ˌ") == 0)
        at += 2;
    for (const char* v : vowels)
        if (ipa.compare(at, std::char_traits<char>::length(v), v) == 0)
            return true;
    return false;
}

// The form in a sentence, or "" if the dictionary's is right. `word` in lower case.
inline std::string lookup(const Table& table, const std::string& word, Next next) {
    const auto it = table.find(word);
    if (it == table.end())
        return "";
    const Forms& f = it->second;
    return next == Next::Consonant ? f.before_consonant : next == Next::Vowel ? f.before_vowel : f.last;
}

// `parts`: the pronunciations of `words` (lower case); marks have none. The second word of a pair gets none, either.
// `prefix`: consonants that belong before a part, as in the French "l'eau".
inline void apply(const Table& table, const std::vector<std::string>& words, const std::vector<bool>& is_mark,
                  std::vector<std::string>& parts, const std::vector<std::string>& prefix = {}) {
    const size_t n = words.size();
    std::vector<Next> next(n, Next::Nothing);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n && !is_mark[j]; ++j)
            if (!parts[j].empty()) {
                next[i] = !prefix.empty() && !prefix[j].empty() ? Next::Consonant
                          : starts_with_vowel(parts[j])         ? Next::Vowel
                                                                : Next::Consonant;
                break;
            }
    for (size_t i = 0; i < n; ++i) {
        if (is_mark[i] || parts[i].empty())
            continue;
        if (i + 1 < n && !is_mark[i + 1] && (prefix.empty() || prefix[i + 1].empty())) {
            const std::string pair = lookup(table, words[i] + " " + words[i + 1], next[i + 1]);
            if (!pair.empty()) {
                parts[i] = pair;
                parts[++i].clear();
                continue;
            }
        }
        const std::string form = lookup(table, words[i], next[i]);
        if (!form.empty())
            parts[i] = form;
    }
}

} // namespace core_g2p_sentence'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--dictionaries", required=True)
    args = ap.parse_args()
    try:
        from piper.phonemize_espeak import EspeakPhonemizer
    except ImportError:
        print("piper-tts is not installed", file=sys.stderr)
        return 1
    phonemizer = EspeakPhonemizer()
    print(HEADER)
    for language, (voice, file) in VOICES.items():
        with open(os.path.join(args.sentences, language + ".txt"), encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]
        seen = count(phonemizer, voice, sentences)
        table = forms(seen, dictionary(os.path.join(args.dictionaries, file)))
        table.update(pairs(phonemizer, voice, sentences, seen))
        print(f"{language}: {len(table)} words", file=sys.stderr)
        print(f"inline const Table& {language}() {{\n    static const Table t = {{")
        for word, f3 in sorted(table.items()):
            print("        {" + f'"{word}", {{' + ", ".join(f'"{x}"' for x in f3) + "}},")
        print("    };\n    return t;\n}")
    print(FOOTER)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
