#!/usr/bin/env python3
"""The words of a list that a pronunciation dictionary lacks, read by espeak-ng one at a time.

espeak_de.tsv of cstr/g2p-dicts stops at "winternd" and lacks other words of OLaPh's list. This makes the file with the
rest, espeak_de_more.tsv, which the built-in G2P reads after it. A sample of the old entries is made again first, to see
that this espeak-ng speaks the same way.

    pip install piper-tts        # brings its own espeak-ng
    python tools/gen-g2p-dictionary.py --voice de --have espeak_de.tsv --words olaph_de.txt > espeak_de_more.tsv
"""

from __future__ import annotations

import argparse
import multiprocessing
import random
import re
import sys
import unicodedata

MARKS = re.compile(r"\([a-z]{2,3}(?:-[A-Za-z0-9]+)?\) ?")  # "(en)": read by the rules of another language
phonemizer = None


def read(job: tuple[str, str]) -> str:
    global phonemizer
    if phonemizer is None:
        try:
            from piper.phonemize_espeak import EspeakPhonemizer
        except ImportError:
            from piper_tts.phonemize_espeak import EspeakPhonemizer
        phonemizer = EspeakPhonemizer()
    voice, word = job
    return unicodedata.normalize("NFC", " ".join("".join(s).strip() for s in phonemizer.phonemize(voice, word)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--have", required=True, help="the dictionary, word<TAB>/IPA/")
    parser.add_argument("--words", required=True, help="a list, one word a line, the rest after a tab is ignored")
    args = parser.parse_args()

    have = {}
    with open(args.have, encoding="utf-8") as f:
        for line in f:
            word, _, ipa = line.rstrip("\n").partition("\t")
            have[word] = MARKS.sub("", ipa.strip("/"))
    known = {word.lower() for word in have}
    words = []
    with open(args.words, encoding="utf-8") as f:
        for line in f:
            word = line.split("\t")[0].strip()
            if word.lower() not in known and re.fullmatch(r"[^\W\d_]+", word):
                words.append(word)
    words = list(dict.fromkeys(words))

    with multiprocessing.Pool() as pool:
        sample = random.Random(1).sample([w for w in have if w.isalpha()], min(4000, len(have)))
        again = pool.map(read, [(args.voice, w) for w in sample], 200)
        same = sum(have[w] == ipa for w, ipa in zip(sample, again))
        print(f"{same} of {len(sample)} known words read the same", file=sys.stderr)
        if same < 0.98 * len(sample):
            print("too different: another espeak-ng or voice?", file=sys.stderr)
            return 1
        n = 0
        for word, ipa in zip(words, pool.map(read, [(args.voice, w) for w in words], 500)):
            if ipa and not re.search(r"[()\d ]", ipa):
                print(f"{word}\t/{ipa}/")
                n += 1
    print(f"{n} of {len(words)} missing words", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
