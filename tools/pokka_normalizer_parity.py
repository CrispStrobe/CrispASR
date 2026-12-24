#!/usr/bin/env python3
"""Pokka non-English normalizer parity: C++ pokka_fe normalize() vs the upstream oracle (pokka-tts 1.0.5).

Corpora: tests/data/pokka_norm/<lang>.txt (Rust/Python test inputs, every short literal of the language's Rust
normalizer next to numbers, plus 2000 randomized lines), expected outputs <lang>.expected.json recorded from
pokka._native.Frontend.normalize by tools/gen_pokka_norm_corpus.py. Exit 1 on any mismatch.

  python tools/pokka_normalizer_parity.py <pokka-frontend-dump> <pokka GGUF or --frontend-only GGUF>
"""
import json
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "pokka_norm"
LANGS = ["fr", "es", "pt", "de", "cs", "zh", "yue"]


def main() -> int:
    dump, gguf = sys.argv[1], sys.argv[2]
    total_bad = 0
    for lang in LANGS:
        exp = json.loads((DATA / f"{lang}.expected.json").read_text())["norm"]
        src = (DATA / f"{lang}.txt").read_text().splitlines()
        p = subprocess.run([dump, gguf, str(DATA / f"{lang}.txt"), "--lang", lang, "--variety", "none"],
                           capture_output=True, text=True)
        got = [json.loads(ln)["norm"] for ln in p.stdout.splitlines() if ln.startswith("{")]
        bad = [i for i in range(len(exp)) if i >= len(got) or got[i] != exp[i]]
        total_bad += len(bad)
        print(f"{lang}: {len(exp) - len(bad)}/{len(exp)} identical")
        for i in bad[:4]:
            print(f"   in : {src[i]!r}\n   ref: {exp[i]!r}\n   cpp: {got[i] if i < len(got) else None!r}")
    return 1 if total_bad else 0


if __name__ == "__main__":
    sys.exit(main())
