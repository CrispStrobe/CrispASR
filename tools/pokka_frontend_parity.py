#!/usr/bin/env python3
"""Token-id parity of the C++ Pokka frontend (src/pokka_frontend.*) against the upstream oracle.

The oracle is `pokka._native.Frontend` from the pokka-tts 1.0.5 wheel: the shipped Rust frontend that both
the Python API and the Rust runtime use. It needs no torch and no weights:

  python -m venv ~/venvs/pokka-ref && ~/venvs/pokka-ref/bin/pip install pokka-tts==1.0.5

  ~/venvs/pokka-ref/bin/python tools/pokka_frontend_parity.py \\
      --dump build/bin/pokka-frontend-dump --gguf pokka-frontend.gguf \\
      --frontend-dir <bgub/pokka snapshot>/frontend --corpus tests/data/pokka_en_corpus.txt \\
      [--lang en] [--varieties none,en-US,en-GB] [--chunks] [--fuzz N --fuzz-seed S --fuzz-out f.txt] \\
      [--report report.json] [--expected-out expected.jsonl]

--lang is any <|lang|> code or "auto" (both sides detect the language). --fuzz N replaces the corpus by N
seeded random lines built from it (token shuffles, splices, character insertions / deletions / case flips,
digits and punctuation), written to --fuzz-out so the C++ tool reads the same bytes.

Each corpus line is one input (a literal "\\n" escape is a paragraph break). Per variety the script compares
normalize() and encode(); a mismatch is classified as
  normalize  -- normalized text differs (the ids then differ too)
  encode     -- same normalized text, different ids (BPE / lexicon / POS / emit rules)
  error      -- the C++ frontend threw
and, with --chunks, split_text_for_tts() plans are compared too. Exit status 1 on any mismatch.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path


def load_corpus(p: Path) -> list[str]:
    # split on "\n" ONLY (str.splitlines() also breaks at U+2028, \x0b, ... -- the C++ tool uses getline)
    raw = p.read_text(encoding="utf-8").split("\n")
    if raw and raw[-1] == "":
        raw.pop()
    return [ln.replace("\\n", "\n") for ln in raw]


PUNCT = list(".,;:!?-'\"()[]<>/%&$€£#@*+=…—–«»„“”‘’¿¡、。，！？：；（）「」《》·")
DIGITS = list("0123456789")


def fuzz_lines(lines: list[str], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    toks = [t for ln in lines for t in ln.split()] or ["a"]
    alphabet = sorted({c for ln in lines for c in ln if c not in "\n\r"}) or ["a"]
    out = []
    for _ in range(n):
        mode = rng.random()
        if mode < 0.35:
            s = " ".join(rng.choice(toks) for _ in range(rng.randint(1, 12)))
        elif mode < 0.6:
            a, b = rng.choice(lines), rng.choice(lines)
            s = a[: rng.randint(0, len(a))] + rng.choice(["", " ", ", ", ". ", "\n"]) + b[rng.randint(0, len(b)):]
        elif mode < 0.8:
            s = rng.choice(lines)
            for _ in range(rng.randint(1, 5)):
                i = rng.randint(0, len(s))
                op = rng.random()
                if op < 0.4:
                    s = s[:i] + rng.choice(alphabet + PUNCT + DIGITS + [" "]) + s[i:]
                elif op < 0.7 and s:
                    s = s[:i] + s[i + 1:]
                else:
                    s = s[:i] + s[i:].swapcase() if rng.random() < 0.3 else s.upper() if rng.random() < 0.2 else s
        else:
            s = "".join(rng.choice(alphabet + PUNCT + DIGITS + [" "] * 6) for _ in range(rng.randint(1, 40)))
        out.append(s.replace("\r", " "))
    return out


def first_diff(a, b) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True, help="pokka-frontend-dump binary")
    ap.add_argument("--gguf", required=True, help="pokka GGUF (or --frontend-only GGUF)")
    ap.add_argument("--frontend-dir", required=True, help="dir with tokenizer-v5.json and assets/ for the oracle")
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--varieties", default="none")
    ap.add_argument("--fuzz", type=int, default=0)
    ap.add_argument("--fuzz-seed", type=int, default=1)
    ap.add_argument("--fuzz-out", type=Path)
    ap.add_argument("--chunks", action="store_true")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--expected-out", type=Path, help="write the oracle ids as JSONL (live-test fixture)")
    ap.add_argument("--show", type=int, default=40, help="mismatches to print per variety")
    a = ap.parse_args()

    import pokka._native as native

    fe = native.Frontend(str(a.frontend_dir))
    lines = load_corpus(a.corpus)
    corpus = a.corpus
    if a.fuzz:
        if not a.fuzz_out:
            ap.error("--fuzz needs --fuzz-out")
        lines = fuzz_lines(lines, a.fuzz, a.fuzz_seed)
        # the C++ tool reads "\\n" as a paragraph break: escape literal backslash-n sequences out of the way
        lines = [ln.replace("\\n", "\\ n") for ln in lines]
        a.fuzz_out.write_text("".join(ln.replace("\n", "\\n") + "\n" for ln in lines), encoding="utf-8")
        corpus = a.fuzz_out
    lang = a.lang
    max_tok = 110 if lang == "yue" else 280  # chunking.rs default_max_tokens

    def oracle(fn):
        try:
            return fn(), None
        except Exception as e:  # noqa: BLE001 -- e.g. ja without Open JTalk
            return None, f"{type(e).__name__}: {e}"

    report = {"oracle": f"pokka._native {native.__version__} (normalizer {native.NORMALIZER_VERSION})",
              "corpus": str(corpus), "lang": lang, "n_lines": len(lines), "varieties": {}}
    expected = []
    bad_total = 0
    for var in a.varieties.split(","):
        v = None if var == "none" else var
        cmd = [a.dump, a.gguf, str(corpus), "--variety", var, "--lang", lang] + (["--chunks"] if a.chunks else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stderr, file=sys.stderr)
            return 2
        cpp = [json.loads(ln) for ln in p.stdout.split("\n") if ln]
        if len(cpp) != len(lines):
            print(f"line count mismatch: C++ {len(cpp)} vs corpus {len(lines)}", file=sys.stderr)
            return 2
        mism = []
        n_ok = 0
        for i, (text, c) in enumerate(zip(lines, cpp)):
            want_ids, oerr = oracle(lambda: list(fe.encode(lang, text, v)))
            want_norm = fe.normalize(lang, text, v)
            expected.append({"variety": var, "i": i, "ids": want_ids})
            rec = {"i": i, "text": text}
            if oerr is not None:
                if "error" not in c:  # the oracle refuses (Japanese without Open JTalk): C++ must refuse too
                    rec.update(kind="error", error=f"oracle raised {oerr}, C++ did not")
            elif "error" in c:
                rec.update(kind="error", error=c["error"])
            elif c["norm"] != want_norm:
                rec.update(kind="normalize", oracle_norm=want_norm, cpp_norm=c["norm"])
            elif c["ids"] != want_ids:
                k = first_diff(c["ids"], want_ids)
                rec.update(kind="encode", at=k, oracle=want_ids[max(0, k - 3):k + 5], cpp=c["ids"][max(0, k - 3):k + 5],
                           norm=want_norm)
            if a.chunks and "kind" not in rec and oerr is None:
                want_chunks = [list(t) for t in native.split_text_for_tts(
                    text, lambda s: fe.encode(lang, s, v), max_tokens=max_tok, split_by_sentence=True,
                    min_tokens_per_chunk=25)]
                if c.get("chunks") != want_chunks:
                    rec.update(kind="chunks", oracle_chunks=want_chunks, cpp_chunks=c.get("chunks"))
            if "kind" in rec:
                mism.append(rec)
            else:
                n_ok += 1
        kinds = {}
        for m in mism:
            kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
        pct = 100.0 * n_ok / len(lines)
        report["varieties"][var] = {"ok": n_ok, "total": len(lines), "parity_pct": round(pct, 2), "by_kind": kinds,
                                    "mismatches": mism}
        print(f"variety {var:6s}: {n_ok}/{len(lines)} identical ({pct:.2f}%)  mismatches by kind: {kinds}")
        for m in mism[:a.show]:
            print(f"  [{m['kind']}] #{m['i']}: {m['text']!r}")
            if m["kind"] == "normalize":
                print(f"      oracle: {m['oracle_norm']!r}\n      c++   : {m['cpp_norm']!r}")
            elif m["kind"] == "encode":
                print(f"      at {m['at']}: oracle {m['oracle']} vs c++ {m['cpp']}  (norm {m['norm']!r})")
            elif m["kind"] == "chunks":
                print(f"      oracle {m['oracle_chunks']}\n      c++    {m['cpp_chunks']}")
            else:
                print(f"      {m.get('error')}")
        bad_total += len(mism)
    if a.report:
        a.report.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if a.expected_out:
        a.expected_out.write_text("".join(json.dumps(e) + "\n" for e in expected))
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main())
