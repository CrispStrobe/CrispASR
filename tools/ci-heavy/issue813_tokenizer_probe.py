#!/usr/bin/env python3
"""Check exact SentencePiece IDs, Unicode cleaning and unit cuts for the pinned model."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unicodedata


def native_tokenize(probe, gguf, units, temp, invalid_utf8=False):
    """Use hex per unit so rejected whitespace and malformed bytes stay unmodified."""
    unit_file = temp / "units.hex"
    result_file = temp / "tokenized.txt"
    result_file.unlink(missing_ok=True)
    data = ["ff"] if invalid_utf8 else [u.encode("utf-8").hex() for u in units]
    unit_file.write_text("".join(line + "\n" for line in data), encoding="ascii")
    run = subprocess.run([str(probe.resolve()), str(gguf.resolve()), str(unit_file), str(result_file)],
                         capture_output=True, text=True)
    if run.returncode == 6 and not result_file.exists():
        return None
    if run.returncode:
        raise RuntimeError(f"tokenizer executable failure {run.returncode}: {run.stderr}")
    lines = result_file.read_text(encoding="ascii").splitlines()
    blank, n_tokens, n_words, unicode_version = lines[0].split()
    ids = list(map(int, lines[1].split()))
    cuts, first, cleaned = [], [], []
    for line in lines[2:]:
        a, b, i, word = line.split()
        cuts.append([int(a), int(b)])
        first.append(int(i))
        cleaned.append(bytes.fromhex(word).decode("utf-8"))
    if len(ids) != int(n_tokens) or len(cuts) != int(n_words) or len(cuts) != len(units):
        raise ValueError("invalid native tokenizer output")
    return {"blank": int(blank), "ids": ids, "word_spans": cuts, "first_content": first,
            "cleaned": cleaned, "unicode_version": unicode_version}


def upstream_tokenize(sp, units, blank):
    from nemotron_fa_ultra.ctc import corrected_tokenize

    # Runtime._words explicit-sequence contract: reject raw whitespace before
    # corrected_tokenize performs NFKC and punctuation/category filtering.
    if not units or any(not word.strip() or any(c.isspace() for c in word) for word in units):
        return None
    try:
        ids, spans, cleaned = corrected_tokenize(sp, units, blank)
    except ValueError:
        return None
    first = [next((i for i in range(a, b) if sp.id_to_piece(ids[i]) != "▁"), None) for a, b in spans]
    if any(i is None for i in first):
        return None
    return {"blank": blank, "ids": ids, "word_spans": [list(x) for x in spans], "first_content": first,
            "cleaned": cleaned}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "gguf", "tokenizer-probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    import sentencepiece
    from safetensors import safe_open

    with safe_open(str(args.model / "model.safetensors"), framework="pt", device="cpu") as source:
        proto = source.get_tensor("ctc_timestamp.tokenizer.model_proto").numpy().tobytes()
    sp = sentencepiece.SentencePieceProcessor(model_proto=proto)
    blank = sp.get_piece_size()
    if blank != 23862:
        raise ValueError("incorrect pinned vocabulary")

    cases = {
        "english": ["Hello,", "world!"],
        "curly-apostrophe": ["‘don’t’"],
        "hyphen": ["--well-known--"],
        "accent-composed": ["Café"],
        "accent-decomposed": ["Cafe\u0301"],
        "fullwidth": ["ＡＢＣ１２３"],
        "halfwidth-katakana": ["ﾗﾃﾝ語"],
        "japanese": ["自然主義者", "や", "哲学者、"],
        "ligature": ["\ufb03"],
        "roman-numeral": ["\u2162"],
        "number-category": ["\u00bd"],
        "emoji-filter": ["a😁b"],
        "arabic": ["العربية"],
        "devanagari": ["नमस्ते"],
        "korean": ["한국어"],
        "repeat": ["one", "one"],
        "boundary-punctuation": ["---'wow'---"],
        "empty": [""],
        "punctuation-only": ["。、"],
        "raw-space": ["a b"],
        "raw-nbsp": ["a\u00a0b"],
        "raw-control-space": ["a\x1cb"],
        "raw-newline": ["a\nb"],
        "nfkc-multiple-words": ["\ufdfa"],
        "unknown-or-filtered": ["\U0010ffff"],
    }
    receipt = {"schema": 1, "tokenizer_proto_sha256": hashlib.sha256(proto).hexdigest(),
               "python_sentencepiece": sentencepiece.__version__, "python_unicode": unicodedata.unidata_version,
               "blank": blank, "cases": {}}
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        for name, units in cases.items():
            expected = upstream_tokenize(sp, units, blank)
            actual = native_tokenize(args.tokenizer_probe, args.gguf, units, temp)
            if actual is not None:
                receipt.setdefault("native_unicode", actual.pop("unicode_version"))
            receipt["cases"][name] = {"accepted": expected is not None, "matches": actual == expected,
                                      "expected": expected, "native": actual}
        # Test strict invalid UTF-8 independently; Python str cannot encode it.
        invalid = native_tokenize(args.tokenizer_probe, args.gguf, [], temp, invalid_utf8=True)
        receipt["cases"]["invalid-utf8"] = {"accepted": False, "matches": invalid is None}
    accepted = sum(v["accepted"] for v in receipt["cases"].values())
    rejected = len(receipt["cases"]) - accepted
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Native tokenizer controls: {accepted} accepted, {rejected} rejected",
          f"Unicode Python {receipt['python_unicode']}, ICU {receipt.get('native_unicode')}")
    if accepted < 8 or rejected < 7 or not all(v["matches"] for v in receipt["cases"].values()):
        raise SystemExit("native tokenizer controls differ from upstream")


if __name__ == "__main__":
    main()
