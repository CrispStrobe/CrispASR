"""Encode one Greek utterance using a verified character vocabulary."""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata


VOCAB_SHA256 = "ab32ea6a5a77e3e79c52ca8fb7b98c354f143ec49c61d17cdee7e624e675ce53"


def load_vocab(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != VOCAB_SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}")
    document = json.loads(raw)
    vocab = document.get("vocab") if isinstance(document, dict) else None
    if (not isinstance(vocab, dict) or len(vocab) != 120
            or any(len(char) != 1 or ord(char) == 0 or 0xD800 <= ord(char) <= 0xDFFF
                   for char in vocab if char != "<unk>")
            or any(type(index) is not int for index in vocab.values())
            or set(vocab.values()) != set(range(120))):
        raise ValueError("Expected 120 Unicode characters indexed from 0 to 119")
    return vocab


def encode(text, path):
    vocab = load_vocab(path)
    separator = " " if " " in vocab else "|"
    text = unicodedata.normalize("NFC", text.strip().lower())
    if not text:
        raise ValueError("Text is empty")

    ids = [121]
    has_content = False
    word_length = 0
    for char in text:
        if char.isspace():
            word_length = 0
            if separator not in vocab:
                continue
            char = separator
        elif char in vocab:
            word_length += 1
            if word_length > 254:
                raise ValueError("Single word exceeds 254 tokens")
            has_content = True
        elif unicodedata.category(char).startswith("P"):
            continue
        else:
            raise ValueError(f"Unmapped character {char!r}")
        ids.append(vocab[char] + 1)
        if len(ids) >= 512:
            raise ValueError("Encoded text exceeds 512 IDs including boundaries")
    if not has_content:
        raise ValueError("Text has no mappable content")
    ids.append(122)
    return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, metavar="VOCAB_JSON")
    parser.add_argument("text", metavar="TEXT")
    args = parser.parse_args()
    try:
        print(",".join(map(str, encode(args.text, args.path))))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
