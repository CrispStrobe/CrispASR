#!/usr/bin/env python3
"""Nested training subsets of one extracted Cohere draft corpus, for learning curves.

Keeps the first N training rows in manifest order and every validation and test
row. No feature is copied or recomputed. The new manifest sits beside its parent
because feature paths are relative. The preparation tools order training rows
round-robin by reader, so small subsets still cover many readers.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def subset(manifest, count):
    manifest = Path(manifest).resolve()
    raw = manifest.read_bytes()
    data = json.loads(raw)
    if data.get("complete") is not True or "subset" in data:
        raise ValueError("expected a complete original extraction manifest")
    training = [row for row in data["samples"] if row["split"] == "train"]
    if not 1 <= count < len(training):
        raise ValueError(f"expected 1..{len(training) - 1} training rows")
    keep = {row["id"] for row in training[:count]}
    data["samples"] = [row for row in data["samples"] if row["split"] != "train" or row["id"] in keep]
    data["subset"] = dict(parent_manifest_sha256=hashlib.sha256(raw).hexdigest(), train_samples=count,
                          selection="first training rows in parent manifest order")
    output = manifest.with_name(f"{manifest.stem}-train{count}.json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="complete manifest.json from extraction")
    parser.add_argument("--train", type=int, nargs="+", required=True, help="training rows to keep, one file per value")
    args = parser.parse_args(argv)
    try:
        for count in args.train:
            print(subset(args.manifest, count))
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"cohere_spec_subset: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
