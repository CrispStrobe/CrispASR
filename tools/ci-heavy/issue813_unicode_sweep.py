#!/usr/bin/env python3
"""Compare the native ICU Unicode cleaner to the pinned companion's clean_word."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import unicodedata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from nemotron_fa_ultra.ctc import clean_word

    # Compare every assigned non-private scalar in the reference Python UCD,
    # and deterministic combinations including combining marks. Do not claim
    # compatibility for future Unicode additions absent from that UCD.
    chars = [chr(c) for c in range(0x110000)
             if not 0xd800 <= c <= 0xdfff and unicodedata.category(chr(c)) not in ("Cn", "Co")]
    pool = [c for c in chars if unicodedata.category(c)[0] in "LNM"]
    pool += list("()’' -—！？") + [chr(c) for c in range(0x300, 0x370)]
    rng = random.Random(813)
    combined = ["".join(rng.choices(pool, k=rng.randrange(1, 10))) for _ in range(10000)]
    units = chars + combined
    run = subprocess.run([str(args.probe.resolve()), "--stream"],
                         input="".join(word.encode("utf-8").hex() + "\n" for word in units),
                         capture_output=True, text=True, check=True)
    outputs = run.stdout.splitlines()
    if len(outputs) != len(units):
        raise ValueError("native Unicode stream output count mismatch")
    mismatches = []
    for unit, actual in zip(units, outputs):
        expected = clean_word(unit)
        if not unit or any(c.isspace() for c in unit) or not expected or any(c.isspace() for c in expected):
            expected = "-"
        else:
            expected = expected.encode("utf-8").hex()
        if actual != expected:
            mismatches.append({"raw_utf8_hex": unit.encode("utf-8").hex(),
                               "native_hex": actual, "expected_hex": expected})
    receipt = {"schema": 1, "python_unicode": unicodedata.unidata_version, "assigned_scalars": len(chars),
               "combined_units": len(combined), "mismatches": len(mismatches), "first_mismatches": mismatches[:20],
               "scope": "assigned non-private Unicode scalars and seeded combinations; not future Unicode additions"}
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(receipt)
    if mismatches:
        raise SystemExit("native Unicode cleaner differs from reference")


if __name__ == "__main__":
    main()
