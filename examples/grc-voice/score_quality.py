"""Report pooled edit counts. Return failure if the Ancient Greek word-error gate is missed."""
import json
from math import isfinite
from pathlib import Path
import sys

ANCIENT = [f"grc-{i}" for i in range(8)]
CONTROLS = ["1755", "1871", "1902", "1880"]


def summarize(rows):
    if [r["id"] for r in rows] != ANCIENT + CONTROLS:
        raise ValueError("Missing or repeated phrases")
    output = {}
    for group, parts in (("ancient", rows[:8]), ("modern", rows[8:])):
        names = ["source", "port"] if group == "ancient" else ["human", "source", "port"]
        totals = {name: dict(words=0, word_errors=0, letters=0, letter_errors=0, empty=0) for name in names}
        for row in parts:
            if not (0 < row["samples"] and 0 <= row["clipped_samples"] <= row["samples"]
                    and isfinite(row["rms_db"]) and -1 <= row["correlation"] <= 1):
                raise ValueError("Invalid signal statistics")
            for name in names:
                for key in totals[name]:
                    value = row[name][key]
                    if type(value) is not int or value < 0:
                        raise ValueError("Invalid count")
                    if key in ("letters", "words") and (not value or value != row["source"][key]):
                        raise ValueError("Mismatched transcript lengths")
                    totals[name][key] += value
        output[group] = dict(totals=totals, min_correlation=min(r["correlation"] for r in parts),
                             samples=sum(r["samples"] for r in parts),
                             clipped=sum(r["clipped_samples"] for r in parts),
                             different_readbacks=sum(r["asr_disagreement"] > 0 for r in parts))
    return output


def passed(result):
    counts = result["ancient"]["totals"]["port"]
    return 10 * counts["word_errors"] <= counts["words"]


if __name__ == "__main__":
    result = summarize(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result, indent=2))
    print("Ancient Greek word error <= 10%:", "PASS" if passed(result) else "FAIL")
    sys.exit(0 if passed(result) else 1)
