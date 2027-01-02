"""Audit one offline packet. Ratings are self-reported and cannot clear a release."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

from score_quality import CONTROLS, passed, summarize

CASES = ({("phrases", str(i)) for i in range(8)}
         | {("modern", item) for item in CONTROLS} | {("attic", str(i)) for i in range(3)})
TYPES = {"phrases", "modern", "attic"}
ISSUES = {"none", "quiet", "distortion", "syllables", "vowels", "stress", "other"}


def audit(key, forms):
    packet, cases = key["packet"], key["cases"]
    if (not re.fullmatch("[0-9a-f]{64}", packet)
            or set(cases) != {str(i + 1) for i in range(len(CASES))}
            or {(row["profile"], row["id"]) for row in cases.values()} != CASES):
        raise ValueError("Incomplete panel")
    for row in cases.values():
        roles = ["headroom", "reader"]
        if row["profile"] != "phrases":
            roles.append("human")
        if sorted(row["order"]) != sorted(roles):
            raise ValueError("Bad clip assignment")

    people, groups = set(), defaultdict(list)
    for form in forms:
        code = form["code"].casefold()
        profile, training = form["tradition"], form["training"]
        if (form["packet"] != packet or not re.fullmatch("[a-z0-9_-]{2,32}", code)
                or code in people or len(form["votes"]) != len(CASES)):
            raise ValueError("Wrong packet, invalid or duplicate reviewer, or incomplete ballot")
        if (profile not in {"attic", "koine", "erasmian", "modern", "unsure"}
                or not isinstance(training, list) or not set(training) <= TYPES
                or ("phrases" in training and profile == "unsure")):
            raise ValueError("Invalid reviewer background")
        people.add(code)
        for i, block in enumerate(form["votes"], 1):
            case = cases[str(i)]
            kind = case["profile"]
            if len(block) != len(case["order"]):
                raise ValueError("Missing or repeated rating")
            for role, vote in zip(case["order"], block):
                if (vote["heard"] is not True or vote["issue"] not in ISSUES
                        or type(vote["clarity"]) is not int or not 1 <= vote["clarity"] <= 5
                        or type(vote["fit"]) is not int or vote["fit"] not in {-1, 1, 2, 3, 4, 5}):
                    raise ValueError("Incomplete rating")
                group = kind if kind != "phrases" else f"phrases/{profile}"
                groups[(group, role)].append((code, kind in training, vote))
    summary = []
    for (profile, role), observations in sorted(groups.items()):
        qualified = [(code, v["fit"]) for code, trained, v in observations if trained and v["fit"] != -1]
        summary.append(dict(profile=profile, role=role, clips=len(observations),
                            clarity_median=median(v["clarity"] for _, _, v in observations),
                            reported_proficiency_reviewers=len({code for code, _ in qualified}),
                            assessed_fit=len(qualified),
                            fit_median=median(v for _, v in qualified) if qualified else None,
                            issues={name: sum(v["issue"] == name for _, _, v in observations)
                                    for name in sorted(ISSUES)}))
    readback = json.loads(Path(__file__).with_name("quality-20270102.json").read_text())
    readback_pass = passed(summarize(readback))
    reasons = ["Independent listener qualifications and sign-off unverified",
               "No historical phrase recordings or candidate ASR clearance"]
    if not readback_pass:
        reasons.append("Existing reader exceeds the 10% Ancient Greek ASR word-error limit")
    if not people:
        reasons.append("No listener submissions")
    return dict(packet=packet, submitted_reviews=len(people), groups=summary,
                historical_reader_readback_passed=readback_pass, release="blocked", reasons=reasons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", type=Path)
    parser.add_argument("reviews", type=Path, nargs="*")
    args = parser.parse_args()
    result = audit(json.loads(args.key.read_text()), [json.loads(p.read_text()) for p in args.reviews])
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["release"] == "blocked" else 0)
