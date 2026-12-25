#!/usr/bin/env python3
"""Japanese frontend parity: pokka-ja-dump (C++) vs the pyopenjtalk-plus 0.4.1.post11 oracle, stage by stage.

  python tools/pokka_ja_parity.py <oracle.jsonl> <cpp.jsonl> [--stages mecab,v_njd,v_labels,v_tokens] [--show N]

For every span the FIRST differing stage is counted (later stages inherit the difference). Exit 1 on any mismatch.
"""
import argparse
import json
import sys
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle")
    ap.add_argument("cpp")
    ap.add_argument("--stages", default="mecab,v_njd,v_labels,v_tokens")
    ap.add_argument("--show", type=int, default=3)
    a = ap.parse_args()
    stages = a.stages.split(",")
    ref = [json.loads(x) for x in open(a.oracle, encoding="utf-8")]
    got = [json.loads(x) for x in open(a.cpp, encoding="utf-8")]
    if len(ref) != len(got):
        print(f"line count differs: oracle {len(ref)} cpp {len(got)}")
    first, shown = Counter(), Counter()
    for r, g in zip(ref, got):
        assert r["span"] == g["span"], (r["span"], g["span"])
        bad = "error" if "error" in g else next((s for s in stages if r.get(s) != g.get(s)), None)
        if bad is None:
            continue
        first[bad] += 1
        if shown[bad] < a.show:
            shown[bad] += 1
            print(f"[{bad}] {r['span']!r}")
            if bad == "error":
                print(f"    cpp error: {g['error']}")
            elif isinstance(r[bad], list):
                rv, gv = r[bad], g[bad]
                k = next((i for i in range(max(len(rv), len(gv))) if i >= len(rv) or i >= len(gv) or rv[i] != gv[i]), 0)
                print(f"    first diff at {k}: ref {rv[k] if k < len(rv) else None}\n{' ' * 23}cpp {gv[k] if k < len(gv) else None}")
    n = min(len(ref), len(got))
    print(f"{n - sum(first.values())}/{n} spans identical through {stages[-1]}; first differing stage: {dict(first)}")
    return 1 if sum(first.values()) or len(ref) != len(got) else 0


if __name__ == "__main__":
    sys.exit(main())
