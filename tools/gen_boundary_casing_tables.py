#!/usr/bin/env python3
"""Generate src/core/boundary_casing_tables.h (simple case pairs + canonical compositions).

    python tools/gen_boundary_casing_tables.py > src/core/boundary_casing_tables.h
    tools/format.sh --fix src/core/boundary_casing_tables.h

Scope: Latin (Basic, Latin-1, Extended-A/B, Extended Additional), Greek, Cyrillic and
Armenian -- the cased scripts Cohere Transcribe 2 writes. A pair is kept only when the
mapping is 1:1 both ways (no "SS" for sharp s, no dotted-I special case), so a recased
word always has the same number of codepoints as the original. Compositions are the
two-codepoint canonical decompositions whose NFC is the precomposed letter.
"""
import sys
import unicodedata as u

RANGES = [(0x41, 0x24F), (0x370, 0x3FF), (0x400, 0x52F), (0x531, 0x587), (0x1E00, 0x1EFF)]


def in_ranges(c):
    return any(a <= c <= b for a, b in RANGES)


def main():
    pairs, comp = [], []
    for a, b in RANGES:
        for c in range(a, b + 1):
            ch = chr(c)
            lo = ch.lower()
            if lo != ch and len(lo) == 1 and lo.upper() == ch and u.category(ch) in ("Lu", "Lt") and in_ranges(ord(lo)):
                pairs.append((c, ord(lo)))
            d = u.decomposition(ch)
            if d and not d.startswith("<"):
                p = [int(x, 16) for x in d.split()]
                if len(p) == 2 and u.normalize("NFC", chr(p[0]) + chr(p[1])) == ch:
                    comp.append((p[0], p[1], c))
    pairs.sort()
    comp.sort()
    out = sys.stdout
    out.write("// src/core/boundary_casing_tables.h -- GENERATED, do not edit by hand.\n")
    out.write("// Regenerate with `python tools/gen_boundary_casing_tables.py > src/core/boundary_casing_tables.h`\n")
    out.write(f"// (Python unicodedata {u.unidata_version}), then `tools/format.sh --fix`.\n\n")
    out.write("#pragma once\n\n#include <cstdint>\n\nnamespace core_boundary_casing {\n\n")
    out.write(f"// {{upper, lower}}, sorted by upper; {len(pairs)} pairs\n")
    out.write("static const uint32_t k_case_pairs[][2] = {\n")
    out.write("".join("    {0x%04X, 0x%04X},\n" % p for p in pairs))
    out.write("};\n\n")
    out.write(f"// {{base, combining mark, precomposed}}, sorted by (base, mark); {len(comp)} entries\n")
    out.write("static const uint32_t k_compose[][3] = {\n")
    out.write("".join("    {0x%04X, 0x%04X, 0x%04X},\n" % p for p in comp))
    out.write("};\n\n} // namespace core_boundary_casing\n")


if __name__ == "__main__":
    main()
