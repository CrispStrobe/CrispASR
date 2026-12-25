#!/usr/bin/env python3
"""Generate src/pokka_ja_tables.h from the installed pyopenjtalk-plus 0.4.1.post11 modules (exact by construction).

  PYTHONPATH=<dir with pyopenjtalk-plus> python tools/gen_pokka_ja_tables.py > src/pokka_ja_tables.h &&
      tools/format.sh --fix src/pokka_ja_tables.h

Every module-level constant the C++ port (src/pokka_ja.cpp) reads is listed in CONSTANTS and emitted verbatim:
frozenset[str] -> set_<name>(), dict[str, str] -> map_<name>(); special shapes have their own emitters.
"""
import importlib
import sys

import pyopenjtalk

# (module, attribute, C++ name)
CONSTANTS = [
    ("pyopenjtalk.utils", "_INDEPENDENT_PREFIXES", "independent_prefixes"),
    ("pyopenjtalk.utils", "_DAN_MAP", "dan_map"),
    ("pyopenjtalk.utils", "_SMALL_KANA", "small_kana"),
    ("pyopenjtalk.utils", "_OLD_PROVINCE_NAMES", "old_province_names"),
    ("pyopenjtalk.utils", "_SEION_CHAR_MAP", "seion_char_map"),
    ("pyopenjtalk._unihan_readings_map", "UNIHAN_READINGS", "unihan_readings"),
    ("pyopenjtalk", "_MULTI_READ_KANJI_SET_EXCLUDING_NANI", "multi_read_kanji_excluding_nani"),
    ("pyopenjtalk._unknown_kanji", "_VOWEL_BY_LAST_KANA", "vowel_by_last_kana"),
    ("pyopenjtalk.utils", "_VARIANT_MAP", "variant_map"),
    ("pyopenjtalk._context_reading", "_ABSTRACT_NO_PREDECESSORS", "ctx_abstract_no_predecessors"),
    ("pyopenjtalk._context_reading", "_BRIDGE_TYPE_PREDECESSORS", "ctx_bridge_type_predecessors"),
    ("pyopenjtalk._context_reading", "_CALENDAR_YEAR_SURFACES", "ctx_calendar_year_surfaces"),
    ("pyopenjtalk._context_reading", "_DERA_PREDECESSORS", "ctx_dera_predecessors"),
    ("pyopenjtalk._context_reading", "_DISABILITY_ENUMERATION_TERMS", "ctx_disability_enumeration_terms"),
    ("pyopenjtalk._context_reading", "_FUCHI_PREDECESSORS", "ctx_fuchi_predecessors"),
    ("pyopenjtalk._context_reading", "_HONORIFIC_PLURAL_PREDECESSORS", "ctx_honorific_plural_predecessors"),
    ("pyopenjtalk._context_reading", "_IRU_COMPOUND_PREDECESSORS", "ctx_iru_compound_predecessors"),
    ("pyopenjtalk._context_reading", "_JI_PREDECESSORS", "ctx_ji_predecessors"),
    ("pyopenjtalk._context_reading", "_NANNIMO_PREDICATES", "ctx_nannimo_predicates"),
    ("pyopenjtalk._context_reading", "_NEGATIVE_ORIGINALS", "ctx_negative_originals"),
    ("pyopenjtalk._context_reading", "_OO_SUCCESSORS", "ctx_oo_successors"),
    ("pyopenjtalk._context_reading", "_O_SUCCESSORS", "ctx_o_successors"),
    ("pyopenjtalk._context_reading", "_SWORD_HILT_PREDECESSORS", "ctx_sword_hilt_predecessors"),
    ("pyopenjtalk._context_reading", "_TOOL_HANDLE_PREDECESSORS", "ctx_tool_handle_predecessors"),
    ("pyopenjtalk._context_reading", "_YEAR_NUMERAL_CHARACTERS", "ctx_year_numeral_characters"),
    ("pyopenjtalk._context_reading", "_ZEN_PREDECESSORS", "ctx_zen_predecessors"),
    ("pyopenjtalk._context_reading", "_ZEN_SUCCESSORS", "ctx_zen_successors"),
]


def cstr(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def emit_set(name, values):
    # POD rows (constant data: cheap to compile, unlike std::string initializer lists), hashed on first use
    vals = sorted(values)
    assert all(isinstance(v, str) for v in vals), name
    body = "\n".join("        " + cstr(v) + "," for v in vals)
    return [f"inline const std::unordered_set<std::string>& set_{name}() {{",
            f"    static const char* const rows[] = {{\n{body}\n    }};",
            "    static const std::unordered_set<std::string> s(std::begin(rows), std::end(rows));", "    return s;", "}",
            ""]


def emit_map(name, d):
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()), name
    body = "\n".join(f"        {{{cstr(k)}, {cstr(v)}}}," for k, v in sorted(d.items()))
    return [f"inline const std::unordered_map<std::string, std::string>& map_{name}() {{",
            "    struct Row {", "        const char *k, *v;", "    };",
            f"    static const Row rows[] = {{\n{body}\n    }};",
            "    static const std::unordered_map<std::string, std::string> m = [] {",
            "        std::unordered_map<std::string, std::string> r;", "        r.reserve(std::size(rows));",
            "        for (const Row& x : rows)", "            r.emplace(x.k, x.v);", "        return r;", "    }();",
            "    return m;", "}", ""]


def emit_map_of_sets(name, d):
    out = [f"inline const std::unordered_map<std::string, std::unordered_set<std::string>>& mapset_{name}() {{",
           "    static const std::unordered_map<std::string, std::unordered_set<std::string>> m = {"]
    for k, vs in sorted(d.items()):
        out.append(f"        {{{cstr(k)}, {{{', '.join(cstr(v) for v in sorted(vs))}}}}},")
    out += ["    };", "    return m;", "}", ""]
    return out


def main():
    ver = getattr(pyopenjtalk, "__version__", "?")
    if ver != "0.4.1-post11":
        sys.exit(f"expected pyopenjtalk-plus 0.4.1.post11, got {ver}")
    from pyopenjtalk import _known_symbols
    units = {"ｇ": ("グラム", 1, 3, "C1"), "ｍ": ("メートル", 0, 4, "C2"), "ｔ": ("トン", 1, 2, "C3"),
             "ｌ": ("リットル", 0, 4, "C2")}  # openjtalk.pyx _UNIT_LETTER_COUNTERS (cdef module: not importable)
    out = ["// src/pokka_ja_tables.h -- GENERATED by tools/gen_pokka_ja_tables.py from pyopenjtalk-plus "
           f"{ver}; do not edit.", "#pragma once", "#include <string>", "#include <unordered_map>",
           "#include <iterator>", "#include <unordered_set>", "#include <vector>", "", "namespace pokka_ja {", "namespace tables {", "",
           "// pyopenjtalk/_known_symbols.py KNOWN_SYMBOL_FEATURES[ch][3]"]
    out += emit_map("known_symbol_feature", {k: v[3] for k, v in _known_symbols.KNOWN_SYMBOL_FEATURES.items()})
    out += ["inline const char* known_symbol_feature(const std::string& ch) {",
            "    auto it = map_known_symbol_feature().find(ch);",
            "    return it == map_known_symbol_feature().end() ? nullptr : it->second.c_str();", "}", "",
            "// openjtalk.pyx _UNIT_LETTER_COUNTERS", "struct UnitCounter {", "    const char* letter;",
            "    const char* read;", "    int acc, mora_size;", "    const char* chain_rule;", "};",
            "static const UnitCounter kUnitCounters[] = {"]
    for k, (r, a, m, c) in units.items():
        out.append(f"    {{{cstr(k)}, {cstr(r)}, {a}, {m}, {cstr(c)}}},")
    out += ["};", "inline const UnitCounter* unit_letter_counter(const std::string& s) {",
            "    for (const auto& u : kUnitCounters)", "        if (s == u.letter)", "            return &u;",
            "    return nullptr;", "}", ""]
    for mod, attr, name in CONSTANTS:
        v = getattr(importlib.import_module(mod), attr)
        out.append(f"// {mod}.{attr}")
        out += emit_map(name, v) if isinstance(v, dict) else emit_set(name, v)
    import pyopenjtalk._context_reading as ctx
    out.append("// pyopenjtalk._context_reading._BODY_KARADA_SUCCESSORS")
    out += emit_map_of_sets("ctx_body_karada_successors", ctx._BODY_KARADA_SUCCESSORS)
    out += ["// pyopenjtalk._context_reading._ADJACENT_WORD_READINGS (ordered: the first matching entry wins)",
            "struct AdjacentReading {", "    const char* pos_group1;              // nullptr = None",
            "    std::unordered_set<std::string> previous, following; // empty + has_* false = None",
            "    bool has_previous, has_following;", "    const char* reading;", "    const char* pron; // nullptr = None",
            "};",
            "inline const std::unordered_map<std::string, std::vector<AdjacentReading>>& ctx_adjacent_word_readings() {",
            "    static const std::unordered_map<std::string, std::vector<AdjacentReading>> m = {"]
    def opt(x):
        return "nullptr" if x is None else cstr(x)
    def sset(x):
        return "{}" if x is None else "{" + ", ".join(cstr(v) for v in sorted(x)) + "}"
    for k, rows in sorted(ctx._ADJACENT_WORD_READINGS.items()):
        items = ", ".join(f"{{{opt(r[0])}, {sset(r[1])}, {sset(r[2])}, {str(r[1] is not None).lower()}, "
                          f"{str(r[2] is not None).lower()}, {cstr(r[3])}, {opt(r[4])}}}" for r in rows)
        out.append(f"        {{{cstr(k)}, {{{items}}}}},")
    out += ["    };", "    return m;", "}", ""]
    out += ["// pyopenjtalk._context_reading._COMPOUND_SUFFIX_READINGS: (reading, pron | None, required pos_group1 | None)",
            "struct SuffixReading {", "    const char* reading;", "    const char* pron;", "    const char* pos_group1;", "};",
            "inline const std::unordered_map<std::string, SuffixReading>& ctx_compound_suffix_readings() {",
            "    static const std::unordered_map<std::string, SuffixReading> m = {"]
    for k, (r, pr, pg) in sorted(ctx._COMPOUND_SUFFIX_READINGS.items()):
        out.append(f"        {{{cstr(k)}, {{{cstr(r)}, {opt(pr)}, {opt(pg)}}}}},")
    out += ["    };", "    return m;", "}", ""]
    out += ["} // namespace tables", "} // namespace pokka_ja", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
