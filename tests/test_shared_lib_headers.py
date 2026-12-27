"""CrispEmbed builds crisp_audio, crisp_punc, crisp_lid and crisp_truecase from this repository against its own src/core.

A header that only CrispASR has must stay behind __has_include there, or CrispEmbed no longer builds.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = ("crisp_audio", "crisp_punc", "crisp_lid", "crisp_truecase")
# src/core headers that CrispEmbed has too. Add one here only after it is in CrispEmbed's main branch.
SHARED = set("""bert_norm.h bert_pretok.h env_gate.h ggml_cpu_backend.h gguf_loader.h gpu_backend_pref.h mel.h punct_marks.h""".split())
INCLUDE = re.compile(r'^\s*#\s*include\s+"core/([^"]+)"')
CONDITION = re.compile(r'^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)')


def unguarded(text):
    """The headers that `text` includes outside of a branch that asked for a header with __has_include."""
    found, stack = [], []
    for line in text.splitlines():
        condition = CONDITION.match(line)
        if condition:
            word, rest = condition.groups()
            if word == "endif":
                stack.pop()
            else:
                if word in ("elif", "else"):
                    stack.pop()
                stack.append("__has_include" in rest and not re.search(r"!\s*__has_include", rest))
        include = INCLUDE.match(line)
        if include and not any(stack):
            found.append(include.group(1))
    return found


class SharedLibraryHeaders(unittest.TestCase):
    def test_libraries_only_need_shared_headers(self):
        sources = [p for lib in LIBRARIES for p in (ROOT / lib).rglob("*") if p.suffix in {".cpp", ".h", ".hpp", ".cc"}]
        self.assertTrue(sources)
        bad = [
            f"{path.relative_to(ROOT)}: core/{header}"
            for path in sorted(sources)
            if path.name != "cpu_conv_stem.h"  # included by audio_tower.cpp behind a guard
            for header in unguarded(path.read_text(encoding="utf-8", errors="replace"))
            if header not in SHARED
        ]
        self.assertEqual(bad, [], "CrispEmbed does not have these headers; use __has_include")

    def test_the_check(self):
        self.assertEqual(unguarded('#include "core/a.h"\n'), ["a.h"])
        self.assertEqual(unguarded('#if __has_include("core/a.h")\n#include "core/a.h"\n#endif\n'), [])
        self.assertEqual(unguarded('#if __has_include("core/a.h")\n#else\n#include "core/b.h"\n#endif\n'), ["b.h"])
        self.assertEqual(unguarded('#ifdef X\n#include "core/a.h"\n#endif\n#include "core/b.h"\n'), ["a.h", "b.h"])


if __name__ == "__main__":
    unittest.main()
