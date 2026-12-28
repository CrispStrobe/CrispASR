#!/usr/bin/env python3
"""Names that <windows.h> defines as macros must not be used as identifiers.

The Windows headers contain `#define small char` (rpcndr.h), `#define near` and
`#define far` (minwindef.h), and a few more. In a file that includes <windows.h>,

    std::vector<Job> small;

therefore reads `std::vector<Job> char;` and does not compile. No Linux or macOS
build shows it, and the Windows build is one of the last checks of a pull request
to get a runner. A header with such a name breaks only once a file includes it
together with <windows.h>, so the rule covers every file and not only those that
include <windows.h> today.

Comments, strings and character constants do not count.

Usage:
    python tools/check-windows-macro-names.py [FILE_OR_DIR ...]
"""

from __future__ import annotations

import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOTS = [
    "src", "examples/cli", "examples/server", "examples/crispasr-quantize", "include",
    "crisp_audio", "crisp_lid", "crisp_punc", "crisp_truecase", "glint",
]  # fmt: skip
SKIP_DIRS = {"ggml", "third_party", "build", ".git"}
SOURCE_EXT = (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp")

NAMES = re.compile(r"\b(small|near|far|hyper|pascal|cdecl)\b")
NOT_CODE = re.compile(
    r'R"(?P<d>[^()\\\s]*)\(.*?\)(?P=d)"'  # raw string
    r"|//[^\n]*"
    r"|/\*.*?\*/"
    r'|"(?:\\.|[^"\\\n])*"'
    r"|(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])+'",  # not the ' in 1'000
    re.S,
)


def uses(text: str) -> list[tuple[int, str]]:
    """(line, name) of every use as an identifier."""
    code = NOT_CODE.sub(lambda m: " " + "\n" * m[0].count("\n"), text)
    return [(code.count("\n", 0, m.start()) + 1, m[1]) for m in NAMES.finditer(code)]


def files(roots: list[str]):
    for root in roots:
        if os.path.isfile(root):
            yield root
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            yield from (os.path.join(dirpath, f) for f in sorted(filenames) if f.endswith(SOURCE_EXT))


def main() -> int:
    checked = problems = 0
    for path in files(sys.argv[1:] or [os.path.join(REPO, d) for d in DEFAULT_ROOTS]):
        checked += 1
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line, name in uses(fh.read()):
                problems += 1
                print(
                    f"FAIL  {os.path.relpath(path, REPO)}:{line}: `{name}` is a macro in <windows.h>; use another name",
                    file=sys.stderr,
                )
    if checked == 0:
        # A checker that examined nothing must not report success.
        print("error: no source files found", file=sys.stderr)
        return 2
    if problems:
        print(f"\n{problems} problem(s) in {checked} files", file=sys.stderr)
        return 1
    print(f"RESULT: PASS — {checked} files, no identifier that <windows.h> defines as a macro")
    return 0


if __name__ == "__main__":
    sys.exit(main())
