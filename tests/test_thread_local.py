"""A thread_local object with a destructor corrupts the heap when built with MinGW.

src/core/thread_object.h explains why and has the type to use instead.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WITH_DESTRUCTOR = re.compile(
    r"\bthread_local\s+(?:const\s+)?std::(?:vector|basic_string|string|map|set|unordered_\w+|deque|list|function|"
    r"unique_ptr|shared_ptr|\w*stream|regex|thread)\b(?!.*>\s*\*)"
)


def sources():
    for folder in ("src", "examples/cli", "crisp_audio/src", "crisp_punc", "crisp_truecase", "crisp_lid", "glint/src"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix in {".cpp", ".h", ".hpp", ".cc"} and path.name not in {"miniaudio.h", "thread_object.h"}:
                yield path


class ThreadLocal(unittest.TestCase):
    def test_objects_with_a_destructor_use_the_wrapper(self):
        found = [
            f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
            for path in sources()
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
            if WITH_DESTRUCTOR.search(line.split("//")[0])
        ]
        self.assertEqual(found, [], "use core_tls::object from src/core/thread_object.h")

    def test_the_pattern(self):
        for line in ("static thread_local std::vector<float> a;", "thread_local std::string s;"):
            self.assertTrue(WITH_DESTRUCTOR.search(line), line)
        for line in (
            "static thread_local core_tls::object<std::vector<float>> a;",
            "static thread_local std::vector<float>* p = nullptr;",
            "static thread_local float x[4];",
        ):
            self.assertFalse(WITH_DESTRUCTOR.search(line), line)


if __name__ == "__main__":
    unittest.main()
