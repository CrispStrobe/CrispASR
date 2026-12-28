"""tools/check-windows-macro-names.py finds identifiers, and only those."""

import importlib.util
import pathlib
import unittest

PATH = pathlib.Path(__file__).resolve().parent.parent / "tools" / "check-windows-macro-names.py"
spec = importlib.util.spec_from_file_location("check_windows_macro_names", PATH)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class WindowsMacroNames(unittest.TestCase):
    def test_identifiers(self):
        self.assertEqual(check.uses("std::vector<Job> small;\nint x;\nx = near + far;\n"),
                         [(1, "small"), (3, "near"), (3, "far")])

    def test_other_text(self):
        for code in ("// a small one\n", "/* near\n far */\n", 'f("small \\" near");\n', "smaller = nearest;\n",
                     'R"(small " near)";\n', 'R"x(far )" near)x";\n'):
            with self.subTest(code):
                self.assertEqual(check.uses(code), [])

    def test_line_numbers_and_digit_separators(self):
        self.assertEqual(check.uses("/* a\n b */\nint n = 1'000; int far = 2'000;\n"), [(3, "far")])


if __name__ == "__main__":
    unittest.main()
