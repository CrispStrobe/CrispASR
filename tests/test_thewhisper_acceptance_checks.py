"""Pure supplied-data controls; no model, backend or framework execution."""

import importlib.util
import math
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "thewhisper_acceptance_checks", ROOT / "tools/ci-heavy/thewhisper_acceptance_checks.py")
CHECKS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKS)


class LogitAcceptance(unittest.TestCase):
    def test_equal_known_vector(self):
        report = CHECKS.require_logits([3, 4], (3.0, 4.0))
        self.assertEqual(report["shape"], [2])
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["reference_l2_norm"], 5.0)
        self.assertAlmostEqual(report["cosine"], 1.0)
        self.assertEqual(report["relative_l2"], 0.0)
        self.assertEqual(report["norm_ratio"], 1.0)
        self.assertTrue(report["passed"])

    def test_scaled_vector_does_not_pass_cosine_alone(self):
        reference = [[1.0, -2.0], [3.0, -4.0]]
        actual = [[2.0, -4.0], [6.0, -8.0]]
        metrics = CHECKS.logit_metrics(reference, actual)
        self.assertAlmostEqual(metrics["cosine"], 1.0)
        self.assertAlmostEqual(metrics["relative_l2"], 1.0)
        self.assertAlmostEqual(metrics["norm_ratio"], 2.0)
        with self.assertRaises(CHECKS.AcceptanceError) as failure:
            CHECKS.require_logits(reference, actual)
        self.assertFalse(failure.exception.report["passed"])
        self.assertEqual(failure.exception.report["thresholds"], {
            "minimum_cosine": 0.999, "maximum_relative_l2": 0.02})

    def test_small_declared_error_passes(self):
        report = CHECKS.require_logits([1.0, 0.0], [1.01, 0.0])
        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["relative_l2"], 0.01)

    def test_wrong_direction_fails(self):
        with self.assertRaises(CHECKS.AcceptanceError):
            CHECKS.require_logits([1.0, 0.0], [0.0, 1.0])

    def test_equal_counts_do_not_hide_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            CHECKS.logit_metrics([[1, 2], [3, 4]], [1, 2, 3, 4])

    def test_empty_ragged_scalar_and_nonnumeric_rejected(self):
        for value in ([], [[], []], [[1], [2, 3]], 1, [True], ["1"], [None]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                CHECKS.logit_metrics(value, [1])

    def test_nonfinite_rejected_on_either_side(self):
        for value in (math.nan, math.inf, -math.inf):
            for reference, actual in (([value], [1]), ([1], [value])):
                with self.subTest(reference=reference, actual=actual), self.assertRaises(ValueError):
                    CHECKS.require_logits(reference, actual)

    def test_zero_norm_rejected_on_either_side(self):
        for reference, actual in (([0.0], [1.0]), ([1.0], [0.0]), ([0.0], [0.0])):
            with self.subTest(reference=reference, actual=actual), self.assertRaisesRegex(ValueError, "positive"):
                CHECKS.logit_metrics(reference, actual)

    def test_large_finite_vector_does_not_overflow_products(self):
        report = CHECKS.require_logits([1e200, -1e200], [1e200, -1e200])
        self.assertAlmostEqual(report["cosine"], 1.0)
        self.assertEqual(report["relative_l2"], 0.0)


class TranscriptAcceptance(unittest.TestCase):
    def test_case_punctuation_whitespace_and_width_normalization(self):
        reference, actual = "Hello, WORLD! １２３.", "hello world 123"
        report = CHECKS.require_transcript(reference, actual)
        self.assertEqual(report["raw_reference"], reference)
        self.assertEqual(report["raw_actual"], actual)
        self.assertEqual(report["normalized_actual"], "helloworld123")
        self.assertEqual(report["normalized_cer"], 0.0)

    def test_casefold_and_unicode_punctuation(self):
        self.assertTrue(CHECKS.require_transcript("Straße — Αθήνα，中文。", "STRASSE Αθήνα 中文")["passed"])

    def test_other_script_insertion_is_not_normalized_away(self):
        with self.assertRaises(CHECKS.AcceptanceError) as failure:
            CHECKS.require_transcript("hello 123", "hello 123Ж")
        self.assertEqual(failure.exception.report["raw_actual"], "hello 123Ж")
        self.assertIn("ж", failure.exception.report["normalized_actual"])

    def test_digits_and_scripts_survive(self):
        self.assertEqual(CHECKS.normalize_transcript("日本語 عربى Ж ٣ 3"), "日本語عربىж٣3")
        with self.assertRaises(CHECKS.AcceptanceError):
            CHECKS.require_transcript("word 123", "word 124")

    def test_symbol_insertion_is_not_normalized_away(self):
        with self.assertRaises(CHECKS.AcceptanceError):
            CHECKS.require_transcript("hello", "hello ☃")

    def test_empty_or_punctuation_only_rejected(self):
        for reference, actual in (("", "hello"), ("hello", ""), ("...", " ! "), ("", "")):
            with self.subTest(reference=reference, actual=actual), self.assertRaises(CHECKS.AcceptanceError):
                CHECKS.require_transcript(reference, actual)

    def test_nontext_input_rejected(self):
        with self.assertRaises(ValueError):
            CHECKS.require_transcript("hello", None)


if __name__ == "__main__":
    unittest.main()
