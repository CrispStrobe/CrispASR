"""Independent controls for overlap benchmark scoring and result integrity."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_cohere_overlap as bench


class ScoringTests(unittest.TestCase):
    def test_false_period_and_capital_are_not_hidden_by_wer(self):
        score = bench.score_text("We went to conduct interviews today.",
                                 "We went to conduct. Interviews today.")
        self.assertEqual(score["word_errors"], 0)
        self.assertEqual(score["casing_errors"], 1)
        self.assertEqual(score["false_sentence_breaks"], 1)
        self.assertEqual(score["missing_sentence_breaks"], 0)

    def test_german_nouns_are_case_sensitive(self):
        score = bench.score_text("Wir trafen Anna im Netzwerk, das weiter bestand.",
                                 "Wir trafen anna im Netzwerk. Das weiter bestand.")
        self.assertEqual(score["word_errors"], 0)
        self.assertEqual(score["casing_errors"], 2)
        self.assertEqual(score["false_sentence_breaks"], 1)

    def test_word_edit_counts(self):
        for hypothesis, counts in [
            ("one three", (0, 1, 0)),
            ("one two extra three", (0, 0, 1)),
            ("one other three", (1, 0, 0)),
            ("", (0, 3, 0)),
        ]:
            with self.subTest(hypothesis=hypothesis):
                score = bench.score_text("one two three", hypothesis)
                self.assertEqual(tuple(score[k] for k in
                                       ("substitutions", "deletions", "insertions")), counts)
                self.assertEqual(score["word_errors"], sum(counts))

    def test_decimal_and_unicode_normalization(self):
        score = bench.score_text("Über 3.5 Euro. Es geht.", "U\u0308ber 3.5 Euro Es geht.")
        self.assertEqual(score["word_errors"], 0)
        self.assertEqual(score["casing_errors"], 0)
        self.assertEqual(score["false_sentence_breaks"], 0)
        self.assertEqual(score["missing_sentence_breaks"], 1)

    def test_inserted_words_exclude_ambiguous_gap_scoring(self):
        score = bench.score_text("one two.", "one. extra two.")
        self.assertEqual(score["insertions"], 1)
        self.assertEqual(score["sentence_gaps_compared"], 1)
        self.assertEqual(score["false_sentence_breaks"], 0)

    def test_empty_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            bench.score_text("...", "speech")


class IntegrityTests(unittest.TestCase):
    def result(self):
        return dict(text="hello world", tokens=[1, 2], logprobs=[-.1, -.2],
                    words=[["hello", .1, .5], ["world", .6, 1.0]], align_error="")

    def test_valid(self):
        self.assertEqual(bench.integrity(self.result(), 1), [])

    def test_duplicated_timestamp(self):
        result = self.result()
        result["words"][1][1:] = [.1, .5]
        self.assertTrue(any("overlapping/reversed" in x for x in bench.integrity(result, 1)))

    def test_incomplete_timing_and_nonfinite_logprob(self):
        result = self.result()
        result["words"].pop()
        result["logprobs"][0] = None
        errors = bench.integrity(result, 1)
        self.assertIn("non-finite token logprob", errors)
        self.assertIn("transcript/timed-word lexical mismatch", errors)


if __name__ == "__main__":
    unittest.main()
