import unittest

from score_quality import ANCIENT, CONTROLS, passed, summarize


def fixture():
    def transcript():
        return dict(words=5, word_errors=0, letters=15, letter_errors=0, empty=0)

    return [dict(id=key, source=transcript(), port=transcript(), human=transcript(),
                 correlation=1, rms_db=-20, clipped_samples=0, samples=48000, asr_disagreement=0)
            for key in ANCIENT + CONTROLS]


class QualityTests(unittest.TestCase):
    def test_pooled_gate_never_uses_human_or_modern_voice(self):
        rows = fixture()
        rows[-1]["port"]["word_errors"] = 20
        rows[0]["port"]["word_errors"] = 4
        self.assertTrue(passed(summarize(rows)))
        rows[0]["port"]["word_errors"] = 5
        self.assertFalse(passed(summarize(rows)))

    def test_missing_and_duplicate_rows(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_invalid_signal_and_mismatched_labels(self):
        rows = fixture()
        rows[0]["correlation"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(rows)
        rows = fixture()
        rows[-1]["human"]["letters"] += 1
        with self.assertRaises(ValueError):
            summarize(rows)
