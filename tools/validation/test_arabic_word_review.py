import unittest
from pathlib import Path

from verify_arabic_word_review import read, review_counts, verify


class WordReview(unittest.TestCase):
    def test_frozen_sample(self):
        folder = Path(__file__).resolve().parents[2] / 'docs/validation'
        report = read(folder / 'arabic-word-review-20261230.json')
        verify(report, read(folder / 'arabic-balanced-diagnostic-20261229.json'))
        self.assertEqual(review_counts(report['word_review']['sample']), {
            'duplicate_fathatan': 5,
            'negative_particle_fatha': 14,
            'context_review': 5,
        })

    def test_context_controls(self):
        pairs = [
            ('فَلَا', 'فَلا'),          # Optional fatḥa, blinded order reversed.
            ('وَلا', 'فَلَا'),          # Different conjunctions.
            ('وَلا', 'وَلِا'),          # Kasra cannot replace fatḥa.
            ('نَفْساً', 'نَفْسًا'),     # Two valid positions for a single mark.
            ('نَفْساً', 'نَفْسًاً'),    # A true duplicate.
        ]
        self.assertEqual(review_counts({'readings': pair} for pair in pairs), {
            'duplicate_fathatan': 1,
            'negative_particle_fatha': 1,
            'context_review': 3,
        })


if __name__ == '__main__':
    unittest.main()
