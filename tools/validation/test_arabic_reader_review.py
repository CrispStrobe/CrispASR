import json
from pathlib import Path
import unittest

from arabic_reader_review import review_case, review_receipt


class ArabicReaderReviewTests(unittest.TestCase):
    def test_reads_historical_totals_without_inventing_per_offer_outcomes(self):
        root = Path(__file__).resolve().parents[2]
        artifact = root / 'docs/validation/arabic-reader-ubuntu-52262604042.json'
        report = review_receipt(json.loads(artifact.read_bytes()))
        self.assertEqual(len(report['cases']), 15)
        self.assertEqual(report['suggestions'], 9)
        self.assertEqual(report['outcomes'], {'aggregate_only': 9})
        self.assertEqual(report['suggestion_effect']['internal'], {'fixes': 1, 'regressions': 0})
        self.assertEqual(report['suggestion_effect']['final'], {'fixes': 0, 'regressions': 1})
        self.assertTrue(all('offers' not in row for row in report['cases']))

    def test_classifies_per_offer_with_coverage_and_retains_unattributed_changes(self):
        row = {
            'ref': 'test',
            'suggestions': 5,
            'offered': [
                {'word_index': 0, 'reference_positions': {'internal': 1, 'final': 1}},
                {'word_index': 1, 'reference_positions': {'internal': 1}},
                {'word_index': 2, 'reference_positions': {}},
                {'word_index': 3},
                {'word_index': None, 'reference_positions': None},
            ],
            'scored_mark_changes': [
                {'word_index': 0, 'scope': 'internal', 'primary_hit': False, 'suggested_hit': True},
                {'word_index': 0, 'scope': 'final', 'primary_hit': True, 'suggested_hit': False},
                {'word_index': 6, 'scope': 'internal', 'primary_hit': False, 'suggested_hit': True},
            ],
            'suggestion_effect': {
                'internal': {'fixes': 2, 'regressions': 0},
                'final': {'fixes': 0, 'regressions': 1},
            },
        }
        cases = review_receipt({'source': 'pinned', 'ggml': 'pinned', 'qatr': [],
                                'comparison': {'speech_agreement': [row]}})
        self.assertEqual(cases['outcomes'], {
            'mixed': 1, 'unchanged_score': 1, 'unscored': 1, 'unknown_coverage': 1, 'unmatched_span': 1,
        })
        self.assertEqual(cases['unattributed_changes'], 1)
        detail = cases['cases'][0]
        self.assertEqual(detail['offers'][0]['fixes'], 1)
        self.assertEqual(detail['offers'][0]['regressions'], 1)
        self.assertEqual(detail['unattributed_changes'], row['scored_mark_changes'][2:])

    def test_rejects_mismatched_offer_and_score_counts(self):
        row = {'ref': 'test', 'suggestions': 1, 'offered': []}
        with self.assertRaisesRegex(ValueError, 'suggestion count mismatch'):
            review_case('qatr', row)
        row['suggestions'] = 0
        row['suggestion_effect'] = {'final': {'fixes': 1, 'regressions': 0}}
        with self.assertRaisesRegex(ValueError, 'score transition mismatch'):
            review_case('speech_agreement', row)

    def test_rejects_failed_native_report(self):
        with self.assertRaisesRegex(ValueError, 'no passing native'):
            review_receipt({'native': {'status': 'FAIL'}})


if __name__ == '__main__':
    unittest.main()
