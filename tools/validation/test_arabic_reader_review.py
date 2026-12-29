import json
from pathlib import Path
import unittest

from arabic_reader_review import review_case, review_receipt, whole_word_agreement


class ArabicReaderReviewTests(unittest.TestCase):
    def test_followup_keeps_the_pilot_out_and_reports_both_panels(self):
        docs = Path(__file__).resolve().parents[2] / 'docs/validation'
        data = json.loads((docs / 'arabic-reader-kaggle-v3-20261229.json').read_bytes())
        pilot = json.loads((docs / 'arabic-reader-kaggle-v2-20261228.json').read_bytes())
        for key in ('source', 'ggml', 'inputs'):
            self.assertEqual(data[key], pilot[key])
        report = review_receipt(data)
        self.assertEqual(len(report['cases']), 123)
        self.assertEqual(report['suggestions'], 27)
        self.assertEqual(report['unattributed_changes'], 0)
        for name, expected in [('same_criteria', (174, 104, 85, 103, 2, 3)),
                               ('broader', (151, 82, 58, 76, 0, 6))]:
            panel = report['panels'][name]
            scores = panel['scores']['exact_words']
            self.assertEqual((scores['total'], scores['ichkil'], scores['tashkeel'],
                              scores['suggestions_preview'], panel['fixes'], panel['regressions']), expected)
        data['comparison']['broader'][0]['ref'] = '5'
        with self.assertRaisesRegex(ValueError, 'Repeated speech prompt'):
            review_receipt(data)

    def test_partial_improvement_is_not_an_exact_word(self):
        offer = {'input': [0, 6], 'word_index': 0, 'original': 'وجد',
                 'primary': 'وُجِدَ', 'suggestion': 'وَجِدَ'}
        rows = [{'speaker_id': i, 'transcription': 'وَجَدَ'} for i in range(3)]
        result = whole_word_agreement(offer, 'وجد', rows)
        self.assertEqual(result['outcome'], 'both_miss')
        self.assertEqual(result['reference'], 'وَجَدَ')
        self.assertEqual(whole_word_agreement(dict(offer, suggestion='وَجَدَ'), 'وجد', rows)['outcome'],
                         'correction')
        rows[0]['transcription'] = 'وُجِدَ'
        self.assertEqual(whole_word_agreement(offer, 'وجد', rows)['outcome'], 'no_consensus')
        with self.assertRaisesRegex(ValueError, 'span'):
            whole_word_agreement(dict(offer, input=[1, 6]), 'وجد', rows)

    def test_repeated_words_and_reordered_marks(self):
        offer = {'input': [5, 4], 'word_index': 1, 'original': 'رد',
                 'primary': 'رَدَّ', 'suggestion': 'رُدَّ'}
        rows = [{'speaker_id': i, 'transcription': 'رُدَّ رَدَّ'} for i in range(3)]
        self.assertEqual(whole_word_agreement(offer, 'رد رد', rows)['outcome'], 'regression')
        self.assertEqual(whole_word_agreement(offer, 'رد رد', rows[:2])['outcome'], 'no_consensus')
        for row in rows:
            row['transcription'] = 'رُدَّ رد'
        self.assertEqual(whole_word_agreement(offer, 'رد رد', rows)['outcome'], 'unmarked')

    def test_standalone_receipt_agrees_with_ubuntu_on_every_shared_case(self):
        docs = Path(__file__).resolve().parents[2] / 'docs/validation'
        new = json.loads((docs / 'arabic-reader-kaggle-v2-20261228.json').read_bytes())
        old = json.loads((docs / 'arabic-reader-ubuntu-52262604042.json').read_bytes())['native']['result']
        for key in ('source', 'ggml'):
            self.assertEqual(new[key], old[key])
        self.assertEqual(new['probes'], old['cases'])
        self.assertEqual(new['inputs']['ichkil-q8_0.gguf'], old['weights']['ichkil'])
        self.assertEqual(new['inputs']['arabic-q8_0.gguf'], old['weights']['tashkeel'])
        for key in ('qatr', 'nahw'):
            file = 'qatr.csv' if key == 'qatr' else 'nahw.jsonl'
            self.assertEqual(new['inputs'][file], old['reader_cases'][key + '_sha256'])
        for domain, rows in old['reader_cases']['comparison'].items():
            for one, two in zip(rows, new['comparison'][domain], strict=True):
                for key in ('ref', 'suggestions', 'suggestion_effect'):
                    self.assertEqual(one[key], two[key])
                self.assertEqual({k: v for k, v in one['scores'].items() if k != 'prose_export'}, two['scores'])
        for one, two in zip(old['reader_cases']['qatr'], new['qatr'], strict=True):
            self.assertEqual((one['ref'], one['suggestions']), (two['ref'], two['suggestions']))
            for model in ('ichkil', 'tashkeel'):
                self.assertEqual(one['protected_total_and_unchanged'][model],
                                 two['protected_total_and_unchanged'][model])
                self.assertEqual(two['mark_preservation'][model]['missing_marks'], 0)
        review = review_receipt(new)
        self.assertEqual(review['outcomes'], {'unscored': 5, 'unchanged_score': 2, 'correction': 1, 'regression': 1})
        self.assertEqual(review['unattributed_changes'], 0)
        with self.assertRaisesRegex(ValueError, 'digest'):
            review_receipt(new, b'unverified transcript')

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
