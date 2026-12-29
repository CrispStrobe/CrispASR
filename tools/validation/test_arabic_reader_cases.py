import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import arabic_reader_cases as reader
from arabic_reader_cases import (mark_preservation, offered_readings, protection_control,
                                 scores, suggestion_effect, suggestion_preview)


class ArabicReaderEvidenceTests(unittest.TestCase):
    def test_exact_consensus_excludes_disagreements_and_unmarked_words(self):
        rows = [{'transcription': 'رَدَّ عَلَم في وَجَدَ'}, {'transcription': 'رَدَّ عِلْم في وَجَدَ'}]
        methods = {'ichkil': 'رَدَّ عَلَم في وُجِدَ', 'tashkeel': 'رُدَّ عِلْم في وَجَدَ',
                   'suggestions_preview': 'رُدَّ عَلَم في وَجَدَ'}
        result = reader.exact_speech_words(rows, methods)
        self.assertEqual(result['total'], 2)
        self.assertEqual(result['hits'], dict.fromkeys(methods, 1))
        self.assertEqual(result['fixes'], [3])
        self.assertEqual(result['regressions'], [0])

    def test_offline_export_receipt_matches_earlier_word_counts(self):
        docs = Path(__file__).resolve().parents[2] / 'docs' / 'validation'
        earlier = json.loads((docs / 'arabic-reader-prose-20261228.json').read_text())
        audit = json.loads((docs / 'arabic-reader-prose-preservation-20261228.json').read_text())
        self.assertEqual(audit['qatr_sha256'], reader.QATR[-1])
        for key in ('font_export_sha256', 'font_rules_sha256'):
            self.assertEqual(audit[key], earlier[key])
        self.assertEqual({ref: [row['words'], row['verbatim']] for ref, row in audit['cases'].items()},
                         earlier['qatr_protected_total_and_unchanged'])
        for key, value in audit['totals'].items():
            self.assertEqual(value, sum(row[key] for row in audit['cases'].values()))
        self.assertEqual(audit['totals']['missing_marks'], 0)
        self.assertEqual(audit['totals']['conflicting_vowels'], 0)

    def test_offline_audit_rejects_bad_hash_before_export(self):
        with TemporaryDirectory() as tmp, patch.object(reader, 'export_prose') as export:
            (Path(tmp) / 'qatr.csv').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'Unexpected bytes'):
                reader.offline_prose_audit(Path(tmp))
            export.assert_not_called()

    def test_source_marks_are_compared_per_letter_on_premarked_words_only(self):
        original = 'عَلَم عَلَم عِلم رَدَّ كَتب علم.'
        output = 'عَلَم عَلَمٌ عَلَم رَدَّ كتَب عِلْم.'
        self.assertEqual(mark_preservation(original, output), {
            'words': 5, 'verbatim': 1, 'equivalent': 1, 'additions_only': 1,
            'lost_or_replaced': 2, 'supplied_marks': 9, 'missing_marks': 2,
            'added_marks': 4, 'conflicting_vowels': 0,
        })
        self.assertEqual(mark_preservation('عِلم', 'عَِلم')['conflicting_vowels'], 1)
        with self.assertRaisesRegex(ValueError, 'base text'):
            mark_preservation(original, output[:-1])

    def test_added_marks_still_fail_a_whole_word_lock(self):
        text = 'عِلم'
        rendered = {'ichkil': text, 'tashkeel': text, 'prose_export': 'عِلْم'}
        result = protection_control('fixture', text, rendered)
        self.assertEqual(result['protected_total_and_unchanged']['prose_export'], (1, 0))
        self.assertEqual(result['mark_preservation']['prose_export']['additions_only'], 1)
        for model in ('ichkil', 'tashkeel'):
            with self.assertRaisesRegex(ValueError, model):
                protection_control('fixture', text, {**rendered, model: 'عِلْم'})

    def test_links_a_fix_and_regression_to_repeated_words_by_utf8_span(self):
        source = 'α علم ثم علم!'
        primary = 'α عَلَم ثم عِلْمُ!'
        rows = []
        for start, old, suggestion in (
            (source.index('علم'), 'عَلَم', 'عِلْم'),
            (source.rindex('علم'), 'عِلْمُ', 'عِلْم'),
        ):
            rows.append({
                'input': [len(source[:start].encode()), len('علم'.encode())],
                'output': [len(primary[:primary.index(old)].encode()), len(old.encode())],
                'text': old,
                'second_opinion': suggestion,
            })
        reviewed = {'words': rows}
        preview = suggestion_preview({'text': primary}, reviewed)
        self.assertEqual(preview, 'α عِلْم ثم عِلْم!')

        gold = [(0, 0, frozenset('ِ'), 'internal'), (2, 2, frozenset('ُ'), 'final')]
        offered = offered_readings(source, reviewed, gold)
        self.assertEqual([row['input'] for row in offered], [[3, 6], [15, 6]])
        self.assertEqual([row['word_index'] for row in offered], [0, 2])
        self.assertEqual([row['reference_positions'] for row in offered], [{'internal': 1}, {'final': 1}])
        self.assertEqual([row['original'] for row in offered], ['علم', 'علم'])
        self.assertEqual([row['primary'] for row in offered], ['عَلَم', 'عِلْمُ'])
        self.assertEqual([row['suggestion'] for row in offered], ['عِلْم', 'عِلْم'])

        effect, changes = suggestion_effect(source, primary, preview, gold)
        self.assertEqual(effect, {
            'internal': {'fixes': 1, 'regressions': 0},
            'final': {'fixes': 0, 'regressions': 1},
        })
        self.assertEqual(changes, [
            {'word_index': 0, 'letter_index': 0, 'scope': 'internal',
             'reference_marks': ['ِ'], 'primary_marks': ['َ'], 'suggested_marks': ['ِ'],
             'primary_hit': False, 'suggested_hit': True},
            {'word_index': 2, 'letter_index': 2, 'scope': 'final',
             'reference_marks': ['ُ'], 'primary_marks': ['ُ'], 'suggested_marks': [],
             'primary_hit': True, 'suggested_hit': False},
        ])

    def test_retains_changes_that_do_not_change_reference_recovery(self):
        source = 'علم'
        gold = [(0, 2, frozenset('ُ'), 'final'), (0, 2, frozenset('ُ'), 'grammatical')]
        primary = 'عِلْمُ'
        preview = 'عِلْمُّ'
        effect, changes = suggestion_effect(source, primary, preview, gold)
        self.assertEqual(effect['final'], {'fixes': 0, 'regressions': 0})
        self.assertEqual(effect['grammatical'], {'fixes': 0, 'regressions': 1})
        self.assertEqual(changes[0]['suggested_marks'], ['ُ', 'ّ'])
        self.assertTrue(changes[0]['suggested_hit'])
        self.assertEqual(scores(source, preview, gold), {
            'final': {'hit': 1, 'total': 1},
            'grammatical': {'hit': 0, 'total': 1},
        })

    def test_preserves_an_offer_even_without_an_exact_scoring_word_span(self):
        rows = {'words': [{'input': [2, 4], 'text': 'لَم', 'second_opinion': 'لِم'}]}
        self.assertEqual(offered_readings('علم', rows), [
            {'input': [2, 4], 'word_index': None, 'reference_positions': None,
             'original': 'لم', 'primary': 'لَم', 'suggestion': 'لِم'},
        ])


if __name__ == '__main__':
    unittest.main()
