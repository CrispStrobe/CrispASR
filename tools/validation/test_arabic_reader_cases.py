import unittest

from arabic_reader_cases import offered_readings, scores, suggestion_effect, suggestion_preview


class ArabicReaderEvidenceTests(unittest.TestCase):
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
