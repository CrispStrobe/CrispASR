import unittest

from arabic_classical import paired, reports


class ClassicalTests(unittest.TestCase):
    def test_exact_changes_exclude_unmarked_and_unsupported(self):
        gold = [('ab', [1, 0]), ('c', [2]), ('d', [0]), ('ef', [-1, 1])]
        other = [('ab', [1, 1]), ('c', [0]), ('d', [2]), ('ef', [0, 1])]
        self.assertEqual(paired(gold, other[:1]+gold[1:], gold[:1]+other[1:]),
                         {'fixes': 1, 'regressions': 1})

    def test_alignment(self):
        with self.assertRaises(ValueError):
            paired([('a', [1])], [('b', [1])], [('a', [1])])
        with self.assertRaises(ValueError):
            paired([('a', [1])], [], [])

    def test_duplicate_reports_across_volumes(self):
        class Codec:
            @staticmethod
            def words(text):
                return [(w.lower(), [1]) for w in text.split()]
        taken = set()
        self.assertEqual(len(list(reports(b'1,A B\n2,\n3,a b', Codec, taken))), 1)
        self.assertEqual(list(reports(b'4,a b\n5,c', Codec, taken)), [('c', [('c', [1])])])

    def test_paired_receipt_matches_adaptation(self):
        import json
        from pathlib import Path
        from arabic_classical import VOLUMES
        folder = Path(__file__).resolve().parents[2] / 'docs/validation'
        adapt = json.loads((folder/'arabic-prose-adapt-20261229.json').read_text(encoding='utf-8'))
        result = json.loads((folder/'arabic-prose-classical-20261229.json').read_text(encoding='utf-8'))
        self.assertEqual(result['trial'], adapt['candidate'])
        self.assertEqual(result['pilot'], adapt['inputs']['arabic-q8_0.gguf'])
        self.assertEqual(set(result['works']), set(VOLUMES))
        for filename, row in result['works'].items():
            digest, words = VOLUMES[filename]
            self.assertEqual(row['sha256'], digest)
            for key in ('pilot', 'trial'):
                self.assertEqual(row[key]['words'], words)
            self.assertEqual(row['trial']['exact'] - row['pilot']['exact'],
                             row['fixes'] - row['regressions'])
