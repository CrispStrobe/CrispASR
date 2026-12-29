import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arabic_mixed as mixed


class MixedTests(unittest.TestCase):
    def test_select_balanced_gains_only(self):
        def score(m, c):
            return dict(modern=m, marks=1000, classical=c, words=100)
        history = [score(700, 60), score(980, 59), score(699, 90)]
        self.assertEqual(mixed.choose(history), 0)
        history.extend([score(740, 60), score(710, 64), score(710, 64)])
        self.assertEqual(mixed.choose(history), 4)

    def test_exact_excludes_unmarked_and_unsupported(self):
        ids = [2, 3, 1, 4, 1, 3, 2, 1, 4]
        gold = [1, 0, -100, -100, -100, 1, -100, -100, 2]
        pred = [1, 2, 0, 0, 0, 1, 0, 0, 2]
        self.assertEqual(mixed.exact(ids, gold, pred), (1, 2))
        self.assertEqual(mixed.exact(ids+[0, 0], gold+[-100]*2, gold+[0, 0]), (2, 2))

    def test_windows_keep_pilot_blank_targets(self):
        row = [('ab', [1, 0]), ('c', [0]), ('de', [0, 2])]
        first, last = mixed.windows(row, 4)
        self.assertEqual(last, row[2:])
        codec = SimpleNamespace(IDS={'a': 2, 'b': 3, ' ': 1, 'c': 4})
        self.assertEqual(mixed.sample(first, codec), ('ab c', [2, 3, 1, 4], [1, 0, -100, -100]))

    def test_exclude_heldout_and_development_from_replay(self):
        codec = SimpleNamespace(WINDOW=128, IDS={c: i for i, c in enumerate('abcd', 2)},
                                keys=lambda row: {row[0][0]})
        def data(folder, name, digest, codec):
            for word in ('ab' if name == mixed.DEV else 'abcd'):
                yield [(word, [1])]
        with patch.object(mixed, 'rows', data):
            train, dev = mixed.prepare(None, codec, {'a', 'd'})
        self.assertEqual([x[0] for x in train], ['c'])
        self.assertEqual([x[0] for x in dev], ['b'])

    def test_receipt_rejects_modern_only_gain(self):
        from pathlib import Path
        from verify_arabic_mixed import read, verify
        docs = Path(__file__).resolve().parents[2]/'docs/validation'
        report = read(docs/'arabic-mixed-adapt-20261229.json')
        prose = read(docs/'arabic-prose-adapt-20261229.json')
        reference = read(docs/'arabic-prose-classical-20261229.json')
        verify(report, None, prose, reference)
        report['selected'] = 4
        with self.assertRaisesRegex(ValueError, 'Wrong checkpoint'):
            verify(report, None, prose, reference)
