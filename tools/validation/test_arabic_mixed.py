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

    def test_balanced_keeps_budget_and_covers_both_pools(self):
        import random
        rng = random.Random(291229)
        counts = [0]*4414
        order = list(range(len(counts)))
        for _ in range(4):
            rng.shuffle(order)
            trial = mixed.balanced_order(order, 3601, counts)
            self.assertEqual(len(trial), len(order))
            for start in range(0, len(order), 48):
                group = trial[start:start+48]
                self.assertEqual(sum(i < 3601 for i in group)*2, len(group))
                self.assertEqual(len(group), len(set(group)))
            for pool in (counts[:3601], counts[3601:]):
                self.assertLessEqual(max(pool)-min(pool), 1)
        self.assertEqual(set(counts[:3601]), {2, 3})
        self.assertEqual(set(counts[3601:]), {10, 11})
        with self.assertRaises(ValueError):
            mixed.balanced_order([0, 1, 2], 1, [0]*3)

    def test_balanced_receipt_matches_original_budget(self):
        from pathlib import Path
        from verify_arabic_mixed import read, verify, verify_sampling
        docs = Path(__file__).resolve().parents[2]/'docs/validation'
        baseline = read(docs/'arabic-mixed-adapt-20261229.json')
        report = read(docs/'arabic-balanced-adapt-20261229.json')
        verify(report, None, read(docs/'arabic-prose-adapt-20261229.json'),
               read(docs/'arabic-prose-classical-20261229.json'))
        verify_sampling(report, baseline)
        report['sampling']['epochs'][0]['modern'] += 1
        with self.assertRaisesRegex(ValueError, 'Unbalanced epoch'):
            verify_sampling(report, baseline)
        report['sampling']['epochs'][0]['modern'] -= 1
        report['sampling']['epochs'][3]['classical_range'] = [9, 12]
        with self.assertRaisesRegex(ValueError, 'Uneven coverage'):
            verify_sampling(report, baseline)
        report['history'][0]['classical'] -= 1
        with self.assertRaisesRegex(ValueError, 'Changed version 6 development baseline'):
            verify_sampling(report, baseline)

    def test_diagnose_disjoint_groups_and_partial_changes(self):
        ids = [2, 3, 1, 4, 5, 1, 6, 7, 1, 8, 0]
        gold = [0, 1, -100, 4, 0, -100, 1, 2, -100, -100, -100]
        old = [0, 1, 0, 2, 0, 0, 1, 3, 0, 2, 0]
        new = [2, 3, 0, 4, 0, 0, 3, 2, 0, 1, 0]
        report = mixed.diagnose([(ids, gold, old)], [(ids, gold, new)])
        self.assertEqual(report['words'], {'fix': 1, 'loss': 1, 'miss': 1})
        self.assertEqual(report['groups']['loss'], {'final_mark+internal_blank': 1})
        self.assertEqual(report['groups']['fix'], {'internal_mark': 1})
        self.assertEqual(report['transitions']['final_mark:2:3'], {'fix': 1})
        self.assertEqual(report['transitions']['internal_blank:0:2'], {'loss': 1, 'word_loss': 1})
        self.assertEqual(report['positions']['final_blank']['total'], 1)
        with self.assertRaises(ValueError):
            mixed.diagnose([(ids, gold, old)], [(ids, gold, new[:-1])])

    def test_confident_blanks_only_on_internal_modern_targets(self):
        ids = [2, 3, 1, 4, 5, 6, 7, 8, 0, 0]
        gold = [1, 1, -100, 2, -100, 4, 0, 3, -100, -100]
        confidence = [.8, .9, .9, .79, .9, .95, .9, .9, .9, .9]
        self.assertEqual(mixed.protected_slots(ids, gold, confidence, .8), [0, 5])
        self.assertEqual(mixed.protected_slots([2], [1], [1.0], .8), [])
        with self.assertRaises(ValueError):
            mixed.protected_slots(ids, gold, [], .8)

    def test_paired_diagnostic_reproduces_balanced_run(self):
        from pathlib import Path
        from verify_arabic_diagnostic import read, verify
        docs = Path(__file__).resolve().parents[2]/'docs/validation'
        receipt = read(docs/'arabic-balanced-diagnostic-20261229.json')
        balanced = read(docs/'arabic-balanced-adapt-20261229.json')
        verify(receipt, balanced)
        receipt['changes'][0]['groups']['loss']['internal_blank'] -= 1
        with self.assertRaisesRegex(ValueError, 'Group count'):
            verify(receipt, balanced)

    def test_protected_training_preserves_sampler_and_selection(self):
        from pathlib import Path
        from verify_arabic_diagnostic import verify as diagnostic
        from verify_arabic_mixed import read, verify, verify_sampling
        docs = Path(__file__).resolve().parents[2]/'docs/validation'
        report = read(docs/'arabic-protected-adapt-20261229.json')
        balanced = read(docs/'arabic-balanced-adapt-20261229.json')
        verify(report, None, read(docs/'arabic-prose-adapt-20261229.json'),
               read(docs/'arabic-prose-classical-20261229.json'))
        verify_sampling(report, read(docs/'arabic-mixed-adapt-20261229.json'))
        diagnostic(report, balanced)
        report['protection']['epochs'][0]['protected'] = 0
        with self.assertRaisesRegex(ValueError, 'Invalid protection'):
            diagnostic(report, balanced)

    def test_word_review_samples_only_internal_blank_losses(self):
        from arabic_word_review import sample
        codec = SimpleNamespace(IDS={' ': 1, 'a': 2, 'b': 3}, LABELS=['', '\u064e', '\u0650'])
        ids = [2, 3, 1, 2, 3, 1, 2, 3, 0]
        gold = [0, 1, -100, 0, 1, -100, 0, 1, -100]
        new = [2, 1, 0, 2, 2, 0, 0, 2, 0]
        pilot, trial = [(ids, gold, gold)], [(ids, gold, new)]
        result = sample(mixed, codec, pilot, trial)
        self.assertEqual(result['population'], 1)
        self.assertEqual(result['transitions'], {'2': 1})
        row, = result['sample']
        self.assertEqual(row['start'], 0)
        self.assertEqual(set(row['readings']), {'abَ', 'aِbَ'})
        self.assertEqual(sample(mixed, codec, pilot, trial, limit=0)['sample'], [])

    def test_duplicate_fathatan_ignores_single_ending_conventions(self):
        from verify_arabic_word_review import duplicate_fathatan
        self.assertTrue(duplicate_fathatan('نَفْسًاً'))
        self.assertTrue(duplicate_fathatan('مُهِمًّاً'))
        self.assertFalse(duplicate_fathatan('نَفْسًا'))
        self.assertFalse(duplicate_fathatan('نَفْساً'))
        self.assertFalse(duplicate_fathatan('وَلَا'))

    def test_tanwin_receipt_rejects_double_counted_reference_endings(self):
        from pathlib import Path
        from verify_arabic_tanwin import read, verify
        docs = Path(__file__).resolve().parents[2]/'docs/validation'
        receipt = read(docs/'arabic-tanwin-20261230.json')
        baseline = read(docs/'arabic-balanced-adapt-20261229.json')
        verify(receipt, baseline)
        epoch = receipt['comparison']['penalty']['tanwin'][1]
        epoch['single'] = epoch['reference_single']
        epoch['reference_single_retained'] = epoch['reference_single']
        with self.assertRaisesRegex(ValueError, 'Reference endings counted twice'):
            verify(receipt, baseline)
