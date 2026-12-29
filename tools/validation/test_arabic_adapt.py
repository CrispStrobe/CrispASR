import unittest
from types import SimpleNamespace
import arabic_adapt as trial
from pack_arabic_adapt import pack


class AdaptationTests(unittest.TestCase):
    def test_only_observed_vowels_supply_targets(self):
        codec = SimpleNamespace(IDS={'ر': 1, 'د': 2, ' ': 3}, LABELS=['', 'َ', 'ّ', 'َّ'])
        text, ids, labels = trial.sample([('رد', [1, 2]), ('رد', [0, 3])], codec)
        self.assertEqual(text, 'رد رد')
        self.assertEqual(ids, [1, 2, 3, 1, 2])
        self.assertEqual(labels, [1, -100, -100, -100, 3])

    def test_exclude_collisions_before_splitting(self):
        codec = SimpleNamespace(words=lambda line: [(word, []) for word in line.split()],
                                keys=lambda row: {' '.join(word for word, _ in row)}, WINDOW=4)
        used = set()
        chunks = list(trial.contexts('رد رد\nمد يد', codec, {'رد رد'}, used))
        self.assertEqual(used, {'مد يد'})
        self.assertEqual(chunks, [[('مد', [])], [('يد', [])]])

    def test_wrong_input_rejected_before_loading(self):
        with self.assertRaisesRegex(ValueError, 'pilot'):
            list(trial.layout(b'wrong'))
        with self.assertRaisesRegex(ValueError, 'pinned'):
            pack(b'wrong')


class ProseReceiptTests(unittest.TestCase):
    def test_pilot_reproduces_earlier_speech_counts(self):
        import json
        from pathlib import Path
        from arabic_reader_review import review_receipt
        folder = Path(__file__).resolve().parents[2] / 'docs/validation'
        old = json.loads((folder/'arabic-reader-kaggle-v3-20261229.json').read_text(encoding='utf-8'))
        new = json.loads((folder/'arabic-prose-adapt-20261229.json').read_text(encoding='utf-8'))
        self.assertEqual(new['inputs'], old['inputs'])
        self.assertEqual(new['inputs']['arabic-q8_0.gguf'], trial.PILOT)
        for panel, data in review_receipt(old)['panels'].items():
            for metric, scores in data['scores'].items():
                key = 'exact' if metric == 'exact_words' else metric
                self.assertEqual(new[panel][key+'_total'], scores['total'])
                self.assertEqual(new[panel]['pilot_'+key], scores['tashkeel'])
