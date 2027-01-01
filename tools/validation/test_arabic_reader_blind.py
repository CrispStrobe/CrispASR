import re
import unittest
from arabic_reader_blind import DOCS, offers, score


class BlindPanelTests(unittest.TestCase):
    def setUp(self):
        self.items = offers()
        self.rows = [dict(id=key, decision='skip', reading=None) for key in self.items]
        self.panel = dict(panel='arabic-reader-v2', reviewer='fixture', records=self.rows)

    def test_form_has_only_original_occurrences(self):
        page = (DOCS / 'arabic-reader-blind.html').read_text(encoding='utf-8')
        cards = re.findall(r'<fieldset id="([^"]+)"><p>(.*?)<mark>(.*?)</mark>', page)
        self.assertEqual([key for key, _, _ in cards], list(self.items))
        for key, prefix, word in cards:
            item = self.items[key]
            self.assertEqual(item['input'], [len(prefix.encode()), len(word.encode())])
            self.assertEqual(word, item['original'])
            for name in ('primary', 'suggestion'):
                self.assertNotIn(item[name], page)

    def test_only_explicit_readings_are_scored(self):
        for row, name in zip(self.rows, ('primary', 'suggestion')):
            row.update(decision='reading', reading=self.items[row['id']][name])
        self.rows[2].update(decision='ambiguous')
        self.rows[6].update(decision='reading', reading='وَجَدَ')
        result = score(self.panel)
        self.assertEqual(result['scored'], 3)
        self.assertEqual(result['counts'], dict(primary=1, suggestion=1, ambiguous=1, neither=1, skip=5))

    def test_invalid_or_duplicate_answers(self):
        for word in ('نحو', 'كِتاب', 'نَُحو', 'نَحو '):
            self.rows[0].update(decision='reading', reading=word)
            with self.assertRaises(ValueError):
                score(self.panel)
        self.rows[0] = self.rows[1]
        with self.assertRaisesRegex(ValueError, 'repeated'):
            score(self.panel)
        self.rows.pop(0)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            score(self.panel)
