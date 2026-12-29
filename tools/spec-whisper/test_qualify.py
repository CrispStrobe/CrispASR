# SPDX-License-Identifier: MIT
"""Receipt parser regression checks, without weights or native execution."""
import itertools
import unittest

from qualify import DRAFTS, KS, MODES, parse


def fixture():
    rows = ['ISA_LEVEL\t0', 'ENCODE_MS\t12.5']
    for mode in MODES:
        rows.append(f'ORACLE\t{mode}\t1,2,\t3,4,5,6,7,\t1')
        for draft, k in itertools.product(DRAFTS, KS):
            correction = int(draft != 'oracle')
            rows.append('\t'.join(map(str, ('SPEC_WHISPER', mode, draft, k,
                5, 100, 5, 4, 2, 3, 3 - correction, correction, 10.1, 5.2, 0.0001, 0.0001, 0, 1))))
    return rows


class TestReceipt(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(len(parse('\n'.join(fixture()), 0)['cases']), 80)

    def test_reject_incomplete_or_duplicate_matrix(self):
        rows = fixture()
        for bad in (rows[:-1], rows + [rows[-1]], rows[1:]):
            with self.assertRaises(ValueError):
                parse('\n'.join(bad), 0)

    def test_reject_wrong_isa(self):
        with self.assertRaises(ValueError):
            parse('\n'.join(fixture()), 2)

    def test_reject_bad_evidence(self):
        # Nonoracle last row: no rejection, no parity, inconsistent length,
        # impossible pass count, nonfinite score, inconsistent segment.
        for index, value in ((11, '0'), (17, '0'), (4, '4'), (8, '5'),
                             (14, 'nan'), (5, '99'), (10, '4'), (16, '-1')):
            rows = fixture()
            fields = rows[-1].split('\t')
            fields[index] = value
            rows[-1] = '\t'.join(fields)
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                parse('\n'.join(rows), 0)

    def timestamp_fixture(self):
        rows = []
        for line in fixture():
            rows.append(line)
            fields = line.split('\t')
            if fields[0] == 'SPEC_WHISPER' and fields[1].startswith('timestamps'):
                mode, draft, k = fields[1:4]
                for stress in (0, 1):
                    threshold = 0 if stress else 0.01
                    rows.append(f'TS_POST\t{mode}\t{draft}\t{k}\t{stress}\t1\t4\t0\t0\t{threshold}\t{threshold}')
        return rows

    def test_timestamp_matrix_and_negative_controls(self):
        rows = self.timestamp_fixture()
        report = parse('\n'.join(rows), 0, require_timestamps=True)
        self.assertTrue(report['timestamp_default_exact'])
        for bad in (rows[:-1], rows + [rows[-1]], fixture()):
            with self.assertRaises(ValueError):
                parse('\n'.join(bad), 0, require_timestamps=True)
        fields = rows[-1].split('\t')
        for index, value in ((6, '0'), (7, '1'), (8, '1'), (9, '0.01')):
            changed = fields.copy(); changed[index] = value
            with self.assertRaises(ValueError):
                parse('\n'.join(rows[:-1] + ['\t'.join(changed)]), 0, require_timestamps=True)

    def test_default_timestamp_difference_retained(self):
        rows = self.timestamp_fixture()
        index = next(i for i, row in enumerate(rows) if row.startswith('TS_POST\t') and row.split('\t')[4] == '0')
        fields = rows[index].split('\t')
        fields[7:9] = ['1', '3']
        diff = '\t'.join(['TS_DIFF', *fields[1:5], '0', '1', '4', '10', '20', '13', '20'])
        rows[index:index+1] = [diff, '\t'.join(fields)]
        result = parse('\n'.join(rows), 0, require_timestamps=True)
        self.assertFalse(result['timestamp_default_exact'])
        self.assertEqual(next(c for c in result['cases'] if 'timestamp_postprocess' in c)['timestamp_postprocess'][0]['max_delta_centiseconds'], 3)

    def test_reject_unexpected_oracle(self):
        rows = fixture()
        rows[2] = rows[2].replace('ORACLE\ttext\t', 'ORACLE\tunknown\t')
        with self.assertRaises(ValueError):
            parse('\n'.join(rows), 0)


if __name__ == '__main__':
    unittest.main()
