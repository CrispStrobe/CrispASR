# SPDX-License-Identifier: MIT
"""Independent qualification evidence controls, no models required."""
import unittest
from independent import parse_independent, draft_audio_context
from qualify import MODES, KS


def fixture():
    rows = ['ISA_LEVEL\t0','ENCODE_MS\t10','VOCAB_MATCH\t51865','DRAFT_ENCODE_MS\t4']
    for mode in MODES:
        rows.extend([f'INDEPENDENT_DRAFT\t{mode}\t4\t4\t3,8,5,6,7,',f'ORACLE\t{mode}\t1,2,\t3,4,5,6,7,\t1'])
        for k in KS:
            rows.append('\t'.join(map(str,('SPEC_WHISPER',mode,'independent',k,5,100,5,4,2,3,2,1,10,5,0.0001,0.0001,0,1))))
            rows.append(f'INDEPENDENT_WALL\t{mode}\t{k}\t12\t7')
            if mode.startswith('timestamps'):
                for stress in (0,1):
                    threshold=0 if stress else 0.01
                    rows.append(f'TS_POST\t{mode}\tindependent\t{k}\t{stress}\t1\t4\t0\t0\t{threshold}\t{threshold}')
    return rows


class TestIndependent(unittest.TestCase):
    def test_bounded_context_and_evidence(self):
        self.assertEqual(draft_audio_context(16000, True), 160)
        self.assertEqual(draft_audio_context(16001, True), 160)
        self.assertEqual(draft_audio_context(29*16000, True), 1500)
        self.assertEqual(draft_audio_context(16000, False), 1500)
        for samples in (0, 29*16000+1):
            with self.assertRaises(ValueError):
                draft_audio_context(samples, True)
        rows = fixture()
        rows.insert(3, 'DRAFT_AUDIO_CTX\t672\t1500')
        self.assertEqual(parse_independent('\n'.join(rows), 0, 672)['draft_audio_ctx'], 672)
        for bad in (fixture(), rows + [rows[3]], rows[:3] + ['DRAFT_AUDIO_CTX\t640\t1500'] + rows[4:]):
            with self.assertRaises(ValueError):
                parse_independent('\n'.join(bad), 0, 672)

    def test_complete_and_total_cost(self):
        report=parse_independent('\n'.join(fixture()),0)
        self.assertEqual(len(report['cases']),20)
        self.assertTrue(report['timestamp_default_exact'])
        self.assertEqual(report['cases'][0]['scalar_total_ms'],22)
        self.assertEqual(report['cases'][0]['independent_total_ms'],25)
        self.assertEqual(report['cases'][0]['scalar_to_independent_ratio'],22/25)

    def test_reject_incomplete_or_duplicate(self):
        rows=fixture()
        for bad in (rows[:-1],rows+[rows[-1]],rows[:2]+rows[3:],rows[:3]+rows[4:]):
            with self.assertRaises(ValueError):
                parse_independent('\n'.join(bad),0)

    def test_reject_draft_after_oracle(self):
        rows=fixture(); rows[4],rows[5]=rows[5],rows[4]
        with self.assertRaises(ValueError):
            parse_independent('\n'.join(rows),0)

    def test_reject_no_independent_disagreement(self):
        rows=[r.replace('3,8,5,6,7,','3,4,5,6,7,') for r in fixture()]
        with self.assertRaises(ValueError):
            parse_independent('\n'.join(rows),0)

    def test_reject_hidden_cost(self):
        rows=[r.replace('\t12\t7','\t9\t7') if r.startswith('INDEPENDENT_WALL') else r for r in fixture()]
        with self.assertRaises(ValueError):
            parse_independent('\n'.join(rows),0)

    def test_no_proposals_on_one_mode_is_retained(self):
        rows=[]
        for row in fixture():
            f=row.split('\t')
            if f[:2]==['SPEC_WHISPER','text']:
                f[8:12]=['4','0','0','0']; row='\t'.join(f)
            rows.append(row)
        r=parse_independent('\n'.join(rows),0)
        self.assertTrue(all(c['proposed']==0 for c in r['cases'] if c['mode']=='text'))


if __name__=='__main__':
    unittest.main()
