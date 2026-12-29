# SPDX-License-Identifier: MIT
import copy
import unittest
from independent import parse_independent
from test_independent import fixture
from compare_contexts import compare


def receipt(n, bounded):
    lines=fixture()
    if bounded:
        lines.insert(3,'DRAFT_AUDIO_CTX\t672\t1500')
    row=parse_independent('\n'.join(lines),0,672 if bounded else None)
    rows={key:copy.deepcopy(row) for key in ('0-en','0-de')}
    for key,v in rows.items():
        v['raw_log_sha256']=f'{n}-{key}'
    return dict(complete=True,qualification=True,draft_quant='q5_1',draft_context='bounded' if bounded else 'full',
                pins={},revision='pinned',ggml='pinned',native_source_sha256='pinned',cpu_models=['test'],levels=[0],threads=4,
                probe_sha256='bounded' if bounded else 'full',rows=rows)


class TestCompare(unittest.TestCase):
    def test_summary(self):
        x=compare(receipt(0,False),[receipt(1,True),receipt(2,True),receipt(3,True)])
        self.assertEqual(x['case_count'],40)
        self.assertEqual(x['wins_all'],0)
        self.assertEqual(x['median_of_case_medians'],22/25)

    def test_reject_duplicate_observation_or_different_reference(self):
        full=receipt(0,False); a=receipt(1,True); b=receipt(2,True)
        with self.assertRaises(ValueError):
            compare(full,[a,a])
        b['rows']['0-en']['oracle']['text']['tokens'][0]=99
        with self.assertRaises(ValueError):
            compare(full,[a,b])

    def test_reject_missing_case_or_bad_timing(self):
        full=receipt(0,False);a=receipt(1,True);b=receipt(2,True)
        b['rows']['0-de']['cases'].pop()
        with self.assertRaises(ValueError):
            compare(full,[a,b])
        b=receipt(2,True);b['rows']['0-de']['cases'][0]['scalar_to_independent_ratio']=4.0
        with self.assertRaises(ValueError):
            compare(full,[a,b])


if __name__=='__main__':
    unittest.main()
