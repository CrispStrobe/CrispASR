#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare independent draft-context receipts without promoting noisy wins."""
import argparse
import json
from pathlib import Path
import math
import statistics

from qualify import MODES, KS, sha


def compare(full, bounded):
    if len(bounded) < 2:
        raise ValueError('require repeated bounded observations')
    all_receipts = [full, *bounded]
    for r in all_receipts:
        if not (r['complete'] and r['qualification'] and r['draft_quant'] == 'q5_1'):
            raise ValueError('incomplete/failed/non-Q5_1 context receipt')
        for field in ('pins', 'revision', 'ggml', 'native_source_sha256', 'cpu_models', 'levels', 'threads'):
            if r[field] != full[field]:
                raise ValueError('incompatible context receipt provenance: '+field)
        if set(r['rows']) != {f'{level}-{lang}' for level in r['levels'] for lang in ('en','de')}:
            raise ValueError('incomplete model/language/ISA rows')
    # The first full receipt predates the context option; its behavior was full.
    if full.get('draft_context','full') != 'full' or any(r.get('draft_context') != 'bounded' for r in bounded):
        raise ValueError('incorrect context policies')
    if any(r['probe_sha256'] != bounded[0]['probe_sha256'] for r in bounded):
        raise ValueError('bounded executable changed across observations')
    rows = {}
    wins_all = wins_median = wins_any = 0
    ratios = []
    for key, base in full['rows'].items():
        other = [r['rows'][key] for r in bounded]
        if len({v['raw_log_sha256'] for v in other}) != len(other):
            raise ValueError('duplicate bounded observation')
        if any(v['oracle'] != base['oracle'] for v in other):
            raise ValueError('target oracle changed under draft-only context')
        if any(not v['timestamp_default_exact'] or v['draft_audio_ctx'] is None for v in other):
            raise ValueError('timestamp/context gate incomplete')
        if len({v['draft_audio_ctx'] for v in other}) != 1 or not 1 <= other[0]['draft_audio_ctx'] <= 1500:
            raise ValueError('inconsistent draft contexts')
        expected = {(m,k) for m in MODES for k in KS}
        lookups=[]
        for v in [base,*other]:
            lookup={(c['mode'],c['k']):c for c in v['cases']}
            if set(lookup) != expected or len(lookup) != len(v['cases']) or any(not c['exact'] for c in lookup.values()):
                raise ValueError('incomplete or failed case matrix')
            lookups.append(lookup)
        cases=[]
        for m,k in sorted(expected):
            old,*new=[v[m,k] for v in lookups]
            # Target selected IDs and EOS in oracle; verify actual boundary metadata too.
            if any(any(c[f] != old[f] for f in ('tokens','seek_delta','result_len')) for c in new):
                raise ValueError('target boundary changed')
            values=[c['scalar_to_independent_ratio'] for c in new]
            if any(not (math.isfinite(c['scalar_total_ms']) and math.isfinite(c['independent_total_ms']) and
                            c['scalar_total_ms'] > 0 and c['independent_total_ms'] > 0 and
                            math.isclose(c['scalar_to_independent_ratio'], c['scalar_total_ms']/c['independent_total_ms'], rel_tol=1e-9))
                   for c in [old,*new]):
                raise ValueError('inconsistent measured timing components')
            if not all(math.isfinite(x) and x>0 for x in values):
                raise ValueError('invalid timing ratio')
            median=statistics.median(values)
            wins_all += all(x>1 for x in values)
            wins_any += any(x>1 for x in values)
            wins_median += median>1
            ratios.append(median)
            cases.append(dict(mode=m,k=k,full_ratio=old['scalar_to_independent_ratio'],bounded_ratios=values,
                              median=median,all_above_break_even=all(x>1 for x in values)))
        times=[r['draft_encode_ms'] for r in other]
        if not all(math.isfinite(x) and x>0 for x in [base['draft_encode_ms'],*times]):
            raise ValueError('invalid draft encoder times')
        rows[key]=dict(target_oracle_exact=True,draft_audio_ctx=other[0]['draft_audio_ctx'],full_draft_encode_ms=base['draft_encode_ms'],
                       bounded_draft_encode_ms=times,median_bounded_draft_encode_ms=statistics.median(times),cases=cases)
    return dict(complete=True,scope='repeated local screening; not randomized paired or production end-to-end benchmark',
                repetitions=len(bounded),case_count=len(ratios),wins_all=wins_all,wins_median=wins_median,wins_any=wins_any,
                median_of_case_medians=statistics.median(ratios),max_case_median=max(ratios),rows=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',type=Path,required=True)
    p.add_argument('--bounded',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    r=compare(json.loads(a.full.read_text()),[json.loads(p.read_text()) for p in a.bounded])
    r['receipt_sha256']={'full':sha(a.full),'bounded':[sha(p) for p in a.bounded]}
    with a.output.open('x') as out:
        json.dump(r,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
