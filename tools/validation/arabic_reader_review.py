#!/usr/bin/env python3
"""Summarize Arabic reader receipts without running models or contacting a provider."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def offer_review(offer, changes):
    fixes = sum(not row['primary_hit'] and row['suggested_hit'] for row in changes)
    regressions = sum(row['primary_hit'] and not row['suggested_hit'] for row in changes)
    coverage = offer.get('reference_positions')
    if fixes and regressions:
        outcome = 'mixed'
    elif fixes:
        outcome = 'correction'
    elif regressions:
        outcome = 'regression'
    elif offer['word_index'] is None:
        outcome = 'unmatched_span'
    elif coverage or changes:
        outcome = 'unchanged_score'
    elif coverage is None:
        outcome = 'unknown_coverage'
    else:
        outcome = 'unscored'
    return dict(offer, outcome=outcome, fixes=fixes, regressions=regressions, scored_mark_changes=changes)


def review_case(dataset, row):
    result = {
        'dataset': dataset,
        'ref': row['ref'],
        'suggestions': row['suggestions'],
        'suggestion_effect': row.get('suggestion_effect', {}),
    }
    if 'offered' not in row:
        return dict(result, evidence='aggregate_only')

    offered = row['offered']
    if len(offered) != row['suggestions']:
        raise ValueError(f"{dataset} {row['ref']} has a suggestion count mismatch")
    indices = [offer['word_index'] for offer in offered if offer['word_index'] is not None]
    if len(indices) != len(set(indices)):
        raise ValueError(f"{dataset} {row['ref']} has multiple offers for one scoring word")

    changes = defaultdict(list)
    recomputed = Counter()
    for change in row.get('scored_mark_changes', []):
        changes[change['word_index']].append(change)
        if change['primary_hit'] != change['suggested_hit']:
            kind = 'fixes' if change['suggested_hit'] else 'regressions'
            recomputed[change['scope'], kind] += 1
    expected = Counter({(scope, kind): count
                        for scope, totals in result['suggestion_effect'].items()
                        for kind, count in totals.items()})
    if recomputed != expected:
        raise ValueError(f"{dataset} {row['ref']} has a score transition mismatch")

    reviews = [offer_review(offer, changes.pop(offer['word_index'], [])) for offer in offered]
    return dict(result, evidence='per_offer', offers=reviews,
                unattributed_changes=[change for group in changes.values() for change in group])


def review_receipt(receipt):
    if 'native' in receipt:
        native = receipt['native']
        if native['status'] != 'PASS':
            raise ValueError('The receipt has no passing native validation result')
        native = native['result']
    else:
        native = receipt
    reader = native.get('reader_cases', native)
    domains = [('qatr', reader['qatr']), *reader['comparison'].items()]
    cases = [review_case(dataset, row) for dataset, rows in domains for row in rows]
    outcomes = Counter()
    effects = defaultdict(Counter)
    for case in cases:
        for scope, count in case['suggestion_effect'].items():
            effects[scope].update(count)
        if case['evidence'] == 'aggregate_only':
            outcomes['aggregate_only'] += case['suggestions']
        else:
            outcomes.update(offer['outcome'] for offer in case['offers'])
    return {
        'source': native['source'],
        'ggml': native['ggml'],
        'suggestions': sum(case['suggestions'] for case in cases),
        'outcomes': dict(outcomes),
        'suggestion_effect': {scope: dict(count) for scope, count in effects.items()},
        'unattributed_changes': sum(len(case.get('unattributed_changes', [])) for case in cases),
        'cases': cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path, help='Ubuntu or Kaggle Arabic reader result JSON')
    arguments = parser.parse_args()
    try:
        result = review_receipt(json.loads(arguments.receipt.read_text(encoding='utf-8')))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
