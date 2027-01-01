"""Verify the sampled review packet against the earlier development diagnostic."""
import argparse
from collections import Counter
import re
from pathlib import Path

from arabic_mixed import choose
from verify_arabic_mixed import check, read


def duplicate_fathatan(word):
    # A final support alif and the preceding consonant share one ending.
    return bool(re.search(r'[ء-ي][ً-ْٰ]*ً[ً-ْٰ]*ا[ً-ْٰ]*ً[ً-ْٰ]*$', word))


def review_counts(rows):
    """Flag forms that can be counted before an editor reviews the context."""
    counts = Counter()
    for row in rows:
        first, second = row['readings']
        if duplicate_fathatan(first) or duplicate_fathatan(second):
            counts['duplicate_fathatan'] += 1
            continue
        # A supplied fatḥa on lām before the long alif is redundant in
        # the negative particle. Keep the optional conjunction intact.
        pair = {first, second}
        if any(pair == {prefix + 'لا', prefix + 'لَا'} for prefix in ('', 'وَ', 'فَ')):
            counts['negative_particle_fatha'] += 1
            continue
        counts['context_review'] += 1
    return counts


def verify(report, diagnostic):
    for field in ('books', 'inputs', 'rows', 'torch', 'pilot_sha256', 'replay', 'dev_total', 'labels'):
        check(report[field] == diagnostic[field], 'Changed '+field)
    check(report['history'] == diagnostic['history'][:2], 'Different development scores')
    check(report['selected'] == choose(report['history']), 'Wrong checkpoint')
    check(report['sampling']['modern_pool'] == diagnostic['sampling']['modern_pool'], 'Different sample pool')
    check(report['sampling']['epochs'] == diagnostic['sampling']['epochs'][:1], 'Different first epoch')
    change, = report['changes']
    check(change == diagnostic['changes'][0], 'Different word changes')
    packet = report['word_review']
    expected = change['groups']['loss']['internal_blank']
    check(packet['population'] == expected, 'Changed disagreement count')
    check(sum(packet['transitions'].values()) >= expected, 'Missing label transitions')
    ids = {row['id'] for row in packet['sample']}
    check(len(ids) == len(packet['sample']) == min(24, expected), 'Wrong sample size')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    folder = Path(__file__).resolve().parents[2]/'docs/validation'
    packet = read(parser.parse_args().receipt)
    verify(packet, read(folder/'arabic-balanced-diagnostic-20261229.json'))
    rows = packet['word_review']['sample']
    counts = review_counts(rows)
    print(f"Epoch one scores verified for {len(rows)} review pairs.")
    print(f"Duplicate fatḥatan in {counts['duplicate_fathatan']}, "
          f"optional negative-particle fatḥa in {counts['negative_particle_fatha']}, "
          f"context review for {counts['context_review']}.")
