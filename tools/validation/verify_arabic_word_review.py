"""Verify the sampled review packet against the earlier development diagnostic."""
import argparse
import re
from pathlib import Path

from arabic_mixed import choose
from verify_arabic_mixed import check, read


def duplicate_fathatan(word):
    # A final support alif and the preceding consonant share one ending.
    return bool(re.search(r'[ء-ي][ً-ْٰ]*ً[ً-ْٰ]*ا[ً-ْٰ]*ً[ً-ْٰ]*$', word))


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
    duplicates = sum(any(duplicate_fathatan(word) for word in row['readings']) for row in rows)
    print(f'Epoch one scores verified. Duplicate fatḥatan in {duplicates}/{len(rows)} review pairs.')
