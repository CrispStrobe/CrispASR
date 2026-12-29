"""Reconcile per-epoch diagnostic counts with the earlier balanced development run."""
import argparse
from collections import Counter
from pathlib import Path

from verify_arabic_mixed import check, read
from arabic_mixed import choose


def verify(report, balanced):
    for field in ('books', 'inputs', 'rows', 'torch', 'pilot_sha256', 'replay', 'sampling',
                  'dev_total'):
        check(report[field] == balanced[field], 'Different balanced run '+field)
    pilot = balanced['history'][0]
    history = report['history']
    if 'protection' in report:
        check(len(history) == 5 and history[0] == pilot, 'Different pilot')
        check(report['protection']['threshold'] == 0.8, 'Different protection threshold')
        epochs = report['protection']['epochs']
        check(len(epochs) == 4 and all(0 < e['protected'] < e['supplied'] for e in epochs), 'Invalid protection')
        check(report['selected'] == choose(history), 'Wrong checkpoint')
    else:
        check(history == balanced['history'] and report['selected'] == balanced['selected'],
              'Different balanced trajectory')
    kinds = {'internal_mark', 'internal_blank', 'final_mark', 'final_blank'}
    baseline = None
    for row, changes in zip(history[1:], report['changes'], strict=True):
        words = Counter(changes['words'])
        check(sum(words.values()) == pilot['words'], 'Word count')
        check(words['kept'] + words['loss'] == pilot['classical'], 'Pilot exact')
        check(words['kept'] + words['fix'] == row['classical'], 'Trial exact')
        for direction in ('fix', 'loss'):
            check(sum(changes['groups'][direction].values()) == words[direction], 'Group count')
        deltas = Counter()
        word_changes = Counter()
        for key, counts in changes['transitions'].items():
            kind, gold, wrong = key.split(':')
            check(kind in changes['positions'] and kind.endswith('_blank') == (gold == '0'), 'Position')
            check(gold != wrong and all(0 <= int(k) < len(report['labels']) for k in (gold, wrong)), 'Label')
            for direction, sign in [('loss', -1), ('fix', 1)]:
                count = counts.get(direction, 0)
                flipped = counts.get('word_'+direction, 0)
                check(0 <= flipped <= count, 'Word transition count')
                deltas[kind] += sign * count
                word_changes[kind, direction] += flipped
        positions = changes['positions']
        check(positions.keys() == kinds, 'Missing position')
        sample = {k: (v['total'], v['pilot']) for k, v in positions.items()}
        if baseline is None:
            baseline = sample
        check(sample == baseline, 'Different pilot counts')
        check(positions['final_mark']['total'] + positions['final_blank']['total'] == pilot['words'],
              'Ending count')
        for kind, counts in positions.items():
            check(counts['trial'] - counts['pilot'] == deltas[kind], 'Letter totals')
            for direction in ('loss', 'fix'):
                count = sum(n for group, n in changes['groups'][direction].items() if kind in group.split('+'))
                # Each final group has exactly one ending. Internal groups may cover several letters.
                actual = word_changes[kind, direction]
                check(actual >= count and (not kind.startswith('final_') or actual == count), 'Group positions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    folder = Path(__file__).resolve().parents[2]/'docs/validation'
    verify(read(parser.parse_args().receipt), read(folder/'arabic-balanced-adapt-20261229.json'))
    print('Balanced scores and paired counts verified')
