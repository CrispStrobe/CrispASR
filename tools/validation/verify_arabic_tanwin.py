"""Check the duplicate fatḥatan trial against the balanced development control."""
import argparse
from pathlib import Path

from arabic_mixed import choose
from arabic_tanwin import WEIGHT
from verify_arabic_mixed import check, read


def verify(report, baseline, comparison=None):
    for key in ('books', 'inputs', 'rows', 'torch', 'pilot_sha256', 'replay', 'dev_total'):
        check(report[key] == baseline[key], 'Changed '+key)
    if 'combined' in report['comparison']:
        check(comparison is not None, 'Expected version 11 control')
        control = comparison['comparison']['control']
        penalty = report['comparison']['combined']
        exposure = penalty['protection']
        check(exposure['threshold'] == 0.8 and len(exposure['epochs']) == 1, 'Invalid protection settings')
        first, = exposure['epochs']
        check(0 < first['protected'] < first['supplied'], 'Invalid protection exposure')
    else:
        control = report['comparison']['control']
        penalty = report['comparison']['penalty']
    check(control['weight'] == 0 and penalty['weight'] == WEIGHT, 'Unexpected loss weights')
    check(control['history'] == baseline['history'][:2], 'Different control trajectory')
    check(control['tanwin'][0] == penalty['tanwin'][0], 'Different initial predictions')
    expected_pairs = control['tanwin'][0]['pairs']
    expected_ref = control['tanwin'][0]['reference_single']
    check(0 < expected_ref <= expected_pairs, 'Empty ending panel')
    for arm in (control, penalty):
        sampling = arm['sampling']
        check(sampling['modern_pool'] == baseline['sampling']['modern_pool'], 'Different modern pool')
        check(sampling['epochs'] == baseline['sampling']['epochs'][:1], 'Different sampling budget')
        check(arm['history'][0] == baseline['history'][0], 'Different starting scores')
        check(arm['selected'] == choose(arm['history']), 'Wrong checkpoint')
        for row, counts in zip(arm['history'], arm['tanwin'], strict=True):
            check(row['words'] == baseline['history'][0]['words'] and row['marks'] == baseline['dev_total'],
                  'Different development panel')
            check(counts['pairs'] == expected_pairs and counts['reference_single'] == expected_ref,
                  'Different ending panel')
            check(0 <= counts['duplicate'] <= expected_pairs-counts['single'], 'Invalid duplicate count')
            check(0 <= counts['single'] <= expected_pairs, 'Invalid single count')
            check(0 <= counts['reference_single_duplicate'] <= counts['duplicate'], 'Invalid reference duplicates')
            check(0 <= counts['reference_single_retained'] <= counts['single'], 'Invalid retained endings')
            check(counts['reference_single_duplicate'] + counts['reference_single_retained'] <= expected_ref,
                  'Reference endings counted twice')
        check(len(arm['history']) == 2, 'Unexpected epoch count')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    folder = Path(__file__).resolve().parents[2]/'docs/validation'
    verify(read(parser.parse_args().receipt), read(folder/'arabic-balanced-adapt-20261229.json'),
           read(folder/'arabic-tanwin-20261230.json'))
    print('Matched control and duplicate tanwīn counts verified')
