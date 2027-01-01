"""Verify the offline mixed Q8 export against the pilot and previous native runs."""
import argparse
import hashlib
import json
from pathlib import Path

from arabic_adapt import BOOKS, PILOT
from arabic_classical import VOLUMES
from arabic_mixed import SOURCES, choose


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_sampling(report, baseline):
    for field in ('rows', 'replay', 'torch', 'inputs', 'before'):
        check(report[field] == baseline[field], 'Changed version 6 '+field)
    check(report['history'][0] == baseline['history'][0], 'Changed version 6 development baseline')
    sampling = report['sampling']
    modern = sum(report['rows'][key] for key in list(BOOKS)[:4])
    classical = report['replay']['train']
    budget = modern + classical
    check(sampling['modern_pool'] == modern and budget % 2 == 0, 'Invalid pool size')
    check(len(sampling['epochs']) == 4, 'Incomplete training')
    for epoch, stats in enumerate(sampling['epochs'], 1):
        for key, size in [('modern', modern), ('classical', classical)]:
            check(stats[key] == budget//2, 'Unbalanced epoch')
            low, remainder = divmod(epoch * (budget//2), size)
            check(stats[key+'_range'] == [low, low + int(remainder > 0)], 'Uneven coverage')


def verify(report, paired, prose, reference):
    check(report['books'] == BOOKS and report['inputs'] == prose['inputs'], 'Changed modern inputs')
    check(report['pilot_sha256'] == PILOT == report['inputs']['arabic-q8_0.gguf'], 'Changed pilot')
    check(report['replay']['sources'] == SOURCES, 'Changed replay sources')
    check(0 < report['replay']['train'] <= 1800 and report['replay']['dev'] > 0, 'Invalid replay split')
    for key in ('before', 'after'):
        hits, total = report[key]
        check(total == prose[key][1] and .98 * total <= hits <= total, 'Conversion check failed')
    history = report['history']
    check(len(history) == 5 and history[0]['modern'] == prose['history'][0], 'Changed starting point')
    for row in history:
        check(row['marks'] == prose['dev_total'] and row['words'] == history[0]['words'],
              'Different development denominators')
        check(0 <= row['modern'] <= row['marks'] and 0 <= row['classical'] <= row['words']
              and row['words'] > 0, 'Invalid development counts')
    check(report['selected'] == choose(history), 'Wrong checkpoint')
    for key in ('crane_pilot', 'crane_ichkil'):
        check(report[key] == prose[key], 'Changed Crane baseline')
    for scope in ('internal', 'final'):
        field = scope+'_total'
        check(report['crane_trial'][field] == prose['crane_pilot'][field], 'Changed Crane sample')
    for panel in ('pilot', 'same_criteria', 'broader'):
        for field, value in prose[panel].items():
            if not field.startswith('trial_'):
                check(report[panel][field] == value, 'Changed Nahw baseline')
    if not report['selected']:
        check(report['candidate'] == PILOT and paired is None, 'Expected unchanged pilot')
        check(report['crane_trial'] == report['crane_pilot'], 'Unexpected pilot prediction change')
        return
    check(paired is not None and paired['trial'] == report['candidate'] != PILOT, 'Missing paired export')
    check(paired['pilot'] == PILOT and paired['works'].keys() == VOLUMES.keys(), 'Changed classical inputs')
    for name, result in paired['works'].items():
        check(result['pilot'] == reference['works'][name]['pilot'], 'Changed classical baseline')
        check(result['sha256'] == VOLUMES[name][0], 'Different edition')
        pilot, trial = result['pilot'], result['trial']
        for field in ('words', 'marked_letters', 'supplied_endings'):
            check(pilot[field] == trial[field], 'Changed classical sample')
        check(trial['exact'] - pilot['exact'] == result['fixes'] - result['regressions'],
              'Inconsistent exact-word changes')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    docs = Path(__file__).resolve().parents[2]/'docs/validation'
    report = read(folder/'adapt.json')
    with (folder/'arabic-mixed-trial.gguf').open('rb') as f:
        check(hashlib.file_digest(f, 'sha256').hexdigest() == report['candidate'], 'Wrong GGUF')
    scores = folder/'classical.json'
    verify(report, read(scores) if scores.exists() else None,
           read(docs/'arabic-prose-adapt-20261229.json'), read(docs/'arabic-prose-classical-20261229.json'))
    if 'sampling' in report:
        verify_sampling(report, read(docs/'arabic-mixed-adapt-20261229.json'))
    print('Verified epoch', report['selected'], report['candidate'])
