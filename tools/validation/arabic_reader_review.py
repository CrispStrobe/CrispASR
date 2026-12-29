#!/usr/bin/env python3
"""Summarize Arabic reader receipts without running models or contacting a provider."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata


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


def whole_word_agreement(offer, sentence, rows):
    """Score only unanimous, explicitly marked transcript words at the offer's exact span."""
    from arabic_reader_cases import MARKS, WORD, bare, words

    index = offer['word_index']
    if index is None:
        return {'outcome': 'unmatched_span'}
    matches = list(WORD.finditer(sentence))
    if not 0 <= index < len(matches):
        raise ValueError('Speech offer has an invalid word index')
    match = matches[index]
    span = [len(sentence[:match.start()].encode()), len(match[0].encode())]
    if (span != offer['input'] or match[0] != offer['original']
            or any(bare(offer[key]) != match[0] for key in ('primary', 'suggestion'))):
        raise ValueError('Speech offer does not match the reference span')
    references = {words(row['transcription'])[index] for row in rows}
    details = {'transcripts': len(rows), 'speakers': len({row['speaker_id'] for row in rows}),
               'distinct_readings': len(references)}
    if len(references) != 1 or details['speakers'] < 3:
        return dict(details, outcome='no_consensus')
    reference, = references
    if not MARKS.search(reference):
        return dict(details, outcome='unmarked')
    old = unicodedata.normalize('NFC', offer['primary']) == reference
    new = unicodedata.normalize('NFC', offer['suggestion']) == reference
    outcome = {(False, False): 'both_miss', (True, True): 'both_match',
               (False, True): 'correction', (True, False): 'regression'}[old, new]
    return dict(details, reference=reference, primary_exact=old, suggestion_exact=new, outcome=outcome)


def add_speech_agreement(report, native, data):
    from arabic_reader_cases import NAHW, speech_panels, speech_groups

    expected = native.get('reader_cases', native).get('nahw_sha256') or native.get('inputs', {}).get('nahw.jsonl')
    if expected != NAHW[-1] or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Speech transcript digest differs from the pinned reader evidence')
    groups = speech_groups(data)
    panels = speech_panels(data)
    panels['speech_agreement'] = panels.pop('pilot')
    sentences = {(name, ref): text for name, rows in panels.items() for ref, text, _ in rows}
    outcomes = Counter()
    for case in report['cases']:
        if case['dataset'] not in panels:
            continue
        if case['evidence'] != 'per_offer':
            raise ValueError('Whole-word agreement requires a per-offer speech receipt')
        sentence = sentences[case['dataset'], case['ref']]
        for offer in case['offers']:
            result = whole_word_agreement(offer, sentence, groups[sentence])
            offer['whole_word'] = result
            outcomes[result['outcome']] += 1
    report['speech_word_outcomes'] = dict(outcomes)


def followup_summary(native):
    """Pool hits and denominators separately for each preselected set."""
    excluded = native['excluded_pilot']
    if excluded != ['5', '6', '7', '8', '9', '11', '13', '18']:
        raise ValueError('Wrong pilot exclusions')
    seen = set(excluded)
    result = {}
    for domain, size in [('same_criteria', 53), ('broader', 70)]:
        rows = native['comparison'][domain]
        if len(rows) != size:
            raise ValueError(f'Incomplete {domain} panel')
        counts = defaultdict(Counter)
        totals = Counter()
        for row in rows:
            ref = row['ref']
            if ref in seen:
                raise ValueError(f'Repeated speech prompt {ref}')
            seen.add(ref)
            exact = row['exact']
            fixes, losses = set(exact['fixes']), set(exact['regressions'])
            indices = {offer['word_index'] for offer in row['offered']}
            if (not (fixes | losses) <= indices or fixes & losses
                    or exact['hits']['suggestions_preview'] - exact['hits']['ichkil'] != len(fixes) - len(losses)):
                raise ValueError(f'Inconsistent exact-word changes in {ref}')
            totals.update(offers=row['suggestions'], fixes=len(fixes), regressions=len(losses))
            for name in ('ichkil', 'tashkeel', 'suggestions_preview'):
                counts['exact_words'][name] += exact['hits'][name]
                for scope, score in row['scores'][name].items():
                    if score['total'] != row['scores']['ichkil'][scope]['total']:
                        raise ValueError('Different denominators for paired readings')
                    counts[scope][name] += score['hit']
            counts['exact_words']['total'] += exact['total']
            for scope, score in row['scores']['ichkil'].items():
                counts[scope]['total'] += score['total']
        result[domain] = dict(totals, prompts=size, scores=dict(counts))
    return result


def review_receipt(receipt, nahw=None):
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
    report = {
        'source': native['source'],
        'ggml': native['ggml'],
        'suggestions': sum(case['suggestions'] for case in cases),
        'outcomes': dict(outcomes),
        'suggestion_effect': {scope: dict(count) for scope, count in effects.items()},
        'unattributed_changes': sum(len(case.get('unattributed_changes', [])) for case in cases),
        'cases': cases,
    }
    if 'excluded_pilot' in native:
        report['panels'] = followup_summary(native)
    if nahw is not None:
        add_speech_agreement(report, native, nahw)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path, help='Ubuntu or Kaggle Arabic reader result JSON')
    parser.add_argument('--nahw', type=Path, help='Pinned Nahw JSONL for exact speech-word agreement')
    arguments = parser.parse_args()
    try:
        result = review_receipt(json.loads(arguments.receipt.read_text(encoding='utf-8')),
                                arguments.nahw.read_bytes() if arguments.nahw else None)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
