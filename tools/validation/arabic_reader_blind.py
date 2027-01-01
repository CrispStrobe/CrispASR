"""Score a completed blind review against the frozen nine Arabic reader offers."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from arabic_reader_cases import WORD, bare
from arabic_reader_review import review_receipt

DOCS = Path(__file__).resolve().parents[2] / 'docs/validation'
RECEIPT = DOCS / 'arabic-reader-kaggle-v2-20261228.json'
DIGEST = '55fcae39253e483d8ff35ba87482fa9732ab70ca8e1dd756b47c81900a700f64'


def offers():
    raw = RECEIPT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('The blind panel requires the original Kaggle v2 receipt')
    result = {}
    for case in review_receipt(json.loads(raw))['cases']:
        for offer in case['offers']:
            start, length = offer['input']
            key = f"{case['ref']}:{start}:{length}"
            if key in result:
                raise ValueError('Duplicate offer identifier')
            result[key] = offer
    return result


def score(payload):
    if (payload.get('panel') != 'arabic-reader-v2' or not isinstance(payload.get('reviewer'), str)
            or not payload['reviewer'].strip() or not isinstance(payload.get('records'), list)):
        raise ValueError('Expected a named review of the Arabic reader v2 panel')
    pending = offers()
    outcomes = {}
    for record in payload['records']:
        key, decision, reading = record['id'], record['decision'], record['reading']
        if key not in pending:
            raise ValueError(f'Unknown or repeated occurrence {key}')
        offer = pending.pop(key)
        if decision in ('skip', 'ambiguous') and reading is None:
            outcomes[key] = decision
            continue
        if decision != 'reading' or not isinstance(reading, str):
            raise ValueError(f'Invalid decision at {key}')
        reference = unicodedata.normalize('NFC', reading)
        if (not WORD.fullmatch(reference) or bare(reference) != offer['original']
                or reference == offer['original'] or re.search(r'[\u064b-\u0650\u0652]{2}|ّّ|ٰٰ', reference)):
            raise ValueError(f'Invalid marked word at {key}')
        matches = [name for name in ('primary', 'suggestion')
                   if unicodedata.normalize('NFC', offer[name]) == reference]
        outcomes[key] = 'both' if len(matches) == 2 else matches[0] if matches else 'neither'
    if pending:
        raise ValueError('Incomplete panel. Supply a decision for each occurrence.')
    counts = Counter(outcomes.values())
    return {'receipt_sha256': DIGEST, 'counts': dict(counts), 'outcomes': outcomes,
            'scored': len(outcomes) - counts['skip'] - counts['ambiguous']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('answers', type=Path)
    args = parser.parse_args()
    try:
        raw = args.answers.read_bytes()
        result = score(json.loads(raw))
        result['answers_sha256'] = hashlib.sha256(raw).hexdigest()
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
