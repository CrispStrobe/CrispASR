"""Pinned evidence for Arabic reader mark preservation and suggestion review."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import unicodedata
import urllib.request

MARKS = re.compile(r'[\u064b-\u0652\u0670]')
WORD = re.compile(r'[\u0621-\u063a\u0641-\u064a\u0671][\u0621-\u063a\u0641-\u0652\u0670\u0671]*')
LETTER = re.compile(r'([^\u064b-\u0652\u0670])([\u064b-\u0652\u0670]*)')
FOLIO_SOURCES = 'https://huggingface.co/datasets/cstr/crispfolio-sources/resolve'
QATR = (
    f'{FOLIO_SOURCES}/52fef5e5ec67f31a401229d82f7cba8b19935eab/'
    'authors/ibn-hisham-al-ansari/works/qatr-al-nada/arabic-wikisource/ar-etext.csv',
    45790, 'f1c7e92d22b7acc3d2711c501311c29c7d152db76768041b0b9c4d573d7f0d3f',
)
QATR_REFS = {
    '24.1': 'c936ee60c8638935c3290fbb11ba2f44cc6134915c651c1499af29dc38756a2a',
    '94.1': '178b510784eac9a3d1f407e114ae4ca1413d2363add89e12b214d385060ba834',
    '230.1': '89890ce18c40f9627f3806e6d73f99d9c4be02cc16fae90c6edf0782890eb915',
}
NAHW = (
    f'{FOLIO_SOURCES}/4a701d2e73bade7de82eb7f96dc2437e05d3f60a/'
    'authors/nahw-ai/works/arabic-tashkeel-speech/nahw-ai/ar-transcripts.jsonl',
    193696, 'eb03d8c4be104aa807205b25083b1e06c9e71c2c01ca6ca523439fd07737f0bb',
)
FONT_EXPORT = 'https://crispstrobe.github.io/crisp-diacritics'
FONT_JS = '1ab8c1ddf9857e615fef9ba14ab61b3cdf0c4993ca2fb11f7e0863cce8c1025b'
FONT_RULES = '18fca532df76153a49c7fd0827dcfca7f0d54444d425b76e7a0d3e572cfe4067'
# These author-supplied fixture labels are useful for exact grammar regressions.
GRAMMAR = (
    ('flag', 'رفع الطالب العلم فوق المدرسة.', 'الْعَلَمَ'),
    ('knowledge', 'طلب الطالب العلم في المدرسة.', 'الْعِلْمَ'),
    ('books', 'قرأت صفحات من كتب قديمة.', 'كُتُبٍ'),
    ('teacher', 'تحدثت إلى المعلم صباحا.', 'الْمُعَلِّمِ'),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_bytes(url, limit, sha):
    with urllib.request.urlopen(url, timeout=45) as response:
        contents = response.read(limit + 1)
    require(len(contents) <= limit and hashlib.sha256(contents).hexdigest() == sha,
            f'Unexpected bytes: {url}')
    return contents


def bare(text):
    return MARKS.sub('', unicodedata.normalize('NFC', text))


def words(text):
    return WORD.findall(unicodedata.normalize('NFC', text))


def mark_rows(text):
    return [tuple(frozenset(signs) for _, signs in LETTER.findall(word)) for word in words(text)]


def qatr_passages(csv_bytes):
    index = dict(csv.reader(io.StringIO(csv_bytes.decode('utf-8-sig'))))
    result = {}
    for ref, sha in QATR_REFS.items():
        passage = index[ref]
        require(hashlib.sha256(passage.encode()).hexdigest() == sha, f'Qaṭr passage changed: {ref}')
        result[ref] = passage
    return result


def speech_cases(jsonl_bytes):
    groups = defaultdict(list)
    for line in jsonl_bytes.splitlines():
        row = json.loads(line)
        if bare(row['transcription']) == row['sentence']:
            groups[row['sentence']].append(row)
    cases = []
    for text, rows in groups.items():
        transcripts = {row['transcription'] for row in rows}
        if not (4 <= len(words(text)) <= 8 and len(transcripts) >= 2
                and len({row['speaker_id'] for row in rows}) >= 3):
            continue
        references = [mark_rows(item) for item in transcripts]
        gold = []
        for word, readings in enumerate(zip(*references, strict=True)):
            for letter, signs in enumerate(zip(*readings, strict=True)):
                if signs[0] and all(current == signs[0] for current in signs):
                    scope = 'final' if letter == len(readings[0]) - 1 else 'internal'
                    gold.append((word, letter, signs[0], scope))
        if {scope for _, _, _, scope in gold} == {'internal', 'final'}:
            cases.append((str(rows[0]['row']), text, gold))
        if len(cases) == 8:
            break
    require(len(cases) == 8, 'Expected eight preselected speech agreement cases')
    return cases


def grammar_cases():
    cases = []
    for case, text, marked_word in GRAMMAR:
        matching = [i for i, word in enumerate(words(text)) if word == bare(marked_word)]
        require(len(matching) == 1, f'Ambiguous fixture target {case}')
        signs, = mark_rows(marked_word)
        require(bool(signs[-1]), f'Missing grammatical mark {case}')
        gold = [(matching[0], letter, marks, 'grammatical' if letter == len(signs) - 1 else 'internal')
                for letter, marks in enumerate(signs) if marks]
        cases.append((case, text, gold))
    return cases


def unchanged_marked_words(original, rendered):
    require(bare(rendered) == bare(original), 'Reader output changed base text or punctuation')
    pairs = zip(WORD.findall(original), WORD.findall(rendered), strict=True)
    protected = [after == before for before, after in pairs if MARKS.search(before)]
    return len(protected), sum(protected)


def position_results(original, rendered, gold):
    require(bare(rendered) == bare(original), 'Scored output changed base text or punctuation')
    labels = mark_rows(rendered)
    for word, letter, expected, scope in gold:
        actual = labels[word][letter]
        hit = actual == expected if scope == 'grammatical' else expected <= actual
        yield word, letter, scope, expected, actual, hit


def scores(original, rendered, gold):
    counts = defaultdict(lambda: {'hit': 0, 'total': 0})
    for _, _, scope, _, _, hit in position_results(original, rendered, gold):
        counts[scope]['hit'] += hit
        counts[scope]['total'] += 1
    return dict(counts)


def suggestion_effect(original, primary, preview, gold):
    """Keep the original score totals and retain the evidence for changed positions."""
    before = position_results(original, primary, gold)
    after = position_results(original, preview, gold)
    counts = defaultdict(lambda: {'fixes': 0, 'regressions': 0})
    changes = []
    for previous, suggested in zip(before, after, strict=True):
        word, letter, scope, expected, old_marks, old = previous
        *_, new_marks, new = suggested
        counts[scope]['fixes'] += not old and new
        counts[scope]['regressions'] += old and not new
        if old_marks != new_marks:
            changes.append({
                'word_index': word,
                'letter_index': letter,
                'scope': scope,
                'reference_marks': sorted(expected),
                'primary_marks': sorted(old_marks),
                'suggested_marks': sorted(new_marks),
                'primary_hit': old,
                'suggested_hit': new,
            })
    return dict(counts), changes


def font_outputs(work, inputs):
    node = shutil.which('node')
    require(node, 'Node is required for the pinned Prose Unicode exporter')
    engine = work / 'export-dart.js'
    engine.write_bytes(verified_bytes(f'{FONT_EXPORT}/export-dart.js', 2 * 1024**2, FONT_JS))
    rules = work / 'prose.cdr'
    rules.write_bytes(verified_bytes(f'{FONT_EXPORT}/prose.cdr', 2 * 1024**2, FONT_RULES))
    js = """
      const fs = require('fs');
      const vm = require('vm');
      global.self = global;
      vm.runInThisContext(fs.readFileSync(process.argv[1], 'utf8'));
      const convert = self.createDiacritizer(new Uint8Array(fs.readFileSync(process.argv[2])));
      const texts = JSON.parse(fs.readFileSync(0, 'utf8'));
      process.stdout.write(JSON.stringify(texts.map(text => convert(text, []))));
    """
    outputs = json.loads(subprocess.check_output([node, '-e', js, engine, rules],
                                                 input=json.dumps(inputs).encode(), timeout=120))
    require(len(outputs) == len(inputs) and all(isinstance(item, str) for item in outputs),
            'Unexpected result from the Prose Unicode exporter')
    return dict(zip(inputs, outputs, strict=True))


def suggestion_preview(primary, reviewed):
    output = primary['text'].encode()
    for word in sorted(reviewed['words'], key=lambda row: row['output'][0], reverse=True):
        if 'second_opinion' in word:
            offset, length = word['output']
            output = output[:offset] + word['second_opinion'].encode() + output[offset + length:]
    return output.decode()


def offered_readings(original, reviewed, gold=()):
    """Record exact input spans, even when a suggestion has no score reference."""
    source = original.encode()
    matches = list(WORD.finditer(original))
    spans = {}
    if [unicodedata.normalize('NFC', match[0]) for match in matches] == words(original):
        spans = {
            (len(original[:match.start()].encode()), len(match[0].encode())): index
            for index, match in enumerate(matches)
        }
    reference_positions = defaultdict(Counter)
    for word_index, _, _, scope in gold:
        reference_positions[word_index][scope] += 1
    offered = []
    for word in reviewed['words']:
        if 'second_opinion' not in word:
            continue
        offset, length = word['input']
        word_index = spans.get((offset, length))
        offered.append({
            'input': [offset, length],
            'word_index': word_index,
            'reference_positions': None if word_index is None else dict(reference_positions[word_index]),
            'original': source[offset:offset + length].decode(),
            'primary': word['text'],
            'suggestion': word['second_opinion'],
        })
    return offered


def reader_checks(work, predict):
    passages = qatr_passages(verified_bytes(*QATR))
    domains = {'grammar_fixture': grammar_cases(), 'speech_agreement': speech_cases(verified_bytes(*NAHW))}
    inputs = list(passages.values()) + [text for cases in domains.values() for _, text, _ in cases]
    fonts = font_outputs(work, inputs)
    controls = []
    for ref, text in passages.items():
        primary, secondary, reviewed = predict(text)
        rendered = {'ichkil': primary['text'], 'tashkeel': secondary['text'], 'prose_export': fonts[text]}
        preserved = {name: unchanged_marked_words(text, value) for name, value in rendered.items()}
        require(all(total > 0 and total == count for total, count in
                    (preserved['ichkil'], preserved['tashkeel'])),
                f'Whole-word protection failed for Qaṭr {ref}')
        offered = offered_readings(text, reviewed)
        controls.append({'ref': ref, 'protected_total_and_unchanged': preserved, 'suggestions': len(offered),
                         'offered': offered})
    comparison = {}
    for domain, cases in domains.items():
        results = []
        for ref, text, gold in cases:
            primary, secondary, reviewed = predict(text)
            preview = suggestion_preview(primary, reviewed)
            offered = offered_readings(text, reviewed, gold)
            effect, changes = suggestion_effect(text, primary['text'], preview, gold)
            methods = {'ichkil': primary['text'], 'tashkeel': secondary['text'], 'prose_export': fonts[text],
                       'suggestions_preview': preview}
            results.append({'ref': ref, 'suggestions': len(offered), 'offered': offered,
                            'scores': {name: scores(text, value, gold) for name, value in methods.items()},
                            'suggestion_effect': effect, 'scored_mark_changes': changes})
        comparison[domain] = results
    return {'qatr': controls, 'comparison': comparison, 'qatr_sha256': QATR[-1], 'nahw_sha256': NAHW[-1],
            'font_export_sha256': FONT_JS, 'font_rules_sha256': FONT_RULES}
