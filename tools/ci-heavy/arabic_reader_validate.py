#!/usr/bin/env python3
"""Run the pinned CrispEmbed and CrispFolio Arabic checks in one Ubuntu job."""

import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'validation'))
import arabic_second_opinion_remote as runner
from arabic_reader_cases import grammar_cases
from arabic_reader_review import review_receipt


EMBED = 'ab59f40cc0e70d8100cea07c18d3c5cf1e30d556'
FOLIO = '41cc466e86a21ef90bbd1e697eb540508db4561a'


def folio_cli(work, native):
    build = work / 'build'
    cli, = (path for path in build.rglob('crispembed') if os.access(path, os.X_OK) and path.is_file())
    runner.checked(['cmake', '--build', build, '--parallel', runner.CPUS, '--target', 'crispembed-shared'])
    libraries = [path for path in build.rglob('libcrispembed.so') if path.is_file()]
    runner.require(len(libraries) == 1, 'Expected one CrispEmbed shared library for Folio')
    library = libraries[0]
    models = work / 'folio-library' / 'models'
    models.mkdir(parents=True)
    shutil.copyfile(work / runner.MODELS['ichkil'][2], models / 'marks-arabic.gguf')
    shutil.copyfile(work / runner.MODELS['tashkeel'][2], models / 'marks-tashkeel.gguf')
    package = work / 'CrispFolio' / 'packages' / 'folio_tools'
    dart = work / 'dart-sdk' / 'bin' / 'dart'
    env = dict(os.environ, FOLIO_HOME=str(models.parent), CRISPEMBED_EXECUTABLE=str(cli),
               CRISPEMBED_LIBRARY=str(library), CRISPEMBED_DIACRITIZER_SECOND_OPINION='1')
    probe = max(native['cases'], key=lambda row: len(row['offered']))
    grammar = max(native['reader_cases']['comparison']['grammar_fixture'], key=lambda row: row['suggestions'])
    grammar_text = {ref: text for ref, text, _ in grammar_cases()}[grammar['ref']]
    checks = (
        ('native_probe', probe['text'], {'native_offers': len(probe['offered'])}),
        ('grammar', grammar_text, {'reference': grammar['ref'], 'native_offers': grammar['suggestions']}),
        ('protected', 'قَال محمد، عَلَم وعلم.', {}),
    )
    receipts = []
    for label, text, metadata in checks:
        call = [dart, 'run', 'bin/folio.dart', 'marks', '--json', '--model=marks-arabic']
        baseline = json.loads(runner.capture([*call, text], cwd=package, env=env))
        augmented = json.loads(runner.capture([*call, '--second-opinion=yes', text], cwd=package, env=env))
        suggestions = 0
        for passage in augmented['passages']:
            for word in passage['words']:
                opinion = word.pop('second_opinion', None)
                if opinion is None:
                    continue
                runner.require(word.get('marks') == 'modelled' and 'edition' not in word
                               and word.get('doubtful') is True and opinion != word['text']
                               and opinion in {other['text'] for other in word.get('other', [])},
                               f'Folio returned an opinion outside its doubtful alternatives in {label}')
                suggestions += 1
        runner.require(augmented == baseline, f'Folio review changed its baseline response in {label}')
        receipts.append({'case': label, 'suggestions': suggestions, 'baseline_preserved': True, **metadata})
    return receipts


def main():
    runner.require(os.environ.get('GITHUB_ACTIONS') == 'true' and os.environ.get('RUNNER_OS') == 'Linux',
                   'Use the authorized GitHub-hosted Ubuntu job')
    out = Path(os.environ['HEAVY_OUT'])
    work = Path(os.environ['HEAVY_SCRATCH']) / 'arabic-reader'
    work.mkdir(parents=True, exist_ok=False)
    runner.SOURCE_OVERLAYS = json.loads(Path(__file__).with_name('arabic-reader-overlays.json').read_text())
    args = SimpleNamespace(embed_source=EMBED, bundle=None, reader_cases=True)
    report = {}

    def run(label, source, check):
        try:
            data = check()
        except Exception as error:
            row = {'source': source, 'status': 'FAIL', 'error': str(error)}
        else:
            row = {'source': source, 'status': 'PASS', 'result': data}
        report[label] = row
        print(json.dumps({label: row}, ensure_ascii=False), flush=True)
        (out / 'arabic-reader-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

    run('native', EMBED, lambda: runner.native(work, args))
    run('folio_dart', FOLIO, lambda: runner.folio(work, FOLIO))
    if report['native']['status'] == report['folio_dart']['status'] == 'PASS':
        run('folio_cli', FOLIO, lambda: folio_cli(work, report['native']['result']))
    else:
        report['folio_cli'] = {'source': FOLIO, 'status': 'UNRUN', 'reason': 'Native or Dart prerequisite failed'}
        (out / 'arabic-reader-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (out / 'summary.md').write_text(
        '### Arabic reader validation\n\n' +
        ''.join(f"- {label} {row['status']}\n" for label, row in report.items())
    )
    if report['native']['status'] == 'PASS':
        (out / 'arabic-reader-review.json').write_text(
            json.dumps(review_receipt(report), ensure_ascii=False, indent=2) + '\n'
        )
    runner.require(all(row['status'] == 'PASS' for row in report.values()), 'One or more Arabic reader checks failed')


if __name__ == '__main__':
    main()
