#!/usr/bin/env python3
"""Validate the real CrispEmbed Arabic review CLI on a hosted CPU worker."""

import argparse
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata
import urllib.request
import zipfile


MODELS = {
    'ichkil': (
        'cstr/ichkil-GGUF', 'e34a516ccb4105939ac611bb1b665117f8563358',
        'ichkil-q8_0.gguf', '58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd'),
    'tashkeel': (
        'cstr/CrispTashkeel-GGUF', '78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77',
        'arabic-q8_0.gguf', '9f4d5564611149d8f062fb1580c5e6bda22ef7e105ae34f1e5c9408c1c4b73ae'),
}
MARKS = re.compile(r'[\u064b-\u0652\u0670]')
CPUS = '2'
SOURCE_OVERLAYS = {}
READER_CASES_SOURCE = None
DART_VERSION = '3.12.0'


def require(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def capture(command, **kwargs):
    return subprocess.check_output([str(arg) for arg in command], timeout=120, **kwargs)


def checked(command, **kwargs):
    print('+', ' '.join(map(str, command)), flush=True)
    subprocess.run([str(arg) for arg in command], check=True, timeout=1800, **kwargs)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checkout(repo, sha, path):
    overlay = SOURCE_OVERLAYS.get(sha)
    base = overlay['base'] if overlay else sha
    checked(['git', 'init', '-q', path])
    checked(['git', '-C', path, 'fetch', '--depth=1', f'https://github.com/CrispStrobe/{repo}.git', base])
    checked(['git', '-C', path, 'checkout', '-q', '--detach', 'FETCH_HEAD'])
    require(capture(['git', '-C', path, 'rev-parse', 'HEAD']).decode().strip() == base, 'Unexpected source revision')
    if overlay:
        checked(['git', '-C', path, 'apply', '--index', '-'], input=base64.b64decode(overlay['patch'], validate=True))
    tree = capture(['git', '-C', path, 'write-tree']).decode().strip()
    require(not overlay or tree == overlay['tree'], f'{repo} staged source differs from the declared tree')
    require(not capture(['git', '-C', path, 'diff', '--name-only']), f'{repo} source differs from its index')
    print(json.dumps({'repo': repo, 'source': sha, 'base': base, 'tree': tree}), flush=True)


def dart_sdk(work):
    url = f'https://storage.googleapis.com/dart-archive/channels/stable/release/{DART_VERSION}/sdk/dartsdk-linux-x64-release.zip'
    with urllib.request.urlopen(url + '.sha256sum', timeout=45) as response:
        expected = response.read(512).decode().split()[0]
    archive = work / 'dart-sdk.zip'
    with urllib.request.urlopen(url, timeout=60) as response, archive.open('xb') as out:
        remaining = 300 * 1024**2
        while block := response.read(1024**2):
            remaining -= len(block)
            require(remaining >= 0, 'Dart SDK archive exceeds 300 MiB')
            out.write(block)
    require(digest(archive) == expected, 'Unexpected Dart SDK archive bytes')
    with zipfile.ZipFile(archive) as sdk:
        sdk.extractall(work)
        for info in sdk.infolist():
            path = work / info.filename
            mode = (info.external_attr >> 16) & 0o777
            if not info.is_dir() and mode:
                path.chmod(mode)
    print(json.dumps({'dart_version': DART_VERSION, 'sdk_sha256': expected}), flush=True)
    return work / 'dart-sdk/bin/dart'


def model_path(work, bundle, spec):
    repo, rev, filename, expected = spec
    if bundle is not None:
        path = bundle / filename
    else:
        path = work / filename
        url = f'https://huggingface.co/{repo}/resolve/{rev}/{filename}'
        with urllib.request.urlopen(url, timeout=45) as response, path.open('xb') as out:
            remaining = 20 * 1024**2
            while block := response.read(1024**2):
                remaining -= len(block)
                require(remaining >= 0, f'Oversized input {filename}')
                out.write(block)
    require(digest(path) == expected, f'Unexpected weights: {filename}')
    return path


def read_words(cli, model, text, secondary=None, gated=False):
    cmd = [cli, '--diacritize', model, '--json', '--skip-marked-words', '-t', CPUS]
    if secondary is not None:
        cmd += ['--diacritize-second-opinion', secondary]
    env = dict(os.environ)
    env.pop('CRISPEMBED_DIACRITIZER_SECOND_OPINION', None)
    if gated:
        env['CRISPEMBED_DIACRITIZER_SECOND_OPINION'] = '1'
    data = capture(cmd, input=text.encode(), env=env)
    return json.loads(data)


def compare_readings(cli, ichkil, second, text):
    primary = read_words(cli, ichkil, text)
    augmented = read_words(cli, ichkil, text, secondary=second, gated=True)
    secondary = read_words(cli, second, text)
    require(primary['language'] == 'ar' and MARKS.sub('', primary['text']) == MARKS.sub('', text),
            'Primary changed content or returned the wrong language')
    require(primary['words'], 'Primary returned no Arabic words')
    second_by_span = {tuple(word['input']): word['text'] for word in secondary['words']}
    source = text.encode()
    offered = []
    baseline_words = []
    for row in augmented['words']:
        word = dict(row)
        candidate = word.pop('second_opinion', None)
        baseline_words.append(word)
        if candidate is None:
            continue
        offset, length = word['input']
        original = source[offset:offset + length].decode()
        require(not MARKS.search(original), 'A supplied mark was offered a replacement')
        require(candidate in word['readings'] and candidate == second_by_span[(offset, length)],
                'Suggestion lacks agreement at the original byte span')
        require(MARKS.sub('', candidate) == MARKS.sub('', original), 'Suggestion changed a base letter')
        offered.append({'input': [offset, length], 'original': original, 'opinion': candidate})
    require(dict(augmented, words=baseline_words) == primary,
            'Second opinion changed primary response, offsets or certainty')
    return primary, secondary, augmented, offered


def operators(cli, ichkil, second):
    cases = (
        'قَال محمد، عَلَم وعلم.',
        'تحت سماء عمان، يرفع الناس علم البلاد.',
        'شرح المعلم معنى البيت.\nأين تقع عمان؟',
        'مرّ بالباب ٢٠٢٦، ثم قال: هذا كتاب.',
    )
    return [{'text': case, 'offered': compare_readings(cli, ichkil, second, case)[3], 'primary_preserved': True}
            for case in cases]


def native(work, args):
    src = work / 'CrispEmbed'
    if args.bundle:
        src = args.bundle / 'CrispEmbed'
        require(capture(['git', '-C', src, 'rev-parse', 'HEAD']).decode().strip() == args.embed_source,
                'Mounted source has the wrong revision')
        require(not capture(['git', '-C', src, 'status', '--porcelain', '--untracked-files=no']),
                'Mounted tracked source differs from the pinned commit')
    else:
        checkout('CrispEmbed', args.embed_source, src)
        checked(['git', '-C', src, 'submodule', 'update', '--init', '--depth', '1', 'ggml'])
    ggml = capture(['git', '-C', src / 'ggml', 'rev-parse', 'HEAD']).decode().strip()
    gitlink = capture(['git', '-C', src, 'rev-parse', ':ggml']).decode().strip()
    require(ggml == gitlink, 'Unexpected ggml submodule revision')
    weights = {name: model_path(work, args.bundle, spec) for name, spec in MODELS.items()}
    build = work / 'build'
    generator = ['-G', 'Ninja'] if shutil.which('ninja') else []
    mem = Path('/proc/meminfo').read_text()
    available_kib = int(re.search(r'^MemAvailable:\s+(\d+)', mem, re.MULTILINE)[1])
    print(json.dumps({'available_kib_before_build': available_kib, 'load': os.getloadavg(), 'jobs': int(CPUS)}),
          flush=True)
    require(available_kib >= 3 * 1024**2, 'Hosted CPU build needs at least 3 GiB of available memory')
    checked(['cmake', '-S', src, '-B', build, *generator, '-DCMAKE_BUILD_TYPE=Release',
             '-DGGML_NATIVE=OFF', '-DCRISPEMBED_NATIVE=OFF', '-DGGML_CUDA=OFF',
             '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF', '-DCRISPEMBED_ARABIC_NLP=OFF'])
    checked(['cmake', '--build', build, '--parallel', CPUS, '--target', 'crispembed-cli', 'test-diacritizer'])
    binaries = [p for p in build.rglob('crispembed') if p.is_file() and os.access(p, os.X_OK)]
    tests = [p for p in build.rglob('test-diacritizer') if p.is_file() and os.access(p, os.X_OK)]
    require(len(binaries) == len(tests) == 1, 'Expected one CLI and one contract test executable')
    checked(tests, cwd=build)
    checked([sys.executable, src / 'tests/test_diacritizer_clients.py', '--cli', binaries[0],
             'Clients.test_cli', 'Clients.test_cli_second_opinion_guards'], cwd=build)
    cases = operators(binaries[0], weights['ichkil'], weights['tashkeel'])
    report = {'source': args.embed_source, 'ggml': ggml, 'suite': 'native Arabic second-opinion CLI contract',
            'cases': cases, 'total_agreements': sum(len(row['offered']) for row in cases),
            'weights': {name: spec[-1] for name, spec in MODELS.items()},
            'scope': 'Runs two real models. Positive selector coverage depends on the number of agreements. No accuracy or default-change verdict.'}
    print(json.dumps({'native_contract': report}, ensure_ascii=False), flush=True)
    if args.reader_cases:
        if READER_CASES_SOURCE is not None:
            module = work / 'arabic_reader_cases.py'
            module.write_text(READER_CASES_SOURCE, encoding='utf-8')
            print(json.dumps({'reader_case_source_sha256': digest(module)}), flush=True)
            sys.path.insert(0, str(work))
        from arabic_reader_cases import reader_checks

        def predict(text):
            return compare_readings(binaries[0], weights['ichkil'], weights['tashkeel'], text)[:3]

        report['reader_cases'] = reader_checks(work, predict)
    return report


def training(work, sha):
    src = work / 'CrispEmbed-training'
    checkout('CrispEmbed', sha, src)
    checked([sys.executable, '-m', 'unittest', 'discover', '-s', 'tools/diacritics/train',
             '-p', 'test_arabic_candidate.py'], cwd=src)


def folio(work, sha):
    src = work / 'CrispFolio'
    checkout('CrispFolio', sha, src)
    dart = dart_sdk(work)
    checked([dart, 'pub', 'get', '--enforce-lockfile'], cwd=src)
    package = src / 'packages/folio_tools'
    checked([dart, 'test', 'test/marks_second_opinion_test.dart'], cwd=package)
    for path in ('lib/src/marks.dart', 'lib/src/folder.dart', 'test/marks_second_opinion_test.dart'):
        checked([dart, 'analyze', path], cwd=package)


def check_folio_readings(text, baseline, reviewed, helper):
    """Match Folio's words to the actual UTF-8 helper reply on the Arabic fixtures."""
    def nfc(value):
        return unicodedata.normalize('NFC', value)

    require(helper['language'] == 'ar' and MARKS.sub('', helper['text']) == MARKS.sub('', text),
            'Helper changed the input letters or punctuation')
    offers = {}
    for word in helper['words']:
        if 'second_opinion' in word:
            span = tuple(word['input'])
            suggestion = word['second_opinion']
            require(span not in offers and suggestion in word['readings'] and suggestion != word['text'],
                    'Unexpected helper alternative')
            offers[span] = nfc(suggestion)

    reviewed = copy.deepcopy(reviewed)
    require(reviewed['language'] == 'ar' and len(reviewed['passages']) == 1, 'Expected one Arabic passage')
    passage = reviewed['passages'][0]
    require(MARKS.sub('', passage['text']) == MARKS.sub('', text), 'Folio changed the input content')
    source = list(re.finditer(r'[\u0621-\u063a\u0641-\u0652\u0670\u0671]+', text))
    require(source and len(source) == len(passage['words']), 'Unexpected Folio word alignment')
    shown = []
    matched = set()
    for match, word in zip(source, passage['words'], strict=True):
        span = len(text[:match.start()].encode()), len(match[0].encode())
        require(MARKS.sub('', word['text']) == MARKS.sub('', match[0]), 'Folio changed a source word')
        if MARKS.search(match[0]):
            require(word['text'] == match[0] and span not in offers, 'An edition reading changed')
        if span in offers:
            matched.add(span)
            require(MARKS.sub('', offers[span]) == match[0], 'Helper changed a source word')
        if 'second_opinion' not in word:
            continue
        opinion = word.pop('second_opinion')
        require(span in offers and nfc(opinion) == offers[span], 'Folio suggestion differs from its helper span')
        require(word['marks'] == 'modelled' and 'edition' not in word and word.get('doubtful') is True
                and nfc(opinion) != nfc(word['text']) and opinion in [r['text'] for r in word.get('other', [])],
                'Expected a displayed doubtful model alternative')
        shown.append({'input': list(span), 'opinion': opinion})
    require(matched == offers.keys(), 'Unaligned helper offer')
    require(reviewed == baseline, 'Folio changed its baseline response')
    return {'native_offers': len(offers), 'shown': shown, 'abstained': len(offers) - len(shown),
            'baseline_preserved': True}


def folio_cli(work):
    """Run the actual Dart entry point with a checked native marker and trace its helper."""
    build = work / 'build'
    checked(['cmake', '--build', build, '--parallel', CPUS, '--target', 'crispembed-shared'])
    cli, = (p for p in build.rglob('crispembed') if p.is_file() and os.access(p, os.X_OK))
    library, = (p for p in build.rglob('libcrispembed.so') if p.is_file())
    models = work / 'folio-library' / 'models'
    models.mkdir(parents=True)
    for name, model in [('ichkil', 'marks-arabic'), ('tashkeel', 'marks-tashkeel')]:
        shutil.copyfile(work / MODELS[name][2], models / (model + '.gguf'))
    repo = work / 'CrispFolio'
    package = repo / 'packages/folio_tools'
    dart = work / 'dart-sdk/bin/dart'
    # Use the same library lookup as FolderLibrary.mark, in the same process.
    entry = work / 'checked_folio.dart'
    entry.write_text("""
import 'dart:ffi';
import 'dart:io';
import 'package:folio_translate/native.dart' show NativeMarker, nativeLibrary;
import '%s' as cli;
Future<void> main(List<String> args) async {
  final lib = nativeLibrary('crispembed');
  if (lib == null || lib != Platform.environment['CRISPEMBED_LIBRARY'] ||
      !NativeMarker.isIn(lib) ||
      !DynamicLibrary.open(lib).providesSymbol('crispembed_diacritizer_read_words')) {
    throw StateError('Expected the native CrispEmbed word reader');
  }
  await cli.main(args);
}
""" % (package / 'bin/folio.dart').as_uri())
    trace = work / 'helper-trace.json'
    helper = work / 'trace-helper'
    helper.write_text("""#!/usr/bin/env python3
import json, os, subprocess, sys
data = sys.stdin.buffer.read()
reply = subprocess.check_output([os.environ['REAL_CLI'], *sys.argv[1:]], input=data, timeout=50)
with open(os.environ['HELPER_TRACE'], 'x') as out:
    json.dump([data.decode(), json.loads(reply)], out)
sys.stdout.buffer.write(reply)
""")
    helper.chmod(0o700)
    env = dict(os.environ, FOLIO_HOME=str(models.parent), CRISPEMBED_EXECUTABLE=str(helper),
               REAL_CLI=str(cli), HELPER_TRACE=str(trace), CRISPEMBED_LIBRARY=str(library),
               CRISPEMBED_DIACRITIZER_SECOND_OPINION='1')
    command = [dart, f'--packages={repo / ".dart_tool/package_config.json"}', entry,
               'marks', '--json', '--model=marks-arabic']
    receipts = []
    for label, text in [('knowledge', 'طلب الطالب العلم في المدرسة.'), ('protected', 'قَال محمد، عَلَم وعلم.')]:
        baseline = json.loads(capture([*command, text], cwd=package, env=env))
        require(not trace.exists(), 'Folio baseline unexpectedly ran the helper')
        reviewed = json.loads(capture([*command, '--second-opinion=yes', text], cwd=package, env=env))
        require(trace.is_file(), 'Folio did not call the helper')
        original, reply = json.loads(trace.read_text())
        trace.unlink()
        require(original == text, 'Folio changed the helper input')
        receipts.append(dict(case=label, **check_folio_readings(text, baseline, reviewed, reply)))
    require(receipts[0]['native_offers'] > 0, 'No native offer on the known positive grammar fixture')
    return {'cli_sha256': digest(cli), 'library_sha256': digest(library), 'cases': receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embed-source', required=True, help='Full CrispStrobe/CrispEmbed commit')
    parser.add_argument('--folio-source', help='Full CrispStrobe/CrispFolio commit for the focused Dart tests')
    parser.add_argument('--folio-cli', action='store_true', help='Check Folio CLI output against its actual native helper')
    parser.add_argument('--training-source', help='Full CrispStrobe/CrispEmbed commit for training input controls')
    parser.add_argument('--reader-cases', action='store_true', help='Compare the pinned reader control passages')
    parser.add_argument('--bundle', type=Path, help='Mounted Kaggle input with exact source and model files')
    args = parser.parse_args()
    require(not args.folio_cli or args.folio_source, '--folio-cli requires --folio-source')
    for sha in (args.embed_source, args.folio_source, args.training_source):
        require(sha is None or re.fullmatch(r'[0-9a-f]{40}', sha), 'Use full commit SHAs')
    kaggle = Path('/kaggle/input').is_dir() and bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE'))
    colab = 'google.colab' in sys.modules and Path('/content').is_dir()
    require(kaggle or colab, 'Run on a configured Kaggle CPU or Colab CPU worker')
    require(not kaggle or args.bundle is not None, 'Kaggle CPU requires mounted inputs')
    require(not kaggle or not (args.training_source or args.folio_source or args.reader_cases),
            'The optional training, Folio, and reader checks require Colab network access')
    work = Path('/kaggle/temp' if kaggle else '/content') / 'arabic-second-opinion'
    work.mkdir(parents=True, exist_ok=False)
    report = {}
    steps = []
    if args.training_source:
        steps.append(('training', args.training_source, lambda: training(work, args.training_source)))
    if args.folio_source:
        steps.append(('folio', args.folio_source, lambda: folio(work, args.folio_source)))
    steps.insert(0, ('native', args.embed_source, lambda: native(work, args)))
    if args.folio_cli:
        steps.append(('folio_cli', args.folio_source, lambda: folio_cli(work)))
    for label, sha, run in steps:
        if label == 'folio_cli' and any(report[key]['status'] != 'PASS' for key in ('native', 'folio')):
            report[label] = {'source': sha, 'status': 'UNRUN', 'reason': 'Native or Dart prerequisite failed'}
            continue
        try:
            report[label] = {'source': sha, 'status': 'PASS', 'result': run()}
        except Exception as error:
            report[label] = {'source': sha, 'status': 'FAIL', 'error': str(error)}
        print(json.dumps({label: report[label]}, ensure_ascii=False), flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if kaggle:
        (Path('/kaggle/working') / 'arabic-second-opinion.json').write_text(json.dumps(report, ensure_ascii=False) + '\n')
    require(all(row['status'] == 'PASS' for row in report.values()), 'One or more hosted checks failed')


if __name__ == '__main__':
    main()
