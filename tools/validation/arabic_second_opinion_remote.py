#!/usr/bin/env python3
"""Validate the real CrispEmbed Arabic review CLI on a hosted CPU worker."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embed-source', required=True, help='Full CrispStrobe/CrispEmbed commit')
    parser.add_argument('--folio-source', help='Full CrispStrobe/CrispFolio commit for the focused Dart tests')
    parser.add_argument('--training-source', help='Full CrispStrobe/CrispEmbed commit for training input controls')
    parser.add_argument('--reader-cases', action='store_true', help='Compare the pinned reader control passages')
    parser.add_argument('--bundle', type=Path, help='Mounted Kaggle input with exact source and model files')
    args = parser.parse_args()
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
    for label, sha, run in steps:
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
