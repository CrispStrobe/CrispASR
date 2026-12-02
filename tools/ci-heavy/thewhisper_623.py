#!/usr/bin/env python3
"""Hosted CPU qualification of the standard TheWhisper checkpoint, not Elastic SDK.

Prepare checkpoints converted bytes/reference in the workflow artifact. Validate
consumes that completed artifact before any native build or inference. No upload
to a model registry, GPU run, quantization sweep or performance claim.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['prepare', 'validate'], required=True)
    parser.add_argument('--producer-run', type=int)
    args = parser.parse_args()
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        raise RuntimeError('Hosted-only: no model download/build/inference on the shared host')
    if args.phase == 'validate' and not args.producer_run:
        parser.error('validate requires --producer-run')
    os.environ.update(USE_TF='0', TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    out = Path(os.environ['HEAVY_OUT'])
    scratch = Path(os.environ['HEAVY_SCRATCH']) / 'thewhisper-623'
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    receipt = {'script_version': 1, 'phase': args.phase, 'passed': False,
               'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'script_sha256': sha(__file__), 'phases': {}, 'cases': [],
               'scope': 'standard root checkpoint CPU conversion/reference/logits/CLI/session; not Elastic, GPU, VRAM or speed'}

    def save():
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False,
                                                   allow_nan=False) + '\n')

    def run(command, label, timeout=3600):
        save()
        try:
            with (out / f'{label}.log').open('w') as log:
                result = subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log,
                                        stderr=subprocess.STDOUT, timeout=timeout)
            receipt['phases'][label] = {'returncode': result.returncode}
            save()
            if result.returncode:
                raise RuntimeError(f'{label} failed rc={result.returncode}; retained log')
        except subprocess.TimeoutExpired:
            receipt['phases'][label] = {'timeout_seconds': timeout}
            save()
            raise

    try:
        save()
        run([sys.executable, '-B', ROOT / 'tests/test_thewhisper_acceptance_checks.py', '-v'],
            'pure-acceptance-controls', 60)
        if args.phase == 'prepare':
            from thewhisper_reference import prepare
            manifest = prepare(ROOT, scratch, out, run)
            receipt['prepared_manifest_sha256'] = sha(out / 'prepared/manifest.json')
            receipt['converted_model_sha256'] = manifest['model_sha256']
            receipt['passed'] = True
            return

        # Require the exact same producer commit and successful terminal job.
        metadata = scratch / 'producer-run.json'
        with metadata.open('w') as stream:
            subprocess.run(['gh', 'api', f'repos/CrispStrobe/CrispASR/actions/runs/{args.producer_run}'],
                           stdout=stream, check=True, timeout=60)
        producer = json.loads(metadata.read_text())
        if producer['conclusion'] != 'success' or producer['head_sha'] != receipt['source_commit']:
            raise RuntimeError('Producer must be successful and match the exact consumer source commit')
        receipt['producer_run'] = args.producer_run
        downloaded = scratch / f'producer-{args.producer_run}'
        downloaded.mkdir()
        run(['gh', 'run', 'download', str(args.producer_run), '--repo', 'CrispStrobe/CrispASR',
             '--name', f'heavy-{args.producer_run}', '--dir', downloaded], 'download-prepared', 1200)
        prepared = downloaded / 'prepared'
        if not (prepared / 'COMPLETE.json').is_file():
            raise RuntimeError('Producer completion marker missing')
        manifest_path = prepared / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        complete = json.loads((prepared / 'COMPLETE.json').read_text())
        if complete['manifest_sha256'] != sha(manifest_path) or complete['cases'] != 2:
            raise RuntimeError('Producer completion marker/manifest identity mismatch')
        if manifest['source_commit'] != receipt['source_commit']:
            raise RuntimeError('Prepared reference/source commit mismatch')
        for name, digest in manifest['files'].items():
            path = prepared / name
            if not path.resolve().is_relative_to(prepared.resolve()) or sha(path) != digest:
                raise RuntimeError(f'Prepared file identity mismatch: {name}')
        if sha(prepared / manifest['model']) != manifest['model_sha256']:
            raise RuntimeError('Converted model identity mismatch')
        for name, digest in manifest['runtime_source_sha256'].items():
            if sha(ROOT / name) != digest:
                raise RuntimeError(f'Runtime source changed: {name}')
        pin = subprocess.check_output(['git', 'rev-parse', 'HEAD:ggml'], cwd=ROOT, text=True).strip()
        if pin != manifest['ggml_revision']:
            raise RuntimeError('Prepared/native ggml pin mismatch')
        shutil.copy2(manifest_path, out / 'prepared-manifest.json')
        receipt['prepared_manifest_sha256'] = sha(manifest_path)
        build = scratch / 'build'
        run(['cmake', '-S', ROOT, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
             '-DBUILD_SHARED_LIBS=ON', '-DGGML_NATIVE=OFF', '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF',
             '-DGGML_VULKAN=OFF', '-DGGML_BLAS=OFF', '-DCRISPASR_BUILD_SERVER=OFF',
             '-DCRISPASR_BUILD_TESTS=OFF'], 'configure-native')
        run(['cmake', '--build', build, '--target', 'crispasr-cli', 'crispasr-lib', '-j2'],
            'build-native', 5400)
        libraries = list(build.rglob('libcrispasr.so'))
        if len(libraries) != 1:
            raise RuntimeError('Expected exactly one native shared library')
        library = libraries[0].resolve()
        cli = build / 'bin/crispasr'
        if not cli.is_file():
            raise RuntimeError('Actual CLI build output missing')
        probe = scratch / 'thewhisper-logit-probe'
        run(['c++', '-std=c++17', '-O2', '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'ggml/include'),
             ROOT / 'tests/fixtures/thewhisper-logit-probe.cpp', library,
             '-Wl,-rpath,' + str(library.parent), '-o', probe], 'compile-logit-probe')
        receipt['native_binary_sha256'] = {'cli': sha(cli), 'library': sha(library), 'probe': sha(probe)}
        receipt['native_dependencies_sha256'] = {
            str(p.relative_to(build)): sha(p) for p in build.rglob('*.so*') if p.is_file()}
        # Run session inference in child processes. Each arm releases its model
        # before the next, and no failed case is silently dropped from the report.
        import numpy as np
        from thewhisper_acceptance_checks import require_logits, require_transcript, AcceptanceError
        model = prepared / manifest['model']
        for case in manifest['cases']:
            name = case['name']
            case_out = out / name
            case_out.mkdir()
            result = {'name': name, 'language': case['language'], 'passed': False,
                      'reference_text': case['reference_text']}
            receipt['cases'].append(result)
            native_logits = case_out / 'native-logits.f32'
            run([probe, model, prepared / case['mel'], case['n_mels'], case['n_frames'],
                 ','.join(map(str, case['prefill_tokens'])), native_logits, '2'], f'{name}-logits')
            reference = np.fromfile(prepared / case['logits'], dtype='<f4')
            actual = np.fromfile(native_logits, dtype='<f4')
            try:
                result['logits'] = require_logits(reference.tolist(), actual.tolist())
            except AcceptanceError as error:
                result['logits'] = error.report
                save()
                raise
            output_stem = case_out / 'cli'
            run([cli, '--backend', 'whisper', '-m', model, '-f', prepared / case['audio'],
                 '--no-gpu', '-l', case['language'], '-nt', '-np', '-otxt', '-of', output_stem,
                 '-bs', '1', '-bo', '1', '-tp', '0', '-tpi', '0'], f'{name}-cli', 1200)
            cli_text = output_stem.with_suffix('.txt').read_text()
            result['cli_text'] = cli_text
            try:
                result['cli_transcript'] = require_transcript(case['reference_text'], cli_text)
            except AcceptanceError as error:
                result['cli_transcript'] = error.report
                save()
                raise
            session_output = case_out / 'session.json'
            run([sys.executable, ROOT / 'tools/ci-heavy/thewhisper_623_session.py', library,
                 model, prepared / case['audio'], case['language'], session_output], f'{name}-session', 1200)
            session = json.loads(session_output.read_text())
            result['session'] = session
            try:
                result['session_transcript'] = require_transcript(case['reference_text'], session['text'])
            except AcceptanceError as error:
                result['session_transcript'] = error.report
                save()
                raise
            result['passed'] = True
            save()
        if len(receipt['cases']) != 2 or not all(c['passed'] for c in receipt['cases']):
            raise RuntimeError('Both declared fixture cases must complete')
        receipt['passed'] = True
    finally:
        save()
        (out / 'summary.md').write_text(
            f"TheWhisper standard checkpoint CPU {args.phase}: {'PASS' if receipt['passed'] else 'FAIL'}\n\n"
            'Two-fixture bounded conversion/logit/transcript qualification only. No Elastic SDK, '
            'GPU, VRAM, quantization or broad multilingual claim.\n')


if __name__ == '__main__':
    main()
