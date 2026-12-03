#!/usr/bin/env python3
"""Hosted-only, one-fixture CPU flash-attention diagnostic; no qualification.

Consumes the completed pinned F16 producer, builds one unchanged runtime and
probe, and records Korean default/no-flash arms. No CLI/session/model matrix,
capture environment, production default change or acceptance claim.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_SOURCE = '6486d6f8090b832e142e5d25205fc897137dcc1c'
PRODUCER_RUN = 47048610521
MANIFEST_SHA = '9b853787ad8b9f50881641933efcd307de2bca93c410dabf308e939238f15ae3'
MODEL_SHA = '8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3'
PRIOR_KOREAN_DEFAULT_SHA = '86f86287eb58bc5895bc64d78b46ff7974abe915f25fee3d611b0873f2873b2a'
PROTECTED = ('src', 'include', 'ggml', 'CMakeLists.txt', 'cmake')
CAPTURE_ENV = ('CRISPASR_ACTDUMP_OUT', 'CRISPASR_ACTDUMP_TENSOR', 'CRISPASR_IMATRIX_OUT')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root, name):
    if (not isinstance(name, str) or not name or '\\' in name or name.startswith('/') or
            any(part in ('', '.', '..') for part in name.split('/'))):
        raise RuntimeError('Unsafe prepared/source file path')
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise RuntimeError(f'Missing or escaping prepared/source file: {name}')
    return path


def score_pair(reference, default, no_flash):
    """Record both fixed gates without promoting a diagnostic into acceptance."""
    from thewhisper_acceptance_checks import AcceptanceError, logit_metrics, require_logits
    gates = []
    for vector in (default, no_flash):
        try:
            gates.append(require_logits(reference, vector))
        except AcceptanceError as error:
            gates.append(error.report)
    if gates[0]['passed']:
        interpretation = 'INCONCLUSIVE: default control did not reproduce the failing gate'
    elif gates[1]['passed']:
        interpretation = 'Attention-path sensitivity candidate; inspect matched controls, not model qualification'
    else:
        interpretation = 'Both attention paths fail; no cause or runtime fix established'
    return {'default_gate': gates[0], 'no_flash_gate': gates[1],
            'default_vs_no_flash': logit_metrics(default, no_flash),
            'default_control_reproduces_failed_gate': not gates[0]['passed'],
            'thresholds_unchanged': {'minimum_cosine': 0.999, 'maximum_relative_l2': 0.02},
            'interpretation': interpretation, 'model_accepted': False}


def main():
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        raise RuntimeError('Hosted-only diagnostic: no download/build/model execution on the shared host')
    out = Path(os.environ['HEAVY_OUT'])
    scratch = Path(os.environ['HEAVY_SCRATCH']) / 'thewhisper-attention-diag'
    out.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    removed = [name for name in CAPTURE_ENV if name in environment]
    for name in CAPTURE_ENV:
        environment.pop(name, None)
    environment.update(USE_TF='0', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    receipt = {
        'script_version': 1, 'diagnostic_only': True, 'model_accepted': False,
        'diagnostic_measurements_completed': False, 'measurement_method_head': None,
        'runtime_source_commit': RUNTIME_SOURCE, 'producer_source_commit': RUNTIME_SOURCE,
        'producer_run': PRODUCER_RUN, 'script_sha256': sha(__file__),
        'capture_environment_removed': removed, 'capture_environment_keys_absent': list(CAPTURE_ENV),
        'prior_korean_default_logits_sha256': PRIOR_KOREAN_DEFAULT_SHA,
        'prior_default_sha_scope': 'Retained failing Korean baseline identity; no new download or acceptance.',
        'phases': {}, 'arms': [],
        'scope': 'Only ko369 F16 CPU public-context-default/no-flash logit measurements against one eager reference; '
                 'no production change, CLI/session, GPU, performance or model qualification.',
    }

    def save():
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False,
                                                   allow_nan=False) + '\n')

    def run(command, label, timeout=3600):
        command = list(map(str, command))
        receipt['phases'][label] = {'command': command, 'status': 'running'}
        save()
        try:
            with (out / f'{label}.log').open('w') as stream:
                result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=timeout)
            receipt['phases'][label].update(status='completed', returncode=result.returncode,
                                           log_sha256=sha(out / f'{label}.log'))
            save()
            if result.returncode:
                raise RuntimeError(f'{label} failed rc={result.returncode}; retained raw log')
        except subprocess.TimeoutExpired:
            receipt['phases'][label].update(status='timeout', timeout_seconds=timeout)
            save()
            raise

    try:
        scratch.mkdir(parents=True, exist_ok=False)
        receipt['measurement_method_head'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        # A diagnostic method commit can differ from the producer. Runtime
        # source cannot: enforce the pinned reference source independently.
        exists = subprocess.run(['git', 'cat-file', '-e', RUNTIME_SOURCE + '^{commit}'],
                                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if exists.returncode:
            run(['git', 'fetch', '--no-tags', '--depth', '1', 'origin', RUNTIME_SOURCE], 'fetch-runtime-base', 120)
        run(['git', 'diff', '--quiet', RUNTIME_SOURCE, 'HEAD', '--', *PROTECTED], 'runtime-base-diff', 60)
        run(['git', 'diff', '--quiet', 'HEAD', '--', *PROTECTED], 'runtime-worktree-diff', 60)
        run(['gh', 'api', f'repos/CrispStrobe/CrispASR/actions/runs/{PRODUCER_RUN}'], 'producer-run-api', 60)
        producer = json.loads((out / 'producer-run-api.log').read_text())
        if (producer.get('id') != PRODUCER_RUN or producer.get('status') != 'completed' or
                producer.get('conclusion') != 'success' or producer.get('head_sha') != RUNTIME_SOURCE or
                (producer.get('repository') or {}).get('full_name') != 'CrispStrobe/CrispASR'):
            raise RuntimeError('Pinned producer must be completed/successful at the explicit runtime source')
        downloaded = scratch / f'producer-{PRODUCER_RUN}'
        downloaded.mkdir()
        run(['gh', 'run', 'download', str(PRODUCER_RUN), '--repo', 'CrispStrobe/CrispASR',
             '--name', f'heavy-{PRODUCER_RUN}', '--dir', downloaded], 'download-prepared', 1200)
        prepared = downloaded / 'prepared'
        manifest_path = safe_path(prepared, 'manifest.json')
        complete_path = safe_path(prepared, 'COMPLETE.json')
        if sha(manifest_path) != MANIFEST_SHA:
            raise RuntimeError('Pinned prepared manifest SHA mismatch')
        manifest = json.loads(manifest_path.read_text())
        complete = json.loads(complete_path.read_text())
        if (manifest.get('source_commit') != RUNTIME_SOURCE or manifest.get('model_sha256') != MODEL_SHA or
                manifest.get('attention_implementation') != 'eager' or complete.get('manifest_sha256') != MANIFEST_SHA or
                complete.get('model_sha256') != MODEL_SHA or complete.get('cases') != 2 or
                len(manifest.get('cases', [])) != 2):
            raise RuntimeError('Producer COMPLETE/source/model/reference attention identity mismatch')
        verified = {}
        if not isinstance(manifest.get('files'), dict) or not manifest['files']:
            raise RuntimeError('Prepared file hash manifest missing')
        for name, digest in manifest['files'].items():
            actual = sha(safe_path(prepared, name))
            if actual != digest:
                raise RuntimeError(f'Prepared file SHA mismatch: {name}')
            verified[name] = actual
        model = safe_path(prepared, manifest['model'])
        if verified.get(manifest['model']) != MODEL_SHA:
            raise RuntimeError('Verified F16 model SHA mismatch')
        runtime_hashes = manifest.get('runtime_source_sha256')
        if not isinstance(runtime_hashes, dict) or not runtime_hashes:
            raise RuntimeError('Runtime source hash map missing')
        for name, digest in runtime_hashes.items():
            if sha(safe_path(ROOT, name)) != digest:
                raise RuntimeError(f'Current runtime source SHA mismatch: {name}')
        ggml = subprocess.check_output(['git', 'rev-parse', 'HEAD:ggml'], cwd=ROOT, text=True).strip()
        if ggml != manifest.get('ggml_revision'):
            raise RuntimeError('Current ggml pin differs from pinned producer')
        cases = [case for case in manifest['cases'] if case.get('name') == 'ko369']
        if len(cases) != 1 or cases[0].get('language') != 'ko':
            raise RuntimeError('Expected exactly one pinned Korean fixture')
        case = cases[0]
        required = ('mel', 'logits', 'audio')
        if any(case.get(name) not in verified for name in required):
            raise RuntimeError('Korean input is absent from verified file hashes')
        reference_name = 'cases/ko369/reference.json'
        if reference_name not in verified:
            raise RuntimeError('Korean reference JSON missing from verified files')
        mel = safe_path(prepared, case['mel'])
        prefill = ','.join(map(str, case['prefill_tokens']))
        receipt.update(prepared_manifest_sha256=MANIFEST_SHA, converted_model_sha256=MODEL_SHA,
                       producer_reference_attention='eager', runtime_source_sha256=runtime_hashes,
                       ggml_revision=ggml, runtime_identity_verified=True,
                       input_sha256={'model': MODEL_SHA, 'mel': verified[case['mel']],
                                     'reference_logits': verified[case['logits']],
                                     'reference_json': verified[reference_name],
                                     'prefill_argument': hashlib.sha256(prefill.encode()).hexdigest()},
                       case={'name': 'ko369', 'language': 'ko', 'n_mels': case['n_mels'],
                             'n_frames': case['n_frames'], 'prefill_tokens': case['prefill_tokens']})
        shutil.copy2(manifest_path, out / 'prepared-manifest.json')
        shutil.copy2(complete_path, out / 'prepared-COMPLETE.json')
        shutil.copy2(prepared / case['logits'], out / 'reference-logits.f32')
        shutil.copy2(prepared / reference_name, out / 'reference.json')
        build = scratch / 'build'
        run(['cmake', '-S', ROOT, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
             '-DBUILD_SHARED_LIBS=ON', '-DGGML_NATIVE=OFF', '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF',
             '-DGGML_VULKAN=OFF', '-DGGML_BLAS=OFF', '-DCRISPASR_BUILD_SERVER=OFF',
             '-DCRISPASR_BUILD_TESTS=OFF'], 'configure-native')
        run(['cmake', '--build', build, '--target', 'crispasr-lib', '-j2'], 'build-native', 5400)
        libraries = list(build.rglob('libcrispasr.so'))
        if len(libraries) != 1:
            raise RuntimeError('Expected exactly one CPU shared library')
        library = libraries[0].resolve()
        probe = scratch / 'thewhisper-logit-probe'
        run(['c++', '-std=c++17', '-O2', '-I' + str(ROOT / 'include'), '-I' + str(ROOT / 'ggml/include'),
             ROOT / 'tests/fixtures/thewhisper-logit-probe.cpp', library,
             '-Wl,-rpath,' + str(library.parent), '-o', probe], 'compile-logit-probe')
        binaries = {'library': sha(library), 'probe': sha(probe)}
        receipt['binary_sha256'] = binaries
        receipt['dependency_sha256'] = {str(path.relative_to(build)): sha(path)
                                        for path in build.rglob('*.so*') if path.is_file()}
        for name, expected_flash, extra in [('default', True, []), ('no-flash', False, ['no-flash-attn'])]:
            arm_out = out / name
            arm_out.mkdir()
            raw = arm_out / 'logits.f32'
            arm = {'name': name, 'requested_flash_attn': expected_flash, 'completed': False}
            receipt['arms'].append(arm)
            if sha(library) != binaries['library'] or sha(probe) != binaries['probe']:
                raise RuntimeError('Library/probe changed between matched arms')
            run([probe, model, mel, case['n_mels'], case['n_frames'], prefill, raw, '2', *extra], name, 1200)
            objects = []
            raw_log = (out / f'{name}.log').read_text(errors='replace')
            if f'flash attn = {int(expected_flash)}' not in raw_log:
                raise RuntimeError(f'{name} runtime initialization did not confirm the requested attention flag')
            for line in raw_log.splitlines():
                if line.startswith('{'):
                    try:
                        objects.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            expected = {'n_vocab': case['logits_shape'][0], 'n_tokens': len(case['prefill_tokens']),
                        'n_mels': case['n_mels'], 'n_frames': case['n_frames'],
                        'mel_bytes': mel.stat().st_size, 'logits_bytes': case['logits_shape'][0] * 4,
                        'threads': 2, 'flash_attn': expected_flash}
            if len(objects) != 1 or any(objects[0].get(key) != value for key, value in expected.items()):
                raise RuntimeError(f'{name} probe metadata/requested flag mismatch')
            if objects[0].get('flash_attn') is not expected_flash or raw.stat().st_size != expected['logits_bytes']:
                raise RuntimeError(f'{name} raw output/actual attention flag mismatch')
            arm.update(completed=True, probe_metadata=objects[0], raw_sha256=sha(raw),
                       raw_bytes=raw.stat().st_size, binary_sha256=dict(binaries))
            save()
        reference_bytes = (out / 'reference-logits.f32').read_bytes()
        if len(reference_bytes) != 51866 * 4:
            raise RuntimeError('Pinned reference vector must contain51866 F32 values')
        reference = struct.unpack('<51866f', reference_bytes)
        vectors = []
        for arm in receipt['arms']:
            raw_bytes = (out / arm['name'] / 'logits.f32').read_bytes()
            if len(raw_bytes) != len(reference_bytes):
                raise RuntimeError('Matched arm logit shape differs from reference')
            vectors.append(struct.unpack('<51866f', raw_bytes))
        comparison = score_pair(reference, *vectors)
        receipt['arms'][0]['fixed_gate_result'] = comparison['default_gate']
        receipt['arms'][1]['fixed_gate_result'] = comparison['no_flash_gate']
        receipt['comparison'] = comparison
        receipt['default_sha_matches_retained_failure'] = receipt['arms'][0]['raw_sha256'] == PRIOR_KOREAN_DEFAULT_SHA
        receipt['production_defaults_changed'] = False
        receipt['diagnostic_measurements_completed'] = True
        save()
    except Exception as error:
        receipt['error_type'] = type(error).__name__
        receipt['error'] = str(error)
        raise
    finally:
        # Always preserve raw files/logs and an explicitly non-accepting receipt.
        for arm in receipt['arms']:
            raw = out / arm['name'] / 'logits.f32'
            if raw.is_file():
                arm.update(raw_sha256=sha(raw), raw_bytes=raw.stat().st_size)
        receipt['model_accepted'] = False
        save()
        (out / 'summary.md').write_text(
            'TheWhisper ko369 CPU attention diagnostic\n\n'
            f"Measurements completed: {receipt['diagnostic_measurements_completed']}\n\n"
            'Model accepted: false. Diagnostic only; no CLI/session, GPU, performance, '
            'default change or checkpoint qualification. Inspect both retained arms and raw receipt.\n')


if __name__ == '__main__':
    main()
