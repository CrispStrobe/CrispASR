#!/usr/bin/env python3
"""Hosted-only CPU padding/view operator controls; no models or benchmarks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = 'd74094353cb83fe64d75fe5586f1097daee737cb'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        raise RuntimeError('Hosted-only: no compilation on the shared host')
    out = Path(os.environ['HEAVY_OUT'])
    build = Path(os.environ['HEAVY_SCRATCH']) / 'whisper-padding-unit'
    out.mkdir(parents=True, exist_ok=True)
    receipt = {'passed': False, 'model_execution': False, 'gpu_execution': False,
               'performance_test': False, 'candidate_source': CANDIDATE, 'phases': {}}

    def save():
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')

    def run(command, label, timeout=1800):
        command = list(map(str, command))
        receipt['phases'][label] = {'command': command, 'status': 'running'}
        save()
        with (out / (label + '.log')).open('w') as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout)
        receipt['phases'][label].update(status='completed', returncode=result.returncode,
                                       log_sha256=sha(out / (label + '.log')))
        save()
        if result.returncode:
            raise RuntimeError(f'{label} failed rc={result.returncode}; retained log')

    try:
        receipt['method_head'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        exists = subprocess.run(['git', 'cat-file', '-e', CANDIDATE + '^{commit}'],
                                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if exists.returncode:
            run(['git', 'fetch', '--no-tags', '--depth', '1', 'origin', CANDIDATE], 'fetch-base', 120)
        protected = ['src', 'include', 'ggml', 'CMakeLists.txt', 'cmake',
                     'tests/CMakeLists.txt', 'tests/test-flash-attn-kv-view.cpp',
                     'tests/test-whisper-attention-padding.cpp']
        run(['git', 'diff', '--quiet', CANDIDATE, 'HEAD', '--', *protected], 'candidate-diff', 60)
        run(['git', 'diff', '--quiet', 'HEAD', '--', *protected], 'worktree-diff', 60)
        receipt['source_sha256'] = {name: sha(ROOT / name) for name in
                                    ('src/crispasr.cpp', 'tests/CMakeLists.txt',
                                     'tests/test-whisper-attention-padding.cpp')}
        run(['cmake', '-S', ROOT, '-B', build, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
             '-DGGML_NATIVE=OFF', '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF',
             '-DGGML_BLAS=OFF', '-DCRISPASR_BUILD_TESTS=ON', '-DCRISPASR_BUILD_EXAMPLES=OFF',
             '-DCRISPASR_BUILD_SERVER=OFF'], 'configure')
        run(['cmake', '--build', build, '--target', 'test-flash-attn-kv-view', '-j2'], 'build')
        names = {'Whisper attention excludes physical cache padding',
                 'flash attention accepts an offset KV-cache layer view'}
        selection = '|'.join(sorted(names))
        run(['ctest', '--test-dir', build, '--show-only=json-v1', '-R', selection], 'inventory', 60)
        inventory = json.loads((out / 'inventory.log').read_text())
        if {test['name'] for test in inventory['tests']} != names or len(inventory['tests']) != 2:
            raise RuntimeError('Expected exactly both registered operator tests')
        receipt['registered_tests'] = sorted(names)
        run(['ctest', '--test-dir', build, '--output-on-failure', '--no-tests=error',
             '-R', selection],
            'operator-tests', 120)
        receipt['passed'] = True
    except Exception as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save()
        (out / 'summary.md').write_text(
            f"Whisper CPU padding/view operator controls: {'PASS' if receipt['passed'] else 'FAIL'}\n\n"
            'No model, GPU or performance execution. Inspect raw CTest output; '
            'operator controls do not call the static Whisper graph builders.\n')


if __name__ == '__main__':
    main()
