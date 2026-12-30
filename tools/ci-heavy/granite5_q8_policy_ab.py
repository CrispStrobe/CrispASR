#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Manual pinned Q4_K Granite5 CPU hint A/B. No change to production regression."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from granite5_execution import validate_case, run, resources
from granite5_regression import (check_content, check_pins, check_published_profiles,
                                  require_vnni, isa_difference)
from granite5_native_acceptance import sha
from granite5_result_audit import metrics, token_comparison

ROOT = Path(__file__).resolve().parents[2]
HINT = 'CRISPASR_GRANITE_LLM_Q8_SGEMM_FALLBACK'
MARKER = 'granite_speech: opt-in AVX512 Q8 SGEMM fallback'
ARMS = (('avx2-off', '0', '0'), ('vnni-off', '2', '0'),
        ('vnni-on', '2', '1'), ('avx2-on', '0', '1'))
STAGES = ('mel_spectrogram', 'encoder_out', 'projector_out', 'llm_inputs_embeds',
          'llm_prefill_logits', 'pipeline_prefill_logits')


def verified_dispatch(cpu_library, env, expected):
    # The actual exported detector inside the built CPU library, in a fresh
    # process (the detector caches its value on first invocation).
    code = ('import ctypes,sys; f=ctypes.CDLL(sys.argv[1]).llamafile_sgemm_uses_avx512vnni; '
            'f.argtypes=[]; f.restype=ctypes.c_bool; print(int(f()))')
    active = subprocess.check_output([sys.executable, '-c', code, str(cpu_library)],
                                     env=env, text=True).strip()
    if active != ('1' if expected == '2' else '0'):
        raise ValueError(f'actual llamafile dispatch {active} != expected ISA {expected}')
    return bool(int(active))


def stage_audit(directory, ref):
    """Read the real stage probe outputs even when the first strict gate fails."""
    arrays = {t.name: t.data.reshape(-1).copy() for t in ref.tensors}
    result = dict(stages={}, hashes={})
    for name in STAGES:
        key = 'llm_prefill_logits' if name == 'pipeline_prefill_logits' else name
        path = directory / (name + '.bin')
        result['stages'][name] = metrics(arrays[key], np.fromfile(path, dtype='<f4'))
        result['hashes'][name] = sha(path)
    prompt = arrays['prompt_ids']
    if not np.array_equal(arrays['llm_argmax'][:len(prompt)], prompt):
        raise ValueError('original generation/prompt mismatch')
    ids = arrays['llm_argmax'][len(prompt):]
    if not len(ids):
        raise ValueError('empty original generation')
    result['prompt_ids_exact'] = bool(np.array_equal(prompt, np.fromfile(directory / 'prompt_ids.bin', '<i4')))
    for name in ('generated_ids', 'dynamic_generated_ids'):
        path = directory / (name + '.bin')
        result[name] = token_comparison(ids, np.fromfile(path, '<i4'))
        result['hashes'][name] = sha(path)
    expected = ref.fields['crispasr.ref.generated_text'].contents()
    result['text_exact'] = (directory / 'generated_text.txt').read_text().strip() == expected.strip()
    result['stage_and_token_gate'] = (all(x['pass'] for x in result['stages'].values()) and
        result['prompt_ids_exact'] and result['generated_ids']['exact'] and
        result['dynamic_generated_ids']['exact'] and result['text_exact'])
    return result


def check_layout(layout, level, count, log):
    protected = "preserving plain CPU_REPACK layout on VNNI (numeric qualification)" in log
    if layout == "vnni-protected-cpu-repack":
        expect_protected = level == "vnni"
        if protected != expect_protected or count != (0 if expect_protected else 200):
            raise ValueError("protected CPU_REPACK layout/marker mismatch")
    elif layout == "cpu-repack" and (count != 200 or protected):
        raise ValueError("forced CPU_REPACK did not pack all 200 Q4_K decoder matrices")
    elif layout == "plain" and count != 0:
        raise ValueError("plain layout unexpectedly repacked decoder matrices")
    return protected


def main():
    from gguf import GGUFReader
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('build-root', 'model', 'reference', 'card', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--layout', choices=('default', 'cpu-repack', 'plain', 'vnni-protected-cpu-repack'), default='default',
                   help='Explicit diagnostic layout; default preserves product selection')
    p.add_argument('--arms', nargs='+', choices=[arm[0] for arm in ARMS], default=[arm[0] for arm in ARMS])
    p.add_argument('--require', choices=('diagnostic', 'default-pair', 'policy', 'protected-pair'), default='diagnostic',
                   help='Require an explicit gate or retain diagnostic failures without qualification.')
    p.add_argument('--stages-only', action='store_true',
                   help='Real loader/stages/greedy IDs only; not public API acceptance')
    a = p.parse_args()
    pins_path = ROOT / 'tests/regression/granite5.json'
    pins = json.loads(pins_path.read_text())
    check_pins(pins)
    card = json.loads(a.card.read_text())
    if card['sha'] != pins['revision'] or card['id'] != pins['repo']:
        raise ValueError('wrong published model card revision')
    check_published_profiles(card['cardData'], ['q4_k'])
    check_content(a.model, pins['models']['q4_k'])
    check_content(a.reference, pins['reference'])
    source = subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    ggml = subprocess.check_output(['git', '-C', ROOT / 'ggml', 'rev-parse', 'HEAD'], text=True).strip()
    libraries = {p.resolve() for p in a.build_root.rglob('libggml-cpu.so*') if p.is_file()}
    if len(libraries) != 1:
        raise ValueError('require exactly one shared ggml CPU library')
    cpu_library = libraries.pop()
    symbols = subprocess.check_output(['nm', '--defined-only', cpu_library], text=True)
    cpuinfo = Path('/proc/cpuinfo').read_text()
    require_vnni(cpuinfo, symbols)
    if 'llamafile_sgemm_avx512vnni' not in symbols:
        raise ValueError('llamafile VNNI kernel not linked')
    if any(k.startswith(('CRISPASR_', 'GRANITE_', 'GGML_')) for k in os.environ):
        raise ValueError('inherited runtime overrides invalidate policy A/B')
    env = dict(os.environ, LD_LIBRARY_PATH=':'.join(sorted({str(p.parent.resolve())
        for p in a.build_root.rglob('*.so*') if p.is_file()})),
        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4')
    if len(set(a.arms)) != len(a.arms):
        raise ValueError('duplicate arms')
    if a.require == 'default-pair' and (a.layout != 'default' or
            not {'avx2-off', 'vnni-off'} <= set(a.arms)):
        p.error('default-pair requires unforced layout and both default off arms')
    if a.require == 'policy' and set(a.arms) != {x[0] for x in ARMS}:
        p.error('policy gate requires all four arms')
    if a.require == 'protected-pair' and (a.layout != 'vnni-protected-cpu-repack' or
            set(a.arms) != {'avx2-off', 'vnni-off'}):
        p.error('protected-pair requires protected CPU_REPACK and exactly both off arms')
    if a.layout in ('cpu-repack', 'vnni-protected-cpu-repack'):
        env['CRISPASR_GGUF_EXTRA_BUFT'] = 'CPU_REPACK'
    elif a.layout == 'plain':
        env['CRISPASR_GGUF_REPACK'] = '0'
    a.out.mkdir(parents=True, exist_ok=False)
    bundle = a.out / 'runtime'
    bundle.mkdir()
    names = ['granite5-stage-probe'] if a.stages_only else ['granite5-stage-probe', 'crispasr']
    binaries = {}
    for name in names:
        target = (a.build_root / 'bin' / name).resolve(strict=True)
        (bundle / name).symlink_to(target)
        binaries[name] = sha(target)
    if not a.stages_only:
        libs = {p.resolve() for p in a.build_root.rglob('libcrispasr.so') if p.is_file()}
        if len(libs) != 1:
            raise ValueError('require exactly one built public C ABI library')
        library = libs.pop()
        (bundle / 'libcrispasr.so').symlink_to(library)
        binaries['libcrispasr.so'] = sha(library)
    data = dict(complete=False, qualification=False, stages_only=a.stages_only,
                production_release=False, layout=a.layout, requested_arms=a.arms, required_gate=a.require,
                source=source, ggml=ggml, driver_sha256=sha(Path(__file__)),
                pins_sha256=sha(pins_path), card_sha256=sha(a.card), model_sha256=pins['models']['q4_k']['sha256'],
                reference_sha256=pins['reference']['sha256'], cpu_library_sha256=sha(cpu_library),
                cpu_models=sorted({x.split(':', 1)[1].strip() for x in cpuinfo.splitlines()
                                   if x.startswith('model name')}),
                binaries=binaries, arms={}, comparisons={})
    path = a.out / 'receipt.json'
    def save():
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    save()
    ref = GGUFReader(a.reference)
    for name, level, hint in ARMS:
        if name not in a.arms:
            continue
        directory = a.out / name
        row = dict(level=level, hint=hint, accepted=False)
        data['arms'][name] = row
        arm = dict(env, GGML_REPACK_X86_LEVEL=level, **{HINT: hint})
        row['actual_vnni'] = verified_dispatch(cpu_library, arm, level)
        try:
            # A previous model process may leave reclaimable pages. Wait for the
            # original gate's resource threshold; never lower it.
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                r = resources('cpu')
                if r['memory_available_kib'] >= 5 * 1024 * 1024 and r['load_average'][0] <= 2 * r['cpus']:
                    break
                print(f'{name}: waiting for original execution headroom', flush=True)
                time.sleep(10)
            start = time.monotonic()
            if a.stages_only:
                row['execution'] = run([bundle / 'granite5-stage-probe', a.model, a.reference,
                    directory, pins['instruction'], 'cpu'], 'stages', directory, arm, 'cpu')
            else:
                row['acceptance'] = validate_case(a.model, a.reference, pins['instruction'],
                    bundle, ROOT / 'python', ROOT / 'samples/jfk.wav', directory, 'cpu', arm, 'q4_k')
                row['accepted'] = bool(row['acceptance']['complete'] and row['acceptance']['accepted'])
            row['seconds'] = time.monotonic() - start
        except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
            row['error'] = str(exc)
            # Original failure is preserved, including partial metrics.
            if (directory / 'acceptance.json').is_file():
                row['acceptance'] = json.loads((directory / 'acceptance.json').read_text())
        try:
            row['audit'] = stage_audit(directory, ref)
            log = (directory / 'stages.log').read_text(errors='replace')
            row['marker_matches'] = (MARKER in log) == (hint == '1')
            row['llm_repacked_count'] = sum('repack: repack tensor blk.' in line for line in log.splitlines())
            row['protected_layout_marker'] = check_layout(a.layout, 'vnni' if name.startswith('vnni-') else 'avx2',
                                                          row['llm_repacked_count'], log)
            if not row['marker_matches']:
                raise ValueError('model-load policy marker mismatch')
            if not row['audit']['stage_and_token_gate']:
                row['accepted'] = False
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            row['audit_error'] = str(exc)
            row['accepted'] = False
        save()
    for x, y in (('avx2-off', 'vnni-off'), ('avx2-off', 'vnni-on'),
                 ('avx2-off', 'avx2-on'), ('vnni-off', 'vnni-on')):
        if x in data['arms'] and y in data['arms']:
            data['comparisons'][x + '--' + y] = isa_difference(a.out / x, a.out / y)
    controls = data['arms']
    data['complete'] = all('audit' in x and x.get('marker_matches') and 'audit_error' not in x for x in controls.values())
    data['stage_policy_pass'] = data['complete'] and set(controls) == {x[0] for x in ARMS} and all(
        controls[name]['audit']['stage_and_token_gate'] for name in ('avx2-off', 'avx2-on', 'vnni-on'))
    # A successful experimental policy is deliberately not main/default
    # qualification. The off VNNI arm may fail; its failure is never waived.
    data['policy_public_api_pass'] = (not a.stages_only and data['stage_policy_pass'] and
        all(controls[name]['accepted'] for name in ('avx2-off', 'avx2-on', 'vnni-on')))
    default_names = ('avx2-off', 'vnni-off')
    data['default_stage_pair_pass'] = (a.layout == 'default' and data['complete'] and
        all(name in controls and controls[name]['audit']['stage_and_token_gate'] for name in default_names))
    data['default_public_api_pair_pass'] = (not a.stages_only and data['default_stage_pair_pass'] and
        all(controls[name]['accepted'] for name in default_names))
    data['protected_stage_pair_pass'] = (a.layout == 'vnni-protected-cpu-repack' and data['complete'] and
        set(controls) == set(default_names) and
        all(controls[name]['audit']['stage_and_token_gate'] for name in default_names))
    data['protected_public_api_pair_pass'] = (not a.stages_only and data['protected_stage_pair_pass'] and
        all(controls[name]['accepted'] for name in default_names))
    save()
    passed = {'diagnostic': data['complete'],
              'default-pair': data['default_stage_pair_pass'] if a.stages_only else data['default_public_api_pair_pass'],
              'policy': data['stage_policy_pass'] if a.stages_only else data['policy_public_api_pass'],
              'protected-pair': data['protected_stage_pair_pass'] if a.stages_only else data['protected_public_api_pair_pass']}
    if not passed[a.require]:
        raise SystemExit('requested scope not passed; inspect retained receipt')


if __name__ == '__main__':
    main()
