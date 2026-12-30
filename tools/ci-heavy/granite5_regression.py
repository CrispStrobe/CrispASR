#!/usr/bin/env python3
"""Replay the accepted Granite5 stage, magnitude, token and public API gates.

Consumes published immutable GGUFs and the retained original reference. This
does not rebake a reference, convert weights or claim new GPU qualification.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from granite5_execution import validate_case, run
from granite5_native_acceptance import sha
from granite5_result_audit import metrics

ROOT = Path(__file__).resolve().parents[2]
INSTRUCTION = 'transcribe the speech with proper punctuation and capitalization.'


def check_pins(pins):
    if not (pins['repo'] == 'cstr/granite-speech-5.0-2b-GGUF' and
            re.fullmatch('[0-9a-f]{40}', pins['revision']) and
            pins['instruction'] == INSTRUCTION and tuple(pins['profiles']) in
            (('f16',), ('f16', 'q8_0'), ('f16', 'q4_k')) and
            set(pins['models']) == set(pins['profiles'])):
        raise ValueError('Explicit immutable qualified profiles and the original instruction are required')
    for quant, record in pins['models'].items():
        if not (record['filename'] == f'granite-speech-5.0-2b-{quant}.gguf' and
                re.fullmatch('[0-9a-f]{64}', record['sha256']) and record['bytes'] > 0):
            raise ValueError('Invalid qualified model content pin')
    reference = pins['reference']
    if not (reference['repo'] == 'cstr/crispasr-regression-fixtures' and
            reference['repo_type'] == 'dataset' and
            reference['revision'] == '0426caae5f4f536d87058f5cb36d77525dd5bcde' and
            reference['path'] == 'granite-speech-5.0-2b/a02a0dd9299e0b759704f520fe3959f50a764f71/jfk-ref.gguf' and
            reference['sha256'] == 'ec91b6de806a1919d41edeb604e0aba8b636f3eadc7a4be487c8bd2ff57d5d84' and
            reference['bytes'] == 19195808):
        raise ValueError('The independent original F32 reference must remain unchanged')


def check_content(path, record):
    if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
        raise ValueError('Pinned regression input content differs')


def check_published_profiles(card, profiles):
    if not (card['license'] == 'apache-2.0' and card['crispasr_native_acceptance'] is True):
        raise ValueError('Published model license/qualification card differs')
    # The first F16 release predates per-profile card metadata. Its global
    # acceptance flag cannot qualify a newly uploaded but still unlisted Q4.
    if 'q4_k' in profiles and not set(profiles) <= set(card.get('crispasr_validated_profiles', [])):
        raise ValueError('The published card must explicitly qualify every requested Q4 release profile')


# The level override is a ceiling, not a way to force an unsupported ISA.
# Linux exposes AVX512 features only when the OS can save the register state.
VNNI_FLAGS = {'avx2', 'avx512f', 'avx512dq', 'avx512cd', 'avx512bw', 'avx512vl', 'avx512_vnni'}
VNNI_SYMBOLS = ('ggml_gemm_q4_K_8x8_q8_K_avx512vnni',
                'ggml_compute_forward_mul_mat_tiled_avx512vnni')


def require_vnni(cpuinfo, symbols):
    flags = [set(line.split(':', 1)[1].split()) for line in cpuinfo.splitlines()
             if line.split(':', 1)[0].strip() == 'flags' and ':' in line]
    if not flags or any(not VNNI_FLAGS <= row for row in flags):
        raise ValueError('This worker cannot qualify AVX512-VNNI on every visible CPU')
    if any(symbol not in symbols for symbol in VNNI_SYMBOLS):
        raise ValueError('The built ggml CPU library lacks the required AVX512-VNNI variants')


def isa_difference(avx2, vnni):
    """Diagnostic comparison, never a replacement for the independent fixed gates."""
    import numpy as np
    results = {}
    for key in ('mel_spectrogram', 'encoder_out', 'projector_out', 'llm_inputs_embeds',
                'llm_prefill_logits', 'pipeline_prefill_logits'):
        a, b = [folder / (key + '.bin') for folder in (avx2, vnni)]
        if a.is_file() and b.is_file():
            x, y = [np.fromfile(path, dtype='<f4') for path in (a, b)]
            if x.shape != y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
                results[key] = dict(valid=False)
                continue
            try:
                row = metrics(x, y)
            except ValueError:
                results[key] = dict(valid=False)
                continue
            # This is between native ISAs, not an acceptance decision.
            row.pop('pass', None)
            results[key] = dict(valid=True, equal_values=int(np.count_nonzero(x == y)),
                                total_values=int(x.size), **row)
        else:
            results[key] = dict(valid=False)
    return results



def diagnose_loader_q8(model, reference, instruction, bundle, out, environment):
    """Isolate runtime LLM Q8 copies; never grant acceptance from this replay."""
    from gguf import GGUFReader
    import numpy as np
    reference_logits = next(t.data.reshape(-1).copy() for t in GGUFReader(reference).tensors
                            if t.name == 'llm_prefill_logits')
    result = dict(qualification=False, overrides={'CRISPASR_GRANITE_LLM_Q8': '0'}, arms={})
    for isa, level in (('avx2', '0'), ('avx512-vnni', '2')):
        directory = out / isa
        try:
            run([bundle / 'granite5-stage-probe', model, reference, directory, instruction, 'cpu'],
                'stages', directory, dict(environment, GGML_REPACK_X86_LEVEL=level,
                                          **result['overrides']), 'cpu')
            logits = np.fromfile(directory / 'llm_prefill_logits.bin', dtype='<f4')
            row = metrics(reference_logits, logits)
            gate = row.pop('pass')
            result['arms'][isa] = dict(teacher_logits_within_original_gate=gate, **row)
        except (ValueError, RuntimeError, TimeoutError, OSError) as error:
            result['arms'][isa] = dict(error=str(error))
    return result


def main():
    from huggingface_hub import HfApi, hf_hub_download
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pins', 'build-root', 'scratch', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--isa-pair', action='store_true', help='Same-worker AVX2 and AVX512-VNNI, both original gates')
    args = parser.parse_args()
    pins = json.loads(args.pins.read_text())
    check_pins(pins)
    args.out.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    receipt = dict(complete=False, cpu_acceptance=False, cuda_acceptance=False,
                   production_release=False, pins_sha256=sha(args.pins), profiles={}, isa_pair=args.isa_pair)
    def save():
        (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    save()
    card = HfApi().model_info(pins['repo'], revision=pins['revision']).card_data
    check_published_profiles(card, pins['profiles'])
    bundle = args.scratch / 'runtime'
    bundle.mkdir()
    for name in ('crispasr', 'granite5-stage-probe'):
        target = (args.build_root / 'bin' / name).resolve(strict=True)
        (bundle / name).symlink_to(target)
    libraries = {p.resolve() for p in args.build_root.rglob('libcrispasr.so') if p.is_file()}
    if len(libraries) != 1:
        raise ValueError('Exactly one built C ABI library is required')
    (bundle / 'libcrispasr.so').symlink_to(libraries.pop())
    library_dirs = sorted({str(p.parent.resolve()) for p in args.build_root.rglob('*.so*') if p.is_file()})
    # Default to the validated AVX2 ceiling. A Q4_K prompt-logit norm difference
    # was previously correlated with AVX512-VNNI; its cause is not yet isolated.
    environment = dict(os.environ, LD_LIBRARY_PATH=':'.join(library_dirs),
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', GGML_REPACK_X86_LEVEL='0')
    if any(k.startswith(('CRISPASR_GRANITE_', 'GRANITE_')) or k == 'CRISPASR_N_GPU_LAYERS'
           for k in environment):
        raise ValueError('Inherited Granite overrides invalidate production regression')
    if args.isa_pair:
        # Fail before any model download if the worker/build cannot actually
        # exercise VNNI. Keep the normal nightly acceptance path unchanged.
        cpuinfo = Path('/proc/cpuinfo').read_text()
        cpu_libraries = sorted({p.resolve() for p in args.build_root.rglob('libggml-cpu.so*') if p.is_file()})
        if len(cpu_libraries) != 1:
            raise ValueError('Expected exactly one shared ggml CPU library')
        symbols = subprocess.check_output(['nm', '--defined-only', str(cpu_libraries[0])], text=True)
        require_vnni(cpuinfo, symbols)
        receipt['isa_evidence'] = dict(cpu_models=sorted({line.split(':', 1)[1].strip()
            for line in cpuinfo.splitlines() if line.startswith('model name')}),
            cpu_library_sha256=sha(cpu_libraries[0]), variants=list(VNNI_SYMBOLS))
        receipt['isa_profiles'] = {}
        save()
    ref = pins['reference']
    reference = Path(hf_hub_download(ref['repo'], ref['path'], repo_type=ref['repo_type'],
                                   revision=ref['revision'], local_dir=args.scratch / 'reference'))
    check_content(reference, ref)
    for quant in pins['profiles']:
        record = pins['models'][quant]
        model = Path(hf_hub_download(pins['repo'], record['filename'], revision=pins['revision'],
                                    local_dir=args.scratch / 'models'))
        check_content(model, record)
        # Both invocations run in fresh processes with identical pinned model
        # and reference bytes. Failure in one arm does not turn the other into
        # a pass or prevent retaining the cross-ISA stage diagnostic.
        if not args.isa_pair:
            result = validate_case(model, reference, pins['instruction'], bundle, ROOT / 'python',
                                   ROOT / 'samples/jfk.wav', args.out / quant, 'cpu', environment, quant)
            if not (result['complete'] and result['accepted'] and result['device'] == 'cpu'):
                raise ValueError('Incomplete native regression result')
            receipt['profiles'][quant] = result
            save()
        else:
            comparison = receipt['isa_profiles'][quant] = {}
            for isa, level in (('avx2', '0'), ('avx512-vnni', '2')):
                directory = args.out / quant / isa
                try:
                    result = validate_case(model, reference, pins['instruction'], bundle, ROOT / 'python',
                                           ROOT / 'samples/jfk.wav', directory, 'cpu',
                                           dict(environment, GGML_REPACK_X86_LEVEL=level), quant)
                    if not (result['complete'] and result['accepted'] and result['device'] == 'cpu'):
                        raise ValueError('Incomplete native regression result')
                    comparison[isa] = result
                except (ValueError, RuntimeError, TimeoutError) as error:
                    comparison[isa] = dict(complete=False, accepted=False, error=str(error))
                save()
            comparison['stage_difference'] = isa_difference(args.out / quant / 'avx2',
                                                              args.out / quant / 'avx512-vnni')
            receipt['profiles'][quant] = comparison['avx2']
            save()
            # The shipped Q4 recipe deliberately protects some LLM tensors in
            # F16, but CPU loading can convert them to Q8. If the VNNI arm
            # reproduces a teacher-logit failure, isolate that variable using
            # the same model/reference and both ISAs, in this job only.
            if quant == 'q4_k' and not comparison['avx512-vnni']['accepted']:
                original = args.out / quant / 'avx512-vnni' / 'acceptance.json'
                if original.is_file():
                    stage = json.loads(original.read_text())['stages'].get('llm_prefill_logits', {})
                    if stage.get('pass') is False:
                        comparison['loader_q8_off_diagnostic'] = diagnose_loader_q8(
                            model, reference, pins['instruction'], bundle,
                            args.out / quant / 'loader-q8-off', environment)
                        save()
        model.unlink()
    if args.isa_pair and not all(row[isa]['accepted'] for row in receipt['isa_profiles'].values()
                                 for isa in ('avx2', 'avx512-vnni')):
        raise ValueError('At least one exact-input ISA/profile failed the original gates')
    receipt.update(complete=True, cpu_acceptance=True)
    save()
    print('Granite5 CPU regression: all published profiles pass all accepted gates', flush=True)


if __name__ == '__main__':
    main()
