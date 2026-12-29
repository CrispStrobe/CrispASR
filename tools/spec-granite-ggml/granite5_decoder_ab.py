#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stream actual pinned Granite 2B decoder blocks; compare two native ISAs.

A fixed reference prompt bypasses the encoder/projector and LM head. The
receipt is a decoder isolation diagnostic, not end-to-end qualification.
Each range is bound to the pinned revision and transport identities; the
entire model SHA cannot be independently checked from partial downloads.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from granite5_first_layer_ab import (
    EMBED_SHA, FILE_SHA, HEADER_SHA, REF_SHA, REVISION, ROOT, SIZE, URL, XET,
    difference, gguf_metadata, sha, verify_local_model, copy_local_range,
)

SHAPES = {
    'attn_norm': ((2048,), 'F32'),
    'attn_q': ((2048, 2048), 'Q4_K'),
    'attn_k': ((2048, 512), 'Q4_K'),
    'attn_v': ((2048, 512), 'F16'),
    'attn_output': ((2048, 2048), 'Q4_K'),
    'ffn_norm': ((2048,), 'F32'),
    'ffn_gate': ((2048, 4096), 'Q4_K'),
    'ffn_up': ((2048, 4096), 'Q4_K'),
    'ffn_down': ((4096, 2048), 'F16'),
}
STAGES = ('norm', 'attn', 'after_attn', 'ffn_norm', 'ffn', 'block')
COUNT = 2048 * 129
MODES = ('f16', 'q8')
SPLIT_MODES = ('v-q8', 'down-q8')


def acquire(entries, layer, d, local_model=None):
    tensors = {}
    for name, (shape, typ) in SHAPES.items():
        t = entries[f'blk.{layer}.{name}.weight']
        if t[:2] != (shape, typ):
            raise ValueError(f'wrong metadata {layer} {name}')
        tensors[name] = t
    start = min(t[2] for t in tensors.values())
    end = max(t[2] + t[3] for t in tensors.values()) - 1
    headers, payload = d / 'headers', d / 'payload'
    if local_model is not None:
        copy_local_range(local_model, start, end, payload)
    else:
        subprocess.run(['curl', '-fsSL', '--retry', '2', '--range', f'{start}-{end}',
                        '--max-filesize', str(end-start+1), '--max-time', '180',
                        '-D', str(headers), '-o', str(payload), URL], check=True)
        h = headers.read_text().lower()
        if (f'content-range: bytes {start}-{end}/{SIZE}' not in h or
                f'x-linked-etag: "{FILE_SHA}"' not in h or f'etag: "{XET}"' not in h or
                payload.stat().st_size != end-start+1):
            raise ValueError('unverified range')
    receipt = {'start': start, 'end': end, 'sha256': sha(payload), 'tensors': {}}
    with payload.open('rb') as f:
        for name, (_, _, offset, size) in tensors.items():
            f.seek(offset-start)
            data = f.read(size)
            if len(data) != size:
                raise ValueError('truncated tensor')
            (d / (name + '.bin')).write_bytes(data)
            receipt['tensors'][name] = hashlib.sha256(data).hexdigest()
    payload.unlink()
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('probe', 'header', 'reference', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--local-model', type=Path, help='Reuse full SHA-verified checkpoint instead of range downloads.')
    p.add_argument('--layers', type=int, default=40, choices=range(1, 41))
    replay = p.add_mutually_exclusive_group()
    replay.add_argument('--split-precision', type=Path, metavar='BASELINE_RECEIPT',
                   help='Replay the two crossed V/down arms; require the previous control receipt.')
    replay.add_argument('--replay-baseline', type=Path, metavar='BASELINE_RECEIPT',
                        help='Repeat the ordinary precision arms with identical verified ranges.')
    p.add_argument('--ggml-source', type=Path, default=ROOT / 'ggml',
                   help='Actual ggml source tree linked into the probe.')
    p.add_argument('--allow-ggml-change', action='store_true',
                   help='Explicitly compare same pinned weights with a different committed ggml revision.')
    p.add_argument('--policy-hint', action='store_true', help='Require the opt-in Q8 graph hint in the new probe.')
    p.add_argument('--expect-llamafile', choices=('on', 'off'),
                   help='Require the specified linked llamafile VNNI kernel configuration.')
    p.add_argument('--retain-final-state', type=Path,
                   help='Optional new LOCAL directory for four final activation arrays (never publish).')
    a = p.parse_args()
    if a.local_model:
        verify_local_model(a.local_model)
    header, _ = gguf_metadata(a.header, HEADER_SHA)
    if header['expected_size'] != SIZE:
        raise ValueError('wrong model size')
    entries = {name: (tuple(shape), typ, header['data_start'] + off, size)
               for name, shape, typ, off, size in header['tensors']}
    ref, raw = gguf_metadata(a.reference, REF_SHA)
    _, shape, typ, off, size = next(t for t in ref['tensors'] if t[0] == 'llm_inputs_embeds')
    embeds = raw[ref['data_start'] + off:ref['data_start'] + off + size]
    if shape != [2048, 129] or typ != 'F32' or hashlib.sha256(embeds).hexdigest() != EMBED_SHA:
        raise ValueError('incorrect reference embeddings')
    symbols = subprocess.check_output(['nm', '--defined-only', a.probe], text=True)
    if not all(name in symbols for name in ('ggml_gemm_q4_K_8x8_q8_K_avx512vnni',
                                            'ggml_compute_forward_mul_mat_tiled_avx512vnni')):
        raise ValueError('missing ISA variants')
    linked_llamafile = 'llamafile_sgemm_avx512vnni' in symbols
    wrapped_q8 = '__wrap_llamafile_sgemm_avx512vnni' in symbols
    if a.expect_llamafile and linked_llamafile != (a.expect_llamafile == 'on'):
        raise ValueError('unexpected llamafile VNNI kernel configuration')
    if a.retain_final_state and a.retain_final_state.exists():
        p.error('retain-final-state directory must not exist')
    if a.allow_ggml_change and not a.replay_baseline:
        p.error('allow-ggml-change requires replay-baseline')
    if a.policy_hint and wrapped_q8:
        p.error('test the production hint without the linker interposer')
    if subprocess.check_output(['git', '-C', a.ggml_source, 'status', '--porcelain'], text=True).strip():
        raise ValueError('ggml source tree must be clean and committed')
    modes = SPLIT_MODES if a.split_precision else MODES
    baseline = None
    baseline_path = a.split_precision or a.replay_baseline
    if baseline_path:
        baseline = json.loads(baseline_path.read_text())
        if (not baseline['complete'] or baseline['model_revision'] != REVISION or
                baseline['model_sha256'] != FILE_SHA or baseline['header_sha256'] != HEADER_SHA or
                baseline['reference_sha256'] != REF_SHA or baseline['embeds_sha256'] != EMBED_SHA or
                [x['layer'] for x in baseline['layers']] != list(range(40)) or
                set(baseline['layers'][-1]['output_sha256']) != {f'{m}-{i}' for m in MODES for i in (0, 2)}):
            raise ValueError('not a complete pinned baseline decoder receipt')
    r = dict(complete=False, requested_layers=a.layers, model_revision=REVISION, model_sha256=FILE_SHA,
             header_sha256=HEADER_SHA, reference_sha256=REF_SHA, embeds_sha256=EMBED_SHA,
             probe_sha256=sha(a.probe), source_sha256=sha(Path(__file__).with_name('decoder_block_probe.cpp')),
             driver_sha256=sha(Path(__file__)), ggml=subprocess.check_output(
                 ['git', '-C', a.ggml_source, 'rev-parse', 'HEAD'], text=True).strip(),
             qualification='fixed prompt, packed Q4_K and plain F16 or runtime Q8_0; no output head or audio',
             modes=list(modes), linked_llamafile_vnni=linked_llamafile, layers=[])
    if a.local_model:
        r['local_complete_file_sha256_verified'] = True
    if a.policy_hint:
        r['policy_hint'] = True
        r['policy_source_sha256'] = sha(ROOT / 'src/core/granite_q8_policy.h')
    if wrapped_q8:
        r['fallback_source_sha256'] = sha(Path(__file__).with_name('sgemm_q8_fallback.cpp'))
        r['linked_q8_fallback_interposer'] = True
    if baseline:
        if baseline['ggml'] != r['ggml']:
            if not a.allow_ggml_change:
                raise ValueError('baseline ggml revision differs')
            r['baseline_ggml'] = baseline['ggml']
        r['baseline_receipt_sha256'] = sha(baseline_path)
        r['qualification'] = ('split V/down Q8 precision' if a.split_precision else 'repeat baseline precision arms')
        r['qualification'] += '; fixed prompt; same pinned ranges as baseline'
    with a.output.open('x') as out:
        json.dump(r, out)
    def checkpoint():
        tmp = a.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(r, indent=2, allow_nan=False) + '\n')
        tmp.replace(a.output)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        base = Path(tmp)
        states = {}
        for mode in modes:
            for level in (0, 2):
                path = base / f'{mode}-{level}.f32'
                path.write_bytes(embeds)
                states[mode, level] = path
        for layer in range(a.layers):
            with tempfile.TemporaryDirectory(dir=base) as work:
                d = Path(work)
                receipt = acquire(entries, layer, d, a.local_model)
                if baseline and receipt != baseline['layers'][layer]['range']:
                    raise ValueError(f'weight range differs from baseline at layer {layer}')
                arrays = {}
                interceptions = {}
                for mode in modes:
                    for level in (0, 2):
                        out = d / f'{mode}-{level}'
                        out.mkdir()
                        result = subprocess.run([a.probe.resolve(), str(level), mode, d, states[mode, level],
                                        out, 'first' if layer == 0 else 'next'],
                                       env=dict(os.environ, GGML_REPACK_X86_LEVEL=str(level),
                                                GGML_CPU_TILED_MM='1', GGML_CPU_TILED_MM_FORCE='0',
                                                CRISPASR_KV_READ_F32='0',
                                                CRISPASR_GRANITE_LLM_Q8_SGEMM_FALLBACK='1' if a.policy_hint else '0'),
                                       check=True, stderr=subprocess.PIPE if wrapped_q8 or a.policy_hint else None)
                        if wrapped_q8:
                            log = result.stderr.decode(errors='replace')
                            observed = 'GRANITE_DIAG_VNNI_Q8_SGEMM_FALLBACK' in log
                            # This wrapper must be exercised in each quantized VNNI
                            # arm, and must not intercept on the other ISA/F16.
                            expected = level == 2 and mode != 'f16'
                            if observed != expected:
                                raise ValueError(f'wrong Q8 fallback execution: {mode} level {level}')
                            interceptions[f'{mode}-{level}'] = observed
                        if a.policy_hint:
                            log = result.stderr.decode(errors='replace')
                            n_hint = {'f16': 0, 'q8': 2, 'v-q8': 1, 'down-q8': 1}[mode]
                            if f'GRANITE_DIAG_Q8_HINTS {n_hint}\n' not in log:
                                raise ValueError(f'wrong graph hint count: {mode} level {level}')
                            interceptions[f'{mode}-{level}'] = n_hint
                        values = {s: np.fromfile(out / (s + '.f32'), '<f4') for s in STAGES}
                        if any(len(x) != COUNT or not np.isfinite(x).all() for x in values.values()):
                            raise ValueError('invalid stage shape or values')
                        arrays[mode, level] = values
                        (out / 'block.f32').replace(states[mode, level])
                cross = {mode: {s: difference(arrays[mode, 0][s], arrays[mode, 2][s]) for s in STAGES}
                         for mode in modes}
                delta = {str(level): {s: difference(arrays[modes[0], level][s], arrays[modes[1], level][s])
                                      for s in STAGES} for level in (0, 2)}
                record = dict(layer=layer, range=receipt, cross_isa=cross,
                              output_sha256={f'{m}-{i}': sha(path) for (m, i), path in states.items()})
                record['split_precision_delta' if a.split_precision else 'runtime_q8_delta'] = delta
                if wrapped_q8:
                    record['fallback_observed'] = interceptions
                if a.policy_hint:
                    record['policy_hint_counts'] = interceptions
                r['layers'].append(record)
                checkpoint()
                print(f'layer {layer}: ISA differing values {sum(v["unequal"] for m in cross.values() for v in m.values())}, '
                      f'{modes[0]} vs {modes[1]} block delta {delta["0"]["block"]["relative_l2"]:.6g}', flush=True)
        if a.retain_final_state:
            a.retain_final_state.mkdir(mode=0o700)
            for path in states.values():
                shutil.copyfile(path, a.retain_final_state / path.name)
        r['complete'] = True
        checkpoint()


if __name__ == '__main__':
    main()
