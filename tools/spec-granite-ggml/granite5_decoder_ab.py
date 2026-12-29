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
    difference, gguf_metadata, sha,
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


def acquire(entries, layer, d):
    tensors = {}
    for name, (shape, typ) in SHAPES.items():
        t = entries[f'blk.{layer}.{name}.weight']
        if t[:2] != (shape, typ):
            raise ValueError(f'wrong metadata {layer} {name}')
        tensors[name] = t
    start = min(t[2] for t in tensors.values())
    end = max(t[2] + t[3] for t in tensors.values()) - 1
    headers, payload = d / 'headers', d / 'payload'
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
    p.add_argument('--layers', type=int, default=40, choices=range(1, 41))
    p.add_argument('--retain-final-state', type=Path,
                   help='Optional new LOCAL directory for four final activation arrays (never publish).')
    a = p.parse_args()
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
    if a.retain_final_state and a.retain_final_state.exists():
        p.error('retain-final-state directory must not exist')
    r = dict(complete=False, requested_layers=a.layers, model_revision=REVISION, model_sha256=FILE_SHA,
             header_sha256=HEADER_SHA, reference_sha256=REF_SHA, embeds_sha256=EMBED_SHA,
             probe_sha256=sha(a.probe), source_sha256=sha(Path(__file__).with_name('decoder_block_probe.cpp')),
             driver_sha256=sha(Path(__file__)), ggml=subprocess.check_output(
                 ['git', '-C', ROOT / 'ggml', 'rev-parse', 'HEAD'], text=True).strip(),
             qualification='fixed prompt, packed Q4_K and plain F16 or runtime Q8_0; no output head or audio',
             layers=[])
    with a.output.open('x') as out:
        json.dump(r, out)
    def checkpoint():
        tmp = a.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(r, indent=2, allow_nan=False) + '\n')
        tmp.replace(a.output)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        base = Path(tmp)
        states = {}
        for mode in MODES:
            for level in (0, 2):
                path = base / f'{mode}-{level}.f32'
                path.write_bytes(embeds)
                states[mode, level] = path
        for layer in range(a.layers):
            with tempfile.TemporaryDirectory(dir=base) as work:
                d = Path(work)
                receipt = acquire(entries, layer, d)
                arrays = {}
                for mode in MODES:
                    for level in (0, 2):
                        out = d / f'{mode}-{level}'
                        out.mkdir()
                        subprocess.run([a.probe.resolve(), str(level), mode, d, states[mode, level],
                                        out, 'first' if layer == 0 else 'next'],
                                       env=dict(os.environ, GGML_REPACK_X86_LEVEL=str(level),
                                                GGML_CPU_TILED_MM='1', GGML_CPU_TILED_MM_FORCE='0',
                                                CRISPASR_KV_READ_F32='0'), check=True)
                        values = {s: np.fromfile(out / (s + '.f32'), '<f4') for s in STAGES}
                        if any(len(x) != COUNT or not np.isfinite(x).all() for x in values.values()):
                            raise ValueError('invalid stage shape or values')
                        arrays[mode, level] = values
                        (out / 'block.f32').replace(states[mode, level])
                cross = {mode: {s: difference(arrays[mode, 0][s], arrays[mode, 2][s]) for s in STAGES}
                         for mode in MODES}
                delta = {str(level): {s: difference(arrays['f16', level][s], arrays['q8', level][s])
                                      for s in STAGES} for level in (0, 2)}
                r['layers'].append(dict(layer=layer, range=receipt, cross_isa=cross, runtime_q8_delta=delta,
                                        output_sha256={f'{m}-{i}': sha(path) for (m, i), path in states.items()}))
                checkpoint()
                print(f'layer {layer}: ISA differing values {sum(v["unequal"] for m in cross.values() for v in m.values())}, '
                      f'Q8 block delta {delta["0"]["block"]["relative_l2"]:.6g}', flush=True)
        if a.retain_final_state:
            a.retain_final_state.mkdir(mode=0o700)
            for path in states.values():
                shutil.copyfile(path, a.retain_final_state / path.name)
        r['complete'] = True
        checkpoint()


if __name__ == '__main__':
    main()
