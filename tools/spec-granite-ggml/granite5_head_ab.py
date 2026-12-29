#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Project all 100353 pinned-vocabulary logits from verified streamed states.

This uses a full, plain LM head, not a split vocabulary matmul. The states
must match the four hashes in a complete 40-layer streamed decoder receipt.
No model data or prompt activations belong in the repository.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from granite5_first_layer_ab import (
    EMBED_SHA, FILE_SHA, HEADER_SHA, REF_SHA, REVISION, SIZE, URL, XET,
    difference, gguf_metadata, sha,
)

N_VOCAB = 100353
TENSORS = {'output.weight': ((2048, N_VOCAB), 'F16'),
           'output_norm.weight': ((2048,), 'F32')}


def prepare(header_path, directory):
    header, _ = gguf_metadata(header_path, HEADER_SHA)
    if header['expected_size'] != SIZE:
        raise ValueError('wrong model size')
    entries = {name: (tuple(shape), typ, header['data_start'] + off, size)
               for name, shape, typ, off, size in header['tensors']}
    directory.mkdir(parents=True, exist_ok=True)
    receipt = {'revision': REVISION, 'model_sha256': FILE_SHA, 'tensors': {}}
    for name, expected in TENSORS.items():
        shape, typ, start, size = entries[name]
        if (shape, typ) != expected:
            raise ValueError('incorrect head metadata')
        target = directory / (name + '.bin')
        ranges = []
        # Fetch in bounded 64 MiB pieces but assemble the exact full tensor.
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            d = Path(tmp)
            assembled = d / 'assembled'
            with assembled.open('wb') as out:
                for a in range(start, start + size, 64 * 1024 * 1024):
                    b = min(a + 64 * 1024 * 1024, start + size) - 1
                    h, payload = d / 'headers', d / 'payload'
                    subprocess.run(['curl', '-fsSL', '--retry', '2', '--range', f'{a}-{b}',
                                    '--max-filesize', str(b-a+1), '--max-time', '180',
                                    '-D', str(h), '-o', str(payload), URL], check=True)
                    headers = h.read_text().lower()
                    if (f'content-range: bytes {a}-{b}/{SIZE}' not in headers or
                        f'x-linked-etag: "{FILE_SHA}"' not in headers or f'etag: "{XET}"' not in headers or
                            payload.stat().st_size != b-a+1):
                        raise ValueError('unverified head range')
                    digest = hashlib.sha256()
                    with payload.open('rb') as f:
                        while chunk := f.read(1024 * 1024):
                            digest.update(chunk)
                            out.write(chunk)
                    ranges.append(dict(start=a, end=b, sha256=digest.hexdigest()))
                    payload.unlink()
                    print(name, a, b, flush=True)
            if assembled.stat().st_size != size:
                raise ValueError('wrong assembled head size')
            receipt['tensors'][name] = dict(sha256=sha(assembled), ranges=ranges, size=size)
            assembled.replace(target)
    (directory / 'head-ranges.json').write_text(json.dumps(receipt, indent=2) + '\n')


def metrics(expected, actual):
    d = difference(expected, actual)
    a, b = expected.astype(np.float64), actual.astype(np.float64)
    pick = int(np.argmax(a))
    return dict(d, cosine=float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
                maxabs=float(np.max(np.abs(a-b))), expected_top=pick, actual_top=int(np.argmax(b)),
                expected_top_rank=int(np.count_nonzero(b > b[pick])) + 1,
                expected_top_gap=float(np.max(b) - b[pick]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('header', 'weights'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('probe', 'reference', 'decoder-receipt', 'states', 'output'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    if a.prepare_only:
        prepare(a.header, a.weights)
        return
    if not all((a.probe, a.reference, a.decoder_receipt, a.states, a.output)):
        p.error('head replay needs probe, reference, decoder receipt, states and output')
    header, _ = gguf_metadata(a.header, HEADER_SHA)
    if header['expected_size'] != SIZE:
        raise ValueError('wrong model size')
    entries = {name: (tuple(shape), typ, header['data_start'] + off, size)
               for name, shape, typ, off, size in header['tensors']}
    symbols = subprocess.check_output(['nm', '--defined-only', a.probe], text=True)
    if 'ggml_compute_forward_mul_mat_tiled_avx512vnni' not in symbols:
        raise ValueError('missing ISA variants')
    r = json.loads(a.decoder_receipt.read_text())
    if (not r['complete'] or r['model_revision'] != REVISION or r['model_sha256'] != FILE_SHA or
            r['header_sha256'] != HEADER_SHA or r['reference_sha256'] != REF_SHA or
            r['embeds_sha256'] != EMBED_SHA or [x['layer'] for x in r['layers']] != list(range(40))):
        raise ValueError('not a complete pinned decoder receipt')
    state_hashes = r['layers'][-1]['output_sha256']
    ranges = json.loads((a.weights / 'head-ranges.json').read_text())
    if ranges['revision'] != REVISION or ranges['model_sha256'] != FILE_SHA:
        raise ValueError('wrong head provenance')
    for name in TENSORS:
        f = a.weights / (name + '.bin')
        t = ranges['tensors'][name]
        shape, typ, start, size = entries[name]
        if (shape, typ) != TENSORS[name] or size != t['size']:
            raise ValueError('wrong head tensor metadata')
        cursor = start
        for part in t['ranges']:
            if part['start'] != cursor or part['end'] < cursor or part['end'] >= start + size:
                raise ValueError('invalid contiguous head ranges')
            cursor = part['end'] + 1
        if cursor != start + size or f.stat().st_size != size or sha(f) != t['sha256']:
            raise ValueError('incorrect downloaded head')
    ref, raw = gguf_metadata(a.reference, REF_SHA)
    _, shape, typ, off, size = next(t for t in ref['tensors'] if t[0] == 'llm_prefill_logits')
    if shape != [N_VOCAB] or typ != 'F32':
        raise ValueError(f'wrong reference logits shape {shape} {typ}')
    expected = np.frombuffer(raw[ref['data_start'] + off:ref['data_start'] + off + size], '<f4')
    values = {}
    report = dict(complete=False, decoder_receipt_sha256=sha(a.decoder_receipt), head_ranges=ranges,
                  source_sha256=sha(Path(__file__).with_name('decoder_head_probe.cpp')),
                  driver_sha256=sha(Path(__file__)), probe_sha256=sha(a.probe), reference_sha256=REF_SHA,
                  teacher={})
    with a.output.open('x') as out:
        json.dump(report, out)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        # Four combinations of block V/down and head weight precision at
        # both ceilings. The two diagonal arms mirror the loader's global
        # Q8 off/on; crossed arms distinguish head from block approximation.
        for block_mode in ('f16', 'q8'):
            for head_mode in ('f16', 'q8'):
                for level in (0, 2):
                    state_key = f'{block_mode}-{level}'
                    key = f'{block_mode}-{head_mode}-{level}'
                    state = a.states / (state_key + '.f32')
                    if sha(state) != state_hashes[state_key]:
                        raise ValueError('state not from final verified layer')
                    out = Path(tmp) / (key + '.bin')
                    subprocess.run([a.probe.resolve(), str(level), head_mode, a.weights / 'output.weight.bin',
                                    a.weights / 'output_norm.weight.bin', state, out],
                                   env=dict(os.environ, GGML_REPACK_X86_LEVEL=str(level), GGML_CPU_TILED_MM='1',
                                            GGML_CPU_TILED_MM_FORCE='0'), check=True)
                    values[key] = np.fromfile(out, '<f4')
                    report['teacher'][key] = metrics(expected, values[key])
                    print(key, report['teacher'][key], flush=True)
        report['cross_isa'] = {f'{b}-{h}': metrics(values[f'{b}-{h}-0'], values[f'{b}-{h}-2'])
                               for b in ('f16', 'q8') for h in ('f16', 'q8')}
        report['runtime_q8_delta'] = {
            str(level): metrics(values[f'f16-f16-{level}'], values[f'q8-q8-{level}'])
            for level in (0, 2)}
        report['head_only_delta'] = {
            f'{b}-{level}': metrics(values[f'{b}-f16-{level}'], values[f'{b}-q8-{level}'])
            for b in ('f16', 'q8') for level in (0, 2)}
        report['block_only_delta'] = {
            f'{h}-{level}': metrics(values[f'f16-{h}-{level}'], values[f'q8-{h}-{level}'])
            for h in ('f16', 'q8') for level in (0, 2)}
        report['complete'] = True
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
