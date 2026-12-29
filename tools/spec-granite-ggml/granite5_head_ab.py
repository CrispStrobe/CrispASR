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
import zipfile

import numpy as np

from granite5_first_layer_ab import (
    EMBED_SHA, FILE_SHA, HEADER_SHA, REF_SHA, REVISION, SIZE, URL, XET,
    difference, gguf_metadata, sha, verify_local_model, copy_local_range,
)

N_VOCAB = 100353
HOSTED_RUN = 52405255885
HOSTED_ARTIFACT = 18104361178
HOSTED_ZIP_SHA = '36ced87991e0abc932a64907af33f524d85ceb85a0ea87033563a64612c19447'
BASE_MODES = ('f16', 'q8')
SPLIT_MODES = ('v-q8', 'down-q8')
TENSORS = {'output.weight': ((2048, N_VOCAB), 'F16'),
           'output_norm.weight': ((2048,), 'F32')}


def prepare(header_path, directory, local_model=None):
    if local_model:
        verify_local_model(local_model)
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
                    if local_model is not None:
                        copy_local_range(local_model, a, b, payload)
                    else:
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


def checked_decoder_receipt(path, modes):
    r = json.loads(path.read_text())
    if (not r['complete'] or r['model_revision'] != REVISION or r['model_sha256'] != FILE_SHA or
            r['header_sha256'] != HEADER_SHA or r['reference_sha256'] != REF_SHA or
            r['embeds_sha256'] != EMBED_SHA or [x['layer'] for x in r['layers']] != list(range(40)) or
            set(r['layers'][-1]['output_sha256']) != {f'{m}-{i}' for m in modes for i in (0, 2)}):
        raise ValueError('not a complete pinned decoder receipt')
    return r


def hosted_logits(path, teacher):
    if sha(path) != HOSTED_ZIP_SHA:
        raise ValueError('wrong archived hosted failure artifact')
    with zipfile.ZipFile(path) as archive:
        # Only read the known exact files, never extract the archive to disk.
        raw = archive.read('q4_k/llm_prefill_logits.bin')
        result = json.loads(archive.read('q4_k/acceptance.json'))
    if len(raw) != N_VOCAB * 4 or result['accepted'] or result['stages']['llm_prefill_logits']['pass']:
        raise ValueError('not the expected failing teacher output')
    values = np.frombuffer(raw, '<f4')
    observed = metrics(teacher, values)
    original = result['stages']['llm_prefill_logits']
    for key in ('norm_ratio', 'cosine', 'relative_l2', 'maxabs'):
        if not np.isclose(observed[key], original[key], rtol=1e-12, atol=1e-12):
            raise ValueError('archived logits disagree with the reported failure')
    return values, dict(run=HOSTED_RUN, artifact=HOSTED_ARTIFACT, zip_sha256=HOSTED_ZIP_SHA,
                        failed_logits_sha256=hashlib.sha256(raw).hexdigest(),
                        teacher=observed, qualification=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('header', 'weights'):
        p.add_argument('--' + name, type=Path, required=True)
    for name in ('probe', 'reference', 'decoder-receipt', 'states', 'output'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--local-model', type=Path, help='With --prepare-only, reuse SHA-verified full checkpoint.')
    p.add_argument('--expect-llamafile', choices=('on', 'off'),
                   help='Require the specified linked llamafile VNNI kernel configuration.')
    p.add_argument('--split-decoder-receipt', type=Path)
    p.add_argument('--split-states', type=Path)
    p.add_argument('--hosted-failure-zip', type=Path,
                   help='Optional pinned local archived failed GH run, diagnostic comparisons only.')
    a = p.parse_args()
    if a.prepare_only:
        prepare(a.header, a.weights, a.local_model)
        return
    if a.local_model:
        p.error('--local-model is only valid with --prepare-only')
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
    linked_llamafile = 'llamafile_sgemm_avx512vnni' in symbols
    if a.expect_llamafile and linked_llamafile != (a.expect_llamafile == 'on'):
        raise ValueError('unexpected llamafile VNNI kernel configuration')
    r = checked_decoder_receipt(a.decoder_receipt, BASE_MODES)
    modes = BASE_MODES
    state_hashes = dict(r['layers'][-1]['output_sha256'])
    state_dirs = dict.fromkeys(BASE_MODES, a.states)
    if bool(a.split_decoder_receipt) != bool(a.split_states):
        p.error('split receipt and states must both be supplied')
    if a.split_decoder_receipt:
        split = checked_decoder_receipt(a.split_decoder_receipt, SPLIT_MODES)
        if (split['baseline_receipt_sha256'] != sha(a.decoder_receipt) or split['ggml'] != r['ggml'] or
                any(x['range'] != y['range'] for x, y in zip(split['layers'], r['layers']))):
            raise ValueError('split precision receipt does not match the baseline')
        modes += SPLIT_MODES
        state_hashes.update(split['layers'][-1]['output_sha256'])
        state_dirs.update(dict.fromkeys(SPLIT_MODES, a.split_states))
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
                  linked_llamafile_vnni=linked_llamafile, teacher={})
    hosted = None
    if a.hosted_failure_zip:
        hosted, archived = hosted_logits(a.hosted_failure_zip, expected)
        report['hosted_failure'] = archived
        report['vs_hosted_failure'] = {}
    if a.split_decoder_receipt:
        report['split_decoder_receipt_sha256'] = sha(a.split_decoder_receipt)
    with a.output.open('x') as out:
        json.dump(report, out)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        # Four combinations of block V/down and head weight precision at
        # both ceilings. The two diagonal arms mirror the loader's global
        # Q8 off/on; crossed arms distinguish head from block approximation.
        for block_mode in modes:
            for head_mode in ('f16', 'q8'):
                for level in (0, 2):
                    state_key = f'{block_mode}-{level}'
                    key = f'{block_mode}-{head_mode}-{level}'
                    state = state_dirs[block_mode] / (state_key + '.f32')
                    if sha(state) != state_hashes[state_key]:
                        raise ValueError('state not from final verified layer')
                    out = Path(tmp) / (key + '.bin')
                    subprocess.run([a.probe.resolve(), str(level), head_mode, a.weights / 'output.weight.bin',
                                    a.weights / 'output_norm.weight.bin', state, out],
                                   env=dict(os.environ, GGML_REPACK_X86_LEVEL=str(level), GGML_CPU_TILED_MM='1',
                                            GGML_CPU_TILED_MM_FORCE='0'), check=True)
                    values[key] = np.fromfile(out, '<f4')
                    report['teacher'][key] = metrics(expected, values[key])
                    if hosted is not None:
                        report['vs_hosted_failure'][key] = metrics(hosted, values[key])
                    print(key, report['teacher'][key], flush=True)
        report['cross_isa'] = {f'{b}-{h}': metrics(values[f'{b}-{h}-0'], values[f'{b}-{h}-2'])
                               for b in modes for h in ('f16', 'q8')}
        report['runtime_q8_delta'] = {
            str(level): metrics(values[f'f16-f16-{level}'], values[f'q8-q8-{level}'])
            for level in (0, 2)}
        report['head_only_delta'] = {
            f'{b}-{level}': metrics(values[f'{b}-f16-{level}'], values[f'{b}-q8-{level}'])
            for b in modes for level in (0, 2)}
        report['block_only_delta'] = {
            f'{h}-{level}': metrics(values[f'f16-{h}-{level}'], values[f'q8-{h}-{level}'])
            for h in ('f16', 'q8') for level in (0, 2)}
        if a.split_decoder_receipt:
            # Compare at fixed head precision to distinguish conversion of
            # just one matrix family from its interaction with the other.
            report['split_precision_delta'] = {
                f'{b}-{h}-{level}': metrics(values[f'f16-{h}-{level}'], values[f'{b}-{h}-{level}'])
                for b in SPLIT_MODES for h in ('f16', 'q8') for level in (0, 2)}
        report['complete'] = True
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
