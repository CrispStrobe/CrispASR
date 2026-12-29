#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fixed first-layer Q/K/V projections on actual pinned Granite 2B weights.

No full model allocation. No weight redistribution. Requires exact regression
fixture and local tensors or an explicit --acquire of ~5 MB of byte ranges.
This is not a full-model numerical or production acceptance test.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REVISION = 'e1df7d2cabb0ddba9863d7fc90cb6e78e8f19a6d'
FILE_SHA = '63324167e3a85a67539a44712aef1a4624882561a939597cc20e1a31e864674d'
XET = '699aba85e7df8590c548444514fef68ca34f79c79d7940494f7a10d5b8d84b5a'
SIZE = 4074560192
REF_SHA = 'ec91b6de806a1919d41edeb604e0aba8b636f3eadc7a4be487c8bd2ff57d5d84'
EMBED_SHA = '4b0bdc74c66b6a2d56e9a749557eeabea19ad0cbd229f55070e1acee65b69dfe'
HEADER_SHA = 'eeb4b33dd3219efacdfcfc23a4f68772c7222d6e6797ed9277b0878399a1109a'
# Offsets are absolute file byte offsets, from the pinned GGUF metadata.
RANGES = (
    ('blk.0.attn_norm.weight', (2048,), 'F32', 2586307264, 8192,
     '3cc29bac43a0b2df6c316625dfa1cad791a8d0c45f26df09391dbe4a3cd6910c'),
    ('blk.0.attn_k.weight', (2048, 512), 'Q4_K', 2612538048, 589824,
     'e530312756cea609f9442d352ce5582e8a15af8c2caceb9f36759e6798bed99d'),
    ('blk.0.attn_q.weight', (2048, 2048), 'Q4_K', 2615487168, 2359296,
     'fc215b93455a9aa83bc4893fbd029b5a4ae61bba96810b3b5979421cf186a1a5'),
    ('blk.0.attn_v.weight', (2048, 512), 'F16', 2617846464, 2097152,
     'b97eb18ccd11021ebd2298adc61b9284ed86733f66c561c01de9b4bd9e0d97ac'),
)
URL = ('https://huggingface.co/cstr/granite-speech-5.0-2b-GGUF/resolve/' +
       REVISION + '/granite-speech-5.0-2b-q4_k.gguf')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_local_model(path, size=SIZE, digest=FILE_SHA):
    """Only reuse local complete bytes after checking the whole immutable file."""
    if path.stat().st_size != size or sha(path) != digest:
        raise ValueError('local model does not match pinned complete file')


def copy_local_range(model, start, end, destination):
    """Inclusive bounded slice, no unbounded model-sized allocation."""
    if not 0 <= start <= end < model.stat().st_size:
        raise ValueError('invalid local model range')
    with model.open('rb') as src, destination.open('xb') as dst:
        src.seek(start)
        remaining = end - start + 1
        while remaining:
            chunk = src.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError('truncated local model range')
            dst.write(chunk)
            remaining -= len(chunk)


def gguf_metadata(path, digest):
    if sha(path) != digest:
        raise ValueError(f'wrong pinned input digest: {path.name}')
    spec = importlib.util.spec_from_file_location('remote_gguf', ROOT / 'tools/verify-remote-gguf.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = path.read_bytes()
    reader = module.RangeReader(lambda a, b: data[a:b + 1], len(data))
    return module.parse_gguf_header(reader), data


def prepare(a):
    header, _ = gguf_metadata(a.header, HEADER_SHA)
    if header['expected_size'] != SIZE:
        raise ValueError('wrong model size')
    entries = {name: (tuple(shape), typ, header['data_start'] + off, size)
               for name, shape, typ, off, size in header['tensors']}
    a.slices.mkdir(parents=True, exist_ok=True)
    for name, shape, typ, start, size, digest in RANGES:
        if entries.get(name) != (shape, typ, start, size):
            raise ValueError('model tensor metadata differs')
        dst = a.slices / (name + '.bin')
        if not dst.exists() and a.acquire:
            with tempfile.TemporaryDirectory(dir=a.slices) as work:
                headers, payload = Path(work) / 'headers', Path(work) / 'payload'
                end = start + size - 1
                subprocess.run(['curl', '-fsSL', '--range', f'{start}-{end}',
                                '--max-filesize', str(size), '--max-time', '60', '-D', str(headers),
                                '-o', str(payload), URL], check=True)
                h = headers.read_text().lower()
                if (f'content-range: bytes {start}-{end}/{SIZE}' not in h or
                    f'x-linked-etag: "{FILE_SHA}"' not in h or f'etag: "{XET}"' not in h or
                    payload.stat().st_size != size or sha(payload) != digest):
                    raise ValueError('unverified model range')
                payload.rename(dst)
        if not dst.is_file() or dst.stat().st_size != size or sha(dst) != digest:
            raise ValueError(f'missing/wrong local tensor range {name}')
    ref, raw = gguf_metadata(a.reference, REF_SHA)
    match, = [t for t in ref['tensors'] if t[0] == 'llm_inputs_embeds']
    _, shape, typ, off, size = match
    if shape != [2048, 129] or typ != 'F32':
        raise ValueError('invalid embedding fixture')
    embeds = raw[ref['data_start'] + off:ref['data_start'] + off + size]
    if hashlib.sha256(embeds).hexdigest() != EMBED_SHA:
        raise ValueError('invalid input embedding identity')
    (a.slices / 'embeds.f32').write_bytes(embeds)


def difference(a, b):
    if a.shape != b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('invalid matrix evidence')
    x, y = a.astype(np.float64), b.astype(np.float64)
    norm = np.linalg.norm(x)
    if norm <= 0:
        raise ValueError('zero reference norm')
    return dict(count=len(a), unequal=int(np.count_nonzero(a.view('uint32') != b.view('uint32'))),
                relative_l2=float(np.linalg.norm(x - y) / norm), norm_ratio=float(np.linalg.norm(y) / norm))


def expected():
    shapes = {'norm.f32': 2048 * 129}
    for proj, types, n in [('q', ('q4_K',), 2048), ('k', ('q4_K',), 512), ('v', ('f16', 'q8_0'), 512)]:
        for typ in types:
            for rows in (1, 4, 13, 129):
                for layout in ('plain',) if typ == 'f16' else ('plain', 'pack'):
                    shapes[f'{proj}-{typ}-{rows}-{layout}.f32'] = rows * n
    return shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('probe', 'header', 'reference', 'slices', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--acquire', action='store_true')
    a = parser.parse_args()
    prepare(a)
    symbols = subprocess.check_output(['nm', '--defined-only', a.probe], text=True)
    if not all(name in symbols for name in ('ggml_gemm_q4_K_8x8_q8_K_avx512vnni',
                                            'ggml_compute_forward_mul_mat_tiled_avx512vnni')):
        raise ValueError('missing native dispatch variants')
    r = dict(complete=False, qualification='fixed first-layer only, not a model gate',
             model_revision=REVISION, model_sha256=FILE_SHA, header_sha256=HEADER_SHA,
             reference_sha256=REF_SHA, embeds_sha256=EMBED_SHA, tensor_ranges=RANGES,
             probe_sha256=sha(a.probe), source_sha256=sha(Path(__file__).with_name('isa_probe.cpp')),
             ggml=subprocess.check_output(['git', '-C', ROOT / 'ggml', 'rev-parse', 'HEAD'], text=True).strip(),
             levels=[0, 2], cross_isa={}, layout_delta={}, runtime_q8_delta={})
    with a.output.open('x') as out:
        json.dump(r, out)
    shapes = expected()
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        dirs = {i: Path(tmp) / str(i) for i in (0, 2)}
        arrays = {}
        for i, d in dirs.items():
            d.mkdir()
            # Same real CPUID/XGETBV assertion as the original synthetic probe.
            subprocess.run([a.probe.resolve(), d, str(i), a.slices.resolve()],
                           env=dict(os.environ, GGML_REPACK_X86_LEVEL=str(i), GGML_CPU_TILED_MM='1',
                                    GGML_CPU_TILED_MM_FORCE='0'), check=True, stdout=subprocess.DEVNULL)
            if {p.name for p in d.glob('*.f32')} != shapes.keys():
                raise ValueError('incomplete projection matrix')
            arrays[i] = {name: np.fromfile(d / name, '<f4') for name in shapes}
            if any(len(x) != shapes[name] for name, x in arrays[i].items()):
                raise ValueError('incorrect projection size')
        for name in sorted(shapes):
            r['cross_isa'][name] = difference(arrays[0][name], arrays[2][name])
        for i, values in arrays.items():
            r['layout_delta'][str(i)] = {name: difference(x, values[name.replace('-plain', '-pack')])
                                         for name, x in values.items() if '-plain' in name and
                                         name.replace('-plain', '-pack') in values}
            r['runtime_q8_delta'][str(i)] = {name: difference(x, values[name.replace('f16', 'q8_0')])
                                             for name, x in values.items() if name.startswith('v-f16')}
    r['complete'] = True
    a.output.write_text(json.dumps(r, indent=2, allow_nan=False) + '\n')
    print(sum(x['count'] for x in r['cross_isa'].values()), 'values,',
          sum(x['unequal'] for x in r['cross_isa'].values()), 'bitwise differences')


if __name__ == '__main__':
    main()
