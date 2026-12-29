#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Warm single-block packed-Q8 timing and numerical diagnostic, not a gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np

from granite5_decoder_ab import (
    acquire, gguf_metadata, sha, HEADER_SHA, REF_SHA, EMBED_SHA, STAGES, difference, verify_local_model,
)

CASES = (
    ('avx2-plain', 0, 'q8', '0'),
    ('vnni-plain', 2, 'q8', '0'),
    ('vnni-fallback', 2, 'q8', '1'),
    ('avx2-packed', 0, 'q8-packed', '0'),
    ('vnni-packed', 2, 'q8-packed', '0'),
)
PAIRS = (
    ('avx2-plain', 'vnni-plain'), ('avx2-plain', 'vnni-fallback'),
    ('avx2-packed', 'vnni-packed'), ('avx2-plain', 'avx2-packed'),
    ('vnni-fallback', 'vnni-packed'), ('vnni-plain', 'vnni-packed'),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('probe', 'header', 'reference', 'baseline', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--local-model', type=Path, help='Reuse full SHA-verified checkpoint.')
    a = p.parse_args()
    if a.local_model:
        verify_local_model(a.local_model)
    base = json.loads(a.baseline.read_text())
    if not base['complete'] or not base['policy_hint'] or not base['linked_llamafile_vnni']:
        raise ValueError('require a complete actual-policy baseline')
    header, _ = gguf_metadata(a.header, HEADER_SHA)
    entries = {name: (tuple(shape), typ, header['data_start'] + off, size)
               for name, shape, typ, off, size in header['tensors']}
    ref, raw = gguf_metadata(a.reference, REF_SHA)
    _, shape, typ, off, size = next(t for t in ref['tensors'] if t[0] == 'llm_inputs_embeds')
    embeds = raw[ref['data_start'] + off:ref['data_start'] + off + size]
    if shape != [2048, 129] or typ != 'F32' or hashlib.sha256(embeds).hexdigest() != EMBED_SHA:
        raise ValueError('incorrect reference embeddings')
    symbols = subprocess.check_output(['nm', '--defined-only', a.probe], text=True)
    if 'llamafile_sgemm_avx512vnni' not in symbols or '__wrap_llamafile_sgemm_avx512vnni' in symbols:
        raise ValueError('need actual VNNI llamafile without interposer')
    report = dict(complete=False, probe_sha256=sha(a.probe), driver_sha256=sha(Path(__file__)),
                  source_sha256=sha(Path(__file__).with_name('decoder_block_probe.cpp')),
                  baseline_sha256=sha(a.baseline), ggml=base['ggml'], runs={},
                  case_hashes={}, comparisons={})
    if a.local_model:
        report['local_complete_file_sha256_verified'] = True
    with a.output.open('x') as out:
        json.dump(report, out)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        d = Path(tmp)
        w = d / 'weights'
        w.mkdir()
        inp = d / 'embeds.f32'
        inp.write_bytes(embeds)
        report['range'] = acquire(entries, 0, w, a.local_model)
        if report['range'] != base['layers'][0]['range']:
            raise ValueError('first layer differs from actual-policy baseline')
        values = {}
        for n in range(3):
            for key, level, mode, hint in (CASES if n % 2 == 0 else reversed(CASES)):
                out = d / key
                out.mkdir(exist_ok=True)
                env = dict(os.environ, GGML_REPACK_X86_LEVEL=str(level), GGML_CPU_TILED_MM='1',
                           GGML_CPU_TILED_MM_FORCE='0', CRISPASR_GRANITE_LLM_Q8_SGEMM_FALLBACK=hint)
                subprocess.run([a.probe.resolve(), str(level), mode, w, inp, out, 'first', '5'],
                               env=env, check=True)
                ms = [float(x) for x in (out / 'timing-ms.txt').read_text().splitlines()]
                hashes = {s: sha(out / (s + '.f32')) for s in STAGES}
                if len(ms) != 5 or not all(np.isfinite(ms)) or min(ms) <= 0:
                    raise ValueError('invalid timing')
                if key in report['case_hashes'] and hashes != report['case_hashes'][key]:
                    raise ValueError('non-repeatable output')
                report['case_hashes'][key] = hashes
                report['runs'].setdefault(key, []).append(ms)
                if n == 0:
                    values[key] = {s: np.fromfile(out / (s + '.f32'), '<f4') for s in STAGES}
                print(n, key, statistics.median(ms), flush=True)
        for key, level in (('avx2-plain', 0), ('vnni-fallback', 2)):
            if report['case_hashes'][key]['block'] != base['layers'][0]['output_sha256'][f'q8-{level}']:
                raise ValueError('timed policy does not reproduce original first-layer state')
        for x, y in PAIRS:
            report['comparisons'][x + '--' + y] = {
                s: difference(values[x][s], values[y][s]) for s in STAGES}
        report['median_ms'] = {k: statistics.median([ms for r in v for ms in r])
                               for k, v in report['runs'].items()}
        report['complete'] = True
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
