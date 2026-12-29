#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Same-resident-model A/B of the native direct depthwise candidate, not target qualification."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from benchmark import PINS, ROOT, bench, granite_library
from parity import compare, stages

TOGGLE = 'CRISPASR_SPEC_GRANITE_DIRECT_DW'


def inspect(lib, handle, pcm, path, candidate):
    os.environ[TOGGLE] = str(candidate)
    path.mkdir()
    text = lib.granite5_inspect(handle, bench.address(pcm), len(pcm), os.fsencode(path))
    if not text or not text.strip():
        raise ValueError('blank or failed stage run')
    return text


def analyse(lib, handle, pcm, runs, scratch):
    n = len(pcm)
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        paths = [Path(work) / str(i) for i in (0, 1)]
        text = [inspect(lib, handle, pcm, path, i) for i, path in enumerate(paths)]
        if text[0] != text[1]:
            raise ValueError(f'candidate transcript differs: {text}')
        metrics = {}
        for name, frames, width in stages(n):
            tensors = [np.fromfile(path / (name + '.f32'), dtype='<f4').reshape(frames, width) for path in paths]
            metrics[name] = compare(name, *tensors)
        before = [{p.name: bench.sha256(p) for p in path.glob('*.f32')} for path in paths]
    def run(candidate):
        os.environ[TOGGLE] = str(candidate)
        start = time.perf_counter()
        actual = lib.granite5_transcribe(handle, bench.address(pcm), n)
        elapsed = (time.perf_counter() - start) * 1000
        if actual != text[0]:
            raise ValueError('timed draft transcript differs')
        return elapsed
    run(0)
    run(1)
    pairs = []
    for i in range(runs):
        row = [0., 0.]
        for candidate in (0, 1) if i % 2 == 0 else (1, 0):
            row[candidate] = run(candidate)
        pairs.append(row)
    retained = []
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        for i in (0, 1):
            path = Path(work) / str(i)
            if inspect(lib, handle, pcm, path, i) != text[0]:
                raise ValueError('post-timing transcript differs')
            after = {p.name: bench.sha256(p) for p in path.glob('*.f32')}
            if len(after) < len(metrics) or after != before[i]:
                raise ValueError('retained stage bytes changed after timing')
            retained.append(len(after))
    timing = np.asarray(pairs)
    return dict(samples=n, pcm_sha256=hashlib.sha256(pcm.astype('<f4').tobytes()).hexdigest(),
                text_sha256=hashlib.sha256(text[0]).hexdigest(), stages=metrics,
                post_timing_stage_files_exact=retained, pairs=pairs,
                legacy_ms=float(np.median(timing[:, 0])), direct_ms=float(np.median(timing[:, 1])),
                paired_speedup=float(np.median(timing[:, 0] / timing[:, 1])))



def timing_only(lib, handle, pcm, runs):
    """Memory-limited diagnostic: no stage dumps, not a parity gate."""
    expected = None
    def run(candidate):
        nonlocal expected
        os.environ[TOGGLE] = str(candidate)
        start = time.perf_counter()
        actual = lib.granite5_transcribe(handle, bench.address(pcm), len(pcm))
        elapsed = (time.perf_counter() - start) * 1000
        if not actual or not actual.strip():
            raise ValueError('blank or failed transcript')
        if expected is None:
            expected = actual
        if actual != expected:
            raise ValueError('timed draft transcript differs')
        return elapsed
    run(0)
    run(1)
    pairs = []
    for i in range(runs):
        row = [0., 0.]
        for candidate in (0, 1) if i % 2 == 0 else (1, 0):
            row[candidate] = run(candidate)
        pairs.append(row)
    timing = np.asarray(pairs)
    return dict(samples=len(pcm), pcm_sha256=hashlib.sha256(pcm.astype('<f4').tobytes()).hexdigest(),
                text_sha256=hashlib.sha256(expected).hexdigest(), pairs=pairs,
                legacy_ms=float(np.median(timing[:, 0])), direct_ms=float(np.median(timing[:, 1])),
                paired_speedup=float(np.median(timing[:, 0] / timing[:, 1])),
                stages=None, post_timing_stage_files_exact=None)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('granite-lib', 'model', 'german', 'output', 'scratch', 'isa-probe'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--level', type=int, choices=(0, 2), required=True)
    parser.add_argument('--runs', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--timing-only', action='store_true', help='diagnostic only: no stage/CTC-ID comparison')
    parser.add_argument('--unpacked', action='store_true', help='diagnostic only: disable weight repacking')
    parser.add_argument('--clips', nargs='+', choices=('en-40640', 'de-40640', 'en-40960', 'en-41280',
                                                       'en-81920', 'en-163840', 'en', 'de'))
    a = parser.parse_args()
    if not 2 <= a.runs <= 32 or not 1 <= a.threads <= 8:
        raise ValueError('invalid repeat/thread count')
    os.environ['GGML_REPACK_X86_LEVEL'] = str(a.level)
    os.environ['CRISPASR_SPEC_GRANITE_PADDED_ATTENTION'] = '0'
    if a.unpacked:
        os.environ['CRISPASR_GGUF_REPACK'] = '0'
    else:
        os.environ.pop('CRISPASR_GGUF_REPACK', None)
    pins = dict(model=PINS['granite'], en=PINS['en'], de=PINS['de'])
    paths = dict(model=a.model, en=ROOT / 'samples/jfk.wav', de=a.german)
    if {k: bench.sha256(v) for k, v in paths.items()} != pins:
        raise ValueError('model or audio hash mismatch')
    # The existing probe establishes the real dispatch ceiling, not just an
    # environment label. Its output also verifies that native kernels ran.
    with tempfile.TemporaryDirectory(dir=a.scratch) as out:
        info = subprocess.check_output([str(a.isa_probe.resolve()), out, str(a.level)],
                                       text=True, stderr=subprocess.STDOUT)
        if len(list(Path(out).glob('*.f32'))) != 20:
            raise ValueError('incomplete ISA probe')
    for binary in (a.isa_probe, a.granite_lib):
        symbols = subprocess.check_output(['nm', '--defined-only', binary], text=True)
        for name in ('ggml_gemm_q4_K_8x8_q8_K_avx512vnni', 'ggml_compute_forward_mul_mat_tiled_avx512vnni'):
            if name not in symbols:
                raise ValueError('runtime dispatch variants absent')
    lib = granite_library(a.granite_lib)
    lib.granite5_inspect.argtypes = [*lib.granite5_transcribe.argtypes, C.c_char_p]
    lib.granite5_inspect.restype = C.c_char_p
    report = dict(complete=False, pins=pins, threads=a.threads, runs=a.runs, level=a.level, unpacked=a.unpacked, timing_only=a.timing_only,
                  library_sha256=bench.sha256(a.granite_lib), isa_probe_sha256=bench.sha256(a.isa_probe),
                  isa_probe_output=info.splitlines(), ggml=subprocess.check_output(
                      ['git', '-C', ROOT / 'ggml', 'rev-parse', 'HEAD'], text=True).strip(),
                  rows={})
    with a.output.open('x') as out:
        json.dump(report, out)
    def save():
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    handle = lib.granite5_open(os.fsencode(a.model), a.threads)
    if not handle:
        raise ValueError('failed model load')
    try:
        report['repacked'] = lib.granite5_repacked(handle)
        if (report['repacked'] != 0 if a.unpacked else report['repacked'] <= 0):
            raise ValueError('unexpected weight packing mode')
        en, de = [bench.read_pcm(paths[k]) for k in ('en', 'de')]
        # Stride-2 and attention-window boundary crops, plus distinct source
        # input of the same shape to exercise reused arenas.
        clips = {f'en-{n}': en[:n].copy() for n in (40640, 40960, 41280, 81920, 163840)}
        clips = dict(**{'en-40640': clips.pop('en-40640'), 'de-40640': de[:40640].copy()}, **clips, en=en, de=de)
        if a.clips:
            if len(set(a.clips)) != len(a.clips):
                raise ValueError('duplicate clip')
            clips = {name: clips[name] for name in a.clips}
        report['requested_clips'] = list(clips)
        save()
        for name, pcm in clips.items():
            report['rows'][name] = (timing_only(lib, handle, pcm, a.runs) if a.timing_only
                                    else analyse(lib, handle, pcm, a.runs, a.scratch))
            save()
            row = report['rows'][name]
            print(name, f"{row['legacy_ms']:.1f} -> {row['direct_ms']:.1f} ms; {row['paired_speedup']:.3f}x", flush=True)
        report['complete'] = True
        save()
    finally:
        lib.granite5_close(handle)


if __name__ == '__main__':
    main()
