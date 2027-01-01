#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Paired same-resident-model A/B of the native local-attention layout.

This is not a target-verification or independent-reference qualification.
The existing parity.py and benchmark.py must still pass separately.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from benchmark import PINS, ROOT, bench, granite_library
from parity import compare, stages

TOGGLE = 'CRISPASR_SPEC_GRANITE_PADDED_ATTENTION'


def timing_summary(rows):
    pairs = np.asarray(rows, dtype=np.float64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs) or not np.isfinite(pairs).all() or (pairs <= 0).any():
        raise ValueError('invalid paired timings')
    return dict(padded_ms=float(np.median(pairs[:, 0])), ragged_ms=float(np.median(pairs[:, 1])),
                paired_speedup=float(np.median(pairs[:, 0] / pairs[:, 1])))


def check_clip(lib, handle, pcm, runs, scratch, inspect_after_timing=False):
    n = len(pcm)
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        dirs = [Path(work) / name for name in ('padded', 'ragged')]
        text = []
        for index, directory in enumerate(dirs):
            directory.mkdir()
            os.environ[TOGGLE] = str(1 - index)
            result = lib.granite5_inspect(handle, bench.address(pcm), n, os.fsencode(directory))
            if not result or not result.strip():
                raise ValueError('blank or failed stage run')
            text.append(result)
        if text[0] != text[1]:
            raise ValueError('padded and ragged draft text differ')
        stage_results = {}
        for name, frames, width in stages(n):
            expected, actual = [np.fromfile(directory / (name + '.f32'), dtype='<f4').reshape(frames, width)
                                for directory in dirs]
            stage_results[name] = compare(name, expected, actual)
        before = [{name: bench.sha256(directory / (name + '.f32')) for name, _, _ in stages(n)}
                  for directory in dirs] if inspect_after_timing else None
    # Warm both paths after readback and separate all dump I/O from timing.
    def run(index):
        os.environ[TOGGLE] = str(1 - index)
        start = time.perf_counter()
        result = lib.granite5_transcribe(handle, bench.address(pcm), n)
        elapsed = (time.perf_counter() - start) * 1000
        if result != text[0]:
            raise ValueError('timed draft transcript differs')
        return elapsed
    run(0); run(1)
    pairs = []
    for i in range(runs):
        row = [0., 0.]
        for index in ((0, 1) if i % 2 == 0 else (1, 0)):
            row[index] = run(index)
        pairs.append(row)
    # Regression for gallocr's reservation reuse: the same shape has already
    # been timed in both layouts, so this inspection must not reuse buffers
    # whose lifetimes were calculated without retaining intermediate outputs.
    retained = None
    if before is not None:
        retained = []
        with tempfile.TemporaryDirectory(dir=scratch) as work:
            for index in (0, 1):
                directory = Path(work) / str(index)
                directory.mkdir()
                os.environ[TOGGLE] = str(1 - index)
                if lib.granite5_inspect(handle, bench.address(pcm), n, os.fsencode(directory)) != text[index]:
                    raise ValueError('post-timing inspection transcript differs')
                after = {name: bench.sha256(directory / (name + '.f32')) for name, _, _ in stages(n)}
                changed = sorted(name for name, digest in before[index].items() if digest != after[name])
                if changed:
                    raise ValueError(f'post-timing retained stage bytes differ: {changed}')
                retained.append(dict(layout=('padded', 'ragged')[index], exact_stages=len(after)))
    return dict(samples=n, pcm_sha256=hashlib.sha256(pcm.astype('<f4').tobytes()).hexdigest(),
                text_sha256=hashlib.sha256(text[0]).hexdigest(), stages=stage_results,
                timings_ms=pairs, post_timing_retained=retained, **timing_summary(pairs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('granite-lib', 'model', 'german', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scratch', type=Path, default=None)
    parser.add_argument('--runs', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)
    if not 2 <= args.runs <= 32 or not 1 <= args.threads <= 64:
        raise ValueError('invalid repeat/thread count')
    paths = dict(model=args.model, en=ROOT / 'samples/jfk.wav', de=args.german)
    pins = dict(granite=PINS['granite'], en=PINS['en'], de=PINS['de'])
    actual = {k: bench.sha256(v) for k, v in paths.items()}
    if any(actual[k] != pins['granite' if k == 'model' else k] for k in actual):
        raise ValueError('pinned model or clip hash mismatch')
    report = dict(complete=False, pins=actual, library_sha256=bench.sha256(args.granite_lib),
                  threads=args.threads, runs=args.runs, isa_ceiling=os.environ.get('GGML_REPACK_X86_LEVEL'),
                  rows={})
    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if args.output.exists():
        raise FileExistsError(args.output)
    save()
    lib = granite_library(args.granite_lib)
    lib.granite5_inspect.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.c_char_p]
    lib.granite5_inspect.restype = C.c_char_p
    handle = lib.granite5_open(os.fsencode(args.model), args.threads)
    if not handle:
        raise RuntimeError('native Granite load failed')
    previous = os.environ.get(TOGGLE)
    try:
        report['repacked'] = lib.granite5_repacked(handle)
        en, de = [bench.read_pcm(paths[k]) for k in ('en', 'de')]
        # Short single window, exact 128/256/512 frame boundaries, and a
        # many-window tail. Source hashes bind all deterministic crops.
        clips = {f'en-{n}': en[:n].copy() for n in (40640, 40960, 41280, 81920, 163840)}
        clips.update(en=en, de=de)
        for name, pcm in clips.items():
            # One short shape is enough to catch reuse after both timed
            # reservations; don't add extra dump work to every long clip.
            report['rows'][name] = check_clip(lib, handle, pcm, args.runs, args.scratch,
                                              inspect_after_timing=name == 'en-40640')
            save()
            row = report['rows'][name]
            print(name, f"{row['padded_ms']:.1f} -> {row['ragged_ms']:.1f} ms; paired {row['paired_speedup']:.3f}x", flush=True)
        report['complete'] = True
        save()
    finally:
        if previous is None:
            os.environ.pop(TOGGLE, None)
        else:
            os.environ[TOGGLE] = previous
        lib.granite5_close(handle)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
