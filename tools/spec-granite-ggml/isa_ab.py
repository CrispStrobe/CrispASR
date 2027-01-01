#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare fixed matmul outputs on AVX2, AVX-VNNI and AVX512-VNNI.

Require dispatched symbols and actual ISA detection, not a silently lowered
ceiling. This is diagnostic only; it cannot qualify any full model.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--levels', type=int, nargs='+', choices=(0, 1, 2), default=[0, 2])
    args = parser.parse_args()
    if len(set(args.levels)) != len(args.levels) or args.levels[0] != 0 or len(args.levels) < 2:
        raise ValueError('AVX2 baseline and distinct candidate levels required')
    symbols = subprocess.check_output(['nm', '--defined-only', args.probe], text=True)
    for name in ('ggml_gemm_q4_K_8x8_q8_K', 'ggml_compute_forward_mul_mat_tiled'):
        for level in args.levels[1:]:
            suffix = {1: 'avxvnni', 2: 'avx512vnni'}[level]
            if f'{name}_{suffix}' not in symbols:
                raise ValueError(f'probe does not link {suffix} dispatch variant')
    report = dict(complete=False, levels=args.levels, kernel_results={}, cross_isa={})
    with args.output.open('x') as out:
        json.dump(report, out, indent=2)
    with tempfile.TemporaryDirectory() as work:
        dirs = {i: Path(work) / str(i) for i in args.levels}
        for i, d in dirs.items():
            d.mkdir()
            result = subprocess.check_output([args.probe.resolve(), d, str(i)], text=True,
                env=dict(os.environ, GGML_REPACK_X86_LEVEL=str(i), GGML_CPU_TILED_MM='1', GGML_CPU_TILED_MM_FORCE='0'))
            report['kernel_results'][str(i)] = result.splitlines()
        base = {p.name for p in dirs[0].glob('*.f32')}
        if len(base) != 20 or any({p.name for p in d.glob('*.f32')} != base for d in dirs.values()):
            raise ValueError('missing matrix evidence')
        for name in sorted(base):
            ref = np.fromfile(dirs[0] / name, '<f4').astype(np.float64)
            for i in args.levels[1:]:
                x = np.fromfile(dirs[i] / name, '<f4').astype(np.float64)
                if ref.shape != x.shape or not len(x) or not np.isfinite(ref).all() or not np.isfinite(x).all():
                    raise ValueError('invalid native matmul values')
                report['cross_isa'].setdefault(name, {})[str(i)] = dict(
                    unequal=int(np.count_nonzero(ref != x)), count=len(x),
                    relative_l2=float(np.linalg.norm(x-ref) / np.linalg.norm(ref)))
        report['complete'] = True
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    # A non-identical fixed input is evidence for investigation, not a model
    # failure or pass. The independent model gates are stricter in scope.


if __name__ == '__main__':
    main()
