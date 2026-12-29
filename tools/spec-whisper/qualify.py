#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline exact-pin CPU Whisper replay qualification; not production ASR acceptance."""
import argparse
import array
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[2]
REV = '5359861c739e955e79d9a303bcbc70fb988958b1'  # MIT converted Whisper.cpp files
PINS = {
    'tiny.en': '921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f',
    'tiny': 'be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21',
    'en': '59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e',
    'de': '97d77a9d323b903dcc10c608521fa07fb78766d4b65d016ba620caae442dece9',
}
MODES = ('text', 'text+prompt', 'timestamps', 'timestamps+prompt')
DRAFTS = ('oracle', 'early', 'late', 'control')
KS = (2, 4, 8, 16, 32)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def parse(log, level, require_timestamps=False, drafts=DRAFTS):
    expected = set(itertools.product(MODES, drafts, KS))
    oracle, results, flags, encode, aux_rows = {}, {}, [], [], {}
    timed, time_diffs = {}, {}
    time_expected = {(*key, stress) for key in expected if key[0].startswith("timestamps") for stress in (0, 1)}
    for line in log.splitlines():
        if line.startswith('ISA_LEVEL\t'):
            flags.append(int(line.split('\t')[1]))
        elif line.startswith('ENCODE_MS\t'):
            encode.append(float(line.split('\t')[1]))
        elif line.startswith('ORACLE\t'):
            _, mode, prompt, tokens, eos = line.split('\t')
            if mode not in MODES or mode in oracle or eos not in ('0', '1'):
                raise ValueError('invalid oracle')
            def ids(s):
                values = [int(x) for x in s.rstrip(',').split(',')]
                if not values or min(values) < 0:
                    raise ValueError('invalid prompt/token IDs')
                return values
            oracle[mode] = dict(prompt=ids(prompt), tokens=ids(tokens), eos=eos == '1')
        elif line.startswith('AUX_DIFF\t'):
            _, mode, draft, k, row, token, a, b, ap, bp, asum, bsum = line.split('\t')
            key = mode, draft, int(k)
            row, token, a, b = map(int, (row, token, a, b))
            ap, bp, asum, bsum = map(float, (ap, bp, asum, bsum))
            if (key not in expected or key in results or mode not in oracle or
                not 0 <= row < len(oracle[mode]['tokens']) or token != oracle[mode]['tokens'][row] or
                min(a, b) < 0 or a == b or
                not all(math.isfinite(x) and 0 <= x <= 1.00001 for x in (ap, bp, asum, bsum))):
                raise ValueError('invalid auxiliary timestamp evidence')
            diffs = aux_rows.setdefault(key, [])
            if any(d['row'] == row for d in diffs):
                raise ValueError('duplicate auxiliary timestamp evidence')
            diffs.append(dict(row=row, token=token, scalar_tid=a, replay_tid=b,
                              scalar_pt=ap, replay_pt=bp, scalar_ptsum=asum, replay_ptsum=bsum))
        elif line.startswith('TS_DIFF\t'):
            _, mode, draft, k, stress, segment, token, tid, a0, a1, b0, b1 = line.split('\t')
            key = mode, draft, int(k), int(stress)
            segment, token, tid, a0, a1, b0, b1 = map(int, (segment, token, tid, a0, a1, b0, b1))
            if (key not in time_expected or key in timed or key[:3] not in results or
                min(segment, token, tid, a0, b0) < 0 or a1 < a0 or b1 < b0 or (a0, a1) == (b0, b1)):
                raise ValueError('invalid token time difference')
            rows = time_diffs.setdefault(key, [])
            if any((x['segment'], x['token']) == (segment, token) for x in rows):
                raise ValueError('duplicate token time difference')
            rows.append(dict(segment=segment, token=token, id=tid, scalar=[a0,a1], replay=[b0,b1]))
        elif line.startswith('TS_POST\t'):
            _, mode, draft, k, stress, segments, tokens, diff, delta, pt, ptsum = line.split('\t')
            key = mode, draft, int(k), int(stress)
            segments, tokens, diff, delta = map(int, (segments, tokens, diff, delta))
            pt, ptsum = map(float, (pt, ptsum))
            rows = time_diffs.get(key, [])
            observed_delta = max((abs(a-b) for d in rows for a,b in zip(d['scalar'],d['replay'])), default=0)
            if (key not in time_expected or key in timed or key[:3] not in results or
                not 1 <= segments <= tokens <= results[key[:3]]['result_len'] or not 0 <= diff <= tokens or
                diff != len(rows) or delta != observed_delta or any(d['segment'] >= segments or d['token'] >= tokens for d in rows) or
                not math.isclose(pt, 0.0 if key[-1] else 0.01, abs_tol=1e-8) or
                not math.isclose(ptsum, 0.0 if key[-1] else 0.01, abs_tol=1e-8)):
                raise ValueError('invalid timestamp postprocess record')
            timed[key] = dict(stress=bool(key[-1]), threshold_pt=pt, threshold_ptsum=ptsum,
                              segments=segments, tokens=tokens, differences=diff, max_delta_centiseconds=delta,
                              details=rows, exact=diff == 0)
        elif line.startswith('SPEC_WHISPER\t'):
            fields = line.split('\t')
            if len(fields) != 18:
                raise ValueError('unexpected replay record')
            _, mode, draft, k = fields[:4]
            key = mode, draft, int(k)
            if key not in expected or key in results or fields[-1] != '1' or mode not in oracle:
                raise ValueError('missing/duplicate/failed replay')
            nt, seek, result_len, scalar, passes, proposed, accepted, corrections = map(int, fields[4:12])
            scalar_ms, replay_ms, max_logp, max_p = map(float, fields[12:16])
            aux = int(fields[16])
            if (nt != len(oracle[mode]['tokens']) or not 1 <= result_len <= nt or seek <= 0 or
                scalar != nt - 1 or not 1 <= passes <= scalar or not 0 <= accepted <= proposed or
                corrections < 0 or aux != len(aux_rows.get(key, [])) or (draft == 'oracle' and corrections != 0) or
                (draft not in ('oracle', 'independent') and corrections == 0) or
                not all(math.isfinite(x) and x >= 0 for x in (scalar_ms, replay_ms, max_logp, max_p)) or
                scalar_ms <= 0 or replay_ms <= 0):
                raise ValueError('inconsistent replay receipt')
            results[key] = dict(mode=mode, draft=draft, k=int(k), tokens=nt, seek_delta=seek,
                                result_len=result_len, scalar_passes=scalar, replay_passes=passes,
                                proposed=proposed, accepted=accepted, corrections=corrections,
                                scalar_ms=scalar_ms, replay_ms=replay_ms, max_logprob_delta=max_logp,
                                max_probability_delta=max_p, timestamp_aux_id_differences=aux, exact=True)
            if aux:
                results[key]['timestamp_aux_details'] = aux_rows[key]
    if flags != [level] or len(encode) != 1 or not math.isfinite(encode[0]) or encode[0] <= 0:
        raise ValueError('wrong ISA or missing encoder evidence')
    if set(results) != expected or set(oracle) != set(MODES):
        raise ValueError('incomplete replay matrix')
    for mode in MODES:
        bounds = {(r['tokens'], r['seek_delta'], r['result_len']) for r in results.values() if r['mode'] == mode}
        if len(bounds) != 1:
            raise ValueError('inconsistent segment boundary')
    if (require_timestamps or timed or time_diffs) and set(timed) != time_expected:
        raise ValueError('incomplete timestamp postprocess matrix')
    if timed:
        for key, row in timed.items():
            results[key[:3]].setdefault('timestamp_postprocess', []).append(row)
        for mode in ('timestamps', 'timestamps+prompt'):
            # Segment/token counts may not depend on draft, K or thresholds.
            if len({(v['segments'], v['tokens']) for key, v in timed.items() if key[0] == mode}) != 1:
                raise ValueError('inconsistent postprocessed segment/token count')
    return dict(encode_ms=encode[0], oracle=oracle, cases=list(results.values()),
                timestamp_postprocess_complete=bool(timed),
                timestamp_default_exact=all(v['exact'] for k,v in timed.items() if k[-1] == 0) if timed else None)


def pcm(wav, path):
    with wave.open(str(wav), 'rb') as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (16000, 1, 2, 'NONE'):
            raise ValueError('expected mono 16 kHz PCM16')
        samples = array.array('h', w.readframes(w.getnframes()))
    if sys.byteorder != 'little':
        samples.byteswap()
    floats = array.array('f', (x / 32768.0 for x in samples))
    if sys.byteorder != 'little':
        floats.byteswap()
    path.write_bytes(floats.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('probe', 'tiny-en', 'tiny', 'german', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--levels', type=int, nargs='+', choices=(0, 2), default=[0, 2])
    parser.add_argument('--threads', type=int, default=4)
    a = parser.parse_args()
    if a.levels not in ([0], [0, 2]) or not 1 <= a.threads <= 8:
        raise ValueError('require AVX2 baseline and optional VNNI, 1-8 threads')
    paths = {'tiny.en': a.tiny_en, 'tiny': a.tiny, 'en': ROOT / 'samples/jfk.wav', 'de': a.german}
    pins = {k: sha(v) for k, v in paths.items()}
    if pins != PINS:
        raise ValueError('immutable model or audio pin mismatch')
    info = Path('/proc/cpuinfo').read_text()
    flags = [set(line.split(':', 1)[1].split()) for line in info.splitlines() if line.split(':', 1)[0].strip() == 'flags']
    required = {'avx2'} | ({'avx512f', 'avx512dq', 'avx512cd', 'avx512bw', 'avx512vl', 'avx512_vnni'} if 2 in a.levels else set())
    if not flags or any(not required <= row for row in flags):
        raise ValueError('required real CPU capability not available')
    if 2 in a.levels:
        symbols = subprocess.check_output(['nm', '--defined-only', a.probe.resolve()], text=True)
        for name in ('ggml_gemm_q4_K_8x8_q8_K_avx512vnni', 'ggml_compute_forward_mul_mat_tiled_avx512vnni'):
            if name not in symbols:
                raise ValueError('dispatch variant absent from probe')
    report = dict(complete=False, qualification='native fixed-window CPU replay only, NOT full Whisper or production speed',
                  revision=REV, model_card_license='mit', pins=pins, probe_sha256=sha(a.probe),
                  base_commit=subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip(),
                  qualifier_source_sha256=sha(__file__), cmake_source_sha256=sha(Path(__file__).with_name('CMakeLists.txt')),
                  native_source_sha256=sha(ROOT / 'src/crispasr.cpp'), probe_source_sha256=sha(Path(__file__).with_name('probe.cpp')),
                  ggml=subprocess.check_output(['git', '-C', ROOT / 'ggml', 'rev-parse', 'HEAD'], text=True).strip(),
                  cpu_models=sorted({line.split(':', 1)[1].strip() for line in info.splitlines() if line.startswith('model name')}),
                  levels=a.levels, threads=a.threads, rows={})
    with a.output.open('x') as out:
        json.dump(report, out, indent=2)
    def save():
        a.output.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False) + '\n')
    with tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        temp = Path(temp)
        for lang in ('en', 'de'):
            pcm(paths[lang], temp / (lang + '.f32'))
        for level, (model, lang) in itertools.product(a.levels, (('tiny.en', 'en'), ('tiny', 'en'), ('tiny', 'de'))):
            key = f'{level}-{model}-{lang}'
            proc = subprocess.run([a.probe.resolve(), paths[model].resolve(), temp / (lang + '.f32'), str(a.threads), lang],
                                  env=dict(os.environ, GGML_REPACK_X86_LEVEL=str(level), OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS='1'),
                                  capture_output=True, text=True, timeout=300)
            log = a.output.parent / (a.output.stem + '-' + key + '.log')
            log.write_text(proc.stdout + '\n' + proc.stderr)
            if proc.returncode:
                raise RuntimeError(f'{key} native probe failed ({proc.returncode}): {proc.stderr[-500:]}')
            report['rows'][key] = parse(proc.stdout, level, require_timestamps=True)
            save()
            print(key, len(report['rows'][key]['cases']), 'native cases exact', flush=True)
    report['complete'] = True
    report['timestamp_default_exact'] = all(r['timestamp_default_exact'] for r in report['rows'].values())
    save()
    if not report['timestamp_default_exact']:
        raise ValueError('default token timestamp parity failed; receipt retained')


if __name__ == '__main__':
    main()
