#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pinned native Tiny -> Base independent fixed-window replay, diagnostic only."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import wave

from qualify import ROOT, REV, PINS, MODES, KS, parse, pcm, sha

BASE_PIN = '60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe'
DRAFT_PINS = {'f16': PINS['tiny'], 'q5_1': '818710568da3ca15689e31a743197b520007872ff9576237bda97bd1b469c3d7'}


def positive(x):
    n = float(x)
    if not math.isfinite(n) or n <= 0:
        raise ValueError('invalid wall time')
    return n


def draft_audio_context(samples, bounded):
    if not 16000 <= samples <= 29 * 16000:
        raise ValueError('invalid audio length')
    return min(1500, (((samples + 319) // 320 + 100 + 31) // 32) * 32) if bounded else 1500


def parse_independent(log, level, expected_audio_ctx=None):
    report = parse(log, level, require_timestamps=True, drafts=('independent',))
    draft, wall, encode, vocab, oracle_seen, audio_ctx = {}, {}, [], [], set(), []
    for line in log.splitlines():
        f = line.split('\t')
        if f[0] == 'VOCAB_MATCH':
            vocab.append(int(f[1]))
        elif f[0] == 'DRAFT_AUDIO_CTX':
            audio_ctx.append(tuple(map(int, f[1:])))
        elif f[0] == 'DRAFT_ENCODE_MS':
            encode.append(positive(f[1]))
        elif f[0] == 'INDEPENDENT_DRAFT':
            _, mode, ms, passes, ids = f
            tokens = [int(x) for x in ids.rstrip(',').split(',')]
            if (mode not in MODES or mode in draft or mode in oracle_seen or len(tokens) < 1 or
                    int(passes) != len(tokens) - 1 or min(tokens) < 0 or max(tokens) >= 51865):
                raise ValueError('invalid or non-independent proposal evidence')
            draft[mode] = dict(ms=positive(ms), passes=int(passes), ids=tokens)
        elif f[0] == 'ORACLE':
            oracle_seen.add(f[1])
        elif f[0] == 'INDEPENDENT_WALL':
            _, mode, k, scalar, target = f
            key = mode, int(k)
            if key in wall or mode not in MODES or int(k) not in KS:
                raise ValueError('invalid wall timing case')
            wall[key] = positive(scalar), positive(target)
    if expected_audio_ctx is not None and audio_ctx != [(expected_audio_ctx, 1500)]:
        raise ValueError('missing or wrong draft audio context evidence')
    if vocab != [51865] or len(encode) != 1 or set(draft) != set(MODES) or set(wall) != set(itertools.product(MODES, KS)):
        raise ValueError('incomplete independent qualification evidence')
    any_different = False
    for mode, d in draft.items():
        d['differs_from_target'] = d['ids'] != report['oracle'][mode]['tokens']
        any_different |= d['differs_from_target']
        if len({wall[mode, k][0] for k in KS}) != 1:
            raise ValueError('inconsistent scalar timing')
    if not any_different:
        raise ValueError('no independent disagreement observed')
    for c in report['cases']:
        mode, k = c['mode'], c['k']
        scalar, target = wall[mode, k]
        if scalar + .1 < c['scalar_ms'] or target + .1 < c['replay_ms']:
            raise ValueError('wall cost cannot exclude decoder cost')
        if c['accepted'] + c['corrections'] > c['proposed']:
            raise ValueError('impossible submitted proposal accounting')
        c['scalar_total_ms'] = report['encode_ms'] + scalar
        c['independent_total_ms'] = report['encode_ms'] + encode[0] + draft[mode]['ms'] + target
        c['scalar_to_independent_ratio'] = c['scalar_total_ms'] / c['independent_total_ms']
        c['scalar_prefill_decode_ms'], c['target_prefill_decode_ms'] = scalar, target
    if not any(c['proposed'] and c['accepted'] for c in report['cases']):
        raise ValueError('no real draft proposal acceptance')
    report.update(draft_encode_ms=encode[0], vocab_size=vocab[0], independent_drafts=draft,
                  draft_audio_ctx=audio_ctx[0][0] if audio_ctx else None)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('probe', 'tiny', 'base', 'german', 'card', 'output'):
        p.add_argument('--' + key, required=True, type=Path)
    p.add_argument('--levels', type=int, nargs='+', choices=(0, 2), default=[0, 2])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--draft-quant', choices=tuple(DRAFT_PINS), default='f16')
    p.add_argument('--draft-context', choices=('full','bounded'), default='full')
    a = p.parse_args()
    if a.levels not in ([0], [0, 2]) or not 1 <= a.threads <= 8:
        raise ValueError('require AVX2 baseline and optional VNNI, 1-8 threads')
    card = json.loads(a.card.read_text())
    if card['sha'] != REV or card['id'] != 'ggerganov/whisper.cpp' or card['cardData']['license'] != 'mit':
        raise ValueError('wrong immutable model license/revision')
    paths = dict(tiny=a.tiny, base=a.base, en=ROOT / 'samples/jfk.wav', de=a.german)
    pins = {k: sha(v) for k,v in paths.items()}
    if pins != {**{k:PINS[k] for k in ('en','de')}, 'tiny':DRAFT_PINS[a.draft_quant], 'base':BASE_PIN}:
        raise ValueError('immutable model/audio pin mismatch')
    info = Path('/proc/cpuinfo').read_text()
    flags = [set(line.split(':', 1)[1].split()) for line in info.splitlines() if line.split(':', 1)[0].strip() == 'flags']
    required = {'avx2'} | ({'avx512f','avx512dq','avx512cd','avx512bw','avx512vl','avx512_vnni'} if 2 in a.levels else set())
    if not flags or any(not required <= row for row in flags):
        raise ValueError('required real CPU capability not available')
    if 2 in a.levels:
        symbols = subprocess.check_output(['nm', '--defined-only', a.probe.resolve()], text=True)
        for name in ('ggml_gemm_q4_K_8x8_q8_K_avx512vnni','ggml_compute_forward_mul_mat_tiled_avx512vnni'):
            if name not in symbols:
                raise ValueError('dispatch variant absent from probe')
    receipt = dict(complete=False, qualification=False, scope='independent fixed-window native Tiny -> Base, not production',
                   revision=REV, model_card_license='mit', card_sha256=sha(a.card), pins=pins, draft_quant=a.draft_quant, draft_context=a.draft_context,
                   probe_sha256=sha(a.probe), base_commit=subprocess.check_output(['git','-C',ROOT,'rev-parse','HEAD'],text=True).strip(),
                   sources_sha256={k:sha(Path(__file__).with_name(k)) for k in ('independent.py','qualify.py','probe.cpp','CMakeLists.txt')},
                   native_source_sha256=sha(ROOT/'src/crispasr.cpp'), ggml=subprocess.check_output(['git','-C',ROOT/'ggml','rev-parse','HEAD'],text=True).strip(),
                   cpu_models=sorted({line.split(':',1)[1].strip() for line in info.splitlines() if line.startswith('model name')}),
                   levels=a.levels, threads=a.threads, rows={})
    with a.output.open('x') as out:
        json.dump(receipt,out,indent=2)
    def save():
        a.output.write_text(json.dumps(receipt,separators=(',',':'),allow_nan=False)+'\n')
    with tempfile.TemporaryDirectory(dir=a.output.parent) as temp:
        temp=Path(temp)
        for lang in ('en','de'):
            pcm(paths[lang],temp/(lang+'.f32'))
        for level,lang in itertools.product(a.levels,('en','de')):
            key=f'{level}-{lang}'
            command=[a.probe.resolve(),paths['base'].resolve(),temp/(lang+'.f32'),str(a.threads),lang,paths['tiny'].resolve()]
            if a.draft_context == 'bounded':
                command.append('bounded')
            with wave.open(str(paths[lang]), 'rb') as wav:
                expected_ctx=draft_audio_context(wav.getnframes(), a.draft_context == 'bounded')
            proc=subprocess.run(command,
                                env=dict(os.environ,GGML_REPACK_X86_LEVEL=str(level),OMP_NUM_THREADS=str(a.threads),OPENBLAS_NUM_THREADS='1'),
                                capture_output=True,text=True,timeout=300)
            log=a.output.parent/(a.output.stem+'-'+key+'.log')
            log.write_text(proc.stdout+'\n'+proc.stderr)
            if proc.returncode:
                raise RuntimeError(f'{key} native probe failed ({proc.returncode}): {proc.stderr[-500:]}')
            receipt['rows'][key]=parse_independent(proc.stdout,level,expected_ctx)
            receipt['rows'][key]['raw_log_sha256']=sha(log)
            save()
            print(key,'20 independent native cases exact',flush=True)
    receipt['complete']=True
    receipt['qualification']=all(v['timestamp_default_exact'] for v in receipt['rows'].values())
    save()
    if not receipt['qualification']:
        raise ValueError('default token timestamp parity failed; receipt retained')


if __name__ == '__main__':
    main()
