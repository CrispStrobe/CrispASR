"""Capture the pinned TinyASR search over frozen English or Korean encoder frames."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from gguf import GGUFReader, GGMLQuantizationType
import numpy as np

from .tinyasr import copy_pinned_source
from .tinyasr_decoder import FIXTURE, REVISION, WIDTH, expand_decoder_weights, replace_once, sha256


def insert_trace_hooks(code):
    beam_start = code.index('    fn beam_tdt(')
    greedy_start = code.index('    fn greedy_tdt(')
    greedy_end = code.index('    /// Second pass:', greedy_start)
    beam = code[beam_start:greedy_start]
    greedy = code[greedy_start:greedy_end]
    anchor = '                    lsm_into(&lgall[hi * vn..(hi + 1) * vn], &mut lt);'
    beam = replace_once(beam, anchor, '''                    tdt_trace_scores(i, &hy.toks,
                        &lgall[hi * vn..(hi + 1) * vn], &ldall[hi * dn..(hi + 1) * dn]);
''' + anchor)
    anchor = '                        let id = ids[k];\n                        let mut nh = hy.clone();'
    beam = replace_once(beam, anchor, '''                        let id = ids[k];
                        tdt_trace_record(format_args!("E {i} {_round} {hi} {id} {d} {} {} {score}", i + d, lt[k]));
                        let mut nh = hy.clone();''')
    anchor = '            let mut d;'
    greedy = replace_once(greedy, anchor, '''            tdt_trace_scores(i, &toks, &logit, &dl);
            let trace_round = dec.run;
            let predicted = argmax(&dl, usize::from(id == 0));
            let trace_lp = logit[best] - crate::kernels::log_sum_exp(&logit, logit[best]);
''' + anchor)
    anchor = '            i += d;'
    greedy = replace_once(greedy, anchor, '''            tdt_trace_record(format_args!("E {i} {trace_round} 0 {id} {predicted} {} {trace_lp} {trace_lp}", i + d));
''' + anchor)
    return code[:beam_start] + beam + greedy + code[greedy_end:]


def search_fixture(language):
    if language == 'en':
        return json.loads(FIXTURE.read_text(encoding='utf-8'))
    if language == 'ko':
        return {
            'pack_sha256': 'e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b',
            'v2_packed_encoder_reference_sha256': '0e7594c996bf77b4563f1315b1dc33c01a01221e72a557a18f70216f0afc9ddd',
            'language': {'code': 'ko'},
        }
    raise ValueError('unsupported TinyASR search language')


def encoder_frames(path, fixture, native_sha256=None):
    language = fixture['language']['code']
    count = {'en': 273, 'ko': 80}[language]
    expected = native_sha256 if native_sha256 is not None else fixture['v2_packed_encoder_reference_sha256']
    if sha256(path) != expected:
        message = ('native encoder output SHA-256 mismatch' if native_sha256 is not None
                   else f'expected the exact packed {language} v2 encoder reference')
        raise ValueError(message)
    archive = GGUFReader(path)
    fields = {'tinyasr_revision': REVISION, 'tinyasr_source_sha256': fixture['pack_sha256'], 'tinyasr_language': language}
    if native_sha256 is not None:
        fields['tinyasr_encoder_input'] = 'wav'
    for name, value in fields.items():
        field = archive.get_field('crispasr.ref.' + name)
        if field is None or field.contents() != value:
            raise ValueError(f'unexpected encoder metadata: {name}')
    encoded = next(t for t in archive.tensors if t.name == 'encoder_output')
    if tuple(encoded.shape) != (WIDTH, count) or encoded.tensor_type != GGMLQuantizationType.F32:
        raise ValueError('invalid encoder output shape or type')
    frames = np.asarray(encoded.data, dtype='<f4', order='C')
    if not np.isfinite(frames).all():
        raise ValueError('nonfinite encoder output')
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    encoder_input = parser.add_mutually_exclusive_group(required=True)
    encoder_input.add_argument('--encoder-reference', type=Path)
    encoder_input.add_argument('--native-encoder-output', type=Path)
    parser.add_argument('--native-encoder-sha256')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--language', choices=('en', 'ko'), default='en')
    parser.add_argument('--decoder-precision', choices=('packed', 'f32'), default='packed')
    args = parser.parse_args()
    if (args.native_encoder_output is None) != (args.native_encoder_sha256 is None):
        parser.error('--native-encoder-output and --native-encoder-sha256 must be used together')
    model = args.model.resolve(strict=True)
    fixture = search_fixture(args.language)
    if sha256(model) != fixture['pack_sha256']:
        raise ValueError(f'expected the exact uncompressed {args.language} TinyASR pack')
    frames = encoder_frames(args.encoder_reference or args.native_encoder_output, fixture, args.native_encoder_sha256)
    with tempfile.TemporaryDirectory(prefix='tinyasr-search-', dir=args.output.parent) as tmp:
        work = Path(tmp)
        copy_pinned_source(args.source, work)
        source = work / 'src/model.rs'
        overlay = Path(__file__).with_name('tinyasr_search_trace.rs')
        code = insert_trace_hooks(source.read_text())
        if args.decoder_precision == 'f32':
            code = expand_decoder_weights(code)
        source.write_text(code + '\n' + overlay.read_text())
        entry = work / 'src/lib.rs'
        with entry.open('a') as file:
            file.write('''
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = std::env::args_os().nth(1).ok_or("expected pinned TinyASR pack")?;
    model::trace_search(std::path::Path::new(&model))
}
''')
        binary = work / 'capture'
        subprocess.run([os.environ.get('RUSTC', 'rustc'), '--edition=2024', '--cfg', 'feature="std"', '-O',
                        *shlex.split(os.environ.get('RUSTFLAGS', '')), str(entry), '-o', str(binary)], check=True)
        frames.tofile(work / 'frozen_encoder.f32')
        subprocess.run([str(binary), str(model)], check=True, cwd=work)
        report = {'rust_revision': REVISION, 'pack_sha256': fixture['pack_sha256'], 'frames': len(frames),
                  'decoder_precision': args.decoder_precision, 'language': args.language}
        if args.native_encoder_output is None:
            report['encoder_reference_sha256'] = fixture['v2_packed_encoder_reference_sha256']
        else:
            report['native_encoder_output_sha256'] = args.native_encoder_sha256
        args.output.mkdir()
        for name in ('beam-1.tsv', 'beam-4.tsv'):
            report[name] = sha256(work / name)
            (work / name).replace(args.output / name)
        (args.output / 'inputs.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
