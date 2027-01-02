"""Build the pinned TinyASR runtime and compare CrispASR adapter results on Kaggle CPU."""
import ctypes as C
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import wave

SOURCE_SHA = None
RUST_SHA = None
PROBE = None
SURFACE_SHA = None
SURFACE_FILES = {}
PRIOR_ADAPTER = None


def command(*args, cwd=None, env=None):
    return subprocess.check_output(args, cwd=cwd, env=env, text=True, timeout=360)


def unpack(file, sha, dest, concatenated=False):
    with file.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != sha:
            raise ValueError(f'Checksum mismatch for {file.name}')
    with tarfile.open(file, ignore_zeros=concatenated) as archive:
        archive.extractall(dest, filter='data')


def reference(library, pack, vad, audio, lang):
    runtime = C.CDLL(str(library))
    pointer = C.c_void_p
    text = C.c_char_p
    size = C.c_size_t
    audio_buffer = C.POINTER(C.c_float)

    def bind(name, result, *args):
        method = getattr(runtime, 'tinyasr_'+name)
        method.argtypes = args
        method.restype = result
        return method

    version = bind('version', C.c_uint32)
    assert version() == 10
    load = bind('load_file', pointer, text, text, text, size)
    start = bind('file_new', pointer, pointer, text, C.c_uint32, text, size)
    push = bind('file_push', None, pointer, audio_buffer, size)
    finish = bind('file_finish', None, pointer)
    take = bind('file_next', text, pointer)
    free_file = bind('file_free', None, pointer)
    free_model = bind('free', None, pointer)
    err = C.create_string_buffer(512)
    model = load(os.fsencode(pack), os.fsencode(vad), err, len(err))
    if not model:
        raise RuntimeError(err.value.decode())
    try:
        job = start(model, lang.encode(), 4, err, len(err))
        if not job:
            raise RuntimeError(err.value.decode())
        try:
            from array import array
            with wave.open(str(audio)) as stream:
                assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, 16000)
                frames = array('h', stream.readframes(stream.getnframes()))
            segments = []
            def drain():
                while data := take(job):
                    words = json.loads(data)
                    line = ''
                    timed = []
                    for word in words:
                        value = word['text']
                        if not value:
                            continue
                        if line and not line.endswith('\n') and not word.get('join', False):
                            line += ' '
                        line += value
                        if value.strip():
                            limit = (len(frames) + 159) // 160
                            timed.append(dict(text=value, start_cs=min(limit, round(word['start']*100)),
                                              end_cs=min(limit, round(word['end']*100))))
                    if line:
                        segments.append(dict(text=line, words=timed))
            for pos in range(0, len(frames), 16000):
                chunk = frames[pos:pos+16000]
                buffer = (C.c_float * len(chunk))(*(sample / 32768 for sample in chunk))
                push(job, buffer, len(chunk))
                drain()
            finish(job)
            drain()
            return segments
        finally:
            free_file(job)
    finally:
        free_model(model)


def main():
    (src,) = Path('/kaggle/input').rglob('tinyasr-source.bin')
    work = Path('/kaggle/working/tinyasr-test')
    work.mkdir(exist_ok=False)
    unpack(src, SOURCE_SHA, work)
    if PROBE:
        (work/'crispasr/tools/validation/tinyasr/probe.cpp').write_text(PROBE, encoding='utf-8')
    rust = shutil.which('rustc')
    if not rust:
        unpack(src.with_name('rust-native.bin'), RUST_SHA, work/'rust')
        rust = str(work/'rust/bin/rustc')
    rust_version = command(rust, '--version').strip()
    print(rust_version, flush=True)
    library = work/'libtinyasr.so'
    command(rust, '--edition=2024', '--crate-name=tinyasr', '--crate-type=cdylib',
            '--cfg=feature="std"', '--cfg=feature="c-api"', '-Copt-level=2', '-Cpanic=abort',
            '-Ccodegen-units=2', '-Clinker=cc', '-Clink-self-contained=no', '-Clink-arg=-fuse-ld=bfd', work/'upstream/src/lib.rs', '-o', library)
    executable = work/'probe'
    if PRIOR_ADAPTER is None:
        command('g++', '-std=c++17', '-O1', '-DCRISPASR_TINYASR_TZF_ONLY',
            '-Iinclude', '-Isrc', '-Iexamples', '-Iggml/include',
            'src/tinyasr_runtime.cpp', 'tools/validation/tinyasr/probe.cpp', '-ldl', '-o', executable,
            cwd=work/'crispasr')

    for packed in work.glob('inputs/*.gz'):
        with gzip.open(packed, 'rb') as stream, packed.with_suffix('').open('wb') as out:
            shutil.copyfileobj(stream, out)
    vad = work/'inputs/silero_vad.onnx'
    env = dict(os.environ, CRISPASR_TINYASR_LIBRARY=str(library))
    report = dict(source=SOURCE_SHA, rust=rust_version, fixtures={})
    if PRIOR_ADAPTER is not None:
        if PRIOR_ADAPTER['source'] != SOURCE_SHA:
            raise ValueError('Adapter receipt uses different inputs')
        report['fixtures'] = PRIOR_ADAPTER['fixtures']
        report['fixtures_reused'] = True
    else:
        for pack, wav, code in [('en-ru-uk', 'jfk.wav', 'en'), ('ar', 'ar.wav', 'ar'), ('ko', 'ko.wav', 'ko')]:
            model = work/'inputs'/f'{pack}.tzf'
            audio = work/'inputs'/wav
            result = json.loads(command(executable, model, audio, code, env=env))
            expected = reference(library, model, vad, audio, code)
            if result['segments'] != expected:
                raise ValueError(f'{pack}: adapter and direct API outputs differ')
            report['fixtures'][pack] = dict(language=code, direct_api_match=True,
                                            words=sum(len(s['words']) for s in expected),
                                            transcript=' '.join(s['text'] for s in expected),
                                            live=result['live'], partials=result['partials'])
            print(pack, report['fixtures'][pack]['words'], result['partials'], flush=True)
    if SURFACE_SHA:
        full = work/'full'
        unpack(src.with_name('tinyasr-surfaces.bin'), SURFACE_SHA, full, concatenated=True)
        for name, source in SURFACE_FILES.items():
            (full/name).write_text(source, encoding='utf-8')
        build = work/'build'
        log = work.parent/'tinyasr-build.log'
        try:
            with log.open('w') as stream:
                subprocess.run(['cmake', '-S', full, '-B', build, '-G', 'Ninja',
                                '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CXX_FLAGS_RELEASE=-O0 -DNDEBUG',
                                '-DCMAKE_C_FLAGS_RELEASE=-O0 -DNDEBUG', '-DCRISPASR_BUILD_TESTS=OFF',
                                '-DGGML_NATIVE=OFF', '-DGGML_BLAS=OFF', '-DCRISPASR_CURL=OFF',
                                '-DCRISPASR_OPUS=OFF', '-DCRISPASR_AMR=OFF'],
                               stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=150)
                subprocess.run(['cmake', '--build', build, '--parallel', '4', '--target', 'crispasr-cli'],
                               stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=2700)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            from itertools import islice
            with log.open(encoding='utf-8', errors='replace') as stream:
                diagnostics = (line.rstrip() for line in stream
                               if 'error:' in line or line.startswith(('FAILED:', 'CMake Error')))
                for line in islice(diagnostics, 20):
                    print(line[:800], flush=True)
            with log.open('rb') as stream:
                stream.seek(max(0, log.stat().st_size - 10000))
                print(stream.read().decode(errors='replace'), flush=True)
            raise
        executable = work/'tinyasr-sse-unit'
        command('g++', '-std=c++17', '-Isrc', 'tests/test-tinyasr-sse.cpp', '-o', executable, cwd=full)
        command(executable)
        import runpy
        caps = runpy.run_path(str(full/'tools/gen-backend-caps-table.py'))
        roster = json.loads(command(build/'bin/crispasr', '--list-backends-json'))['backends']
        roster, _ = caps['with_optional_rows'](roster)
        expected = caps['committed_rows']()
        observed = {row['name']: {k: row[k] for k in ('name', 'caps_bitmask', 'caps')} for row in roster}
        if observed != expected:
            changed = sorted(name for name in observed.keys() | expected.keys()
                             if observed.get(name) != expected.get(name))
            raise ValueError(f'Native capability table differs for {changed}')
        lib, = build.rglob('libcrispasr.so')
        env['PYTHONPATH'] = str(full/'python')
        expected = report['fixtures']['en-ru-uk']['transcript']
        try:
            result = command('python3', '-B', full/'tools/validation/tinyasr/surfaces.py', build/'bin/crispasr', lib,
                             work/'inputs/en-ru-uk.tzf', work/'inputs/jfk.wav', 'en', expected, env=env)
        finally:
            outputs = work.parent/'tinyasr-surface-outputs'
            outputs.mkdir(exist_ok=True)
            for name in ('tinyasr-cli-out.json', 'tinyasr-cli-out.srt', 'tinyasr-cli-out.vtt', 'tinyasr-live-mismatch.json'):
                source = work/'inputs'/name
                target = outputs/name
                if source.is_file():
                    shutil.copyfile(source, target)
                else:
                    target.unlink(missing_ok=True)
        report['surfaces'] = json.loads(result.splitlines()[-1])
        report['surface_source'] = SURFACE_SHA
        report['surface_overlays'] = {name: hashlib.sha256(source.encode()).hexdigest()
                                      for name, source in SURFACE_FILES.items()}
    (work.parent/'tinyasr.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    shutil.rmtree(work)


if __name__ == '__main__':
    main()
