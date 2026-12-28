#!/usr/bin/env python3
"""Whole programs with a CPU switch off and on, in turns, on a runner whose CPU nobody has at hand (ARM, Apple).

Builds crispasr without a GPU (or takes --build), downloads the public models of the chosen cases and writes a table of
seconds. The results are times and whether text or samples stay the same; no text, audio or model is kept.

    gh workflow run heavy-cpu.yml -f script=tools/ci-heavy/cpu_switches_ab.py -f runner=ubuntu-24.04-arm -f pip=numpy
    python tools/ci-heavy/cpu_switches_ab.py --build build --models DIR --cases team-qwen3 --rounds 3
"""
import argparse
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CSTR = 'https://huggingface.co/cstr/%s/resolve/main/%s'
WHISPER = 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/'
FILES = {
    'qwen3.gguf': CSTR % ('qwen3-asr-0.6b-GGUF', 'qwen3-asr-0.6b-q4_k.gguf'),
    'parakeet.gguf': CSTR % ('parakeet-tdt-0.6b-v3-GGUF', 'parakeet-tdt-0.6b-v3-q4_k.gguf'),
    'piper.gguf': CSTR % ('piper-en_US-lessac-medium-GGUF', 'piper-en_US-lessac-medium-f16.gguf'),
    'kokoro.gguf': CSTR % ('kokoro-82m-GGUF', 'kokoro-82m-q8_0.gguf'),
    'kokoro-voice.gguf': CSTR % ('kokoro-voices-GGUF', 'kokoro-voice-af_heart.gguf'),
    'chatterbox-t3.gguf': CSTR % ('chatterbox-GGUF', 'chatterbox-v3-t3-q8_0.gguf'),
    'chatterbox-s3gen.gguf': CSTR % ('chatterbox-GGUF', 'chatterbox-v3-s3gen-q8_0.gguf'),
    'tiny.bin': WHISPER + 'ggml-tiny-q5_1.bin',
    'small.bin': WHISPER + 'ggml-small-q5_1.bin',
    'turbo.bin': WHISPER + 'ggml-large-v3-turbo-q5_0.bin',
}
TEXT = ('The museum opens at nine in the morning and closes late in the afternoon. Please bring your umbrella, '
        'because it will probably rain tonight.')
MODELS = {  # arguments; {name} is a file from above
    'qwen3': ['--backend', 'qwen3', '-m', '{qwen3.gguf}'],
    'parakeet': ['--backend', 'parakeet', '-m', '{parakeet.gguf}'],
    'whisper-tiny': ['-m', '{tiny.bin}', '-l', 'en'],
    'whisper-small': ['-m', '{small.bin}', '-l', 'en'],
    'whisper-turbo': ['-m', '{turbo.bin}', '-l', 'en'],
    'piper': ['--backend', 'piper', '-m', '{piper.gguf}', '--tts', TEXT],
    'kokoro': ['--backend', 'kokoro', '-m', '{kokoro.gguf}', '--voice', '{kokoro-voice.gguf}', '--tts', TEXT],
    'chatterbox': ['--backend', 'chatterbox', '-m', '{chatterbox-t3.gguf}', '--codec-model', '{chatterbox-s3gen.gguf}',
                   '-l', 'en', '--tts', TEXT],
}
CASES = {  # switch, model, on a busy machine too[, values, the first is what the others are compared with]
    'team-qwen3': ('GGML_CPU_TEAM', 'qwen3', True),
    'team-parakeet': ('GGML_CPU_TEAM', 'parakeet', True),
    'team-kokoro': ('GGML_CPU_TEAM', 'kokoro', True),
    'ahead-qwen3': ('GGML_CPU_PREFETCH', 'qwen3', False),
    'fast-piper': ('CRISPASR_FAST_CONV', 'piper', False),
    'fast-kokoro': ('CRISPASR_FAST_CONV', 'kokoro', False),
    'packed-chatterbox': ('CRISPASR_S3GEN_SIMDCONV', 'chatterbox', False),
    'q5-tiny': ('CRISPASR_WHISPER_Q5_AS_Q8', 'whisper-tiny', False),
    'q5-small': ('CRISPASR_WHISPER_Q5_AS_Q8', 'whisper-small', False),
    'q5-turbo': ('CRISPASR_WHISPER_Q5_AS_Q8', 'whisper-turbo', False),
}

# needs a ggml that knows GGML_CPU_SPIN_US (--ggml); 0 is the number of rounds of before
CASES.update({'spin-' + model: ('GGML_CPU_SPIN_US', model, True, ('0', '10', '30', '100', '300'))
              for model in ('qwen3', 'parakeet', 'kokoro')})
DEFAULT = [case for case in CASES if not case.startswith('spin-')]


def round_ns(scratch):
    """Nanoseconds of a round in which ggml's threads wait: a load and the CPU's hint for it."""
    source, program = scratch / 'round.c', scratch / 'round'
    source.write_text('''#include <stdatomic.h>
#include <stdio.h>
#include <time.h>
int main(void) {
    static atomic_int word;
    double best = 1e9;
    for (int k = 0; k < 50; k++) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int i = 0; i < 10000 && atomic_load_explicit(&word, memory_order_relaxed) == 0; i++) {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        clock_gettime(CLOCK_MONOTONIC, &b);
        double ns = ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / 10000;
        best = ns < best ? ns : best;
    }
    printf("%.2f", best);
}
''')
    subprocess.run(['cc', '-O2', source, '-o', program], check=True)
    return subprocess.run([program], check=True, capture_output=True, text=True).stdout


def build(directory):
    ninja = ['-G', 'Ninja'] if shutil.which('ninja') else []
    subprocess.run(['cmake', '-S', ROOT, '-B', directory, *ninja, '-DCMAKE_BUILD_TYPE=Release', '-DGGML_METAL=OFF',
                    '-DCRISPASR_BUILD_TESTS=OFF', '-DCRISPASR_BUILD_SERVER=OFF'], check=True)
    subprocess.run(['cmake', '--build', directory, '--target', 'crispasr-cli', '--parallel', str(os.cpu_count())],
                   check=True)


def fetch(name, directory):
    path = directory / name
    if not path.exists():
        part = path.with_suffix('.part')
        with urllib.request.urlopen(FILES[name]) as source, open(part, 'wb') as target:
            shutil.copyfileobj(source, target, 1 << 20)
        part.rename(path)
    return str(path)


def cpu_name():
    if platform.system() == 'Darwin':
        return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
    try:
        lines = subprocess.run(['lscpu'], capture_output=True, text=True).stdout.splitlines()
        return next(line.split(':')[1].strip() for line in lines if line.startswith('Model name'))
    except (OSError, StopIteration):
        return platform.machine()


def difference(a, b):
    """What two outputs differ in, as a few words."""
    if isinstance(a, str):
        words = [re.findall(r"[\w']+", text.lower()) for text in (a, b)]
        return 'same text' if words[0] == words[1] else 'text differs (%d and %d words)' % tuple(map(len, words))
    if len(a) != len(b):
        return 'length %d and %d samples' % (len(a), len(b))
    most = int(np.abs(a.astype(np.int32) - b).max()) if len(a) else 0
    return 'same samples' if most == 0 else 'up to %d of 32768' % most


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cases', default=','.join(DEFAULT), help='comma-separated, default all but spin-*')
    parser.add_argument('--rounds', type=int, default=7)
    parser.add_argument('--threads', type=int, default=min(4, os.cpu_count() or 4))
    parser.add_argument('--build', type=Path, help='an existing build directory')
    parser.add_argument('--models', type=Path, help='where the models are or go')
    parser.add_argument('--ggml', help='branch or commit of CrispStrobe/ggml to build with')
    args = parser.parse_args()
    cases = args.cases.split(',')
    unknown = [c for c in cases if c not in CASES]
    if unknown:
        parser.error('unknown cases: ' + ', '.join(unknown))

    scratch = Path(os.environ.get('HEAVY_SCRATCH') or tempfile.mkdtemp())
    models = args.models or scratch / 'models'
    models.mkdir(parents=True, exist_ok=True)
    directory = args.build or scratch / 'build'
    if args.ggml:
        for command in (['fetch', '--depth=1', 'https://github.com/CrispStrobe/ggml.git', args.ggml],
                        ['checkout', '--detach', 'FETCH_HEAD']):
            subprocess.run(['git', '-C', ROOT / 'ggml', *command], check=True)
    if not args.build:
        build(directory)
    program = directory / 'bin' / 'crispasr'

    # 33 s of speech: the sample three times
    speech = scratch / 'speech.wav'
    with wave.open(str(ROOT / 'samples' / 'jfk.wav')) as source, wave.open(str(speech), 'wb') as target:
        target.setparams(source.getparams())
        target.writeframes(source.readframes(source.getnframes()) * 3)

    def run(model, switch, value):
        command = [re.sub(r'^\{(.*)\}$', lambda m: fetch(m[1], models), a) for a in MODELS[model]]
        wav = scratch / 'out.wav'
        tts = '--tts' in command
        command += ['--tts-output', str(wav), '--seed', '3'] if tts else ['-f', str(speech), '-np', '-nt']
        start = time.time()
        done = subprocess.run([program, *command, '-t', str(args.threads), '-ng'],
                              env={**os.environ, switch: value}, capture_output=True, text=True, timeout=900)
        seconds = time.time() - start
        if done.returncode != 0:
            sys.exit('%s with %s=%s failed:\n%s' % (model, switch, value, done.stderr[-3000:]))
        if not tts:
            return seconds, done.stdout
        with wave.open(str(wav)) as f:
            return seconds, np.frombuffer(f.readframes(f.getnframes()), np.int16)

    rows = ['# CPU switches off and on', '', '%s, %d cores, %d threads, commit %s, %d rounds in turns, median (fastest) in s'
            % (cpu_name(), os.cpu_count(), args.threads, os.environ.get('GITHUB_SHA', 'local')[:9], args.rounds), '',
            '| switch | model | machine | A | B | A / B | output |', '|---|---|---|---:|---:|---:|---|',
            'A round of waiting takes %s ns. A is 0 and B 1, or as given.' % round_ns(scratch)]
    rows.insert(2, rows.pop())
    print('\n'.join(rows), flush=True)
    for case in cases:
        switch, model, busy_too, *values = CASES[case]
        values = values[0] if values else ('0', '1')
        run(model, switch, values[1])  # into the page cache
        for busy in ([False, True] if busy_too else [False]):
            other = subprocess.Popen([sys.executable, '-c', 'while True: pass']) if busy else None
            times, output = {v: [] for v in values}, {}
            try:
                for i in range(args.rounds):
                    for value in values[::1 if i % 2 else -1]:
                        seconds, output[value] = run(model, switch, value)
                        times[value].append(seconds)
            finally:
                if other:
                    other.kill()
                    other.wait()
            median = {v: statistics.median(t) for v, t in times.items()}
            first = values[0]
            for value in values[1:]:
                name = switch if values == ('0', '1') else '%s=%s against %s' % (switch, value, first)
                rows.append('| `%s` | %s | %s | %.2f (%.2f) | %.2f (%.2f) | %.2f | %s |' % (
                    name, model, 'one core busy' if busy else 'quiet', median[first], min(times[first]), median[value],
                    min(times[value]), median[first] / median[value], difference(output[first], output[value])))
                print(rows[-1], flush=True)
            if os.environ.get('HEAVY_OUT'):
                Path(os.environ['HEAVY_OUT'], 'summary.md').write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
