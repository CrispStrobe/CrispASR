#!/usr/bin/env python3
"""Bounded #615 real CPU HTTP acceptance; no publication or GPU claims."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import time
import urllib.request
import wave

ROOT = Path(__file__).resolve().parents[2]
PINS = [
    ('cstr/parakeet-tdt-0.6b-v3-GGUF', 'dff69b0e675921ffd5a6133f5fbe2aac690d3ec3',
     'parakeet-tdt-0.6b-v3-q4_k.gguf', 417894912,
     'addef407ab841eef45739e78920fd8c00e63f78eaa823c490e600e0ab58080a1'),
    ('nvidia/Nemotron-3-Diarization', '52a432672732425e4c19765b9fec9b5810e6f4ba',
     'Nemotron-3-Diarization.q8_0.gguf', 107012128,
     '08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1'),
]


def require(value, message):
    if not value:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def cancelled_phase(log, expected):
    phases = re.findall(r'client disconnected, stopping transcription \(([^)]+)\)', log)
    require(phases == [expected], f'Expected one {expected!r} cancellation, got {phases}')
    require(backend_entered(log), 'Cancellation did not follow actual backend entry')
    require('sortformer global pass' not in log, 'Cancelled request entered diarization')
    require('crispasr-server: transcribed ' not in log, 'Cancelled request completed normally')
    return phases[0]


def backend_entered(log):
    return bool(re.search(r'parakeet: (?:mel OK|chunk @|mel chunk @)', log))


def ctest_passed_count(log):
    # CTest versions differ: newer ones omit the redundant zero-failure clause.
    match = re.search(r'^100% tests passed(?:, 0 tests failed)? out of ([1-9][0-9]*)\s*$', log, re.MULTILINE)
    require(match, 'No #617 CTest actually passed')
    return int(match[1])


def multipart(audio, fields):
    boundary = 'crispasr-615-bounded-fixture'
    data = bytearray()
    for key, value in fields.items():
        data.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    data.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="fixture.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode())
    data.extend(audio)
    data.extend(f'\r\n--{boundary}--\r\n'.encode())
    return bytes(data), 'multipart/form-data; boundary=' + boundary


def main():
    require(os.environ.get('GITHUB_ACTIONS') == 'true', 'Hosted CPU job only; never run models/builds locally')
    out = Path(os.environ['HEAVY_OUT'])
    scratch = Path(os.environ['HEAVY_SCRATCH']) / 'server-disconnect'
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=False)
    receipt = {'complete': False, 'cpu_only': True, 'cuda_proof': False, 'cases': [],
               'source': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'source_hashes': {p: sha(ROOT / p) for p in (
                   'examples/cli/crispasr_server.cpp', 'examples/cli/crispasr_backend_parakeet.cpp',
                   'src/parakeet.cpp', 'src/parakeet_orchestrate.cpp', 'tests/test-issue-617-speaker-labels.cpp')},
               'scope': 'One CPU server worker; repeated public JFK; default internal slice and imported boundaries. Not the reporter two-hour/two-worker input, instantaneous abort, WER, memory-reclamation or performance proof.'}

    def save():
        (out / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')

    def run(args, label, timeout=3600):
        with (out / (label + '.log')).open('w') as f:
            r = subprocess.run(list(map(str, args)), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        require(r.returncode == 0, f'{label} failed rc={r.returncode}; see retained log')

    proc = None
    try:
        save()
        bd = scratch / 'build'
        run(['cmake', '-S', ROOT, '-B', bd, '-DCMAKE_BUILD_TYPE=Release', '-DGGML_NATIVE=OFF',
             '-DGGML_CUDA=OFF', '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF', '-DGGML_BLAS=OFF',
             '-DBUILD_SHARED_LIBS=OFF', '-DCRISPASR_BUILD_SERVER=ON', '-DCRISPASR_BUILD_TESTS=ON',
             '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'], 'configure')
        run(['cmake', '--build', bd, '--target', 'crispasr-cli', 'test-issue-617-speaker-labels', '-j2'], 'build', 5400)
        run(['ctest', '--test-dir', bd, '-L', 'issue-617', '--output-on-failure'], 'speaker-labels', 90)
        receipt['speaker_labels_ctest_count'] = ctest_passed_count((out / 'speaker-labels.log').read_text())
        receipt['speaker_labels_ctest'] = 'PASS'
        cli = bd / 'bin/crispasr'
        receipt['cli_sha256'] = sha(cli)
        receipt['ggml_source'] = subprocess.check_output(['git', '-C', str(ROOT / 'ggml'), 'rev-parse', 'HEAD'], text=True).strip()
        run(['ldd', cli], 'native-dependencies', 30)
        receipt['models'] = []
        paths = []
        from huggingface_hub import hf_hub_download
        for repo, rev, file, size, digest in PINS:
            path = Path(hf_hub_download(repo, file, revision=rev, cache_dir=scratch / 'hf'))
            require(path.stat().st_size == size and sha(path) == digest, f'Exact model bytes mismatch: {file}')
            paths.append(path)
            receipt['models'].append({'repo': repo, 'revision': rev, 'file': file, 'bytes': size, 'sha256': digest})
            save()
        source = ROOT / 'samples/jfk.wav'
        with wave.open(str(source)) as f:
            require((f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000), 'Unexpected JFK PCM format')
            pcm = f.readframes(f.getnframes())

        def audio(repeats):
            data = io.BytesIO()
            with wave.open(data, 'wb') as f:
                f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000)
                f.writeframes(pcm * repeats)
            return data.getvalue()

        short, long = audio(1), audio(8)
        receipt['audio'] = {'source_sha256': sha(source), 'repeat_count': 8,
                            'long_sha256': hashlib.sha256(long).hexdigest(), 'long_seconds': len(pcm) * 8 / 32000}
        port = 18165
        url = f'http://127.0.0.1:{port}'
        server_log = out / 'server.log'
        def tail(offset):
            return server_log.read_bytes()[offset:].decode('utf-8', errors='replace')

        log = server_log.open('w')
        proc = subprocess.Popen([str(cli), '--server', '--backend', 'parakeet', '-m', str(paths[0]),
                                 '--diarize-model', str(paths[1]), '--host', '127.0.0.1', '--port', str(port),
                                 '--server-workers', '1', '-t', '4', '--no-gpu', '-l', 'en'],
                                stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, CRISPASR_PARAKEET_DEBUG='1'))

        def wait(predicate, label, seconds=240):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                require(proc.poll() is None, f'Server exited rc={proc.returncode}')
                if predicate():
                    return
                time.sleep(.05)
            raise RuntimeError(f'Timed out waiting for {label}')

        def progress():
            with urllib.request.urlopen(url + '/progress', timeout=3) as f:
                return json.load(f)

        def healthy():
            try:
                return not progress()['busy']
            except OSError:
                return False

        wait(healthy, 'server ready', 300)
        fields = {'response_format': 'verbose_json', 'language': 'en', 'diarize': 'true', 'diarize_method': 'sortformer'}

        def positive(label):
            offset = server_log.stat().st_size
            body, content_type = multipart(short, fields)
            req = urllib.request.Request(url + '/v1/audio/transcriptions', data=body, headers={'Content-Type': content_type})
            with urllib.request.urlopen(req, timeout=240) as f:
                result = json.load(f)
            (out / (label + '.json')).write_text(json.dumps(result, indent=2) + '\n')
            require(result.get('text', '').strip() and result.get('segments'), 'Empty successful transcription')
            require('sortformer global pass' in tail(offset), 'Positive control never executed Sortformer')
            require(any(s.get('speaker') for s in result['segments']), 'Missing structured speaker data')
            require(not progress()['busy'], 'Server remained busy after response')
            receipt['cases'].append({'name': label, 'passed': True, 'actual_sortformer': True, 'worker_reused': True})
            save()

        positive('connected-control')
        for label, imported, expected in [('disconnect-default-internal-slice', False, 'before diarization'),
                                           ('disconnect-imported-slices', True, 'between slices')]:
            offset = server_log.stat().st_size
            form = dict(fields)
            if imported:
                n = len(pcm) // 2
                form['vad_import'] = json.dumps({'crispasr_vad': {'version': 1, 'sample_rate': 16000,
                    'slices': [{'start': i * n, 'end': (i + 1) * n, 't0_cs': i * n // 160,
                                't1_cs': (i + 1) * n // 160} for i in range(8)]}})
            body, content_type = multipart(long, form)
            with socket.create_connection(('127.0.0.1', port), timeout=15) as sock:
                request = (f'POST /v1/audio/transcriptions HTTP/1.1\r\nHost: localhost\r\nContent-Type: {content_type}\r\nContent-Length: {len(body)}\r\n\r\n').encode()
                sock.sendall(request + body)
                wait(lambda: progress()['busy'] and backend_entered(tail(offset)), 'actual backend entry')
                started = time.monotonic()
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
            wait(lambda: 'client disconnected, stopping transcription' in tail(offset)
                 and not progress()['busy'], 'cancellation and idle')
            excerpt = tail(offset)
            (out / (label + '.log')).write_text(excerpt)
            receipt['cases'].append({'name': label, 'passed': True, 'phase': cancelled_phase(excerpt, expected),
                                     'disconnect_to_idle_seconds': time.monotonic() - started,
                                     'actual_backend_entered': True, 'diarization_skipped': True})
            save()
            positive(label + '-worker-reuse')
        receipt['complete'] = True
        save()
        (out / 'summary.md').write_text('# CPU server cancellation acceptance\n\nFive real HTTP cases passed; #617 CTest passed. See result.json for exact source/inputs/scope. No GPU or performance claim.\n')
    except BaseException as e:
        receipt['error'] = type(e).__name__ + ': ' + str(e)
        save()
        raise
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=10)


if __name__ == '__main__':
    main()
