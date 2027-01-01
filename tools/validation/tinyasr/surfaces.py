"""Exercise the TinyASR backend through the stock CLI, HTTP and Python Session."""
import contextlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave

import numpy as np
from crispasr import Session


def check(condition, message):
    if not condition:
        raise ValueError(message)


def request(base, wav, language, streaming=False):
    boundary = b'tinyasr-validation-boundary'
    body = (b'--'+boundary+b'\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
            b'Content-Type: audio/wav\r\n\r\n'+wav+b'\r\n--'+boundary+
            b'\r\nContent-Disposition: form-data; name="language"\r\n\r\n'+language.encode()+
            b'\r\n--'+boundary+b'\r\nContent-Disposition: form-data; name="stream"\r\n\r\n'+
            (b'true' if streaming else b'false')+b'\r\n--'+boundary+b'--\r\n')
    req = urllib.request.Request(base+'/v1/audio/transcriptions', data=body,
                                 headers={'Content-Type': 'multipart/form-data; boundary='+boundary.decode()})
    return urllib.request.urlopen(req, timeout=60)


def main():
    cli, lib, model, wave_path = map(Path, sys.argv[1:5])
    lang = sys.argv[5]
    expected = sys.argv[6]
    with wave.open(str(wave_path)) as stream:
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32)/32768
    with Session(str(model), lib_path=str(lib), n_threads=2, use_gpu=False) as session:
        check(session.backend == 'tinyasr', 'Session misdetected model')
        session.set_beam_size(4)
        segments = session.transcribe(pcm, language=lang)
        text = ' '.join(s.text.strip() for s in segments)
        check(text == expected, f'Session text {text!r}')
        check(all(s.end >= s.start for s in segments), 'Session times')
        check(any(s.words for s in segments), 'Session lost word timings')
        with session.stream_open(language=lang) as native:
            partials = 0
            for pos in range(0, len(pcm), 1600):
                partials += native.feed(pcm[pos:pos+1600]) > 0
            native.flush()
            live = native.get_text()['text']
            check(partials > 0 and live, 'No Session streaming output')

    result_path = wave_path.parent/'tinyasr-cli-out'
    subprocess.run([cli, '-m', model, '-l', lang, '-f', wave_path, '-ng', '-t', '2',
                    '-ojf', '-of', result_path], check=True, timeout=60, stdout=subprocess.DEVNULL)
    result = json.loads(result_path.with_suffix('.json').read_text())
    text = ' '.join(s['text'].strip() for s in result['transcription'])
    check(text == expected, f'CLI text {text!r}')

    with contextlib.closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [cli, '--server', '--no-warmup', '--port', str(port), '-ng', '-t', '2', '-m', model]
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    base = f'http://127.0.0.1:{port}'
    try:
        for _ in range(90):
            check(server.poll() is None, 'Server exited')
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=1):
                    break
            except OSError:
                time.sleep(0.5)
        with request(base, wave_path.read_bytes(), lang) as response:
            check(json.load(response)['text'].strip() == expected, 'HTTP changed the transcript')
        chunks = 0
        with request(base, wave_path.read_bytes(), lang, streaming=True) as response:
            check(response.headers.get_content_type() == 'text/event-stream', 'HTTP did not stream')
            done = 0
            streamed = ''
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                payload = line[6:].strip()
                if payload == b'[DONE]':
                    done += 1
                    continue
                check(not done, 'HTTP sent text after completion')
                event = json.loads(payload)
                streamed = event['text'] if event.get('replace') else streamed+event['text']
                chunks += 1
            check(done == 1 and chunks > 1, 'HTTP did not produce live updates and one completion')
            check(streamed == live, f'HTTP streaming final text {streamed!r} differs from Session {live!r}')
        try:
            with request(base, wave_path.read_bytes(), 'invalid'):
                raise ValueError('HTTP accepted unsupported language')
        except urllib.error.HTTPError as error:
            check(error.code == 400, f'Expected HTTP 400, got {error.code}')
    finally:
        server.terminate()
        server.wait(timeout=10)
    print(json.dumps(dict(cli=True, session=True, http=True, stream=live, partials=partials, http_stream_chunks=chunks), ensure_ascii=False))


if __name__ == '__main__':
    main()
