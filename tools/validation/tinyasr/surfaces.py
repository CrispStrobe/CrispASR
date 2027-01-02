"""Exercise the TinyASR backend through the stock CLI, HTTP and Python Session."""
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave


BEAM_SIZE = 4


def check(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp(ms, separator):
    hours, remainder = divmod(ms, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    seconds, millis = divmod(remainder, 1000)
    return f'{hours:02}:{minutes:02}:{seconds:02}{separator}{millis:03}'


def check_subtitles(path, segments):
    # No -ml or --split-on-punct. The CLI displays each nonempty segment
    # verbatim and writes JSON offsets in milliseconds, at 10 ms resolution.
    cues = []
    for segment in segments:
        if not segment['text']:
            continue
        start, end = segment['offsets']['from'], segment['offsets']['to']
        check(all(type(t) is int and t % 10 == 0 for t in (start, end)) and 0 <= start <= end,
              f'Invalid CLI offsets {start!r}..{end!r}')
        cues.append((start, end, segment.get('speaker', '') + segment['text']))
    check(cues, 'No CLI cues to validate')
    for ext, header, separator in [('.srt', '', ','), ('.vtt', 'WEBVTT\n\n', '.')]:
        actual = path.with_suffix(ext).read_text(encoding='utf-8')
        check(actual.startswith(header), f'Missing {ext} header')
        pos = len(header)
        for i, (start, end, text) in enumerate(cues, 1):
            number = f'{i}\n' if ext == '.srt' else ''
            times = f'{timestamp(start, separator)} --> {timestamp(end, separator)}'
            cue = f'{number}{times}\n{text}\n\n'
            check(actual.startswith(cue, pos), f'{ext} cue {i} differs from CLI JSON at {times}')
            pos += len(cue)
        check(pos == len(actual), f'Unexpected trailing {ext} content')
    return len(cues)


def session_word_timings(segments):
    words = []
    for segment in segments:
        for word in segment.words:
            check(word.start is not None and word.end is not None, f'Session word lacks timing: {word.text!r}')
            words.append((word.text, round(word.start * 100), round(word.end * 100)))
    check(words, 'Session lost word timings')
    return words


def check_cli_words(segments, expected):
    words = [word for segment in segments for word in segment.get('words', [])]
    check(words and len(words) == len(expected), f'CLI has {len(words)} timed words; Session has {len(expected)}')
    for i, (word, session_word) in enumerate(zip(words, expected), 1):
        start, end = word['t0'], word['t1']
        check(type(start) is int and type(end) is int and 0 <= start <= end, f'Invalid CLI word {i} times')
        check((word['text'], start, end) == session_word, f'CLI word {i} text or timing differs from Session')
        check(word['offsets'] == {'from': start * 10, 'to': end * 10}, f'Invalid CLI word {i} millisecond offsets')


def request(base, wav, language, streaming=False):
    boundary = b'tinyasr-validation-boundary'
    body = (b'--'+boundary+b'\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
            b'Content-Type: audio/wav\r\n\r\n'+wav+b'\r\n--'+boundary+
            b'\r\nContent-Disposition: form-data; name="language"\r\n\r\n'+language.encode()+
            b'\r\n--'+boundary+b'\r\nContent-Disposition: form-data; name="beam_size"\r\n\r\n'+str(BEAM_SIZE).encode()+
            b'\r\n--'+boundary+b'\r\nContent-Disposition: form-data; name="stream"\r\n\r\n'+
            (b'true' if streaming else b'false')+b'\r\n--'+boundary+b'--\r\n')
    req = urllib.request.Request(base+'/v1/audio/transcriptions', data=body,
                                 headers={'Content-Type': 'multipart/form-data; boundary='+boundary.decode()})
    return urllib.request.urlopen(req, timeout=60)


def check_cli(cli, model, wave_path, lang, expected, expected_words):
    # Fresh paths prevent a failed export from passing on a previous run's file.
    result_path = wave_path.parent / 'tinyasr-cli-out'
    with tempfile.TemporaryDirectory(dir=wave_path.parent) as output:
        fresh = Path(output) / result_path.name
        subprocess.run([cli, '-m', model, '-l', lang, '-f', wave_path, '-ng', '-t', '2',
                        '-bs', str(BEAM_SIZE), '-ojf', '-osrt', '-ovtt', '-of', fresh],
                       check=True, timeout=60, stdout=subprocess.DEVNULL)
        result = json.loads(fresh.with_suffix('.json').read_text(encoding='utf-8'))
        segments = result['transcription']
        text = ' '.join(s['text'].strip() for s in segments)
        check(text == expected, f'CLI text {text!r}')
        check_cli_words(segments, expected_words)
        subtitle_cues = check_subtitles(fresh, segments)
        for ext in ('.json', '.srt', '.vtt'):
            fresh.with_suffix(ext).replace(result_path.with_suffix(ext))
        return subtitle_cues


def reserve_trace(directory):
    """Claim a trace directory before either live session starts."""
    for surface in ('session', 'http'):
        for extension in ('json', 'f32'):
            if any(directory.glob(f'{surface}-*.{extension}')):
                raise FileExistsError('Existing TinyASR provider data, use a fresh trace directory')
    target = directory / 'surfaces.json'
    with target.open('x', encoding='utf-8') as stream:
        json.dump({'status': 'incomplete'}, stream)
    return target


def check_http_stream(response, live, partials, evidence, trace=None):
    check(response.headers.get_content_type() == 'text/event-stream', 'HTTP did not stream')
    done = 0
    streamed = ''
    events = []
    for line in response:
        if not line.startswith(b'data: '):
            continue
        payload = line[6:].strip()
        if payload == b'[DONE]':
            done += 1
            continue
        check(not done, 'HTTP sent text after completion')
        event = json.loads(payload)
        streamed = event['text'] if event.get('replace') else streamed + event['text']
        events.append(event)
    check(done == 1 and len(events) > 1, 'HTTP did not produce live updates and one completion')
    result = {'session': {'text': live, 'partials': partials},
              'http': {'text': streamed, 'events': events, 'done': done}}
    if trace is not None:
        trace.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if streamed != live:
        evidence.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        raise ValueError(f'HTTP streaming final text {streamed!r} differs from Session {live!r}')
    return len(events)


def main():
    import numpy as np
    from crispasr import Session

    cli, lib, model, wave_path = map(Path, sys.argv[1:5])
    lang = sys.argv[5]
    expected = sys.argv[6]
    evidence = wave_path.parent / 'tinyasr-live-mismatch.json'
    trace_dir = os.environ.get('CRISPASR_TINYASR_TRACE_DIR')
    trace = None
    server_env = None
    if trace_dir:
        trace = reserve_trace(Path(trace_dir))
        os.environ['CRISPASR_TINYASR_TRACE_SURFACE'] = 'session'
        server_env = dict(os.environ, CRISPASR_TINYASR_TRACE_SURFACE='http')
    evidence.unlink(missing_ok=True)
    with wave.open(str(wave_path)) as stream:
        pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32)/32768
    with Session(str(model), lib_path=str(lib), n_threads=2, use_gpu=False) as session:
        check(session.backend == 'tinyasr', 'Session misdetected model')
        session.set_beam_size(BEAM_SIZE)
        segments = session.transcribe(pcm, language=lang)
        text = ' '.join(s.text.strip() for s in segments)
        check(text == expected, f'Session text {text!r}')
        check(all(s.end >= s.start for s in segments), 'Session times')
        expected_words = session_word_timings(segments)
        with session.stream_open(language=lang) as native:
            partials = 0
            for pos in range(0, len(pcm), 1600):
                partials += native.feed(pcm[pos:pos+1600]) > 0
            native.flush()
            live = native.get_text()['text']
            check(partials > 0 and live, 'No Session streaming output')

    subtitle_cues = check_cli(cli, model, wave_path, lang, expected, expected_words)

    with contextlib.closing(socket.socket()) as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [cli, '--server', '--no-warmup', '--port', str(port), '-ng', '-t', '2', '-m', model]
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, env=server_env)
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
        try:
            with request(base, wave_path.read_bytes(), 'invalid'):
                raise ValueError('HTTP accepted unsupported language')
        except urllib.error.HTTPError as error:
            check(error.code == 400, f'Expected HTTP 400, got {error.code}')
        with request(base, wave_path.read_bytes(), lang, streaming=True) as response:
            chunks = check_http_stream(response, live, partials, evidence, trace)
    finally:
        server.terminate()
        server.wait(timeout=10)
    print(json.dumps(dict(cli=True, session=True, http=True, stream=live, partials=partials,
                          http_stream_chunks=chunks, subtitle_cues=subtitle_cues, beam_size=BEAM_SIZE,
                          timed_words=len(expected_words)), ensure_ascii=False))


if __name__ == '__main__':
    main()
