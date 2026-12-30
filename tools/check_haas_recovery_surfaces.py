#!/usr/bin/env python3
"""MIT license. Local CPU CLI/HTTP/Session comparison; no downloads or CI jobs.

Use the same 16 kHz mono PCM16 WAVs with each model. Raw results and timings
are retained; agreement is a routing check, not an ASR accuracy score.
"""
import argparse
import array
import ctypes as C
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import wave


class OpenParams(C.Structure):
    _fields_ = [(k, C.c_int) for k in (
        "abi_version", "n_threads", "use_gpu", "verbosity", "flash_attn", "n_gpu_layers"
    )] + [("reserved", C.c_int * 6)]


def session_results(library, model, audio, repair):
    lib = C.CDLL(str(library))
    def bind(name, args, result):
        fn = getattr(lib, "crispasr_session_" + name)
        fn.argtypes, fn.restype = args, result
        return fn
    open_session = bind("open_with_params", [C.c_char_p, C.c_char_p, C.POINTER(OpenParams)], C.c_void_p)
    close = bind("close", [C.c_void_p], None)
    transcribe = bind("transcribe", [C.c_void_p, C.POINTER(C.c_float), C.c_int], C.c_void_p)
    count = bind("result_n_segments", [C.c_void_p], C.c_int)
    text = bind("result_segment_text", [C.c_void_p, C.c_int], C.c_char_p)
    free = bind("result_free", [C.c_void_p], None)
    handle = open_session(os.fsencode(model), b"parakeet", C.byref(OpenParams(2, 4, 0, 0, 1, 0)))
    if not handle:
        raise RuntimeError("Session model load failed")
    rows = []
    try:
        for path in audio:
            with wave.open(str(path), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("Expected 16 kHz mono PCM16 WAV")
                samples = array.array("h", wav.readframes(wav.getnframes()))
            if sys.byteorder != "little":
                samples.byteswap()
            pcm = (C.c_float * len(samples))(*(x / 32768 for x in samples))
            start = time.monotonic()
            result = transcribe(handle, pcm, len(pcm))
            if not result:
                raise RuntimeError("Session transcription failed")
            try:
                rows.append(dict(surface="session", audio=path.name, repair=repair,
                                 seconds=time.monotonic() - start,
                                 text="".join(text(result, i).decode() for i in range(count(result)))))
            finally:
                free(result)
    finally:
        close(handle)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "library", "model", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--audio", type=Path, nargs="+", required=True)
    args = p.parse_args()
    for key in list(os.environ):
        if key.startswith(("CRISPASR_HAAS_", "CRISPASR_PARAKEET_", "CRISPASR_TDT_", "CRISPASR_GAP_FILL", "CRISPASR_VAD_")):
            del os.environ[key]
    os.environ.update(CRISPASR_HAAS_MODE="verbatim", CRISPASR_GAP_FILL_MIN_CS="200",
                      CRISPASR_GAP_FILL_MIN_CONF="0.85", CRISPASR_SESSION_UNIFIED_DISPATCH="1")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    cli, library, model = (getattr(args, k).resolve() for k in ("cli", "library", "model"))
    audio = [x.resolve() for x in args.audio]
    # These requests stay on loopback even when the shell has an HTTP proxy.
    local_http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = [str(cli), "--backend", "parakeet", "-m", str(model), "-ng", "-t", "4", "-l", "ja"]
    for repair in (False, True):
        os.environ["CRISPASR_GAP_FILL"] = "1" if repair else "0"
        for index, path in enumerate(audio):
            prefix = args.out / f"cli-{index}-{int(repair)}"
            start = time.monotonic()
            run = subprocess.run(base + ["-f", str(path), "-ojf", "--output-srt", "--split-on-punct", "-of", str(prefix)],
                                 capture_output=True, timeout=1800)
            prefix.with_suffix(".log").write_bytes(run.stdout + run.stderr)
            run.check_returncode()
            result = json.loads(prefix.with_suffix(".json").read_text())
            rows.append(dict(surface="cli", audio=path.name, repair=repair, seconds=time.monotonic() - start,
                             text="".join(x["text"] for x in result["transcription"])))
        rows.extend(session_results(library, model, audio, repair))
        (args.out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log = (args.out / f"server-{int(repair)}.log").open("wb")
        server = subprocess.Popen(base + ["--server", "--host", "127.0.0.1", "--port", str(port)],
                                  stdout=log, stderr=subprocess.STDOUT)
        origin = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 120
            while True:
                try:
                    with local_http.open(origin + "/health", timeout=2):
                        break
                except OSError:
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("HTTP server did not start")
                    time.sleep(.2)
            for index, path in enumerate(audio):
                boundary = "crispasr-local-recovery-check"
                body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input.wav"\r\n'
                        'Content-Type: audio/wav\r\n\r\n').encode() + path.read_bytes()
                body += f"\r\n--{boundary}--\r\n".encode()
                request = urllib.request.Request(origin + "/inference", body,
                    {"Content-Type": "multipart/form-data; boundary=" + boundary})
                start = time.monotonic()
                with local_http.open(request, timeout=1800) as response:
                    raw = response.read()
                (args.out / f"server-{index}-{int(repair)}.json").write_bytes(raw)
                result = json.loads(raw)
                rows.append(dict(surface="server", audio=path.name, repair=repair, seconds=time.monotonic() - start,
                                 text=result["text"]))
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            log.close()
        (args.out / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    comparisons = []
    for path in audio:
        for repair in (False, True):
            group = [r for r in rows if r["audio"] == path.name and r["repair"] == repair]
            # Surface formatting may insert spaces between Japanese cues.
            texts = {"".join(r["text"].split()) for r in group}
            comparisons.append(dict(audio=path.name, repair=repair,
                                    surfaces=len(group), whitespace_normalized_match=len(texts) == 1))
    (args.out / "comparisons.json").write_text(json.dumps(comparisons, indent=2))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if not all(r["surfaces"] == 3 and r["whitespace_normalized_match"] for r in comparisons):
        raise SystemExit("Surface text mismatch; inspect results.json and raw outputs")


if __name__ == "__main__":
    main()
