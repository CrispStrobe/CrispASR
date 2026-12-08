#!/usr/bin/env python3
"""#634: real Kokoro voice switching through one HTTP server.

Requires a built crispasr CLI and two Kokoro voice GGUFs. No third-party
Python dependencies. Use CRISPASR_MODELS_DIR (or CRISPASR_MODELS), and
optionally CRISPASR_KOKORO_MODEL, CRISPASR_KOKORO_VOICE_A/B, CRISPASR_BIN.
Returns 77 when the required assets are unavailable.
"""
import array
import itertools
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]


def pcm_samples(data):
    assert len(data) >= 4800 and len(data) % 2 == 0, "missing or truncated PCM"
    samples = array.array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    assert max(map(abs, samples)) > 100, "silent PCM"
    return samples


def distance(a, b):
    # Compare sample amplitudes, including duration differences. Same-voice
    # renders need not be bit-identical (e.g. response watermarking).
    delta = scale = 0
    for x, y in itertools.zip_longest(a, b, fillvalue=0):
        delta += abs(x - y)
        scale += max(abs(x), abs(y))
    return delta / max(1, scale)


def main():
    models = Path(os.environ.get("CRISPASR_MODELS_DIR",
                                os.environ.get("CRISPASR_MODELS",
                                               str(Path.home() / ".cache/crispasr"))))
    model = Path(os.environ.get("CRISPASR_KOKORO_MODEL", str(models / "kokoro-82m-q8_0.gguf")))
    voice_a = Path(os.environ.get("CRISPASR_KOKORO_VOICE_A",
                                  str(models / "kokoro-voice-af_heart.gguf")))
    voice_b = Path(os.environ.get("CRISPASR_KOKORO_VOICE_B",
                                  str(models / "kokoro-voice-ef_dora.gguf")))
    candidates = [os.environ.get("CRISPASR_BIN"),
                  ROOT / "build/bin/crispasr",
                  ROOT / "build/bin/Release/crispasr.exe",
                  ROOT / "build-ninja-compile/bin/crispasr",
                  ROOT / "bin/crispasr"]
    binary = next((Path(p).resolve() for p in candidates if p and Path(p).is_file()
                   and os.access(p, os.X_OK)), None)
    if not binary or not all(p.is_file() for p in (model, voice_a, voice_b)):
        print("SKIP: need crispasr, Kokoro backbone and two voice packs")
        return 77
    assert voice_a.stem != voice_b.stem, "test requires distinct voice names"

    with tempfile.TemporaryDirectory(prefix="kokoro-634-") as tmp:
        tmp = Path(tmp)
        voices = tmp / "voices"
        voices.mkdir()
        a_path = voices / voice_a.name
        b_path = voices / voice_b.name
        shutil.copyfile(voice_a, a_path)
        shutil.copyfile(voice_b, b_path)
        (voices / "broken-634.gguf").write_bytes(b"not a GGUF")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        def speech(voice=None, stream=False):
            body = {"input": "Hello world.", "phonemes": "həlˈO wˈɜɹld",
                    "response_format": "pcm", "stream": stream}
            if voice is not None:
                body["voice"] = voice
            req = urllib.request.Request(base + "/v1/audio/speech",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as res:
                assert res.status == 200 and res.headers.get_content_type() == "audio/pcm"
                return pcm_samples(res.read())

        def expect_failure(voice):
            try:
                speech(voice)
            except urllib.error.HTTPError as exc:
                assert exc.code in (400, 404, 500), (voice, exc.code, exc.read())
            else:
                raise AssertionError(f"{voice}: synthesized using stale voice")

        log_path = tmp / "server.log"
        with log_path.open("wb") as log:
            proc = subprocess.Popen(
                [str(binary), "--server", "--backend", "kokoro", "-m", str(model.resolve()),
                 "-l", "en", "-t", "1", "--no-gpu", "--voice", str(a_path),
                 "--voice-dir", str(voices), "--host", "127.0.0.1", "--port", str(port)],
                stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"server exited with {proc.returncode}")
                    try:
                        with urllib.request.urlopen(base + "/health", timeout=2) as res:
                            if res.status == 200:
                                break
                    except OSError:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("server not ready")

                with urllib.request.urlopen(base + "/v1/voices", timeout=10) as res:
                    names = {v["name"] for v in json.load(res)["voices"]}
                assert {a_path.stem, b_path.stem} <= names, names

                a1 = speech(a_path.stem)
                b = speech(b_path.stem)
                a2 = speech(a_path.stem)
                expect_failure("broken-634")
                expect_failure("missing-634")
                # The server startup voice must be restored after an explicit B.
                b2 = speech(b_path.stem)
                default = speech()
                within = max(distance(a1, a2), distance(a1, default), distance(b, b2))
                between = distance(a1, b)
                print(f"within-voice distance={within:.4f}, between-voice distance={between:.4f}")
                assert between > max(0.10, 3 * within), "voice change not reflected in PCM"
                print("PASS: named A/B/A, invalid/missing packs, recovery and default")
            except Exception:
                print(log_path.read_text(encoding="utf-8", errors="replace")[-12000:],
                      file=sys.stderr)
                raise
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
