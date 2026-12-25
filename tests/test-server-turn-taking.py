#!/usr/bin/env python3
"""test-server-turn-taking.py — live: turn_detection "semantic_vad" on /v1/realtime (issue #764).

A scripted conversation from samples/jfk.wav: the user speaks, the agent answers, the
user says one short thing over it and then interrupts. SKIPs (exit 0) without
  CRISPASR_MODEL_EUPHON_VADR  Euphon VAD-R GGUF
  CRISPASR_MODEL              any ASR model, e.g. ggml-tiny.en.bin
CRISPASR_BINARY names the program if it is not in build/bin. Only the standard library.
"""
import array
import base64
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rt", os.path.join(HERE, "test-server-realtime-api.py"))
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)

SR = 16000


class Client:
    def __init__(self, port):
        self.sock, ok = rt.handshake(port)
        assert ok, "handshake failed"
        self.buf = b""
        self.created = self.read()

    def send(self, **msg):
        self.sock.sendall(rt.ws_frame(json.dumps(msg)))

    def read(self):
        def take(n):
            while len(self.buf) < n:
                chunk = self.sock.recv(65536)
                assert chunk, "connection closed"
                self.buf += chunk
            out, self.buf = self.buf[:n], self.buf[n:]
            return out
        self.sock.settimeout(120)
        n = take(2)[1] & 0x7F
        if n == 126:
            n = int.from_bytes(take(2), "big")
        elif n == 127:
            n = int.from_bytes(take(8), "big")
        return json.loads(take(n))

    def sync(self):
        """Everything the server had to say so far: it answers messages in order."""
        self.detect({"type": "marker"})
        out = []
        while not out or out[-1]["type"] != "error":
            out.append(self.read())
        return out[:-1]

    def detect(self, config):
        self.send(type="session.update", session={"turn_detection": config})

    def play(self, user, agent=None, chunk=1280):
        enc = lambda x: base64.b64encode(x.tobytes()).decode()
        for i in range(0, len(user), chunk):
            extra = {"agent_audio": enc(agent[i:i + chunk])} if agent else {}
            self.send(type="input_audio_buffer.append", audio=enc(user[i:i + chunk]), **extra)


def seconds(x, a, b):
    return x[int(a * SR):int(b * SR)]


def names(events):
    return [e.get("event") or e["type"].split(".")[-1] for e in events if not e["type"].endswith("delta")]


def main():
    vad, model = os.environ.get("CRISPASR_MODEL_EUPHON_VADR"), os.environ.get("CRISPASR_MODEL")
    binary = os.environ.get("CRISPASR_BINARY") or rt.find_binary()
    if not (vad and model and binary):
        print("SKIP: set CRISPASR_MODEL_EUPHON_VADR and CRISPASR_MODEL, and build crispasr")
        return 0
    w = wave.open(os.path.join(rt.ROOT, "samples/jfk.wav"))
    jfk = array.array("h", w.readframes(w.getnframes()))
    port = int(os.environ.get("CRISPASR_TEST_PORT", "11560"))
    log = open(os.devnull, "w") if os.environ.get("CRISPASR_TEST_SERVER_LOG") != "1" else None
    proc = subprocess.Popen([binary, "--server", "-m", model, "--host", "127.0.0.1", "--port", str(port), "--ws-port",
                             str(port + 1), "--vad", "-vm", vad, "-l", "en", "-t", "4"], stdout=log, stderr=log)
    try:
        for _ in range(240):
            try:
                c = Client(port + 2)
                break
            except OSError:
                assert proc.poll() is None, "the server ended"
                time.sleep(0.25)

        # The mode is the client's choice.
        assert c.created["turn_detection"] == "server_vad" and c.created["semantic_vad_available"], c.created
        c.send(type="session.update", model="whisper")  # as vLLM clients do: no answer
        c.detect({"type": "semantic_vad", "eagerness": "low", "bc_threshold": 0.99})
        got = c.sync()
        assert [e["type"] for e in got] == ["session.updated"], got
        assert got[0]["turn_detection"] == "semantic_vad" and got[0]["ignored"] == ["eagerness"], got

        # A turn with the agent silent. jfk.wav pauses in the sentence for 1 s.
        silence = array.array("h", bytes(2 * SR * 2))
        c.play(silence + seconds(jfk, 0, 11) + silence)
        got = c.sync()
        texts = [e["transcript"] for e in got if e["type"].endswith("completed")]
        n = names(got)
        print("user alone:   ", n, texts)
        assert n.count("speech_started") == n.count("speech_stopped") == len(texts) >= 1
        assert n.count("speech_started") < n.count("speech_start"), "every pause ended the turn"
        assert re.search("ask what you can do for your country", " ".join(texts), re.I), texts
        for a, b in zip(got, got[1:]):
            if a.get("event") == "end_of_turn":
                assert b["type"].endswith("speech_stopped") and b["audio_end_ms"] == a["at_ms"], (a, b)

        # The agent speaks (the clip backwards); the user says 0.5 s, later 3 s, over it.
        agent = array.array("h", reversed(jfk))
        user = array.array("h", bytes(2 * len(agent)))
        at, short = int(1.5 * SR), seconds(jfk, 3.3, 3.85)
        user[at:at + len(short)] = short
        at, long = int(5 * SR), seconds(jfk, 8, 11)
        user[at:at + len(long)] = long
        c.play(user, agent)
        c.play(silence)
        got = c.sync()
        n = names(got)
        texts = [e["transcript"] for e in got if e["type"].endswith("completed")]
        print("over the agent:", n, texts)
        i, j = n.index("user_backchannel"), n.index("barge_in")
        assert i < j and "speech_started" not in n[:j], "a short response opened a turn"
        assert n[j + 1] == "speech_started"
        assert re.search("country", " ".join(texts), re.I), texts  # with its beginning, from before the decision
        assert re.search("ask what you can", " ".join(texts), re.I), texts

        # The client's own commit; no second result for the silence after it.
        c.play(seconds(jfk, 8, 10.6))
        c.send(type="input_audio_buffer.commit")
        c.play(silence)
        n = names(c.sync())
        print("own commit:    ", n)
        assert n.count("completed") == 1 and n.index("completed") < n.index("speech_stopped"), n

        # Back to the other modes.
        c.detect({"type": "server_vad"})
        c.play(seconds(jfk, 8, 11) + silence)
        n = names(c.sync())
        print("server_vad:    ", n)
        assert n[0] == "updated" and n[1] == "speech_started" and n.count("completed") >= 1, n
        c.detect(None)
        c.play(seconds(jfk, 8, 11) + silence)
        c.send(type="input_audio_buffer.commit")
        n = names(c.sync())
        print("client commits:", n)
        assert n == ["updated", "completed"], n
        print("PASS")
        return 0
    finally:
        proc.kill()
        proc.wait()


if __name__ == "__main__":
    sys.exit(main())
