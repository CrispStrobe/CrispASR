#!/usr/bin/env python3
"""test-cli-turns.py — `crispasr --turns`, turn-taking on the command line (issue #764).

    test-cli-turns.py path/to/crispasr

Wrong usage is checked without a model. With CRISPASR_MODEL_EUPHON_VADR (an Euphon VAD-R
GGUF) also a scripted conversation from samples/jfk.wav, SKIPped otherwise. Only the
standard library.
"""
import array
import json
import os
import subprocess
import sys
import tempfile
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JFK = os.path.join(ROOT, "samples", "jfk.wav")
SR = 16000


def run(*args, code=0):
    r = subprocess.run([sys.argv[1], "--turns", *args], capture_output=True, text=True, timeout=120)
    assert r.returncode == code, (args, r.returncode, r.stdout, r.stderr)
    return r


def write(path, *channels):
    with wave.open(path, "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(array.array("h", [s for frame in zip(*channels) for s in frame]).tobytes())


def events(*args):
    return [json.loads(line) for line in run("--turns-format", "json", *args).stdout.splitlines()]


def main():
    assert "-f" in run(code=2).stderr
    assert "text or json" in run("-f", JFK, "--turns-format", "xml", code=1).stderr
    assert "Euphon" in run("-f", JFK, "-vm", "silero", code=1).stderr
    run("-f", JFK, "-vm", "missing-euphon-vad-r.gguf", code=11)
    print("PASS usage errors")

    model = os.environ.get("CRISPASR_MODEL_EUPHON_VADR")
    if not model:
        print("SKIP conversation: CRISPASR_MODEL_EUPHON_VADR is not set")
        return
    with wave.open(JFK) as w:
        jfk = array.array("h", w.readframes(w.getnframes())).tolist()

    def cut(a, b):
        return jfk[int(a * SR):int(b * SR)]

    def silence(s):
        return [0] * int(s * SR)

    # The user asks (0.5 to 2.8 s), the agent answers (4.5 to 9.5 s) and is interrupted.
    user = silence(0.5) + cut(0, 2.3) + silence(6) + cut(3.2, 11) + silence(5)
    agent = silence(4.5) + cut(3, 8)
    agent += [0] * (len(user) - len(agent))
    m = ("-vm", model)
    with tempfile.TemporaryDirectory() as tmp:
        stereo, mono = os.path.join(tmp, "stereo.wav"), os.path.join(tmp, "mono.wav")
        write(stereo, user, agent)
        write(mono, user)

        both = events(*m, "-f", stereo)
        types = [e["type"] for e in both]
        assert types[:3] == ["speech_start", "speech_end", "end_of_turn"], types
        end = both[2]
        assert 2.5 < end["at"] < 3.0 and end["at"] < end["time"] < 4.5, end
        assert not end["by_timeout"] and 0.3 < end["probability"] <= 1, end
        assert "user_backchannel" in types or "barge_in" in types, types

        # One channel: nobody to interrupt or to respond to.
        alone = events(*m, "-f", mono)
        assert not {"user_backchannel", "barge_in"} & {e["type"] for e in alone}, alone

        text = run(*m, "-f", stereo).stdout.splitlines()
        assert len(text) == len(both)
        assert text[2].split("\t")[:3] == ["%.2f" % end["time"], "end_of_turn", "%.2f" % end["at"]], text[2]

        # Times stay those of the file, and every file starts a new conversation.
        late = events(*m, "-f", stereo, "-ot", "400")
        assert abs(late[0]["at"] - both[0]["at"]) < 0.1, late[0]
        two = events(*m, "-f", stereo, "-f", stereo)
        assert two == [{"file": stereo}] + both + [{"file": stereo}] + both

        # Never sure enough: only the length of the silence ends the turn.
        slow = events(*m, "-f", stereo, "--turns-set", "eot_threshold=1.1")
        slow_end = next(e for e in slow if e["type"] == "end_of_turn")
        assert slow_end["by_timeout"] and slow_end["time"] > end["time"], slow_end
        for bad in ("nope=1", "eot_threshold", "eot_threshold=x"):
            assert bad in run(*m, "-f", stereo, "--turns-set", bad, code=1).stderr
        broken = os.path.join(tmp, "broken.wav")
        with open(broken, "w") as f:
            f.write("not audio")
        run(*m, "-f", broken, code=20)
    print("PASS conversation: %d events" % len(both))


if __name__ == "__main__":
    main()
