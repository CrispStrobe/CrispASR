"""tools/tts_asr_roundtrip.py must notice bad speech: run it against a program that plays both models."""

import os
import stat
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(ROOT, "tools", "tts_asr_roundtrip.py")

# Writes the text into the wav as samples and reads it back. MODE is set per variant.
FAKE = r'''#!%s
import os, sys, wave
a = sys.argv
mode = os.environ.get("MODE", "")
if "--tts" in a:
    text = a[a.index("--tts") + 1]
    if mode == "crash":
        sys.exit(3)
    if mode == "silent":
        text = ""
    if mode == "cut":
        text = " ".join(text.split()[:-3])
    data = text.encode("utf-16-le")
    with wave.open(a[a.index("--tts-output") + 1], "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(24000), f.writeframes(data)
else:
    assert not mode, "the recognizer must not run with the variant's environment"
    with wave.open(a[a.index("-f") + 1], "rb") as f:
        print("(Speaker 1)", f.readframes(f.getnframes()).decode("utf-16-le").upper() + "!")
''' % sys.executable


def tool(fake, *args):
    cmd = [sys.executable, TOOL, "--crispasr", fake, "--backend", "x", *args]
    env = {k: v for k, v in os.environ.items() if k != "MODE"}
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8")
    return p.returncode, p.stdout + p.stderr


def main():
    with tempfile.TemporaryDirectory() as tmp:
        fake = os.path.join(tmp, "fake")
        with open(fake, "w") as f:
            f.write(FAKE)
        os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
        for want, args in [
            (0, []),
            (0, ["--lang", "ja"]),
            (1, ["--variant", "bad:MODE=silent"]),
            (1, ["--variant", "bad:MODE=cut"]),
            (1, ["--variant", "bad:MODE=cut", "--lang", "zh", "--text", "今天 天气 很好 我们 散步"]),
            # within --max-error, but worse than the baseline
            (1, ["--max-error", "1", "--variant", "old:", "--variant", "new:MODE=cut"]),
            (0, ["--max-error", "1", "--variant", "old:MODE=cut", "--variant", "new:"]),
            (2, ["--variant", "bad:MODE=crash"]),
        ]:
            got, log = tool(fake, *args)
            assert got == want, f"{args}: exit {got}, expected {want}\n{log}"
    print("ok")


if __name__ == "__main__":
    main()
