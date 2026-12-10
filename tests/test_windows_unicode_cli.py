#!/usr/bin/env python3
"""#651: crispasr.exe must open a non-ASCII input path and write its outputs next to it.

Runs after tests/test_windows_unicode_inference.py, which downloads the pinned model to
%USERPROFILE%/crispasr-592-ascii and hard-links it under a non-ASCII directory. Transcribes
the same WAV from an ASCII and a Chinese path (model path also non-ASCII in the second run),
with -otxt and the default output name, and requires both runs to succeed with identical text.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

MODEL_NAME = "parakeet-tdt-0.6b-ja-q8_0.gguf"


def run(exe, model, wav, out_dir):
    cmd = [str(exe), "--backend", "parakeet", "-m", str(model), "-f", str(wav), "-otxt", "-t", "2"]
    proc = subprocess.run(cmd, capture_output=True, timeout=600)
    err = proc.stderr.decode("utf-8", "replace")
    print(f"$ {' '.join(cmd)}\nrc={proc.returncode}\n{err[-1500:]}", flush=True)
    if "input file not found" in err:
        raise RuntimeError(f"#651 regression: input file not found for {wav}")
    if proc.returncode != 0:
        raise RuntimeError(f"crispasr failed (rc={proc.returncode}) for {wav}")
    txts = sorted(p for p in out_dir.iterdir() if p.suffix == ".txt")
    if len(txts) != 1:
        raise RuntimeError(f"expected one .txt output in {out_dir}, found {[p.name for p in txts]}")
    text = txts[0].read_text(encoding="utf-8").strip()
    if not text:
        raise RuntimeError(f"empty transcript in {txts[0]}")
    return txts[0], text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--wav", required=True, type=Path)
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("requires Windows")
    exe = args.exe.resolve(strict=True)
    profile = Path(os.environ["USERPROFILE"])
    model_ascii = (profile / "crispasr-592-ascii" / MODEL_NAME).resolve(strict=True)
    model_unicode = (profile / "模型" / MODEL_NAME).resolve(strict=True)

    ascii_dir = profile / "crispasr-651-ascii"
    unicode_dir = profile / "中文测试"  # 中文测试
    for d in (ascii_dir, unicode_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
    wav_ascii = ascii_dir / "input.wav"
    wav_unicode = unicode_dir / "中文名.wav"  # 中文名.wav, as in the issue
    shutil.copyfile(args.wav, wav_ascii)
    shutil.copyfile(args.wav, wav_unicode)

    _, text_ascii = run(exe, model_ascii, wav_ascii, ascii_dir)
    out_unicode, text_unicode = run(exe, model_unicode, wav_unicode, unicode_dir)
    if not out_unicode.name.startswith("中文名"):
        raise RuntimeError(f"output not named after the input: {out_unicode.name}")
    if text_ascii != text_unicode:
        raise RuntimeError(f"transcripts differ:\n  ascii:   {text_ascii!r}\n  unicode: {text_unicode!r}")
    print(f"PASS: non-ASCII input/model/output paths, identical transcript ({len(text_unicode)} chars)")


if __name__ == "__main__":
    main()
