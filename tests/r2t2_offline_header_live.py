#!/usr/bin/env python3
"""Check offline automatic decoding with the published R2T2 Q4_K model."""

import argparse
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave


ROOT = Path(__file__).resolve().parents[1]
RETRY = "retrying incomplete R2T2 language header"


def write_control(path, samples):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, default=ROOT / "samples")
    parser.add_argument("--device", choices=("cpu", "metal", "cuda", "vulkan"), required=True)
    args = parser.parse_args()
    cli, model = (str(path.resolve(strict=True)) for path in (args.cli, args.model))
    device_args = ["-ng"] if args.device == "cpu" else ["--gpu-backend", args.device]

    with tempfile.TemporaryDirectory() as output:
        root = Path(output)
        silence = root / "silence.wav"
        noise = root / "noise.wav"
        write_control(silence, [0] * 48000)
        rng = random.Random(445)
        write_control(noise, [rng.randrange(-8192, 8192) for _ in range(48000)])

        cases = [
            ("jfk-auto", args.samples / "jfk.wav", "auto", 1, "fellow americans", True),
            ("jfk-explicit", args.samples / "jfk.wav", "en", 1, "fellow americans", False),
            ("mandarin-auto", args.samples / "paraformer_zh.wav", "auto", 1, "绝对正义", False),
            ("silence", silence, "auto", 1, "", False),
            ("noise", noise, "auto", 1, "", False),
        ]
        # Exercise the unchanged beam path on a GPU. The CPU beam decoder
        # replays full hypotheses and is much slower than the greedy cases.
        if args.device != "cpu":
            cases.append(("jfk-beam", args.samples / "jfk.wav", "auto", 3, "fellow americans", False))
        for name, audio, lang, beam, phrase, expect_retry in cases:
            stem = root / name
            result = subprocess.run(
                [cli, *device_args, "--backend", "confucius4-r2t2", "-m", model, "-f",
                 str(audio.resolve(strict=True)), "-l", lang, "--lid-backend", "off",
                 "-bs", str(beam), "-t", "2", "-nt", "-otxt", "-of", str(stem)],
                capture_output=True, text=True, timeout=600,
            )
            assert result.returncode == 0, result.stderr[-3000:]
            transcript = stem.with_suffix(".txt").read_text(encoding="utf-8").strip()
            if phrase:
                assert phrase in transcript.casefold(), (name, transcript)
            else:
                assert not transcript, (name, transcript)
            assert (RETRY in result.stderr) == expect_retry, (name, result.stderr[-3000:])
            print(f"{args.device} {name} PASS", flush=True)


if __name__ == "__main__":
    main()
