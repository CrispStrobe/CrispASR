#!/usr/bin/env python3
"""Check actual Original CPU dispatch through the existing C ABI and CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "reference", "gguf", "hybrid-gguf", "probe", "cli", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.reference / "reference.json").read_text())
    audio_hash = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    if (report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report
            or report["duration"] > 30 or audio_hash != report["audio_sha256"]):
        raise ValueError("use a complete, matching single-window Original CPU reference")
    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("expected finite 16 kHz mono PCM")
    units = report["units"]
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        pcm, text, output = temp / "audio.f32", temp / "words.hex", temp / "abi.txt"
        # Deliberately misleading names: GGUF architecture must win over the
        # historical Qwen filename heuristic for both source and companion.
        model = temp / "qwen3-forced-aligner.gguf"
        model.symlink_to(args.gguf.resolve())
        companion = temp / "forced-aligner-companion.gguf"
        companion.symlink_to(args.hybrid_gguf.resolve())
        np.ascontiguousarray(audio, dtype="<f4").tofile(pcm)
        text.write_text("".join(unit.encode("utf-8").hex() + "\n" for unit in units), encoding="ascii")
        subprocess.run([str(args.probe.resolve()), str(model), str(companion), str(pcm), str(text), str(output)],
                       check=True)
        abi = []
        for line in output.read_text(encoding="ascii").splitlines():
            word, start, end = line.split()
            abi.append((bytes.fromhex(word).decode("utf-8"), int(start) / 100, int(end) / 100))

        cli_output = temp / "cli.json"
        command = [str(args.cli.resolve()), "--align-only", "-am", str(model), "-f", str(args.audio.resolve()),
                   "--ref-text", " ".join(units), "--align-granularity", "word", "--align-format", "json",
                   "--align-output", str(cli_output), "-t", "4"]
        subprocess.run(command, check=True)
        cli = json.loads(cli_output.read_text(encoding="utf-8"))
        # A companion must fail without writing a purported alignment.
        cli_output.unlink()
        command[command.index("-am") + 1] = str(companion)
        rejected = subprocess.run(command, check=False)
        companion_rejected = rejected.returncode != 0 and not cli_output.exists()

    expected = [(word["word"], word["start"], word["end"]) for word in report["words"]]
    normalized = [(word["word"], word["start"], word["end"]) for word in cli]
    exact = {"original_words": [v[0] for v in abi] == units == [v[0] for v in expected],
             "cli_equals_abi": normalized == abi,
             "no_character_predictions": all(not word.get("characters") for word in cli),
             "companion_rejected": companion_rejected}
    if not abi or len(abi) != len(expected):
        raise ValueError("unexpected ABI word count")
    intervals = np.asarray([v[1:] for v in abi])
    reference = np.asarray([v[1:] for v in expected])
    error = np.abs(intervals - reference)
    physical = bool((intervals[:, 0] >= 0).all() and (intervals[:, 1] <= len(audio) / 16000).all()
                    and (intervals[:, 0] < intervals[:, 1]).all()
                    and (intervals[:-1, 1] <= intervals[1:, 0]).all())
    # Existing native endpoint tolerance (2 ms) + nearest grid (5 ms);
    # non-grid clip ends may be clamped by less than one centisecond.
    limit = 0.0071 if len(audio) % 160 == 0 else 0.0121
    receipt = {"schema": 1, "revision": report["revision"], "wheel_sha256": report["wheel_sha256"],
               "audio_sha256": audio_hash, "scope": "opt-in Original CPU C ABI and CLI, centisecond grid",
               "words": len(abi), "exact_matches": exact, "physical_intervals": physical,
               "abi_offset_cache_thread_grouping_and_invalid_controls": True,
               "endpoint_mae_seconds": float(error.mean()), "endpoint_max_abs_seconds": float(error.max()),
               "max_limit_seconds": limit}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    if not all(exact.values()) or not physical or error.max() > limit:
        raise SystemExit("Original shared dispatch reference gate failed")


if __name__ == "__main__":
    main()
