#!/usr/bin/env python3
"""Check actual Original or explicit Hybrid F32 CPU dispatch through the C ABI and CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "reference", "gguf", "hybrid-gguf", "probe", "cli", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--hybrid-reference", type=Path, help="qualified joined Python F32 diagnostic receipt")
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
    hybrid = args.hybrid_reference is not None
    if hybrid:
        source = json.loads(args.hybrid_reference.read_text())
        if (source["revision"] != report["revision"] or source["wheel_sha256"] != report["wheel_sha256"]
                or source["audio_sha256"] != audio_hash or source["expected_units"] != units
                or source["original_gguf_sha256"] != sha256(args.gguf)
                or source["hybrid_gguf_sha256"] != sha256(args.hybrid_gguf)
                or not source["physical_intervals"] or not all(source["exact"].values())
                or not all(v["passes"] for v in source["measurements"].values())):
            raise ValueError("use a qualified matching pinned Python F32 diagnostic receipt")
        expected_intervals = source["expected_final_intervals_seconds"]
        if len(expected_intervals) != len(units) or any(len(row) != 2 for row in expected_intervals):
            raise ValueError("invalid pinned Hybrid F32 intervals")
        expected = [(unit, *interval) for unit, interval in zip(units, expected_intervals)]
    else:
        expected = [(word["word"], word["start"], word["end"]) for word in report["words"]]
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
        probe_command = [str(args.probe.resolve()), str(model), str(companion), str(pcm), str(text), str(output)]
        if hybrid:
            import gguf
            invalid = temp / "invalid-companion.gguf"
            writer = gguf.GGUFWriter(str(invalid), "nemotron-fa-hybrid-reference")
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            probe_command += ["hybrid-f32", str(invalid)]
        subprocess.run(probe_command, check=True)
        abi = []
        for line in output.read_text(encoding="ascii").splitlines():
            word, start, end = line.split()
            abi.append((bytes.fromhex(word).decode("utf-8"), int(start) / 100, int(end) / 100))

        cli_output = temp / "cli.json"
        command = [str(args.cli.resolve()), "--align-only", "-am", str(model), "-f", str(args.audio.resolve()),
                   "--ref-text", " ".join(units), "--align-granularity", "word", "--align-format", "json",
                   "--align-output", str(cli_output), "-t", "4"]
        if hybrid:
            command += ["--nemotron-hybrid-f32", str(companion)]
        subprocess.run(command, check=True)
        cli = json.loads(cli_output.read_text(encoding="utf-8"))
        # A companion must fail without writing a purported alignment.
        cli_output.unlink()
        def rejected(command):
            result = subprocess.run(command, check=False)
            return result.returncode != 0 and not cli_output.exists()

        swapped = command.copy()
        swapped[swapped.index("-am") + 1] = str(companion)
        companion_rejected = rejected(swapped)
        extra = {}
        if hybrid:
            wrong = command.copy()
            wrong[wrong.index("--nemotron-hybrid-f32") + 1] = str(model)
            malformed = command.copy()
            malformed[malformed.index("--nemotron-hybrid-f32") + 1] = str(invalid)
            auto = command.copy()
            auto[auto.index("-am") + 1] = "auto"
            extra = {"wrong_companion_rejected": rejected(wrong),
                     "metadata_only_companion_rejected": rejected(malformed),
                     "ultra_conflict_rejected": rejected(command + ["--ultra-head", str(companion)]),
                     "non_align_only_rejected": rejected([v for v in command if v != "--align-only"]),
                     "auto_original_rejected": rejected(auto),
                     "missing_companion_rejected": rejected(command[:-1])}


    normalized = [(word["word"], word["start"], word["end"]) for word in cli]
    exact = {"original_words": [v[0] for v in abi] == units == [v[0] for v in expected],
             "cli_equals_abi": normalized == abi,
             "no_character_predictions": all(not word.get("characters") for word in cli),
             "companion_rejected": companion_rejected, **extra}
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
               "audio_sha256": audio_hash, "scope": ("explicit Hybrid F32 CPU diagnostic C ABI and CLI, centisecond grid"
                                                       if hybrid else "opt-in Original CPU C ABI and CLI, centisecond grid"),
               "words": len(abi), "exact_matches": exact, "physical_intervals": physical,
               "abi_offset_cache_thread_grouping_and_invalid_controls": True,
               "endpoint_mae_seconds": float(error.mean()), "endpoint_max_abs_seconds": float(error.max()),
               "max_limit_seconds": limit}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    if not all(exact.values()) or not physical or error.max() > limit:
        raise SystemExit("Nemotron shared dispatch reference gate failed")


if __name__ == "__main__":
    main()
