#!/usr/bin/env python3
"""Compare native Original START/END logits and intervals to captured outputs.

The pinned PCM, CTC path, log probabilities and hidden states are captured
upstream; no native encoder or tokenizer is executed by this particular gate.
END is tested both with frozen reference STARTs and with native predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from issue813_native_probe import diff, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "reference", "gguf", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.reference / "reference.json").read_text())
    audio_hash = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    if (report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report
            or report["duration"] > 30 or audio_hash != report["audio_sha256"]):
        raise ValueError("use a complete, matching single-window Original CPU reference")
    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("expected finite mono 16 kHz audio")
    with np.load(args.reference / "stage_arrays.npz", allow_pickle=False) as arrays:
        logp = selected(report, arrays, "functional.encode", "output.0")
        hidden = selected(report, arrays, "functional.encode", "output.1")[:len(logp)]
        offsets = selected(report, arrays, "aligner.head", "output.0")
        activity = selected(report, arrays, "aligner.head", "output.1")
        end = selected(report, arrays, "aligner.end_head", "output")
    tok = report["tokenization"]
    ids, cuts, first, blank = (tok[k] for k in ("ids", "word_spans", "first_content", "blank"))
    spans = report["coarse_token_path"]
    nwords = len(cuts)
    if not (0 < nwords <= 64 and len(report["words"]) == nwords and offsets.shape == (nwords, 33)
            and activity.shape == (nwords, 49) and end.shape == (nwords, 61)):
        raise ValueError("expected one complete captured local-head batch")
    frozen = [(w["refined_start"], w["ctc_end"]) for w in report["words"]]
    refined = np.asarray([a for a, _ in frozen], dtype=np.float64)
    ends = np.asarray([w["end"] for w in report["words"]], dtype=np.float64)
    intervals = np.asarray([[w["start"], w["end"]] for w in report["words"]], dtype=np.float64)
    fields = {
        "start_offsets": ("start_offsets.f32", offsets, "<f4", 0.01, 0.08),
        "start_activity": ("start_activity.f32", activity, "<f4", 0.01, 0.08),
        "start_refined_seconds": ("refined_starts.f64", refined, "<f8", 0.0005, 0.002),
        "end_conditioned_logits": ("end_source.f32", end, "<f4", 0.01, 0.08),
        "end_conditioned_seconds": ("end_source_times.f64", ends, "<f8", 0.0005, 0.002),
        "native_head_intervals_seconds": ("intervals.f64", intervals, "<f8", 0.0005, 0.002),
    }
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)

        def write(name, array):
            path = temp / name
            np.ascontiguousarray(array, dtype="<f4").tofile(path)
            return str(path)

        spec = temp / "spec.txt"
        with spec.open("w") as f:
            print(*logp.shape, blank, len(ids), nwords, file=f)
            print(*ids, file=f)
            for (begin, end_cut), i in zip(cuts, first):
                print(begin, end_cut, i, file=f)
            for a, b in spans:
                print(a, b, file=f)
            for a, b in frozen:
                print(format(a, ".17g"), format(b, ".17g"), file=f)
        subprocess.run([str(args.probe.resolve()), str(args.gguf.resolve()), write("audio.f32", audio), str(spec),
                        write("logp.f32", logp), write("hidden.f32", hidden), str(temp)], check=True)
        measured = {}
        for name, (filename, expected, dtype, mae_limit, max_limit) in fields.items():
            actual = np.fromfile(temp / filename, dtype=dtype).reshape(expected.shape)
            stats = diff(actual, expected)
            stats.update(mae_limit=mae_limit, max_limit=max_limit,
                         passes=stats["mae"] <= mae_limit and stats["max_abs"] <= max_limit)
            measured[name] = stats
            print(name, stats)
        native = np.fromfile(temp / "intervals.f64", dtype="<f8").reshape(intervals.shape)
        nonoverlap = bool((native[:, 0] >= 0).all() and (native[:, 0] < native[:, 1]).all()
                          and (native[:, 1] <= len(audio) / 16000).all()
                          and (native[:-1, 1] <= native[1:, 0]).all())
    receipt = {"schema": 1, "revision": report["revision"], "wheel_sha256": report["wheel_sha256"],
               "audio_sha256": audio_hash,
               "scope": "native Original START/END heads and repair using captured upstream CTC path and acoustic states",
               "measurements": measured, "positive_nonoverlapping_bounded_intervals": nonoverlap}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    if not nonoverlap or not all(v["passes"] for v in measured.values()):
        raise SystemExit("native Original local-head/reference parity gate failed")


if __name__ == "__main__":
    main()
