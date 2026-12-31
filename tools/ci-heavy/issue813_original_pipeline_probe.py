#!/usr/bin/env python3
"""Compare the complete native Original CPU pipeline with pinned captures.

Only 16 kHz PCM, explicit source units and the verified GGUF are passed to
the native executable. Upstream IDs, CTC paths, acoustic states and final
intervals are strictly expected values, never native inputs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from issue813_native_probe import diff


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
    units = report["units"]
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        pcm = temp / "audio.f32"
        text = temp / "units.hex"
        output = temp / "alignment.txt"
        np.ascontiguousarray(audio, dtype="<f4").tofile(pcm)
        text.write_text("".join(unit.encode("utf-8").hex() + "\n" for unit in units), encoding="ascii")
        subprocess.run([str(args.probe.resolve()), str(args.gguf.resolve()), str(pcm), str(text), str(output)],
                       check=True)
        lines = output.read_text(encoding="ascii").splitlines()
    frames, blank, n_tokens, n_words, unicode_version = lines[0].split()
    frames, blank, n_tokens, n_words = map(int, (frames, blank, n_tokens, n_words))
    if n_words != len(units) or n_tokens <= 0 or len(lines) != 1 + n_tokens + n_words:
        raise ValueError("invalid native pipeline result lengths")
    token_path = [list(map(int, row.split())) for row in lines[1:1 + n_tokens]]
    ids = [row[0] for row in token_path]
    spans = [row[1:] for row in token_path]
    cuts, first, intervals, coarse, refined, repaired, original = [], [], [], [], [], [], []
    for row in lines[1 + n_tokens:]:
        a, b, i, start, end, ctc_start, ctc_end, refined_start, flag, word, cleaned = row.split()
        cuts.append([int(a), int(b)])
        first.append(int(i))
        intervals.append([float(start), float(end)])
        coarse.append([float(ctc_start), float(ctc_end)])
        refined.append(float(refined_start))
        if flag not in ("0", "1") or not bytes.fromhex(cleaned).decode("utf-8"):
            raise ValueError("invalid native repair flag or cleaned unit")
        repaired.append(flag == "1")
        original.append(bytes.fromhex(word).decode("utf-8"))
    tok = report["tokenization"]
    source_words = report["words"]
    # CTC shape is read from captured metadata only, not the arrays.
    shapes = [o["shape"] for event in report["events"] if event["name"] == "functional.encode"
              for o in event["outputs"] if o["output"] == "output.0"]
    if len(shapes) != 1:
        raise ValueError("expected one upstream encoded CTC tensor")
    exact = {
        "ctc_frames": frames == shapes[0][0],
        "blank_and_ids": blank == tok["blank"] and ids == tok["ids"],
        "word_cuts": cuts == tok["word_spans"] and first == tok["first_content"],
        "token_path": spans == report["coarse_token_path"],
        "original_text": original == units == [w["word"] for w in source_words],
        "repaired_flags": repaired == [w["repaired"] for w in source_words],
    }
    measured = {}
    for name, actual, expected, mae_limit, max_limit in (
        ("coarse_seconds", coarse, [[w["ctc_start"], w["ctc_end"]] for w in source_words], 1e-12, 1e-12),
        ("refined_starts_seconds", refined, [w["refined_start"] for w in source_words], 0.0005, 0.002),
        ("final_intervals_seconds", intervals, [[w["start"], w["end"]] for w in source_words], 0.0005, 0.002),
    ):
        stats = diff(np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64))
        stats.update(mae_limit=mae_limit, max_limit=max_limit,
                     passes=stats["mae"] <= mae_limit and stats["max_abs"] <= max_limit)
        measured[name] = stats
        print(name, stats)
    native = np.asarray(intervals, dtype=np.float64)
    nonoverlap = bool((native[:, 0] >= 0).all() and (native[:, 0] < native[:, 1]).all()
                      and (native[:, 1] <= len(audio) / 16000).all()
                      and (native[:-1, 1] <= native[1:, 0]).all())
    receipt = {"schema": 1, "revision": report["revision"], "wheel_sha256": report["wheel_sha256"],
               "audio_sha256": audio_hash,
               "scope": "complete native Original CPU from PCM and text: tokenizer, acoustic, coarse CTC, START/END and repair",
               "head_batch_size": 7, "native_unicode": unicode_version, "ctc_frames": frames,
               "tokens": n_tokens, "words": n_words, "exact_matches": exact,
               "measurements": measured, "positive_nonoverlapping_bounded_intervals": nonoverlap}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print("exact", exact, "valid_intervals", nonoverlap)
    if not nonoverlap or not all(exact.values()) or not all(v["passes"] for v in measured.values()):
        raise SystemExit("complete native Original pipeline/reference parity gate failed")


if __name__ == "__main__":
    main()
