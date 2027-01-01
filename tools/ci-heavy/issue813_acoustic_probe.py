#!/usr/bin/env python3
"""Gate the native GGUF acoustic base against actual pinned Original CPU captures."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf

from issue813_native_probe import diff, selected
from issue813_tokenizer_probe import native_tokenize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gguf", "audio", "reference", "acoustic-probe", "coarse-probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tokenizer-probe", type=Path,
                        help="require native SentencePiece IDs/cuts, rather than supplied reference IDs")
    args = parser.parse_args()
    report = json.loads((args.reference / "reference.json").read_text())
    if (report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report
            or report["duration"] > 30 or report["audio_sha256"] != hashlib.sha256(args.audio.read_bytes()).hexdigest()):
        raise ValueError("use a complete, matching single-window Original CPU reference")
    # The stage observer emits time-major matrices, while certain upstream
    # module outputs are [1,C,T]. Compare complete arrays, not samples.
    stages = {"enc.pre_encode": ("aligner.model.encoder.pre_encode", "output.0", "btc")}
    stages.update({f"enc.layers.{i}": (f"aligner.model.encoder.layers.{i}", "output", "btc") for i in range(32)})
    stages.update({
        "enc.final": ("aligner.model.encoder", "output.0", "bct"),
        "adapter.upsample": ("aligner.model.ctc.upsample", "output", "bct"),
        "adapter.block.layers.0": ("aligner.model.ctc.transformer.layers.0", "output", "btc"),
        "adapter.block.layers.1": ("aligner.model.ctc.transformer.layers.1", "output", "btc"),
        "adapter.block.final": ("aligner.model.ctc.transformer", "output.0", "bct"),
        "adapter.ctc": ("aligner.model.ctc", "output", "btc"),
        "hidden": ("functional.encode", "output.1", "tc"),
        "log_probs": ("functional.encode", "output.0", "tc"),
    })
    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("expected 16 kHz mono reference audio")
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        binary = temp / "audio.f32"
        np.ascontiguousarray(audio, dtype="<f4").tofile(binary)
        subprocess.run([str(args.acoustic_probe.resolve()), str(args.gguf.resolve()), str(binary), str(temp)], check=True)
        measured = {}
        stage_files = {}
        with np.load(args.reference / "stage_arrays.npz", allow_pickle=False) as arrays:
            for line in (temp / "stages.tsv").read_text().splitlines():
                name, index, rows, width, filename = line.split("\t")
                if name not in stages or index != "0" or name in measured:
                    raise ValueError(f"unexpected native stage: {name}/{index}")
                module, output, layout = stages[name]
                expected = selected(report, arrays, module, output)
                if layout != "tc":
                    expected = expected[0]
                    if layout == "bct":
                        expected = expected.T
                path = temp / filename
                stage_files[name] = path
                actual = np.fromfile(path, dtype="<f4").reshape(int(rows), int(width))
                stats = diff(actual, expected)
                # Residual states span several orders of magnitude in the
                # deepest layers, so gate relative to complete tensor energy
                # and peak, with a tighter absolute gate on CTC log-probs.
                error = actual.astype(np.float64) - expected
                rms = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
                stats["relative_rms"] = float(np.sqrt(np.mean(error ** 2))) / max(rms, 1e-6)
                stats["relative_peak"] = stats["max_abs"] / max(float(np.max(np.abs(expected))), 1e-6)
                stats["passes"] = stats["relative_rms"] <= 0.003 and stats["relative_peak"] <= 0.003
                if name in ("log_probs", "adapter.ctc"):
                    stats["passes"] = stats["passes"] and stats["mae"] <= 0.015 and stats["max_abs"] <= 0.15
                    stats["argmax_match"] = int(np.sum(actual.argmax(-1) == expected.argmax(-1)))
                    stats["argmax_total"] = len(expected)
                measured[name] = stats
                print(name, stats)
        if set(measured) != set(stages):
            raise ValueError(f"missing stages: {set(stages) - set(measured)}")
        tokenization = report["tokenization"]
        ids, cuts, first = (tokenization[k] for k in ("ids", "word_spans", "first_content"))
        native_text = None
        if args.tokenizer_probe:
            native_text = native_tokenize(args.tokenizer_probe, args.gguf, report["units"], temp)
            if native_text is None or any(native_text[k] != tokenization[k]
                                          for k in ("blank", "ids", "word_spans", "first_content")):
                raise ValueError("native SentencePiece IDs or unit cuts differ from pinned capture")
            # Consume native text IDs and cuts in the CTC probe, not the
            # upstream arrays (which are used strictly as expected values).
            ids, cuts, first = (native_text[k] for k in ("ids", "word_spans", "first_content"))
        paths = report["coarse_token_path"]
        expected_words = [[paths[i][0], paths[end - 1][1]] for (_, end), i in zip(cuts, first)]
        if expected_words != [[round(w["ctc_start"] / .04), round(w["ctc_end"] / .04)] for w in report["words"]]:
            raise ValueError("upstream token and word alignments disagree")
        spec = temp / "ctc.txt"
        with spec.open("w") as f:
            print(*measured["log_probs"]["shape"], tokenization["blank"], len(ids), len(cuts), file=f)
            print(*ids, file=f)
            for (begin, end), i in zip(cuts, first):
                print(begin, end, i, file=f)
            for a, b in paths + expected_words:
                print(a, b, file=f)
        run = subprocess.run([str(args.coarse_probe.resolve()), str(spec), str(stage_files["log_probs"])])
        receipt = {"schema": 1, "revision": report["revision"], "audio_sha256": report["audio_sha256"],
                   "scope": "native F32 acoustic base from PCM/GGUF, reference tokenizer IDs, native coarse CTC",
                   "stages": measured, "ctc": {"tokens": len(ids), "words": len(cuts), "native_exit": run.returncode,
                                               "exact_path_match": run.returncode == 0}}
        if native_text is not None:
            receipt["scope"] = "native F32 acoustic base from PCM/GGUF, native SentencePiece IDs/cuts, native coarse CTC"
            receipt["tokenizer"] = {"exact_ids_and_cuts": True, "unicode_version": native_text["unicode_version"],
                                    "tokens": len(ids), "units": len(cuts)}
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        if run.returncode or not all(v["passes"] for v in measured.values()):
            raise SystemExit("native acoustic base/reference parity gate failed")


if __name__ == "__main__":
    main()
