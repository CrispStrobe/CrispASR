#!/usr/bin/env python3
"""Compare production-linked native stage probes to the exact captured Original reference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from safetensors import safe_open
import soundfile as sf


def selected(report, arrays, name, output):
    matches = [o["array"] for e in report["events"] if e["name"] == name for o in e["outputs"]
               if o["output"] == output and "array" in o]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one captured {name}/{output}, got {matches}")
    return arrays[matches[0]]


def diff(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError(f"invalid parity tensors: {actual.shape} versus {expected.shape}")
    error = np.abs(actual.astype(np.float64) - expected)
    return {"shape": list(actual.shape), "mae": float(error.mean()), "max_abs": float(error.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "audio", "reference", "frontend-probe", "coarse-probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.reference / "reference.json").read_text())
    if hashlib.sha256(args.audio.read_bytes()).hexdigest() != report["audio_sha256"]:
        raise ValueError("audio differs from reference")
    if report["requested_mode"] != "original" or "error" in report or report["duration"] > 30:
        raise ValueError("use a complete single-window Original capture")
    with np.load(args.reference / "stage_arrays.npz", allow_pickle=False) as arrays:
        raw = selected(report, arrays, "aligner.model.preprocessor", "output.0")[0]
        valid = int(selected(report, arrays, "aligner.model.preprocessor", "output.1")[0])
        stack = selected(report, arrays, "functional.stacked_mel", "output.0")[0]
        logp = selected(report, arrays, "functional.encode", "output.0")
        norm = np.zeros_like(raw)
        norm[:, :valid] = stack.reshape(-1, 128)[:valid].T
    tokenization = report["tokenization"]
    ids, cuts, first = (tokenization[k] for k in ("ids", "word_spans", "first_content"))
    paths = report["coarse_token_path"]
    expected_words = [[paths[i][0], paths[end - 1][1]] for (_, end), i in zip(cuts, first)]
    if expected_words != [[round(w["ctc_start"] / .04), round(w["ctc_end"] / .04)] for w in report["words"]]:
        raise ValueError("coarse paths disagree with pinned upstream WordAlignment")
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        def write(name, array):
            path = temp / name
            np.ascontiguousarray(array, dtype="<f4").tofile(path)
            return str(path)
        audio, rate = sf.read(args.audio, dtype="float32")
        if rate != 16000 or audio.ndim != 1:
            raise ValueError("expected 16 kHz mono reference audio")
        with safe_open(str(args.model / "model.safetensors"), framework="pt", device="cpu") as source:
            window = source.get_tensor("perception.preprocessor.featurizer.window").float().numpy()
            fb = source.get_tensor("perception.preprocessor.featurizer.fb").float().numpy()
        results = [temp / name for name in ("mel.f32", "normalized.f32", "stack.f32")]
        subprocess.run([str(args.frontend_probe.resolve()), write("audio.f32", audio), write("window.f32", window),
                        write("bank.f32", fb), *(str(p) for p in results)], check=True)
        measured = {}
        for name, p, expected in zip(("log_mel", "normalized_mel", "stacked_mel"), results, (raw, norm, stack)):
            measured[name] = diff(np.fromfile(p, dtype="<f4").reshape(expected.shape), expected)
            measured[name]["passes"] = measured[name]["mae"] <= 5e-5 and measured[name]["max_abs"] <= 2e-3
        spec = temp / "ctc.txt"
        with spec.open("w") as f:
            print(*logp.shape, tokenization["blank"], len(ids), len(cuts), file=f)
            print(*ids, file=f)
            for (begin, end), i in zip(cuts, first):
                print(begin, end, i, file=f)
            for a, b in paths + expected_words:
                print(a, b, file=f)
        run = subprocess.run([str(args.coarse_probe.resolve()), str(spec), write("logp.f32", logp)])
        result = {"schema": 1, "revision": report["revision"], "audio_sha256": report["audio_sha256"],
                  "frontend": measured, "ctc": {"tokens": len(ids), "words": len(cuts),
                      "exact_path_match": run.returncode == 0, "native_exit": run.returncode},
                  "scope": "native frontend/feature stacking and plain coarse CTC with upstream logits"}
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(result)
        if run.returncode or not all(v["passes"] for v in measured.values()):
            raise SystemExit("native/reference parity probe failed")


if __name__ == "__main__":
    main()
