#!/usr/bin/env python3
"""Gate native START/END feature construction against the pinned Original implementation.

The captured acoustic states and CTC path isolate feature construction from
earlier stages. This gate does not qualify network weights, start/end
predictions, or the end-to-end native aligner.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch
from safetensors import safe_open

from issue813_native_probe import diff, selected
from nemotron_fa_ultra.acoustic import acoustic_timeline
from nemotron_fa_ultra.features import context_pools, local_features, prepare
from nemotron_fa_ultra.end_head import end_features
from nemotron_fa_ultra.runtime import repair_intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "reference", "model", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.reference / "reference.json").read_text())
    audio_hash = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    if (report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report
            or report["duration"] > 30 or audio_hash != report["audio_sha256"]):
        raise ValueError("use a complete, matching single-window Original CPU reference")
    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("expected finite mono 16 kHz reference audio")
    with np.load(args.reference / "stage_arrays.npz", allow_pickle=False) as arrays:
        logp = selected(report, arrays, "functional.encode", "output.0")
        hidden = selected(report, arrays, "functional.encode", "output.1")[:len(logp)]
    tok = report["tokenization"]
    ids, cuts, first, blank = (tok[k] for k in ("ids", "word_spans", "first_content", "blank"))
    spans = report["coarse_token_path"]
    starts, ends = zip(*spans)
    timeline, origin = acoustic_timeline(audio)
    if origin != -40:
        raise ValueError("unexpected upstream timeline origin")
    expected = local_features(audio, torch.from_numpy(logp), torch.from_numpy(hidden),
                              starts, ends, ids, cuts, first, blank, timeline=(timeline, origin))
    with safe_open(str(args.model / "start_local_head.safetensors"), framework="pt", device="cpu") as source:
        mean, std = (source.get_tensor("normalizer." + axis).float() for axis in ("mean", "std"))
    raw = [(w["refined_start"], w["ctc_end"]) for w in report["words"]]
    repaired = repair_intervals(raw, len(audio) / 16000)
    starts_ms, base_ms = (torch.tensor(repaired, dtype=torch.float64) * 1000).unbind(1)
    duration_ms = len(audio) / 16
    upper = torch.cat((starts_ms[1:], torch.tensor([duration_ms], dtype=torch.float64)))
    lower = torch.minimum(starts_ms + min(10., duration_ms / len(starts_ms)), base_ms)
    center = torch.tensor([ends[b - 1] * 40 for _, b in cuts], dtype=torch.long)
    last_tok = torch.tensor([ids[b - 1] for _, b in cuts], dtype=torch.long)
    next_tok = torch.tensor([ids[i] for i in first[1:]] + [blank], dtype=torch.long)
    pools = context_pools(torch.from_numpy(hidden), starts, ends, cuts)[0]
    end_audio, end_context, end_flux, end_valid = end_features(
        (timeline, origin), len(audio), torch.from_numpy(logp), torch.from_numpy(hidden), pools,
        center, starts_ms, upper, lower, last_tok, next_tok, blank)
    fields = {
        "timeline": ("timeline.f32", timeline, "<f4", 2e-4, 2e-5),
        "features": ("audio_features.f32", expected["features"], "<f4", 2e-4, 2e-5),
        "context": ("context.f32", expected["context"], "<f4", 5e-5, 0),
        "ctc_curves": ("curves.f32", expected["ctc_curves"], "<f4", 1e-6, 0),
        "mask": ("mask.u8", expected["mask"], "u1", 0, 0),
        "activity_mask": ("activity_mask.u8", expected["activity_mask"], "u1", 0, 0),
        "centers_ms": ("centers.i32", expected["centers_ms"], "<i4", 0, 0),
        "peak_rel_ms": ("peak_rel.i32", expected["peak_rel_ms"], "<i4", 0, 0),
        "repaired": ("repaired.f64", torch.tensor(repaired, dtype=torch.float64), "<f8", 1e-12, 0),
        # A tiny raw error at a rounding midpoint can change one half bin;
        # use a one-bin relative allowance plus the raw absolute error.
        "end_audio": ("end_audio.f32", end_audio.float(), "<f4", 2e-5, 1e-3),
        "end_context": ("end_context.f32", end_context.float(), "<f4", 5e-5, 1e-3),
        "end_flux": ("end_flux.f32", end_flux, "<f4", 2e-4, 2e-5),
        "end_valid": ("end_valid.u8", end_valid, "u1", 0, 0),
        "end_centers": ("end_centers.i32", center, "<i4", 0, 0),
        "end_lower": ("end_lower.f64", lower, "<f8", 1e-9, 0),
        "end_upper": ("end_upper.f64", upper, "<f8", 1e-9, 0),
        "end_base": ("end_base.f64", base_ms, "<f8", 1e-9, 0),
    }
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)

        def write(name, array):
            path = temp / name
            np.ascontiguousarray(array, dtype="<f4").tofile(path)
            return str(path)

        spec = temp / "spec.txt"
        with spec.open("w") as f:
            print(*logp.shape, blank, len(ids), len(cuts), file=f)
            print(*ids, file=f)
            for (begin, end), i in zip(cuts, first):
                print(begin, end, i, file=f)
            for a, b in spans:
                print(a, b, file=f)
            for a, b in raw:
                print(format(a, ".17g"), format(b, ".17g"), file=f)
        subprocess.run([str(args.probe.resolve()), write("audio.f32", audio), str(temp), str(spec),
                        write("logp.f32", logp), write("hidden.f32", hidden),
                        write("normalizer.f32", torch.cat((mean, std)).numpy())], check=True)
        # Isolate the precision casts from upstream-vs-native FFT differences.
        # This is an exact independent check using the native raw arrays as input.
        native_raw = dict(expected)
        for key in ("features", "context", "ctc_curves"):
            filename, tensor, dtype, _, _ = fields[key]
            native_raw[key] = torch.from_numpy(np.fromfile(temp / filename, dtype=dtype).reshape(tensor.shape))
        prepared = prepare(native_raw, (mean, std), torch.device("cpu"))
        for key, filename in (("features", "prepared_audio.f32"), ("context", "prepared_context.f32"),
                              ("ctc_curves", "prepared_curves.f32")):
            fields["prepared_" + key] = (filename, prepared[key], "<f4", 0, 0)
        measured = {}
        for name, (filename, tensor, dtype, atol, rtol) in fields.items():
            ref = tensor.detach().cpu().numpy()
            actual = np.fromfile(temp / filename, dtype=dtype).reshape(ref.shape)
            stats = diff(actual, ref)
            error = np.abs(actual.astype(np.float64) - ref)
            # Positive spectral flux can be huge when the previous frame is
            # silent; qualify each value with combined absolute/relative error.
            limit = atol + rtol * np.abs(ref.astype(np.float64))
            stats.update(atol=atol, rtol=rtol, passes=bool((error <= limit).all()))
            measured[name] = stats
            print(name, stats)
    receipt = {"schema": 1, "revision": report["revision"], "wheel_sha256": report["wheel_sha256"],
               "audio_sha256": audio_hash,
               "scope": "raw START and END features, exact START preparation on native raw inputs, "
                        "single-window repair from captured Original START predictions and CTC path",
               "measurements": measured}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    if not all(v["passes"] for v in measured.values()):
        raise SystemExit("native raw START feature/reference parity gate failed")


if __name__ == "__main__":
    main()
