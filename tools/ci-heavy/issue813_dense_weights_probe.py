#!/usr/bin/env python3
"""Real pinned Dense/Fusion F32 CPU diagnostic, not Ultra V2 CUDA BF16 parity.

Original CPU hidden states, paths and local logits isolate these two trained
modules. The source Dense row is checked independently; the F32 neural
comparison uses identical native-prepared inputs to isolate layer arithmetic.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_nemotron_aligner as bench
from issue813_hybrid_math_probe import selected
from nemotron_fa_ultra.acoustic import acoustic_timeline
from nemotron_fa_ultra.hybrid import Dense, Fusion, dense_at, dense_row, nofb_features
from nemotron_fa_ultra.runtime import repair_intervals


def compare(actual, ref, atol, rtol):
    actual, ref = np.asarray(actual), np.asarray(ref)
    if actual.shape != ref.shape or not np.isfinite(actual).all() or not np.isfinite(ref).all():
        raise ValueError("missing, malformed or nonfinite comparison")
    err = np.abs(actual.astype(np.float64) - ref.astype(np.float64))
    limit = atol + rtol * np.abs(ref.astype(np.float64))
    return {"shape": list(ref.shape), "mae": float(err.mean()), "max_abs": float(err.max()),
            "atol": atol, "rtol": rtol, "passes": bool((err <= limit).all())}


def padded(row):
    n = len(row["x"])
    t = (n + 3) // 4 * 4
    x = torch.zeros(t, 80, dtype=torch.bfloat16)
    h = torch.zeros(t // 4, 1280, dtype=torch.bfloat16)
    valid = torch.arange(t) < n
    x[:n] = row["x"]
    nh = min(t // 4, len(row["h"]))
    h[:nh] = row["h"][:nh]
    h[nh:] = row["h"][nh - 1]
    return x.float().numpy(), h.float().numpy(), row["ctx"].float().numpy(), valid.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "reference", "model", "gguf", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    bench.verify_model(args.model)
    wheel = args.model / "companion/dist/nemotron_fa_ultra-0.7.0-py3-none-any.whl"
    bench.verified_installed_package(wheel)
    report = json.loads((args.reference / "reference.json").read_text())
    audio_hash = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    if (report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report
            or report["duration"] > 30 or audio_hash != report["audio_sha256"]
            or report["revision"] != bench.REVISION or report["wheel_sha256"] != bench.sha256(wheel)):
        raise ValueError("require matching pinned, complete Original CPU reference")
    audio, rate = sf.read(args.audio, dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("expected finite mono 16 kHz audio")
    with np.load(args.reference / "stage_arrays.npz", allow_pickle=False) as arrays:
        frames = len(selected(report, arrays, "functional.encode", "output.0"))
        hidden = selected(report, arrays, "functional.encode", "output.1")[:frames]
        local = [selected(report, arrays, "aligner.head", "output.0"),
                 selected(report, arrays, "aligner.end_head", "output")]
    tok = report["tokenization"]
    cuts, first = tok["word_spans"], tok["first_content"]
    path = np.asarray(report["coarse_token_path"], dtype=np.int64)
    words = len(cuts)
    raw = np.stack((path[first, 0], path[[b - 1 for _, b in cuts], 1]), 1) * 40
    duration = len(audio) / 16
    ticks = (len(audio) + 159) // 160
    dck = torch.load(args.model / "dense_boundary.pt", map_location="cpu", weights_only=True)
    fck = torch.load(args.model / "adaptive_fusion.pt", map_location="cpu", weights_only=True)
    dense = Dense("word", dck["width"]).eval()
    dense.load_state_dict(dck["state_dict"], strict=True)
    measured = {}
    endpoints = []
    timeline, origin = acoustic_timeline(audio)
    q = {"id": "diagnostic", "samples": len(audio), "timeline": (timeline, origin),
         "h": torch.from_numpy(hidden).to(torch.bfloat16), "spans": cuts}
    row = dense_row(q, path[:, 0], path[:, 1], dck)
    source = padded(row)
    for endpoint in range(2):
        if endpoint == 0:
            offsets = np.arange(-160, 161, 10)
            times = raw[:, 0, None] + offsets[None, :]
            valid = (np.abs(offsets) <= 100)[None, :] & (times >= 0) & (times * 16 < len(audio))
            lo, hi, fallback = np.zeros(words), np.full(words, duration), raw[:, 0]
        else:
            times = raw[:, 1, None] + np.arange(-120, 481, 10)[None, :]
            repaired = np.asarray(repair_intervals([(w["refined_start"], w["ctc_end"])
                                                   for w in report["words"]], len(audio) / 16000)) * 1000
            starts, fallback = repaired.T
            hi = np.r_[starts[1:], duration]
            lo = np.minimum(starts + min(10., duration / words), fallback)
            valid = (times >= lo[:, None] - 1e-6) & (times <= hi[:, None] + 1e-6)
            # Controlled explicit fallback in addition to normal real rows.
            valid[-1, :] = False
        endpoints.append((times, valid, lo, hi, fallback))
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        def save(name, value, dtype):
            np.ascontiguousarray(value, dtype=dtype).tofile(temp / name)
        def read(name, shape, dtype="<f4"):
            return np.fromfile(temp / name, dtype=dtype).reshape(shape)
        def check(name, actual, reference, atol, rtol=0):
            stats = compare(actual, reference, atol, rtol)
            measured[name] = stats
            print(name, stats)
        with (temp / "spec.txt").open("w") as f:
            print(frames, len(path), words, len(audio), file=f)
            for (a, b), c in zip(cuts, first, strict=True):
                print(a, b, c, file=f)
            for a, b in path:
                print(a, b, file=f)
        save("audio.f32", audio, "<f4")
        save("hidden.f32", hidden, "<f4")
        for endpoint, name in enumerate(("start", "end")):
            times, valid, lo, hi, fallback = endpoints[endpoint]
            for field, a, dtype in (("local.f32", local[endpoint], "<f4"),
                                     ("valid.u8", valid, "u1"), ("times.f64", times, "<f8"),
                                     ("raw_start.f64", raw[:, 0], "<f8"), ("raw_end.f64", raw[:, 1], "<f8"),
                                     ("lower.f64", lo, "<f8"), ("upper.f64", hi, "<f8"),
                                     ("fallback.f64", fallback, "<f8")):
                save(name + "-" + field, a, dtype)
        subprocess.run([str(args.probe.resolve()), str(args.gguf.resolve()), str(temp)], check=True)
        native = tuple(read(name, ref.shape, dtype) for name, ref, dtype in zip(
            ("mel.f32", "padded_hidden.f32", "context.f32", "valid.u8"), source, ("<f4", "<f4", "<f4", "u1"), strict=True))
        native_timeline = read("timeline.f32", tuple(timeline.shape))
        check("raw_mel", native_timeline[:, :80], timeline[:, :80], 2e-4, 2e-5)
        # Re-evaluate the exact BF16/FP16 preparation from native timeline.
        # The independent source-vs-native check allows one BF16 bin near a
        # storage midpoint; the shared-timeline test isolates cast errors.
        native_row = dense_row(dict(q, timeline=(torch.from_numpy(native_timeline), origin)),
                               path[:, 0], path[:, 1], dck)
        same = padded(native_row)
        for i, name in enumerate(("mel", "hidden", "context", "mask")):
            check("same_input_" + name, native[i], same[i], 0 if i != 2 else 1e-5, 0 if i != 2 else .008)
            check("source_" + name, native[i], source[i], .005 if i == 0 else (1e-5 if i == 2 else 0),
                  .008 if i in (0, 2) else 0)
        x, h, ctx, mask = (torch.from_numpy(a)[None] for a in native)
        with torch.inference_mode():
            logits, keys = dense(x, h, mask.bool())
            conditioned = dense.word_scores(keys, ctx)
        g = read("global.f32", (ticks, 2))
        c = read("conditioned.f32", (words, 2, ticks))
        check("dense_global_f32", g, logits[0, :ticks].numpy(), 2e-4, 2e-5)
        check("dense_word_f32", c, conditioned[0, :, :, :ticks].numpy(), 2e-4, 2e-5)
        rec = {"dense": g, "cond": c, "raw": raw}
        methods = {}
        for endpoint, name in enumerate(("start", "end")):
            times, valid, lo, hi, fallback = endpoints[endpoint]
            extra = dense_at(rec, times, endpoint)
            batch = nofb_features(rec, endpoint, local[endpoint], valid, times, extra, lo, hi, fallback)
            model = Fusion(endpoint, True, False).eval()
            model.load_state_dict(fck[name], strict=True)
            method = methods[name] = fck[name + "_cfg"]["method"]
            with torch.inference_mode():
                z = batch["z"].clone()
                z[:, 8:12] = 0
                a = model.net(z)
                prediction, p = model(batch, method)
            for field, ref, atol, dtype in (
                ("interpolated.f64", extra, 1e-12, "<f8"), ("features.f32", z.numpy(), 3e-6, "<f4"),
                ("adaptive.f32", a.numpy(), 2e-5, "<f4"),
                ("predicted.f32", prediction.numpy(), .01, "<f4"),
                ("probabilities.f32", p.numpy(), 1e-5, "<f4")):
                check(name + "_" + field, read(name + "-" + field, ref.shape, dtype), ref, atol)
    bench.write_json(args.output, {"schema": 1, "revision": bench.REVISION, "wheel_sha256": report["wheel_sha256"],
        "audio_sha256": audio_hash, "gguf_sha256": bench.sha256(args.gguf), "scope": "real pinned Dense/Fusion F32 CPU diagnostic; captured Original acoustic path and logits; not CUDA BF16 or end-to-end V2",
        "methods": methods, "measurements": measured})
    if not all(v["passes"] for v in measured.values()):
        raise SystemExit("real-weight hybrid F32 diagnostic failed")


if __name__ == "__main__":
    main()
