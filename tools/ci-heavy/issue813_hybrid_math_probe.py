#!/usr/bin/env python3
"""Compare native V2 search/fusion math with the exact pinned hybrid.py.

Dense outputs and the adaptive MLP result are deliberately synthetic; real
Original CTC/head logits and paths isolate the algorithm without CUDA. On
the hosted runner use the pinned Fusion.forward with a fixed synthetic MLP
output. --numpy-only is a local independent formula check, not PyTorch.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
import types
from typing import Sequence
import zipfile

import numpy as np


def pinned_functions(wheel, report, numpy_only):
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != report["wheel_sha256"]:
        raise ValueError("pinned companion wheel hash mismatch")
    if numpy_only:
        torch = types.SimpleNamespace(from_numpy=lambda x: x, zeros_like=np.zeros_like)
    else:
        import torch
    env = {"np": np, "math": math, "torch": torch, "Sequence": Sequence, "MIN_WORD_DURATION_S": .010}
    with zipfile.ZipFile(wheel) as archive:
        for path, names in (
            ("nemotron_fa_ultra/hybrid.py", {"dense_at", "distribution", "potential", "fast_decode", "nofb_features"}),
            ("nemotron_fa_ultra/runtime.py", {"repair_intervals"}),
        ):
            nodes = [node for node in ast.parse(archive.read(path)).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
            if {node.name for node in nodes} != names:
                raise ValueError("pinned Python functions changed")
            for node in nodes:
                node.decorator_list = []
            exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), env)
    return env


def selected(report, arrays, name, output):
    matches = [o["array"] for e in report["events"] if e["name"] == name for o in e["outputs"]
               if o["output"] == output and "array" in o]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one captured {name}/{output}")
    return arrays[matches[0]]


def numpy_apply(b, a, endpoint, method):
    alpha = np.float32(1 / .7 if endpoint == 0 else 1.) * np.exp(np.float32(.7) * np.tanh(a[:, 0]))
    beta = np.float32(.25 if endpoint == 0 else 2.) * np.exp(np.float32(1.2) * np.tanh(a[:, 1]))
    bias = np.float32(0 if endpoint == 0 else 10.) + np.float32(20) * np.tanh(a[:, 3])
    lp = np.where(b["mask"], alpha[:, None] * b["l"] + beta[:, None] * b["d"], np.float32(-1e4))
    p = np.exp(lp - lp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    if method == "mean":
        t = (p * b["t"]).sum(1)
    else:
        t = b["t"][np.arange(len(p)), (p.cumsum(1) >= .5).argmax(1)]
    t = np.clip(np.where(b["bad"], b["fallback"], t) + bias, b["lo"], b["hi"])
    return t, p


def torch_apply(b, a, endpoint, method):
    import torch
    from nemotron_fa_ultra.hybrid import Fusion

    class FixedNet(torch.nn.Module):
        def forward(self, _):
            return torch.from_numpy(a)

    model = Fusion(endpoint, True, False).eval()
    model.net = FixedNet()
    with torch.inference_mode():
        t, p = model(b, method)
    return t.numpy(), p.numpy()


def as_numpy(a):
    return a if isinstance(a, np.ndarray) else a.detach().cpu().numpy()


def test_case(probe, env, report, logp, start_logits, end_logits, endpoint, rng, numpy_only):
    tok = report["tokenization"]
    ids, cuts, first = (tok[k] for k in ("ids", "word_spans", "first_content"))
    frames, words = len(logp), len(cuts)
    vocab = np.unique(np.asarray(ids + [tok["blank"]]))
    blank = int(np.searchsorted(vocab, tok["blank"]))
    ids = np.searchsorted(vocab, ids).astype(np.int64)
    lp = np.ascontiguousarray(logp[:, vocab], dtype=np.float32)
    raw_path = np.asarray(report["coarse_token_path"], dtype=np.int64)
    last = np.asarray([b - 1 for _, b in cuts], dtype=np.int64)
    raw = np.stack((raw_path[first, 0], raw_path[last, 1]), 1) * 40
    samples = round(report["duration"] * 16000)
    ticks = math.ceil(samples / 160)
    dense = rng.normal(0, .6, size=(ticks, 2)).astype(np.float32)
    cond = rng.normal(0, .3, size=(words, 2, ticks)).astype(np.float32)
    adaptive = rng.normal(0, .75, size=(words, 4)).astype(np.float32)
    if endpoint == 0:
        logits = start_logits
        offsets = np.arange(-160, 161, 10)
        times = raw[:, 0, None] + offsets[None, :]
        valid = (np.abs(offsets) <= 100)[None, :] & (times >= 0) & (times * 16 < samples)
        lower, upper, fallback = np.zeros(words), np.full(words, samples / 16), raw[:, 0]
        if not valid.any(1).all():
            raise ValueError("empty actual START mask")
        _, p = env["distribution"](logits, valid, times)
        potential = env["potential"](dense[:, 0], cond[:, 0], frames, spread=10)
        bonus = np.stack([np.interp(np.arange(frames + 1) * 40., t, np.log1p(4 * v / max(v.max(), 1e-12)),
                                    left=0., right=0.) for t, v in zip(times, p, strict=True)])
        boundary = .5 * (potential + bonus)
        penalty = np.broadcast_to(np.clip(.5 * np.sqrt(2 / (last - first + 1)), .25, 1.)[:, None], (words, frames))
        s, e = env["fast_decode"](lp, ids, blank, np.asarray(first), last, boundary, penalty)
        paths = np.stack((s, e), 1)
    else:
        logits = end_logits
        times = raw[:, 1, None] + np.arange(-120, 481, 10)[None, :]
        repaired = np.asarray(env["repair_intervals"]([(w["refined_start"], w["ctc_end"])
                                                       for w in report["words"]], samples / 16000)) * 1000
        starts, fallback = repaired.T
        upper = np.r_[starts[1:], samples / 16]
        lower = np.minimum(starts + min(10., samples / 16 / words), fallback)
        valid = (times >= lower[:, None] - 1e-6) & (times <= upper[:, None] + 1e-6)
        # Exercise the source's explicit no-candidate fallback on a real
        # row without pretending it occurred naturally in the capture.
        valid[-1, :] = False
    rec = {"dense": dense, "cond": cond, "raw": raw}
    extra = env["dense_at"](rec, times, endpoint)
    b = env["nofb_features"](rec, endpoint, logits, valid, times, extra, lower, upper, fallback)
    apply = numpy_apply if numpy_only else torch_apply
    mean, probs = apply(b, adaptive, endpoint, "mean")
    median, q = apply(b, adaptive, endpoint, "median")
    expected = {
        "interpolated.f64": (extra, "<f8", 1e-12),
        "norm_local.f32": (as_numpy(b["l"]), "<f4", 2e-6),
        "norm_dense.f32": (as_numpy(b["d"]), "<f4", 2e-6),
        "features.f32": (as_numpy(b["z"]), "<f4", 3e-6),
        "mask.u8": (as_numpy(b["mask"]), "u1", 0),
        "bad.u8": (as_numpy(b["bad"]), "u1", 0),
        "mean.f32": (mean, "<f4", .01),
        "median.f32": (median, "<f4", .01),
        "probabilities.f32": (probs, "<f4", 3e-6),
        "median_probabilities.f32": (q, "<f4", 3e-6),
    }
    if endpoint == 0:
        expected.update({"boundary.f64": (boundary, "<f8", 2e-6), "path.i32": (paths, "<i4", 0)})
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        with (temp / "spec.txt").open("w") as f:
            print(endpoint, frames, len(vocab), blank, len(ids), words, ticks, file=f)
            print(*ids, file=f)
            for (begin, end), i in zip(cuts, first, strict=True):
                print(begin, end, i, file=f)
        for name, array, dtype in (
            ("global.f32", dense, "<f4"), ("conditioned.f32", cond, "<f4"), ("logp.f32", lp, "<f4"),
            ("local.f32", logits, "<f4"), ("valid.u8", valid, "u1"), ("times.f64", times, "<f8"),
            ("raw_start.f64", raw[:, 0], "<f8"), ("raw_end.f64", raw[:, 1], "<f8"),
            ("lower.f64", lower, "<f8"), ("upper.f64", upper, "<f8"), ("fallback.f64", fallback, "<f8"),
            ("adaptive.f32", adaptive, "<f4"),
        ):
            np.ascontiguousarray(array, dtype=dtype).tofile(temp / name)
        subprocess.run([str(probe.resolve()), str(temp)], check=True)
        measured = {}
        for filename, (ref, dtype, limit) in expected.items():
            actual = np.fromfile(temp / filename, dtype=dtype).reshape(ref.shape)
            if not np.isfinite(actual).all() or not np.isfinite(ref).all():
                raise ValueError("nonfinite hybrid parity tensors")
            err = np.abs(actual.astype(np.float64) - ref)
            stats = {"shape": list(ref.shape), "mae": float(err.mean()), "max_abs": float(err.max()),
                     "limit": limit, "passes": bool((err <= limit).all())}
            measured[filename] = stats
            print("START" if endpoint == 0 else "END", filename, stats)
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wheel", "reference", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--numpy-only", action="store_true")
    args = parser.parse_args()
    report = json.loads((args.reference / "reference.json").read_text())
    if report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report:
        raise ValueError("use complete Original CPU reference")
    env = pinned_functions(args.wheel, report, args.numpy_only)
    with np.load(args.reference / "stage_arrays.npz", allow_pickle=False) as arrays:
        logp = selected(report, arrays, "functional.encode", "output.0")
        start = selected(report, arrays, "aligner.head", "output.0")
        end = selected(report, arrays, "aligner.end_head", "output")
    rng = np.random.default_rng(813)
    measurements = {name: test_case(args.probe, env, report, logp, start, end, endpoint, rng, args.numpy_only)
                    for endpoint, name in enumerate(("start", "end"))}
    receipt = {"schema": 1, "revision": report["revision"], "wheel_sha256": report["wheel_sha256"],
               "audio_sha256": report["audio_sha256"], "numpy_only": args.numpy_only,
               "scope": "exact pinned V2 search and no-FB features, synthetic Dense/MLP outputs on captured Original logits",
               "fusion_reference": "independent NumPy formula" if args.numpy_only else "pinned Fusion.forward on CPU",
               "measurements": measurements}
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    if not all(v["passes"] for group in measurements.values() for v in group.values()):
        raise SystemExit("V2 hybrid math parity gate failed")


if __name__ == "__main__":
    main()
