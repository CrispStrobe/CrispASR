#!/usr/bin/env python3
"""Audit native encoder-only quantization and compare Original to native F32.

The candidate never receives upstream activations, IDs, alignments or paths.
This is a two-fixture engineering tolerance gate, not ground-truth accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import gguf
import numpy as np
import soundfile as sf
from gguf.quants import dequantize

RECIPE_KEY = "nemotron-fa-reference.encoder_quantization"
MATRICES = {
    f"enc.layers.{layer}.{leaf}": shape
    for layer in range(32)
    for leaf, shape in {
        "attn.w_qkv.weight": (1280, 3840),
        "attn.out_proj.weight": (1280, 1280),
        "ffn.net.0.weight": (1280, 5120),
        "ffn.net.3.weight": (5120, 1280),
    }.items()
}
# Predeclared engineering tolerances against F32, not upstream ground truth.
LIMITS = {"q8_0": (0.010, 0.040), "q4_k": (0.020, 0.080)}


def field_string(reader, name):
    field = reader.fields[name]
    return field.parts[field.data[0]].tobytes().decode("utf-8")


def tensors(reader):
    result = {t.name: t for t in reader.tensors}
    if len(result) != len(reader.tensors):
        raise ValueError("duplicate tensor name")
    return result


def audit_protected_tensor(source, candidate):
    source_dims = tuple(map(int, source.shape))
    candidate_dims = tuple(map(int, candidate.shape))
    rank_change = None
    if source_dims != candidate_dims:
        # GGML pads the extents with ones. Its GGUF writer emits only through
        # the last non-unit extent, retaining at least one dimension.
        logical_rank = len(source_dims)
        while logical_rank > 1 and source_dims[logical_rank - 1] == 1:
            logical_rank -= 1
        if candidate_dims != source_dims[:logical_rank]:
            raise ValueError(f"changed logical shape: {source.name}")
        rank_change = {"source_gguf_dims": source_dims, "candidate_gguf_dims": candidate_dims}
    if (source.tensor_type != candidate.tensor_type or
            hashlib.sha256(source.data.data).digest() != hashlib.sha256(candidate.data.data).digest()):
        raise ValueError(f"changed protected tensor: {source.name}")
    return rank_change


def audit(source, candidate, recipe):
    old, new = gguf.GGUFReader(str(source)), gguf.GGUFReader(str(candidate))
    original, converted = tensors(old), tensors(new)
    if set(original) != set(converted) or not set(MATRICES) <= set(original):
        raise ValueError("candidate changed the tensor inventory")
    if RECIPE_KEY in old.fields or field_string(new, RECIPE_KEY) != f"encoder-{recipe}-v1":
        raise ValueError("missing or wrong candidate recipe metadata")
    for key in ("general.architecture", "nemotron-fa-reference.source_revision"):
        if field_string(old, key) != field_string(new, key):
            raise ValueError(f"changed provenance: {key}")
    expected = {"q8_0": gguf.GGMLQuantizationType.Q8_0, "q4_k": gguf.GGMLQuantizationType.Q4_K}[recipe]
    count, unchanged, elements, squared, max_abs = 0, 0, 0, 0.0, 0.0
    rank_canonicalizations = {}
    for name, a in original.items():
        b = converted[name]
        if name not in MATRICES:
            rank_change = audit_protected_tensor(a, b)
            if rank_change is not None:
                rank_canonicalizations[name] = rank_change
            unchanged += 1
            continue
        if (tuple(a.shape) != MATRICES[name] or tuple(b.shape) != MATRICES[name] or
                a.tensor_type != gguf.GGMLQuantizationType.F32 or b.tensor_type != expected):
            raise ValueError(f"wrong matrix type or shape: {name}")
        values = dequantize(b.data, b.tensor_type)
        if values.shape != a.data.shape or not np.isfinite(values).all():
            raise ValueError(f"invalid dequantized values: {name}")
        delta = values.astype(np.float64) - a.data
        max_abs = max(max_abs, float(np.max(np.abs(delta))))
        squared += float(np.sum(delta * delta))
        elements += delta.size
        count += 1
    if count != 128 or candidate.stat().st_size >= source.stat().st_size:
        raise ValueError("candidate did not quantize exactly 128 matrices or save space")
    return {"quantized": count, "protected_byte_identical": unchanged, "elements": elements,
            "protected_rank_canonicalizations": rank_canonicalizations,
            "weight_rmse": (squared / elements) ** 0.5, "weight_max_abs": max_abs,
            "f32_bytes": source.stat().st_size, "candidate_bytes": candidate.stat().st_size}


def run_probe(probe, model, pcm, text, dest, candidate):
    argv = [str(p.resolve()) for p in (probe, model, pcm, text, dest)]
    if candidate:
        argv.append("--encoder-candidate")
    start = time.perf_counter()
    subprocess.run(argv, check=True)
    elapsed = time.perf_counter() - start
    lines = dest.read_text(encoding="ascii").splitlines()
    frames, blank, nt, nw, unicode_version = lines[0].split()
    frames, blank, nt, nw = map(int, (frames, blank, nt, nw))
    if frames <= 0 or nt <= 0 or nw <= 0 or len(lines) != 1 + nt + nw:
        raise ValueError("invalid native pipeline result lengths")
    tokens = [list(map(int, row.split())) for row in lines[1:1 + nt]]
    if any(len(row) != 3 or not 0 <= row[1] < row[2] <= frames for row in tokens):
        raise ValueError("invalid native token spans")
    words, cuts, cleaned, intervals, coarse, refined, repaired = [], [], [], [], [], [], []
    for row in lines[1 + nt:]:
        a, b, i, start, end, cs, ce, rs, flag, word, clean = row.split()
        if flag not in ("0", "1"):
            raise ValueError("invalid repair flag")
        words.append(bytes.fromhex(word).decode("utf-8"))
        cleaned.append(bytes.fromhex(clean).decode("utf-8"))
        cuts.append([int(a), int(b), int(i)])
        intervals.append([float(start), float(end)])
        coarse.append([float(cs), float(ce)])
        refined.append(float(rs))
        repaired.append(flag == "1")
    return {"frames": frames, "blank": blank, "unicode": unicode_version, "tokens": tokens, "words": words,
            "cuts": cuts, "cleaned": cleaned, "intervals": intervals, "coarse": coarse,
            "refined": refined, "repaired": repaired, "elapsed_s": elapsed}


def stats(current, baseline):
    delta = np.abs(np.asarray(current, dtype=np.float64) - np.asarray(baseline, dtype=np.float64))
    if not delta.size or not np.isfinite(delta).all():
        raise ValueError("bad interval differences")
    return {"mae_s": float(delta.mean()), "max_s": float(delta.max()), "p95_s": float(np.percentile(delta, 95))}


def compare(probe, baseline, candidates, audio_path, reference):
    report = json.loads((reference / "reference.json").read_text())
    audio_hash = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    if (report["requested_mode"] != "original" or report["device"] != "cpu" or "error" in report
            or report["duration"] > 30 or audio_hash != report["audio_sha256"]):
        raise ValueError("use a complete, matching single-window Original CPU reference")
    audio, rate = sf.read(audio_path, dtype="float32")
    units = report["units"]
    if rate != 16000 or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("expected finite mono 16 kHz audio")

    def valid(result):
        x = np.asarray(result["intervals"], dtype=np.float64)
        return bool(result["words"] == units and np.isfinite(x).all() and (x[:, 0] >= 0).all()
                    and (x[:, 0] < x[:, 1]).all() and (x[:, 1] <= len(audio) / 16000).all()
                    and (x[:-1, 1] <= x[1:, 0]).all())

    results = {}
    with tempfile.TemporaryDirectory() as work:
        pcm, text, dest = (Path(work) / x for x in ("audio.f32", "units.hex", "result.txt"))
        np.ascontiguousarray(audio, dtype="<f4").tofile(pcm)
        text.write_text("".join(unit.encode("utf-8").hex() + "\n" for unit in units), encoding="ascii")
        base = run_probe(probe, baseline, pcm, text, dest, False)
        if not valid(base):
            raise ValueError("invalid F32 baseline intervals or text")
        for recipe, model in candidates.items():
            try:
                current = run_probe(probe, model, pcm, text, dest, True)
                exact = {key: current[key] == base[key] for key in ("frames", "blank", "unicode", "words", "cuts", "cleaned")}
                exact["token_ids"] = [t[0] for t in current["tokens"]] == [t[0] for t in base["tokens"]]
                same_path = current["tokens"] == base["tokens"]
                changed_tokens = sum(a[1:] != b[1:] for a, b in zip(current["tokens"], base["tokens"]))
                final = stats(current["intervals"], base["intervals"])
                coarse = stats(current["coarse"], base["coarse"])
                refined = stats(current["refined"], base["refined"])
                mae_limit, max_limit = LIMITS[recipe]
                interval_ok = valid(current)
                results[recipe] = {
                    "exact": exact, "exact_token_path": same_path, "changed_token_spans": changed_tokens,
                    "changed_repair_flags": sum(a != b for a, b in zip(current["repaired"], base["repaired"])),
                    "final": final, "coarse": coarse, "refined_start": refined,
                    "quality_gate": {"mae_s": mae_limit, "max_s": max_limit},
                    "positive_nonoverlapping_bounded_intervals": interval_ok,
                    "elapsed_s": current["elapsed_s"], "baseline_elapsed_s": base["elapsed_s"],
                    "passes": all(exact.values()) and interval_ok and final["mae_s"] <= mae_limit and final["max_s"] <= max_limit,
                }
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                results[recipe] = {"passes": False, "error": str(exc)}
    return {"audio_sha256": audio_hash, "revision": report["revision"], "words": len(units), "candidates": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "f32", "q8-0", "q4-k", "english-audio", "english-reference",
                 "japanese-audio", "japanese-reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    candidates = {"q8_0": args.q8_0, "q4_k": args.q4_k}
    receipt = {"schema": 1, "scope": "native Original candidate vs native F32; no ground-truth accuracy claim",
               "audit": {}, "fixtures": {}}
    for recipe, model in candidates.items():
        try:
            receipt["audit"][recipe] = audit(args.f32, model, recipe)
            receipt["audit"][recipe]["passes"] = True
        except (ValueError, OSError, KeyError) as exc:
            receipt["audit"][recipe] = {"passes": False, "error": str(exc)}
    eligible = {k: v for k, v in candidates.items() if receipt["audit"][k]["passes"]}
    for name, audio, reference in (
        ("english", args.english_audio, args.english_reference),
        ("japanese", args.japanese_audio, args.japanese_reference),
    ):
        try:
            receipt["fixtures"][name] = compare(args.probe, args.f32, eligible, audio, reference)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            receipt["fixtures"][name] = {"error": str(exc), "candidates": {}}
    receipt["passes"] = all(receipt["audit"][k]["passes"] for k in candidates) and all(
        r["candidates"].get(k, {}).get("passes", False)
        for r in receipt["fixtures"].values() for k in candidates
    )
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2, allow_nan=False))
    if not receipt["passes"]:
        raise SystemExit("encoder quantization candidate qualification failed")


if __name__ == "__main__":
    main()
