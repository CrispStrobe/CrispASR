#!/usr/bin/env python3
"""Resident SPEC-08 qualification: external text, native greedy + causal replay.

Nothing downloads in this runner. The CI acquisition helper supplies pinned
permissive checkpoint paths. Granite uses the official test-only reference.
Reports are stage-based estimates, never production latency claims.
"""
import argparse
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import wave

import numpy as np


class Result(C.Structure):
    _fields_ = [(name, C.c_int) for name in
                "exact eos usable tokens draft_tokens forwards proposed accepted corrections".split()] + [
                    (name, C.c_double) for name in
                    "encoder_ms tokenize_ms prefill_ms greedy_ms replay_ms replay_prefill_ms".split()]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pins(args, pins):
    target = pins.get("target", {})
    draft = pins.get("draft", {})
    if target.get("sha256") != sha256(args.target_model):
        raise ValueError("target digest differs from acquisition receipt")
    if args.draft == "parakeet":
        if draft.get("sha256") != sha256(args.draft_model):
            raise ValueError("draft digest differs from acquisition receipt")
    else:
        root = args.draft_model.resolve()
        files = draft.get("files", {})
        if not files or not any(name.endswith(".safetensors") for name in files):
            raise ValueError("Granite checkpoint file pins missing")
        for name, digest in files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha256(path) != digest:
                raise ValueError("Granite checkpoint file digest mismatch")
    german = pins.get("german", {})
    for lang, clip in args.audio:
        if lang == "de" and german.get("sha256") != sha256(clip):
            raise ValueError("German test audio digest mismatch")


def read_pcm(path):
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError("expected local mono PCM16 16 kHz WAV")
        n = w.getnframes()
        if not 0 < n <= 35 * 16000:
            raise ValueError("qualification clips must be 0..35 seconds")
        data = w.readframes(n)
        if len(data) != 2 * n:
            raise ValueError("truncated WAV")
    return np.ascontiguousarray(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768)


class Native:
    def __init__(self, path):
        self.lib = C.CDLL(str(Path(path).resolve()))
        for name, args, restype in (
            ("open_target", [C.c_char_p, C.c_char_p, C.c_int], C.c_void_p),
            ("close_target", [C.c_void_p], None),
            ("run", [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.c_char_p, C.c_char_p, C.c_int,
                     C.POINTER(Result)], C.c_bool),
            ("open_parakeet", [C.c_char_p, C.c_int], C.c_void_p),
            ("parakeet", [C.c_void_p, C.POINTER(C.c_float), C.c_int], C.c_void_p),
            ("close_parakeet", [C.c_void_p], None),
            ("free_text", [C.c_void_p], None),
        ):
            f = getattr(self.lib, "spec_external_" + name)
            f.argtypes, f.restype = args, restype
            setattr(self, name, f)


def address(pcm):
    return pcm.ctypes.data_as(C.POINTER(C.c_float))


class Granite:
    def __init__(self, path, threads):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor
        self.torch = torch
        torch.set_num_threads(threads)
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCTC.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                    use_safetensors=True).cpu().eval()
        if self.processor.feature_extractor.sampling_rate != 16000:
            raise ValueError("unexpected Granite sample rate")

    def __call__(self, pcm):
        with self.torch.inference_mode():
            inputs = self.processor([pcm], sampling_rate=16000, device=self.model.device)
            inputs.to(self.model.device, dtype=self.model.dtype)
            outputs = self.model.generate(**inputs)
            texts = self.processor.batch_decode(outputs, skip_special_tokens=True)
            if len(texts) != 1 or not isinstance(texts[0], str):
                raise ValueError("unexpected Granite transcription result")
            return texts[0]


def assess(ok, native, draft_ms):
    row = {name: getattr(native, name) for name, _ in Result._fields_}
    timing = [row[k] for k, kind in Result._fields_ if kind is C.c_double] + [draft_ms]
    valid = (ok and row["exact"] == 1 and row["eos"] == 1 and
             all(math.isfinite(x) and x >= 0 for x in timing) and row["tokens"] > 0 and
             row["draft_tokens"] >= 0 and row["forwards"] >= 0 and
             0 <= row["accepted"] <= row["proposed"] and 0 <= row["corrections"] <= row["forwards"] and
             row["usable"] in (0, 1) and row["proposed"] <= row["forwards"] * 31 and
             (row["usable"] or row["draft_tokens"] == row["proposed"] == row["accepted"] == 0))
    if not valid:
        # Keep serializable failure diagnostics, including nonfinite native output.
        return {"pass": False, **{k: v if math.isfinite(v) else None for k, v in row.items()}}
    base = row["encoder_ms"] + row["prefill_ms"] + row["greedy_ms"]
    # Reuse the target encoder; the second complete ASR encoder's CPU cost is
    # already included in draft_ms. Qwen's re-prefill is qualification overhead.
    candidate = row["encoder_ms"] + row["prefill_ms"] + row["replay_ms"] + row["tokenize_ms"] + draft_ms
    return {"pass": True, **row, "draft_ms": draft_ms, "baseline_stage_ms": base,
            "candidate_stage_ms": candidate, "estimated_stage_ratio": base / candidate if candidate > 0 else None}


def aggregate(rows):
    if not rows or not all(row["pass"] for row in rows):
        return {"pass": False}
    measured = [row for row in rows if not row["warmup"]]
    if not measured:
        return {"pass": False}
    totals = {k: sum(row[k] for row in measured) for k in ("forwards", "proposed", "accepted", "corrections")}
    ratios = [row["estimated_stage_ratio"] for row in measured]
    return {"pass": True, **totals, "pairs": len(measured),
            "proposal_acceptance": totals["accepted"] / totals["proposed"] if totals["proposed"] else None,
            "median_estimated_stage_ratio": statistics.median(ratios) if all(x is not None for x in ratios) else None}


def run(args):
    # No inherited tuned/shadow modes, no GPU fallback or context bias.
    for key in list(os.environ):
        if key.startswith(("CRISPASR_COHERE_V2_", "CRISPASR_QWEN3_ASR_", "CRISPASR_PARAKEET_")):
            os.environ.pop(key)
    os.environ["CRISPASR_COHERE_V2_BATCH"] = "1"
    os.environ["CRISPASR_COHERE_V2_KSTEP"] = "0"
    pins = json.loads(args.pins.read_text())
    verify_pins(args, pins)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"schema": 1, "target": args.target, "draft": args.draft, "device": "cpu",
              "threads": args.threads, "widths": args.widths, "runs": args.runs, "warmups": args.warmups,
              "pins": pins, "probe_sha256": sha256(args.lib),
              "target_sha256": sha256(args.target_model), "pairs": [], "complete": False,
              "scope": "native target shadow stage qualification; both encoder costs included; no production speedup"}
    if args.draft == "parakeet":
        report["draft_sha256"] = sha256(args.draft_model)

    def save():
        tmp = args.output / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.output / "report.json")

    save()
    target = drafter = None
    try:
        native = Native(args.lib)
        target = native.open_target(args.target.encode(), os.fsencode(args.target_model), args.threads)
        if not target:
            raise RuntimeError("native target load failed")
        if args.draft == "parakeet":
            drafter = native.open_parakeet(os.fsencode(args.draft_model), args.threads)
            if not drafter:
                raise RuntimeError("native Parakeet load failed")

            def transcribe(pcm):
                ptr = native.parakeet(drafter, address(pcm), len(pcm))
                if not ptr:
                    raise RuntimeError("Parakeet inference failed")
                try:
                    return C.string_at(ptr).decode("utf-8", errors="strict")
                finally:
                    native.free_text(ptr)
        else:
            transcribe = Granite(args.draft_model, args.threads)
        for lang, clip in args.audio:
            path = Path(clip)
            clip_sha = sha256(path)
            pcm = read_pcm(path)
            for width in args.widths:
                for rep in range(args.runs + args.warmups):
                    start = time.perf_counter()
                    text = transcribe(pcm)
                    draft_ms = (time.perf_counter() - start) * 1000
                    if "\0" in text or not text.strip():
                        raise ValueError("empty or embedded-NUL drafter output on speech qualification clip")
                    result = Result()
                    ok = native.run(target, address(pcm), len(pcm), lang.encode(), text.encode(), width, C.byref(result))
                    row = assess(ok, result, draft_ms)
                    row.update(language=lang, audio_sha256=clip_sha, width=width, warmup=rep < args.warmups, rep=rep)
                    report["pairs"].append(row)
                    save()
                    print(lang, width, rep, row["pass"], flush=True)
            if sha256(path) != clip_sha:
                raise RuntimeError("audio changed")
        if sha256(args.target_model) != report["target_sha256"] or sha256(args.lib) != report["probe_sha256"]:
            raise RuntimeError("target or native library changed")
        if args.draft == "parakeet" and sha256(args.draft_model) != report["draft_sha256"]:
            raise RuntimeError("draft model changed")
        verify_pins(args, pins)
        report["summary"] = [{"language": lang, "width": width,
                              **aggregate([p for p in report["pairs"] if p["language"] == lang and p["width"] == width])}
                             for lang in sorted(set(lang for lang, _ in args.audio)) for width in args.widths]
        report["complete"] = True
        report["pass"] = all(row["pass"] for row in report["summary"])
        save()
        return 0 if report["pass"] else 1
    except Exception as exc:
        report["error"] = str(exc)
        save()
        raise
    finally:
        if drafter:
            native.close_parakeet(drafter)
        if target:
            native.close_target(target)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--target", choices=("qwen", "cohere"), required=True)
    p.add_argument("--target-model", type=Path, required=True)
    p.add_argument("--draft", choices=("parakeet", "granite"), required=True)
    p.add_argument("--draft-model", type=Path, required=True)
    p.add_argument("--pins", type=Path, required=True)
    p.add_argument("--audio", action="append", nargs=2, metavar=("LANG", "WAV"), required=True)
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if (args.threads < 1 or args.runs < 3 or args.warmups < 1 or
            len(set(args.widths)) != len(args.widths) or any(not 2 <= k <= 32 for k in args.widths) or
            any(lang not in ("en", "de") for lang, _ in args.audio)):
        p.error("require EN/DE clips, distinct widths 2..32, >=3 runs, >=1 warmup and >=1 thread")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
