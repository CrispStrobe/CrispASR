#!/usr/bin/env python3
"""Compare actual CPU speculative output and wall time to greedy on a reserved speech split."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

import benchmark_cohere_spec as bench
from cohere_spec_draft import edit_distance

DECODE = bench.PREFIX + "SPEC_DECODE"
TRACE = re.compile(
    r"cohere_v2: spec-decode (?P<fallback>fallback )?K=(?P<width>[0-9]+) "
    r"(?:reason=(?P<reason>[a-z]+) )?tokens=(?P<tokens>[0-9]+) forwards=(?P<forwards>[0-9]+) "
    r"accepted=(?P<accepted>[0-9]+) proposed=(?P<proposed>[0-9]+) corrections=(?P<corrections>[0-9]+) "
    r"eos=(?P<eos>[01]) draft_tokens=(?P<draft_tokens>[0-9]+) draft_ms=(?P<draft_ms>[0-9]+[.][0-9]+)"
)


def parse_trace(log, width, n):
    lines = [line for line in log.splitlines() if line.startswith("cohere_v2: spec-decode ")]
    match = TRACE.fullmatch(lines[0]) if len(lines) == 1 else None
    if not match:
        raise ValueError("missing, skipped or duplicate speculative decode")
    attrs = match.groupdict()
    fallback, reason = bool(attrs.pop("fallback")), attrs.pop("reason")
    row = {k: (float(v) if k == "draft_ms" else int(v)) for k, v in attrs.items()}
    if (row["width"] != width or row["tokens"] != n or row["eos"] != 1
            or not math.isfinite(row["draft_ms"]) or not 1 <= row["forwards"] <= n
            or row["accepted"] + row["corrections"] > row["proposed"]
            or row["proposed"] > row["forwards"] * (width - 1)
            or row["corrections"] > row["forwards"] or row["accepted"] + row["forwards"] != n):
        raise ValueError("inconsistent verifier accounting, token cap or missing EOS")
    # A legitimate blank CTC result pays the full inference and greedy cost.
    # Invalid heads and failed verification must never qualify as a benchmark.
    if fallback:
        if reason != "empty" or row["draft_tokens"] or row["proposed"]:
            raise ValueError("invalid or failed draft fallback")
    elif reason or not row["draft_tokens"]:
        raise ValueError("unexpected draft status")
    return dict(row, empty_fallback=fallback)


def words(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", unicodedata.normalize("NFKC", text).casefold().replace("’", "'"))


def compare(baseline, actual, expected, width, seconds, reference=None, teacher_drift=False):
    # Teacher targets are frozen; kernels that round differently can move a near
    # tie. With teacher_drift the live greedy run is the only comparator and the
    # row records whether it still equals the frozen targets.
    teacher_match = baseline["tokens"] == expected
    if teacher_drift:
        expected = baseline["tokens"]
    if not expected or not baseline["text"].strip() or baseline["text"] != actual["text"]:
        raise ValueError("empty or differing transcription")
    for result in (baseline, actual):
        if result["tokens"] != expected:
            raise ValueError("returned IDs differ from EOS-verified teacher targets")
        if (len(result["logprobs"]) != len(expected)
                or any(x is None or not math.isfinite(x) for x in result["logprobs"])
                or not math.isfinite(result["transcribe_ms"]) or result["transcribe_ms"] <= 0):
            raise ValueError("invalid logprobs or timing")
        phases, _, errors = bench.parse_log(result["log"], "unused")
        if (errors or len(phases) != 1 or abs(phases[0]["seconds"] - seconds) > .011
                or phases[0]["tokens"] != len(expected) or phases[0]["decode_ms"] <= 0
                or any("cohere_v2: " + t in result["log"] for t in ("spec-oracle", "spec-head ", "spec-ctc "))):
            raise ValueError("unexpected chunk, timing, recovery or shadow instrumentation")
        result["decode_ms"] = phases[0]["decode_ms"]
    if "cohere_v2: spec-decode " in baseline["log"]:
        raise ValueError("speculation in baseline")
    delta = max(abs(a - b) for a, b in zip(baseline["logprobs"], actual["logprobs"]))
    if delta > 1e-4:
        raise ValueError(f"token logprob drift {delta:g} exceeds 1e-4")
    row = parse_trace(actual["log"], width, len(expected))
    row.update(teacher_match=teacher_match, max_abs_logprob_error=delta, greedy_ms=baseline["transcribe_ms"], spec_ms=actual["transcribe_ms"],
               greedy_decode_ms=baseline["decode_ms"], spec_decode_ms=actual["decode_ms"],
               text_sha256=hashlib.sha256(actual["text"].encode()).hexdigest())
    if reference is not None:
        ref = words(reference)
        if not ref:
            raise ValueError("empty WER reference")
        row.update(reference_words=len(ref), word_errors=edit_distance(ref, words(actual["text"])))
    return row


def summary(pairs, count, warmups, runs):
    expected = {(i, j) for i in range(count) for j in range(warmups + runs)}
    if (len(pairs) != len(expected) or {(p["clip"], p["rep"]) for p in pairs} != expected
            or any(p.get("error") for p in pairs)):
        raise ValueError("failed or incomplete paired coverage")
    measured = [p for p in pairs if p["rep"] >= warmups]
    out = {k: sum(p[k] for p in measured) for k in ("tokens", "forwards", "accepted", "proposed", "corrections",
                                                     "empty_fallback", "greedy_ms", "spec_ms")}
    out["pairs"] = len(measured)
    out["pairs_with_proposals"] = sum(p["proposed"] > 0 for p in measured)
    out["teacher_drift_clips"] = len({p["clip"] for p in pairs if not p["teacher_match"]})
    out["max_abs_logprob_error"] = max(p["max_abs_logprob_error"] for p in pairs)
    out["total_wall_ratio"] = out["greedy_ms"] / out["spec_ms"]
    out["paired_wall_ratio"] = bench.stats([p["greedy_ms"] / p["spec_ms"] for p in measured])
    out["paired_decode_ratio"] = bench.stats([p["greedy_decode_ms"] / p["spec_decode_ms"] for p in measured])
    out["draft_ms"] = bench.stats([p["draft_ms"] for p in measured])
    for key in ("greedy_ms", "spec_ms"):
        out["per_call_" + key] = bench.stats([p[key] for p in measured])
    first = [p for p in measured if p["rep"] == warmups]
    if "reference_words" in first[0]:
        out["reference_words"] = sum(p["reference_words"] for p in first)
        out["word_errors"] = sum(p["word_errors"] for p in first)
        out["both_wer"] = out["word_errors"] / out["reference_words"]
    return out


def load_references(path, clips):
    def unique(items):
        mapping = dict(items)
        if len(mapping) != len(items):
            raise ValueError("duplicate WER reference key")
        return mapping

    refs = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if (not isinstance(refs, dict) or len(refs) != len(clips)
            or set(refs) != {p.stem for p in clips}
            or not all(isinstance(s, str) and words(s) for s in refs.values())):
        raise ValueError("WER references must contain exactly the eligible, unique test WAV stems")
    return refs



def bind_reference_receipt(path, references, pins, holdout, language):
    """Optional independent reference receipt gate; never infer rights from text."""
    from cohere_spec_extract import read_json, require_hash, require_text
    receipt = read_json(path)
    if (not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int
            or receipt["schema_version"] != 1 or receipt.get("ready_for_wer") is not True
            or references is None or receipt.get("reference_file") != references.name
            or receipt.get("reference_sha256") != pins.get("references")
            or receipt.get("audio_manifest_sha256") != pins.get("heldout_audio_manifest")
            or receipt.get("feature_manifest_sha256") != pins.get("heldout_features")
            or receipt.get("teacher_sha256") != pins.get("model")
            or receipt.get("language") != language):
        raise ValueError("WER reference receipt identity mismatch")
    excluded = receipt.get("excluded")
    if (not isinstance(excluded, list) or type(receipt.get("selected_test")) is not int
            or receipt["selected_test"] != holdout["test_audio_eligible"]
            or len(excluded) != holdout["test_audio_excluded"]
            or receipt.get("reserved_test") != receipt["selected_test"] + len(excluded)):
        raise ValueError("WER reference receipt test partition mismatch")
    require_hash(receipt.get("source_sha256"), "WER reference source")
    for key in ("source", "license", "license_url", "attribution"):
        require_text(receipt.get(key), "WER reference " + key)
    return receipt


def run(args):
    # This is a standalone CLI. Never inherit head, batch or tuning settings.
    for key in list(os.environ):
        if key.startswith(bench.PREFIX):
            del os.environ[key]
    os.environ.update({bench.PREFIX + k: v for k, v in {"BATCH": "1", "BENCH": "1", "KSTEP": "0",
                       "STEP_CACHE": "0", "CPU_BLAS": "0", "GRAPH_CACHE": "0", "FLASH": "0"}.items()})
    files = {k: v for k, v in vars(args).items() if isinstance(v, Path) and v.is_file()}
    pins = {k: bench.sha256(v) for k, v in files.items()}
    holdout, clips = bench.bind_holdout(args)
    refs = load_references(args.references, clips) if args.references else None
    receipt_path = getattr(args, "reference_receipt", None)
    reference_receipt = (bind_reference_receipt(receipt_path, args.references, pins, holdout, args.language)
                         if receipt_path else None)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, complete=False, passed=False, scope="resident native CPU greedy vs real decode",
                  sha256=pins, threads=args.threads, language=args.language, build=args.build_revision,
                  model_revision=args.model_revision, device_label=args.device_label, width=args.width,
                  warmups=args.warmups, runs=args.runs, allow_teacher_drift=args.allow_teacher_drift,
                  heldout=holdout, pairs=[])
    if reference_receipt is not None:
        report["human_reference_receipt"] = reference_receipt

    def save():
        tmp = args.output / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.output / "report.json")

    save()
    native = None
    try:
        os.environ[bench.HEAD_PATH] = str(args.head.resolve())
        os.environ[DECODE] = str(args.width)
        startup = args.output / "startup.log"
        with bench.stderr_log(startup):
            native = bench.Native(args.lib.resolve(), args.model.resolve(), args.threads, "cpu", False)
        log = startup.read_text(errors="replace")
        match = bench.BACKEND_RE.search(log)
        if not match or match[1].strip().lower() != "cpu" or "loaded local spec-head (CPU)" not in log:
            raise ValueError("missing CPU/head initialization proof")
        for i, (path, (audio_sha, targets)) in enumerate(clips.items()):
            pcm = bench.read_pcm(path)
            if bench.sha256(path) != audio_sha:
                raise ValueError("changed held-out WAV")
            for rep in range(args.runs + args.warmups):
                arms = {}
                order = ("greedy", "spec") if (i + rep) % 2 == 0 else ("spec", "greedy")
                for arm in order:
                    if arm == "spec":
                        os.environ[DECODE] = str(args.width)
                    else:
                        os.environ.pop(DECODE, None)
                    logfile = args.output / f"{i}-{rep}-{arm}.log"
                    with bench.stderr_log(logfile):
                        result = native.transcribe(pcm, args.language, False)
                    result["log"] = logfile.read_text(errors="replace")
                    arms[arm] = result
                pair = dict(clip=i, rep=rep, audio_sha256=audio_sha, order=list(order))
                try:
                    pair.update(compare(arms["greedy"], arms["spec"], targets, args.width, len(pcm)/16000,
                                        refs[path.stem] if refs else None, args.allow_teacher_drift))
                except ValueError as exc:
                    pair["error"] = str(exc)
                report["pairs"].append(pair)
                save()
                print(i, rep, pair.get("error", "exact"), pair.get("proposed"), flush=True)
        if (any(bench.sha256(p) != pins[k] for k, p in files.items())
                or any(bench.sha256(p) != vals[0] for p, vals in clips.items())):
            raise ValueError("benchmark input changed")
        report["summary"] = summary(report["pairs"], len(clips), args.warmups, args.runs)
        report.update(complete=True, passed=True)
        save()
    except Exception as exc:
        report["error"] = str(exc)
        save()
        raise
    finally:
        if native is not None:
            native.close()
        os.environ.pop(DECODE, None)
        os.environ.pop(bench.HEAD_PATH, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "lib", "training-dir", "heldout-features", "heldout-audio-manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("model-revision", "build-revision", "device-label"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--references", type=Path, help="optional JSON map of eligible test WAV stems to human text")
    parser.add_argument("--reference-receipt", type=Path, help="optional pinned held-out reference provenance receipt")
    parser.add_argument("--language", choices=("en", "de"), default="en")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--allow-teacher-drift", action="store_true",
                        help="compare with live greedy only, and count clips that left the frozen teacher tokens")
    # K=3 and K=6 fill whole three-row tiles where the CPU verifier needs them.
    parser.add_argument("--width", type=int, choices=sorted({3, 6, *bench.WIDTHS}), default=8)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    args.head = args.training_dir / "head.gguf"
    if args.reference_receipt and not args.references:
        parser.error("--reference-receipt requires --references")
    if not 1 <= args.threads <= 256 or args.runs < 3 or args.warmups < 1:
        parser.error("require 1..256 threads, at least three measured pairs and one warmup")
    if sys.platform not in ("linux", "darwin"):
        parser.error("native capture requires a POSIX host")
    run(args)


if __name__ == "__main__":
    main()
