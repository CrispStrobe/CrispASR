#!/usr/bin/env python3
"""Compare actual CPU speculative output and wall time to greedy on a reserved speech split."""
import argparse
import hashlib
import itertools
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
STRICT_TUNING = {"BATCH": "1", "KSTEP": "0", "STEP_CACHE": "0", "CPU_BLAS": "0",
                 "GRAPH_CACHE": "0", "FLASH": "0"}


def configure_arm(arm, head, width):
    """Set both initialization-time and request-time flags; never inherit a draft or tuning."""
    if arm not in ("greedy", "spec", "default"):
        raise ValueError("unknown benchmark arm")
    for key in list(os.environ):
        if key.startswith(bench.PREFIX):
            del os.environ[key]
    os.environ[bench.PREFIX + "BENCH"] = "1"
    if arm != "default":
        os.environ.update({bench.PREFIX + k: v for k, v in STRICT_TUNING.items()})
        os.environ[bench.HEAD_PATH] = str(head.resolve())
    if arm == "spec":
        os.environ[DECODE] = str(width)


def arm_order(clip, rep, compare_defaults):
    if not compare_defaults:
        return ("greedy", "spec") if (clip + rep) % 2 == 0 else ("spec", "greedy")
    # Cycle all six permutations, shifting the starting order across clips.
    return tuple(itertools.permutations(("greedy", "spec", "default")))[(clip + rep) % 6]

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


def validate_result(result, expected, seconds):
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


def compare_default(default, actual, expected, seconds):
    validate_result(default, expected, seconds)
    if default["text"] != actual["text"] or "cohere_v2: spec-decode " in default["log"]:
        raise ValueError("default baseline text differs or contains speculation")
    delta = max(abs(a - b) for a, b in zip(default["logprobs"], actual["logprobs"]))
    if delta > 1e-4:
        raise ValueError(f"default token logprob drift {delta:g} exceeds 1e-4")
    return dict(default_ms=default["transcribe_ms"], default_decode_ms=default["decode_ms"],
                default_max_abs_logprob_error=delta)


def compare(baseline, actual, expected, width, seconds, reference=None, teacher_drift=False, default=None):
    # Teacher targets are frozen; kernels that round differently can move a near
    # tie. With teacher_drift the live greedy run is the only comparator and the
    # row records whether it still equals the frozen targets.
    teacher_match = baseline["tokens"] == expected
    if teacher_drift:
        expected = baseline["tokens"]
    if not expected or not baseline["text"].strip() or baseline["text"] != actual["text"]:
        raise ValueError("empty or differing transcription")
    for result in (baseline, actual):
        validate_result(result, expected, seconds)
    if "cohere_v2: spec-decode " in baseline["log"]:
        raise ValueError("speculation in baseline")
    delta = max(abs(a - b) for a, b in zip(baseline["logprobs"], actual["logprobs"]))
    if delta > 1e-4:
        raise ValueError(f"token logprob drift {delta:g} exceeds 1e-4")
    row = parse_trace(actual["log"], width, len(expected))
    row.update(teacher_match=teacher_match, max_abs_logprob_error=delta, greedy_ms=baseline["transcribe_ms"], spec_ms=actual["transcribe_ms"],
               greedy_decode_ms=baseline["decode_ms"], spec_decode_ms=actual["decode_ms"],
               text_sha256=hashlib.sha256(actual["text"].encode()).hexdigest())
    if default is not None:
        row.update(compare_default(default, actual, expected, seconds))
    if reference is not None:
        ref = words(reference)
        if not ref:
            raise ValueError("empty WER reference")
        row.update(reference_words=len(ref), word_errors=edit_distance(ref, words(actual["text"])))
    return row


def summary(pairs, count, warmups, runs, compare_defaults=False, correctness_only=False,
            development_validation=False):
    if correctness_only and (not compare_defaults or warmups != 0 or runs != 1):
        raise ValueError("correctness-only needs one full three-arm pass")
    expected = {(i, j) for i in range(count) for j in range(warmups + runs)}
    if (count < 1 or len(pairs) != len(expected) or {(p["clip"], p["rep"]) for p in pairs} != expected
            or any(p.get("error") for p in pairs)):
        raise ValueError("failed or incomplete paired coverage")
    measured = [p for p in pairs if p["rep"] >= warmups]
    out = {k: sum(p[k] for p in measured) for k in ("tokens", "forwards", "accepted", "proposed", "corrections",
                                                     "empty_fallback")}
    out["pairs"] = len(measured)
    out["pairs_with_proposals"] = sum(p["proposed"] > 0 for p in measured)
    out["teacher_drift_clips"] = len({p["clip"] for p in pairs if not p["teacher_match"]})
    out["max_abs_logprob_error"] = max(p["max_abs_logprob_error"] for p in pairs)
    if correctness_only and (out["teacher_drift_clips"] or (not development_validation and any(
            type(p.get("reference_words")) is not int or p["reference_words"] < 1 or
            type(p.get("word_errors")) is not int or p["word_errors"] < 0 for p in pairs))):
        raise ValueError("correctness-only requires frozen teacher IDs and complete human WER coverage")
    if not correctness_only:
        out.update({k: sum(p[k] for p in measured) for k in ("greedy_ms", "spec_ms")})
        out["total_wall_ratio"] = out["greedy_ms"] / out["spec_ms"]
        out["paired_wall_ratio"] = bench.stats([p["greedy_ms"] / p["spec_ms"] for p in measured])
        out["paired_decode_ratio"] = bench.stats([p["greedy_decode_ms"] / p["spec_decode_ms"] for p in measured])
        out["draft_ms"] = bench.stats([p["draft_ms"] for p in measured])
        for key in ("greedy_ms", "spec_ms"):
            out["per_call_" + key] = bench.stats([p[key] for p in measured])
    if compare_defaults:
        if any(not all(k in p and math.isfinite(p[k]) and p[k] > 0 for k in ("default_ms", "default_decode_ms"))
               or not 0 <= p.get("default_max_abs_logprob_error", math.inf) <= 1e-4 for p in pairs):
            raise ValueError("failed or incomplete production-default coverage")
        out["default_max_abs_logprob_error"] = max(p["default_max_abs_logprob_error"] for p in pairs)
        if not correctness_only:
            out["default_ms"] = sum(p["default_ms"] for p in measured)
            out["default_total_wall_ratio"] = out["default_ms"] / out["spec_ms"]
            out["default_paired_wall_ratio"] = bench.stats([p["default_ms"] / p["spec_ms"] for p in measured])
            out["default_paired_decode_ratio"] = bench.stats([p["default_decode_ms"] / p["spec_decode_ms"] for p in measured])
            out["per_call_default_ms"] = bench.stats([p["default_ms"] for p in measured])
    first = [p for p in measured if p["rep"] == warmups]
    if "reference_words" in first[0]:
        out["reference_words"] = sum(p["reference_words"] for p in first)
        out["word_errors"] = sum(p["word_errors"] for p in first)
        out["both_wer"] = out["word_errors"] / out["reference_words"]
        if compare_defaults:
            out["default_wer"] = out["both_wer"]  # exact text equality was required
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


def bind_validation(args):
    """Select only validation WAVs/features from the exact complete extraction.

    The audio manifest is already bound by the fully validated extraction and
    checkpoint. Verify its digest before parsing, then open only val WAVs and
    val feature arrays (compact vocabulary verification may read train arrays).
    Never use bind_holdout/evaluate_test or load_input, which open test data.
    """
    import cohere_spec_draft as draft
    from cohere_spec_extract import local_file, read_json, read_pcm, require_text, require_hash

    manifest = local_file(args.heldout_features)
    audio = local_file(args.heldout_audio_manifest)
    training = args.training_dir.resolve()
    data = draft.manifest_dataset(manifest, validate_arrays=False)
    data, _, _, pins = draft.verified_checkpoint(data, training)
    if (bench.sha256(args.model) != data.teacher_sha256 or
            bench.sha256(args.head) != pins["head_sha256"]):
        raise ValueError("benchmark teacher/head does not match validation checkpoint")
    metadata = read_json(manifest)
    audio_sha = bench.sha256(audio)
    if (bench.sha256(manifest) != data.sha256 or
            metadata.get("audio_manifest_sha256") != audio_sha):
        raise ValueError("validation feature/audio manifest digest mismatch")
    sources = read_json(audio)
    if (data.language != args.language or sources.get("language", args.language) != args.language or
            sources.get("teacher_sha256") != data.teacher_sha256 or
            sources.get("schema_version") != 1 or sources.get("complete", True) is not True):
        raise ValueError("validation teacher or language mismatch")
    selected = {sample.id: sample for sample in data.samples if sample.split == "val"}
    eligible = {row["id"]: row for row in metadata["samples"] if row["split"] == "val"}
    excluded = {row["id"]: row for row in metadata.get("excluded", []) if row["split"] == "val"}
    if not selected or selected.keys() != eligible.keys() or selected.keys() & excluded.keys():
        raise ValueError("invalid validation partition")
    clips, seen = {}, set()
    for row in sources["samples"]:
        if row["split"] != "val":
            continue
        ident = row["id"]
        match = eligible.get(ident) or excluded.get(ident)
        if (ident in seen or match is None or row.get("language") != args.language or
                row.get("mode") != "verbatim" or
                any(row.get(k) != match.get(k) for k in ("audio_sha256", "group"))):
            raise ValueError("validation clip missing from extracted feature/exclusion manifest")
        seen.add(ident)
        if ident in excluded:
            require_text(match.get("reason"), "validation exclusion reason")
            continue
        rel = Path(require_text(row.get("path"), "validation WAV path"))
        if rel.is_absolute():
            raise ValueError("absolute validation WAV path")
        path = local_file(audio.parent / rel)
        if audio.parent not in path.parents or path in clips:
            raise ValueError("duplicate or escaping validation WAV")
        sha = require_hash(row.get("audio_sha256"), "validation WAV digest")
        pcm = read_pcm(path, sha)
        if hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest() != match.get("pcm_sha256"):
            raise ValueError("validation clip PCM digest differs from extracted features")
        _, targets = draft.read_sample(data, selected[ident])
        clips[path] = (sha, targets.tolist())
    if seen != selected.keys() | excluded.keys() or len(clips) != len(selected):
        raise ValueError("validation split selection mismatch")
    if bench.sha256(manifest) != data.sha256 or bench.sha256(audio) != audio_sha:
        raise ValueError("validation manifests changed")
    return dict(split="val", samples=len(selected), excluded=len(excluded),
                audio_manifest_sha256=audio_sha, feature_manifest_sha256=data.sha256,
                teacher_sha256=data.teacher_sha256, **pins), clips


def run(args):
    # This is a standalone CLI. Never inherit head, batch or tuning settings.
    compare_defaults = getattr(args, "compare_defaults", False)
    correctness_only = getattr(args, "correctness_only", False)
    development_validation = getattr(args, "development_validation", False)
    if development_validation and (not compare_defaults or args.references or args.reference_receipt or
                                   args.allow_teacher_drift):
        raise ValueError("development validation requires three arms, frozen IDs and no test references")
    if correctness_only and (not compare_defaults or
                             (not development_validation and (not args.references or not args.reference_receipt)) or
                             args.warmups != 0 or args.runs != 1):
        raise ValueError("correctness-only requires three arms, frozen reference receipt and one full pass")
    if compare_defaults and args.allow_teacher_drift:
        raise ValueError("default qualification requires frozen teacher IDs")
    configure_arm("spec", args.head, args.width)
    files = {k: v for k, v in vars(args).items() if isinstance(v, Path) and v.is_file()}
    pins = {k: bench.sha256(v) for k, v in files.items()}
    holdout, clips = bind_validation(args) if development_validation else bench.bind_holdout(args)
    refs = load_references(args.references, clips) if args.references else None
    receipt_path = getattr(args, "reference_receipt", None)
    reference_receipt = (bind_reference_receipt(receipt_path, args.references, pins, holdout, args.language)
                         if receipt_path else None)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, complete=False, passed=False, scope="resident native CPU greedy vs real decode",
                  sha256=pins, threads=args.threads, language=args.language, build=args.build_revision,
                  model_revision=args.model_revision, device_label=args.device_label, width=args.width,
                  warmups=args.warmups, runs=args.runs, allow_teacher_drift=args.allow_teacher_drift,
                  pairs=[], compare_defaults=compare_defaults,
                  evaluation_mode=("development-validation-" if development_validation else "") +
                                  ("correctness-only" if correctness_only else "paired-timing"),
                  timing_sample=not correctness_only,
                  resident_contexts=2 if compare_defaults and not correctness_only else 1,
                  strict_tuning=STRICT_TUNING,
                  default_tuning={} if compare_defaults else None,
                  benchmark_source_sha256=bench.sha256(Path(__file__)))
    if development_validation:
        report.update(validation=holdout, production_qualified=False)
    else:
        report["heldout"] = holdout
    if reference_receipt is not None:
        report["human_reference_receipt"] = reference_receipt

    def save():
        tmp = args.output / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.output / "report.json")

    def initialize(arm):
        configure_arm(arm, args.head, args.width)
        startup = args.output / ("default-startup.log" if arm == "default" else "startup.log")
        with bench.stderr_log(startup):
            context = bench.Native(args.lib.resolve(), args.model.resolve(), args.threads, "cpu", False)
        try:
            log = startup.read_text(errors="replace")
            match = bench.BACKEND_RE.search(log)
            head_ok = ("spec-head" not in log if arm == "default" else "loaded local spec-head (CPU)" in log)
            if not match or match[1].strip().lower() != "cpu" or not head_ok:
                raise ValueError(f"missing CPU/{arm} initialization proof")
            report.setdefault("startup_options", {})["default" if arm == "default" else "strict"] = [
                line for line in log.splitlines() if line.startswith("cohere_v2: options:")]
            return context
        except Exception:
            context.close()
            raise

    def audio(path, audio_sha):
        pcm = bench.read_pcm(path)
        if bench.sha256(path) != audio_sha:
            raise ValueError("changed held-out WAV")
        return pcm

    def transcribe(context, pcm, i, rep, arm):
        configure_arm(arm, args.head, args.width)
        logfile = args.output / f"{i}-{rep}-{arm}.log"
        load = list(os.getloadavg())
        with bench.stderr_log(logfile):
            result = context.transcribe(pcm, args.language, False)
        result["log"] = logfile.read_text(errors="replace")
        return result, load

    save()
    native = default_native = None
    try:
        default_results = {}
        if correctness_only:
            # Correctness is not a timing experiment. Finish and release the no-head
            # context before opening the strict one, avoiding overlapping model RAM.
            default_native = initialize("default")
            save()
            for i, (path, (audio_sha, _)) in enumerate(clips.items()):
                default_results[i] = transcribe(default_native, audio(path, audio_sha), i, 0, "default")
            default_native.close()
            default_native = None
        native = initialize("spec")
        if compare_defaults and not correctness_only:
            default_native = initialize("default")
        save()
        for i, (path, (audio_sha, targets)) in enumerate(clips.items()):
            pcm = audio(path, audio_sha)
            for rep in range(args.runs + args.warmups):
                arms, loads = {}, {}
                if correctness_only:
                    arms["default"], loads["default"] = default_results.pop(i)
                    order = ("default", *arm_order(i, rep, False))
                else:
                    order = arm_order(i, rep, compare_defaults)
                for arm in order:
                    if arm in arms:
                        continue  # default already ran in its now-released context
                    context = default_native if arm == "default" else native
                    arms[arm], loads[arm] = transcribe(context, pcm, i, rep, arm)
                pair = dict(clip=i, rep=rep, audio_sha256=audio_sha, order=list(order), loadavg=loads)
                try:
                    pair.update(compare(arms["greedy"], arms["spec"], targets, args.width, len(pcm)/16000,
                                        refs[path.stem] if refs else None, args.allow_teacher_drift, arms.get("default")))
                except ValueError as exc:
                    pair["error"] = str(exc)
                report["pairs"].append(pair)
                save()
                print(i, rep, pair.get("error", "exact"), pair.get("proposed"), flush=True)
        if (any(bench.sha256(p) != pins[k] for k, p in files.items())
                or any(bench.sha256(p) != vals[0] for p, vals in clips.items())):
            raise ValueError("benchmark input changed")
        if development_validation:
            for name in ("training_report", "head", "weights"):
                filename = {"training_report": "training-report.json", "head": "head.gguf", "weights": "weights.npz"}[name]
                if bench.sha256(args.training_dir / filename) != holdout[name + "_sha256"]:
                    raise ValueError("validation checkpoint changed")
        report["summary"] = summary(report["pairs"], len(clips), args.warmups, args.runs, compare_defaults,
                                    correctness_only, development_validation)
        report.update(complete=True, passed=True)
        save()
    except Exception as exc:
        report["error"] = str(exc)
        save()
        raise
    finally:
        if default_native is not None:
            default_native.close()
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
    parser.add_argument("--compare-defaults", action="store_true",
                        help="interleave a third, no-head native default CPU arm (two resident contexts; extra RAM)")
    parser.add_argument("--allow-teacher-drift", action="store_true",
                        help="compare with live greedy only, and count clips that left the frozen teacher tokens")
    # K=3 and K=6 fill whole three-row tiles where the CPU verifier needs them.
    parser.add_argument("--width", type=int, choices=sorted({3, 6, *bench.WIDTHS}), default=8)
    parser.add_argument("--development-validation", action="store_true",
                        help="validation-only development audit; no test arrays/WAVs or release qualification")
    parser.add_argument("--correctness-only", action="store_true",
                        help="single full three-arm WER/exactness audit, without timing aggregates; requires pinned references")
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--runs", type=int)
    args = parser.parse_args()
    args.head = args.training_dir / "head.gguf"
    if args.compare_defaults and args.allow_teacher_drift:
        parser.error("--compare-defaults requires frozen teacher IDs; incompatible with --allow-teacher-drift")
    if args.reference_receipt and not args.references:
        parser.error("--reference-receipt requires --references")
    if args.development_validation and (not args.compare_defaults or args.references or args.reference_receipt):
        parser.error("--development-validation requires --compare-defaults and no test references")
    if args.correctness_only:
        if (not args.compare_defaults or
                (not args.development_validation and (not args.references or not args.reference_receipt))
                or args.warmups is not None or args.runs is not None):
            parser.error("--correctness-only requires --compare-defaults and pinned references, without --runs/--warmups")
        args.warmups, args.runs = 0, 1
    else:
        args.warmups = 1 if args.warmups is None else args.warmups
        args.runs = 3 if args.runs is None else args.runs
        if args.runs < 3 or args.warmups < 1:
            parser.error("timing requires at least three measured pairs and one warmup")
    if not 1 <= args.threads <= 256:
        parser.error("require 1..256 threads")
    if sys.platform not in ("linux", "darwin"):
        parser.error("native capture requires a POSIX host")
    run(args)


if __name__ == "__main__":
    main()
