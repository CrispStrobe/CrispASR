#!/usr/bin/env python3
"""Bounded, reproducible Cohere v2 overlap A/B through the direct native API.

Each invocation loads one model/context. Use identical input manifests and
alternate the arms across separate invocations. Timings exclude model loading
and a short warm-up. References must be independently supplied human text.
"""

import argparse
import ctypes as C
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import unicodedata

from benchmark_cohere_spec import Native, read_pcm, sha256, stderr_log

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def text_units(text):
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    matches = list(WORD.finditer(text))
    result = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        gap = text[match.end():end]
        # A decimal point without surrounding space is not a sentence break.
        decimal = (gap == "." and match.group().isdigit() and i + 1 < len(matches)
                   and matches[i + 1].group().isdigit())
        terminal = bool(re.search(r"[.!?…]", gap)) and not decimal
        result.append((match.group(), match.group().casefold(), terminal))
    return result


def score_text(reference, hypothesis):
    """Minimum edit alignment; punctuation/case scored only on lexical matches.

    Sentence breaks are compared only between adjacent aligned matching words
    or at a matching final word, to avoid counting lexical edits twice.
    These mechanical punctuation scores are diagnostics, not semantic labels.
    """
    ref, hyp = text_units(reference), text_units(hypothesis)
    if not ref:
        raise ValueError("empty lexical reference")
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j - 1] + (ref[i - 1][1] != hyp[j - 1][1]),
                           dp[i - 1][j] + 1, dp[i][j - 1] + 1)
    i, j = n, m
    counts = dict(substitutions=0, deletions=0, insertions=0)
    matched = {}
    while i or j:
        cost = int(ref[i - 1][1] != hyp[j - 1][1]) if i and j else 0
        if i and j and dp[i][j] == dp[i - 1][j - 1] + cost:
            if cost:
                counts["substitutions"] += 1
            else:
                matched[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            counts["deletions"] += 1
            i -= 1
        else:
            counts["insertions"] += 1
            j -= 1
    casing = sum(ref[i][0] != hyp[j][0] for i, j in matched.items())
    compared = false_breaks = missing_breaks = 0
    for i, j in matched.items():
        adjacent = matched.get(i + 1) == j + 1
        both_final = i == n - 1 and j == m - 1
        if not (adjacent or both_final):
            continue
        compared += 1
        false_breaks += int(not ref[i][2] and hyp[j][2])
        missing_breaks += int(ref[i][2] and not hyp[j][2])
    errors = sum(counts.values())
    return dict(reference_words=n, hypothesis_words=m, word_errors=errors,
                wer=errors / n, **counts, casing_errors=casing,
                casing_compared=len(matched), false_sentence_breaks=false_breaks,
                missing_sentence_breaks=missing_breaks, sentence_gaps_compared=compared)


def integrity(result, seconds):
    errors = []
    if not result["text"].strip() or not result["tokens"]:
        errors.append("empty transcript/tokens")
    if len(result["tokens"]) != len(result["logprobs"]):
        errors.append("token/logprob length mismatch")
    if any(v is None or not math.isfinite(v) for v in result["logprobs"]):
        errors.append("non-finite token logprob")
    if result["align_error"]:
        errors.append("native alignment diagnostic: " + result["align_error"])
    words = result["words"]
    if not words:
        errors.append("no word timestamps")
    for i, (word, start, end) in enumerate(words):
        if (not word or not math.isfinite(start) or not math.isfinite(end)
                or start < -1e-5 or end < start or end > seconds + .02):
            errors.append(f"invalid word span {i}")
        if i and start < words[i - 1][2] - .001:
            errors.append(f"overlapping/reversed word span {i}")
    if ([x[1] for x in text_units(result["text"])] !=
            [x[1] for x in text_units(" ".join(w[0] for w in words))]):
        errors.append("transcript/timed-word lexical mismatch")
    return errors


def main():
    import resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("raw", "casing", "overlap"), required=True)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    if args.beam < 1 or args.threads < 1:
        parser.error("beam and threads must be positive")
    manifest = json.loads(args.manifest.read_text())
    cases = manifest["cases"]
    if args.case:
        cases = [case for case in cases if case["id"] in args.case]
    if not cases:
        parser.error("no selected cases")
    # Prevent ambient speculative, chunk-size or batching options contaminating
    # the comparison. Bound memory: one chunk and one CPU worker, no packed copy.
    for name in list(os.environ):
        if name.startswith("CRISPASR_COHERE_V2_"):
            del os.environ[name]
    settings = {
        "CRISPASR_COHERE_V2_BATCH": "1",
        "CRISPASR_COHERE_V2_BOUNDARY_FIX": "0" if args.arm == "raw" else "1",
        "CRISPASR_COHERE_V2_OVERLAP": "4" if args.arm == "overlap" else "0",
        "CRISPASR_COHERE_V2_DEBUG": "1",
        "CRISPASR_COHERE_V2_BENCH": "1",
        "CRISPASR_COHERE_V2_PACKED_HEAD": "0",
        "CRISPASR_GGUF_REPACK": "0",
    }
    os.environ.update(settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_dir = args.output.parent / (args.output.stem + "-logs")
    log_dir.mkdir(exist_ok=True)
    receipt = dict(schema=1, complete=False, expected_case_ids=[c["id"] for c in cases],
                   arm=args.arm, beam=args.beam, threads=args.threads,
                   repetition=args.rep, settings=settings,
                   model_file=args.model.name, model_sha256=sha256(args.model),
                   library_sha256=sha256(args.library),
                   benchmark_script_sha256=sha256(Path(__file__)),
                   manifest_sha256=sha256(args.manifest), cases=[])
    start = time.perf_counter()
    with stderr_log(log_dir / "load.log"):
        native = Native(args.library, args.model, args.threads, "cpu", True)
    receipt["load_ms"] = (time.perf_counter() - start) * 1000
    try:
        setter = native.lib.cohere_v2_set_beam_size
        setter.argtypes, setter.restype = [C.c_void_p, C.c_int], None
        setter(native.ctx, args.beam)
        first = read_pcm(args.manifest.parent / cases[0]["audio"])
        warm = (C.c_float * min(len(first), 6 * 16000))(*first[:6 * 16000])
        with stderr_log(log_dir / "warmup.log"):
            receipt["warmup_ms"] = native.transcribe(warm, cases[0]["language"], True)["transcribe_ms"]
        for case in cases:
            path = args.manifest.parent / case["audio"]
            pcm = read_pcm(path)
            seconds = len(pcm) / 16000
            log_path = log_dir / (case["id"] + ".log")
            with stderr_log(log_path):
                result = native.transcribe(pcm, case["language"], True)
            log = log_path.read_text(errors="replace")
            result.update(id=case["id"], language=case["language"], seconds=seconds,
                          audio_sha256=sha256(path),
                          scores=score_text(case["reference"], result["text"]),
                          integrity_errors=integrity(result, seconds),
                          native_log=log,
                          fallback_count=log.count("overlap alignment failed; retrying"),
                          stitch_count=len(re.findall(r"overlap [0-9.]+-[0-9.]+ s:", log)),
                          recovery_count=log.count("repetitive decode"))
            receipt["cases"].append(result)
            args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps({"id": case["id"], "arm": args.arm, "beam": args.beam,
                              "ms": result["transcribe_ms"], "scores": result["scores"],
                              "fallbacks": result["fallback_count"],
                              "integrity_errors": result["integrity_errors"]}), flush=True)
        receipt["complete"] = True
    finally:
        native.close()
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        receipt["process_peak_rss_kib"] = peak / 1024 if sys.platform == "darwin" else peak
        args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
