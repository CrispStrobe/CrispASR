#!/usr/bin/env python3
"""Resident, paired Cohere v2 speculative shadow benchmark (standard library only)."""

import argparse
from contextlib import contextmanager
import ctypes as C
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import sys
import time
import wave
import array

PREFIX = "CRISPASR_COHERE_V2_"
ORACLE = PREFIX + "SPEC_ORACLE"
CTC = PREFIX + "SPEC_CTC"
HEAD_PATH = PREFIX + "SPEC_HEAD"
HEAD_K = PREFIX + "SPEC_HEAD_K"
DRAFT_TAGS = ("spec-ctc", "spec-head")
WIDTHS = (2, 4, 8, 16, 32)
PHASE_RE = re.compile(
    r"^cohere_v2: bench ([\d.]+) s audio: mel ([\d.]+) ms, encoder ([\d.]+) ms, "
    r"decode ([\d.]+) ms \((\d+) tokens, [\d.]+ ms/token\), timestamps ([\d.]+) ms$"
)
BACKEND_RE = re.compile(r"^cohere_v2: encoder .*?, backend (.+)$", re.M)
FIELDS = ("K", "tokens", "forwards", "accepted", "proposed", "corrections",
          "exact", "eos", "prefill_ms", "greedy_ms", "replay_ms")
FLOAT_FIELDS = {"prefill_ms", "greedy_ms", "replay_ms", "draft_ms"}


class Params(C.Structure):
    # src/cohere_v2.h — direct native API for the raw generated token IDs.
    _fields_ = [
        ("n_threads", C.c_int), ("verbosity", C.c_int), ("use_gpu", C.c_bool),
        ("max_new_tokens", C.c_int), ("word_timestamps", C.c_bool),
        ("timestamp_mode", C.c_int), ("beam_size", C.c_int),
    ]


class Word(C.Structure):
    _fields_ = [("text", C.c_char_p), ("t0", C.c_float), ("t1", C.c_float)]


class Result(C.Structure):
    _fields_ = [
        ("text", C.c_char_p), ("language", C.c_char * 16),
        ("n_tokens", C.c_int), ("tokens", C.POINTER(C.c_int32)),
        ("token_logprobs", C.POINTER(C.c_float)),
        ("n_words", C.c_int), ("words", C.POINTER(Word)), ("align_error", C.c_char_p),
    ]


class Native:
    def __init__(self, path, model, threads, device, timestamps):
        self.lib = C.CDLL(str(path))
        lib = self.lib

        def bind(name, args, restype):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, restype

        if hasattr(lib, "crispasr_set_gpu_backend"):
            bind("crispasr_set_gpu_backend", [C.c_char_p], None)
            lib.crispasr_set_gpu_backend(device.encode())
        elif device != "cpu":
            raise RuntimeError("native probe lacks explicit GPU backend selector")
        bind("cohere_v2_context_default_params", [], Params)
        bind("cohere_v2_init_from_file", [C.c_char_p, Params], C.c_void_p)
        bind("cohere_v2_free", [C.c_void_p], None)
        bind("cohere_v2_set_batch_workers", [C.c_void_p, C.c_int], None)
        bind("cohere_v2_transcribe_with_timestamps",
             [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.c_char_p,
              C.c_char_p, C.c_bool], C.POINTER(Result))
        bind("cohere_v2_result_free", [C.POINTER(Result)], None)
        params = lib.cohere_v2_context_default_params()
        params.n_threads, params.verbosity = threads, 1
        params.use_gpu, params.word_timestamps = device != "cpu", timestamps
        params.beam_size = 1
        self.ctx = lib.cohere_v2_init_from_file(os.fsencode(model), params)
        if not self.ctx:
            raise RuntimeError("native Cohere v2 init failed")
        lib.cohere_v2_set_batch_workers(self.ctx, 1)

    def close(self):
        if self.ctx:
            self.lib.cohere_v2_free(self.ctx)
            self.ctx = None

    def transcribe(self, pcm, language, timestamps):
        start = time.perf_counter()
        ptr = self.lib.cohere_v2_transcribe_with_timestamps(
            self.ctx, pcm, len(pcm), language.encode(), b"verbatim", timestamps)
        elapsed = (time.perf_counter() - start) * 1000
        if not ptr:
            raise RuntimeError("native transcribe failed")
        try:
            r = ptr.contents
            if (r.n_tokens < 0 or r.n_words < 0
                    or (r.n_tokens and (not r.tokens or not r.token_logprobs))
                    or (r.n_words and not r.words) or r.text is None):
                raise RuntimeError("malformed native result")
            return {
                "transcribe_ms": elapsed,
                "text": r.text.decode("utf-8", errors="replace"),
                "tokens": list(r.tokens[:r.n_tokens]) if r.n_tokens else [],
                "logprobs": [x if math.isfinite(x) else None
                             for x in r.token_logprobs[:r.n_tokens]] if r.n_tokens else [],
                "words": [[w.text.decode("utf-8", errors="replace"), w.t0, w.t1]
                          for w in r.words[:r.n_words]] if r.n_words else [],
                "align_error": r.align_error.decode("utf-8", errors="replace") if r.align_error else "",
            }
        finally:
            self.lib.cohere_v2_result_free(ptr)


@contextmanager
def stderr_log(path):
    """C stderr (fd 2) as well as Python stderr, on Linux/macOS."""
    libc = C.CDLL(None)
    libc.fflush.argtypes, libc.fflush.restype = [C.c_void_p], C.c_int
    sys.stderr.flush()
    libc.fflush(None)
    fd = os.dup(2)
    try:
        with path.open("wb") as stream:
            os.dup2(stream.fileno(), 2)
            try:
                yield
            finally:
                sys.stderr.flush()
                libc.fflush(None)
                os.dup2(fd, 2)
    finally:
        os.close(fd)


def sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_pcm(path):
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (16000, 1, 2, "NONE"):
            raise ValueError(f"{path.name}: need mono PCM16 16 kHz WAV")
        samples = array.array("h")
        samples.frombytes(w.readframes(w.getnframes()))
        if sys.byteorder == "big":
            samples.byteswap()
        if not samples or len(samples) != w.getnframes():
            raise ValueError(f"{path.name}: empty/truncated PCM")
    floats = array.array("f", (x / 32768.0 for x in samples))
    return (C.c_float * len(floats)).from_buffer(floats)


def parse_log(log, tag):
    phase_rows, spec_rows, errors = [], [], []
    for line in log.splitlines():
        if "spec shadow skipped" in line:
            errors.append("speculative shadow skipped: " + line)
        if "repetitive decode" in line or "not recovered" in line:
            errors.append("repetitive decode/recovery: not plain greedy")
        phase = PHASE_RE.fullmatch(line)
        if phase:
            seconds, mel, encoder, decode, tokens, timestamps = phase.groups()
            phase_rows.append({"seconds": float(seconds), "mel_ms": float(mel),
                               "encoder_ms": float(encoder), "decode_ms": float(decode),
                               "tokens": int(tokens), "timestamps_ms": float(timestamps)})
        if line.startswith(f"cohere_v2: {tag} "):
            try:
                fields = dict(x.split("=", 1) for x in line.split()[2:])
                required = FIELDS + (("draft_tokens", "draft_ms", "timestamps", "draft_exact")
                                     if tag in DRAFT_TAGS else ())
                row = {key: (float(fields[key]) if key in FLOAT_FIELDS else int(fields[key]))
                       for key in required}
                if fields.get("failed", "0") != "0":
                    raise ValueError("verifier failed")
                if any(not math.isfinite(x) or x < 0 for x in row.values()):
                    raise ValueError("negative or non-finite value")
                spec_rows.append(row)
            except (KeyError, ValueError):
                errors.append("malformed/skipped/failed verifier row: " + line)
    return phase_rows, spec_rows, errors


def measure_pair(baseline, shadow, width, tag, duration, timestamps):
    """Gate before calculating any ratio; never treat failed work as a win."""
    reasons = []
    for arm, expected in ((baseline, False), (shadow, True)):
        arm_name = "shadow" if expected else "baseline"
        phases, rows, errors = parse_log(arm["native_log"], tag)
        arm["phases"], arm["spec"] = phases, rows
        reasons.extend(f"{arm_name}: {x}" for x in errors)
        if (not arm["text"].strip() or not arm["tokens"] or not phases
                or not math.isfinite(arm["transcribe_ms"]) or arm["transcribe_ms"] <= 0):
            reasons.append(f"{arm_name}: no timed transcription proof")
        if len(arm["tokens"]) != sum(p["tokens"] for p in phases):
            reasons.append(f"{arm_name}: phase token count differs from returned IDs")
        if abs(sum(p["seconds"] for p in phases) - duration) > 0.01 * (len(phases) + 1):
            reasons.append(f"{arm_name}: phase audio does not cover the input duration")
        if not all(x is not None for x in arm["logprobs"]):
            reasons.append(f"{arm_name}: non-finite token logprob")
        if timestamps and (arm["align_error"] or not arm["words"]
                           or any(not math.isfinite(t) for w in arm["words"] for t in w[1:])):
            reasons.append(f"{arm_name}: timestamps missing or alignment failed")
        if expected:
            if len(rows) != len(phases) or [r["tokens"] for r in rows] != [p["tokens"] for p in phases]:
                reasons.append("shadow: verifier rows do not cover all reported chunks")
            if any(r["K"] != width or r["exact"] != 1 or r["eos"] != 1
                   or r["accepted"] > r["proposed"] or r["corrections"] > r["forwards"]
                   for r in rows):
                reasons.append("shadow: width/parity/EOS/statistics gate failed")
            if tag in DRAFT_TAGS and any(r["timestamps"] != int(timestamps) or r["draft_exact"] not in (0, 1)
                                         for r in rows):
                reasons.append("shadow: draft timestamp mode or draft flag mismatch")
        elif rows or any(t + " K=" in arm["native_log"] for t in ("spec-oracle", *DRAFT_TAGS)):
            reasons.append("baseline: speculative mode unexpectedly active")
    if baseline["text"] != shadow["text"] or baseline["tokens"] != shadow["tokens"]:
        reasons.append("baseline/shadow transcript or token IDs differ")
    if (len(baseline["logprobs"]) != len(shadow["logprobs"])
            or any(a is None or b is None or abs(a - b) > 1e-4
                   for a, b in zip(baseline["logprobs"], shadow["logprobs"]))):
        reasons.append("baseline/shadow token logprobs differ beyond 1e-4")
    if timestamps and baseline["words"] != shadow["words"]:
        reasons.append("baseline/shadow word timestamps differ")
    if [p["seconds"] for p in baseline["phases"]] != [p["seconds"] for p in shadow["phases"]]:
        reasons.append("baseline/shadow chunk boundaries differ")
    rows = shadow["spec"]
    greedy = sum(r["greedy_ms"] for r in rows)
    replay = sum(r["replay_ms"] for r in rows)
    draft = sum(r.get("draft_ms", 0) for r in rows)
    if greedy <= 0 or replay <= 0:
        reasons.append("non-positive decode-loop timing")
    if reasons:
        return {"pass": False, "reasons": reasons}
    base_encoder = sum(p["encoder_ms"] for p in baseline["phases"])
    shadow_encoder = sum(p["encoder_ms"] for p in shadow["phases"])
    encoder_delta = shadow_encoder - base_encoder
    return {
        "pass": True,
        "baseline_encoder_ms": base_encoder,
        "shadow_encoder_ms": shadow_encoder,
        "encoder_delta_ms": encoder_delta,
        "baseline_transcribe_ms": baseline["transcribe_ms"],
        "shadow_greedy_ms": greedy,
        "prefill_ms": sum(r["prefill_ms"] for r in rows),
        "replay_ms": replay,
        "draft_ms": draft,
        "loop_ratio": greedy / (replay + draft),
        # Diagnostic estimate only: paired per-chunk encoder measurements are
        # rounded and noisy. Do not credit a negative delta as saved work.
        **({f"{tag[5:]}_loop_ratio_with_encoder_delta": greedy / (replay + draft + max(0, encoder_delta)),
            "draft_tokens": sum(r["draft_tokens"] for r in rows),
            "draft_exact_chunks": sum(r["draft_exact"] for r in rows),
            "draft_chunks": len(rows)} if tag in DRAFT_TAGS else {}),
        "baseline_decode_ms": sum(p["decode_ms"] for p in baseline["phases"]),
        "tokens": sum(r["tokens"] for r in rows),
        "forwards": sum(r["forwards"] for r in rows),
        "accepted": sum(r["accepted"] for r in rows),
        "proposed": sum(r["proposed"] for r in rows),
        "corrections": sum(r["corrections"] for r in rows),
        "decoder_tokens_per_s": sum(r["tokens"] for r in rows) * 1000 / greedy,
        "replay_tokens_per_s_including_draft": sum(r["tokens"] for r in rows) * 1000 / (replay + draft),
    }


def stats(values):
    return {"median": statistics.median(values), "p95": sorted(values)[math.ceil(.95 * len(values)) - 1]}


def summarise(pairs):
    groups = {}
    for pair in pairs:
        if pair["warmup"]:
            continue
        groups.setdefault((pair["clip"], pair["width"]), []).append(pair["assessment"])
    result = []
    for (clip, width), rows in groups.items():
        failures = [r for r in rows if not r["pass"]]
        summary = {"clip": clip, "width": width, "passes": len(rows) - len(failures),
                   "failures": len(failures)}
        if not failures and not any(p["warmup"] and p["clip"] == clip and p["width"] == width
                                    and not p["assessment"]["pass"] for p in pairs):
            for field in ("baseline_transcribe_ms", "baseline_decode_ms", "baseline_encoder_ms",
                          "shadow_encoder_ms", "encoder_delta_ms", "prefill_ms",
                          "shadow_greedy_ms", "replay_ms", "draft_ms", "loop_ratio",
                          "decoder_tokens_per_s", "replay_tokens_per_s_including_draft"):
                summary[field] = stats([r[field] for r in rows])
            for field in ("tokens", "forwards", "accepted", "proposed", "corrections"):
                summary[field] = sum(r[field] for r in rows)
            for field in ("ctc_loop_ratio_with_encoder_delta", "head_loop_ratio_with_encoder_delta"):
                if field in rows[0]:
                    summary[field] = stats([r[field] for r in rows])
            if "draft_tokens" in rows[0]:
                for field in ("draft_tokens", "draft_exact_chunks", "draft_chunks"):
                    summary[field] = sum(r[field] for r in rows)
        result.append(summary)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", type=Path, required=True, help="local native libcrispasr shared library")
    p.add_argument("--model", type=Path, required=True, help="local pinned Cohere v2/Nano GGUF")
    p.add_argument("--model-revision", required=True, help="upstream model/weight revision")
    p.add_argument("--build-revision", required=True, help="exact source commit")
    p.add_argument("--build-label", required=True, help="compiler/build flags/ggml revision/BLAS")
    p.add_argument("--quant", required=True)
    p.add_argument("--device", choices=("cpu", "metal", "cuda", "vulkan"), required=True)
    p.add_argument("--device-label", required=True, help="actual hardware/runtime/driver description")
    p.add_argument("--config-label", default="defaults", help="e.g. KSTEP=4, CTC timestamps")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--language", choices=("en", "de"), required=True)
    p.add_argument("--timestamps", action="store_true")
    p.add_argument("--draft", choices=("oracle", "ctc", "head"), default="oracle")
    p.add_argument("--head", type=Path, help="local independent draft GGUF (head mode only)")
    p.add_argument("--audio", type=Path, action="append", required=True,
                   help="repeat for short and long speech WAVs")
    p.add_argument("--widths", type=int, nargs="+", choices=WIDTHS, default=list(WIDTHS))
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--output", type=Path, required=True, help="new directory for artifacts")
    args = p.parse_args(argv)
    if (args.runs < 3 or args.warmups < 1 or args.threads < 1
            or len(args.widths) != len(set(args.widths))):
        p.error("need >=3 measured pairs, >=1 warmup pair, >=1 thread and distinct widths")
    if sys.platform not in ("linux", "darwin"):
        p.error("this native stderr capture path supports Linux/macOS only")
    if (args.draft == "head") != (args.head is not None) or (args.head is not None and args.language != "en"):
        p.error("--head is required only with --draft head and --language en")
    for path in [args.lib, args.model, *args.audio, *([args.head] if args.head else [])]:
        if not path.is_file():
            p.error(f"not a local file: {path}")
    return args


def run(args):
    # Preserve tuning knobs while overriding only the protocol's shadow modes and
    # batch/bench. Do not copy secret-bearing unrelated env into receipts.
    for key in (ORACLE, CTC, HEAD_K, HEAD_PATH):
        os.environ.pop(key, None)
    os.environ[PREFIX + "BENCH"] = "1"
    os.environ[PREFIX + "BATCH"] = "1"
    safe_tuning = [name for name in os.environ if name.startswith(PREFIX)
                   and re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", os.environ[name])]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1, "utc": datetime.now(timezone.utc).isoformat(),
        "scope": "resident native shadow benchmark; not production speculative decoding speedup",
        "timing_note": "loop_ratio omits prefill, encoder and confidence output; Draft modes include CPU draft construction but exclude extra encoder cost. ctc/head_loop_ratio_with_encoder_delta adds the positive paired encoder-time difference as a noisy estimate.",
        "model": {"name": args.model.name, "revision": args.model_revision,
                  "quant": args.quant, "sha256": sha256(args.model)},
        "build": {"revision": args.build_revision, "label": args.build_label,
                  "lib": args.lib.name, "sha256": sha256(args.lib)},
        "device": {"requested": args.device, "label": args.device_label,
                   "platform": platform.platform(), "machine": platform.machine()},
        "settings": {"config": args.config_label, "threads": args.threads,
                     "language": args.language, "mode": "verbatim", "timestamps": args.timestamps,
                     "draft": args.draft, "env_numeric": {k: os.environ[k] for k in sorted(safe_tuning)},
                     "widths": args.widths, "runs": args.runs, "warmups": args.warmups},
        "head": {"name": args.head.name, "sha256": sha256(args.head)} if args.head else None,
        "clips": [], "pairs": [], "summary": [], "complete": False,
    }

    def save():
        tmp = output / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
        tmp.replace(output / "report.json")

    save()
    native = None
    tag = "spec-" + args.draft
    mode = {"oracle": ORACLE, "ctc": CTC, "head": HEAD_K}[args.draft]
    try:
        if args.head:
            os.environ[HEAD_PATH] = str(args.head.resolve())
        with stderr_log(output / "init.stderr.log"):
            native = Native(args.lib.resolve(), args.model.resolve(), args.threads, args.device, args.timestamps)
        init_log = (output / "init.stderr.log").read_text(encoding="utf-8", errors="replace")
        if args.head and "loaded local spec-head (CPU, shadow only)" not in init_log:
            raise RuntimeError("local head failed to load; see init.stderr.log")
        match = BACKEND_RE.search(init_log)
        if not match:
            raise RuntimeError("could not identify actual Cohere backend")
        actual = match.group(1)
        report["device"]["observed_backend"] = actual
        lowered = actual.lower()
        expected = {"metal": ("metal", "mtl"), "cpu": ("cpu",), "cuda": ("cuda",), "vulkan": ("vulkan",)}
        if not any(x in lowered for x in expected[args.device]):
            raise RuntimeError(f"requested {args.device}, observed {actual}")
        save()
        for clip, path in enumerate(args.audio):
            pcm = read_pcm(path)
            duration = len(pcm) / 16000
            report["clips"].append({"id": clip, "name": path.name, "sha256": sha256(path),
                                    "seconds": duration, "long": duration > 35})
            for width in args.widths:
                for n in range(args.warmups + args.runs):
                    arms = {}
                    # Paired AB/BA ordering, with a warmup on each width/clip.
                    for shadow in ((False, True) if n % 2 == 0 else (True, False)):
                        arm = "shadow" if shadow else "baseline"
                        if shadow:
                            os.environ[mode] = str(width)
                        else:
                            os.environ.pop(mode, None)
                        log = output / f"clip{clip}-k{width}-n{n}-{arm}.stderr.log"
                        load = list(os.getloadavg())
                        with stderr_log(log):
                            result = native.transcribe(pcm, args.language, args.timestamps)
                        result["native_log"] = log.read_text(encoding="utf-8", errors="replace")
                        result["stderr_file"] = log.name
                        result["loadavg"] = load
                        arms[arm] = result
                    assessment = measure_pair(arms["baseline"], arms["shadow"], width, tag,
                                              duration, args.timestamps)
                    # Raw C stderr is retained in dedicated files (no duplicates in JSON).
                    for arm in arms.values():
                        del arm["native_log"]
                    pair = {"clip": clip, "width": width, "rep": n, "warmup": n < args.warmups,
                            "order": "AB" if n % 2 == 0 else "BA", "assessment": assessment, **arms}
                    report["pairs"].append(pair)
                    report["summary"] = summarise(report["pairs"])
                    save()
                    print(f"clip{clip} K={width} rep={n} {'PASS' if assessment['pass'] else 'FAIL'}",
                          file=sys.stderr, flush=True)
    except Exception as e:
        report["error"] = str(e)
        save()
        raise
    finally:
        os.environ.pop(mode, None)
        os.environ.pop(HEAD_PATH, None)
        if native is not None:
            native.close()
    # Do not publish a passing table when any warmup or measured pair failed.
    report["complete"] = True
    report["pass"] = all(p["assessment"]["pass"] for p in report["pairs"])
    save()
    return 0 if report["pass"] else 1


def main():
    return run(parse_args())


if __name__ == "__main__":
    sys.exit(main())
