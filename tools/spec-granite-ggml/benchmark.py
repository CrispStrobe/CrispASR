#!/usr/bin/env python3
"""SPEC-08 same-host CPU shadow comparison of native Granite drafts with Qwen and Cohere."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_spec_external as bench

# See docs/validation/spec-external-cpu-20261224.md. DE is Google FLEURS
# de_de/test, row 1, ID 1738 (CC BY 4.0), converted to mono 16 kHz PCM16.
PINS = {
    "en": "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e",
    "de": "97d77a9d323b903dcc10c608521fa07fb78766d4b65d016ba620caae442dece9",
    "granite": "fc34cbe71f979a6aeb8bea08bfac88d5c62c1736c0bc845827e37c90f28e336c",
    "qwen": "c63ddb13133829495c8317f5135b2b3a81dd5e4c5f9e3691f5e18c1b87ed8626",
    "cohere": "4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820",
}


def granite_library(path):
    lib = C.CDLL(str(path.resolve()))
    lib.granite5_open.argtypes = [C.c_char_p, C.c_int]
    lib.granite5_open.restype = C.c_void_p
    lib.granite5_repacked.argtypes = [C.c_void_p]
    lib.granite5_repacked.restype = C.c_int
    lib.granite5_close.argtypes = [C.c_void_p]
    lib.granite5_close.restype = None
    lib.granite5_transcribe.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int]
    lib.granite5_transcribe.restype = C.c_char_p  # Copy borrowed bytes before the next call.
    return lib


def measure(lib, drafter, native, target, pcm, lang, width, drafts):
    start = time.perf_counter()
    text = lib.granite5_transcribe(drafter, bench.address(pcm), len(pcm))
    draft_ms = (time.perf_counter() - start) * 1000
    decoded = text.decode("utf-8") if text and len(text) <= 32768 else ""
    if not decoded.strip():
        raise ValueError(f"{lang}: invalid native Granite transcript")
    if decoded != drafts.setdefault(lang, decoded):
        raise ValueError(f"{lang}: inconsistent native Granite transcript")
    result = bench.Result()
    ok = native.run(target, bench.address(pcm), len(pcm), lang.encode(), text, width, C.byref(result))
    # A fallback-only replay could match IDs and EOS without verifying a single draft token.
    usable = (result.usable == 1 and 0 < result.draft_tokens <= 512 and
              0 < result.forwards <= result.tokens <= 512 and
              0 < result.proposed <= result.forwards * (width - 1) and
              result.accepted + result.corrections <= result.proposed)
    return bench.assess(ok and usable, result, draft_ms)


def run_target(kind, model, lib, drafter, native, clips, report, save):
    target = native.open_target(kind.encode(), os.fsencode(model), report["threads"])
    if not target:
        raise RuntimeError(f"{kind} load failed")
    try:
        for lang, pcm in clips.items():
            for width in report["widths"]:
                cell = dict(target=kind, language=lang, width=width)
                rows = []
                for rep in range(report["warmups"] + report["runs"]):
                    row = measure(lib, drafter, native, target, pcm, lang, width, report["drafts"])
                    row.update(**cell, warmup=rep < report["warmups"], rep=rep)
                    report["pairs"].append(row)
                    rows.append(row)
                    save()
                    if not row["pass"]:
                        raise RuntimeError(f"{kind} {lang} K={width} rep={rep}: verification failed")
                summary = dict(**cell, **bench.aggregate(rows))
                report["summary"].append(summary)
                print(json.dumps(summary, allow_nan=False), flush=True)
    finally:
        native.close_target(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("granite-lib", "lib", "granite-model", "qwen-model", "cohere-model", "german", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    for key in list(os.environ):
        if key.startswith(("CRISPASR_COHERE_V2_", "CRISPASR_QWEN3_ASR_")):
            del os.environ[key]
    os.environ.update(CRISPASR_COHERE_V2_BATCH="1", CRISPASR_COHERE_V2_KSTEP="0")
    paths = dict(en=ROOT / "samples/jfk.wav", de=args.german, granite=args.granite_model,
                 qwen=args.qwen_model, cohere=args.cohere_model, granite_lib=args.granite_lib, lib=args.lib)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, draft="granite-ggml-q8_0", device="cpu", threads=4, widths=[8, 16],
                  runs=3, warmups=1, drafts={}, pairs=[], summary=[], complete=False,
                  scope="shadow stage estimates including both encoders")
    report["pass"] = False

    def save():
        tmp = args.output / "report.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.output / "report.json")

    def verify(expected):
        digests = {key: bench.sha256(path) for key, path in paths.items()}
        for key, digest in expected.items():
            if digests[key] != digest:
                raise ValueError(f"{key}: SHA-256 mismatch")
        return digests

    save()
    try:
        report["sha256"] = verify(PINS)
        clips = {lang: bench.read_pcm(paths[lang]) for lang in ("en", "de")}
        native, lib = bench.Native(args.lib), granite_library(args.granite_lib)
        drafter = lib.granite5_open(os.fsencode(args.granite_model), report["threads"])
        if not drafter:
            raise RuntimeError("Granite load failed")
        try:
            report["granite_repacked"] = lib.granite5_repacked(drafter)
            for kind in ("qwen", "cohere"):
                run_target(kind, paths[kind], lib, drafter, native, clips, report, save)
        finally:
            lib.granite5_close(drafter)
        verify(report["sha256"])
        report["complete"] = True
        report["pass"] = len(report["summary"]) == 8 and all(s["pass"] for s in report["summary"])
        save()
        return 0 if report["pass"] else 1
    except Exception as exc:
        report["error"] = str(exc)
        save()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
