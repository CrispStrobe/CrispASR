#!/usr/bin/env python3
"""Replay the 16 additional FLEURS inputs at K=16 against both targets, once each."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path

from audit import DATA, REV, clips
from benchmark import PINS, bench, granite_library, measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shards", "granite-lib", "lib", "granite-model", "qwen-model", "cohere-model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for key in list(os.environ):
        if key.startswith(("CRISPASR_COHERE_V2_", "CRISPASR_QWEN3_ASR_")):
            del os.environ[key]
    os.environ.update(CRISPASR_COHERE_V2_BATCH="1", CRISPASR_COHERE_V2_KSTEP="0")
    models = dict(granite=args.granite_model, qwen=args.qwen_model, cohere=args.cohere_model)
    hashes = {k: bench.sha256(v) for k, v in models.items()}
    if any(v != PINS[k] for k, v in hashes.items()):
        raise ValueError("model digest mismatch")
    inputs = [pair for config in DATA for pair in clips(args.shards / (config + ".parquet"), config)]
    native, lib = bench.Native(args.lib), granite_library(args.granite_lib)
    drafter = lib.granite5_open(os.fsencode(models["granite"]), 4)
    if not drafter:
        raise RuntimeError("Granite load failed")
    native.lib.spec_external_qwen_row_mismatches.argtypes = [C.c_void_p]
    native.lib.spec_external_qwen_row_mismatches.restype = C.c_int
    rows, mismatches = [], None
    try:
        drafts = [{} for _ in inputs]
        for kind in ("qwen", "cohere"):
            target = native.open_target(kind.encode(), os.fsencode(models[kind]), 4)
            if not target:
                raise RuntimeError(f"{kind} load failed")
            try:
                if kind == "qwen":
                    # Short clips cannot reach the 512-position attention switch.
                    mismatches = native.lib.spec_external_qwen_row_mismatches(target)
                    print("qwen rows differing from one-row greedy", mismatches, flush=True)
                for i, (pcm, item) in enumerate(inputs):
                    row = measure(lib, drafter, native, target, pcm, item["config"][:2], 16, drafts[i])
                    # One run per clip. No timing conclusions from these rows.
                    rows.append(dict(**item, target=kind, **{k: v for k, v in row.items() if isinstance(v, int)}))
                    print(kind, item["id"], row["pass"], row.get("accepted"), row.get("proposed"), flush=True)
            finally:
                native.close_target(target)
    finally:
        lib.granite5_close(drafter)
    passed = mismatches == 0 and len(rows) == 32 and all(r["pass"] for r in rows)
    result = dict(dataset="google/fleurs", revision=REV, split="test", licence="cc-by-4.0", changes="stored as PCM16",
                  width=16, threads=4, rows=rows, models=hashes, library_sha256=bench.sha256(args.granite_lib),
                  probe_sha256=bench.sha256(args.lib))
    result["qwen_row_mismatches"] = mismatches
    result["pass"] = passed
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
