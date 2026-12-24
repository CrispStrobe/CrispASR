#!/usr/bin/env python3
"""Compare the CrispASR graph to #754 on the original two FLEURS inputs, outside timing."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from benchmark import PINS, bench, granite_library

RUNTIME = "fcdf11ce393741db1bf7a84c9d3b6d74c6684866"
IBM = "5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc"
CLIPS = {"en": "b438b60eb4e9fddbcaa303e27070c2458c3daac42f0b08d5d8622c47335d24f7", "de": PINS["de"]}


def stages(samples):
    frames = (samples // 160 + 1) // 2
    yield "mel.in", frames, 320
    yield "enc.input_linear.out", frames, 1024
    for i in range(16):
        if i < 2:
            frames //= 2
        yield f"enc.block.{i}.out", frames, 1024
        if i == 7:
            yield "enc.ctc.mid_logits", frames, 16384
            yield "enc.ctc.mid_injection", frames, 1024
    yield "dec.ctc_logits", frames, 16384


def collapsed(ids):
    return [int(x) for i, x in enumerate(ids) if x and (i == 0 or x != ids[i - 1])]


def compare(name, expected, actual):
    if (expected.shape != actual.shape or not expected.size or not np.isfinite(expected).all()
            or not np.isfinite(actual).all()):
        raise ValueError(f"{name}: invalid tensors")
    diff = expected.astype(np.float64) - actual
    rms = float(np.sqrt(np.mean(diff ** 2)))
    scale = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
    relative = rms / max(scale, 1e-12)
    peak = float(np.max(np.abs(diff)))
    # Q8 activations are requantized before each linear. Check drift separately
    # from exact CTC identity. The FFT frontend has a tighter absolute budget.
    ok = peak <= 1e-4 if name == "mel.in" else relative <= 0.05
    metrics = dict(shape=list(expected.shape), relative_rms=relative, max_abs=peak)
    if name == "dec.ctc_logits":
        a, b = expected.argmax(axis=1), actual.argmax(axis=1)
        metrics.update(frame_differences=int(np.count_nonzero(a != b)), ids=collapsed(b))
        ok = ok and bool(metrics["ids"]) and collapsed(a) == metrics["ids"]
    if not ok:
        raise ValueError(f"{name}: numerical or CTC mismatch {metrics}")
    return metrics


def check_clip(lib, model, args, lang, row):
    audio = args.audio / f"{lang}.wav"
    pcm = bench.read_pcm(audio)
    if (row["audio_sha256"] != CLIPS[lang] or bench.sha256(audio) != CLIPS[lang] or not row["exact"]
            or not row["reference"] or not row["native"]):
        raise ValueError("unqualified FLEURS input")
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        local, upstream, data = base / "local", base / "ref", base / "pcm"
        local.mkdir()
        upstream.mkdir()
        pcm.astype("<f4").tofile(data)
        if bench.sha256(data) != row["pcm_sha256"]:
            raise ValueError("PCM digest mismatch")
        proc = subprocess.run([str(args.probe.resolve()), str(args.model), "4", "1", str(data)],
                              env={**os.environ, "TRANSCRIBE_DUMP_DIR": str(upstream)},
                              capture_output=True, check=True, timeout=300, text=True)
        record, = [line.split("\t") for line in proc.stdout.splitlines() if line.startswith("SPEC_GRANITE\t")]
        raw = bytes.fromhex(record[4]).decode().strip()
        text = lib.granite5_inspect(model, bench.address(pcm), len(pcm), os.fsencode(local))
        if not text or not raw or text.decode().strip() != raw or any(
                r["text"].strip() != raw for r in row["reference"] + row["native"]):
            raise ValueError("transcript mismatch")
        metrics = {}
        for name, frames, channels in stages(len(pcm)):
            def read(directory):
                path = directory / (name + ".f32")
                if path.stat().st_size != frames * channels * 4:
                    raise ValueError(f"{name}: invalid dump size")
                return np.fromfile(path, "<f4").reshape(frames, channels)
            metrics[name] = compare(name, read(upstream), read(local))
        return dict(language=lang, audio_sha256=CLIPS[lang], text_exact=True, stages=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "granite-lib", "probe", "reference", "audio", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text())
    if (not ref["complete"] or not ref["pass"] or ref["runtime_source"] != RUNTIME
            or bench.sha256(args.probe) != ref["probe_sha256"]
            or ref["pins"]["reference"]["files"]["model.safetensors"] != IBM
            or ref["pins"]["native"]["sha256"] != PINS["granite"] or bench.sha256(args.model) != PINS["granite"]
            or sorted(r["language"] for r in ref["rows"]) != ["de", "en"]):
        raise ValueError("require the pinned passing #754 reference and binaries")
    lib = granite_library(args.granite_lib)
    lib.granite5_inspect.argtypes = [*lib.granite5_transcribe.argtypes, C.c_char_p]
    lib.granite5_inspect.restype = C.c_char_p
    model = lib.granite5_open(os.fsencode(args.model), 4)
    if not model:
        raise RuntimeError("Granite load failed")
    try:
        rows = [check_clip(lib, model, args, row["language"], row) for row in ref["rows"]]
    finally:
        lib.granite5_close(model)
    result = dict(schema=1, rows=rows, reference_sha256=bench.sha256(args.reference),
                  library_sha256=bench.sha256(args.granite_lib), model_sha256=PINS["granite"])
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
