#!/usr/bin/env python3
"""Offline diagnostic on additional FLEURS rows. No timing claims or automatic acceptance."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
import pyarrow.parquet as pq

from benchmark import PINS, bench, granite_library
from fetch_spec_external_inputs import pcm16_wav
from parity import IBM, RUNTIME

# Google FLEURS (CC BY 4.0), parquet-data/<config>/test-00000-of-00001.parquet.
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATA = {"en_us": "6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d",
        "de_de": "3b40c214cabd603f1ddbf3da0499f7780975d6c56b75240f07a8990dbb7a6c07"}


def clips(path, config):
    if bench.sha256(path) != DATA[config]:
        raise ValueError(f"{config} test shard hash mismatch")
    rows = next(pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id", "audio"]))
    seen = {1904, 1738}
    for index, row in enumerate(rows.to_pylist()):
        raw = row["audio"]["bytes"]
        wav = pcm16_wav(raw)
        if not wav or row["id"] in seen:
            continue
        seen.add(row["id"])
        with wave.open(io.BytesIO(wav), "rb") as f:
            a = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("<f4") / 32768
        yield a, dict(config=config, row=index, id=row["id"], source_sha256=hashlib.sha256(raw).hexdigest(),
                      wav_sha256=hashlib.sha256(wav).hexdigest())
        if len(seen) == 10:
            return
    raise ValueError("insufficient distinct short clips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("shards", "granite-lib", "model", "reference", "probe", "ibm", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text())
    files = ref["pins"]["reference"]["files"]
    if (not ref["complete"] or not ref["pass"] or ref["runtime_source"] != RUNTIME
            or bench.sha256(args.probe) != ref["probe_sha256"] or bench.sha256(args.model) != PINS["granite"]
            or files.get("model.safetensors") != IBM or any(bench.sha256(args.ibm / k) != v for k, v in files.items())):
        raise ValueError("unverified Granite reference or model")
    official = bench.Granite(args.ibm, 4)
    lib = granite_library(args.granite_lib)
    handle = lib.granite5_open(os.fsencode(args.model), 4)
    if not handle:
        raise RuntimeError("Granite load failed")
    report = dict(dataset="google/fleurs", revision=REV, split="test", licence="cc-by-4.0",
                  changes="float32 to PCM16", shards=DATA, reference_sha256=bench.sha256(args.reference),
                  library_sha256=bench.sha256(args.granite_lib), repacked=lib.granite5_repacked(handle), rows=[])
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "clip.pcm"
            for config in DATA:
                for pcm, row in clips(args.shards / (config + ".parquet"), config):
                    pcm.astype("<f4").tofile(src)
                    result = subprocess.run([str(args.probe.resolve()), str(args.model), "4", "1", str(src)],
                                            check=True, capture_output=True, timeout=300, text=True)
                    item, = [line.split("\t") for line in result.stdout.splitlines() if line.startswith("SPEC_GRANITE\t")]
                    reference = bytes.fromhex(item[4]).decode().strip()
                    draft = lib.granite5_transcribe(handle, bench.address(pcm), len(pcm))
                    if draft is None:
                        raise RuntimeError("ggml inference failed")
                    local = draft.decode().strip()
                    ibm = official(pcm).strip()
                    if not local or not ibm or not reference:
                        raise ValueError("empty transcript on speech clip")
                    row.update(ggml_vs_q8=local == reference, ggml_vs_ibm=local == ibm, q8_vs_ibm=reference == ibm)
                    if local != reference or local != ibm:
                        row.update(local=local, reference=reference, ibm=ibm)
                    report["rows"].append(row)
                    print(config, row["id"], local == reference, local == ibm, reference == ibm, flush=True)
    finally:
        lib.granite5_close(handle)
    with args.output.open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
