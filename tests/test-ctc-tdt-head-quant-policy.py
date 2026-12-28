#!/usr/bin/env python3
"""CTC heads and TDT joints stay at 8 bits in smaller files: in Q4_K some models added letters or repeated without end.

Runs the real quantizer on a tiny GGUF, without a model.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

spec = importlib.util.spec_from_file_location("scnet_policy", Path(__file__).with_name("test-scnet-quant-policy.py"))
gguf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gguf)

F32, Q8_0, Q4_K = 0, 8, 12
NAMES = ["encoder.layers.0.ff1.linear1.weight", "ctc.weight", "decoder.embed.weight", "joint.enc.weight",
         "joint.out.weight"]
SHAPE = (256, 8)


def fixture(path, architecture, durations):
    size = 4 * math.prod(SHAPE)
    with path.open("wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(NAMES), 2))
        out.write(gguf.string("general.architecture") + struct.pack("<I", 8) + gguf.string(architecture))
        out.write(gguf.string("parakeet.n_tdt_durations") + struct.pack("<II", 4, durations))
        for i, name in enumerate(NAMES):
            out.write(gguf.string(name) + struct.pack("<IQQIQ", 2, *SHAPE, F32, i * size))
        out.write(b"\0" * (-out.tell() % 32))
        for _ in NAMES:
            out.write(b"".join(struct.pack("<f", math.sin(i * 0.13)) for i in range(math.prod(SHAPE))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantizer", type=Path)
    quantizer = str(parser.parse_args().quantizer.resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="ctc-tdt-quant-policy-") as directory:
        for architecture, durations, quant_all, expected in (
            ("parakeet", 5, "0", [Q4_K, Q8_0, Q8_0, Q8_0, Q8_0]),
            ("parakeet", 5, "1", [Q4_K] * 5),
            ("parakeet", 0, "0", [Q4_K, Q4_K, F32, F32, F32]),  # RNN-T keeps the source type
            ("canary-ctc", 0, "0", [Q4_K, Q8_0, Q8_0, Q8_0, Q8_0]),
        ):
            source, output = Path(directory, "in.gguf"), Path(directory, "out.gguf")
            fixture(source, architecture, durations)
            subprocess.run([quantizer, str(source), str(output), "q4_k"], check=True, capture_output=True, timeout=30,
                           env=dict(os.environ, CRISPASR_PARAKEET_QUANT_ALL=quant_all))
            table = gguf.read_table(output)[1]
            found = [table[name]["type"] for name in NAMES]
            assert found == expected, (architecture, durations, quant_all, found)
            print("PASS", architecture, durations, quant_all)


if __name__ == "__main__":
    main()
