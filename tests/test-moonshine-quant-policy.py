#!/usr/bin/env python3
"""A Moonshine file asked for as Q4_K must not hold Q4_0: its rows (288, 320, 416) fit no K-quant and become Q8_0.

Runs the real quantizer on a tiny GGUF, without a model.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
import struct
import subprocess
import tempfile

spec = importlib.util.spec_from_file_location("scnet_policy", Path(__file__).with_name("test-scnet-quant-policy.py"))
gguf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gguf)

F32, Q4_0, Q8_0, Q4_K = 0, 2, 8, 12
SHAPES = {"encoder.layers.0.ffn.fc1.weight": (288, 8), "decoder.layers.0.ffn.fc2.weight": (512, 8)}


def fixture(path, architecture):
    with path.open("wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(SHAPES), 1))
        out.write(gguf.string("general.architecture") + struct.pack("<I", 8) + gguf.string(architecture))
        offset = 0
        for name, shape in SHAPES.items():
            out.write(gguf.string(name) + struct.pack("<IQQIQ", 2, *shape, F32, offset))
            offset += 4 * math.prod(shape)
        out.write(b"\0" * (-out.tell() % 32))
        for shape in SHAPES.values():
            out.write(b"".join(struct.pack("<f", math.sin(i * 0.13)) for i in range(math.prod(shape))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantizer", type=Path)
    quantizer = str(parser.parse_args().quantizer.resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="moonshine-quant-policy-") as directory:
        for architecture, quant, expected in (
            ("moonshine", "q4_k", [Q8_0, Q4_K]),
            ("moonshine_streaming", "q4_k", [Q8_0, Q4_K]),
            ("moonshine", "q4_0", [Q4_0, Q4_0]),  # asked for by name
            ("unrelated", "q4_k", [Q4_0, Q4_K]),
        ):
            source, output = Path(directory, "in.gguf"), Path(directory, "out.gguf")
            fixture(source, architecture)
            subprocess.run([quantizer, str(source), str(output), quant], check=True, capture_output=True, timeout=30)
            table = gguf.read_table(output)[1]
            assert [table[name]["type"] for name in SHAPES] == expected, (architecture, quant, table)
            print("PASS", architecture, quant)


if __name__ == "__main__":
    main()
