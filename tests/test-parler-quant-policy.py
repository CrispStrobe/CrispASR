#!/usr/bin/env python3
"""Parler's speech decoder must stay at 8 bits in every smaller file: in Q4_K it spoke no words.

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

F32, Q8_0, Q4_K, Q6_K = 0, 8, 12, 14
NAMES = ["t5enc.blk.0.attn_q.weight", "dec.blk.0.fc1.weight", "dec.embed.0.weight", "dec.lm_head.0.weight",
         "dec.pos_embed.weight", "dac.dec.blk.0.2.weight"]
SHAPE = (256, 8)


def fixture(path, architecture):
    size = 4 * math.prod(SHAPE)
    with path.open("wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(NAMES), 1))
        out.write(gguf.string("general.architecture") + struct.pack("<I", 8) + gguf.string(architecture))
        for i, name in enumerate(NAMES):
            out.write(gguf.string(name) + struct.pack("<IQQIQ", 2, *SHAPE, F32, i * size))
        out.write(b"\0" * (-out.tell() % 32))
        for _ in NAMES:
            out.write(b"".join(struct.pack("<f", math.sin(i * 0.13)) for i in range(math.prod(SHAPE))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantizer", type=Path)
    quantizer = str(parser.parse_args().quantizer.resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="parler-quant-policy-") as directory:
        for quant, extra, expected in (
            ("q4_k", [], [Q4_K, Q8_0, Q8_0, Q8_0, Q8_0, F32]),
            ("q6_k", [], [Q6_K, Q8_0, Q8_0, Q8_0, Q8_0, F32]),
            ("q8_0", [], [Q8_0, Q8_0, Q8_0, Q8_0, Q8_0, F32]),
            # asked for by name
            ("q4_k", ["--tensor-type", r"^dec\.blk=q6_k"], [Q4_K, Q6_K, Q8_0, Q8_0, Q8_0, F32]),
        ):
            source, output = Path(directory, "in.gguf"), Path(directory, "out.gguf")
            fixture(source, "parler-tts")
            subprocess.run([quantizer, str(source), str(output), quant, *extra], check=True, capture_output=True,
                           timeout=30)
            table = gguf.read_table(output)[1]
            found = [table[name]["type"] for name in NAMES]
            assert found == expected, (quant, extra, found)
            print("PASS", quant, *extra)


if __name__ == "__main__":
    main()
