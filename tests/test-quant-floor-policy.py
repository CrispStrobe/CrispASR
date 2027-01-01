#!/usr/bin/env python3
"""Parts of a model that need more bits than the rest get them, whatever the number of threads.

CTC heads and TDT joints: 8 bits, in Q4_K some models added letters or repeated without end. Gemma 4: 4 bits except for
the embeddings, all in Q2_K recognized nothing.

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

F32, Q8_0, Q2_K, Q4_K = 0, 8, 10, 12
NAMES = ["encoder.layers.0.ff1.linear1.weight", "ctc.weight", "decoder.embed.weight", "joint.enc.weight",
         "joint.out.weight"]
GEMMA = ["llm.embed_tokens.weight", "llm.embed_tokens_per_layer.weight", "llm.layers.0.ffn.up.weight",
         "audio.layers.0.attn.q.weight"]
SHAPE = (256, 8)


def fixture(path, architecture, durations, names):
    size = 4 * math.prod(SHAPE)
    with path.open("wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, len(names), 2))
        out.write(gguf.string("general.architecture") + struct.pack("<I", 8) + gguf.string(architecture))
        out.write(gguf.string("parakeet.n_tdt_durations") + struct.pack("<II", 4, durations))
        for i, name in enumerate(names):
            out.write(gguf.string(name) + struct.pack("<IQQIQ", 2, *SHAPE, F32, i * size))
        out.write(b"\0" * (-out.tell() % 32))
        for _ in names:
            out.write(b"".join(struct.pack("<f", math.sin(i * 0.13)) for i in range(math.prod(SHAPE))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantizer", type=Path)
    quantizer = str(parser.parse_args().quantizer.resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="quant-floor-policy-") as directory:
        for architecture, durations, quant_all, quant, names, expected in (
            ("parakeet", 5, "0", "q4_k", NAMES, [Q4_K, Q8_0, Q8_0, Q8_0, Q8_0]),
            ("parakeet", 5, "1", "q4_k", NAMES, [Q4_K] * 5),
            ("parakeet", 0, "0", "q4_k", NAMES, [Q4_K, Q4_K, F32, F32, F32]),  # RNN-T keeps the source type
            ("canary-ctc", 0, "0", "q4_k", NAMES, [Q4_K, Q8_0, Q8_0, Q8_0, Q8_0]),
            ("gemma4e2b", 0, "0", "q2_k", GEMMA, [Q2_K, Q2_K, Q4_K, Q4_K]),
            ("gemma4e2b", 0, "0", "q4_k", GEMMA, [Q4_K] * 4),
        ):
            source, output = Path(directory, "in.gguf"), Path(directory, "out.gguf")
            fixture(source, architecture, durations, names)
            files = []
            for threads in "1", "3":
                subprocess.run([quantizer, str(source), str(output), quant, "--threads", threads], check=True,
                               capture_output=True, timeout=30,
                               env=dict(os.environ, CRISPASR_PARAKEET_QUANT_ALL=quant_all))
                files.append(output.read_bytes())
            assert files[0] == files[1], "the number of threads changes the file"
            table = gguf.read_table(output)[1]
            found = [table[name]["type"] for name in names]
            assert found == expected, (architecture, durations, quant_all, quant, found)
            print("PASS", architecture, durations, quant_all, quant)


if __name__ == "__main__":
    main()
