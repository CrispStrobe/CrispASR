#!/usr/bin/env python3
"""Exercise the LFM3-Audio (#743, arch "lfm3audio") precision policy through the real quantizer.

Model-free: a tiny GGUF with the contract's tensor names (docs/lfm3-audio/PLAN.md) is
quantized and the output types are checked. Every protected tensor gets a 256-wide row
here (unlike the real conv kernels, whose ne0 of 3/7 would be refused by the row-width
check anyway) so the NAME rule itself is what has to keep it at source precision. The
same fixture under an unrelated architecture must quantize those tensors, which proves
the assertions can fail.
"""

import argparse
import math
from pathlib import Path
import struct
import subprocess
import tempfile

F32, F16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K = 0, 1, 2, 8, 12, 13, 14

LLM_BODY = ["llm.blk.0.ffn.w1.weight", "llm.blk.2.attn.q.weight", "llm.blk.0.conv.in_proj.weight",
            "tts.depth.blk.0.attn.o.weight", "tts.codebook_embd.weight", "tts.depth.cb.0.embd.weight"]
ENC_BODY = ["enc.blk.0.conv.in_proj.weight", "enc.blk.2.attn.q.weight", "enc.blk.2.ffn.w2.weight"]
TOK_EMBD = "llm.tok_embd.weight"
# 2-D, 256-wide, and named like a weight: only the lfm3audio rule keeps these.
PROTECTED_2D = ["enc.ds.lin_out.weight", "enc.ds.lin_mid.weight", "llm.blk.2.attn.gate.weight",
                "tts.depth.blk.0.attn.gate.weight"]
# kept by generic rules as well: prefix "proj.", and *.conv.kernel is not weight-named
# (the lfm3audio rule names them too, as defence in depth)
PROTECTED_GENERIC = ["proj.fc1.weight", "proj.fc2.weight", "llm.blk.0.conv.kernel", "enc.blk.0.conv.kernel"]
F32_TENSORS = ["mel.filters", "mel.window", "tts.depth.mask_embd", "llm.blk.0.op_norm.weight",
               "enc.blk.2.attn.q_norm.weight", "proj.fc1.bias"]


def string(value):
    encoded = value.encode()
    return struct.pack("<Q", len(encoded)) + encoded


def fixture(path, architecture):
    tensors = {name: ((256, 4), F16) for name in LLM_BODY + ENC_BODY + [TOK_EMBD] + PROTECTED_2D + PROTECTED_GENERIC}
    tensors.update({name: ((256,), F32) for name in F32_TENSORS})
    tensors["mel.filters"] = ((256, 4), F32)
    raw = {}
    for name, (shape, kind) in tensors.items():
        raw[name] = b"".join(struct.pack("<f" if kind == F32 else "<e", math.sin(i * .13))
                             for i in range(math.prod(shape)))
    with path.open("wb") as output:
        output.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2))
        output.write(string("general.architecture") + struct.pack("<I", 8) + string(architecture))
        output.write(string("test.provenance") + struct.pack("<I", 8) + string("model-free-fixture"))
        offset = 0
        for name, (shape, kind) in tensors.items():
            output.write(string(name) + struct.pack("<I", len(shape)))
            output.write(struct.pack("<" + "Q" * len(shape), *shape))
            output.write(struct.pack("<IQ", kind, offset))
            offset += (len(raw[name]) + 31) // 32 * 32
        output.write(b"\0" * (-output.tell() % 32))
        for data in raw.values():
            output.write(data)
            output.write(b"\0" * (-len(data) % 32))
    return raw


def read_table(path):
    with path.open("rb") as stream:
        def number(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))[0]

        def text():
            return stream.read(number("Q")).decode()

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                subtype, length = number("I"), number("Q")
                return [value(subtype) for _ in range(length)]
            return number({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
                           7: "B", 10: "Q", 11: "q", 12: "d"}[kind])

        assert stream.read(4) == b"GGUF" and number("I") == 3
        count, fields = number("Q"), number("Q")
        metadata = {}
        for _ in range(fields):
            key, kind = text(), number("I")
            metadata[key] = value(kind)
        table = {}
        for _ in range(count):
            name = text()
            shape = [number("Q") for _ in range(number("I"))]
            kind, offset = number("I"), number("Q")
            table[name] = {"shape": shape, "type": kind, "offset": offset}
        alignment = metadata.get("general.alignment", 32)
        start = (stream.tell() + alignment - 1) // alignment * alignment
        for row in table.values():
            if row["type"] in (F32, F16):
                stream.seek(start + row["offset"])
                row["bytes"] = stream.read(math.prod(row["shape"]) * (4 if row["type"] == F32 else 2))
        return metadata, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantizer", type=Path)
    args = parser.parse_args()
    quantizer = str(args.quantizer.resolve())
    with tempfile.TemporaryDirectory(prefix="lfm3-audio-quant-policy-") as directory:
        root = Path(directory)
        source = root / "source.gguf"
        original = fixture(source, "lfm3audio")

        def run(label, input_path, quant, *extra):
            output = root / (label + ".gguf")
            result = subprocess.run([quantizer, str(input_path), str(output), quant, *extra],
                                    capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, (label, result.stdout, result.stderr)
            metadata, table = read_table(output)
            assert metadata["test.provenance"] == "model-free-fixture", label
            return output, table

        # quant -> (llm body type, tok_embd type)
        expect = {"q8_0": (Q8_0, Q8_0), "q6_k": (Q6_K, Q6_K), "q5_k": (Q5_K, Q6_K),
                  "q4_k": (Q4_K, Q6_K), "q4_0": (Q4_0, Q6_K)}
        q8_path = None
        for quant, (body, tok) in expect.items():
            output, table = run(quant, source, quant)
            for name in LLM_BODY:
                assert table[name]["type"] == body, (quant, name, table[name]["type"])
            assert table[TOK_EMBD]["type"] == tok, (quant, TOK_EMBD, table[TOK_EMBD]["type"])
            for name in ENC_BODY:
                assert table[name]["type"] == Q8_0, (quant, name, table[name]["type"])
            for name in PROTECTED_2D + PROTECTED_GENERIC:
                assert table[name]["type"] == F16 and table[name]["bytes"] == original[name], (quant, name)
            for name in F32_TENSORS:
                assert table[name]["type"] == F32 and table[name]["bytes"] == original[name], (quant, name)
            if quant == "q8_0":
                q8_path = output
            print(f"PASS {quant}: body {body}, tok_embd {tok}, enc.blk Q8_0 floor, byte-exact keeps")

        _, requantized = run("q8-to-q4", q8_path, "q4_k")
        assert all(requantized[n]["type"] == Q4_K for n in LLM_BODY)
        assert requantized[TOK_EMBD]["type"] == Q6_K
        assert all(requantized[n]["type"] == Q8_0 for n in ENC_BODY)
        assert all(requantized[n]["bytes"] == original[n] for n in PROTECTED_2D)
        print("PASS q8-to-q4 retains the precision policy")

        # Negative control: the same tensors under another architecture are quantized,
        # so every keep/floor assertion above depends on the lfm3audio rule.
        other = root / "other-source.gguf"
        fixture(other, "unrelated-architecture")
        _, table = run("other", other, "q4_k")
        assert all(table[n]["type"] == Q4_K for n in LLM_BODY + ENC_BODY + [TOK_EMBD] + PROTECTED_2D)
        assert all(table[n]["type"] == F16 for n in PROTECTED_GENERIC)
        print("PASS unrelated architectures quantize the lfm3audio carve-outs (rule is load-bearing)")


if __name__ == "__main__":
    main()
