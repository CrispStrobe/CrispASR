#!/usr/bin/env python3
"""Lossless, pinned #813 acoustic and local-head tensor bundle for native development.

This is NOT a runnable CrispASR model: the native architecture and the Dense
Boundary / Adaptive Fusion engines still need source-verified implementation.
The intentionally separate architecture name prevents accidental dispatch.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_nemotron_aligner as bench

ARCH = "nemotron-fa-reference"
MAIN = "model.safetensors"


def dense_layer_shapes(width, head_width, inner):
    return {
        "attn.w_qkv.weight": (3 * width, width),
        "attn.out_proj.weight": (width, width),
        "attn.out_proj.bias": (width,),
        **{f"attn.{q}_norm.{p}": (head_width,) for q in ("q", "k") for p in ("weight", "bias")},
        **{f"norm{i}.{p}": (width,) for i in (1, 2) for p in ("weight", "bias")},
        "ffn.net.0.weight": (inner, width),
        "ffn.net.0.bias": (inner,),
        "ffn.net.3.weight": (width, inner),
        "ffn.net.3.bias": (width,),
    }


def acoustic_layout():
    """Exact shape contract from the hosted pinned Safetensors inventory."""
    enc = "perception.encoder.asr_encoder."
    adapter = "ctc_timestamp.decoder."
    rows = {}

    def add(source, destination, dtype, shape):
        rows[source] = (destination, dtype, shape)

    for name, prefix, short, dtype, blocks, head, inner in (
        ("encoder", enc, "enc.", "BF16", 32, 128, 5120),
        ("timestamp adapter", adapter + "transformer.", "adapter.block.", "F32", 2, 80, 640),
    ):
        for norm in ("embed_norm", "final_norm"):
            for p in ("weight", "bias"):
                add(prefix + norm + "." + p, short + norm + "." + p, dtype, (1280,))
        for i in range(blocks):
            for leaf, shape in dense_layer_shapes(1280, head, inner).items():
                add(prefix + f"layers.{i}." + leaf, short + f"layers.{i}." + leaf, dtype, shape)
    add(enc + "pre_encode.proj.weight", "enc.pre_encode.proj.weight", "BF16", (1280, 1024))
    for p in ("weight", "bias"):
        add("perception.encoder.asr_norm." + p, "enc.asr_norm." + p, "BF16", (1280,))
    add("perception.preprocessor.featurizer.fb", "frontend.fb", "BF16", (1, 128, 257))
    add("perception.preprocessor.featurizer.window", "frontend.window", "BF16", (400,))
    add("perception.proj.weight", "perception.proj.weight", "BF16", (2688, 1280))
    add("perception.proj.bias", "perception.proj.bias", "BF16", (2688,))
    add(adapter + "decoder_layers.0.weight", "adapter.ctc.weight", "F32", (23863, 1280, 1))
    add(adapter + "decoder_layers.0.bias", "adapter.ctc.bias", "F32", (23863,))
    add(adapter + "upsample.weight", "adapter.upsample.weight", "F32", (1280, 1280, 2))
    add(adapter + "upsample.bias", "adapter.upsample.bias", "F32", (1280,))
    add(adapter + "upsample_factor", "adapter.upsample_factor", "I64", ())
    add(adapter + "residual_scale", "adapter.residual_scale", "F32", ())
    add("ctc_timestamp.tokenizer.model_proto", "tokenizer.model_proto", "U8", (632302,))
    return rows


def validate_layout(inventory):
    expected = acoustic_layout()
    for name, (_, dtype, shape) in expected.items():
        actual = inventory.get(name)
        if actual is None or actual["dtype"] != dtype or tuple(actual["shape"]) != shape:
            raise ValueError(f"source tensor mismatch: {name}: expected {dtype} {shape}, got {actual}")
    # Reject unexpected acoustic/adapter tensors, rather than silently dropping
    # a model component. Diarization is not part of this plain-text bundle.
    prefixes = ("perception.encoder.asr_encoder.", "perception.encoder.asr_norm.",
                "perception.preprocessor.", "perception.proj.", "ctc_timestamp.")
    extra = sorted(k for k in inventory if k.startswith(prefixes) and k not in expected)
    if extra:
        raise ValueError(f"unmapped acoustic tensors: {extra}")
    return expected


def normalize_tensor(tensor, dtype):
    import numpy as np
    # BF16 -> F32 is exact. Do not quantize, squeeze convolution axes, or
    # transpose the original PyTorch layout. GGUF records dimensions reversed.
    if dtype in ("BF16", "F32"):
        result = tensor.float().numpy()
    elif dtype == "I64":
        result = tensor.numpy()
    elif dtype == "U8":
        # GGML I8 is a byte container; preserve the SentencePiece protobuf bits.
        result = tensor.numpy().view(np.int8)
    else:
        raise ValueError(f"unsupported source dtype {dtype}")
    return np.ascontiguousarray(result.reshape((1,)) if result.ndim == 0 else result)


def convert(model, output, receipt):
    import gguf
    import numpy as np
    from safetensors import safe_open

    bench.verify_model(model)
    if output.exists() or receipt.exists():
        raise ValueError("refusing to overwrite an existing output or receipt")
    layout = validate_layout(bench.safetensors_inventory(model / MAIN))
    heads = ("start_local_head.safetensors", "end_local_head.safetensors")
    mappings = {MAIN: layout}
    for path in heads:
        inventory = bench.safetensors_inventory(model / path)
        expected_count = 35 if path.startswith("start") else 15
        if len(inventory) != expected_count or any(v["dtype"] != "F32" for v in inventory.values()):
            raise ValueError(f"local head inventory mismatch: {path}")
        mappings[path] = {
            k: (path.split("_", 1)[0] + "." + k, v["dtype"], tuple(v["shape"]))
            for k, v in inventory.items()
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    with tempfile.TemporaryDirectory(prefix="nemotron-fa-", dir=output.parent) as temp:
        path = Path(temp) / "reference.gguf"
        writer = gguf.GGUFWriter(str(path), arch=ARCH, use_temp_file=True)
        writer.add_string(ARCH + ".source_revision", bench.REVISION)
        writer.add_string(ARCH + ".scope", "plain-text acoustic and local heads; not runnable")
        writer.add_uint32(ARCH + ".sample_rate", 16000)
        writer.add_uint32(ARCH + ".blank_id", 23862)
        writer.add_uint32(ARCH + ".ctc_vocab_size", 23863)
        try:
            for file, mapping in mappings.items():
                with safe_open(str(model / file), framework="pt", device="cpu") as source:
                    for original, (target, dtype, shape) in mapping.items():
                        if target in records:
                            raise ValueError(f"duplicate GGUF name: {target}")
                        array = normalize_tensor(source.get_tensor(original), dtype)
                        if array.shape != (shape or (1,)) or not np.isfinite(array).all():
                            raise ValueError(f"invalid source array: {original}")
                        writer.add_tensor(target, array)
                        records[target] = {"source_file": file, "source_name": original,
                                           "source_dtype": dtype, "source_shape": list(shape),
                                           "stored_dtype": str(array.dtype), "stored_shape": list(array.shape),
                                           "sha256": hashlib.sha256(array.data).hexdigest()}
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        reader = gguf.GGUFReader(str(path))
        observed = set()
        for tensor in reader.tensors:
            record = records[tensor.name]
            observed.add(tensor.name)
            if (list(tensor.data.shape) != record["stored_shape"] or
                    str(tensor.data.dtype) != record["stored_dtype"] or
                    hashlib.sha256(tensor.data.data).hexdigest() != record["sha256"]):
                raise ValueError(f"GGUF roundtrip mismatch: {tensor.name}")
        if observed != set(records):
            raise ValueError("GGUF roundtrip tensor inventory mismatch")
        del reader
        digest = bench.sha256(path)
        path.rename(output)
    bench.write_json(receipt, {"revision": bench.REVISION, "architecture": ARCH, "runnable": False,
                               "gguf_sha256": digest, "gguf_bytes": output.stat().st_size,
                               "tensor_count": len(records), "tensors": records,
                               "not_converted": ["dense_boundary.pt", "adaptive_fusion.pt",
                                                 "diarization branch"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    convert(args.model, args.output, args.receipt)


if __name__ == "__main__":
    main()
