#!/usr/bin/env python3
"""Lossless F32 reference conversion of pinned Ultra V2 Dense/Fusion only.

The upstream Hybrid requires CUDA BF16; this bundle is strictly a CPU
diagnostic input, not a released/runnable full V2 model.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_nemotron_aligner as bench

ARCH = "nemotron-fa-hybrid-reference"


def dense_layout():
    layout = {}
    for name, out, incoming in (("mel", 128, 80), ("hidden", 256, 1280), ("fuse", 128, 192),
                                ("q", 64, 1280)):
        layout[name + ".weight"] = (out, incoming)
        layout[name + ".bias"] = (out,)
    for i in range(4):
        layout[f"conv.{i}.weight"] = (128, 128, 5)
        layout[f"conv.{i}.bias"] = (128,)
    for name, out in (("out", 2), ("k", 64)):
        layout[name + ".weight"] = (out, 128, 1)
        layout[name + ".bias"] = (out,)
    return layout


def fusion_layout():
    return {"static": (4,), "net.0.weight": (32, 15), "net.0.bias": (32,),
            "net.2.weight": (4, 32), "net.2.bias": (4,)}


def convert(model, output, receipt):
    import gguf
    import numpy as np
    import torch

    # Authenticate every pinned source component and the manifest BEFORE
    # executing even the restricted weights-only deserializer.
    bench.verify_model(model)
    if output.exists() or receipt.exists():
        raise ValueError("refusing to overwrite an existing output or receipt")
    dense_path, fusion_path = model / "dense_boundary.pt", model / "adaptive_fusion.pt"
    dense = torch.load(dense_path, map_location="cpu", weights_only=True)
    fusion = torch.load(fusion_path, map_location="cpu", weights_only=True)
    if (dense.get("width") != 128 or fusion.get("dense_sha") != bench.MODEL_FILES["dense_boundary.pt"]
            or fusion.get("adaptive") is not True or fusion.get("fb") is not False):
        raise ValueError("pinned Dense/Fusion configuration mismatch")
    methods = {}
    arrays, records = {}, {}

    def add(source_file, prefix, name, tensor, shape):
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                or tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or not torch.isfinite(tensor).all().item()):
            raise ValueError(f"invalid pinned hybrid tensor {prefix}{name}")
        # PyTorch's original loads the state dict into float32 modules.
        # Half and BF16 -> F32 preserve every represented value exactly.
        array = np.ascontiguousarray(tensor.detach().float().numpy(), dtype=np.float32)
        target = prefix + name
        if target in arrays:
            raise ValueError(f"duplicate hybrid tensor {target}")
        arrays[target] = array
        records[target] = {"source_file": source_file, "source_name": name, "source_dtype": str(tensor.dtype),
                           "source_shape": list(shape), "stored_dtype": "float32", "stored_shape": list(array.shape),
                           "sha256": hashlib.sha256(array.data).hexdigest()}

    def state(source_file, prefix, mapping, layout):
        if set(mapping) != set(layout):
            raise ValueError(f"hybrid state inventory mismatch for {prefix}: {set(mapping) ^ set(layout)}")
        for name, shape in layout.items():
            add(source_file, prefix, name, mapping[name], shape)

    state(dense_path.name, "dense.", dense["state_dict"], dense_layout())
    for name in ("mean", "std"):
        add(dense_path.name, "dense.", name, dense[name], (80,))
    if not (arrays["dense.std"] > 0).all():
        raise ValueError("invalid pinned Dense normalizer")
    for endpoint in ("start", "end"):
        methods[endpoint] = fusion[endpoint + "_cfg"]["method"]
        if methods[endpoint] not in ("mean", "median"):
            raise ValueError("invalid pinned Fusion decoding method")
        state(fusion_path.name, "fusion." + endpoint + ".", fusion[endpoint], fusion_layout())
    if len(arrays) != 32:
        raise ValueError("unexpected hybrid tensor count")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nemotron-fa-hybrid-", dir=output.parent) as temp:
        path = Path(temp) / "hybrid.gguf"
        writer = gguf.GGUFWriter(str(path), arch=ARCH, use_temp_file=True)
        writer.add_string(ARCH + ".source_revision", bench.REVISION)
        writer.add_string(ARCH + ".scope", "Dense/Fusion F32 diagnostic only; not CUDA BF16")
        writer.add_string(ARCH + ".dense_sha256", bench.MODEL_FILES["dense_boundary.pt"])
        writer.add_string(ARCH + ".fusion_sha256", bench.MODEL_FILES["adaptive_fusion.pt"])
        writer.add_uint32(ARCH + ".sample_rate", 16000)
        for endpoint, method in methods.items():
            writer.add_string(ARCH + ".fusion." + endpoint + ".method", method)
        try:
            for name, array in arrays.items():
                writer.add_tensor(name, array)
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
            if (list(tensor.data.shape) != record["stored_shape"] or str(tensor.data.dtype) != record["stored_dtype"]
                    or hashlib.sha256(tensor.data.data).hexdigest() != record["sha256"]):
                raise ValueError(f"hybrid GGUF roundtrip mismatch: {tensor.name}")
        if observed != set(records):
            raise ValueError("hybrid GGUF inventory mismatch")
        del reader
        digest = bench.sha256(path)
        path.rename(output)
    bench.write_json(receipt, {"revision": bench.REVISION, "architecture": ARCH, "runnable": False,
                               "scope": "F32 CPU diagnostic, not full V2 CUDA BF16", "methods": methods,
                               "gguf_sha256": digest, "gguf_bytes": output.stat().st_size,
                               "tensor_count": len(records), "tensors": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    convert(args.model, args.output, args.receipt)


if __name__ == "__main__":
    main()
