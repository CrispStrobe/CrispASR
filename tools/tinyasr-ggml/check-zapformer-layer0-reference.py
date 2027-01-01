#!/usr/bin/env python3
"""Check the retained Korean Zapformer layer-zero fixture without inference."""

import argparse
import hashlib
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFReader
import numpy as np


REVISION = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
TZF_SHA256 = "e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b"
FILES = {
    "ko-encoder0.gguf": "74165351aa2667b7fb912cee17ca67a7c8525038481377e501af124923db4b01",
    "ko-layer0-f32-ref.gguf": "397ae68052f06100519f6be2d21dfec25c292b7e654e29c1589e94b118b6f477",
    "ko-packed-ref.gguf": "0e7594c996bf77b4563f1315b1dc33c01a01221e72a557a18f70216f0afc9ddd",
}
FRAMES = 160
WIDTH = 256
HEADS = 4
QUERY = 48
POSITION = 4
VALUE = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_pinned(directory, name):
    path = directory / name
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for data in iter(lambda: file.read(1 << 20), b""):
            digest.update(data)
    require(digest.hexdigest() == FILES[name], f"{name}: SHA-256 mismatch")
    return GGUFReader(path)


def check_fields(reader, values):
    for key, expected in values.items():
        field = reader.get_field(key)
        require(field is not None and field.contents() == expected, f"unexpected metadata for {key}")


def check_shapes(reader, shapes):
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    for name, shape in shapes.items():
        tensor = tensors.get(name)
        require(tensor is not None, f"missing tensor {name}")
        require(tuple(tensor.shape) == shape, f"unexpected GGUF dimensions for {name}: {tensor.shape}")
        require(tensor.tensor_type == GGMLQuantizationType.F32, f"expected F32 storage for {name}")
    return {name: tensors[name].data for name in shapes}


def attention_errors(trace):
    """Use stored QKP and lag rows to check attention log ratios at 16 queries."""
    qkp = trace["l0_qkp"].astype(np.float64)
    pos = trace["l0_pos"].astype(np.float64)
    attention = trace["l0_attention"]
    q_width = HEADS * QUERY
    scale = 1.0 / np.sqrt(QUERY)
    errors = np.zeros(3)
    keys = np.arange(FRAMES)
    for head in range(HEADS):
        q = slice(head * QUERY, (head + 1) * QUERY)
        k = slice(q_width + q.start, q_width + q.stop)
        p = slice(head * POSITION, (head + 1) * POSITION)
        for query in (0, 17, 79, FRAMES - 1):
            row = attention[head, query].astype(np.float64)
            require(np.all(row > 0), "full-context attention row has masked keys")
            observed = np.log(row / row[query])
            content = (qkp[:, k] @ qkp[query, q]) * scale
            positional_query = qkp[query, 2 * q_width:][p]
            relative = pos[FRAMES - 1 - query + keys, p] @ positional_query
            reversed_lag = pos[FRAMES - 1 + query - keys, p] @ positional_query
            for i, logits in enumerate((content + relative, content + reversed_lag, content + relative * scale)):
                errors[i] = max(errors[i], np.max(np.abs(observed - (logits - logits[query]))))
    return errors


def check_reference(reader, precision):
    check_fields(reader, {
        "crispasr.ref.backend": "tinyasr",
        "crispasr.ref.tinyasr_revision": REVISION,
        "crispasr.ref.tinyasr_source_sha256": TZF_SHA256,
        "crispasr.ref.tinyasr_language": "ko",
        "crispasr.ref.tinyasr_frontend": "packed",
        "crispasr.ref.tinyasr_layer0": precision,
    })
    shapes = {name: (WIDTH, FRAMES) for name in (
        "l0_input", "l0_qkp_input", "l0_ff1", "l0_sa1", "l0_conv1", "l0_ff2", "l0_norm", "encoder_layer_0",
    )}
    shapes.update({
        "encoder_input": (WIDTH, FRAMES - 1),
        "language_id": (1,),
        "l0_pe": (128, 2 * FRAMES - 1),
        "l0_pos": (HEADS * POSITION, 2 * FRAMES - 1),
        "l0_qkp": (HEADS * (2 * QUERY + POSITION), FRAMES),
        "l0_vg": (3 * HEADS * VALUE, FRAMES),
        "l0_attention": (FRAMES, FRAMES, HEADS),
    })
    trace = check_shapes(reader, shapes)
    require(trace["language_id"][0] == 0, "unexpected Korean language slot")
    require(np.array_equal(trace["l0_input"][-1], trace["l0_input"][-2]), "layer input lost repeat-last padding")
    require(np.array_equal(np.clip(trace["l0_norm"], -5, 5), trace["encoder_layer_0"]), "post-norm clamp mismatch")
    pe = trace["l0_pe"]
    require(np.all(pe[FRAMES - 1, :64] == 1) and np.all(pe[FRAMES - 1, 64:] == 0), "zero-lag basis mismatch")
    require(np.array_equal(pe[:, :64], pe[::-1, :64]), "real lag basis lost even symmetry")
    require(np.array_equal(pe[:, 64:], -pe[::-1, 64:]), "imaginary lag basis lost odd symmetry")
    require(np.max(np.abs(trace["l0_attention"].sum(axis=-1) - 1)) < 1e-6, "attention is not normalized over keys")
    correct, reversed_lag, scaled_position = attention_errors(trace)
    require(correct < 2e-4, f"incorrect attention log-ratio layout: {correct:.6g}")
    require(min(reversed_lag, scaled_position) > 1e-2,
            "lag and score-scale controls must distinguish incorrect layouts")
    print(f"{precision}: shapes and attention PASS, log-ratio max errors "
          f"{correct:.6g} (reference), {reversed_lag:.6g} (wrong lag), {scaled_position:.6g} (wrong scale)")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_directory", type=Path, help="directory containing the three retained fixtures")
    directory = parser.parse_args().archive_directory
    weights = read_pinned(directory, "ko-encoder0.gguf")
    check_fields(weights, {
        "tinyasr.encoder_type": "zapformer",
        "tinyasr.source_sha256": TZF_SHA256,
        "tinyasr.encoder_dim.0": WIDTH,
        "tinyasr.downsampling_factor.0": 1,
        "tinyasr.num_heads.0": HEADS,
        "tinyasr.query_head_dim.0": QUERY,
        "tinyasr.pos_head_dim.0": POSITION,
        "tinyasr.value_head_dim.0": VALUE,
        "tinyasr.cnn_module_kernel.0": 31,
    })
    check_shapes(weights, {
        "enc.0.proj.weight": (WIDTH, WIDTH),
        "enc.0.l.0.self_attn.qkp_in_proj.weight": (WIDTH, HEADS * (2 * QUERY + POSITION)),
        "enc.0.l.0.self_attn.rel_pos.weight": (128, POSITION, HEADS),
        "enc.0.l.0.self_attn.vg_in_proj.weight": (WIDTH, 3 * HEADS * VALUE),
        "enc.0.l.0.conv_module.dw.weight": (31, 1, WIDTH),
    })
    f32 = check_reference(read_pinned(directory, "ko-layer0-f32-ref.gguf"), "f32")
    packed = check_reference(read_pinned(directory, "ko-packed-ref.gguf"), "packed")
    for name in ("encoder_input", "l0_input", "l0_pe"):
        require(np.array_equal(f32[name], packed[name]), f"precision arms disagree at {name}")
    print("Packed and F32 layer-zero arms share identical incoming activations and relative basis.")


if __name__ == "__main__":
    main()
