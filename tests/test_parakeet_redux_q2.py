"""Verify the offline Redux Q2_0 wire layout against hand-packed source data."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture(scope="module")
def pack():
    path = Path(__file__).resolve().parents[1] / "models" / "parakeet_redux_q2.py"
    spec = importlib.util.spec_from_file_location("parakeet_redux_q2", path)
    if not path.exists():
        pytest.fail("the Redux Q2_0 packer has not been implemented")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.pack_q2_0


def test_preserves_ternary_codes_and_fp16_scale_bytes(pack):
    rows = np.array([[i % 3 for i in range(256)], [(2 - i) % 3 for i in range(256)]], dtype=np.uint8)
    scales = np.array([[0x3C00, 0xC000], [0x8000, 0x0001]], dtype="<u2").view("<f2")
    # Build input independently, in the source format's low-trit-first order.
    source = np.zeros((2, 52), dtype=np.uint8)
    for r, row in enumerate(rows):
        for i, code in enumerate(row):
            source[r, i // 5] += int(code) * 3 ** (i % 5)

    packed = pack(source, scales, 256, 128).reshape(2, 4, 18)
    assert packed.dtype == np.uint8
    for r in range(2):
        for block in range(4):
            assert packed[r, block, :2].tobytes() == scales[r, block // 2].tobytes()
        for i in range(256):
            byte = int(packed[r, i // 64, 2 + i % 64 // 4])
            assert (byte >> (2 * (i % 4))) & 3 == rows[r, i]


@pytest.mark.parametrize("problem", ("shape", "scale_type", "scale_nan", "byte", "group"))
def test_rejects_malformed_source(pack, problem):
    source = np.zeros((2, 26), dtype=np.uint8)
    scales = np.ones((2, 1), dtype=np.float16)
    group = 128
    if problem == "shape":
        source = source[:, :-1]
    elif problem == "scale_type":
        scales = scales.astype(np.float32)
    elif problem == "scale_nan":
        scales[0, 0] = np.nan
    elif problem == "byte":
        source[0, 0] = 243
    elif problem == "group":
        group = 32
    with pytest.raises(ValueError):
        pack(source, scales, 128, group)


@pytest.mark.parametrize("problem", [None, "missing projection", "wrong row count"])
def test_converter_writes_q2_pointwise_matrix(tmp_path, problem):
    gguf = pytest.importorskip("gguf")
    if not hasattr(gguf.GGMLQuantizationType, "Q2_0"):
        pytest.skip("converter round-trip requires gguf-py with Q2_0")
    safetensors = pytest.importorskip("safetensors.numpy")
    for dependency in ("torch", "sentencepiece", "yaml", "librosa"):
        pytest.importorskip(dependency)

    projection = "encoder.layers.0.conv.pointwise_conv1"
    config = {
        "model_type": "parakeet_tdt", "ternary_group_size": 64,
        "encoder_config": {
            "hidden_size": 64, "intermediate_size": 256, "num_hidden_layers": 1,
            "num_attention_heads": 1, "subsampling_factor": 8, "subsampling_conv_channels": 16,
            "conv_kernel_size": 9,
        },
        "decoder_hidden_size": 16, "num_decoder_layers": 2, "durations": [0, 1, 2, 3, 4],
    }
    manifest = {
        "format": "thrush-ternary-v2", "quant": {"mode": "ternary", "group_size": 64},
        "quantized_modules": [{"name": projection, "in_features": 64, "out_features": 128, "group_size": 64}],
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "ternary.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text('{"model": {"vocab": {"a": 0}}}', encoding="utf-8")
    tensors = {"decoder.decoder_projector.weight": np.ones((16, 16), dtype=np.float16)}
    if problem != "missing projection":
        rows = 127 if problem == "wrong row count" else 128
        tensors[projection + ".qweight"] = np.zeros((rows, 13), dtype=np.uint8)
        tensors[projection + ".scales"] = np.ones((rows, 1), dtype=np.float16)
    safetensors.save_file(tensors, str(tmp_path / "model.safetensors"))

    script = Path(__file__).resolve().parents[1] / "models" / "convert-parakeet-to-gguf.py"
    output = tmp_path / "redux.gguf"
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(script), "--hf", str(tmp_path), "--quant", "q2_0", "--output", str(output)],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )
    if problem is not None:
        assert result.returncode != 0 and not output.exists()
        assert problem in result.stderr
        return

    assert result.returncode == 0, result.stderr
    reader = gguf.GGUFReader(output)
    tensor = next(t for t in reader.tensors if t.name == "encoder.layers.0.conv.pw1.weight")
    assert int(tensor.tensor_type) == 42
    assert tuple(tensor.shape) == (64, 128)
    assert tensor.data.tobytes() == (b"\x00\x3c" + bytes(16)) * 128
