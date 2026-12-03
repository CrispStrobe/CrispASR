"""Verify the offline Redux Q2_0 wire layout against hand-packed source data."""

import importlib.util
from pathlib import Path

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
