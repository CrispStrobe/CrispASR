"""Repack Moondream Redux's base-3 encoder weights into ggml Q2_0."""

import numpy as np


def pack_q2_0(qweight: np.ndarray, scales: np.ndarray, in_features: int, group: int) -> np.ndarray:
    """Return a uint8 array of Q2_0 blocks, with the input dimension packed along the last axis."""
    block_size = 64
    block_bytes = 18
    if group <= 0 or group % block_size or in_features <= 0 or in_features % group:
        raise ValueError("Q2_0 requires whole scale groups of a multiple of 64 weights")
    if (qweight.dtype != np.uint8 or qweight.ndim != 2 or not qweight.shape[0]
            or qweight.shape[1] != (in_features + 4) // 5):
        raise ValueError("invalid shape or dtype for base-3 packed weights")
    rows = qweight.shape[0]
    if scales.dtype.type != np.float16 or scales.shape != (rows, in_features // group):
        raise ValueError("expected one FP16 scale per group in each row")
    if np.any(qweight >= 3**5) or not np.isfinite(scales).all():
        raise ValueError("invalid base-3 byte or non-finite scale")

    blocks = in_features // block_size
    # Both formats decode code c as scale * (c - 1). Drop base-3 row padding before packing four codes per byte in ggml's least-significant-first order.
    trits = (qweight[..., None] // (3 ** np.arange(5, dtype=np.uint8))) % 3
    codes = trits.reshape(rows, -1)[:, :in_features].reshape(rows, blocks, 16, 4)
    packed = np.empty((rows, blocks, block_bytes), dtype=np.uint8)
    # Every block carries its own little-endian FP16 scale. Repeat the original bits across the blocks in that source group.
    block_scales = np.repeat(scales.astype("<f2", copy=False), group // block_size, axis=1)
    packed[..., :2] = block_scales.view(np.uint8).reshape(rows, blocks, 2)
    packed[..., 2:] = np.bitwise_or.reduce(codes << np.arange(0, 8, 2, dtype=np.uint8), axis=-1)
    return packed.reshape(rows, blocks * block_bytes)
