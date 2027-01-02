#!/usr/bin/env python3
"""
Convert rhasspy/piper ONNX + JSON config → GGUF for the CrispASR
`piper` backend.

Piper uses VITS (Variational Inference TTS):
  - TextEncoder: 6-layer relative-position transformer (192-d, 2 heads)
  - StochasticDurationPredictor: flow-based duration model
  - ResidualCouplingFlow: 4 affine coupling blocks with WaveNet
  - HiFi-GAN decoder: 3 upsample stages + 9 resblocks (high quality: 4 + 12)

Produces ONE GGUF containing all weights + JSON config as KV metadata.

Usage:
    python models/convert-piper-to-gguf.py \
        --onnx /mnt/storage/piper/en_US-lessac-medium.onnx \
        --json /mnt/storage/piper/en_US-lessac-medium.onnx.json \
        --output /mnt/storage/piper/piper-en_US-lessac-medium-f16.gguf

    # Auto-detect JSON sidecar:
    python models/convert-piper-to-gguf.py \
        --onnx /mnt/storage/piper/en_US-lessac-medium.onnx \
        --output /mnt/storage/piper/piper-en_US-lessac-medium-f16.gguf
"""

from __future__ import annotations

import argparse
import unicodedata
import json
import os
import sys
from pathlib import Path

import numpy as np

# EU AI Act Art. 50(4): whose voice this checkpoint's preset speakers are.
# Shared with every other converter so the metadata key cannot drift — a drift
# fails OPEN (the stamp is simply never found) and nothing errors.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _speaker_identity_arg import add_speaker_identity_arg, stamp_speaker_identity


try:
    from gguf import GGUFWriter, GGMLQuantizationType
except ImportError:
    sys.exit("pip install gguf")

try:
    import onnx
    from onnx import numpy_helper
except ImportError:
    sys.exit("pip install onnx")


def load_onnx_tensors(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    """Extract all initializer tensors from ONNX model."""
    tensors = {}
    for init in model.graph.initializer:
        tensors[init.name] = numpy_helper.to_array(init)
    return tensors


def name_anonymous_convs(model: onnx.ModelProto, tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Name the weights that the ONNX export calls onnx::Conv_NNNN after the bias of the same convolution.

    These are the convolutions with weight normalization in the flow: in_layers and res_skip_layers, and
    cond_layer in models with several speakers.
    """
    renamed = dict(tensors)
    for node in model.graph.node:
        if node.op_type in ("Conv", "ConvTranspose") and len(node.input) == 3 and node.input[1].startswith(f"onnx::{node.op_type}_"):
            weight, bias = node.input[1], node.input[2]
            if weight in renamed and bias.endswith(".bias"):
                renamed[bias[: -len("bias")] + "weight"] = renamed.pop(weight)
    left = [k for k in renamed if k.startswith(("onnx::Conv_", "onnx::ConvTranspose_"))]
    if left:
        sys.exit(f"Convolution weights without a name: {left}")
    return renamed


def transpose_conv_weight(arr: np.ndarray) -> np.ndarray:
    """Transpose conv1d weight from PyTorch (Cout, Cin, K) to ggml (K, Cin, Cout)."""
    if arr.ndim == 3:
        return np.ascontiguousarray(arr.transpose(2, 1, 0))
    return arr


def main():
    parser = argparse.ArgumentParser(description="Convert Piper ONNX → GGUF")
    parser.add_argument("--onnx", required=True, help="Path to .onnx model")
    parser.add_argument("--json", default=None, help="Path to .onnx.json config (auto-detected if omitted)")
    parser.add_argument("--output", required=True, help="Output .gguf path")
    add_speaker_identity_arg(parser)
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    json_path = Path(args.json) if args.json else onnx_path.with_suffix(".onnx.json")

    if not json_path.exists():
        # Try appending .json to the full onnx filename
        json_path = Path(str(onnx_path) + ".json")
    if not json_path.exists():
        sys.exit(f"JSON config not found at {json_path}")

    print(f"Loading ONNX model: {onnx_path}")
    model = onnx.load(str(onnx_path))
    tensors = load_onnx_tensors(model)

    print(f"Loading config: {json_path}")
    with open(json_path, encoding="utf-8") as f:
        config = json.load(f)

    tensors = name_anonymous_convs(model, tensors)

    mms = config.get("phoneme_type") == "graphemes" and config.get("lang_code") == "grc"
    if mms:
        if (config["phoneme_id_map"].get(config.get("blank")) != 0 or config.get("use_eos_bos")
                or not all(config.get(k) for k in ("add_blank_char", "blank_at_start", "blank_at_end"))):
            sys.exit("Unsupported Greek MMS blank layout")
        tensors = {name.removeprefix("model."): value for name, value in tensors.items()}

    # Rename the phoneme embedding (ONNX names it 'sid' due to export quirk)
    if "sid" in tensors:
        tensors["enc_p.emb.weight"] = tensors.pop("sid")

    # ── Write GGUF ──────────────────────────────────────────────────
    writer = GGUFWriter(str(args.output), arch="piper")
    stamp_speaker_identity(writer, args)

    # Hparams from config
    sample_rate = config.get("audio", {}).get("sample_rate", 22050)
    num_symbols = config.get("num_symbols", 256)
    num_speakers = config.get("num_speakers", 1)
    espeak_voice = config.get("espeak", {}).get("voice", "en-us")
    noise_scale = config.get("inference", {}).get("noise_scale", 0.667)
    length_scale = config.get("inference", {}).get("length_scale", 1.0)
    noise_w = config.get("inference", {}).get("noise_w", 0.8)

    # Architecture hparams (derived from tensor shapes)
    emb_weight = tensors.get("enc_p.emb.weight")
    if mms:
        num_symbols = len(emb_weight)
        writer.add_string("piper.frontend", "mms")
        writer.add_string("piper.language_code", "grc")
        writer.add_string("general.license", "cc-by-nc-4.0")
        espeak_voice = "grc"
    hidden_channels = int(emb_weight.shape[1]) if emb_weight is not None else 192
    proj_weight = tensors.get("enc_p.proj.weight")
    inter_channels = int(proj_weight.shape[0]) // 2 if proj_weight is not None else 192

    ffn0_w = tensors.get("enc_p.encoder.ffn_layers.0.conv_1.weight")
    filter_channels = int(ffn0_w.shape[0]) if ffn0_w is not None else 768

    # Count encoder layers
    n_layers_enc = 0
    while f"enc_p.encoder.attn_layers.{n_layers_enc}.conv_q.weight" in tensors:
        n_layers_enc += 1

    # Count flow blocks
    n_flow_blocks = 0
    for idx in [0, 2, 4, 6, 8, 10]:
        if f"flow.flows.{idx}.pre.weight" in tensors:
            n_flow_blocks += 1

    # Count WaveNet layers per flow block
    n_wn_layers = 0
    while f"flow.flows.0.enc.in_layers.{n_wn_layers}.bias" in tensors:
        n_wn_layers += 1

    # WaveNet kernel size
    wn_w = tensors.get("flow.flows.0.enc.in_layers.0.weight")
    wn_kernel_size = int(wn_w.shape[2]) if wn_w is not None else 5

    # Attention heads: hidden_channels / head_dim
    # emb_rel_k shape is (1, 2*window+1, head_dim) — first dim is always 1
    rel_k = tensors.get("enc_p.encoder.attn_layers.0.emb_rel_k")
    head_dim = int(rel_k.shape[2]) if rel_k is not None else 96
    n_heads = hidden_channels // head_dim

    # HiFi-GAN config from tensor shapes
    n_upsample_stages = 0
    upsample_rates = []
    upsample_kernels = []
    while f"dec.ups.{n_upsample_stages}.weight" in tensors:
        w = tensors[f"dec.ups.{n_upsample_stages}.weight"]
        kernel = int(w.shape[2])
        stride = kernel // 2  # standard VITS convention: kernel = 2*stride
        upsample_rates.append(stride)
        upsample_kernels.append(kernel)
        n_upsample_stages += 1

    upsample_initial_channel = int(tensors["dec.conv_pre.weight"].shape[0]) if "dec.conv_pre.weight" in tensors else 256

    # Resblock kernel sizes
    resblock_kernel_sizes = []
    for i in range(12):
        # Voices of high quality have two convolutions per step (HiFi-GAN's ResBlock1)
        for key in (f"dec.resblocks.{i}.convs.0.weight", f"dec.resblocks.{i}.convs1.0.weight"):
            if key in tensors:
                k = int(tensors[key].shape[2])
                if k not in resblock_kernel_sizes:
                    resblock_kernel_sizes.append(k)

    # Count SDP flow layers
    n_sdp_flows = 0
    for idx in [3, 5, 7, 9, 11]:
        if f"dp.flows.{idx}.pre.weight" in tensors:
            n_sdp_flows += 1

    # SDP convflow num_bins (from proj output dim: 3*num_bins - 1)
    sdp_proj = tensors.get("dp.flows.3.proj.weight")
    sdp_num_bins = (int(sdp_proj.shape[0]) + 1) // 3 if sdp_proj is not None else 10

    # SDP DDSConv layers per flow
    n_sdp_dds_layers = 0
    while f"dp.flows.3.convs.convs_sep.{n_sdp_dds_layers}.weight" in tensors:
        n_sdp_dds_layers += 1

    # SDP main DDSConv layers
    n_sdp_main_dds_layers = 0
    while f"dp.convs.convs_sep.{n_sdp_main_dds_layers}.weight" in tensors:
        n_sdp_main_dds_layers += 1

    print(f"Architecture: hidden={hidden_channels}, inter={inter_channels}, "
          f"filter={filter_channels}, heads={n_heads}×{head_dim}")
    print(f"Encoder: {n_layers_enc} layers")
    print(f"Flow: {n_flow_blocks} blocks × {n_wn_layers} WN layers (k={wn_kernel_size})")
    print(f"SDP: {n_sdp_flows} ConvFlow layers, num_bins={sdp_num_bins}, "
          f"dds_layers={n_sdp_dds_layers}")
    print(f"Decoder: {n_upsample_stages} upsample stages, rates={upsample_rates}, "
          f"kernels={upsample_kernels}")
    print(f"Resblock kernels: {resblock_kernel_sizes}")
    print(f"Sample rate: {sample_rate}, Speakers: {num_speakers}")

    # Write metadata
    writer.add_uint32("piper.hidden_channels", hidden_channels)
    writer.add_uint32("piper.inter_channels", inter_channels)
    writer.add_uint32("piper.filter_channels", filter_channels)
    writer.add_uint32("piper.n_heads", n_heads)
    writer.add_uint32("piper.head_dim", head_dim)
    writer.add_uint32("piper.n_layers_enc", n_layers_enc)
    writer.add_uint32("piper.n_flow_blocks", n_flow_blocks)
    writer.add_uint32("piper.n_wn_layers", n_wn_layers)
    writer.add_uint32("piper.wn_kernel_size", wn_kernel_size)
    writer.add_uint32("piper.n_upsample_stages", n_upsample_stages)
    writer.add_uint32("piper.upsample_initial_channel", upsample_initial_channel)
    writer.add_uint32("piper.num_symbols", num_symbols)
    writer.add_uint32("piper.num_speakers", num_speakers)
    speaker_ids = config.get("speaker_id_map", {})
    if num_speakers > 1 and sorted(speaker_ids.values()) == list(range(num_speakers)):
        writer.add_array("piper.speaker_names", sorted(speaker_ids, key=speaker_ids.get))
    writer.add_uint32("piper.sample_rate", sample_rate)
    writer.add_uint32("piper.n_sdp_flows", n_sdp_flows)
    writer.add_uint32("piper.sdp_num_bins", sdp_num_bins)
    writer.add_uint32("piper.n_sdp_dds_layers", n_sdp_dds_layers)
    writer.add_uint32("piper.n_sdp_main_dds_layers", n_sdp_main_dds_layers)
    writer.add_float32("piper.noise_scale", noise_scale)
    writer.add_float32("piper.length_scale", length_scale)
    writer.add_float32("piper.noise_w", noise_w)
    writer.add_string("piper.espeak_voice", espeak_voice)

    # Write upsample rates and kernels as individual entries
    for i, (rate, kernel) in enumerate(zip(upsample_rates, upsample_kernels)):
        writer.add_uint32(f"piper.upsample_rate.{i}", rate)
        writer.add_uint32(f"piper.upsample_kernel.{i}", kernel)
    for i, k in enumerate(resblock_kernel_sizes):
        writer.add_uint32(f"piper.resblock_kernel.{i}", k)

    # Write phoneme_id_map as JSON string (runtime parses it)
    phoneme_id_map = config.get("phoneme_id_map", {})
    if mms:
        if not all(len(k) == 1 and isinstance(v, int) and 0 <= v < num_symbols for k, v in phoneme_id_map.items()):
            sys.exit("Invalid MMS grapheme vocabulary")
        phoneme_id_map = {k: [v] for k, v in phoneme_id_map.items()}
        for k, ids in list(phoneme_id_map.items()):
            if len(k.title()) == 1 and k != "ς":
                phoneme_id_map.setdefault(k.title(), ids)
        for k, ids in list(phoneme_id_map.items()):
            phoneme_id_map.setdefault(unicodedata.normalize("NFD", k), ids)
    writer.add_string("piper.phoneme_id_map", json.dumps(phoneme_id_map, ensure_ascii=False))

    # Language info
    lang_info = config.get("language", {})
    if lang_info and not mms:
        writer.add_string("piper.language_code", lang_info.get("code", ""))
        writer.add_string("piper.language_family", lang_info.get("family", ""))

    # ── Write tensors ───────────────────────────────────────────────
    n_written = 0
    n_skipped = 0

    # The export keeps the last affine step of the duration predictor as (z - m) * exp(-logs), with exp(-logs) as a
    # constant whose name depends on the version of torch. Without it the voice speaks too fast or too slowly.
    mean_name = "model.dp.flows.0.m" if mms else "dp.flows.0.m"
    after_m = {node.output[0] for node in model.graph.node if node.op_type == "Sub" and mean_name in node.input}
    candidates = [i for node in model.graph.node if node.op_type == "Mul" and after_m & set(node.input)
                  for i in node.input if i not in after_m]
    # Some torch exports retain the Exp op with the negated log-scale
    # initializer instead of folding it into a positive multiplier.
    exps = {node.output[0]: node.input[0] for node in model.graph.node if node.op_type == "Exp"}
    scales = [i for i in candidates if i in tensors or exps.get(i) in tensors]
    if len(scales) != 1:
        sys.exit(f"dp.flows.0: expected one constant after the mean, found {scales}")
    scale = scales[0]
    logs = (-tensors[exps[scale]].astype(np.float32) if scale in exps
            else -np.log(tensors[scale].astype(np.float32)))
    tensors["dp.flows.0.logs"] = logs
    print(f"Recovered dp.flows.0.logs from {scale}: {logs.flatten()}")

    for name, arr in sorted(tensors.items()):
        # Skip ONNX graph constants (not model weights)
        if name.startswith("/") or name.startswith("onnx::") or name.isdigit():
            n_skipped += 1
            continue

        arr = arr.astype(np.float32) if arr.dtype != np.float32 else arr

        # NOTE: Do NOT transpose conv weights. ggml reverses numpy dimension order:
        # numpy (Cout, Cin, K) → ggml ne=(K, Cin, Cout), which is exactly what
        # ggml_conv_1d expects (ne[0]=K kernel width, ne[1]=Cin, ne[2]=Cout).
        # 2D weights (linear layers) are also stored without transpose.

        # Choose storage: 1D tensors (norms, biases) → F32, else → F16
        if arr.ndim <= 1:
            writer.add_tensor(name, arr)  # F32
        else:
            # Convert to F16 numpy before writing (GGUF writer sizes from numpy array)
            arr_f16 = arr.astype(np.float16)
            writer.add_tensor(name, arr_f16)
        n_written += 1

    print(f"Written {n_written} tensors, skipped {n_skipped} graph constants")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    out_path = Path(args.output)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Output: {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
