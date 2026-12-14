#!/usr/bin/env python3
"""Convert SaruLab MT-Sidon (multi-speaker separation, #675) to GGUF.

Input: a release directory of huggingface.co/sarulab-speech/MT-Sidon
(model.safetensors + config.json). Written are the conditioner (w2v-BERT 2.0,
24 layers), the speaker kernels, the readout head, the latent statistics and the
24 kHz DAC decoder with weight normalisation removed.

The SSL-VAE encoder is not needed at run time except for one vector, the latent
of digital silence that fills the gaps of long recordings. It is computed here
exactly as sidon.mtsidon.infer.silence_latent does and stored as latent.silence,
which needs the Sidon repository (--sidon-src, its src directory).

The Nemotron-3-Diarization weights are NVIDIA's and stay a separate GGUF.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

RATES = [8, 5, 4, 3]
KERNEL_PARTS = [f"kernels.{k}.{i}.{w}" for k in ("target", "background") for i in (0, 3) for w in ("weight", "bias")]
READOUT_PARTS = [f"readout.{p}.{w}" for p in ("projection", "head.0", "head.2") for w in ("weight", "bias")]


def output_name(name: str) -> str | None:
    """GGUF name of a release tensor; None for what the runtime does not read."""
    if name.startswith(("conditioner.feature_projection.", "conditioner.encoder.layers.")):
        return "predictor." + name[len("conditioner."):]
    if name in KERNEL_PARTS or name in READOUT_PARTS:
        return name
    if name.startswith("vae.decoder."):
        return name[len("vae."):]
    if name == "conditioner.masked_spec_embed" or name in ("vae.mean", "vae.var", "vae.stats_ready"):
        return None
    if name.startswith(("vae.ssl_model.", "vae.bottleneck.")):
        return None
    raise ValueError(f"unexpected tensor {name}")


def is_matrix(name: str, ndim: int) -> bool:
    return ndim >= 2 and not name.endswith(".alpha")


def check_config(cfg: dict) -> dict:
    """The model section of config.json, refused when it is not the architecture the runtime implements."""
    if cfg.get("format") != "mtsidon" or cfg.get("version") != 1:
        raise ValueError(f"not an MT-Sidon v1 release: {cfg.get('format')!r} {cfg.get('version')!r}")
    vae = cfg["cfg"]["vae"]
    if [int(r) for r in vae.get("decoder_rates", RATES)] != RATES:
        raise ValueError(f"unsupported decoder rates {vae.get('decoder_rates')}")
    return cfg["cfg"]


def encoder_config(model_cfg: dict) -> dict:
    """The conditioner's Hugging Face config: its own section, else the VAE's w2v-BERT (same model family)."""
    for section in ("conditioner", "vae"):
        value = model_cfg.get(section)
        if isinstance(value, dict) and isinstance(value.get("hf_config"), dict):
            return value["hf_config"]
    if isinstance(model_cfg.get("hf_config"), dict):
        return model_cfg["hf_config"]
    raise ValueError("config.json holds no w2v-BERT config")


def silence_latent(sidon_src: Path, state, vae_cfg: dict) -> np.ndarray:
    import torch

    sys.path.insert(0, str(sidon_src))
    from sidon.dialoguesidon2.audio import extract_features
    from sidon.model.dialoguesidon2.vae import SSLVAE

    vae = SSLVAE(vae_cfg, initialize_pretrained=False, decoder=False).eval()
    own = {k[len("vae."):]: state.get_tensor(k) for k in state.keys()
           if k.startswith("vae.") and not k.startswith("vae.decoder.")}
    vae.load_state_dict(own, strict=True)
    seconds, rate = 10, 24000
    samples = seconds * rate
    with torch.inference_mode(), vae.posterior_draws("silence", seconds):
        inputs, _ = extract_features(torch.zeros(1, samples), torch.tensor([samples]), rate)
        z, frames = vae.encode(inputs)
    count = int(frames[0])
    return z[0, count // 10:count - count // 10].float().mean(0).numpy()


def kaldi_constants() -> tuple[np.ndarray, np.ndarray]:
    """Window [400] and mel filters [257, 80] of sidon.dialoguesidon2.audio.kaldi_fbank."""
    import torch
    import torch.nn.functional as F
    from torchaudio.compliance import kaldi

    window = kaldi._feature_window_function("povey", 400, 0.42, torch.device("cpu"), torch.float32)
    mel = F.pad(kaldi.get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)[0], (0, 1))
    return window.numpy(), mel.T.contiguous().float().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="MT-Sidon release directory")
    ap.add_argument("--sidon-src", type=Path, required=True, help="src directory of github.com/sarulab-speech/Sidon")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    args = ap.parse_args()

    import gguf
    import torch
    from safetensors import safe_open

    model_cfg = check_config(json.loads((args.model / "config.json").read_text()))
    hf = encoder_config(model_cfg)
    state = safe_open(str(args.model / "model.safetensors"), framework="pt", device="cpu")
    names = list(state.keys())
    layers = len({n.split(".")[3] for n in names if n.startswith("conditioner.encoder.layers.")})
    hidden = state.get_slice("conditioner.feature_projection.projection.weight").get_shape()[0]
    ffn = state.get_slice("conditioner.encoder.layers.0.ffn1.intermediate_dense.weight").get_shape()[0]
    kernel = state.get_slice("conditioner.encoder.layers.0.conv_module.depthwise_conv.weight").get_shape()[2]
    latent = state.get_slice("vae.mean").get_shape()[0]
    left, right = int(hf["left_max_position_embeddings"]), int(hf["right_max_position_embeddings"])
    heads = int(hf["num_attention_heads"])
    table = state.get_slice("conditioner.encoder.layers.0.self_attn.distance_embedding.weight").get_shape()
    if table != [left + right + 1, hidden // heads] or hidden != int(hf["hidden_size"]):
        raise ValueError(f"the w2v-BERT config does not fit the weights: {table}, hidden {hidden}")
    if not bool(state.get_tensor("vae.stats_ready")):
        raise ValueError("the release carries no latent statistics")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(args.output), "mtsidon")
    w.add_string("general.name", "MT-Sidon")
    w.add_string("general.license", "cc-by-nc-4.0")
    w.add_string("general.source.url", "https://huggingface.co/sarulab-speech/MT-Sidon")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if args.dtype == "f16" else gguf.LlamaFileType.ALL_F32)
    for key, value in {
        "predictor.layers": layers, "hidden_size": hidden, "intermediate_size": ffn, "attention_heads": heads,
        "conv_kernel": kernel, "relative_left": left, "relative_right": right, "input_sample_rate": 16000,
        "output_sample_rate": 24000, "feature_dim": 160, "mel_bins": 80, "latent_dim": latent,
        "decoder_blocks": len(RATES), "decoder_hop": int(np.prod(RATES)),
    }.items():
        w.add_uint32(f"mtsidon.{key}", value)
    for i, rate in enumerate(RATES):
        w.add_uint32(f"mtsidon.decoder_rate.{i}", rate)
    w.add_float32("mtsidon.layer_norm_eps", float(hf["layer_norm_eps"]))

    window, mel = kaldi_constants()
    w.add_tensor("frontend.window", np.ascontiguousarray(window, np.float32))
    w.add_tensor("frontend.mel_filters", np.ascontiguousarray(mel, np.float32))
    w.add_tensor("latent.mean", state.get_tensor("vae.mean").float().numpy())
    w.add_tensor("latent.std", torch.sqrt(state.get_tensor("vae.var").float() + 1e-5).numpy())
    silence = silence_latent(args.sidon_src, state, model_cfg["vae"])
    if silence.shape != (latent,) or not np.isfinite(silence).all():
        raise ValueError("invalid silence latent")
    w.add_tensor("latent.silence", np.ascontiguousarray(silence, np.float32))

    matrix = np.float16 if args.dtype == "f16" else np.float32
    count = 5
    for name in names:
        out = output_name(name)
        if out is None or name.endswith(".weight_g"):
            continue
        tensor = state.get_tensor(name).float()
        if name.endswith(".weight_v"):
            # torch.nn.utils.weight_norm, dim 0
            g = state.get_tensor(name[:-1] + "g").float()
            norm = torch.linalg.vector_norm(tensor, dim=tuple(range(1, tensor.ndim)), keepdim=True)
            tensor = tensor * (g / norm.clamp_min(1e-12))
            out = out[: -len("_v")]
        data = tensor.numpy().astype(matrix if is_matrix(out, tensor.ndim) else np.float32)
        w.add_tensor(out, np.ascontiguousarray(data))
        count += 1
    print(f"writing {count} tensors ({layers} layers) to {args.output}; silence latent crc "
          f"{zlib.crc32(silence.tobytes()):08x}", file=sys.stderr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"done: {args.output} ({args.output.stat().st_size / 2**20:.1f} MiB)", file=sys.stderr)


if __name__ == "__main__":
    main()
