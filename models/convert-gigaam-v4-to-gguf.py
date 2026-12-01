#!/usr/bin/env python3
"""
Convert ai-sage/GigaAM-v4 and ai-sage/GigaAM-Multilingual-v2 (HuggingFace,
trust_remote_code) → GGUF.

GigaAM-v4 is Russian + English ASR. One checkpoint carries ONE Zapformer
encoder and TWO heads, and there are two revisions in the HF repo:

  rnnt   two RNN-T heads, each with its own SentencePiece-1024 tokenizer
  ctc    two CTC heads, each with its own character vocabulary

  head `e2e`   punctuation + capitalisation + inverse text normalization
  head `raw`   lowercase, unpunctuated

The runtime (src/gigaam.cpp) decodes one head per GGUF, exactly like the four
GigaAM-v3 revisions, so this converter writes one head per file:

  python models/convert-gigaam-v4-to-gguf.py --model ai-sage/GigaAM-v4 \\
      --revision rnnt --head e2e --output gigaam-v4-e2e-rnnt-f16.gguf

The encoder is shared, so `--head raw` on the same snapshot produces a GGUF
whose encoder tensors are identical.

GigaAM-Multilingual-v2 (21 languages, RNN-T only, revision `rnnt`) is the
same Zapformer family, larger (stacks of 7/12/6 layers, 1024/1280/1024 wide,
a convolution module in every stack), with shifted Swish activations instead
of SiLU and a language input (see "language conditioning" below):

  python models/convert-gigaam-v4-to-gguf.py --model ai-sage/GigaAM-Multilingual-v2 \\
      --revision rnnt --head e2e --output gigaam-multilingual-v2-e2e-rnnt-f16.gguf

Architecture — read off `modeling_gigaam.py` + `config.json`, NOT inferred:

  preprocessor   identical to v3: torchaudio MelSpectrogram(n_mels=64,
                 n_fft=win=320, hop=160, center=False, power=2, htk,
                 norm=None) then log(clamp(x, 1e-9, 1e9)). Window and
                 filterbank are copied out of the checkpoint.

  frontend       ZapformerFrontend(causal): the log-mel is an image with time
                 as height and mel as width.
                   pad(mel ±1, time 2 left) → Conv2d(1→16, 3×3) → SiLU
                   Conv2d(16→32, 3×3, stride 2, pad time 1) → SiLU
                   Conv2d(32→64, 3×3, stride 2, pad time 1) → SiLU
                   ConvNeXt: pad(mel ±1, time 2 left) → depthwise 3×3
                             → 1×1 (64→192) → SiLU → 1×1 (192→64) + residual
                   flatten (channel-major: feature c·15 + f) → Linear(960→768)
                 4× time downsampling, 40 ms per frame, as in v3.

  encoder        three ZapformerStacks (widths 768/1024/768, 4/11/4 layers,
                 12/16/12 heads of 32). The middle stack runs at half the
                 frame rate: neighbouring frames are concatenated
                 (768·2 = 1536 features) before its input projection. A stack
                 projects its input with OrthogonalLinear (no bias, weight
                 scaled by in^-0.5 / 0.3), accumulates a weighted "bypass" of
                 every layer output and adds proj^T(bypass) back to its input.
                 RoPE uses the checkpoint's F16 cos/sin table (kept as is).
                 The transposed projection is stored as its own tensor
                 (`proj_t.weight`) so it can be quantized like any matrix.

                 layer: x = x0 + FF1(x0)                  (no norm, no ½)
                        q,k = qk(RMSNorm(x0)), v,g_in,g_out = vg(x)
                        attention: interleaved RoPE (base 10000) on q,k
                                   AFTER the projection, v·σ(g_in),
                                   out_proj(attn · σ(g_out))
                        conv (outer stacks only): u,gate = in(x);
                               dwconv(u, k=5) + mean(u)·w_mean, ·σ(gate),
                               out(SiLU(·))
                        FF2 (outer stacks only)
                        out = RMSNorm(x0 + 0.25·(x − x0))
                 final RmsNorm without weight: x·scale/sqrt(mean(x²)+eps²).

  activation     `encoder.activation`: "SiLU" (v4) or the constructor
                 default "swish" (Multilingual-v2, which has no such key):
                 SwishL(x) = silu(0.6395·x − 2.0870) − 0.0210·x + 0.2303 in the
                 ConvNeXt block, SwishR(x) = silu(0.6832·x − 0.3160)
                 − 0.0129·x + 0.1332 everywhere else. Written as
                 `gigaam.zap.activation = "swish"`; absent = SiLU.

  language       Multilingual-v2 only (`language_conditioning` in the
  conditioning   config). A hint ("auto", "ru", "ru-en", ...) becomes a
                 weight vector over 32 slots (slot 0 = auto, slot i+1 =
                 languages[i]), and embedding = vector · language_embedding
                 (32 × 128). It enters twice:
                   FiLM   after encoder layers 3, 7, 11, ... (global index,
                          every_n = 4): x · (1 + γ) + β with
                          [γ, β] = Linear(128 → 2·width)(embedding)
                   late   after the final RmsNorm:
                   fusion enc + Linear(2048 → d)(ReLU(Linear(d + 128 → 2048)(
                          [enc, embedding])))
                 Tensors `lang.embedding.weight`, `lang.film.<layer>.*`
                 (global layer index), `lang.fusion.{in,out}.*`, all F32;
                 codes in `gigaam.lang.codes`, the default hint in
                 `gigaam.lang.default`.

  head (rnnt)    as v3: Embedding(1025, 320) + 1-layer LSTM(320), joint
                 enc(768→320) + pred(320→320) → ReLU → Linear(320→1025),
                 blank = 1024.
  head (ctc)     Conv1d(768 → C, k=1), blank = C − 1.

  decoding       RNNTGreedyDecoding(max_symbols_per_step): 10 for v4, 3 for
                 Multilingual-v2 — written as `gigaam.max_symbols` when it is
                 not 10.

Tensor dtypes: the checkpoint stores the encoder in F16 and the heads in F32.
Encoder matrices are written as F16 (the checkpoint's own precision, so F16
loses nothing), or quantized with --quant. Everything small — the frontend,
norms, biases, depthwise kernels, scalars, the heads — stays F32, for the same
reason as v3's pre-encode (#81): the log-mel is not normalized, and rounding
the frontend cascades through every layer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:
    sys.exit("pip install gguf")
try:
    from safetensors.numpy import load_file
except ImportError:
    sys.exit("pip install safetensors")


# OrthogonalLinear(in, out, weight_rms=0.3): forward uses weight * in^-0.5 / 0.3.
ORTHOGONAL_WEIGHT_RMS = 0.3


def resolve_source(model: str, revision: str | None) -> Path:
    p = Path(model)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit(f"'{model}' is not a directory and huggingface_hub is not installed")
    return Path(snapshot_download(model, revision=revision))


def zap_tuple(value, count: int | None = None, key: str = "") -> list[int]:
    """modeling_gigaam._zap_tuple: "a,b,c", a scalar or a list; a single value
    is repeated `count` times. The config stores the per-stack settings as
    comma-separated strings; the GGUF gets canonical integer arrays."""
    if isinstance(value, str):
        out = [int(v) for v in value.split(",")]
    elif isinstance(value, (int, np.integer)):
        out = [int(value)]
    else:
        out = [int(v) for v in value]
    if count is not None and len(out) == 1:
        out *= count
    if count is not None and len(out) != count:
        sys.exit(f"encoder option {key!r} has {len(out)} values, expected {count}")
    return out


# ---------------------------------------------------------------------------
# Tensor name remapping
# ---------------------------------------------------------------------------

FRONTEND_MAP = {
    "conv1": "encoder.pre.conv1",
    "conv2": "encoder.pre.conv2",
    "conv3": "encoder.pre.conv3",
    "convnext.depthwise_conv": "encoder.pre.convnext.dw",
    "convnext.pointwise_conv1": "encoder.pre.convnext.pw1",
    "convnext.pointwise_conv2": "encoder.pre.convnext.pw2",
    "out": "encoder.pre.out",
}

LAYER_MAP = {
    "feed_forward1.in_proj": "ff1.in",
    "feed_forward1.out_proj": "ff1.out",
    "feed_forward2.in_proj": "ff2.in",
    "feed_forward2.out_proj": "ff2.out",
    "self_attn.in_norm": "attn.norm",
    "self_attn.qk_in_proj": "attn.qk",
    "self_attn.vg_in_proj": "attn.vg",
    "self_attn.out_proj": "attn.out",
    "conv_module.in_proj": "conv.in",
    "conv_module.depthwise_conv": "conv.dw",
    "conv_module.out_proj": "conv.out",
    "norm": "norm",
}


def remap_name(src: str, head: str) -> str | None:
    """HF state-dict key → GGUF tensor name (None = drop)."""
    n = src[len("model."):] if src.startswith("model.") else src

    # RoPE table: modeling_gigaam.py rotates with a cos/sin table that the
    # checkpoint stores in F16; it is kept so the runtime rotates with the same
    # rounded values. Every stack holds a copy of the encoder-level table.
    if n.startswith("encoder.encoder.rope_bank.tables.") and n.endswith((".cos", ".sin")):
        return "encoder.rope." + n.rsplit(".", 1)[1]
    if ".rope_bank." in n:
        return None

    # Language conditioning (Multilingual-v2). FiLM projections keep their
    # global layer index.
    if n == "language_embedding.weight":
        return "lang.embedding.weight"
    if n.startswith("encoder.language_film.projections."):
        layer, leaf = n[len("encoder.language_film.projections."):].split(".", 1)
        if leaf in ("weight", "bias"):
            return f"lang.film.{int(layer)}.{leaf}"
    fusion = {"language_fusion.kernel.0": "lang.fusion.in", "language_fusion.kernel.3": "lang.fusion.out"}
    mod, _, leaf = n.rpartition(".")
    if mod in fusion and leaf in ("weight", "bias"):
        return f"{fusion[mod]}.{leaf}"

    if n == "preprocessor.featurizer.0.spectrogram.window":
        return "preprocessor.window"
    if n == "preprocessor.featurizer.0.mel_scale.fb":
        return "preprocessor.fb"

    if n.startswith("encoder.encoder_embed."):
        sub = n[len("encoder.encoder_embed."):]
        mod, _, leaf = sub.rpartition(".")
        if mod in FRONTEND_MAP:
            return f"{FRONTEND_MAP[mod]}.{leaf}"

    if n == "encoder.encoder.out_norm.scale":
        return "encoder.out_norm.scale"
    if n == "encoder.encoder.out_norm.eps":
        return "encoder.out_norm.eps"

    if n.startswith("encoder.encoder.encoders."):
        stack, sub = n[len("encoder.encoder.encoders."):].split(".", 1)
        if sub in ("proj.weight", "input_scale", "residual_scales"):
            return f"encoder.stacks.{stack}.{sub}"
        if sub.startswith("layers."):
            layer, sub = sub[len("layers."):].split(".", 1)
            if sub == "conv_module.weighted_mean.weights":
                return f"encoder.stacks.{stack}.layers.{layer}.conv.mean.weight"
            mod, _, leaf = sub.rpartition(".")
            if mod in LAYER_MAP:
                return f"encoder.stacks.{stack}.layers.{layer}.{LAYER_MAP[mod]}.{leaf}"

    # Heads: keep the requested one, drop the other.
    if n.startswith("heads."):
        h, sub = n[len("heads."):].split(".", 1)
        if h != head:
            return None
        if sub == "decoder_layers.0.weight":
            return "head.ctc.weight"
        if sub == "decoder_layers.0.bias":
            return "head.ctc.bias"
        if sub == "decoder.embed.weight":
            return "decoder.embed.weight"
        lstm = {
            "decoder.lstm.weight_ih_l0": "decoder.lstm.0.w_ih",
            "decoder.lstm.weight_hh_l0": "decoder.lstm.0.w_hh",
            "decoder.lstm.bias_ih_l0": "decoder.lstm.0.b_ih",
            "decoder.lstm.bias_hh_l0": "decoder.lstm.0.b_hh",
        }
        if sub in lstm:
            return lstm[sub]
        joint = {
            "joint.enc.weight": "joint.enc.weight",
            "joint.enc.bias": "joint.enc.bias",
            "joint.pred.weight": "joint.pred.weight",
            "joint.pred.bias": "joint.pred.bias",
            "joint.joint_net.1.weight": "joint.out.weight",
            "joint.joint_net.1.bias": "joint.out.bias",
        }
        if sub in joint:
            return joint[sub]

    print(f"  [WARN unmapped] {src}", file=sys.stderr)
    return None


def is_encoder_matrix(name: str, shape: tuple[int, ...]) -> bool:
    """The matrices that are F16 in the checkpoint and worth quantizing:
    every 2-D weight inside the stacks. The frontend (encoder.pre.*), the
    depthwise kernels and everything 1-D stay F32."""
    if not name.startswith("encoder.stacks."):
        return False
    if not name.endswith(".weight") or len(shape) != 2:
        return False
    if ".conv.dw." in name:
        return False
    return True


# Q8_0 only: it is close to free for this encoder, while 4-bit quants were
# reported to cost punctuation and WER. crispasr-quantize can still go lower.
_QUANT_TYPE_MAP: dict[str, gguf.GGMLQuantizationType] = {
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
}


def language_conditioning(cond: dict | None, n_layers: int) -> dict | None:
    """GigaAMDualASR._initialize_language_conditioning: a language embedding
    exists only when FiLM or late fusion is enabled. Returns the codes, the
    default hint, the global layer indices that get FiLM and whether late
    fusion is on — or None for a model without a language input (v4).
    Settings the runtime does not implement are errors."""
    if not cond:
        return None
    film, fusion = cond.get("film", {}) or {}, cond.get("late_fusion", {}) or {}
    if not film.get("enabled", False) and not fusion.get("enabled", False):
        return None
    codes = [str(c) for c in cond["languages"]]
    if len(set(codes)) != len(codes) or any(c != c.strip().lower() or "-" in c or c == "auto" or not c
                                             for c in codes):
        sys.exit(f"unexpected language codes {codes}")
    if int(cond["num_slots"]) < len(codes) + 1:
        sys.exit(f"num_slots={cond['num_slots']} cannot hold auto + {len(codes)} languages")
    # LanguageEmbedding._vector raises on a code it does not know; the config's
    # `unknown_policy` is not read by modeling_gigaam.py. Anything but the
    # behaviour it implements is rejected here rather than guessed.
    if cond.get("unknown_policy", "raise") != "raise":
        sys.exit(f"unknown_policy={cond['unknown_policy']!r} is not implemented (only 'raise')")
    default = cond.get("default_tag") or "auto"
    if default != "auto" and default not in codes:
        sys.exit(f"default_tag {default!r} is not one of the languages")
    film_layers: list[int] = []
    if film.get("enabled", False):
        placement = film.get("placement", "every_n")
        if placement == "all":
            film_layers = list(range(n_layers))
        elif placement == "custom":
            film_layers = sorted(int(i) for i in film["layers"])
        else:
            every = int(film.get("every_n", 4))
            film_layers = list(range(every - 1, n_layers, every))
    if fusion.get("enabled", False):
        if str(fusion.get("fusion", "mlp")) != "mlp" or str(fusion.get("activation", "relu")).lower() != "relu":
            sys.exit(f"late fusion {fusion} is not implemented (only the ReLU MLP)")
    return {"codes": codes, "default": default, "num_slots": int(cond["num_slots"]), "film": film_layers,
            "fusion": bool(fusion.get("enabled", False))}


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------


def convert(src_dir: Path, out_path: Path, head: str, outtype: str, quant: str | None) -> None:
    quant_type = _QUANT_TYPE_MAP.get(quant.lower()) if quant else None
    if quant and quant_type is None:
        sys.exit(f"Unknown --quant type '{quant}'. Choices: {list(_QUANT_TYPE_MAP)}")

    cfg_path = src_dir / "config.json"
    if not cfg_path.exists():
        sys.exit(f"no config.json in {src_dir}")
    cfg = json.loads(cfg_path.read_text())["cfg"]
    enc = cfg.get("encoder", {})
    if not enc.get("_target_", "").endswith("ZapformerEncoder") or "heads" not in cfg:
        sys.exit(f"{src_dir} is not a GigaAM-v4 / Multilingual-v2 (Zapformer, dual-head) snapshot; "
                 f"use convert-gigaam-to-gguf.py for GigaAM-v3")
    if head not in cfg["heads"]:
        sys.exit(f"no head {head!r} in this snapshot (has {sorted(cfg['heads'])})")
    head_cfg = cfg["heads"][head]
    decoding = cfg["decodings"][head]
    head_kind = head_cfg["_target_"].rsplit(".", 1)[-1]
    if head_kind == "RNNTHead":
        model_class = "rnnt"
    elif head_kind == "CTCHead":
        model_class = "ctc"
    else:
        sys.exit(f"unsupported head {head_kind}")

    prep = cfg["preprocessor"]
    if bool(prep.get("center", True)):
        sys.exit("this build assumes preprocessor center=False")
    if not enc.get("causal_frontend", False):
        sys.exit("this build implements the causal frontend only (causal_frontend=true)")
    # _zap_activation: "silu" (any case) is nn.SiLU, anything else the shifted
    # Swish pair. The constructor default is "swish", which Multilingual-v2
    # relies on (its config has no `activation`); v4 says "SiLU".
    activation = str(enc.get("activation", "swish")).lower()
    if activation not in ("silu", "swish"):
        sys.exit(f"unknown encoder activation {enc.get('activation')!r} (this build knows SiLU and swish)")
    if enc.get("embed_dim") is not None:
        sys.exit("embed_dim is not supported (the frontend width must equal the first stack's)")
    # The other ZapformerEncoder constructor default (causal_frontend=False) is
    # NOT these checkpoints' value either: anything this build does not
    # implement is rejected rather than defaulted.

    # ---- encoder geometry: canonical per-stack integer arrays ----
    ds = zap_tuple(enc["downsampling_factor"], key="downsampling_factor")
    n_stacks = len(ds)
    dims = zap_tuple(enc["encoder_dim"], n_stacks, "encoder_dim")
    layers = zap_tuple(enc["num_encoder_layers"], n_stacks, "num_encoder_layers")
    heads = zap_tuple(enc["num_heads"], n_stacks, "num_heads")
    vdims = zap_tuple(enc["value_head_dim"], n_stacks, "value_head_dim")
    if enc.get("query_head_dim") is not None:
        qdims = zap_tuple(enc["query_head_dim"], n_stacks, "query_head_dim")
    else:
        qdims = [d // h for d, h in zip(dims, heads)]
    ff_mult = zap_tuple(enc["feedforward_multiple"], n_stacks, "feedforward_multiple")
    kernels = zap_tuple(enc["conv_params"], n_stacks, "conv_params")
    frontend_ch = zap_tuple(enc["frontend_channels"], 3, "frontend_channels")
    embed = dims[0]
    max_ds = max(ds)
    proj_scale = [float((d * embed) ** -0.5 / ORTHOGONAL_WEIGHT_RMS) for d in ds]

    # ---- language conditioning (Multilingual-v2) ----
    lang = language_conditioning(cfg.get("language_conditioning"), sum(layers))

    # ---- vocabulary ----
    if decoding.get("model_path"):
        try:
            import sentencepiece as spm
        except ImportError:
            sys.exit("pip install sentencepiece (needed for the rnnt revision)")
        sp = spm.SentencePieceProcessor()
        sp.load(str(src_dir / Path(decoding["model_path"]).name))
        vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
        tokenizer_type = "spm"
    else:
        vocab = list(decoding["vocabulary"])
        tokenizer_type = "charwise"

    if model_class == "ctc":
        num_classes = int(head_cfg["num_classes"])
        pred_hidden = joint_hidden = 0
    else:
        num_classes = int(head_cfg["decoder"]["num_classes"])
        pred_hidden = int(head_cfg["decoder"]["pred_hidden"])
        joint_hidden = int(head_cfg["joint"]["joint_hidden"])
        if int(head_cfg["decoder"]["pred_rnn_layers"]) != 1:
            sys.exit("only pred_rnn_layers=1 is implemented")
    blank_id = num_classes - 1
    if blank_id != len(vocab):
        sys.exit(f"blank_id={blank_id} != len(vocab)={len(vocab)}")

    sr = int(prep["sample_rate"])
    hop = int(prep["hop_length"])
    subsampling_factor = 4  # conv2 and conv3 each stride 2 in time
    frame_dur_cs = int(round(hop * subsampling_factor * 100 / sr))
    max_symbols = int(decoding.get("max_symbols_per_step", 10))
    model_name = f"{'multilingual_v2' if lang else 'v4'}_{head}_{model_class}"

    print(f"  {model_name}: stacks={n_stacks} ds={ds} dims={dims} layers={layers} heads={heads} "
          f"qdim={qdims} vdim={vdims} ff={ff_mult} conv={kernels} frontend={frontend_ch}")
    print(f"  head={head} ({model_class}) classes={num_classes} vocab={len(vocab)} ({tokenizer_type}) "
          f"activation={activation} max_symbols={max_symbols}")
    if lang:
        print(f"  languages={','.join(lang['codes'])} default={lang['default']} film={lang['film']} "
              f"late_fusion={lang['fusion']}")

    weights_path = src_dir / "model.safetensors"
    if not weights_path.exists():
        sys.exit(f"no model.safetensors in {src_dir}")
    print(f"Loading: {weights_path}")
    sd = load_file(str(weights_path))

    # ---- write GGUF ----
    print(f"Writing: {out_path}")
    writer = gguf.GGUFWriter(str(out_path), arch="gigaam")

    writer.add_string("gigaam.model_name", model_name)
    writer.add_string("gigaam.encoder_type", "zapformer")
    writer.add_uint32("gigaam.sample_rate", sr)
    writer.add_uint32("gigaam.n_mels", int(prep["features"]))
    writer.add_uint32("gigaam.n_fft", int(prep["n_fft"]))
    writer.add_uint32("gigaam.win_length", int(prep["win_length"]))
    writer.add_uint32("gigaam.hop_length", hop)
    writer.add_bool("gigaam.mel_center", False)
    writer.add_uint32("gigaam.d_model", embed)
    writer.add_uint32("gigaam.subsampling_factor", subsampling_factor)
    writer.add_float32("gigaam.rope_base", 10000.0)  # RoPETable(dim, max_seq_len) default base
    writer.add_float32("gigaam.zap.norm_eps", 1e-6)  # RMSNormTorch default eps
    writer.add_array("gigaam.zap.frontend_channels", frontend_ch)
    writer.add_array("gigaam.zap.downsampling", ds)
    writer.add_array("gigaam.zap.dim", dims)
    writer.add_array("gigaam.zap.n_layers", layers)
    writer.add_array("gigaam.zap.n_heads", heads)
    writer.add_array("gigaam.zap.query_head_dim", qdims)
    writer.add_array("gigaam.zap.value_head_dim", vdims)
    writer.add_array("gigaam.zap.ff_multiple", ff_mult)
    writer.add_array("gigaam.zap.conv_kernel", kernels)
    writer.add_array("gigaam.zap.proj_scale", proj_scale)
    # Written only when they differ from v4, so a v4 GGUF stays as it was.
    if activation != "silu":
        writer.add_string("gigaam.zap.activation", activation)
    if max_symbols != 10:
        writer.add_uint32("gigaam.max_symbols", max_symbols)
    if lang:
        writer.add_array("gigaam.lang.codes", lang["codes"])
        writer.add_string("gigaam.lang.default", lang["default"])
    writer.add_string("gigaam.head_type", model_class)
    writer.add_string("gigaam.head_name", head)
    writer.add_uint32("gigaam.num_classes", num_classes)
    writer.add_uint32("gigaam.blank_id", blank_id)
    writer.add_uint32("gigaam.vocab_size", len(vocab))
    writer.add_string("gigaam.tokenizer_type", tokenizer_type)
    writer.add_uint32("gigaam.frame_dur_cs", frame_dur_cs)
    if model_class == "rnnt":
        writer.add_uint32("gigaam.pred_hidden", pred_hidden)
        writer.add_uint32("gigaam.pred_layers", 1)
        writer.add_uint32("gigaam.joint_hidden", joint_hidden)
    writer.add_array("tokenizer.ggml.tokens", vocab)

    n_written = n_f16 = n_f32 = n_quant = n_unmapped = 0
    names: set[str] = set()

    def add(name: str, t: np.ndarray) -> None:
        nonlocal n_written, n_f16, n_f32, n_quant
        raw_dtype = None
        if name.startswith("encoder.rope."):
            t = t.astype(np.float16)  # the checkpoint's own F16 values, exactly
            n_f16 += 1
        elif is_encoder_matrix(name, t.shape) and outtype == "f16":
            if quant_type is not None:
                try:
                    t = gguf.quantize(t.astype(np.float32), quant_type)
                    raw_dtype = quant_type
                    n_quant += 1
                except Exception:
                    t = t.astype(np.float16)
                    n_f16 += 1
            else:
                t = t.astype(np.float16)
                n_f16 += 1
        else:
            t = np.ascontiguousarray(t.astype(np.float32))
            n_f32 += 1
        writer.add_tensor(name, t, raw_dtype=raw_dtype)
        names.add(name)
        n_written += 1

    for src in sorted(sd.keys()):
        name = remap_name(src, head)
        if name is None:
            other_head = src.startswith("model.heads.") and not src.startswith(f"model.heads.{head}.")
            stack_rope = ".encoders." in src and ".rope_bank." in src
            if stack_rope:
                enc_copy = src.replace(src[src.index("encoders."):src.index("rope_bank.")], "")
                if not np.array_equal(sd[src], sd[enc_copy]):
                    sys.exit(f"{src} differs from the encoder's RoPE table")
            elif not other_head:
                n_unmapped += 1
            continue
        t = sd[src].astype(np.float32)  # F16 → F32 is exact
        if t.ndim == 0:
            t = t.reshape(1)
        if name.startswith("encoder.rope."):
            # (1, 1, max_seq_len, qdim/2) -> (max_seq_len, qdim/2)
            if len({s for s in sd if s.startswith("model.encoder.encoder.rope_bank.tables.")}) != 2:
                sys.exit("expected exactly one RoPE table (one query head size)")
            t = t.reshape(t.shape[-2], t.shape[-1])
            if t.shape[1] * 2 != qdims[0] or len(set(qdims)) != 1:
                sys.exit(f"RoPE table width {t.shape[1]} does not match query_head_dim {qdims}")
        elif name == "preprocessor.fb":
            # torchaudio MelScale.fb is (n_freqs, n_mels); core_mel wants fb[m * n_freqs + k].
            t = np.ascontiguousarray(t.T)
        elif name.startswith("encoder.pre.convnext.pw") and name.endswith(".weight"):
            t = t.reshape(t.shape[0], t.shape[1])  # 1×1 conv → matrix
        elif ".conv.dw.weight" in name:
            t = t.reshape(t.shape[0], t.shape[2])  # (d, 1, K) → (d, K)
        elif name == "head.ctc.weight":
            t = t.reshape(t.shape[0], t.shape[1])  # k=1 Conv1d → matrix, as v3
        add(name, t)
        if name.endswith(".proj.weight"):
            # proj(bypass, transpose=True): the same matrix, transposed. Stored
            # separately (rather than transposed in the graph) so the quantizer
            # treats it as an ordinary matrix.
            add(name.replace(".proj.weight", ".proj_t.weight"), np.ascontiguousarray(t.T))

    # ---- completeness check against the geometry ----
    expect = ["preprocessor.fb", "preprocessor.window", "encoder.pre.out.weight", "encoder.out_norm.scale",
              "encoder.out_norm.eps", "encoder.rope.cos", "encoder.rope.sin"]
    for s in range(n_stacks):
        expect += [f"encoder.stacks.{s}.proj.weight", f"encoder.stacks.{s}.proj_t.weight",
                   f"encoder.stacks.{s}.input_scale", f"encoder.stacks.{s}.residual_scales"]
        for i in range(layers[s]):
            p = f"encoder.stacks.{s}.layers.{i}."
            expect += [p + "attn.qk.weight", p + "attn.vg.weight", p + "attn.out.weight", p + "ff1.in.weight"]
            if kernels[s] > 0:
                expect += [p + "conv.in.weight", p + "conv.dw.weight", p + "conv.mean.weight", p + "ff2.in.weight"]
    expect += ["joint.out.weight", "decoder.lstm.0.w_ih"] if model_class == "rnnt" else ["head.ctc.weight"]
    if lang:
        expect.append("lang.embedding.weight")
        expect += [f"lang.film.{i}.{leaf}" for i in lang["film"] for leaf in ("weight", "bias")]
        if lang["fusion"]:
            expect += [f"lang.fusion.{m}.{leaf}" for m in ("in", "out") for leaf in ("weight", "bias")]
    missing = [e for e in expect if e not in names]
    if missing:
        sys.exit(f"missing tensors: {missing[:8]}")
    extra_film = sorted(int(n.split(".")[2]) for n in names if n.startswith("lang.film.") and n.endswith(".weight"))
    if extra_film != (lang["film"] if lang else []):
        sys.exit(f"FiLM projections at layers {extra_film}, config says {lang['film'] if lang else []}")
    if lang:
        emb = sd["model.language_embedding.weight"]
        if emb.shape[0] != lang["num_slots"] or emb.shape[0] < len(lang["codes"]) + 1:
            sys.exit(f"language_embedding has {emb.shape[0]} slots for {len(lang['codes'])} languages")
        for i in lang["film"]:
            w = sd[f"model.encoder.language_film.projections.{i}.weight"]
            width = [d for d, n in zip(dims, layers) for _ in range(n)][i]
            if w.shape != (2 * width, emb.shape[1]):
                sys.exit(f"FiLM projection {i} is {w.shape}, expected {(2 * width, emb.shape[1])}")
        if lang["fusion"] and sd["model.language_fusion.kernel.0.weight"].shape[1] != embed + emb.shape[1]:
            sys.exit("late-fusion input width is not d_model + embedding_dim")

    label = f", {quant_type.name}: {n_quant}" if quant_type else ""
    print(f"  total tensors: {n_written}  (F16: {n_f16}, F32: {n_f32}{label})")
    if n_unmapped:
        sys.exit(f"{n_unmapped} tensor(s) were unmapped — see the [WARN unmapped] lines")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Done: {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert ai-sage/GigaAM-v4 or ai-sage/GigaAM-Multilingual-v2 → GGUF (one head per file)")
    p.add_argument("--model", required=True,
                   help="local snapshot dir, or the HF repo id 'ai-sage/GigaAM-v4' / 'ai-sage/GigaAM-Multilingual-v2'")
    p.add_argument("--revision", default=None, help="HF revision when --model is a repo id: rnnt | ctc")
    p.add_argument("--head", default="e2e", choices=["e2e", "raw"],
                   help="e2e: punctuated + cased (default); raw: lowercase, unpunctuated")
    p.add_argument("--output", required=True, type=Path, help="output GGUF path")
    p.add_argument("--outtype", default="f16", choices=["f16", "f32"],
                   help="precision of the encoder matrices (default f16, the checkpoint's own)")
    p.add_argument("--quant", default=None, choices=["q8_0"], help="q8_0 for the encoder matrices (default: F16)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.quant and args.outtype != "f16":
        sys.exit("--quant applies to the default --outtype f16 only")
    convert(resolve_source(args.model, args.revision), args.output, args.head, args.outtype, args.quant)
