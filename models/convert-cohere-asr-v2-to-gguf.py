"""
Export Cohere Transcribe 2 / Transcribe 2 Nano (HF `cohere_asr_v2`) to GGUF.

Reads model.safetensors directly (no torch / transformers needed), plus
config.json, processor_config.json and tokenizer.json from the same directory.

Usage:
    python models/convert-cohere-asr-v2-to-gguf.py --model-dir ./coscribe-0.5B --output cohere-transcribe-2-nano-f16.gguf

The checkpoint is BF16. Weight matrices are written as F16 by default; any
tensor whose values would overflow F16 (|x| > 65504) is kept in F32 instead
and reported. `--outtype bf16` keeps the matrices bit-exact, `--outtype f32`
widens everything. Norms, biases, BatchNorm statistics, the mel filterbank and
the window are always F32.

Every tensor in the checkpoint must be either written or listed in SKIPPED;
the converter fails on anything it doesn't recognise, so a new checkpoint
revision with extra weights can't be silently half-converted.

Output tensor naming (arch `cohere-transcribe-v2`, see src/cohere_v2-arch.h):
    fe.*                 feature extraction (mel filterbank, window)
    enc.pre.*            Conv2D 8x subsampling (same layout as v1)
    enc.blk.N.*          FastConformer layer N: RMSNorm, RoPE + QK-norm attention,
                         SwiGLU feed-forwards, conv module with BatchNorm
    enc.out_norm.*       encoder final RMSNorm
    enc.bridge.*         encoder -> decoder projection (no bias)
    dec.emb.*            token embedding (tied with the output head)
    dec.blk.N.*          decoder layer N: GQA self-attention, cross-attention
                         (both with QK-norm), SwiGLU FFN, all RMSNorm
    dec.out_norm.*       decoder final RMSNorm
    ctc.*                auxiliary CTC head on encoder layer `ctc_layer`
    wb.*                 word boundary head (10 ms word timestamps)

Pointwise (kernel 1) convolutions are stored as 2-D matrices [out, in] so the
runtime can use them as plain mul_mat.
"""

import argparse
import json
import os
import re
import struct
import sys
import unicodedata

import numpy as np

ARCH = "cohere-transcribe-v2"
KP = "cohere_transcribe_v2"  # metadata key prefix
F16_MAX = 65504.0

# Checkpoint tensors that are intentionally not written.
SKIPPED = [
    re.compile(r"encoder\.layers\.\d+\.conv\.batch_norm\.num_batches_tracked"),  # training-only counter
]

# ---------------------------------------------------------------------------
# safetensors lazy reader (no torch/transformers needed)
# ---------------------------------------------------------------------------


def open_safetensors(path):
    import mmap

    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    metadata = header.pop("__metadata__", None) or {}
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return header, metadata, mm, 8 + n, f


def load_raw(header, mm, data_offset, key):
    """Return the tensor as float32 (BF16/F16/F32), keeping BF16 bits exact."""
    info = header[key]
    dt = info["dtype"]
    np_dtype = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[dt]
    start, end = info["data_offsets"]
    arr = np.frombuffer(mm[data_offset + start : data_offset + end], dtype=np_dtype).reshape(info["shape"])
    if dt == "BF16":
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def f32_to_bf16_bits(arr):
    """float32 -> bf16 bit pattern (uint16), round-to-nearest-even. Exact for values that came from bf16."""
    u = arr.astype(np.float32).view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


# ---------------------------------------------------------------------------
# Tokenizer (HF tokenizers BPE with byte fallback and a SentencePiece-style ▁)
# ---------------------------------------------------------------------------


def load_tokenizer(model_dir):
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        tok = json.load(f)
    model = tok["model"]
    if model["type"] != "BPE":
        sys.exit(f"ERROR: expected a BPE tokenizer, got {model['type']}")
    vocab = {i: p for p, i in model["vocab"].items()}
    special = set()
    for a in tok.get("added_tokens", []):
        vocab[a["id"]] = a["content"]
        if a.get("special"):
            special.add(a["id"])
    n = max(vocab) + 1
    missing = [i for i in range(n) if i not in vocab]
    if missing:
        sys.exit(f"ERROR: tokenizer has holes at ids {missing[:10]}")
    tokens = [vocab[i] for i in range(n)]
    # token types: 1 normal, 3 control, 6 byte (llama.cpp convention)
    types = []
    for i, t in enumerate(tokens):
        if i in special:
            types.append(3)
        elif re.fullmatch(r"<0x[0-9A-F]{2}>", t):
            types.append(6)
        else:
            types.append(1)
    merges = [" ".join(m) if isinstance(m, list) else m for m in model["merges"]]
    return tokens, types, merges



# ---------------------------------------------------------------------------
# Word timestamp (CTC) head vocabulary, as CohereAsrV2Processor builds it
# ---------------------------------------------------------------------------

BYTE_FALLBACK_PIECE = re.compile(r"<0x[0-9A-Fa-f]{2}>")


def normalize_ctc_text(text, keep_spaces=True):
    """NFKC, casefold, no control chars, no punctuation/symbols except a decimal point between digits."""
    text = unicodedata.normalize("NFKC", text)
    chars, last_space = [], False
    for i, ch in enumerate(text):
        if ch.isspace():
            if keep_spaces and chars and not last_space:
                chars.append(" ")
                last_space = True
            continue
        last_space = False
        cat = unicodedata.category(ch)[0]
        if cat == "C":
            continue
        if cat in ("P", "S"):
            between_digits = 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()
            if ch in (".", "\u066b") and (between_digits or not keep_spaces):
                chars.append(".")
            continue
        chars.append(ch.casefold())
    out = "".join(chars).strip()
    return out if keep_spaces else out.replace(" ", "")


def normalize_ctc_piece(piece):
    if BYTE_FALLBACK_PIECE.fullmatch(piece):
        return piece
    prefix = "\u2581" if piece.startswith("\u2581") else ""
    body = normalize_ctc_text(piece[len(prefix) :], keep_spaces=False)
    return prefix + body if body else ""


def ctc_vocab(tokens, types):
    """`<unk>`, then each normalized non-special piece once, in token order; the blank comes after it."""
    vocab = {"<unk>": 0}
    for t, ty in zip(tokens, types):
        if ty == 3:  # control / special
            continue
        q = normalize_ctc_piece(t)
        if q and q not in vocab:
            vocab[q] = len(vocab)
    return list(vocab)


def fold_tables(tokens):
    """Per-codepoint NFKC and casefold, for every codepoint the vocabulary can spell (the runtime has no Unicode
    normalization tables of its own). Only entries that change the character are stored."""
    cps = {chr(c) for c in range(0x20, 0x7F)}
    for t in tokens:
        if not BYTE_FALLBACK_PIECE.fullmatch(t):
            cps.update(t)
    nfkc_cp, nfkc_to, fold_cp, fold_to = [], [], [], []
    for ch in sorted(cps):
        n = unicodedata.normalize("NFKC", ch)
        if n != ch:
            nfkc_cp.append(ord(ch))
            nfkc_to.append(n)
        for c in n:
            f = c.casefold()
            if f != c and ord(c) not in fold_cp:
                fold_cp.append(ord(c))
                fold_to.append(f)
    return nfkc_cp, nfkc_to, fold_cp, fold_to

# ---------------------------------------------------------------------------
# Main export
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--outtype", choices=["f16", "bf16", "f32"], default="f16",
                    help="dtype for weight matrices (norms/biases are always F32)")
    ap.add_argument("--fuse", action="store_true",
                    help="write fused attn.qkv / ff*.gate_up tensors (one matmul each; the runtime reads both "
                         "layouts). Off by default: measured ~5%% slower on CPU (1 thread, Nano F16), GPU untested")
    ap.add_argument("--name", default=None, help="general.name (default: derived from the model size)")
    args = ap.parse_args()

    def read_json(name):
        with open(os.path.join(args.model_dir, name), encoding="utf-8") as f:
            return json.load(f)

    cfg = read_json("config.json")
    # The timestamp-head keys (word_timestamp_*, word_boundary_*) may sit in a nested alignment_head_config
    # (rc08 repos' PR #1); top-level keys win, so both layouts give the same GGUF.
    cfg = {**cfg.get("alignment_head_config", {}), **cfg}
    proc = read_json("processor_config.json")
    if cfg.get("model_type") != "cohere_asr_v2":
        sys.exit(f"ERROR: model_type is {cfg.get('model_type')!r}, expected 'cohere_asr_v2'")
    ecfg, dcfg, fe = cfg["encoder_config"], cfg["decoder_config"], proc["feature_extractor"]

    header, st_meta, mm, data_offset, sf_file = open_safetensors(os.path.join(args.model_dir, "model.safetensors"))
    used = set()

    # --- hyperparameters ----------------------------------------------------
    enc_d, enc_heads = ecfg["hidden_size"], ecfg["num_attention_heads"]
    n_enc = ecfg["num_hidden_layers"]
    dec_d, n_dec = dcfg["hidden_size"], dcfg["num_hidden_layers"]
    dec_heads, dec_kv_heads, dec_hd = dcfg["num_attention_heads"], dcfg["num_key_value_heads"], dcfg["head_dim"]
    ctc_keys = sorted(k for k in header if k.startswith("aux_ctc.heads."))
    ctc_layers = sorted({int(k.split(".")[2]) for k in ctc_keys})
    if ctc_layers != [cfg["word_timestamp_layer"]]:
        sys.exit(f"ERROR: CTC heads on layers {ctc_layers}, config says word_timestamp_layer={cfg['word_timestamp_layer']}")
    n_wb_blocks = len({k.split(".")[3] for k in header if k.startswith("aux_ctc.boundary_head.blocks.")})
    if n_wb_blocks != len(cfg["word_boundary_dilations"]):
        sys.exit(f"ERROR: {n_wb_blocks} boundary blocks vs dilations {cfg['word_boundary_dilations']}")
    for k, v in (("rope_type", "default"),):
        for c in (ecfg, dcfg):
            if c["rope_parameters"].get(k) != v:
                sys.exit(f"ERROR: unsupported rope_parameters {c['rope_parameters']}")
    if not cfg.get("tie_word_embeddings"):
        sys.exit("ERROR: expected tied word embeddings (no separate output head in the checkpoint)")
    langs = proc["prompt_slots"]["language"]["values"]
    modes = proc["prompt_slots"]["transcript_mode"]["values"]
    residual_scale = float(st_meta.get("residual_stream_scale", "1"))

    size_label = "Nano" if enc_d < 1024 else ""
    name = args.name or f"Cohere Transcribe 2{(' ' + size_label) if size_label else ''}"
    print(f"{name}: encoder {n_enc}x d={enc_d} h={enc_heads}, decoder {n_dec}x d={dec_d} "
          f"h={dec_heads}/kv={dec_kv_heads}, CTC on layer {ctc_layers[0]}, "
          f"boundary head on layer {cfg['word_boundary_layer']}, residual_stream_scale={residual_scale}")

    from gguf import GGUFWriter, GGMLQuantizationType

    # use_temp_file: tensors are spooled to disk as they are added, so the 2B model (4.3 GB of
    # F16 weights) converts in a few hundred MB of RAM.
    w = GGUFWriter(args.output, ARCH, use_temp_file=True)
    w.add_string("general.name", name)
    w.add_string("general.license", "apache-2.0")
    w.add_uint32(f"{KP}.vocab_size", cfg["vocab_size"])
    # encoder
    w.add_uint32(f"{KP}.encoder.n_layers", n_enc)
    w.add_uint32(f"{KP}.encoder.d_model", enc_d)
    w.add_uint32(f"{KP}.encoder.n_heads", enc_heads)
    w.add_uint32(f"{KP}.encoder.head_dim", enc_d // enc_heads)
    w.add_uint32(f"{KP}.encoder.ffn_dim", ecfg["intermediate_size"])
    w.add_uint32(f"{KP}.encoder.conv_kernel", ecfg["conv_kernel_size"])
    w.add_uint32(f"{KP}.encoder.subsampling_factor", ecfg["subsampling_factor"])
    w.add_uint32(f"{KP}.encoder.subsampling_channels", ecfg["subsampling_conv_channels"])
    w.add_float32(f"{KP}.encoder.rms_norm_eps", ecfg["rms_norm_eps"])
    w.add_float32(f"{KP}.encoder.rope_theta", ecfg["rope_parameters"]["rope_theta"])
    w.add_float32(f"{KP}.encoder.ff_residual_scale", ecfg["feed_forward_residual_scale"])
    w.add_bool(f"{KP}.encoder.qk_norm", bool(ecfg["qk_norm"]))
    # decoder
    w.add_uint32(f"{KP}.decoder.n_layers", n_dec)
    w.add_uint32(f"{KP}.decoder.d_model", dec_d)
    w.add_uint32(f"{KP}.decoder.n_heads", dec_heads)
    w.add_uint32(f"{KP}.decoder.n_kv_heads", dec_kv_heads)
    w.add_uint32(f"{KP}.decoder.head_dim", dec_hd)
    w.add_uint32(f"{KP}.decoder.ffn_dim", dcfg["intermediate_size"])
    w.add_uint32(f"{KP}.decoder.max_ctx", dcfg["max_position_embeddings"])
    w.add_float32(f"{KP}.decoder.rms_norm_eps", dcfg["rms_norm_eps"])
    w.add_float32(f"{KP}.decoder.rope_theta", dcfg["rope_parameters"]["rope_theta"])
    w.add_uint32(f"{KP}.decoder.start_token_id", cfg["decoder_start_token_id"])
    w.add_uint32(f"{KP}.decoder.max_length", read_json("generation_config.json").get("max_length", 512))
    # Recorded verbatim from the safetensors metadata; its meaning is defined
    # by the reference implementation and the runtime must apply it explicitly.
    w.add_float32(f"{KP}.residual_stream_scale", residual_scale)
    # timestamp heads
    w.add_uint32(f"{KP}.ctc.layer", cfg["word_timestamp_layer"])
    w.add_uint32(f"{KP}.ctc.vocab_size", cfg["word_timestamp_vocab_size"])
    w.add_uint32(f"{KP}.wb.layer", cfg["word_boundary_layer"])
    w.add_uint32(f"{KP}.wb.hidden", cfg["word_boundary_hidden_size"])
    w.add_uint32(f"{KP}.wb.kernel", cfg["word_boundary_kernel_size"])
    w.add_array(f"{KP}.wb.dilations", [int(d) for d in cfg["word_boundary_dilations"]])
    w.add_uint32(f"{KP}.wb.window_frames", proc["word_boundary_window_frames"])
    w.add_float32(f"{KP}.wb.penalty", proc["word_boundary_penalty"])
    w.add_uint32(f"{KP}.wb.min_duration_frames", proc["word_boundary_min_duration_frames"])
    # audio front end
    w.add_uint32(f"{KP}.audio.sample_rate", fe["sampling_rate"])
    w.add_uint32(f"{KP}.audio.n_mels", fe["feature_size"])
    w.add_uint32(f"{KP}.audio.n_fft", fe["n_fft"])
    w.add_uint32(f"{KP}.audio.hop_length", fe["hop_length"])
    w.add_uint32(f"{KP}.audio.win_length", fe["win_length"])
    w.add_float32(f"{KP}.audio.preemphasis", fe["preemphasis"])
    w.add_float32(f"{KP}.audio.dither", fe["dither"])
    w.add_uint32(f"{KP}.audio.max_clip_s", fe["max_audio_clip_s"])
    w.add_uint32(f"{KP}.audio.overlap_chunk_s", fe["overlap_chunk_second"])
    # prompt
    w.add_array(f"{KP}.supported_languages", langs)
    w.add_array(f"{KP}.transcript_modes", modes)
    w.add_string(f"{KP}.auto_language_token", "<|" + proc["prompt_slots"]["language"]["auto"] + "|>")
    w.add_array(f"{KP}.prompt_template", proc["prompt_template"])

    tokens, types, merges = load_tokenizer(args.model_dir)
    if len(tokens) != cfg["vocab_size"]:
        sys.exit(f"ERROR: tokenizer has {len(tokens)} tokens, config vocab_size={cfg['vocab_size']}")
    w.add_tokenizer_model("gpt2")  # BPE with merges; decode = replace ▁, byte fallback
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(dcfg["bos_token_id"])
    w.add_eos_token_id(dcfg["eos_token_id"])
    w.add_pad_token_id(dcfg["pad_token_id"])
    w.add_unk_token_id(tokens.index("<unk>"))

    cv = ctc_vocab(tokens, types)
    if len(cv) + 1 != cfg["word_timestamp_vocab_size"]:
        sys.exit(f"ERROR: CTC vocabulary has {len(cv)} pieces + blank, head has {cfg['word_timestamp_vocab_size']}")
    w.add_array(f"{KP}.ctc.vocab", cv)
    nfkc_cp, nfkc_to, fold_cp, fold_to = fold_tables(tokens)
    w.add_array(f"{KP}.text.nfkc_cp", nfkc_cp)
    w.add_array(f"{KP}.text.nfkc_to", nfkc_to)
    w.add_array(f"{KP}.text.casefold_cp", fold_cp)
    w.add_array(f"{KP}.text.casefold_to", fold_to)
    print(f"CTC vocabulary {len(cv)} + blank; {len(nfkc_cp)} NFKC and {len(fold_cp)} casefold codepoint entries")

    stats = {"f32_promoted": []}
    fuse = args.fuse

    def add(name, key, kind="mat", squeeze_k1=False):
        """kind: 'mat' -> --outtype (F16 falls back to F32 on overflow); 'f32' -> always F32.
        key may be a list: the tensors are concatenated along the output dim (rows), e.g. a fused QKV."""
        keys = key if isinstance(key, list) else [key]
        for k_ in keys:
            if k_ not in header:
                sys.exit(f"ERROR: missing tensor {k_}")
            used.add(k_)
        arr = np.concatenate([load_raw(header, mm, data_offset, k_) for k_ in keys], axis=0)
        if squeeze_k1:
            if arr.shape[-1] != 1:
                sys.exit(f"ERROR: {key} expected kernel 1, got {arr.shape}")
            arr = arr[..., 0]
        if not np.isfinite(arr).all():
            sys.exit(f"ERROR: non-finite values in {key}")
        if kind == "f32" or args.outtype == "f32":
            w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
            dt = "F32"
        elif args.outtype == "bf16":
            w.add_tensor(name, np.ascontiguousarray(f32_to_bf16_bits(arr)), raw_dtype=GGMLQuantizationType.BF16)
            dt = "BF16"
        else:
            amax = float(np.abs(arr).max()) if arr.size else 0.0
            if amax > F16_MAX:
                stats["f32_promoted"].append((name, amax))
                w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
                dt = "F32*"
            else:
                w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float16))
                dt = "F16"
        print(f"  {name:44s} {str(list(arr.shape)):22s} {dt}")

    # --- feature extraction --------------------------------------------------
    add("fe.mel_fb", "preprocessor.featurizer.fb", "f32")
    add("fe.window", "preprocessor.featurizer.window", "f32")

    # --- pre-encode (same layout as v1) ---------------------------------------
    for idx in (0, 2, 3, 5, 6):
        add(f"enc.pre.conv.{idx}.weight", f"encoder.pre_encode.conv.{idx}.weight", "f32")
        add(f"enc.pre.conv.{idx}.bias", f"encoder.pre_encode.conv.{idx}.bias", "f32")
    add("enc.pre.out.weight", "encoder.pre_encode.out.weight")
    add("enc.pre.out.bias", "encoder.pre_encode.out.bias", "f32")

    # --- encoder layers -------------------------------------------------------
    for i in range(n_enc):
        p, b = f"encoder.layers.{i}", f"enc.blk.{i}"
        for ff in ("1", "2"):
            add(f"{b}.ff{ff}.norm.weight", f"{p}.norm_feed_forward{ff}.weight", "f32")
            fp = f"{p}.feed_forward{ff}"
            if fuse:  # [gate; up]: ggml_swiglu = silu(first half) * second half
                add(f"{b}.ff{ff}.gate_up.weight", [f"{fp}.gate_proj.weight", f"{fp}.up_proj.weight"])
                add(f"{b}.ff{ff}.gate_up.bias", [f"{fp}.gate_proj.bias", f"{fp}.up_proj.bias"], "f32")
                projs = ("down",)
            else:
                projs = ("gate", "up", "down")
            for proj in projs:
                add(f"{b}.ff{ff}.{proj}.weight", f"{fp}.{proj}_proj.weight")
                add(f"{b}.ff{ff}.{proj}.bias", f"{fp}.{proj}_proj.bias", "f32")
        add(f"{b}.attn.norm.weight", f"{p}.norm_self_att.weight", "f32")
        if fuse:
            add(f"{b}.attn.qkv.weight", [f"{p}.self_attn.linear_{x}.weight" for x in ("q", "k", "v")])
        else:
            for x in ("q", "k", "v"):
                add(f"{b}.attn.{x}.weight", f"{p}.self_attn.linear_{x}.weight")
        add(f"{b}.attn.q_norm.weight", f"{p}.self_attn.q_norm.weight", "f32")
        add(f"{b}.attn.k_norm.weight", f"{p}.self_attn.k_norm.weight", "f32")
        add(f"{b}.attn.out.weight", f"{p}.self_attn.linear_out.weight")
        add(f"{b}.attn.out.bias", f"{p}.self_attn.linear_out.bias", "f32")
        add(f"{b}.conv.norm.weight", f"{p}.norm_conv.weight", "f32")
        add(f"{b}.conv.pw1.weight", f"{p}.conv.pointwise_conv1.weight", squeeze_k1=True)
        add(f"{b}.conv.pw1.bias", f"{p}.conv.pointwise_conv1.bias", "f32")
        add(f"{b}.conv.dw.weight", f"{p}.conv.depthwise_conv.weight", "f32")
        add(f"{b}.conv.dw.bias", f"{p}.conv.depthwise_conv.bias", "f32")
        add(f"{b}.conv.bn.weight", f"{p}.conv.batch_norm.weight", "f32")
        add(f"{b}.conv.bn.bias", f"{p}.conv.batch_norm.bias", "f32")
        add(f"{b}.conv.bn.mean", f"{p}.conv.batch_norm.running_mean", "f32")
        add(f"{b}.conv.bn.var", f"{p}.conv.batch_norm.running_var", "f32")
        add(f"{b}.conv.pw2.weight", f"{p}.conv.pointwise_conv2.weight", squeeze_k1=True)
        add(f"{b}.conv.pw2.bias", f"{p}.conv.pointwise_conv2.bias", "f32")
    add("enc.out_norm.weight", "encoder.final_norm.weight", "f32")

    # --- decoder ----------------------------------------------------------------
    dp = "transf_decoder._decoder"
    add("enc.bridge.weight", f"{dp}.encoder_bridge.weight")
    add("dec.emb.weight", f"{dp}.embedding.token_embedding.weight")
    for i in range(n_dec):
        p, b = f"{dp}.layers.{i}", f"dec.blk.{i}"
        add(f"{b}.attn_norm.weight", f"{p}.self_norm.weight", "f32")
        if fuse:
            add(f"{b}.attn_qkv.weight", [f"{p}.self_attention.{x}_proj.weight" for x in ("q", "k", "v")])
            add(f"{b}.attn_o.weight", f"{p}.self_attention.o_proj.weight")
        else:
            for x in ("q", "k", "v", "o"):
                add(f"{b}.attn_{x}.weight", f"{p}.self_attention.{x}_proj.weight")
        add(f"{b}.attn_q_norm.weight", f"{p}.self_attention.q_norm.weight", "f32")
        add(f"{b}.attn_k_norm.weight", f"{p}.self_attention.k_norm.weight", "f32")
        add(f"{b}.cross_norm.weight", f"{p}.cross_norm.weight", "f32")
        for x in ("q", "k", "v", "o"):
            add(f"{b}.cross_{x}.weight", f"{p}.cross_attention.{x}_proj.weight")
        add(f"{b}.cross_q_norm.weight", f"{p}.cross_attention.q_norm.weight", "f32")
        add(f"{b}.cross_k_norm.weight", f"{p}.cross_attention.k_norm.weight", "f32")
        add(f"{b}.ffn_norm.weight", f"{p}.ffn_norm.weight", "f32")
        if fuse:
            add(f"{b}.ffn_gate_up.weight", [f"{p}.ffn.gate_proj.weight", f"{p}.ffn.up_proj.weight"])
            add(f"{b}.ffn_down.weight", f"{p}.ffn.down_proj.weight")
        else:
            for proj in ("gate", "up", "down"):
                add(f"{b}.ffn_{proj}.weight", f"{p}.ffn.{proj}_proj.weight")
    add("dec.out_norm.weight", f"{dp}.final_norm.weight", "f32")

    # --- CTC head (word timestamps, 80 ms) ----------------------------------------
    L = ctc_layers[0]
    add("ctc.weight", f"aux_ctc.heads.{L}.net.1.weight", squeeze_k1=True)
    add("ctc.bias", f"aux_ctc.heads.{L}.net.1.bias", "f32")

    # --- word boundary head (10 ms refinement); small, kept F32 -------------------
    bh = "aux_ctc.boundary_head"
    add("wb.enc_proj.weight", f"{bh}.enc_proj.weight", "f32")
    add("wb.enc_proj.bias", f"{bh}.enc_proj.bias", "f32")
    add("wb.mel_proj.weight", f"{bh}.mel_proj.weight", "f32")
    add("wb.mel_proj.bias", f"{bh}.mel_proj.bias", "f32")
    add("wb.sub", f"{bh}.sub", "f32")
    for j in range(n_wb_blocks):
        for part in ("conv", "norm", "pw"):
            for s in ("weight", "bias"):
                add(f"wb.blk.{j}.{part}.{s}", f"{bh}.blocks.{j}.{part}.{s}", "f32", squeeze_k1=(part == "pw" and s == "weight"))
    add("wb.out.weight", f"{bh}.out.weight", "f32", squeeze_k1=True)
    add("wb.out.bias", f"{bh}.out.bias", "f32")

    # --- completeness check ------------------------------------------------------
    leftover = [k for k in header if k not in used and not any(r.fullmatch(k) for r in SKIPPED)]
    if leftover:
        sys.exit(f"ERROR: {len(leftover)} checkpoint tensors not converted, e.g. {leftover[:8]}")

    if stats["f32_promoted"]:
        print(f"\n{len(stats['f32_promoted'])} tensors exceed the F16 range and were kept in F32:")
        for n_, a in stats["f32_promoted"]:
            print(f"  {n_}  max|x|={a:.1f}")

    sf_file.close()
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"\nDone: {args.output} ({os.path.getsize(args.output) / 1e9:.2f} GB, {len(used)} tensors)")


if __name__ == "__main__":
    main()
