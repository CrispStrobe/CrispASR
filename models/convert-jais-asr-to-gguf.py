#!/usr/bin/env python3
"""Convert IFM/Jais-ASR to GGUF format for CrispASR (issue #614).

Architecture (config.json + modeling_jais_asr.py at the pinned revision):
  Audio encoder: stock Qwen3OmniMoeAudioEncoder (same tower as MOSS-Transcribe):
    128-mel → 3× Conv2d(stride 2, 480ch) → conv_out(7680→1280, no bias) →
    +sinusoidal pos → 32 pre-LN layers (1280d, 20 heads, FFN 5120, windowed
    attention) → ln_post → proj1+gelu → proj2(1280→2048).
  Projector (JaisASRProjector): LayerNorm(2048) → Linear(2048→2560) → GELU →
    Linear(2560→2560), all with bias.
  LM: K2-Horizon dense (36L, 2560d, 32Q/8KV heads, head_dim 128, SwiGLU 10240,
    RoPE θ=1e7 over the full head_dim, no QK-norm, no attention gate, vocab
    250624, UNTIED lm_head). RMSNorms are grouped: `layernorm_num_groups`
    (2) independent RMS statistics over equal slices of the hidden vector.

The ASR prompt (chat_template.jinja, default mode, add_generation_prompt):
  <|ifm|begin_of_text|><|ifm|im_start|>user\\n<audio>[audio×N]</audio>
  <|ifm|im_end|><|ifm|im_start|>assistant\\n<ifm|think>\\n</ifm|think>
is tokenized here with the checkpoint's own tokenizer and stored as the
prefix / suffix id arrays around the audio placeholders, so the runtime needs
no BPE encoder. The 24 language tags and the bracket ids are stored for
`-l` prefill (`[EG]`, `[en]`, ...).

Streams tensors one at a time via safe_open (BF16→F16).

    python models/convert-jais-asr-to-gguf.py --input IFM/Jais-ASR \\
        --output jais-asr-f16.gguf
    crispasr-quantize jais-asr-f16.gguf jais-asr-q4_k.gguf q4_k
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter
from huggingface_hub import snapshot_download
from safetensors import safe_open

ARCH = "jais_asr"
PREFIX = "<|ifm|begin_of_text|><|ifm|im_start|>user\n<audio>"
SUFFIX = "</audio><|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>"
LANG_TAGS = ["msa", "en", "fr", "es", "it", "EG", "SA", "MA", "IQ", "JO", "SY", "QA", "DZ", "LB", "OM", "YE",
             "TN", "MR", "KW", "SD", "LY", "AE", "PS", "BH"]


def load_model_dir(model_id, revision):
    p = Path(model_id)
    if p.is_dir():
        return p
    return Path(snapshot_download(model_id, revision=revision,
                                  allow_patterns=["*.safetensors", "*.json", "*.py", "*.jinja"]))


def map_tensor_name(hf):
    if hf == "lm_head.weight":
        return "llm.lm_head.weight"
    if not hf.startswith("model."):
        raise ValueError(f"unexpected tensor {hf}")
    n = hf[len("model."):]
    if n.startswith("audio_tower."):
        n = n[len("audio_tower."):]
        for a, b in (("conv2d1.", "enc.conv1."), ("conv2d2.", "enc.conv2."), ("conv2d3.", "enc.conv3."),
                     ("conv_out.", "enc.conv_out."), ("ln_post.", "enc.ln_post."), ("proj1.", "enc.proj1."),
                     ("proj2.", "enc.proj2."), ("layers.", "enc.blk."),
                     (".self_attn_layer_norm.", ".attn_norm."), (".final_layer_norm.", ".ffn_norm."),
                     (".self_attn.q_proj.", ".attn.q."), (".self_attn.k_proj.", ".attn.k."),
                     (".self_attn.v_proj.", ".attn.v."), (".self_attn.out_proj.", ".attn.o."),
                     (".fc1.", ".ffn.fc1."), (".fc2.", ".ffn.fc2.")):
            n = n.replace(a, b)
        return n
    if n.startswith("embed_audio."):
        return n.replace("embed_audio.norm.", "adapter.norm.").replace(
            "embed_audio.linear_1.", "adapter.fc1.").replace("embed_audio.linear_2.", "adapter.fc2.")
    if n.startswith("language_model."):
        for a, b in (("language_model.embed_tokens.", "llm.embed."), ("language_model.norm.", "llm.final_norm."),
                     ("language_model.layers.", "llm.blk."), (".mlp.gate_proj.", ".ffn.gate."),
                     (".mlp.up_proj.", ".ffn.up."), (".mlp.down_proj.", ".ffn.down."),
                     (".self_attn.q_proj.", ".attn.q."), (".self_attn.k_proj.", ".attn.k."),
                     (".self_attn.v_proj.", ".attn.v."), (".self_attn.o_proj.", ".attn.o."),
                     (".input_layernorm.", ".attn_norm."), (".post_attention_layernorm.", ".ffn_norm.")):
            n = n.replace(a, b)
        return n
    raise ValueError(f"unmapped tensor {hf}")


def main():
    ap = argparse.ArgumentParser(description="Convert IFM/Jais-ASR to GGUF")
    ap.add_argument("--input", required=True, help="HF model id or local snapshot dir")
    ap.add_argument("--revision", default=None, help="HF revision (pin it)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--outtype", default="f16", choices=["f16", "f32"])
    args = ap.parse_args()

    d = load_model_dir(args.input, args.revision)
    cfg = json.loads((d / "config.json").read_text())
    ac, tc = cfg["audio_config"], cfg["text_config"]
    # Features this runtime implements; anything else must fail loudly.
    unsupported = {
        "query_key_norm": tc.get("query_key_norm"),
        "attention_gate_func": tc.get("attention_gate_func"),
        "sliding_window": tc.get("sliding_window"),
        "num_experts": tc.get("num_experts") or None,
        "attention_bias": tc.get("attention_bias") or None,
    }
    bad = {k: v for k, v in unsupported.items() if v}
    if bad or tc.get("rope_head_dim", tc["head_dim"]) != tc["head_dim"] or tc.get("hidden_act") != "silu" \
            or cfg.get("projector_hidden_act") != "gelu" or tc.get("tie_word_embeddings"):
        raise SystemExit(f"unsupported Jais-ASR config: {bad or tc}")
    rope_theta = (tc.get("rope_parameters") or {}).get("rope_theta", tc.get("rope_theta"))

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    prefix, suffix = ids(PREFIX), ids(SUFFIX)
    audio_id = cfg["audio_token_id"]
    if prefix[0] != cfg["bos_token_id"] or prefix[-1] != cfg["audio_start_token_id"] \
            or suffix[0] != cfg["audio_end_token_id"] or audio_id in prefix + suffix:
        raise SystemExit(f"prompt tokenization mismatch: {prefix} / {suffix}")
    br_open, br_close = ids("[")[0], ids("]")[0]
    tag_ids = []
    for t in LANG_TAGS:
        x = ids(f"[{t}]")
        if len(x) != 3 or x[0] != br_open or x[2] != br_close:
            raise SystemExit(f"language tag {t} is not one token: {x}")
        tag_ids.append(x[1])
    gen = json.loads((d / "generation_config.json").read_text())
    eos = gen["eos_token_id"] if isinstance(gen["eos_token_id"], list) else [gen["eos_token_id"]]

    w = GGUFWriter(args.output, ARCH, use_temp_file=True)
    w.add_name("Jais-ASR")
    k = lambda s: f"{ARCH}.{s}"  # noqa: E731
    w.add_uint32(k("enc.num_mel_bins"), ac["num_mel_bins"])
    w.add_uint32(k("enc.encoder_layers"), ac["encoder_layers"])
    w.add_uint32(k("enc.d_model"), ac["d_model"])
    w.add_uint32(k("enc.encoder_attention_heads"), ac["encoder_attention_heads"])
    w.add_uint32(k("enc.encoder_ffn_dim"), ac["encoder_ffn_dim"])
    w.add_uint32(k("enc.downsample_hidden_size"), ac["downsample_hidden_size"])
    w.add_uint32(k("enc.max_source_positions"), ac["max_source_positions"])
    w.add_uint32(k("enc.n_window"), ac["n_window"])
    w.add_uint32(k("enc.n_window_infer"), ac["n_window_infer"])
    w.add_uint32(k("enc.output_dim"), ac["output_dim"])
    w.add_float32(k("enc.layer_norm_eps"), 1e-5)
    w.add_float32(k("adapter.layer_norm_eps"), 1e-5)
    w.add_uint32(k("llm.hidden_size"), tc["hidden_size"])
    w.add_uint32(k("llm.num_layers"), tc["num_hidden_layers"])
    w.add_uint32(k("llm.num_heads"), tc["num_attention_heads"])
    w.add_uint32(k("llm.num_kv_heads"), tc["num_key_value_heads"])
    w.add_uint32(k("llm.head_dim"), tc["head_dim"])
    w.add_uint32(k("llm.intermediate_size"), tc["intermediate_size"])
    w.add_uint32(k("llm.vocab_size"), tc["vocab_size"])
    w.add_uint32(k("llm.norm_groups"), tc["layernorm_num_groups"])
    w.add_float32(k("llm.rope_theta"), float(rope_theta))
    w.add_float32(k("llm.rms_norm_eps"), tc["rms_norm_eps"])
    w.add_uint32(k("audio_token_id"), audio_id)
    w.add_array(k("eos_token_ids"), [int(x) for x in eos])
    w.add_float32(k("repetition_penalty"), float(gen.get("repetition_penalty", 1.0)))
    w.add_uint32(k("max_new_tokens"), int(gen.get("max_new_tokens", 256)))
    w.add_array(k("prompt_prefix_ids"), prefix)
    w.add_array(k("prompt_suffix_ids"), suffix)
    w.add_uint32(k("bracket_open_id"), br_open)
    w.add_uint32(k("bracket_close_id"), br_close)
    w.add_array(k("lang_tags"), LANG_TAGS)
    w.add_array(k("lang_tag_ids"), tag_ids)

    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor(feature_size=ac["num_mel_bins"], sampling_rate=16000, hop_length=160, n_fft=400)
    w.add_tensor("audio.mel_filters", np.ascontiguousarray(np.asarray(fe.mel_filters, dtype=np.float32)))
    w.add_tensor("audio.mel_window",
                 np.asarray([0.5 * (1 - np.cos(2 * np.pi * i / 400)) for i in range(400)], dtype=np.float32))

    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_size = tc["vocab_size"]
    tokens = [f"[PAD{i}]" for i in range(vocab_size)]
    for t, i in tj["model"]["vocab"].items():
        if i < vocab_size:
            tokens[i] = t
    for e in tj["added_tokens"]:
        if e["id"] < vocab_size:
            tokens[e["id"]] = e["content"]
    w.add_tokenizer_model("gpt2")
    w.add_token_list(tokens)
    merges = [" ".join(m) if isinstance(m, list) else m for m in tj["model"].get("merges", [])]
    if merges:
        w.add_token_merges(merges)

    files = sorted(d.glob("*.safetensors"))
    handles = [safe_open(str(f), framework="pt") for f in files]
    where = {n: i for i, h in enumerate(handles) for n in h.keys()}
    ftype, npt = (GGMLQuantizationType.F16, np.float16) if args.outtype == "f16" else \
        (GGMLQuantizationType.F32, np.float32)
    for hf in sorted(where):
        t = handles[where[hf]].get_tensor(hf)
        a = t.to(torch.float32).numpy()
        if a.ndim >= 2:
            w.add_tensor(map_tensor_name(hf), a.astype(npt), raw_dtype=ftype)
        else:
            w.add_tensor(map_tensor_name(hf), a.astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
        del t, a
    print(f"{len(where)} tensors; prompt prefix {prefix}, suffix {suffix}; eos {eos}")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main()
