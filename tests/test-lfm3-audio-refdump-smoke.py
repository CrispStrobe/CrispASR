#!/usr/bin/env python3
"""Weight-free end-to-end smoke test of the LFM3-Audio reference dumper (#743).

Builds a tiny random-init `Lfm3AudioForConditionalGeneration` from a shrunken
copy of the upstream config.json with the upstream remote code (pinned
revision), saves it as a local snapshot next to the real tokenizer, chat
template and feature-extractor config, then runs the real
`tools/dump_reference.py --backend lfm3-audio` CLI on a short clip and checks
the GGUF archive it writes:

  * every stage of the src/lfm3_audio.h contract is present, F32 (ids: I32),
    with the contracted shape for this model's sizes;
  * capture is prefill-only: the backbone ran more than once (decode steps),
    yet every llm_* stage has T_prompt rows, not 1;
  * prompt ids carry ceil(T_mel/8) <|audio|> placeholders and the generated
    ids exclude the stop token.

Needs network for the remote code / tokenizer (no model weights are
downloaded) and transformers>=5.20.2 — run it from a throwaway venv:

  python -m venv --system-site-packages ~/venvs/lfm3-ref
  ~/venvs/lfm3-ref/bin/pip install "transformers>=5.20.2"
  ~/venvs/lfm3-ref/bin/python tests/test-lfm3-audio-refdump-smoke.py --work <scratch dir>
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from reference_backends.lfm3_audio import DEFAULT_REVISION, MODEL_ID, contracted_stages  # noqa: E402

CODE_AND_TOKENIZER = [
    "configuration_lfm3.py", "configuration_lfm3_audio.py", "configuration_liquid_codec.py",
    "modeling_lfm3.py", "modeling_lfm3_audio.py", "modeling_liquid_codec.py", "lfm3_conv.py",
    "processing_lfm3_audio.py", "feature_extraction_lfm3_audio.py",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
    "preprocessor_config.json", "processor_config.json", "generation_config.json", "config.json",
]

# Every code path of the real model, at toy width: conv + full + sliding layers
# in the backbone (partial RoPE 0.5 on full, sandwich norms, GQA, conv kernel 7),
# conv + attention in the encoder (conv kernel 3), and attention windows small
# enough (encoder 4, backbone 8) to bind on a ~3 s clip.
ENC_LAYERS = ["conv", "conv", "full_attention", "full_attention"]
LLM_LAYERS = ["conv", "full_attention", "conv", "sliding_attention", "conv", "full_attention"]
ENC_HIDDEN, LLM_HIDDEN = 64, 64
ENC_WINDOW, LLM_WINDOW = 4, 8


def shrink(cfg: dict) -> dict:
    enc = cfg["encoder"]
    enc.update(dim_conv=16, dim_out=ENC_HIDDEN, sliding_window=ENC_WINDOW)
    enc["lfm"].update(hidden_size=ENC_HIDDEN, intermediate_size=128, num_hidden_layers=len(ENC_LAYERS),
                      layer_types=ENC_LAYERS, num_attention_heads=4, num_key_value_heads=2)
    cfg["lfm"].update(hidden_size=LLM_HIDDEN, intermediate_size=128, num_hidden_layers=len(LLM_LAYERS),
                      layer_types=LLM_LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      sliding_window=LLM_WINDOW)
    # untouched from upstream, asserted so a config change cannot silently drop a path
    assert enc["lfm"]["conv_L_cache"] == 3 and cfg["lfm"]["conv_L_cache"] == 7
    assert cfg["lfm"]["use_sandwich_norm"] is True
    assert cfg["lfm"]["rope_parameters"]["full_attention"]["partial_rotary_factor"] == 0.5
    assert cfg["encoder"]["dim_in"] == 128
    cfg["depthformer"].update(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                              layer_types=["full_attention"], num_attention_heads=2, num_key_value_heads=1,
                              head_dim=16)
    return cfg


def fetch(snapshot: Path | None, dest: Path) -> Path:
    src = dest / "upstream"
    if snapshot is None:
        from huggingface_hub import hf_hub_download
        src.mkdir(parents=True, exist_ok=True)
        for f in CODE_AND_TOKENIZER:
            if not (src / f).exists():
                shutil.copy(hf_hub_download(MODEL_ID, f, revision=DEFAULT_REVISION), src / f)
        return src
    return snapshot


def build_tiny(src: Path, tiny: Path) -> dict:
    import torch
    from transformers import AutoConfig, AutoModelForMultimodalLM

    if tiny.exists():
        shutil.rmtree(tiny)
    tiny.mkdir(parents=True)
    for f in CODE_AND_TOKENIZER:
        if f != "config.json":
            shutil.copy(src / f, tiny / f)
    # no codec: the ASR path never touches it, and it keeps the test weight-free
    pc = json.loads((src / "processor_config.json").read_text())
    pc.pop("audio_tokenizer_subfolder", None)
    (tiny / "processor_config.json").write_text(json.dumps(pc, indent=2))
    (tiny / "config.json").write_text(json.dumps(shrink(json.loads((src / "config.json").read_text())), indent=2))

    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(str(tiny), trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_config(cfg, trust_remote_code=True)
    # Re-initialise so activations are non-trivial and norm weights are not all
    # ones (a weight*x vs (1+w)*x mix-up must show): matrices N(0, 0.05),
    # conv kernels N(0, 0.2), embeddings N(0, 0.5), 1-D norm weights 1+N(0, 0.1),
    # biases N(0, 0.02). Seeded; tied lm_head follows embed_tokens.
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.copy_((torch.ones_like(p) if not name.endswith("bias") else torch.zeros_like(p))
                        + torch.randn(p.shape, generator=g) * (0.02 if name.endswith("bias") else 0.1))
            elif "embed" in name or "mask_embedding" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
            elif p.ndim >= 3 and p.shape[-1] > 1:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    n_params = sum(p.numel() for p in model.parameters())
    model.save_pretrained(str(tiny))
    for f in CODE_AND_TOKENIZER:  # save_pretrained may rewrite config/generation_config; keep the code files
        if f.endswith(".py") and not (tiny / f).exists():
            shutil.copy(src / f, tiny / f)
    # save_pretrained reverses the upstream checkpoint-conversion mapping, so the
    # file carries the TRAINING key names (lfm.model.*, encoder.lfm.lfm.*, mlp.model.*,
    # ...), like the released checkpoint. Upstream's reversal of the regex
    # `^mask_embedding$` writes the literal key "mask_embedding$"; restore the
    # released name so the reload (and a converter) sees the real one.
    from safetensors.torch import load, save
    st = tiny / "model.safetensors"
    sd = load(st.read_bytes())  # owned copy: no mmap held on the file we rewrite (CIFS refuses that)
    if "mask_embedding$" in sd:
        sd["mask_embedding"] = sd.pop("mask_embedding$")
        st.unlink()
        st.write_bytes(save(sd, metadata={"format": "pt"}))
    # the reloaded model must be bit-identical to the one built here: the reference
    # is computed from the reload, the C++ side converts the same file
    again = AutoModelForMultimodalLM.from_pretrained(str(tiny), trust_remote_code=True, dtype=torch.float32)
    ref = dict(model.named_parameters())
    for name, p in again.named_parameters():
        if not torch.equal(p, ref[name]):
            raise SystemExit(f"reloaded tiny model differs at {name}")
    return {"params": n_params, "keys": len(sd)}


def crop_wav(src: Path, dst: Path, seconds: float, offset: float = 0.0) -> int:
    with wave.open(str(src), "rb") as w:
        assert w.getframerate() == 16000 and w.getsampwidth() == 2 and w.getnchannels() == 1
        n = int(seconds * 16000)
        w.setpos(int(offset * 16000))
        frames = w.readframes(n)
    with wave.open(str(dst), "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(16000)
        o.writeframes(frames)
    return len(frames) // 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True, help="scratch dir (not /tmp on the shared VPS)")
    ap.add_argument("--snapshot", type=Path, default=None,
                    help="local dir with the upstream code/tokenizer files (default: download them at the pin)")
    ap.add_argument("--audio", type=Path, default=ROOT / "samples" / "jfk.wav")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--model-out", type=Path, default=None,
                    help="where to save the tiny model (default <work>/tiny-lfm3-audio)")
    ap.add_argument("--clip-out", type=Path, default=None, help="where to write the clip (default <work>/clip.wav)")
    ap.add_argument("--ref-out", type=Path, default=None, help="reference GGUF (default <work>/tiny-ref.gguf)")
    a = ap.parse_args()

    import gguf
    import numpy as np

    a.work.mkdir(parents=True, exist_ok=True)
    tiny = a.model_out or a.work / "tiny-lfm3-audio"
    info = build_tiny(fetch(a.snapshot, a.work), tiny)
    wav = a.clip_out or a.work / "clip.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    n_samples = crop_wav(a.audio, wav, a.seconds, a.offset)
    out = a.ref_out or a.work / "tiny-ref.gguf"
    if out.exists():
        out.unlink()
    cmd = [sys.executable, str(ROOT / "tools" / "dump_reference.py"), "--backend", "lfm3-audio",
           "--model-dir", str(tiny), "--audio", str(wav), "--output", str(out),
           "--system-prompt", "Perform ASR in English.", "--max-new-tokens", str(a.max_new_tokens)]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, capture_output=True)
    print(r.stdout[-6000:])
    if r.returncode != 0:
        print(r.stderr[-6000:])
        raise SystemExit(f"dump_reference.py failed rc={r.returncode}")

    rd = gguf.GGUFReader(str(out))
    tensors = {t.name: t for t in rd.tensors}

    def meta(key):
        f = rd.fields.get(f"crispasr.ref.{key}")
        return None if f is None else bytes(f.parts[f.data[0]]).decode("utf-8")

    pad = n_samples if n_samples >= 400 else 400
    pad = pad + (-(pad - 400) % 160)
    T_mel = 1 + (pad - 400) // 160
    T_enc = math.ceil(T_mel / 8)
    ids = np.asarray(tensors["prompt_token_ids"].data).reshape(-1)
    T_prompt = int(ids.size)
    n_gen = int(meta("n_generated_tokens"))
    expect = {"mel": (T_mel, 128), "enc_downsample": (T_enc, ENC_HIDDEN), "enc_out": (T_enc, ENC_HIDDEN),
              "proj_out": (T_enc, LLM_HIDDEN), "llm_input_embeds": (T_prompt, LLM_HIDDEN),
              "llm_out_norm": (T_prompt, LLM_HIDDEN), "llm_logits_last": (1, 128000),
              "prompt_token_ids": (1, T_prompt), "generated_token_ids": (1, n_gen)}
    expect.update({f"enc_layer_{i}": (T_enc, ENC_HIDDEN) for i in range(len(ENC_LAYERS))})
    expect.update({f"llm_layer_{i}": (T_prompt, LLM_HIDDEN) for i in range(len(LLM_LAYERS))})

    fails, rows = [], []
    stages = contracted_stages(len(ENC_LAYERS), len(LLM_LAYERS))
    if n_gen == 0:
        stages.remove("generated_token_ids")
    for name in stages:
        t = tensors.get(name)
        if t is None:
            fails.append(f"missing stage {name}")
            continue
        shape = tuple(int(x) for x in reversed(t.shape))  # GGUF ne[] -> numpy (rows, cols)
        want_type = gguf.GGMLQuantizationType.I32 if name.endswith("_token_ids") else gguf.GGMLQuantizationType.F32
        ok = shape == expect[name] and t.tensor_type == want_type
        data = np.asarray(t.data)
        finite = bool(np.isfinite(data).all())
        rows.append(f"  {name:22s} {str(shape):16s} {t.tensor_type.name:4s} {'ok' if ok and finite else 'FAIL'}")
        if not ok:
            fails.append(f"{name}: shape {shape} type {t.tensor_type.name}, want {expect[name]} {want_type.name}")
        if not finite:
            fails.append(f"{name}: non-finite values")
    extra = sorted(set(tensors) - set(stages))
    print("\n".join(rows))

    n_audio = int((ids == 125031).sum())
    if n_audio != T_enc:
        fails.append(f"<|audio|> placeholders {n_audio} != ceil(T_mel/8) {T_enc}")
    lm_calls = int(meta("lm_forward_calls"))
    if n_gen >= 2 and lm_calls < 2:
        fails.append(f"backbone ran {lm_calls}x: decode steps did not re-enter it, prefill gating untested")
    if T_prompt <= 1:
        fails.append("T_prompt <= 1: prefill-only capture cannot be told apart from a decode capture")
    if n_gen and int(np.asarray(tensors["generated_token_ids"].data).reshape(-1)[-1]) in (124900, 125014) \
            and meta("stop_reason").startswith("stop_token"):
        fails.append("generated_token_ids still ends with the stop token")
    for k in ("system_prompt", "model_revision", "generated_text", "prompt_text", "eos_token_ids",
              "suppress_token_ids", "attn_implementation", "self_checks"):
        if meta(k) is None:
            fails.append(f"missing metadata crispasr.ref.{k}")
    if T_enc <= ENC_WINDOW or T_prompt <= LLM_WINDOW:
        fails.append(f"windows do not bind: T_enc {T_enc} vs {ENC_WINDOW}, T_prompt {T_prompt} vs {LLM_WINDOW}")
    mc = json.loads(meta("model_config_json") or "{}")
    if mc.get("audio_encoder_config", {}).get("sliding_window") != ENC_WINDOW \
            or mc.get("text_config", {}).get("sliding_window") != LLM_WINDOW:
        fails.append("crispasr.ref.model_config_json missing or not the tiny config")
    if "eager" not in (meta("attn_implementation") or "") or "sdpa" in (meta("attn_implementation") or ""):
        fails.append(f"attention implementation is not eager: {meta('attn_implementation')}")

    print(f"tiny model params: {info['params']}")
    print(f"T_mel={T_mel} T_enc={T_enc} T_prompt={T_prompt} n_generated={n_gen} backbone_calls={lm_calls}")
    print(f"prompt: {meta('prompt_text')!r}")
    print(f"stop: {meta('stop_reason')}  suppress: {meta('suppress_token_ids')}  eos: {meta('eos_token_ids')}")
    print(f"attention: {meta('attn_implementation')}")
    print(f"dumper self-checks: {meta('self_checks')}")
    if extra:
        print(f"extra tensors (not contracted): {extra}")
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        return 1
    print(f"PASS: {len(stages)} contracted stages present with contracted shapes/types; prefill-only capture holds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
