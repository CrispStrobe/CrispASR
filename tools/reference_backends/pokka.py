"""Pokka TTS (bgub/pokka) reference dump — the real upstream PyTorch model, float32, CPU.

Blueprint: the Pokka training fork of Kyutai pocket-tts (github.com/bgub/pocket-tts, branch `pokka`,
pinned FORK_COMMIT), whose `FlowLMModel` / `StreamingTransformer` / `SimpleMLPAdaLN` ARE the modules the
checkpoint was trained in, built from the checkpoint's own yaml (pokka-*-pytorch/model_*.yaml) and loaded
strict. The vocoder is `pokka.vocoder.models.LookaheadVocosDecoder` from the pokka package (offline
`forward`, documented bit-exact to its streaming path), loaded strict from pokka-vocos.safetensors. The text
frontend is the shipped one (`pokka._native.Frontend`, pokka-tts==1.0.5 wheel = the Rust runtime's encoder).

Generation follows the production runtime (rust/pokka-core/src/model.rs `stream_until`) step by step:

  prefix  = [bos_before_voice, voice_latents @ speaker_proj^T, embed(token_ids)]       (P = 1 + T_v + N rows)
  step k  : input = input_linear([bos_emb, lat_0 .. lat_{k-1}])  (normalised latents fed back)
            h_k   = out_norm(transformer([prefix ; input]))[-1]     Prefix-LM mask: bidirectional over the P
                    prefix rows, causal from row P (x_bos) on   (`_build_prefix_lm_dense_mask`, dense SDPA)
            eos_k = out_eos(h_k)
            lat_k = noise_k + flow_net(h_k, s=0, t=1, noise_k)   (`lsd_decode`, 1 step), noise_k ~ N(0, temp)
            EOS: first k >= min_steps_before_eos(6) with eos_k > eos_threshold(-4) -> stop before step k+2+1
  audio   = vocos(lat * emb_std + emb_mean)  ->  trim_chunk_silence  ->  apply_edge_fade(120)

The transformer is re-run statelessly over the whole sequence every step (exactly the training-time
Prefix-LM semantics; the runtime's KV cache must reproduce it). The noise of every frame is recorded so the
C++ runtime can replay it (`pokka_tts_run_staged` with forced noise).

Stages (row-major (rows, cols); I32 ids, F32 otherwise):

  prompt_token_ids    (1, N)        frontend.encode(lang, text, variety) — [<|lang:en|>, <|var:en-US|>, ...]
  voice_latents       (T_v, 32)     the preset (raw Mimi latents)
  text_embeds         (N, D)        conditioner.embed(token_ids)
  voice_embeds        (T_v, D)      voice_latents @ speaker_proj^T
  prefix_embeds       (P, D)        [bos_before_voice ; voice_embeds ; text_embeds]
  step0_input         (1, D)        input_linear(bos_emb)
  bb_layer_<i>        (P+1, D)      transformer layer i output at step 0 (rows 0..P-1 = prefill, row P = x_bos)
  bb_out_norm         (P+1, D)      out_norm(...) at step 0
  hidden              (F, D)        h_k for every generated frame k (the flow / EOS condition)
  eos_logits          (F, 1)        out_eos(h_k)
  noise               (F, 32)       the noise drawn for frame k (already * sqrt(temp))
  latents             (F, 32)       lat_k (normalised; fed back as the next input)
  flow_t_const        (1, C)        (time_embed[0](0) + time_embed[1](1)) / 2
  flow_x_in           (K, C)        input_proj(noise_k), frames 0..K-1
  flow_y              (K, C)        cond_embed(h_k) + t_const  (the AdaLN condition, before SiLU)
  flow_res_<b>        (K, C)        x after res block b
  flow_vel            (K, 32)       final_layer output (lat_k = noise_k + flow_vel_k)
  latents_denorm      (F, 32)       lat * emb_std + emb_mean (the vocoder input)
  vocos_pre_conv      (F, Dv)       pre_conv (k=3, pad (1,1))
  vocos_pre_norm      (F, Dv)
  vocos_up            (8F, Dv)      up_norm(up_proj(.).reshape(8F, Dv))
  vocos_block_<i>     (8F, Dv)      ConvNeXt block i output
  vocos_final_norm    (8F, Dv)
  vocos_head          (8F, n_fft+2) [log_mag (n_fft/2+1) | phase (n_fft/2+1)]
  audio_raw           (1, F*1920)   vocos forward (iSTFT OLA, lookahead tail flushed, startup trimmed)
  audio               (1, S)        trim_chunk_silence(audio_raw) then apply_edge_fade(120) — the final output

Metadata (crispasr.ref.*): text, normalized_text, language, variety, voice, seed, temperature, eos_threshold,
min_steps_before_eos, steps_after_eos, max_steps, n_frames, eos_step, stop_reason, prefix_len, variant,
fork_commit, upstream_commit, hf_revision, versions, self_checks.

Usage (through the unified dumper; no input audio):

  POKKA_TEXT="The quick brown fox jumps over the lazy dog." POKKA_VOICE=en-us-f POKKA_WAV=fox.wav \\
  POKKA_FORK=/path/to/pocket-tts-fork python tools/dump_reference.py --backend pokka \\
      --model-dir /path/to/bgub-pokka-snapshot --output pokka-mini-fox-ref.gguf

Env vars:
  POKKA_TEXT           text to speak (required; one chunk — split_text_for_tts must not split it)
  POKKA_VARIANT        mini (default) | flagship
  POKKA_LANG           language code (default en)
  POKKA_VARIETY        variety (default none: no <|var|> token, en-US lexicon -- the `pokka` CLI default)
  POKKA_VOICE          preset id (default en-us-f)
  POKKA_SEED           torch.Generator seed for the per-frame noise (default 470)
  POKKA_TEMP           noise temperature (default 0.25, PokkaTTS.generate's); 0 = deterministic
  POKKA_MAX_STEPS      default 300
  POKKA_DETAIL_FRAMES  frames with flow-head internals dumped (default 4)
  POKKA_WAV            also write the final 24 kHz audio as a 16-bit WAV here
  POKKA_FORK           checkout of github.com/bgub/pocket-tts @ FORK_COMMIT (if pocket_tts is not importable)
"""

from __future__ import annotations

try:
    from reference_backends._safe_capture import install as _install_safe_capture
except ImportError:  # run as a standalone script from this directory
    from _safe_capture import install as _install_safe_capture

import json
import os
import sys
import wave
from pathlib import Path
from typing import Dict, Set

import numpy as np

_install_safe_capture()

FORK_COMMIT = "4f01b623583599d0575e4257b3b76f743edf4c76"   # bgub/pocket-tts branch pokka
UPSTREAM_COMMIT = "cc510aed41cac4375d09ba1226493b75f26af56d"  # bgub/pokka (== pokka-tts 1.0.5)
HF_REVISION = "b446ce463298e0b45565b8885c6ab5d74b5e141e"      # == models/convert-pokka-to-gguf.py
VARIANTS = {"mini": ("pokka-mini-pytorch", "model_mini.yaml", "pokka-mini-q8"),
            "flagship": ("pokka-pytorch", "model.yaml", "pokka-q8")}
SAMPLE_RATE = 24000
EDGE_FADE = 120

DEFAULT_STAGES = [
    "prompt_token_ids", "voice_latents", "text_embeds", "voice_embeds", "prefix_embeds", "step0_input",
    "bb_layers", "bb_out_norm", "hidden", "eos_logits", "noise", "latents", "flow", "latents_denorm",
    "vocos", "audio_raw", "audio",
]


def _env(name: str, default=None):
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def write_wav(path: str, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767.0).round().astype("<i2").tobytes())


def _import_fork():
    try:
        import pocket_tts  # noqa: F401
    except ImportError:
        fork = _env("POKKA_FORK")
        if not fork:
            raise SystemExit("pocket_tts (bgub/pocket-tts @ pokka) is not importable; set POKKA_FORK")
        sys.path.insert(0, fork)
    from pocket_tts.models.flow_lm import FlowLMModel, lsd_decode
    from pocket_tts.utils.config import FlowLMConfig
    return FlowLMModel, FlowLMConfig, lsd_decode


def resolve_root(model_dir: Path, variant: str) -> Path:
    if Path(model_dir).is_dir():
        return Path(model_dir)
    from huggingface_hub import snapshot_download
    sub, yml, vb = VARIANTS[variant]
    return Path(snapshot_download(str(model_dir), revision=_env("POKKA_REVISION", HF_REVISION), allow_patterns=[
        f"{sub}/*", "pokka-vocos/*", f"{vb}/config.json", f"{vb}/voices/*", f"{vb}/voices/presets/*",
        f"{vb}/model.safetensors", f"{vb}/tokenizer-v5.json", "frontend/*", "frontend/assets/*"]))


def build_flow_lm(root: Path, variant: str):
    import torch
    import yaml
    from safetensors.torch import load_file

    FlowLMModel, FlowLMConfig, lsd_decode = _import_fork()
    sub, yml, _ = VARIANTS[variant]
    cfg = yaml.safe_load((root / sub / yml).read_text())
    fl = dict(cfg["flow_lm"])
    fl["lookup_table"] = dict(fl["lookup_table"], tokenizer_path=str(root / "frontend" / "tokenizer-v5.json"))
    flcfg = FlowLMConfig(**fl)
    latent_dim = int(cfg["mimi"]["quantizer"]["dimension"])
    model = FlowLMModel.from_pydantic_config(flcfg, latent_dim=latent_dim,
                                             insert_bos_before_voice=bool(fl.get("insert_bos_before_voice")))
    d = flcfg.transformer.d_model
    model.speaker_proj_weight = torch.nn.Parameter(torch.zeros((d, latent_dim), dtype=torch.float32))
    sd = load_file(str(root / sub / "model.safetensors"))
    flow_sd = {k[len("flow_lm."):]: v.float() for k, v in sd.items() if k.startswith("flow_lm.")}
    model.load_state_dict(flow_sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, lsd_decode


def build_vocos(root: Path):
    from safetensors.torch import load_file
    from pokka.vocoder.models import build_vocoder_v2

    vcfg = json.loads((root / "pokka-vocos" / "config.json").read_text())
    voc = build_vocoder_v2(**vcfg["config"])
    sd = load_file(str(root / "pokka-vocos" / "pokka-vocos.safetensors"))
    voc.load_state_dict({k[len("vocos."):]: v.float() for k, v in sd.items() if k.startswith("vocos.")}, strict=True)
    voc.eval()
    for p in voc.parameters():
        p.requires_grad_(False)
    return voc, vcfg["config"]


def load_voice(root: Path, variant: str, voice_id: str) -> np.ndarray:
    from safetensors.numpy import load_file
    vb = VARIANTS[variant][2]
    reg = json.loads((root / vb / "voices" / "voices.json").read_text())
    entry = next((v for v in reg["voices"] if str(v["id"]).lower() == voice_id.lower()), None)
    if entry is None:
        raise SystemExit(f"unknown voice preset {voice_id!r}; have {[v['id'] for v in reg['voices']]}")
    t = load_file(str(root / vb / "voices" / (entry.get("preset_file") or f"presets/{entry['id']}.safetensors")))
    v = t["voice_latents"]
    if v.ndim == 3:
        v = v[0]
    return np.ascontiguousarray(v.astype(np.float32))


def encode_voice_wav(root: Path, variant: str, wav_path: str, max_seconds: float, caps: Dict[str, np.ndarray]):
    """Voice cloning blueprint (POKKA_VOICE_WAV): the fork's Mimi encoder (MimiModel.encode_to_latent, fp32) on
    the clip, prepared like pokka.inference.tts.PokkaTTS.encode_voice + the engine: mono (channel mean), resampled
    to 24 kHz with scipy resample_poly, first round(max_seconds * 24000) samples. Captures the PCM actually encoded
    (clone_pcm), the SEANet output (clone_seanet, T_enc x 512), the encoder transformer output (clone_xfmr) and the
    raw latents (voice_latents, T x 32)."""
    import torch
    import yaml
    from math import gcd
    from safetensors.torch import load_file
    _import_fork()
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import MimiConfig

    with wave.open(wav_path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise SystemExit(f"POKKA_VOICE_WAV must be 16-bit PCM WAV, got {8 * sw}-bit")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=-1)
    max_in = round((max_seconds + 0.25) * sr)
    pcm = pcm[:max_in]
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = gcd(SAMPLE_RATE, sr)
        pcm = resample_poly(pcm, SAMPLE_RATE // g, sr // g).astype(np.float32)
    pcm = np.ascontiguousarray(pcm[: round(max_seconds * SAMPLE_RATE)], dtype=np.float32)

    sub, yml, _ = VARIANTS[variant]
    cfg = yaml.safe_load((root / sub / yml).read_text())
    mimi = build_mimi(MimiConfig(**cfg["mimi"]))
    sd = load_file(str(root / sub / "model.safetensors"))
    msd = {k[len("mimi."):]: v.float() for k, v in sd.items() if k.startswith("mimi.")}
    missing, unexpected = mimi.load_state_dict(msd, strict=False)
    enc_missing = [k for k in missing if k.startswith(("encoder.", "encoder_transformer.", "downsample."))]
    if enc_missing or unexpected:
        raise SystemExit(f"Mimi encoder weights incomplete: missing {enc_missing[:5]} unexpected {list(unexpected)[:5]}")
    mimi.eval()
    from pocket_tts.modules.conv import pad_for_conv1d
    with torch.no_grad():
        x = torch.from_numpy(pcm).reshape(1, 1, -1)
        x = pad_for_conv1d(x, mimi.frame_size, mimi.frame_size)
        emb = mimi.encoder(x, model_state=None)
        caps["clone_seanet"] = _rows(emb.transpose(-1, -2))
        (emb,) = mimi.encoder_transformer(emb, model_state=None)
        caps["clone_xfmr"] = _rows(emb.transpose(-1, -2))
        lat = mimi._to_framerate(emb).transpose(-1, -2)
        ref = mimi.encode_to_latent(torch.from_numpy(pcm).reshape(1, 1, -1))
    d = float((lat - ref).abs().max())
    if d > 1e-5:
        raise SystemExit(f"staged Mimi encode != encode_to_latent ({d})")
    caps["clone_pcm"] = pcm.reshape(1, -1)
    return np.ascontiguousarray(_rows(lat), dtype=np.float32)


def encode_text(root: Path, lang: str, text: str, variety):
    """Shipped frontend (Rust, via pokka-tts). Also asserts split_text_for_tts keeps the text in ONE chunk."""
    import pokka._native as native
    fe = native.Frontend(str(root / "frontend"))
    ids = list(fe.encode(lang, text, variety))
    chunks = native.split_text_for_tts(text, lambda s: fe.encode(lang, s, variety), max_tokens=280,
                                       split_by_sentence=True, min_tokens_per_chunk=25)
    if len(chunks) != 1:
        raise SystemExit(f"POKKA_TEXT splits into {len(chunks)} chunks ({chunks}); dump one chunk at a time")
    return ids, fe.normalize(lang, text, variety)


def _rows(t) -> np.ndarray:
    a = t.detach().float().cpu().numpy()
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    return np.ascontiguousarray(a.reshape(-1, a.shape[-1]) if a.ndim != 2 else a)


def generate(model, lsd_decode, prefix, temp, seed, max_steps, eos_thr, min_steps, after_eos, detail_frames,
             caps: Dict[str, np.ndarray], stages: Set[str]):
    import torch
    import torch.nn.functional as F

    P = prefix.shape[1]
    std = float(temp) ** 0.5
    gen = torch.Generator().manual_seed(int(seed))
    fn = model.flow_net
    lat_seq = [model.bos_emb.detach().reshape(1, 1, -1)]
    hidden, eos_l, noises, lats = [], [], [], []
    det = {"x_in": [], "y": [], "vel": [], "res": [[] for _ in fn.res_blocks]}
    eos_step, stop = None, "max_steps"
    with torch.enable_grad():  # dense Prefix-LM mask path of StreamingTransformer (CPU); nothing requires grad
        for step in range(max_steps):
            if eos_step is not None and step >= eos_step + after_eos:
                stop = "eos"
                break
            seq = torch.cat(lat_seq, dim=1)
            inp = model.input_linear(seq)
            full = torch.cat([prefix, inp], dim=1)
            layer_out = []
            hooks = []
            if step == 0 and ("bb_layers" in stages):
                for li, layer in enumerate(model.transformer.layers):
                    hooks.append(layer.register_forward_hook(
                        lambda m, i, o, li=li: layer_out.append((li, o[0] if isinstance(o, tuple) else o))))
            x = model.transformer(full, None, prefix_lengths=torch.tensor([P]))
            for h in hooks:
                h.remove()
            xn = model.out_norm(x)
            if step == 0:
                if "step0_input" in stages:
                    caps["step0_input"] = _rows(inp)
                for li, o in layer_out:
                    caps[f"bb_layer_{li}"] = _rows(o)
                if "bb_out_norm" in stages:
                    caps["bb_out_norm"] = _rows(xn)
            hk = xn[:, -1]
            z = model.z_proj(hk) if model.z_proj is not None else hk
            eos = model.out_eos(z)
            noise = torch.randn((1, model.ldim), generator=gen, dtype=torch.float32) * std
            if step < detail_frames:
                xi = fn.input_proj(noise)
                y = fn.cond_embed(z) + sum(e(t) for e, t in zip(fn.time_embed, (torch.zeros(1, 1), torch.ones(1, 1)))) / 2
                xx = xi
                for b, blk in enumerate(fn.res_blocks):
                    xx = blk(xx, y)
                    det["res"][b].append(_rows(xx))
                det["x_in"].append(_rows(xi))
                det["y"].append(_rows(y))
                det["vel"].append(_rows(fn.final_layer(xx, y)))
            nxt = lsd_decode(lambda s, t, xt: fn(z, s, t, xt), noise, 1)
            if step < detail_frames and not torch.allclose(nxt, noise + torch.from_numpy(det["vel"][-1]), atol=1e-6):
                raise SystemExit("flow detail capture does not reproduce lsd_decode (lat != noise + vel)")
            hidden.append(_rows(z))
            eos_l.append(float(eos.reshape(-1)[0]))
            noises.append(_rows(noise))
            lats.append(_rows(nxt))
            if eos_step is None and step >= min_steps and eos_l[-1] > eos_thr:
                eos_step = step
            lat_seq.append(nxt.reshape(1, 1, -1))
    caps["hidden"] = np.concatenate(hidden, 0)
    caps["eos_logits"] = np.asarray(eos_l, dtype=np.float32).reshape(-1, 1)
    caps["noise"] = np.concatenate(noises, 0)
    caps["latents"] = np.concatenate(lats, 0)
    if "flow" in stages and det["x_in"]:
        caps["flow_x_in"] = np.concatenate(det["x_in"], 0)
        caps["flow_y"] = np.concatenate(det["y"], 0)
        caps["flow_vel"] = np.concatenate(det["vel"], 0)
        for b, rs in enumerate(det["res"]):
            caps[f"flow_res_{b}"] = np.concatenate(rs, 0)
    return eos_step, stop


def run_vocos(voc, lat_denorm, caps: Dict[str, np.ndarray], stages: Set[str]) -> np.ndarray:
    import torch

    z = torch.from_numpy(lat_denorm).reshape(1, -1, lat_denorm.shape[-1])
    hooks = []
    if "vocos" in stages:
        def keep(name, fn=lambda o: o):
            return lambda m, i, o: caps.__setitem__(name, _rows(fn(o)))
        hooks.append(voc.pre_conv.register_forward_hook(keep("vocos_pre_conv", lambda o: o.transpose(1, 2))))
        hooks.append(voc.pre_norm.register_forward_hook(keep("vocos_pre_norm")))
        hooks.append(voc.up_norm.register_forward_hook(keep("vocos_up")))
        for i, blk in enumerate(voc.blocks):
            hooks.append(blk.register_forward_hook(keep(f"vocos_block_{i}")))
        hooks.append(voc.final_norm.register_forward_hook(keep("vocos_final_norm")))
        hooks.append(voc.head.register_forward_hook(keep("vocos_head")))
    with torch.no_grad():
        wav = voc(z)
    for h in hooks:
        h.remove()
    return wav.reshape(-1).float().numpy().copy()


def production_crosscheck(root: Path, variant: str, ids, voice, ref_audio_t0: np.ndarray) -> str:
    """temp=0 (zero noise) through the shipped Rust runtime (pokka-*-q8 bundle) vs this reference at temp=0."""
    try:
        import pokka._native as native
    except Exception as e:  # noqa: BLE001
        return f"skipped ({e})"
    bundle = root / VARIANTS[variant][2]
    if not (bundle / "model.safetensors").is_file():
        return "skipped (no q8 bundle)"
    eng = native.PokkaEngine(str(bundle), q8_flow=False, load_frontend=False, backend="cpu")
    wav, prof = eng.synthesize_with_latents(list(ids), voice, temp=0.0)
    wav = np.asarray(wav, dtype=np.float32)
    n = min(len(wav), len(ref_audio_t0))
    if n == 0:
        return "FAIL (empty)"
    a, b = wav[:n], ref_audio_t0[:n]
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return (f"rust q8 temp0 vs torch temp0: frames {prof.get('steps')} vs {len(ref_audio_t0) // 1920}, "
            f"samples {len(wav)} vs {len(ref_audio_t0)}, cos {cos:.4f}, |rust| {np.linalg.norm(a):.3f} |ref| {np.linalg.norm(b):.3f}")


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str], max_new_tokens: int = 0, **_) -> Dict[str, np.ndarray]:
    import torch
    import pokka._native as native

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    text = _env("POKKA_TEXT")
    if not text:
        raise SystemExit("POKKA_TEXT is required")
    variant = _env("POKKA_VARIANT", "mini")
    lang = _env("POKKA_LANG", "en")
    variety = _env("POKKA_VARIETY", None)
    voice_id = _env("POKKA_VOICE", "en-us-f")
    seed = int(_env("POKKA_SEED", 470))
    temp = float(_env("POKKA_TEMP", 0.25))
    max_steps = int(_env("POKKA_MAX_STEPS", 300))
    detail = int(_env("POKKA_DETAIL_FRAMES", 4))
    eos_thr, min_steps, after_eos = -4.0, 6, 2

    root = resolve_root(Path(model_dir), variant)
    model, cfg, lsd_decode = build_flow_lm(root, variant)
    voc, vcfg = build_vocos(root)
    ids, norm = encode_text(root, lang, text, variety)
    caps: Dict[str, np.ndarray] = {}
    checks = []
    voice_wav = _env("POKKA_VOICE_WAV")
    if voice_wav:
        voice = encode_voice_wav(root, variant, voice_wav, float(_env("POKKA_VOICE_SECONDS", 5.0)), caps)
        voice_id = "wav:" + Path(voice_wav).name
    else:
        voice = load_voice(root, variant, voice_id)

    with torch.no_grad():
        tok = torch.tensor([ids], dtype=torch.long)
        text_emb = model.conditioner(tok)
        v = torch.from_numpy(voice).reshape(1, -1, voice.shape[-1])
        voice_emb = torch.nn.functional.linear(v, model.speaker_proj_weight)
        prefix = torch.cat([model.bos_before_voice.reshape(1, 1, -1), voice_emb, text_emb], dim=1)
    caps["prompt_token_ids"] = np.asarray(ids, dtype=np.int32).reshape(1, -1)
    caps["voice_latents"] = voice
    caps["text_embeds"] = _rows(text_emb)
    caps["voice_embeds"] = _rows(voice_emb)
    caps["prefix_embeds"] = _rows(prefix)

    eos_step, stop = generate(model, lsd_decode, prefix, temp, seed, max_steps, eos_thr, min_steps, after_eos,
                              detail, caps, stages)
    with torch.no_grad():
        tc = sum(e(t) for e, t in zip(model.flow_net.time_embed, (torch.zeros(1, 1), torch.ones(1, 1)))) / 2
    caps["flow_t_const"] = _rows(tc)
    lat = caps["latents"]
    den = (lat * model.emb_std.numpy()[None, :] + model.emb_mean.numpy()[None, :]).astype(np.float32)
    caps["latents_denorm"] = den
    raw = run_vocos(voc, den, caps, stages)
    caps["audio_raw"] = raw.reshape(1, -1)
    if raw.size != lat.shape[0] * 1920:
        raise SystemExit(f"vocos produced {raw.size} samples for {lat.shape[0]} frames (expected *1920)")
    post = np.asarray(native.fade(np.asarray(native.trim_chunk_silence(raw), dtype=np.float32), EDGE_FADE),
                      dtype=np.float32)
    caps["audio"] = post.reshape(1, -1)

    # self-checks: the KV-cache-free stateless transformer must give prefix rows independent of the
    # causal tail (re-run step 0 on the prefix alone), and the offline vocoder must equal its streaming path.
    with torch.enable_grad():
        x_pre = model.transformer(prefix, None, prefix_lengths=torch.tensor([prefix.shape[1]]))
    if "bb_out_norm" in caps:
        d = float(np.abs(_rows(model.out_norm(x_pre)) - caps["bb_out_norm"][: prefix.shape[1]]).max())
        checks.append(f"prefix rows independent of causal tail: max|d|={d:.2e}")
        if d > 1e-4:
            raise SystemExit(f"Prefix-LM mask self-check failed ({d})")
    with torch.no_grad():
        st = voc.init_state()
        parts = []
        zt = torch.from_numpy(den).reshape(1, -1, den.shape[-1])
        for i in range(zt.shape[1]):
            w, st = voc.decode_step(zt[:, i:i + 1], st)
            parts.append(w.reshape(-1))
        w, st = voc.flush(st)
        parts.append(w.reshape(-1))
        stream = torch.cat(parts).numpy()
    sd = float(np.abs(stream - raw).max()) if stream.size == raw.size else float("inf")
    # The two paths sum the convolutions in a different order: 1e-4 held locally, a Kaggle CPU measured 2.3e-4.
    # POKKA_VOCOS_STREAM_TOL raises the bound for such machines; the measured value is always recorded.
    tol = float(_env("POKKA_VOCOS_STREAM_TOL", "1e-4"))
    checks.append(f"vocos streaming(1-frame chunks)==offline: max|d|={sd:.2e} (tol {tol:g})")
    if sd > tol:
        raise SystemExit(f"vocos streaming/offline self-check failed ({sd} > {tol:g})")

    if _env("POKKA_CROSSCHECK", "1") == "1":
        c0: Dict[str, np.ndarray] = {}
        generate(model, lsd_decode, prefix, 0.0, seed, max_steps, eos_thr, min_steps, after_eos, 0, c0, set())
        d0 = (c0["latents"] * model.emb_std.numpy()[None, :] + model.emb_mean.numpy()[None, :]).astype(np.float32)
        a0 = run_vocos(voc, d0, {}, set())
        checks.append(production_crosscheck(root, variant, ids, voice, a0))

    wav_path = _env("POKKA_WAV")
    if wav_path:
        write_wav(wav_path, post)
    import pokka
    meta = {
        "text": text, "normalized_text": norm, "language": lang, "variety": variety or "", "voice": voice_id,
        "seed": str(seed), "temperature": str(temp), "eos_threshold": str(eos_thr),
        "min_steps_before_eos": str(min_steps), "steps_after_eos": str(after_eos), "max_steps": str(max_steps),
        "n_frames": str(lat.shape[0]), "eos_step": str(eos_step if eos_step is not None else -1),
        "stop_reason": stop, "prefix_len": str(prefix.shape[1]), "variant": variant,
        "fork_commit": FORK_COMMIT, "upstream_commit": UPSTREAM_COMMIT,
        "hf_revision": _env("POKKA_REVISION", HF_REVISION),
        "versions": f"torch {torch.__version__}; pokka-tts {getattr(pokka, '__version__', native.__version__)}",
        "self_checks": "; ".join(checks), "noise_rng": "torch.Generator(seed).randn(1,32)*sqrt(temp) per frame",
        "sample_rate_out": str(SAMPLE_RATE),
    }
    print(f"pokka ref: {len(ids)} tokens, prefix {prefix.shape[1]}, {lat.shape[0]} frames ({stop}, eos_step={eos_step}),"
          f" {raw.size / SAMPLE_RATE:.2f}s raw -> {post.size / SAMPLE_RATE:.2f}s; " + "; ".join(checks), flush=True)
    for k, v in meta.items():
        caps[k] = v  # str captures are routed into GGUF metadata by dump_reference.py
    keep_always = {"prompt_token_ids", "clone_pcm", "clone_seanet", "clone_xfmr"}
    out = {}
    for k, v in caps.items():
        if isinstance(v, str) or k in keep_always or _stage_of(k) in stages:
            out[k] = v
    return out


def _stage_of(name: str) -> str:
    if name.startswith("bb_layer_"):
        return "bb_layers"
    if name.startswith("flow_"):
        return "flow"
    if name.startswith("vocos_"):
        return "vocos"
    return name
