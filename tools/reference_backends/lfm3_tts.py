"""LFM3-Audio / LFM3-Omni speech output (#743 TTS) reference dump — the real upstream pipeline.

Runs the model card's TTS recipe through the upstream `trust_remote_code` classes
(`Lfm3AudioForConditionalGeneration` + `Lfm3AudioProcessor` + the bundled
`LiquidCodecModel`), float32, eager attention, and captures every stage of the
`lfm3_audio_tts_run_staged` contract in src/lfm3_audio.h with hooks on the real
modules. The recipe, verbatim from the LFM3-Audio-2B README "Speech synthesis (TTS)":

  conversation = [{"role": "system", "content": "Perform TTS in <language> using a <female|male> voice."},
                  {"role": "user", "content": TEXT},
                  {"role": "assistant", "content": "<|audio_start|>"}]
  inputs = processor.apply_chat_template(conversation, continue_final_message=True, tokenize=True,
                                         return_dict=True, return_tensors="pt")
  out = model.generate(**inputs, max_new_tokens=256, audio_temperature=..., audio_top_k=128,
                       audio_repetition_penalty=1.1, audio_repetition_window=4096, return_dict_in_generate=True)
  wav = codec.decode(out.audio_codes[:1, :, :out.audio_lengths[0]]).audio_values[0]   # 24 kHz

except that speech decoding is GREEDY (`audio_temperature=0`: `_build_warpers` returns no warper and
`_sample` takes the argmax after the repetition penalty), keeping the card's penalty 1.1 / window 4096.
The MaskGIT reveal order is still a `torch.randperm(12)` draw per frame inside `sample_audio_frame`; every
draw is recorded (`tts_orders`) so the runtime can replay it (`forced_orders`). After the end-of-audio
frame (any code == audio_eos_code) generate() continues in TEXT mode until <|im_end|>; those text tokens
are recorded as metadata only.

Stages (row-major (rows, cols); ints I32, floats F32):

  tts_prompt_token_ids (1, T)            the prompt incl. the <|audio_start|> prefill
  tts_hidden_0         (1, 2048)         backbone post-norm hidden handed to sample_audio_frame for frame 0
  depth_in_<p>         (12, 1024)        frame 0, MaskGIT pass p: inputs_embeds of the depth trunk
  depth_out_<p>        (12, 1024)        frame 0, pass p: depth trunk last_hidden_state (after its final norm)
  depth_logits_<p>     (12, 2017)        frame 0, pass p: depth decoder logits (before penalty / argmax)
  tts_codes            (n_frames, 12)    generated frames, EOS frame excluded (== out.audio_codes)
  tts_orders           (n_sampled, 12)   the randperm draw of EVERY sampled frame, EOS frame included
                                         (pass p reveals order[4p:4p+4] for the [4,4,4] schedule)
  tts_eos_frame        (1, 12)           the raw sampled codes of the end-of-audio frame (if reached)
  codec_fsq            (n_frames, 48)    FSQ latents (before quantizer.project_out)   [extra, for bisecting]
  codec_q_out          (n_frames, 256)   quantizer.project_out output                 [extra]
  codec_embed          (n_frames, 512)   from_quantizer output
  codec_upsampled      (6*n_frames, 512) nearest-exact x6 input of the decoder trunk  [extra]
  codec_layer_<i>      (6*n_frames, 512) after decoder trunk layer i
  codec_out_norm       (6*n_frames, 512) decoder trunk last_hidden_state
  codec_lin            (6*n_frames, 1282) decoder.lin output: log-magnitude | angle
  codec_audio          (1, n_samples)    LiquidCodecModel.decode audio_values (24 kHz, trimmed, / envelope)

Metadata (strings, crispasr.ref.*): text, language, voice, system_prompt, prompt_text, n_frames,
n_sampled_frames, seed, audio_temperature, audio_top_k, audio_repetition_penalty, audio_repetition_window,
maskgit_schedule, audio_eos_code, max_new_tokens, stop_reason, post_audio_text, codec_sample_rate,
self_checks, model_id / revision / commit, versions.

Usage (through the unified dumper; no input audio):

  LFM3_TTS_TEXT="The quick brown fox jumps over the lazy dog." LFM3_TTS_LANGUAGE="American English" \\
  LFM3_TTS_VOICE=female LFM3_TTS_WAV=fox.wav \\
  python tools/dump_reference.py --backend lfm3-tts --model-dir LiquidAI/LFM3-Audio-2B \\
      --max-new-tokens 256 --output lfm3-tts-fox-ref.gguf

Codec only, from given codes (a .npy / .json (n_frames, 12) array, or a ref GGUF holding tts_codes):

  python tools/reference_backends/lfm3_tts.py codec --model-dir LiquidAI/LFM3-Audio-2B \\
      --codes ref.gguf --output codec-ref.gguf [--wav out.wav]

Env vars:
  LFM3_TTS_TEXT         text to speak (required for the full dump)
  LFM3_TTS_LANGUAGE     language/locale in the system prompt (default "American English", the card's example)
  LFM3_TTS_VOICE        female | male (default female)
  LFM3_TTS_SEED         torch.manual_seed before generate (default 0)
  LFM3_TTS_TEMPERATURE  audio_temperature (default 0 = greedy; anything else makes the dump a sample)
  LFM3_TTS_TOP_K        audio_top_k (default 128, the card's; inert when greedy)
  LFM3_TTS_REP_PENALTY  audio_repetition_penalty (default 1.1)
  LFM3_TTS_REP_WINDOW   audio_repetition_window (default 4096)
  LFM3_TTS_WAV          also write the decoded 24 kHz audio as a 16-bit WAV here
  LFM3_TTS_CODES        codec-only mode inside dump_reference (path as for --codes)
  LFM3_TTS_REVISION     HF revision (default: the pinned LFM3-Audio commit; ignored for a local dir)
"""

from __future__ import annotations

try:
    from reference_backends._safe_capture import install as _install_safe_capture
except ImportError:  # run as a standalone script from this directory
    from _safe_capture import install as _install_safe_capture

import json
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Set

import numpy as np

_install_safe_capture()

MODEL_ID = "LiquidAI/LFM3-Audio-2B"
DEFAULT_REVISION = "58b8831d765fdb2e68e67595b0ff638616c7f8ce"  # same pin as reference_backends/lfm3_audio.py
DEFAULT_LANGUAGE = "American English"
DEFAULT_VOICE = "female"
CARD_MAX_NEW_TOKENS = 256
N_PASSES = 3
N_CODEC_LAYERS = 8

GEN_STAGES = (["tts_prompt_token_ids", "tts_hidden_0"]
              + [f"depth_{k}_{p}" for p in range(N_PASSES) for k in ("in", "out", "logits")]
              + ["tts_codes", "tts_orders", "tts_eos_frame"])
CODEC_STAGES = (["codec_fsq", "codec_q_out", "codec_embed", "codec_upsampled"]
                + [f"codec_layer_{i}" for i in range(N_CODEC_LAYERS)]
                + ["codec_out_norm", "codec_lin", "codec_audio"])
DEFAULT_STAGES = GEN_STAGES + CODEC_STAGES


def _np(t):
    return t.detach().float().cpu().numpy()


def _env(name, default):
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def tts_system_prompt(language: str, voice: str) -> str:
    return f"Perform TTS in {language} using a {voice} voice."


def load(model_dir, revision: Optional[str] = None, codec_only: bool = False):
    """(model or None, processor, codec): float32, eager attention, as lfm3_audio.load does."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    local = Path(str(model_dir)).is_dir()
    kw = {"trust_remote_code": True}
    if not local:
        kw["revision"] = revision or DEFAULT_REVISION
    model = None
    if not codec_only:
        model = AutoModelForMultimodalLM.from_pretrained(
            str(model_dir), dtype=torch.float32, attn_implementation="eager", **kw).eval()
    processor = AutoProcessor.from_pretrained(str(model_dir), **kw)
    codec = getattr(processor, "audio_tokenizer", None)
    if codec is None:
        raise RuntimeError("the processor holds no audio_tokenizer (LiquidCodec); TTS needs audio_tokenizer/")
    codec = codec.to(dtype=torch.float32).eval()  # bf16 checkpoint -> exact fp32 upcast
    return model, processor, codec


def load_codes(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        a = np.load(p)
    elif p.suffix == ".json":
        a = np.asarray(json.loads(p.read_text()))
    elif p.suffix == ".gguf":
        import gguf
        r = gguf.GGUFReader(str(p))
        t = next((t for t in r.tensors if t.name == "tts_codes"), None)
        if t is None:
            raise SystemExit(f"{p}: no tts_codes tensor")
        a = np.asarray(t.data).reshape(-1, 12)
    else:
        raise SystemExit(f"--codes: unsupported file type {p.suffix} (.npy, .json, .gguf)")
    a = np.asarray(a).astype(np.int64)
    if a.ndim != 2 or a.shape[1] != 12:
        raise SystemExit(f"codes must be (n_frames, 12), got {a.shape}")
    return a


def write_wav(path: str, audio: np.ndarray, sr: int) -> None:
    import wave
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767.0).round().astype("<i2").tobytes())
    print(f"  wrote {path} ({len(pcm) / sr:.2f} s @ {sr} Hz)")


# ---------------------------------------------------------------------------
# codec decode stages
# ---------------------------------------------------------------------------


def run_codec(codec, codes: np.ndarray, stages: Set[str]) -> Dict[str, object]:
    """codes (n_frames, 12) -> codec stages via hooks on LiquidCodecModel.decode (non-streaming)."""
    import torch

    want = lambda n: n in stages  # noqa: E731
    cap: Dict[str, object] = {}
    hs = []
    dec = codec.decoder
    qz = codec.quantizer
    n = int(codes.shape[0])

    def hook(name, fn):
        def h(_m, inp, out):
            if want(name) and name not in cap:
                cap[name] = fn(inp, out)
        return h

    if isinstance(qz.project_out, torch.nn.Linear):
        hs.append(qz.project_out.register_forward_hook(hook("codec_fsq", lambda i, o: _np(i[0][0]))))
        hs.append(qz.project_out.register_forward_hook(hook("codec_q_out", lambda i, o: _np(o[0]))))
    hs.append(codec.from_quantizer.register_forward_hook(hook("codec_embed", lambda i, o: _np(o[0]))))

    def lfm_pre(_m, args, kwargs):
        e = kwargs.get("inputs_embeds")
        if want("codec_upsampled") and "codec_upsampled" not in cap and e is not None:
            cap["codec_upsampled"] = _np(e[0])

    hs.append(dec.lfm.register_forward_pre_hook(lfm_pre, with_kwargs=True))
    for i, layer in enumerate(dec.lfm.layers):
        hs.append(layer.register_forward_hook(
            hook(f"codec_layer_{i}", lambda inp, o: _np((o[0] if isinstance(o, (tuple, list)) else o)[0]))))
    hs.append(dec.lfm.register_forward_hook(hook("codec_out_norm", lambda i, o: _np(o.last_hidden_state[0]))))
    hs.append(dec.lin.register_forward_hook(hook("codec_lin", lambda i, o: _np(o[0]))))
    try:
        with torch.no_grad():
            audio = codec.decode(torch.as_tensor(codes.T[None], dtype=torch.long)).audio_values
    finally:
        for h in hs:
            h.remove()
    if want("codec_audio"):
        cap["codec_audio"] = _np(audio.reshape(1, -1))

    # structural self-checks against the run's own values
    cfg = codec.config
    fs = cfg.stft_frame_stack
    checks = []

    def check(cond, msg):
        checks.append(msg)
        if not cond:
            raise RuntimeError(f"codec self-check failed: {msg}")

    n_samples = int(audio.shape[-1])
    trim = (cfg.stft_win_length - cfg.stft_hop_length) // 2
    exp_samples = (fs * n - 1) * cfg.stft_hop_length + cfg.stft_win_length - 2 * trim
    check(n_samples == exp_samples, f"samples {n_samples} == ((6n-1)*hop + win - 2*trim) {exp_samples}")
    check(n_samples == n * cfg.frame_size, f"samples {n_samples} == n_frames * {cfg.frame_size}")
    if "codec_fsq" in cap:
        levels = np.asarray(cfg.fsq_levels)
        basis = np.asarray([int(np.prod(levels[:i])) for i in range(len(levels))])
        half = levels // 2
        lat = (((codes[:, :, None] // basis) % levels - half) / half).reshape(n, -1)
        check(np.array_equal(lat.astype(np.float32), cap["codec_fsq"]),
              "codec_fsq == contract FSQ formula ((code // basis) % levels - levels//2) / (levels//2)")
    for name, rows in (("codec_embed", n), ("codec_upsampled", fs * n), ("codec_out_norm", fs * n),
                       ("codec_lin", fs * n)):
        if name in cap:
            check(cap[name].shape[0] == rows, f"{name} rows {cap[name].shape[0]} == {rows}")
    if "codec_upsampled" in cap and "codec_embed" in cap:
        check(np.array_equal(cap["codec_upsampled"], np.repeat(cap["codec_embed"], fs, axis=0)),
              f"codec_upsampled == codec_embed repeated x{fs} (nearest-exact)")
    if f"codec_layer_{N_CODEC_LAYERS - 1}" in cap and "codec_out_norm" in cap:
        check(not np.array_equal(cap[f"codec_layer_{N_CODEC_LAYERS - 1}"], cap["codec_out_norm"]),
              "codec_out_norm differs from the last layer (final norm applied)")
    check(np.isfinite(_np(audio)).all(), "codec audio finite")
    cap["_codec_checks"] = checks
    cap["_audio"] = _np(audio[0])
    return cap


# ---------------------------------------------------------------------------
# generation stages
# ---------------------------------------------------------------------------


def run_tts(model, processor, *, text: str, system_prompt: str, stages: Set[str], max_new_tokens: int,
            seed: int, temperature: float, top_k: int, rep_penalty: float, rep_window: int) -> Dict[str, object]:
    import torch

    cfg = model.config
    want = lambda n: n in stages  # noqa: E731
    dd = model.model.depth_decoder
    cap: Dict[str, object] = {}
    st = {"frame": -1, "pass": 0}
    hidden0, orders, sampled = [], [], []
    hs = []

    orig_sample = model.sample_audio_frame
    orig_randperm = torch.randperm

    def recording_randperm(*a, **k):
        r = orig_randperm(*a, **k)
        if st["in_frame"]:
            orders.append(r.detach().cpu().clone())
        return r

    def sample_audio_frame(hidden_state, *a, **k):
        st["frame"] += 1
        st["pass"] = 0
        if st["frame"] == 0:
            hidden0.append(hidden_state.detach().float().cpu().clone())
        st["in_frame"] = True
        torch.randperm = recording_randperm
        try:
            codes = orig_sample(hidden_state, *a, **k)
        finally:
            torch.randperm = orig_randperm
            st["in_frame"] = False
        sampled.append(codes.detach().cpu().clone())
        return codes

    st["in_frame"] = False
    model.sample_audio_frame = sample_audio_frame

    def trunk_pre(_m, args, kwargs):
        if st["frame"] == 0:
            e = kwargs.get("inputs_embeds")
            if e is None:
                raise RuntimeError("depth trunk called without inputs_embeds")
            if want(f"depth_in_{st['pass']}"):
                cap[f"depth_in_{st['pass']}"] = _np(e[0])

    def trunk_post(_m, _inp, out):
        if st["frame"] == 0 and want(f"depth_out_{st['pass']}"):
            cap[f"depth_out_{st['pass']}"] = _np(out.last_hidden_state[0])

    def dd_post(_m, _inp, out):
        if st["frame"] == 0:
            if want(f"depth_logits_{st['pass']}"):
                cap[f"depth_logits_{st['pass']}"] = _np(out[0])
            st["pass"] += 1

    hs.append(dd.model.register_forward_pre_hook(trunk_pre, with_kwargs=True))
    hs.append(dd.model.register_forward_hook(trunk_post))
    hs.append(dd.register_forward_hook(dd_post))

    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
        {"role": "assistant", "content": "<|audio_start|>"},
    ]
    inputs = processor.apply_chat_template(conversation, continue_final_message=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    prompt_ids = inputs["input_ids"]
    T = int(prompt_ids.shape[1])
    torch.manual_seed(seed)
    try:
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, audio_temperature=temperature,
                                 audio_top_k=top_k, audio_repetition_penalty=rep_penalty,
                                 audio_repetition_window=rep_window, return_dict_in_generate=True)
    finally:
        model.sample_audio_frame = orig_sample
        torch.randperm = orig_randperm
        for h in hs:
            h.remove()

    n_frames = int(out.audio_lengths[0])
    codes = out.audio_codes[0, :, :n_frames].T.contiguous().cpu().numpy().astype(np.int64)  # (n, 12)
    seq = out.sequences[0, T:].tolist()
    eos_code = int(cfg.audio_eos_code)
    sched = list(cfg.maskgit_schedule)
    n_cb = int(cfg.num_codebooks)
    reached_eos = bool(sampled) and bool((sampled[-1] == eos_code).any())

    res: Dict[str, object] = {}
    checks = []

    def check(cond, msg):
        checks.append(msg)
        if not cond:
            raise RuntimeError(f"self-check failed: {msg}")

    check(len(orders) == len(sampled), f"one randperm draw per sampled frame ({len(orders)} == {len(sampled)})")
    check(all(sorted(o.tolist()) == list(range(n_cb)) for o in orders), "every draw is a permutation of 0..11")
    check(len(sampled) == n_frames + (1 if reached_eos else 0),
          f"sampled frames {len(sampled)} == audio_lengths {n_frames} + EOS frame {int(reached_eos)}")
    check(np.array_equal(np.stack([s.numpy() for s in sampled[:n_frames]]).astype(np.int64), codes)
          if n_frames else True, "out.audio_codes == the frames sample_audio_frame returned")
    check(not (codes == eos_code).any(), "no EOS code inside tts_codes")
    check(int(prompt_ids[0, -1]) == int(cfg.audio_start_token_id), "prompt ends with <|audio_start|>")
    check(st["frame"] + 1 == len(sampled), "sample_audio_frame call count")
    # frame 0: the argmax of each pass's logits at its revealed codebooks is the sampled code (no history yet,
    # so the repetition penalty is inert) -- only for greedy decoding
    if temperature == 0 and sampled:
        o0, c0 = orders[0].tolist(), sampled[0].tolist()
        at = 0
        for p, k in enumerate(sched):
            lg = cap.get(f"depth_logits_{p}")
            if lg is not None:
                for j in o0[at:at + k]:
                    check(int(np.argmax(lg[j])) == c0[j], f"frame0 pass{p} cb{j}: argmax(logits) == code {c0[j]}")
            at += k
    for p in range(len(sched)):
        for kind in ("in", "out"):
            a = cap.get(f"depth_{kind}_{p}")
            if a is not None:
                check(a.shape == (n_cb, dd.hidden_size), f"depth_{kind}_{p} shape {a.shape}")
    if "depth_in_0" in cap and "depth_in_1" in cap:
        # pass 0 sees only the mask embedding; later passes add revealed code embeddings
        check(not np.array_equal(cap["depth_in_0"], cap["depth_in_1"]), "depth_in changes between passes")

    if want("tts_prompt_token_ids"):
        res["tts_prompt_token_ids"] = prompt_ids[0].numpy().astype(np.int32).reshape(1, -1)
    if want("tts_hidden_0") and hidden0:
        res["tts_hidden_0"] = hidden0[0].numpy().astype(np.float32).reshape(1, -1)
    res.update(cap)
    if want("tts_codes") and n_frames:
        res["tts_codes"] = codes.astype(np.int32)
    if want("tts_orders") and orders:
        res["tts_orders"] = np.stack([o.numpy() for o in orders]).astype(np.int32)
    if want("tts_eos_frame") and reached_eos:
        res["tts_eos_frame"] = sampled[-1].numpy().astype(np.int32).reshape(1, -1)

    rendered = processor.decode(prompt_ids[0], skip_special_tokens=False)
    contract = (f"<|startoftext|><|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{text}"
                f"<|im_end|>\n<|im_start|>assistant\n<|audio_start|>")
    post = [t for t in seq if t != int(cfg.audio_out_token_id)]
    stop = "max_new_tokens"
    if reached_eos:
        stop = "audio_eos_then_" + ("im_end" if post and post[-1] in (124900, 125014) else "max_new_tokens")
    res["_meta"] = {
        "text": text, "system_prompt": system_prompt, "prompt_text": rendered,
        "prompt_matches_contract": "yes" if rendered == contract else "NO",
        "n_frames": str(n_frames), "n_sampled_frames": str(len(sampled)), "reached_audio_eos": str(reached_eos),
        "seed": str(seed), "audio_temperature": repr(float(temperature)), "audio_top_k": str(top_k),
        "audio_repetition_penalty": repr(float(rep_penalty)), "audio_repetition_window": str(rep_window),
        "maskgit_schedule": ",".join(str(x) for x in sched), "audio_eos_code": str(eos_code),
        "max_new_tokens": str(max_new_tokens), "stop_reason": stop,
        "post_audio_text": processor.decode(post, skip_special_tokens=False),
        "n_prompt_tokens": str(T),
    }
    res["_checks"] = checks
    if rendered != contract:
        print(f"  WARNING: rendered prompt != contract prompt\n    rendered: {rendered!r}\n    contract: {contract!r}")
    print(f"  prompt tokens: {T}  frames: {n_frames} (+EOS {reached_eos})  stop: {stop}")
    return res


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------


def _finish(out: Dict[str, object], meta: Dict[str, str], checks: list) -> Dict[str, object]:
    for k, v in meta.items():
        out[k] = v  # str captures are routed to GGUF metadata by dump_reference
    out["self_checks"] = "; ".join(checks)
    print(f"  self-checks passed: {len(checks)}")
    return out


def _versions(model_dir, revision, local, commit) -> Dict[str, str]:
    import torch
    import transformers
    return {
        "model_id": MODEL_ID if not local else str(model_dir),
        "model_revision": revision if not local else "local",
        "model_commit": commit or "",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": "float32",
    }


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str], max_new_tokens: int,
         system_prompt: Optional[str] = None) -> Dict[str, object]:
    del audio  # text-to-speech: no input audio
    local = Path(str(model_dir)).is_dir()
    revision = _env("LFM3_TTS_REVISION", DEFAULT_REVISION)
    codes_path = os.environ.get("LFM3_TTS_CODES")
    wav = os.environ.get("LFM3_TTS_WAV")
    out: Dict[str, object] = {}
    checks: list = []
    meta: Dict[str, str] = {}

    if codes_path:  # codec-only
        _, _, codec = load(model_dir, revision, codec_only=True)
        codes = load_codes(codes_path)
        print(f"  codec-only: {codes.shape[0]} frames from {codes_path}")
        cap = run_codec(codec, codes, stages)
        out["tts_codes"] = codes.astype(np.int32)
        meta.update({"mode": "codec_only", "codes_source": str(codes_path), "n_frames": str(codes.shape[0])})
        commit = ""
    else:
        text = os.environ.get("LFM3_TTS_TEXT")
        if not text:
            raise SystemExit("lfm3-tts: set LFM3_TTS_TEXT (or LFM3_TTS_CODES for codec-only)")
        language = _env("LFM3_TTS_LANGUAGE", DEFAULT_LANGUAGE)
        voice = _env("LFM3_TTS_VOICE", DEFAULT_VOICE)
        if system_prompt is None:
            system_prompt = tts_system_prompt(language, voice)
        seed = int(_env("LFM3_TTS_SEED", "0"))
        temperature = float(_env("LFM3_TTS_TEMPERATURE", "0"))
        top_k = int(_env("LFM3_TTS_TOP_K", "128"))
        rep_penalty = float(_env("LFM3_TTS_REP_PENALTY", "1.1"))
        rep_window = int(_env("LFM3_TTS_REP_WINDOW", "4096"))
        print(f"  model: {model_dir}  revision: {'(local dir)' if local else revision}")
        print(f"  system prompt: {system_prompt!r}  text: {text!r}")
        print(f"  audio_temperature={temperature} top_k={top_k} rep_penalty={rep_penalty} window={rep_window} "
              f"seed={seed} max_new_tokens={max_new_tokens}")
        model, processor, codec = load(model_dir, revision)
        commit = getattr(model.config, "_commit_hash", None) or ""
        if not local and commit and commit != revision:
            raise RuntimeError(f"loaded commit {commit} != requested revision {revision}")
        res = run_tts(model, processor, text=text, system_prompt=system_prompt, stages=set(stages) | {"tts_codes"},
                      max_new_tokens=max_new_tokens, seed=seed, temperature=temperature, top_k=top_k,
                      rep_penalty=rep_penalty, rep_window=rep_window)
        meta.update(res.pop("_meta"))
        meta.update({"mode": "tts", "language": language, "voice": voice})
        checks += res.pop("_checks")
        del model
        codes = res.get("tts_codes")
        if codes is None:
            raise RuntimeError("no speech frames generated; nothing to decode")
        out.update({k: v for k, v in res.items() if k in stages})
        cap = run_codec(codec, np.asarray(codes, dtype=np.int64), stages)
    checks += cap.pop("_codec_checks")
    audio_out = cap.pop("_audio")
    out.update(cap)
    sr = int(codec.config.sampling_rate)
    meta.update({"codec_sample_rate": str(sr), "n_audio_samples": str(len(audio_out)),
                 "codec_config_json": codec.config.to_json_string(use_diff=False)})
    meta.update(_versions(model_dir, revision, local, commit))
    if wav:
        write_wav(wav, audio_out, sr)
    print(f"  audio: {len(audio_out)} samples ({len(audio_out) / sr:.2f} s), peak {np.abs(audio_out).max():.3f}")
    return _finish(out, meta, checks)


def main(argv=None) -> int:
    """Standalone codec-only dump: python tools/reference_backends/lfm3_tts.py codec ..."""
    import argparse

    ap = argparse.ArgumentParser(description="LiquidCodec decode reference from given codes")
    ap.add_argument("mode", choices=["codec"])
    ap.add_argument("--model-dir", required=True, help="LFM3-Audio/Omni snapshot dir or HF id (needs audio_tokenizer/)")
    ap.add_argument("--codes", required=True, help=".npy/.json (n_frames, 12) or a ref GGUF with tts_codes")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--wav", default=None)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import dump_reference as dr

    os.environ["LFM3_TTS_CODES"] = args.codes
    if args.wav:
        os.environ["LFM3_TTS_WAV"] = args.wav
    caps = dump(model_dir=args.model_dir, audio=np.empty(0, np.float32), stages=set(CODEC_STAGES),
                max_new_tokens=0)
    meta = {"backend": "lfm3-tts"}
    for k in list(caps):
        if isinstance(caps[k], str):
            meta[k] = caps.pop(k)
    dr.write_gguf_archive(caps, meta, args.output)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
