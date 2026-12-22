"""LFM3-Audio (#743) reference dump backend — the real upstream HF pipeline.

Runs LiquidAI/LFM3-Audio-2B through its own `trust_remote_code` classes
(`Lfm3AudioForConditionalGeneration`, `Lfm3AudioProcessor`) exactly as the
model card's ASR recipe does, and captures every stage of the crispasr-diff
contract in `src/lfm3_audio.h` with forward hooks on the real modules:

  conversation = [{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": [{"type": "audio", "audio": pcm}]}]
  inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                         tokenize=True, return_dict=True, return_tensors="pt")
  out = model.generate(**inputs, max_new_tokens=N, suppress_mixed=True,
                       suppress_audio_out=True, return_dict_in_generate=True)
  text = processor.decode(out.sequences[0, T_prompt:], skip_special_tokens=True)

The model is loaded float32 with attn_implementation="eager" (HARD RULE 13:
the blueprint is the code that runs in production, not a re-implementation).

Stages (row-major (rows, cols), batch dim dropped; GGUF ne[] is the reverse):

  mel                 (T_mel, 128)      processor input_features[0].T (time-major)
  enc_downsample      (T_enc, 768)      audio_encoder.downsample output, transposed
  enc_layer_<i>       (T_enc, 768)      after encoder LFM2 layer i
  enc_out             (T_enc, 768)      encoder output (after embedding_norm)
  proj_out            (T_enc, 2048)     audio_projector output (the audio embeds)
  llm_input_embeds    (T_prompt, 2048)  inputs_embeds entering the backbone, PREFILL
  llm_layer_<i>       (T_prompt, 2048)  after backbone layer i, PREFILL
  llm_out_norm        (T_prompt, 2048)  backbone last_hidden_state, PREFILL
  llm_logits_last     (1, V)            lm_head on the last prefill position (raw,
                                        before the -inf suppression generate applies)
  prompt_token_ids    (1, T_prompt)     I32
  generated_token_ids (1, n_generated)  I32, greedy, the stop token excluded
  generated_text      metadata string   decode(skip_special_tokens=True)

The decode steps re-enter the backbone, its layers and lm_head; every hook
keeps only the first (prefill) call. The integer sequences are stored as I32;
crispasr_diff::Ref::get_f32 promotes I32 to float, which is the form the C
callback (lfm3_audio_stage_cb) delivers them in.

Usage:

  python tools/dump_reference.py --backend lfm3-audio \\
      --model-dir LiquidAI/LFM3-Audio-2B --audio samples/jfk.wav \\
      --system-prompt "Perform ASR in English." --max-new-tokens 1024 \\
      --output lfm3-audio-jfk-ref.gguf

Env vars:
  LFM3_AUDIO_REVISION       HF revision to load (default: the pinned commit below;
                            ignored for a local --model-dir)
  LFM3_AUDIO_SYSTEM_PROMPT  system prompt when --system-prompt is not given
                            (default "Perform ASR in English.")
"""

from __future__ import annotations

try:
    from reference_backends._safe_capture import install as _install_safe_capture
except ImportError:  # run as a standalone script from this directory
    from _safe_capture import install as _install_safe_capture

import os
from pathlib import Path
from typing import Dict, Optional, Set

import numpy as np

_install_safe_capture()

MODEL_ID = "LiquidAI/LFM3-Audio-2B"
# Pinned upstream revision (HF commit of LiquidAI/LFM3-Audio-2B, 2026-12-03).
DEFAULT_REVISION = "58b8831d765fdb2e68e67595b0ff638616c7f8ce"
DEFAULT_SYSTEM_PROMPT = "Perform ASR in English."

N_ENC_LAYERS = 17
N_LLM_LAYERS = 24

TOKEN_STAGES = ["prompt_token_ids", "generated_token_ids"]
DEFAULT_STAGES = (
    ["mel", "enc_downsample"]
    + [f"enc_layer_{i}" for i in range(N_ENC_LAYERS)]
    + ["enc_out", "proj_out", "llm_input_embeds"]
    + [f"llm_layer_{i}" for i in range(N_LLM_LAYERS)]
    + ["llm_out_norm", "llm_logits_last"]
    + TOKEN_STAGES
    + ["generated_text"]
)


def contracted_stages(n_enc_layers: int, n_llm_layers: int) -> list:
    """Stage names a model with these layer counts must produce (smoke tests use small counts)."""
    return (["mel", "enc_downsample"] + [f"enc_layer_{i}" for i in range(n_enc_layers)]
            + ["enc_out", "proj_out", "llm_input_embeds"] + [f"llm_layer_{i}" for i in range(n_llm_layers)]
            + ["llm_out_norm", "llm_logits_last"] + TOKEN_STAGES)


def load(model_dir, revision: Optional[str] = None):
    """Load the upstream model + processor exactly as the model card does, float32 / eager attention."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    local = Path(str(model_dir)).is_dir()
    kw = {"trust_remote_code": True}
    if not local:
        kw["revision"] = revision or DEFAULT_REVISION
    model = AutoModelForMultimodalLM.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager", **kw).eval()
    processor = AutoProcessor.from_pretrained(str(model_dir), **kw)
    return model, processor


def _first(output):
    """Hidden state from a module output: a Tensor, a tuple/list, or a ModelOutput."""
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def _np(t):
    # .numpy() is patched by _safe_capture to return an owned copy (and to
    # record a snapshot for the post-run aliasing report).
    return t.detach().float().cpu().numpy()


def _attn_impls(model) -> str:
    cfg = model.config
    seen = {
        "text": getattr(cfg.text_config, "_attn_implementation", None),
        "encoder": getattr(cfg.audio_encoder_config.text_config, "_attn_implementation", None),
        "encoder_module": getattr(model.model.audio_encoder.lfm.config, "_attn_implementation", None),
    }
    return ",".join(f"{k}={v}" for k, v in seen.items())


# The model card's generate() kwargs for ASR. LFM3-Omni overrides them with its own card's
# recipe (tools/reference_backends/lfm3_omni.py).
GENERATE_KWARGS = {"suppress_mixed": True, "suppress_audio_out": True}


def suppress_ids(cfg) -> list:
    """The token ids generate() sets to -inf for this recipe (LFM3-Audio: placeholders + both mode markers)."""
    return [int(cfg.audio_token_id), int(cfg.audio_out_token_id),
            int(cfg.mixed_start_token_id), int(cfg.audio_start_token_id)]


def run(model, processor, audio: np.ndarray, *, system_prompt: str, stages: Set[str],
        max_new_tokens: int, generate_kwargs: Optional[dict] = None,
        suppress_fn=None) -> Dict[str, object]:
    """Run the model card's ASR recipe on `audio` with prefill-only hooks; return stage captures."""
    import torch

    generate_kwargs = dict(GENERATE_KWARGS if generate_kwargs is None else generate_kwargs)
    suppress_fn = suppress_fn or suppress_ids

    cfg = model.config
    lm = model.model.language_model
    enc = model.model.audio_encoder
    want = lambda name: name in stages  # noqa: E731
    cap: Dict[str, object] = {}
    state = {"lm_calls": 0, "lm_done": False, "lm_head_calls": 0, "enc_calls": 0, "ds_calls": 0}
    handles = []

    # --- encoder side: runs once, inside the prefill; still guard to the first call ---
    def ds_pre(_m, args):
        state["ds_calls"] += 1
        if state["ds_calls"] == 1:
            cap["_ds_input"] = _np(args[0][0])  # (128, T_mel) as the encoder sees it

    def ds_hook(_m, _inp, out):
        if state["ds_calls"] == 1 and want("enc_downsample"):
            cap["enc_downsample"] = _np(out[0].transpose(0, 1))  # (768, T_enc) -> (T_enc, 768)

    handles.append(enc.downsample.register_forward_pre_hook(ds_pre))
    handles.append(enc.downsample.register_forward_hook(ds_hook))

    def enc_pre(_m, _args):
        state["enc_calls"] += 1

    def enc_layer_hook(name):
        def hook(_m, _inp, out):
            if state["enc_calls"] == 1 and want(name):
                cap[name] = _np(_first(out)[0])
        return hook

    def enc_out_hook(_m, _inp, out):
        if state["enc_calls"] == 1 and want("enc_out"):
            cap["enc_out"] = _np(_first(out)[0])

    handles.append(enc.lfm.register_forward_pre_hook(enc_pre))
    for i, layer in enumerate(enc.lfm.layers):
        handles.append(layer.register_forward_hook(enc_layer_hook(f"enc_layer_{i}")))
    handles.append(enc.lfm.register_forward_hook(enc_out_hook))

    def proj_hook(_m, _inp, out):
        if "proj_out" not in cap and want("proj_out"):
            o = out if out.dim() == 2 else out[0]
            cap["proj_out"] = _np(o)  # (num_audio_tokens, 2048): valid tokens of all clips

    handles.append(model.model.audio_projector.register_forward_hook(proj_hook))

    # --- backbone: the first language_model call is the prefill; decode steps follow ---
    def lm_pre(_m, args, kwargs):
        state["lm_calls"] += 1
        if state["lm_calls"] == 1 and want("llm_input_embeds"):
            e = kwargs.get("inputs_embeds")
            if e is None:
                raise RuntimeError("prefill reached the language model without inputs_embeds")
            cap["llm_input_embeds"] = _np(e[0])

    def lm_post(_m, _inp, out):
        if state["lm_calls"] == 1:
            if want("llm_out_norm"):
                cap["llm_out_norm"] = _np(_first(out)[0])
            state["lm_done"] = True

    def llm_layer_hook(name):
        def hook(_m, _inp, out):
            if state["lm_calls"] == 1 and not state["lm_done"] and want(name):
                cap[name] = _np(_first(out)[0])
        return hook

    handles.append(lm.register_forward_pre_hook(lm_pre, with_kwargs=True))
    for i, layer in enumerate(lm.layers):
        handles.append(layer.register_forward_hook(llm_layer_hook(f"llm_layer_{i}")))
    handles.append(lm.register_forward_hook(lm_post))

    # generate() applies lm_head to the last prefill hidden state before the
    # first decode step: its first call IS the prefill last-position logits.
    def head_hook(_m, _inp, out):
        state["lm_head_calls"] += 1
        if state["lm_head_calls"] == 1 and want("llm_logits_last"):
            cap["llm_logits_last"] = _np(out.reshape(1, -1))

    handles.append(model.lm_head.register_forward_hook(head_hook))

    # --- the model card's ASR recipe, verbatim apart from the in-memory clip ---
    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "audio", "audio": np.ascontiguousarray(audio, dtype=np.float32)}]},
    ]
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    prompt_ids = inputs["input_ids"]
    T_prompt = int(prompt_ids.shape[1])
    feats = inputs["input_features"]
    T_mel = int(inputs["feature_attention_mask"][0].sum())
    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                return_dict_in_generate=True,
                **generate_kwargs,
            )
    finally:
        for h in handles:
            h.remove()

    seq = outputs.sequences[0, T_prompt:]
    text = processor.decode(seq, skip_special_tokens=True)
    text_raw = processor.decode(seq, skip_special_tokens=False)
    gen = [int(t) for t in seq.tolist()]
    del outputs

    eos = cfg.text_config.eos_token_id
    gc_eos = model.generation_config.eos_token_id
    eos_ids = list(gc_eos if isinstance(gc_eos, (list, tuple)) else [gc_eos]) if gc_eos is not None else \
        list(eos if isinstance(eos, (list, tuple)) else [eos])
    stop_ids = set(eos_ids) | {int(cfg.text_end_token_id)}
    stop_reason = "max_new_tokens"
    if gen and gen[-1] in stop_ids:
        stop_reason = f"stop_token_{gen[-1]}"
        gen = gen[:-1]
    suppress = suppress_fn(cfg)

    # --- assemble + self-check (structural, against the run's own values) ---
    out: Dict[str, object] = {}
    mel = feats[0, :, :T_mel].transpose(0, 1).contiguous()
    if want("mel"):
        out["mel"] = _np(mel)
    ds_in = cap.pop("_ds_input", None)
    if ds_in is None or not np.array_equal(ds_in[:, :T_mel].T, _np(mel)):
        raise RuntimeError("the mel the encoder consumed differs from the processor's input_features")
    for k, v in cap.items():
        out[k] = v
    if want("prompt_token_ids"):
        out["prompt_token_ids"] = prompt_ids[0].numpy().astype(np.int32).reshape(1, -1)
    if want("generated_token_ids"):
        if gen:
            out["generated_token_ids"] = np.asarray(gen, dtype=np.int32).reshape(1, -1)
        else:
            print("  WARNING: no tokens generated before the stop token; generated_token_ids omitted")

    ids = prompt_ids[0].tolist()
    n_audio = sum(1 for t in ids if t == cfg.audio_token_id)
    T_enc = -(-T_mel // 8)
    checks = []

    def check(cond, msg):
        checks.append(msg)
        if not cond:
            raise RuntimeError(f"self-check failed: {msg}")

    check(n_audio == T_enc, f"audio placeholders {n_audio} == ceil(T_mel/8) {T_enc}")
    for name in ("enc_downsample", "enc_out", "proj_out"):
        if name in out:
            check(out[name].shape[0] == T_enc, f"{name} rows {out[name].shape[0]} == T_enc {T_enc}")
    for name, a in out.items():
        if name.startswith(("llm_layer_", "llm_input_embeds", "llm_out_norm")):
            check(a.shape[0] == T_prompt, f"{name} rows {a.shape[0]} == T_prompt {T_prompt} (prefill-only capture)")
    if "llm_input_embeds" in out and "proj_out" in out:
        mask = np.asarray(ids) == cfg.audio_token_id
        check(np.array_equal(out["llm_input_embeds"][mask], out["proj_out"]),
              "llm_input_embeds at <|audio|> positions == proj_out (masked_scatter splice)")
    if "llm_logits_last" in out and gen:
        lg = out["llm_logits_last"][0].astype(np.float64).copy()
        lg[suppress] = -np.inf
        check(int(np.argmax(lg)) == gen[0], f"argmax(suppressed prefill logits) {int(np.argmax(lg))} == first token {gen[0]}")
    check(state["lm_calls"] >= 1 and state["enc_calls"] == 1 and state["ds_calls"] == 1,
          f"call counts lm={state['lm_calls']} enc={state['enc_calls']} ds={state['ds_calls']}")

    def compact(s):
        tok = processor.audio_token
        n = s.count(tok)
        return s.replace(tok * n, f"{tok}x{n}", 1) if n else s

    out["generated_text"] = text
    out.update({
        "system_prompt": system_prompt,
        "generated_text_raw": text_raw,
        "prompt_text": compact(processor.decode(prompt_ids[0], skip_special_tokens=False)),
        "stop_reason": stop_reason,
        "n_prompt_tokens": str(T_prompt),
        "n_generated_tokens": str(len(gen)),
        "n_mel_frames": str(T_mel),
        "n_audio_tokens": str(n_audio),
        "max_new_tokens": str(max_new_tokens),
        "eos_token_ids": ",".join(str(i) for i in sorted(stop_ids)),
        "suppress_token_ids": ",".join(str(i) for i in suppress),
        "generate_kwargs": ",".join(f"{k}={v}" for k, v in sorted(generate_kwargs.items())),
        "attn_implementation": _attn_impls(model),
        "self_checks": "; ".join(checks),
        "lm_forward_calls": str(state["lm_calls"]),
    })
    print(f"  prompt tokens: {T_prompt}  (audio placeholders {n_audio}, T_mel {T_mel})")
    print(f"  generated tokens: {len(gen)}  stop: {stop_reason}")
    print(f"  transcript: {text!r}")
    print(f"  self-checks passed: {len(checks)}")
    return out


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str], max_new_tokens: int,
         system_prompt: Optional[str] = None) -> Dict[str, object]:
    import torch
    import transformers

    if system_prompt is None:
        system_prompt = os.environ.get("LFM3_AUDIO_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)
    local = Path(str(model_dir)).is_dir()
    revision = os.environ.get("LFM3_AUDIO_REVISION", DEFAULT_REVISION)
    print(f"  model: {model_dir}  revision: {'(local dir)' if local else revision}")
    print(f"  system prompt: {system_prompt!r}  max_new_tokens: {max_new_tokens}")
    model, processor = load(model_dir, revision)
    print(f"  attention: {_attn_impls(model)}")
    commit = getattr(model.config, "_commit_hash", None) or ""
    if not local and commit and commit != revision:
        raise RuntimeError(f"loaded commit {commit} != requested revision {revision}")

    out = run(model, processor, audio, system_prompt=system_prompt, stages=stages, max_new_tokens=max_new_tokens)
    out.update({
        "model_id": MODEL_ID if not local else str(model_dir),
        "model_revision": revision if not local else "local",
        "model_commit": commit,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": "float32",
        # the exact config the run used (the tiny parity fixture needs it; small for the real model too)
        "model_config_json": model.config.to_json_string(use_diff=False),
    })
    return out
