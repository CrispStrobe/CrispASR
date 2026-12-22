"""LFM3-Omni-2B (#743) reference dump backend — the real upstream HF pipeline.

LiquidAI/LFM3-Omni-2B carries the LFM3-Audio speech encoder, audio projector
and backbone (docs/lfm3-audio/PLAN.md, "LFM3-Omni-2B") plus a vision tower
that ASR never touches. This backend runs the Omni checkpoint through its own
`trust_remote_code` classes (`Lfm3OmniForConditionalGeneration`,
`Lfm3OmniProcessor`) with the Omni model card's ASR recipe, verbatim:

  conversation = [{"role": "system", "content": "Perform ASR in English."},
                  {"role": "user", "content": [{"type": "audio", "audio": pcm}]}]
  inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                         tokenize=True, return_dict=True, return_tensors="pt")
  outputs = model.generate(**inputs, max_new_tokens=1024, generation_mode="text")
  text = processor.decode(outputs.sequences[0, T_prompt:...], skip_special_tokens=True)

The processor wraps the audio placeholders in <|vision_start|>..<|vision_end|>
and the chat template ends the prompt with an empty <think></think>; both
land in `prompt_token_ids` exactly as the model sees them. Text mode
suppresses the four placeholders (audio, audio_out, image, video) and both
speech-mode markers. Stages, hooks and self-checks are those of
reference_backends/lfm3_audio.py (same module names in the Omni model).

Usage:

  python tools/dump_reference.py --backend lfm3-omni \\
      --model-dir LiquidAI/LFM3-Omni-2B --audio samples/jfk.wav \\
      --system-prompt "Perform ASR in English." --max-new-tokens 1024 \\
      --output lfm3-omni-jfk-ref.gguf

Env vars:
  LFM3_OMNI_REVISION       HF revision (default: the pinned commit below; ignored for a local dir)
  LFM3_OMNI_SYSTEM_PROMPT  system prompt when --system-prompt is not given
"""

from __future__ import annotations

try:
    from reference_backends import lfm3_audio as _a
except ImportError:  # run as a standalone script from this directory
    import lfm3_audio as _a

import os
from pathlib import Path
from typing import Dict, Optional, Set

import numpy as np

MODEL_ID = "LiquidAI/LFM3-Omni-2B"
# Pinned upstream revision (HF commit of LiquidAI/LFM3-Omni-2B, read 2026-12-22).
DEFAULT_REVISION = "481be81f08f3a8f6bec402b3f413a8f07fa9f660"
DEFAULT_SYSTEM_PROMPT = "Perform ASR in English."
# The Omni card's ASR call: generate(**inputs, max_new_tokens=1024, generation_mode="text").
GENERATE_KWARGS = {"generation_mode": "text"}

N_ENC_LAYERS = _a.N_ENC_LAYERS
N_LLM_LAYERS = _a.N_LLM_LAYERS
TOKEN_STAGES = _a.TOKEN_STAGES
DEFAULT_STAGES = _a.DEFAULT_STAGES
contracted_stages = _a.contracted_stages


def suppress_ids(cfg) -> list:
    """generate(generation_mode="text"): `_placeholder_token_ids` (audio, audio_out, image, video) + the
    mixed and audio start markers (modeling_lfm3_omni.py `_generate`, `text_only_suppress`)."""
    return [int(cfg.audio_token_id), int(cfg.audio_out_token_id), int(cfg.image_token_id),
            int(cfg.video_token_id), int(cfg.mixed_start_token_id), int(cfg.audio_start_token_id)]


def _check_omni_prompt(out: Dict[str, object], cfg, tokenizer) -> None:
    """The Omni ASR prompt shape: media span around the audio run, empty think block at the end."""
    ids = out["prompt_token_ids"].reshape(-1).tolist()
    a = [i for i, t in enumerate(ids) if t == cfg.audio_token_id]
    vs, ve = tokenizer.convert_tokens_to_ids("<|vision_start|>"), tokenizer.convert_tokens_to_ids("<|vision_end|>")
    th = [tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>")]
    ok = (a and a == list(range(a[0], a[-1] + 1)) and ids[a[0] - 1] == vs and ids[a[-1] + 1] == ve
          and ids[-2:] == th)
    if not ok:
        raise RuntimeError(f"self-check failed: Omni prompt shape (span {vs}/{ve}, think {th}) not found in "
                           f"{ids[:20]}...{ids[-8:]}")
    out["self_checks"] += (f"; Omni prompt: <|audio|>x{len(a)} wrapped in {vs}/{ve}, ends with {th}")


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str], max_new_tokens: int,
         system_prompt: Optional[str] = None) -> Dict[str, object]:
    import torch
    import transformers

    if system_prompt is None:
        system_prompt = os.environ.get("LFM3_OMNI_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT)
    local = Path(str(model_dir)).is_dir()
    revision = os.environ.get("LFM3_OMNI_REVISION", DEFAULT_REVISION)
    print(f"  model: {model_dir}  revision: {'(local dir)' if local else revision}")
    print(f"  system prompt: {system_prompt!r}  max_new_tokens: {max_new_tokens}  generate: {GENERATE_KWARGS}")
    model, processor = _a.load(model_dir, revision)
    if type(model).__name__ != "Lfm3OmniForConditionalGeneration":
        raise RuntimeError(f"expected Lfm3OmniForConditionalGeneration, loaded {type(model).__name__}")
    print(f"  attention: {_a._attn_impls(model)}")
    commit = getattr(model.config, "_commit_hash", None) or ""
    if not local and commit and commit != revision:
        raise RuntimeError(f"loaded commit {commit} != requested revision {revision}")

    want = set(stages) | {"prompt_token_ids"}  # the prompt-shape check needs the ids
    out = _a.run(model, processor, audio, system_prompt=system_prompt, stages=want,
                 max_new_tokens=max_new_tokens, generate_kwargs=GENERATE_KWARGS, suppress_fn=suppress_ids)
    _check_omni_prompt(out, model.config, processor.tokenizer)
    if "prompt_token_ids" not in stages:
        out.pop("prompt_token_ids")
    out.update({
        "model_id": MODEL_ID if not local else str(model_dir),
        "model_revision": revision if not local else "local",
        "model_commit": commit,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": "float32",
        "model_config_json": model.config.to_json_string(use_diff=False),
    })
    return out
