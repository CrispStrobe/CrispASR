"""dots-studio/dots.scribe-mini reference dump via native transformers.

dots.scribe-mini is a Qwen3-ASR-1.7B fine-tune shipped in the `thinker.*`
layout. This follows the published inference recipe (the Hugging Face Space
hugging-apps/dots-scribe-mini, app.py): the flat config of
Qwen/Qwen3-ASR-1.7B-hf with an 81 920-token context and an untied lm_head, the
"TM2S" prompt with a bare integer every 2 s between the audio placeholders, and
greedy decoding under TextGuard + an XGrammar compact-JSON grammar.

The prompt text, the marker layout, the schema and TextGuard are imported from
upstream's own `dots_scribe` package, not copied, so this stays a reference:

  DOTS_SCRIBE_PKG=<dir containing dots_scribe/>   (required; e.g. a download of
                                                   the Space)
  DOTS_SCRIBE_CONFIG=<dir or repo id>             (default Qwen/Qwen3-ASR-1.7B-hf)
  DOTS_SCRIBE_DTYPE=float32|bfloat16              (default float32)

Needs transformers >= 5 with Qwen3ASRForConditionalGeneration, and xgrammar for
the decode. Pass --max-new-tokens 22000 to decode a whole answer; upstream's
stop ids end it.
"""

from __future__ import annotations

import json
import os
import sys
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Dict, Set

import numpy as np

DEFAULT_STAGES = [
    "raw_audio",
    "mel_spectrogram",
    "encoder_output",
    "trace_input_ids",
    "trace_first_logits",
    "generated_text",
]

AUDIO_PAD = "<|audio_pad|>"
STOP_IDS = [151643, 151645]
KEY_MAP = {
    r"^thinker\.audio_tower\.proj1\.": "model.multi_modal_projector.linear_1.",
    r"^thinker\.audio_tower\.proj2\.": "model.multi_modal_projector.linear_2.",
    r"^thinker\.audio_tower\.": "model.audio_tower.",
    r"^thinker\.model\.": "model.language_model.",
    r"^thinker\.lm_head\.": "lm_head.",
}


def _audio_span(frames: int) -> tuple[str, int]:
    """app.py's audio_span()."""
    seconds, tail = divmod(frames, 100)
    slots = 13 * seconds + (tail + 7) // 8
    step = Decimal(frames) / 100 / slots
    parts, previous = [], 0
    for second in range(0, seconds + 1, 2):
        index = int((Decimal(second) / step).to_integral_value(rounding=ROUND_CEILING))
        if index >= slots:
            break
        parts.extend([AUDIO_PAD * (index - previous), str(second)])
        previous = index
    parts.append(AUDIO_PAD * (slots - previous))
    return "".join(parts), slots


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str], max_new_tokens: int = 22000) -> Dict[str, np.ndarray]:
    import torch
    from transformers import (AutoConfig, AutoTokenizer, LogitsProcessorList, Qwen3ASRForConditionalGeneration,
                              WhisperFeatureExtractor)

    pkg = os.environ.get("DOTS_SCRIBE_PKG")
    if not pkg:
        raise SystemExit("set DOTS_SCRIBE_PKG to the directory that contains upstream's dots_scribe/ package")
    sys.path.insert(0, pkg)
    from dots_scribe.mini_decoding import _SCHEMA, TextGuard
    from dots_scribe.prompts import load_prompts

    dtype = getattr(torch, os.environ.get("DOTS_SCRIBE_DTYPE", "float32"))
    config = AutoConfig.from_pretrained(os.environ.get("DOTS_SCRIBE_CONFIG", "Qwen/Qwen3-ASR-1.7B-hf"))
    config.text_config.max_position_embeddings = 81920
    config.tie_word_embeddings = False
    config.text_config.tie_word_embeddings = False
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        str(model_dir), config=config, key_mapping=KEY_MAP, dtype=dtype, attn_implementation="sdpa",
        use_safetensors=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    extractor = WhisperFeatureExtractor.from_pretrained(str(model_dir))

    out: Dict[str, np.ndarray] = {}
    if "raw_audio" in stages:
        out["raw_audio"] = audio.astype(np.float32)

    feats = extractor(audio, sampling_rate=16000, padding="longest", truncation=False, return_attention_mask=True,
                      return_tensors="pt")
    mel, mask = feats.input_features, feats.attention_mask
    frames = int(mask.sum())
    if "mel_spectrogram" in stages:
        out["mel_spectrogram"] = mel[:, :, :frames].float().numpy()
    pad = (-mel.shape[-1]) % 100  # the encoder wants whole 100-frame chunks; masked, so no extra audio tokens
    mel = torch.nn.functional.pad(mel, (0, pad)).to(dtype)
    mask = torch.nn.functional.pad(mask, (0, pad))

    span, slots = _audio_span(frames)
    system, user = load_prompts()
    prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
              f"<|im_start|>user\n<|audio_start|>{span}<|audio_end|>{user}<|im_end|>\n"
              "<|im_start|>assistant\n")
    enc_in = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    ids = enc_in.input_ids
    assert int((ids == config.audio_token_id).sum()) == slots
    out["trace_input_ids"] = ids[0].numpy().astype(np.float32)
    print(f"  {frames} mel frames, {slots} audio slots, {ids.shape[1]} prompt tokens")

    with torch.no_grad():
        if "encoder_output" in stages:
            enc = model.model.get_audio_features(input_features=mel, input_features_mask=mask).pooler_output
            out["encoder_output"] = enc.float().numpy()
        inputs = dict(input_ids=ids, attention_mask=enc_in.attention_mask, input_features=mel,
                      input_features_mask=mask)
        if "trace_first_logits" in stages:
            last = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
            out["trace_first_logits"] = last.float().numpy()
            print(f"  first argmax {int(last.argmax())}")
        if "generated_text" in stages:
            import xgrammar as xgr
            info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=config.text_config.vocab_size,
                                                      stop_token_ids=STOP_IDS)
            grammar = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(_SCHEMA), any_whitespace=False,
                                                                    separators=(",", ":"))
            gen = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=STOP_IDS[0],
                eos_token_id=STOP_IDS,
                logits_processor=LogitsProcessorList([TextGuard(tokenizer), xgr.contrib.hf.LogitsProcessor(grammar)]))
            new = gen[0, ids.shape[1]:].tolist()
            if new and new[-1] in STOP_IDS:
                new = new[:-1]
            else:
                print("  warning: hit --max-new-tokens before the answer was closed")
            text = tokenizer.decode(new)
            print(f"  raw: {text}")
            out["generated_text"] = text
            out["trace_generated_ids"] = np.asarray(new, dtype=np.float32)
    return out
