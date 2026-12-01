"""Reference backend for IFM/Jais-ASR (crispasr-diff, issue #614).

Runs the checkpoint's own code (trust_remote_code: modeling_jais_asr.py and
processing_jais_asr.py) — the same processor, chat template and generate()
the model card uses — and captures:

  mel_spectrogram       (n_mels, T_mel)   processor input_features, one clip
  encoder_output        (T_enc, 2048)     audio_tower last_hidden_state
  adapter_output        (T_enc, 2560)     embed_audio (projector) output
  prefill_logits_step0  (vocab,)          lm_head on the last prompt position
  generated_text        str               raw decode, decision tag included,
                                          with the checkpoint's generation_config
                                          (greedy, repetition_penalty 1.05)

The audio tower and projector run in float32; the 3.7B LM in bfloat16 (its
checkpoint dtype) so the whole model fits a 16 GB runner.

`model_dir` is a local snapshot or `IFM/Jais-ASR`; pin JAIS_ASR_REVISION.
"""

import os
from pathlib import Path
from typing import Dict, Set

import numpy as np

DEFAULT_STAGES = ["mel_spectrogram", "encoder_output", "adapter_output", "prefill_logits_step0", "generated_text"]


def dump(*, model_dir: Path, audio: np.ndarray, stages: Set[str], max_new_tokens: int) -> Dict[str, np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    rev = os.environ.get("JAIS_ASR_REVISION")
    kw = {"trust_remote_code": True}
    if rev:
        kw["revision"] = rev
    processor = AutoProcessor.from_pretrained(str(model_dir), **kw)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                 **kw).eval()
    model.model.audio_tower.float()
    model.model.embed_audio.float()
    # CUDA when present and supported by the installed torch (sm_70+; Kaggle's
    # torch dropped sm_60, so a P100 stays on CPU).
    dev = "cpu"
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7:
        dev = "cuda"
        model.to(dev)
    print(f"  reference device: {dev}")

    prompt = processor.tokenizer.apply_chat_template([{"role": "user", "content": [{"type": "audio"}]}],
                                                     tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt], audio=[audio.astype(np.float32)], sampling_rate=16000,
                       return_tensors="pt").to(dev)
    print(f"  prompt ids: {inputs['input_ids'].shape[1]}, mel: {tuple(inputs['input_features'].shape)}")

    out: Dict[str, np.ndarray] = {}
    caps = {}
    hooks = [
        model.model.audio_tower.register_forward_hook(
            lambda m, i, o: caps.__setitem__("encoder_output", o.last_hidden_state.detach().float().clone())),
        model.model.embed_audio.register_forward_hook(
            lambda m, i, o: caps.__setitem__("adapter_output", o.detach().float().clone())),
    ]
    with torch.inference_mode():
        fwd = model(**inputs, use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    if "mel_spectrogram" in stages:
        out["mel_spectrogram"] = inputs["input_features"][0].float().cpu().numpy()
    for k in ("encoder_output", "adapter_output"):
        if k in stages and k in caps:
            out[k] = caps[k].cpu().numpy()
    if "prefill_logits_step0" in stages:
        out["prefill_logits_step0"] = fwd.logits[0, -1].float().cpu().numpy()
        am = int(fwd.logits[0, -1].argmax())
        print(f"  ref first-token argmax = {am} ({processor.tokenizer.convert_ids_to_tokens(am)!r})")
    if "generated_text" in stages:
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=max_new_tokens or 256)
        new = gen[0, inputs["input_ids"].shape[1]:]
        out["generated_text"] = processor.tokenizer.decode(new, skip_special_tokens=True)
        print(f"  reference raw: {out['generated_text']!r}")
    return out
