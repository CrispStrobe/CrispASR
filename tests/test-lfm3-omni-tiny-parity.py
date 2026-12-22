#!/usr/bin/env python3
"""Weight-free end-to-end parity test of LFM3-Omni-2B support (#743).

Builds a tiny random-init `Lfm3OmniForConditionalGeneration` (vision tower
included, so the converter's vision skip is exercised) from a shrunken copy of
the upstream config.json with the upstream remote code (pinned revision), and
saves it next to the real tokenizer, chat template and processor config. Then:

  1. tools/dump_reference.py --backend lfm3-omni (Omni's own processor +
     generate(generation_mode="text"), fp32, eager) on a short clip;
  2. models/convert-lfm3-audio-to-gguf.py --dtype f32 on the saved snapshot
     (must skip exactly the vision tensors and record source_model_type);
  3. crispasr-diff lfm3-audio <tiny.gguf> <ref.gguf> <clip>: every stage must
     pass, prompt_token_ids and generated_token_ids exactly (the prompt is
     Omni's: media span around the audio run, empty think block at the end).

Needs network for the remote code / tokenizer (no model weights) and
transformers>=5.20.2 + torchvision (the Omni processor imports them):

  ~/venvs/lfm3-ref/bin/python tests/test-lfm3-omni-tiny-parity.py \\
      --work <scratch dir> --diff <build>/bin/crispasr-diff
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from reference_backends.lfm3_omni import DEFAULT_REVISION, MODEL_ID  # noqa: E402

_spec = importlib.util.spec_from_file_location("lfm3_smoke", ROOT / "tests" / "test-lfm3-audio-refdump-smoke.py")
_smoke = importlib.util.module_from_spec(_spec)
sys.modules["lfm3_smoke"] = _smoke
_spec.loader.exec_module(_smoke)

CODE_AND_TOKENIZER = [
    "configuration_lfm3.py", "configuration_lfm3_omni.py", "configuration_lfm3_vl.py",
    "configuration_liquid_codec.py", "modeling_lfm3.py", "modeling_lfm3_omni.py", "modeling_lfm3_vl.py",
    "modeling_liquid_codec.py", "lfm3_conv.py", "processing_lfm3_omni.py", "processing_lfm3_vl.py",
    "feature_extraction_lfm3_omni.py", "image_processing_lfm3_vl.py", "video_processing_lfm3_vl.py",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json",
    "video_preprocessor_config.json", "generation_config.json", "config.json",
]
ENC_LAYERS, LLM_LAYERS = _smoke.ENC_LAYERS, _smoke.LLM_LAYERS
ENC_HIDDEN, LLM_HIDDEN, ENC_WINDOW, LLM_WINDOW = (_smoke.ENC_HIDDEN, _smoke.LLM_HIDDEN, _smoke.ENC_WINDOW,
                                                  _smoke.LLM_WINDOW)
ROW = re.compile(r"^\[(PASS|FAIL|ERR |SKIP)\]\s+(\S+)\s*(.*)$", re.M)


def shrink(cfg: dict) -> dict:
    enc = cfg["audio_encoder_config"]
    enc.update(conv_channels=16, hidden_size=ENC_HIDDEN, sliding_window=ENC_WINDOW)
    enc["text_config"].update(hidden_size=ENC_HIDDEN, intermediate_size=128, num_hidden_layers=len(ENC_LAYERS),
                              layer_types=ENC_LAYERS, num_attention_heads=4, num_key_value_heads=2)
    cfg["text_config"].update(hidden_size=LLM_HIDDEN, intermediate_size=128, num_hidden_layers=len(LLM_LAYERS),
                              layer_types=LLM_LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                              sliding_window=LLM_WINDOW)
    assert enc["text_config"]["conv_L_cache"] == 3 and cfg["text_config"]["conv_L_cache"] == 7
    assert cfg["text_config"]["use_sandwich_norm"] is True
    assert cfg["text_config"]["rope_parameters"]["full_attention"]["partial_rotary_factor"] == 0.5
    assert enc["num_mel_bins"] == 128
    cfg["depth_config"].update(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                               layer_types=["full_attention"], num_attention_heads=2, num_key_value_heads=1,
                               head_dim=16)
    cfg["vision_config"].update(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                layer_types=["conv", "full_attention"], num_attention_heads=2, num_key_value_heads=1)
    cfg["projector_hidden_size"] = 64
    return cfg


def fetch(dest: Path) -> Path:
    from huggingface_hub import hf_hub_download
    src = dest / "upstream-omni"
    src.mkdir(parents=True, exist_ok=True)
    for f in CODE_AND_TOKENIZER:
        if not (src / f).exists():
            shutil.copy(hf_hub_download(MODEL_ID, f, revision=DEFAULT_REVISION), src / f)
    return src


def build_tiny(src: Path, tiny: Path) -> dict:
    import torch
    from transformers import AutoConfig, AutoModelForMultimodalLM

    if tiny.exists():
        shutil.rmtree(tiny)
    tiny.mkdir(parents=True)
    for f in CODE_AND_TOKENIZER:
        if f != "config.json":
            shutil.copy(src / f, tiny / f)
    pc = json.loads((src / "processor_config.json").read_text())
    pc.pop("audio_tokenizer_subfolder", None)  # no codec: ASR never touches it
    (tiny / "processor_config.json").write_text(json.dumps(pc, indent=2))
    (tiny / "config.json").write_text(json.dumps(shrink(json.loads((src / "config.json").read_text())), indent=2))

    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(str(tiny), trust_remote_code=True)
    model = AutoModelForMultimodalLM.from_config(cfg, trust_remote_code=True)
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():  # same re-initialisation as the LFM3-Audio smoke test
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
    model.save_pretrained(str(tiny))
    for f in CODE_AND_TOKENIZER:
        if f.endswith(".py") and not (tiny / f).exists():
            shutil.copy(src / f, tiny / f)
    again = AutoModelForMultimodalLM.from_pretrained(str(tiny), trust_remote_code=True, dtype=torch.float32)
    ref = dict(model.named_parameters())
    for name, p in again.named_parameters():
        if not torch.equal(p, ref[name]):
            raise SystemExit(f"reloaded tiny model differs at {name}")
    from safetensors import safe_open
    with safe_open(str(tiny / "model.safetensors"), framework="pt") as f:
        keys = list(f.keys())
    return {"params": sum(p.numel() for p in model.parameters()), "keys": len(keys),
            "vision_keys": sum(k.startswith(("model.vision_tower.", "model.multi_modal_projector.")) for k in keys)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True, help="scratch dir (not /tmp on the shared VPS)")
    ap.add_argument("--diff", type=Path, required=True, help="crispasr-diff binary")
    ap.add_argument("--audio", type=Path, default=ROOT / "samples" / "jfk.wav")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--reuse", action="store_true", help="reuse <work>/tiny-* from a previous run (diff only)")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    fails = []

    tiny = a.work / "tiny-lfm3-omni"
    if a.reuse:
        return diff_only(a, tiny, fails)
    info = build_tiny(fetch(a.work), tiny)
    (a.work / "tiny-info.json").write_text(json.dumps(info))
    print(f"tiny Omni: {info}", flush=True)
    wav = a.work / "clip.wav"
    _smoke.crop_wav(a.audio, wav, a.seconds)

    ref = a.work / "tiny-omni-ref.gguf"
    ref.unlink(missing_ok=True)
    cmd = [sys.executable, str(ROOT / "tools" / "dump_reference.py"), "--backend", "lfm3-omni", "--model-dir",
           str(tiny), "--audio", str(wav), "--output", str(ref), "--system-prompt", "Perform ASR in English.",
           "--max-new-tokens", str(a.max_new_tokens)]
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, capture_output=True)
    print(r.stdout[-3000:])
    if r.returncode != 0:
        print(r.stderr[-6000:])
        raise SystemExit(f"dump_reference.py failed rc={r.returncode}")

    gg = a.work / "tiny-omni-f32.gguf"
    gg.unlink(missing_ok=True)
    cmd = [sys.executable, str(ROOT / "models" / "convert-lfm3-audio-to-gguf.py"), "--input", str(tiny),
           "--output", str(gg), "--dtype", "f32"]
    print("+", " ".join(cmd), flush=True)
    c = subprocess.run(cmd, text=True, capture_output=True)
    print(c.stdout[-2000:], c.stderr[-2000:])
    if c.returncode != 0:
        raise SystemExit(f"converter failed rc={c.returncode}")
    m = re.search(r"LFM3-Omni: (\d+) vision tensors not written", c.stdout)
    if not m or int(m.group(1)) != info["vision_keys"]:
        fails.append(f"converter vision skip {m.group(1) if m else None} != checkpoint vision keys "
                     f"{info['vision_keys']}")

    if not a.diff.exists():
        print(f"{a.diff} not built yet: rerun with --reuse for the diff")
        return 1 if fails else 0
    return diff_only(a, tiny, fails)


def diff_only(a, tiny: Path, fails: list) -> int:
    info = json.loads((a.work / "tiny-info.json").read_text())
    wav, ref, gg = a.work / "clip.wav", a.work / "tiny-omni-ref.gguf", a.work / "tiny-omni-f32.gguf"
    cmd = [str(a.diff), "lfm3-audio", str(gg), str(ref), str(wav)]
    print("+", " ".join(cmd), flush=True)
    d = subprocess.run(cmd, text=True, capture_output=True, env={**os.environ, "CRISPASR_DIFF_NO_GPU": "1"})
    print(d.stdout[-8000:], d.stderr[-2000:])
    rows = {st: s.strip() for s, st, _ in ROW.findall(d.stdout)}
    need = (["mel", "enc_downsample", "enc_out", "proj_out", "llm_input_embeds", "llm_out_norm", "llm_logits_last",
             "prompt_token_ids", "generated_token_ids"] + [f"enc_layer_{i}" for i in range(len(ENC_LAYERS))]
            + [f"llm_layer_{i}" for i in range(len(LLM_LAYERS))])
    missing = [s for s in need if s not in rows]
    bad = {s: v for s, v in rows.items() if v != "PASS"}
    if d.returncode != 0 or missing or bad:
        fails.append(f"crispasr-diff rc={d.returncode} missing={missing} not-pass={bad}")
    if fails:
        print("FAIL:\n  " + "\n  ".join(fails))
        return 1
    print(f"PASS: {len(rows)} diff rows pass (prompt_token_ids and generated_token_ids exact); "
          f"converter skipped {info['vision_keys']} vision tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
