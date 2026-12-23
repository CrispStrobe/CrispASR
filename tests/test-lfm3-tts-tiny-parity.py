#!/usr/bin/env python3
"""Weight-free end-to-end parity test of LFM3-Audio speech output (#743 TTS).

Builds a tiny random-init `Lfm3AudioForConditionalGeneration` (tests/test-lfm3-audio-refdump-smoke.py
`build_tiny`, upstream remote code at the pinned revision) and a random-init `LiquidCodecModel` at the
released codec configuration (its sizes are fixed by `LiquidCodecConfig.lfm_config()`), saved as
`audio_tokenizer/` next to the real tokenizer / chat template / processor config. Then:

  1. tools/dump_reference.py --backend lfm3-tts: the card's TTS recipe through the upstream processor,
     generate() (greedy speech codes, penalty 1.1 / window 4096, reveal orders recorded) and codec.decode;
  2. tools/reference_backends/lfm3_tts.py codec --codes <ref>: the standalone codec dump must reproduce
     the full dump's codec stages bit for bit;
  3. models/convert-lfm3-audio-to-gguf.py --dtype f32 and models/convert-liquid-codec-to-gguf.py --dtype f32;
  4. crispasr-diff lfm3-tts <tiny.gguf> <ref.gguf> <codec.gguf>: zero FAIL rows; tts_codes exact
     (pass 1, forced reveal orders) and every codec stage judged in pass 2.

Needs network for the remote code / tokenizer (no model weights) and transformers>=5.20.2:

  ~/venvs/lfm3-omni-743/bin/python tests/test-lfm3-tts-tiny-parity.py --work <scratch> \\
      --diff <build>/bin/crispasr-diff [--snapshot <dir with the upstream code/tokenizer files>]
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

_spec = importlib.util.spec_from_file_location("lfm3_smoke", ROOT / "tests" / "test-lfm3-audio-refdump-smoke.py")
_smoke = importlib.util.module_from_spec(_spec)
sys.modules["lfm3_smoke"] = _smoke
_spec.loader.exec_module(_smoke)

ROW = re.compile(r"^\[(PASS|FAIL|SKIP)\]\s+(\S+)", re.M)
TEXT = "The quick brown fox."


def build_codec(tiny: Path, src: Path) -> int:
    """Random-init LiquidCodecModel (released config) saved as tiny/audio_tokenizer; processor config restored."""
    import torch
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    shutil.copy(src / "processor_config.json", tiny / "processor_config.json")  # build_tiny dropped the codec
    cls = get_class_from_dynamic_module("modeling_liquid_codec.LiquidCodecModel", str(tiny))
    cfg_cls = get_class_from_dynamic_module("configuration_liquid_codec.LiquidCodecConfig", str(tiny))
    released = json.loads((src / "audio_tokenizer" / "config.json").read_text())
    cfg = cfg_cls(**{k: v for k, v in released.items() if k in cfg_cls.__dataclass_fields__ and k != "dtype"})
    torch.manual_seed(0)
    codec = cls(cfg).eval()
    g = torch.Generator().manual_seed(4321)
    with torch.no_grad():
        for name, p in codec.named_parameters():
            if p.ndim == 1:
                base = torch.zeros_like(p) if name.endswith("bias") else torch.ones_like(p)
                p.copy_(base + torch.randn(p.shape, generator=g) * (0.02 if name.endswith("bias") else 0.1))
            elif p.ndim >= 3 and p.shape[-1] > 1:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2)
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
    out = tiny / "audio_tokenizer"
    codec.save_pretrained(str(out))
    again = cls.from_pretrained(str(out), dtype=torch.float32)
    ref = dict(codec.named_parameters())
    for name, p in again.named_parameters():
        if not torch.equal(p, ref[name]):
            raise SystemExit(f"reloaded codec differs at {name}")
    return sum(p.numel() for p in codec.parameters())


def run(cmd, env=None, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], text=True, capture_output=True, env=env, cwd=cwd)
    print(r.stdout[-12000:])
    if r.returncode != 0:
        print(r.stderr[-6000:])
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--diff", type=Path, required=True, help="crispasr-diff binary")
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=6, help="max_new_tokens (speech frames) of the tiny run")
    a = ap.parse_args()

    import gguf
    import numpy as np

    a.work.mkdir(parents=True, exist_ok=True)
    src = _smoke.fetch(a.snapshot, a.work)
    if not (src / "audio_tokenizer" / "config.json").exists():
        from huggingface_hub import hf_hub_download
        (src / "audio_tokenizer").mkdir(exist_ok=True)
        shutil.copy(hf_hub_download(_smoke.MODEL_ID, "audio_tokenizer/config.json", revision=_smoke.DEFAULT_REVISION),
                    src / "audio_tokenizer" / "config.json")
    tiny = a.work / "tiny-lfm3-tts"
    info = _smoke.build_tiny(src, tiny)
    n_codec = build_codec(tiny, src)
    print(f"tiny LM {info['params']} params, codec {n_codec} params (random init)")

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", LFM3_TTS_TEXT=TEXT, LFM3_TTS_LANGUAGE="American English",
               LFM3_TTS_VOICE="female", LFM3_TTS_WAV=str(a.work / "tiny-ref.wav"))
    ref = a.work / "tiny-tts-ref.gguf"
    r = run([sys.executable, ROOT / "tools" / "dump_reference.py", "--backend", "lfm3-tts", "--model-dir", tiny,
             "--max-new-tokens", a.frames, "--output", ref], env=env)
    if r.returncode != 0:
        return 1

    rd = gguf.GGUFReader(str(ref))
    t = {x.name: np.asarray(x.data) for x in rd.tensors}
    md = {f.name.split("crispasr.ref.", 1)[-1]: bytes(f.parts[f.data[0]]).decode() for f in rd.fields.values()
          if f.name.startswith("crispasr.ref.") and f.types and f.types[0] == gguf.GGUFValueType.STRING}
    print({k: md[k] for k in ("mode", "n_frames", "n_sampled_frames", "stop_reason", "prompt_matches_contract",
                              "system_prompt") if k in md})
    stages = [f"depth_{k}_{p}" for p in range(3) for k in ("in", "out", "logits")] + [
        "tts_prompt_token_ids", "tts_hidden_0", "tts_codes", "tts_orders", "codec_embed", "codec_out_norm",
        "codec_lin", "codec_audio"] + [f"codec_layer_{i}" for i in range(8)]
    missing = [s for s in stages if s not in t]
    if missing:
        print(f"FAIL: reference lacks {missing}")
        return 1
    if md.get("prompt_matches_contract") != "yes":
        print("FAIL: the processor's prompt is not the contract prompt")
        return 1

    # standalone codec dump from the reference's codes must reproduce the codec stages exactly
    cref = a.work / "tiny-codec-only.gguf"
    r = run([sys.executable, ROOT / "tools" / "reference_backends" / "lfm3_tts.py", "codec", "--model-dir", tiny,
             "--codes", ref, "--output", cref], env=dict(env, LFM3_TTS_WAV=""))
    if r.returncode != 0:
        return 1
    tc = {x.name: np.asarray(x.data) for x in gguf.GGUFReader(str(cref)).tensors}
    for s in [s for s in stages if s.startswith("codec_")]:
        if not np.array_equal(tc[s], t[s]):
            print(f"FAIL: standalone codec stage {s} differs from the full dump")
            return 1
    print("ok  standalone codec dump == full dump codec stages (bit-exact)")

    model_gguf, codec_gguf = a.work / "tiny-lfm3-tts-f32.gguf", a.work / "tiny-liquid-codec-f32.gguf"
    for stale in (model_gguf, codec_gguf):  # the converters refuse to overwrite
        if stale.exists():
            stale.unlink()
    conv_env = dict(env, OMP_NUM_THREADS="1")
    for cmd in ([sys.executable, ROOT / "models" / "convert-lfm3-audio-to-gguf.py", "--input", tiny, "--output",
                 model_gguf, "--dtype", "f32"],
                [sys.executable, ROOT / "models" / "convert-liquid-codec-to-gguf.py", "--input", tiny, "--output",
                 codec_gguf, "--dtype", "f32"]):
        if run(cmd, env=conv_env).returncode != 0:
            return 1

    r = run([a.diff, "lfm3-tts", model_gguf, ref, codec_gguf], env=dict(env, CRISPASR_LFM3_TTS_DIFF_WAV=str(
        a.work / "tiny-mine")))
    rows = ROW.findall(r.stdout)
    fails = [n for s, n in rows if s == "FAIL"]
    passed = {n for s, n in rows if s == "PASS"}
    need = {"tts_prompt_token_ids", "tts_hidden_0", "tts_codes", "codec_audio", "codec_embed"}
    print(f"crispasr-diff lfm3-tts: {len(passed)} PASS rows, {len(fails)} FAIL {fails}")
    if fails or not need <= passed or r.returncode != 0:
        print(f"FAIL: need {sorted(need - passed)} PASS and no FAIL (rc {r.returncode})")
        return 1
    print("tiny lfm3-tts parity PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
