#!/usr/bin/env python3
"""Tiny-Voca TTS reference dumper and parity checker.

The reference is the PyTorch checkpoint of
oddadmix/tiny-voca-arabic-code-switching (Apache-2.0), run with the model's own
code (code/tiny_voca/*.py from the Hugging Face repo). The front end needs
dizione (DIZIONE_DATA=phonemizer) and catt-tashkeel for unvowelled Arabic; the
speech model itself only needs torch.

  # 1. dump the reference stages + audio (noise pinned, seed 0)
  python tools/reference_backends/tiny_voca_tts.py dump \
      --checkpoint tiny-voca-arabic-code-switching.pt \
      --code code --dizione-data phonemizer \
      --text "أرسلت لك الـ link على الـ email." --voice arcs_female --out ref_dump

  # 2. run the C++ runtime with the same tokens, noise and dump directory
  CRISPASR_TINY_VOCA_NOISE_FILE=ref_dump/noise.f32 \
  CRISPASR_TINY_VOCA_DUMP=cpp_dump \
  crispasr --backend tiny-voca -m tiny-voca.gguf --tts-phonemes "..."  # or the ids API
  # (tools/validation uses tiny_voca_synthesize_ids with ref_dump/ids.i64)

  # 3. compare
  python tools/reference_backends/tiny_voca_tts.py compare --ref ref_dump --cpp cpp_dump \
      --cpp-audio out.f32

Stage files (raw little-endian float32 unless noted): audio.f32, noise.f32,
hidden.f32 [N,192], prosody.f32 [T,3], acoustic.f32 [T,192], voicing.f32 [T],
wave.f32, durations.i64, ids.i64, stress.i64, info.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def load_reference(code_dir: Path, checkpoint: Path, dizione_data: Path):
    os.environ.setdefault("DIZIONE_DATA", str(dizione_data))
    sys.path.insert(0, str(code_dir))
    import torch
    from tiny_voca.infer import load_model

    return torch, load_model(str(checkpoint))


def dump(args):
    torch, model = load_reference(Path(args.code), Path(args.checkpoint), Path(args.dizione_data))
    from tiny_voca import text as tvtext

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    phones = tvtext.phonemize(args.text)
    tok = torch.tensor([phones.ids])
    stress = torch.tensor([phones.stress])
    speaker = torch.tensor([model.config.speakers.index(args.voice)])
    lengths = torch.tensor([len(phones)])
    with torch.inference_mode():
        hidden, mask = model.encode(tok, stress, lengths, speaker)
        durations = model.predict_durations(hidden, mask, tok, args.speed)
        frames, frame_mask, frame_lengths = model.expand(hidden, durations, mask, speaker)
        prosody_hidden, prosody = model.predict_prosody(frames, frame_mask)
        ends = durations.cumsum(1)
        frame = torch.arange(frames.shape[1])[None].expand(len(lengths), -1).contiguous()
        owner = torch.searchsorted(ends, frame, right=True).clamp(max=tok.shape[1] - 1)
        vowel = model.vowel_tokens[tok].gather(1, owner) & frame_mask
        prosody = torch.cat(
            (
                prosody[..., :1],
                torch.where(vowel, prosody[..., 1].clamp_min(2.0), prosody[..., 1])[..., None],
                prosody[..., 2:],
            ),
            dim=-1,
        )
        voicing = torch.sigmoid(prosody[..., 1].float())
        voicing = torch.where(vowel, torch.ones_like(voicing), voicing)
        prosody_w = model.widen_pitch(prosody, frame_mask, args.pitch_range)
        acoustic = model.decode(prosody_hidden, model.hard_prosody(prosody_w), frame_mask)
        n = int(frame_lengths[0]) * model.config.hop
        noise = torch.randn(n, generator=torch.Generator().manual_seed(args.seed))
        pitch = prosody_w[..., 0] + args.pitch_shift
        f0 = (model.config.pitch_reference_hz * torch.exp(pitch.float())).clamp(
            model.config.f0_min, model.config.f0_max
        )
        wave = model.vocoder(acoustic, f0, frame_lengths, noise=noise[None], voicing=voicing)
        audio = wave[0, :n]
    (out / "info.json").write_text(
        json.dumps(
            {
                "text": args.text,
                "voice": args.voice,
                "symbols": list(phones.symbols),
                "ids": list(phones.ids),
                "stress": list(phones.stress),
                "durations": durations[0].tolist(),
                "frames": int(frame_lengths[0]),
                "samples": n,
                "seed": args.seed,
                "speed": args.speed,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    for name, arr in (
        ("durations.i64", np.asarray(durations[0].tolist(), dtype=np.int64)),
        ("ids.i64", np.asarray(phones.ids, dtype=np.int64)),
        ("stress.i64", np.asarray(phones.stress, dtype=np.int64)),
        ("audio.f32", audio.numpy().astype(np.float32)),
        ("noise.f32", np.asarray(noise.numpy(), dtype=np.float32)),
        ("hidden.f32", hidden[0].numpy().astype(np.float32)),
        ("prosody.f32", prosody[0].numpy().astype(np.float32)),
        ("acoustic.f32", acoustic[0].numpy().astype(np.float32)),
        ("voicing.f32", np.asarray(voicing[0].numpy(), dtype=np.float32)),
    ):
        arr.tofile(out / name)
    print(f"dumped {out}: {n} samples ({n / model.config.sample_rate:.2f} s), {int(frame_lengths[0])} frames")


def _load(path: Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).astype(np.float64)


def _report(name: str, ref: np.ndarray, got: np.ndarray, cos_min: float) -> bool:
    ref = ref.ravel()
    got = got.ravel()
    if ref.shape != got.shape:
        print(f"[FAIL] {name:10s} shape ref={ref.shape} cpp={got.shape}")
        return False
    cos = float((ref * got).sum() / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    max_abs = float(np.abs(ref - got).max()) if ref.size else 0.0
    ok = cos >= cos_min
    print(f"[{'PASS' if ok else 'FAIL'}] {name:10s} n={ref.size:7d} cos={cos:.8f} max_abs={max_abs:.3g}")
    return ok


def compare(args):
    ref = Path(args.ref)
    cpp = Path(args.cpp)
    ok = True
    info = json.loads((ref / "info.json").read_text(encoding="utf-8"))
    for name in ("hidden", "prosody", "acoustic", "voicing"):
        rp, cp = ref / f"{name}.f32", cpp / f"{name}.f32"
        if cp.exists():
            ok = _report(name, _load(rp), _load(cp), args.cos_min) and ok
        else:
            print(f"[SKIP] {name:10s} (no {cp})")
    if args.cpp_audio:
        ok = _report("audio", _load(ref / "audio.f32"), _load(Path(args.cpp_audio)), args.audio_cos_min) and ok
    print(f"reference frames={info['frames']} samples={info['samples']} voice={info['voice']}")
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--checkpoint", required=True, type=Path)
    d.add_argument("--code", required=True, type=Path, help="the HF repo's code/ directory")
    d.add_argument("--dizione-data", required=True, type=Path, help="the HF repo's phonemizer/ directory")
    d.add_argument("--text", required=True)
    d.add_argument("--voice", default="arcs_male")
    d.add_argument("--speed", type=float, default=1.0)
    d.add_argument("--pitch-shift", type=float, default=0.0)
    d.add_argument("--pitch-range", type=float, default=1.0)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--out", required=True, type=Path)
    d.set_defaults(func=dump)
    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True, type=Path)
    c.add_argument("--cpp", required=True, type=Path, help="CRISPASR_TINY_VOCA_DUMP directory")
    c.add_argument("--cpp-audio", type=Path)
    c.add_argument("--cos-min", type=float, default=0.9999)
    c.add_argument("--audio-cos-min", type=float, default=0.9999)
    c.set_defaults(func=compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
