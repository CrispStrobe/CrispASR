#!/usr/bin/env python3
"""
Step 4 numerical parity harness for ACE-Step 1.5 Turbo (`ACE-Step/Ace-Step1.5`, MIT).

Pinned upstream reference:
  - Repo:    ACE-Step/Ace-Step1.5
  - Commit:  19671f406d603126926c1b7e2adc169acbcade22
  - License: MIT

Modes:
  1. `--mode dump-vae`: runs `diffusers.AutoencoderOobleck` on a deterministic
     seeded `[1, 64, n_frames]` latent tensor in FP32 and writes:
       - `latents.f32` (channel-first `[64, n_frames]` float32)
       - `ref_audio.f32` (interleaved stereo `[n_frames * 1920, 2]` float32)
       - `meta.json` (commit, shapes, timing, RSS, RMS/peak)
  2. `--mode compare`: compares `ref_audio.f32` against CrispASR's decoded
     `crispasr_audio.f32` and reports cosine similarity, max abs diff, MAE,
     and pass/fail against the F16 parity gate (`cosine >= 0.9995`, `max_abs <= 1e-2`).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

PINNED_REPO = "ACE-Step/Ace-Step1.5"
PINNED_COMMIT = "19671f406d603126926c1b7e2adc169acbcade22"


def compute_parity_metrics(ref: np.ndarray, hyp: np.ndarray) -> dict[str, float]:
    if ref.shape != hyp.shape:
        raise ValueError(f"Shape mismatch: ref={ref.shape} vs hyp={hyp.shape}")
    r = ref.astype(np.float64).ravel()
    h = hyp.astype(np.float64).ravel()
    diff = np.abs(r - h)
    denom = float(np.linalg.norm(r) * np.linalg.norm(h))
    cosine = float(np.dot(r, h) / denom) if denom > 0.0 else 0.0
    return {
        "n_samples": float(r.size),
        "cosine": cosine,
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "mae": float(np.mean(diff)) if diff.size else 0.0,
        "ref_rms": float(np.sqrt(np.mean(r * r))) if r.size else 0.0,
        "hyp_rms": float(np.sqrt(np.mean(h * h))) if h.size else 0.0,
    }


def dump_vae_reference(snapshot_dir: Path, out_dir: Path, n_frames: int, seed: int) -> int:
    try:
        import torch
        from diffusers import AutoencoderOobleck
    except ImportError as e:
        print(f"ERROR: dump-vae requires torch + diffusers installed: {e}", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    vae_dir = snapshot_dir / "vae" if (snapshot_dir / "vae").is_dir() else snapshot_dir

    t0 = time.perf_counter()
    vae = AutoencoderOobleck.from_pretrained(str(vae_dir), torch_dtype=torch.float32)
    vae.eval()

    rng = np.random.default_rng(seed)
    lat = rng.normal(0.0, 0.5, size=(64, n_frames)).astype(np.float32)
    lat.tofile(out_dir / "latents.f32")

    with torch.no_grad():
        inp = torch.from_numpy(lat).unsqueeze(0)  # [1, 64, n_frames]
        audio = vae.decode(inp).sample.squeeze(0).cpu().numpy()  # [2, T_out]

    interleaved = np.ascontiguousarray(audio.T, dtype="<f4")  # [T_out, 2]
    interleaved.tofile(out_dir / "ref_audio.f32")
    elapsed_s = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)

    meta = {
        "repo": PINNED_REPO,
        "commit": PINNED_COMMIT,
        "license": "MIT",
        "n_frames": n_frames,
        "seed": seed,
        "audio_shape": list(interleaved.shape),
        "elapsed_s": round(elapsed_s, 3),
        "peak_rss_mb": round(rss_mb, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


def compare_files(ref_path: Path, hyp_path: Path, min_cosine: float, max_abs_thr: float) -> int:
    ref = np.fromfile(ref_path, dtype="<f4")
    hyp = np.fromfile(hyp_path, dtype="<f4")
    m = compute_parity_metrics(ref, hyp)
    ok = (m["cosine"] >= min_cosine) and (m["max_abs"] <= max_abs_thr)
    m["pass"] = ok
    print(json.dumps(m, indent=2))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ACE-Step 1.5 Turbo F16 parity harness (MIT).")
    ap.add_argument("--mode", choices=["dump-vae", "compare"], required=True)
    ap.add_argument("--snapshot", type=Path, help="Local ACE-Step 1.5 snapshot directory (for dump-vae)")
    ap.add_argument("--out-dir", type=Path, help="Output directory for reference dumps")
    ap.add_argument("--n-frames", type=int, default=25, help="Number of 25 Hz latent frames (default: 25 = 1.0 s)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref", type=Path, help="Reference float32 audio file (for compare)")
    ap.add_argument("--hyp", type=Path, help="CrispASR float32 audio file (for compare)")
    ap.add_argument("--min-cosine", type=float, default=0.9995)
    ap.add_argument("--max-abs", type=float, default=1e-2)
    args = ap.parse_args(argv)

    if args.mode == "dump-vae":
        if not args.snapshot or not args.out_dir:
            ap.error("--snapshot and --out-dir are required for dump-vae")
        return dump_vae_reference(args.snapshot, args.out_dir, args.n_frames, args.seed)
    if not args.ref or not args.hyp:
        ap.error("--ref and --hyp are required for compare")
    return compare_files(args.ref, args.hyp, args.min_cosine, args.max_abs)


if __name__ == "__main__":
    raise SystemExit(main())
