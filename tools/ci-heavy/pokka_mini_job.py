#!/usr/bin/env python3
"""Pokka TTS Mini, stage 1 (English): GGUF conversion + blueprint references + ASR of the blueprint audio.

Steps (each artifact is published / saved the moment it exists):

  1. Snapshot bgub/pokka at the pinned revision (pokka-mini-pytorch, pokka-vocos, pokka-mini-q8, frontend,
     voices); every LFS file is checked against the sha256 HF reports (x-linked sha) before use.
  2. models/convert-pokka-to-gguf.py --self-test on the local snapshot, then --dtype f32 and f16
     -> HEAVY_OUT/gguf/pokka-mini-{f32,f16}.gguf (kernel output only: no model-repo upload in stage 1).
  3. Blueprint references: tools/dump_reference.py --backend pokka (the pocket-tts fork's FlowLMModel,
     strict-loaded; per-frame noise recorded; Vocos stages) for each SENTENCES row ->
     pokka-mini/<stem>/ref.gguf, uploaded to cstr/crispasr-regression-fixtures with --publish
     (anonymous readback + sha256), plus the blueprint WAV (kernel output).
     The dump also self-checks: Prefix-LM rows independent of the causal tail, Vocos offline == streaming,
     and a temp=0 cross-check against the shipped Rust runtime (pokka-mini-q8 bundle, pokka-tts 1.0.5).
  4. ASR of the blueprint WAVs (whisper-large-v3-turbo via transformers, CPU): does the blueprint speak?

  python tools/ci-heavy/pokka_mini_job.py [--publish] [--skip-convert] [--skip-asr]
Env: HEAVY_OUT, HEAVY_SCRATCH, HF_TOKEN (write access to cstr/crispasr-regression-fixtures for --publish).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rumble2_validate import run, sha256  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HF_REPO = "bgub/pokka"
HF_REVISION = "b446ce463298e0b45565b8885c6ab5d74b5e141e"   # == models/convert-pokka-to-gguf.py
FORK_URL = "https://github.com/bgub/pocket-tts.git"
FORK_COMMIT = "4f01b623583599d0575e4257b3b76f743edf4c76"   # == tools/reference_backends/pokka.py
POKKA_TTS = "pokka-tts==1.0.5"
FIXTURES = "cstr/crispasr-regression-fixtures"
WHISPER = "openai/whisper-large-v3-turbo"
# (stem, text, voice, variety). One sentence each (a single split_text_for_tts chunk).
SENTENCES = [
    ("fox-en-us-f", "The quick brown fox jumps over the lazy dog.", "en-us-f", ""),  # CLI default: no variety
    ("readme-en-gb-m", "In 2026, lightweight speech models can finally run locally at real-time speed.",
     "en-gb-m", "en-GB"),
    ("heteronym-en-us-m", "Dr. Chen read the report at 3:45 PM and will read it again tomorrow.",
     "en-us-m", "en-US"),
]
PATTERNS = ["pokka-mini-pytorch/*", "pokka-vocos/*", "pokka-mini-q8/*", "pokka-mini-q8/voices/*",
            "pokka-mini-q8/voices/presets/*", "pokka-mini-q8/assets/*", "frontend/*", "frontend/assets/*",
            "voices/ATTRIBUTION.md", "LICENSE"]
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "pokka-mini-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "pokka-mini-scratch"))


def save(res):
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def norm_words(s):
    s = unicodedata.normalize("NFKC", s).casefold()
    return "".join(c if not unicodedata.category(c).startswith("P") or c == "'" else " " for c in s).split()


def wer(ref, hyp):
    a, b = norm_words(ref), norm_words(hyp)
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(b)] / max(1, len(a))


def readback(repo, name, expected, repo_type="model"):
    import hashlib

    import requests
    from huggingface_hub import hf_hub_url
    s = requests.Session()
    s.trust_env = False
    r = s.get(hf_hub_url(repo, name, repo_type=repo_type), stream=True, timeout=600)
    if r.status_code != 200:
        raise SystemExit(f"anonymous readback {repo}/{name}: HTTP {r.status_code}")
    h = hashlib.sha256()
    for b in r.iter_content(1 << 20):
        h.update(b)
    if h.hexdigest() != expected:
        raise SystemExit(f"anonymous readback {repo}/{name}: sha {h.hexdigest()} != {expected}")


def snapshot(res) -> Path:
    from huggingface_hub import HfApi, snapshot_download
    root = Path(snapshot_download(HF_REPO, revision=HF_REVISION, allow_patterns=PATTERNS,
                                  local_dir=str(SCR / "bgub-pokka")))
    info = HfApi().model_info(HF_REPO, revision=HF_REVISION, files_metadata=True)
    checked = {}
    for s in info.siblings:
        lfs = getattr(s, "lfs", None)
        p = root / s.rfilename
        if lfs is None or not p.is_file():
            continue
        want = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
        got = sha256(p)
        if got != want:
            raise SystemExit(f"checkpoint sha256 mismatch {s.rfilename}: {got} != {want}")
        checked[s.rfilename] = got
    if not any(k.endswith("pokka-mini-pytorch/model.safetensors") for k in checked):
        raise SystemExit("snapshot lacks pokka-mini-pytorch/model.safetensors")
    res["snapshot"] = {"repo": HF_REPO, "revision": HF_REVISION, "lfs_sha256_verified": checked}
    print(f"snapshot ok: {len(checked)} LFS files sha256-verified", flush=True)
    return root


def fork() -> Path:
    d = SCR / "pocket-tts-fork"
    if not d.exists():
        run(["git", "clone", "-q", "-b", "pokka", FORK_URL, str(d)])
    run(["git", "-C", str(d), "checkout", "-q", FORK_COMMIT])
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != FORK_COMMIT:
        raise SystemExit(f"fork HEAD {head} != {FORK_COMMIT}")
    return d


def convert(root, res):
    conv = ROOT / "models" / "convert-pokka-to-gguf.py"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
           "TMPDIR": str(SCR)}
    run([sys.executable, conv, "--model-dir", root, "--variant", "mini", "--self-test"], log=OUT / "convert-selftest.log",
        env=env)
    gdir = OUT / "gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    res["gguf"] = {}
    for dt in ("f32", "f16"):
        out = gdir / f"pokka-mini-{dt}.gguf"
        t0 = time.time()
        run([sys.executable, conv, "--model-dir", root, "--variant", "mini", "--dtype", dt, "--output", out],
            log=OUT / f"convert-{dt}.log", env=env)
        res["gguf"][dt] = {"file": out.name, "bytes": out.stat().st_size, "sha256": sha256(out),
                           "seconds": round(time.time() - t0, 1)}
        save(res)


def refdump(root, forkdir, res, publish):
    res["refs"] = {}
    for stem, text, voice, variety in SENTENCES:
        d = OUT / "refdump" / stem
        d.mkdir(parents=True, exist_ok=True)
        ref = d / "ref.gguf"
        wav = d / f"{stem}-blueprint.wav"
        env = {"POKKA_TEXT": text, "POKKA_VOICE": voice, "POKKA_VARIETY": variety, "POKKA_WAV": str(wav),
               "POKKA_FORK": str(forkdir), "PYTHONUNBUFFERED": "1", "POKKA_SEED": "470", "POKKA_TEMP": "0.25"}
        t0 = time.time()
        p = run([sys.executable, ROOT / "tools" / "dump_reference.py", "--backend", "pokka", "--model-dir", root,
                 "--output", ref], log=d / "dump.log", env=env)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("pokka ref:")), "")
        r = {"text": text, "voice": voice, "variety": variety, "sha256": sha256(ref), "bytes": ref.stat().st_size,
             "summary": line, "seconds": round(time.time() - t0, 1), "wav": wav.name}
        res["refs"][stem] = r
        save(res)
        if publish:
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            path = f"pokka-mini/{stem}/ref.gguf"
            ci = api.upload_file(path_or_fileobj=str(ref), path_in_repo=path, repo_id=FIXTURES, repo_type="dataset",
                                 commit_message=f"pokka-mini blueprint reference {stem} (Pokka TTS stage 1)")
            readback(FIXTURES, path, r["sha256"], repo_type="dataset")
            r["fixture"] = {"path": path, "commit": getattr(ci, "oid", None), "readback_sha256_ok": True}
            print(f"published {FIXTURES}/{path} (readback ok)", flush=True)
            save(res)


def asr(res):
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline
    import wave

    torch.set_num_threads(os.cpu_count() or 4)
    pipe = pipeline("automatic-speech-recognition", model=WHISPER, device="cpu", torch_dtype=torch.float32)
    res["asr"] = {}
    for stem, text, voice, variety in SENTENCES:
        p = OUT / "refdump" / stem / f"{stem}-blueprint.wav"
        with wave.open(str(p), "rb") as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        x = resample_poly(x, 2, 3).astype(np.float32) if sr == 24000 else x
        hyp = pipe({"raw": x, "sampling_rate": 16000}, generate_kwargs={"language": "en", "task": "transcribe"})["text"]
        hyp = hyp.strip()
        e = wer(text, hyp)
        res["asr"][stem] = {"whisper": hyp, "wer_vs_text": round(e, 3), "seconds_audio": round(len(x) / 16000, 2)}
        print(f"[{'PASS' if e <= 0.15 else 'CHECK'}] {stem}: whisper {hyp!r} WER {e:.3f} (ref text {text!r})",
              flush=True)
        save(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--skip-asr", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    res = {"script": "pokka_mini_job", "hf_revision": HF_REVISION, "fork_commit": FORK_COMMIT, "pokka_tts": POKKA_TTS,
           "crispasr_commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                             text=True).stdout.strip()}
    save(res)
    root = snapshot(res)
    save(res)
    forkdir = fork()
    if not args.skip_convert:
        convert(root, res)
    refdump(root, forkdir, res, args.publish)
    if not args.skip_asr:
        asr(res)
    lines = ["# Pokka Mini stage-1 job", "", f"- revision {HF_REVISION}, fork {FORK_COMMIT}, {POKKA_TTS}"]
    for k, v in res.get("gguf", {}).items():
        lines.append(f"- gguf {k}: {v['file']} {v['bytes'] / 2**20:.1f} MiB sha256 {v['sha256']}")
    for k, v in res.get("refs", {}).items():
        lines.append(f"- ref {k}: {v['summary']} fixture={v.get('fixture', {}).get('path', '-')} sha256 {v['sha256']}")
    for k, v in res.get("asr", {}).items():
        lines.append(f"- asr {k}: {v['whisper']!r} WER {v['wer_vs_text']}")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    bad = [k for k, v in res.get("asr", {}).items() if v["wer_vs_text"] > 0.5]
    if bad:
        raise SystemExit(f"blueprint audio not intelligible for {bad}")


if __name__ == "__main__":
    main()
