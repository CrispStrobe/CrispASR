#!/usr/bin/env python3
"""Confucius4-R2T2 (#445): the published GGUFs against the upstream qwen_asr package, multilingual + long-form + speed.

The GGUFs in cstr/confucius4-r2t2-GGUF were checked at release on two clips
(jfk.wav and one Mandarin clip). This widens that to FLEURS test (first N files
by name per language), samples/jfk.wav and a ~3-minute long-form file made of
concatenated FLEURS en_us clips, all with language auto-detection.

  reference  netease-youdao/Confucius4-R2T2 @ REVISION through qwen_asr, float32, CPU.
             The checkpoint has no lm_head tensor and no tie_word_embeddings flag,
             so lm_head is tied to the token embedding explicitly (as R2T2 does).
  candidate  the published F16/Q8_0/Q4_K files at GGUF_REVISION, sha256-checked,
             run through the crispasr CLI (--backend qwen3).

Per clip: CER/WER against the FLEURS transcript and against the reference
transcript. Per quant: wall time and real-time factor (a fresh process per clip,
so it includes model load; the long-form file shows steady-state speed) and the
peak RSS of the long-form run. This is a report, not a publication gate: it
exits non-zero only if a step fails to run.

  gh workflow run heavy-cpu.yml -f script=tools/ci-heavy/r2t2_bench.py \
     -f pip="torch numpy soundfile safetensors qwen-asr huggingface_hub" -f timeout_minutes=300
"""
from __future__ import annotations

import gc
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_controls_common as C  # noqa: E402
from nemotron_613_requant import fleurs, sha  # noqa: E402

REPO = "netease-youdao/Confucius4-R2T2"
REVISION = "185ce639118ad1362d049ca0d8ed04b6ec5cd6c9"
SAFETENSORS_SHA = "cc4d5324"  # prefix recorded on the model card
DEST = "cstr/confucius4-r2t2-GGUF"
GGUF_REVISION = "6a9aa41833f577a7a2f5d0a2ed61d8250c0c57b4"
GGUF = {  # quant -> (file, sha256), as published on 2026-09-23
    "f16": ("confucius4-r2t2-f16.gguf", "45f0fb2b731c0ee0d8abbbdbb856c5902a94cdc44d9e5dcedffafc295dd10509"),
    "q8_0": ("confucius4-r2t2-q8_0.gguf", "6d8936c05befde4775c442ddfca61e3964495781070370b0a7dbdc10f652098f"),
    "q4_k": ("confucius4-r2t2-q4_k.gguf", "a754788730d7b2a62542de295d37e431e79795d5bea418fa0e4f9618f0f8e3b3"),
}
# FLEURS config -> True when the language is scored by characters (no spaces)
LANGS = {"en_us": False, "cmn_hans_cn": True, "yue_hant_hk": True, "ja_jp": True, "ko_kr": False,
         "de_de": False, "fr_fr": False, "es_419": False, "ru_ru": False, "ar_eg": False}
N = int(os.environ.get("R2T2_FLEURS_N", "4"))
LONG_N = int(os.environ.get("R2T2_LONG_N", "18"))
NT = str(os.cpu_count() or 4)
JFK = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."


def secs(p):
    with wave.open(str(p)) as w:
        return w.getnframes() / w.getframerate()


def read16k(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0


def write16k(p, x):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.clip(np.round(x * 32767), -32768, 32767).astype("<i2").tobytes())


def score(ref, hyp, by_char):
    return C.cer(ref, hyp) if by_char else C.wer(ref, hyp)


def clips():
    out = [("jfk", C.ROOT / "samples/jfk.wav", "en", JFK, False)]
    en = []
    for lang, by_char in LANGS.items():
        for f, gold in fleurs(lang, max(N, LONG_N) if lang == "en_us" else N):
            if lang == "en_us":
                en.append((f, gold))
            if len([c for c in out if c[2] == lang]) < N:
                out.append((f"{lang}-{f.stem}", f, lang, gold, by_char))
    # long-form: LONG_N en_us clips with 0.5 s of silence between them
    gap = np.zeros(8000, np.float32)
    x = np.concatenate([np.concatenate([read16k(f), gap]) for f, _ in en[:LONG_N]])
    lf = C.SCRATCH / "long-en.wav"
    write16k(lf, x)
    out.append(("long-en", lf, "en_long", " ".join(g for _, g in en[:LONG_N]), False))
    return out


def reference(cases, res):
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from qwen_asr import Qwen3ASRModel
    md = Path(snapshot_download(REPO, revision=REVISION, local_dir=C.SCRATCH / "upstream"))
    etag = next(getattr(getattr(f, "lfs", None), "sha256", None)
                for f in HfApi().get_paths_info(REPO, ["model.safetensors"], revision=REVISION))
    got = sha(md / "model.safetensors")
    res["upstream"] = {"revision": REVISION, "safetensors_sha256": got}
    if got != etag or not got.startswith(SAFETENSORS_SHA):
        raise SystemExit(f"upstream safetensors sha256 {got} != HF {etag} / card {SAFETENSORS_SHA}")
    w = Qwen3ASRModel.from_pretrained(str(md), dtype="float32", device_map="cpu")
    th = w.model.thinker
    emb = th.model.embed_tokens.weight
    res["upstream"]["lm_head_was_tied"] = bool(th.lm_head.weight.data_ptr() == emb.data_ptr())
    th.lm_head.weight = emb
    torch.set_num_threads(int(NT))
    for name, path, *_ in cases:
        t0 = time.time()
        r = w.transcribe(audio=[(read16k(path), 16000)])
        r = r[0] if isinstance(r, list) else r
        res["cases"][name]["reference"] = {"text": getattr(r, "text", str(r)),
                                           "language": getattr(r, "language", None),
                                           "seconds": round(time.time() - t0, 2)}
        print(name, res["cases"][name]["reference"], flush=True)
    del w, th, emb
    gc.collect()


def candidate(bin_, cases, res):
    timer = shutil.which("time") and Path("/usr/bin/time").exists()
    for q, (fn, want) in GGUF.items():
        p = C.hf(DEST, fn, GGUF_REVISION)
        got = sha(p)
        if got != want:
            raise SystemExit(f"{fn}: sha256 {got} != published {want}")
        res["quants"][q] = {"file": fn, "sha256": got, "bytes": p.stat().st_size}
        for name, path, *_ in cases:
            cmd = [bin_, "--backend", "qwen3", "-m", p, "-f", path, "-nt", "-np", "-t", NT]
            if timer and name == "long-en":
                cmd = ["/usr/bin/time", "-v"] + cmd
            t0 = time.time()
            r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=3600)
            dt = time.time() - t0
            (C.OUT / f"cli-{name}-{q}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
            row = {"rc": r.returncode, "text": " ".join(ln.strip() for ln in r.stdout.splitlines() if ln.strip()),
                   "seconds": round(dt, 2)}
            m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", r.stderr)
            if m:
                row["peak_rss_mb"] = round(int(m.group(1)) / 1024)
            res["cases"][name][q] = row
            print(q, name, row, flush=True)


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.SCRATCH.mkdir(parents=True, exist_ok=True)
    res = {"gguf_repo": DEST, "gguf_revision": GGUF_REVISION, "threads": NT, "cases": {}, "quants": {}}
    bin_ = C.build_crispasr()
    cases = clips()
    for name, path, lang, gold, by_char in cases:
        res["cases"][name] = {"lang": lang, "audio_seconds": round(secs(path), 2), "gold": gold, "by_char": by_char}
    reference(cases, res)
    candidate(bin_, cases, res)

    failures = []
    for name, c in res["cases"].items():
        ref = c["reference"]["text"]
        c["ref_vs_gold"] = score(c["gold"], ref, c["by_char"])
        for q in GGUF:
            r = c[q]
            if r["rc"] != 0 or not r["text"]:
                failures.append(f"{name}/{q}: rc {r['rc']}")
            r["vs_gold"] = score(c["gold"], r["text"], c["by_char"])
            r["vs_reference"] = score(ref, r["text"], c["by_char"])
            r["identical_to_reference"] = r["text"].strip() == ref.strip()
    res["failures"] = failures
    C.save(res)

    lines = [f"## Confucius4-R2T2 GGUFs ({DEST} @ {GGUF_REVISION[:8]}) vs qwen_asr fp32", "",
             f"Threads: {NT}. Error rate = CER for zh/yue/ja, WER otherwise; FLEURS test first {N} files.", "",
             "### Accuracy by language (mean error rate vs FLEURS transcript)", "",
             "| language | clips | audio s | qwen_asr fp32 | F16 | Q8_0 | Q4_K | F16 = reference (exact text) |",
             "|---|---|---|---|---|---|---|---|"]
    groups = {}
    for c in res["cases"].values():
        groups.setdefault(c["lang"], []).append(c)
    for lang, cs in groups.items():
        mean = lambda xs: round(sum(xs) / len(xs), 4)  # noqa: E731
        lines.append(f"| {lang} | {len(cs)} | {sum(c['audio_seconds'] for c in cs):.0f} | "
                     f"{mean([c['ref_vs_gold'] for c in cs])} | "
                     + " | ".join(str(mean([c[q]['vs_gold'] for c in cs])) for q in GGUF)
                     + f" | {sum(c['f16']['identical_to_reference'] for c in cs)}/{len(cs)} |")
    lines += ["", "### Agreement with the reference (mean error rate of CLI text vs qwen_asr text)", "",
              "| language | F16 | Q8_0 | Q4_K |", "|---|---|---|---|"]
    for lang, cs in groups.items():
        lines.append(f"| {lang} | " + " | ".join(
            str(round(sum(c[q]['vs_reference'] for c in cs) / len(cs), 4)) for q in GGUF) + " |")
    short = [c for c in res["cases"].values() if c["lang"] != "en_long"]
    long_ = res["cases"]["long-en"]
    aud = sum(c["audio_seconds"] for c in short)
    lines += ["", "### Speed (CPU, GitHub runner)", "",
              "| | file MB | short clips: total s (RTF, incl. load per clip) | long-form "
              f"{long_['audio_seconds']:.0f} s: wall s (RTF) | long-form peak RSS MB |", "|---|---|---|---|---|"]
    lines.append(f"| qwen_asr fp32 | | {sum(c['reference']['seconds'] for c in short):.0f} "
                 f"({sum(c['reference']['seconds'] for c in short) / aud:.2f}) | "
                 f"{long_['reference']['seconds']:.0f} ({long_['reference']['seconds'] / long_['audio_seconds']:.2f}) | |")
    for q, v in res["quants"].items():
        t = sum(c[q]["seconds"] for c in short)
        lt = long_[q]["seconds"]
        lines.append(f"| {q} | {v['bytes'] / 1e6:.0f} | {t:.0f} ({t / aud:.2f}) | {lt:.0f} "
                     f"({lt / long_['audio_seconds']:.2f}) | {long_[q].get('peak_rss_mb', '')} |")
    lines += ["", "### Per clip", "", "| clip | reference | F16 | Q4_K |", "|---|---|---|---|"]
    for name, c in res["cases"].items():
        cut = lambda s: s.replace("|", "/")[:90]  # noqa: E731
        lines.append(f"| {name} | {cut(c['reference']['text'])} | {cut(c['f16']['text'])} | {cut(c['q4_k']['text'])} |")
    lines += ["", f"lm_head was already tied in the loaded reference: {res['upstream']['lm_head_was_tied']} "
              "(tied explicitly either way)", f"failures: {failures or 'none'}"]
    C.summary(lines)
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
