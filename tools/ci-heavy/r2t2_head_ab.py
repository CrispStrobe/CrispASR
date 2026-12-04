#!/usr/bin/env python3
"""Confucius4-R2T2 (#445): does a higher-precision output head improve the Q4_K?

The published Q4_K keeps the audio encoder at Q8_0 but stores the LLM output
head (output.weight, 151936 x 2048) at Q4_K; its first-step logits reach only
cosine 0.83 against the qwen_asr reference. This requantizes the published F16
(sha256-checked, pinned revision) with crispasr-quantize into:

  q4_k            the published recipe (its sha256 is compared with the published file)
  q4_k+head-q6_k  --tensor-type '^output\\.weight$=q6_k'
  q4_k+head-q8_0  --tensor-type '^output\\.weight$=q8_0'

and measures each, plus the published Q8_0 and F16 as upper bounds, two ways:
  1. crispasr-diff qwen3 against a qwen_asr fp32 reference dump on samples/jfk.wav
     and samples/paraformer_zh.wav (encoder, prompt, first-step logits);
  2. CLI transcripts on the r2t2_bench clip set (FLEURS test in 10 languages,
     jfk.wav, ~3-minute long-form): error rate vs FLEURS and vs the reference
     transcript, exact-text agreement, wall time.

The upstream checkpoint has no lm_head tensor and no tie flag, so the reference
model directory gets thinker.lm_head.weight = thinker.model.embed_tokens.weight.
Report only; nothing is published.

  gh workflow run heavy-cpu.yml -f script=tools/ci-heavy/r2t2_head_ab.py \
     -f pip="torch numpy soundfile safetensors gguf qwen-asr huggingface_hub" -f timeout_minutes=330
"""
from __future__ import annotations

import gc
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2t2_bench as B  # noqa: E402
import sweep_controls_common as C  # noqa: E402
from nemotron_613_requant import sha  # noqa: E402

VARIANTS = {  # name -> (base type, extra quantize args)
    "q4_k": ("q4_k", []),
    "q4_k+head-q6_k": ("q4_k", ["--tensor-type", r"^output\.weight$=q6_k"]),
    "q4_k+head-q8_0": ("q4_k", ["--tensor-type", r"^output\.weight$=q8_0"]),
}
DIFF_CLIPS = [("jfk", "samples/jfk.wav"), ("zh", "samples/paraformer_zh.wav")]


def tied_dir():
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    md = Path(snapshot_download(B.REPO, revision=B.REVISION, local_dir=C.SCRATCH / "upstream"))
    got = sha(md / "model.safetensors")
    if not got.startswith(B.SAFETENSORS_SHA):
        raise SystemExit(f"upstream safetensors sha256 {got} does not match the card ({B.SAFETENSORS_SHA}…)")
    td = C.SCRATCH / "tied"
    td.mkdir(exist_ok=True)
    for f in md.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy2(f, td / f.name)
    sd = load_file(str(md / "model.safetensors"))
    if "thinker.lm_head.weight" in sd:
        raise SystemExit("upstream now ships thinker.lm_head.weight; revisit the tie")
    sd["thinker.lm_head.weight"] = sd["thinker.model.embed_tokens.weight"].clone()
    save_file(sd, str(td / "model.safetensors"))
    del sd
    gc.collect()
    return td, got


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.SCRATCH.mkdir(parents=True, exist_ok=True)
    bd = C.SCRATCH / "build"
    C.run(["cmake", "-S", C.ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF",
           "-DBUILD_SHARED_LIBS=OFF"], C.OUT / "cmake.log")
    C.run(["cmake", "--build", bd, "-j", B.NT, "--target", "crispasr", "crispasr-diff", "crispasr-quantize"],
          C.OUT / "build.log", timeout=7200)
    binp = lambda n: bd / "bin" / n  # noqa: E731
    res = {"variants": {}, "diff": {}, "cases": {}}

    # models: published F16 and Q8_0 (hash-checked), requantized Q4_K variants
    gg = {}
    for q in ("f16", "q8_0", "q4_k"):
        fn, want = B.GGUF[q]
        p = C.hf(B.DEST, fn, B.GGUF_REVISION)
        if sha(p) != want:
            raise SystemExit(f"{fn}: sha256 mismatch with the published file")
        if q != "q4_k":
            gg[q] = p
    published_q4k_sha = B.GGUF["q4_k"][1]
    for name, (qt, extra) in VARIANTS.items():
        out = C.SCRATCH / f"r2t2-{name.replace('+', '_')}.gguf"
        C.run([binp("crispasr-quantize"), gg["f16"], out, qt] + extra, C.OUT / f"quantize-{name}.log")
        gg[name] = out
    for name, p in gg.items():
        h = sha(p)
        res["variants"][name] = {"bytes": p.stat().st_size, "sha256": h}
    res["variants"]["q4_k"]["reproduces_published"] = res["variants"]["q4_k"]["sha256"] == published_q4k_sha
    order = ["f16", "q8_0", "q4_k", "q4_k+head-q6_k", "q4_k+head-q8_0"]

    # 1. stage diff against a qwen_asr fp32 dump
    td, up_sha = tied_dir()
    res["upstream_safetensors_sha256"] = up_sha
    for clip, wav in DIFF_CLIPS:
        ref = C.SCRATCH / f"ref-{clip}.gguf"
        C.run([sys.executable, C.ROOT / "tools/dump_reference.py", "--backend", "qwen3", "--model-dir", td,
               "--audio", C.ROOT / wav, "--output", ref, "--max-new-tokens", "512"], C.OUT / f"ref-{clip}.log",
              env={**os.environ, "QWEN3_REF_DTYPE": "float32"}, timeout=3600)
        for v in order:
            d = C.run([binp("crispasr-diff"), "qwen3", gg[v], ref, C.ROOT / wav], C.OUT / f"diff-{clip}-{v}.log",
                      check=False, env={**os.environ, "CRISPASR_DIFF_NO_GPU": "1"}, timeout=3600)
            rows = re.findall(r"^\[(PASS|FAIL|ERR |SKIP)\]\s+(\S+)\s+(.*)$", d.stdout, re.M)
            res["diff"].setdefault(clip, {})[v] = [{"status": s.strip(), "stage": st, "detail": dt.strip()}
                                                    for s, st, dt in rows]

    # 2. transcripts on the r2t2_bench clip set, reference transcripts from qwen_asr fp32
    cases = B.clips()
    for name, path, lang, gold, by_char in cases:
        res["cases"][name] = {"lang": lang, "audio_seconds": round(B.secs(path), 2), "gold": gold, "by_char": by_char}
    ref_res = {"cases": res["cases"]}
    B.reference(cases, ref_res)
    res["reference_upstream"] = ref_res["upstream"]
    for v in order:
        for name, path, *_ in cases:
            t0 = time.time()
            r = subprocess.run([str(c) for c in [binp("crispasr"), "--backend", "qwen3", "-m", gg[v], "-f", path,
                                                 "-nt", "-np", "-t", B.NT]], capture_output=True, text=True,
                               timeout=3600)
            (C.OUT / f"cli-{name}-{v}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
            text = " ".join(ln.strip() for ln in r.stdout.splitlines() if ln.strip())
            c = res["cases"][name]
            c[v] = {"rc": r.returncode, "text": text, "seconds": round(time.time() - t0, 2),
                    "vs_gold": B.score(c["gold"], text, c["by_char"]),
                    "vs_reference": B.score(c["reference"]["text"], text, c["by_char"]),
                    "identical_to_reference": text.strip() == c["reference"]["text"].strip()}
    for c in res["cases"].values():
        c["ref_vs_gold"] = B.score(c["gold"], c["reference"]["text"], c["by_char"])
    C.save(res)

    # report
    def stage(clip, v, key):
        for row in res["diff"][clip][v]:
            if row["stage"] == key:
                return f"{row['status']} {row['detail']}"
        return "—"

    lines = ["## Confucius4-R2T2: output-head precision A/B for the Q4_K", "",
             f"Published Q4_K reproduced byte-exactly by requantizing the published F16: "
             f"{res['variants']['q4_k']['reproduces_published']}", "",
             "| variant | MB | jfk first-step logits | zh first-step logits |", "|---|---|---|---|"]
    for v in order:
        lines.append(f"| {v} | {res['variants'][v]['bytes'] / 1e6:.0f} | {stage('jfk', v, 'trace_first_logits')} | "
                     f"{stage('zh', v, 'trace_first_logits')} |")
    groups = {}
    for c in res["cases"].values():
        groups.setdefault(c["lang"], []).append(c)
    mean = lambda xs: round(sum(xs) / len(xs), 4)  # noqa: E731
    lines += ["", "### Error rate vs FLEURS / human transcript (CER for zh/yue/ja, else WER)", "",
              "| language | qwen_asr fp32 | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for lang, cs in groups.items():
        lines.append(f"| {lang} | {mean([c['ref_vs_gold'] for c in cs])} | "
                     + " | ".join(str(mean([c[v]['vs_gold'] for c in cs])) for v in order) + " |")
    lines += ["", "### Agreement with the reference transcript (error rate; exact matches)", "",
              "| language | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for lang, cs in groups.items():
        lines.append(f"| {lang} | " + " | ".join(
            f"{mean([c[v]['vs_reference'] for c in cs])} ({sum(c[v]['identical_to_reference'] for c in cs)}/{len(cs)})"
            for v in order) + " |")
    short = [c for c in res["cases"].values() if c["lang"] != "en_long"]
    lines += ["", "### Wall time (s, fresh process per clip)", "",
              "| variant | short clips total | long-form |", "|---|---|---|"]
    for v in order:
        lines.append(f"| {v} | {sum(c[v]['seconds'] for c in short):.0f} | {res['cases']['long-en'][v]['seconds']:.0f} |")
    lines += ["", "### Full diff rows", ""]
    for clip in res["diff"]:
        for v in order:
            for row in res["diff"][clip][v]:
                lines.append(f"- {clip}/{v} [{row['status']}] {row['stage']} {row['detail']}")
    failures = [f"{n}/{v}" for n, c in res["cases"].items() for v in order if c[v]["rc"] != 0 or not c[v]["text"]]
    lines += ["", f"failures: {failures or 'none'}"]
    C.summary(lines)
    print("\n".join(lines))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
