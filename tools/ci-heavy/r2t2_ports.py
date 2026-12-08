#!/usr/bin/env python3
"""Confucius4-R2T2 (#445): CrispASR vs the other C/C++ Qwen3-ASR runtimes.

All three runtimes run R2T2 itself (netease-youdao/Confucius4-R2T2 @ REVISION;
both other ports tie lm_head to the token embedding, as R2T2 needs):

  crispasr         the published GGUFs (F16 / Q8_0 / Q4_K, sha256-checked) through the CLI
  transcribe.cpp   handy-computer/transcribe.cpp @ TRANSCRIBE_REF: its own converter
                   (BF16 GGUF), then transcribe-quantize Q8_0 and Q4_K_M
  antirez qwen-asr antirez/qwen-asr @ ANTIREZ_REF, `make blas` (OpenBLAS), reading
                   the safetensors directly (BF16 weights)

Reference: qwen_asr in float32 on CPU (r2t2_bench.reference). Clips: the
r2t2_bench set (FLEURS test, 10 languages x N, jfk.wav, ~3-minute long-form),
language auto-detected by each runtime. Per clip: error rate vs FLEURS and vs
the reference transcript, exact-text agreement, wall time (fresh process per
clip, so it includes model load), and peak RSS on the long-form file.
chatllm.cpp is not included: it has no R2T2 or Qwen3-ASR-1.7B build to compare.

  gh workflow run heavy-cpu.yml -f script=tools/ci-heavy/r2t2_ports.py \
     -f pip="torch numpy soundfile safetensors gguf qwen-asr huggingface_hub" -f timeout_minutes=350
"""
from __future__ import annotations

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

TRANSCRIBE_REF = "main"  # resolved to a commit and recorded at run time
ANTIREZ_REF = "924694251d9e0f18e5d86bbd06aa3ab5f870002d"


def git_clone(url, ref, dest):
    if not dest.exists():
        C.run(["git", "clone", "--recursive", url, dest], C.OUT / f"clone-{dest.name}.log", timeout=1800)
    C.run(["git", "-C", dest, "checkout", "-q", ref], C.OUT / f"checkout-{dest.name}.log")
    C.run(["git", "-C", dest, "submodule", "update", "--init", "--recursive"], C.OUT / f"sub-{dest.name}.log",
          timeout=1800)
    return C.run(["git", "-C", dest, "rev-parse", "HEAD"]).stdout.strip()


def timed(cmd, log, rss=False, env=None):
    full = (["/usr/bin/time", "-v"] if rss and Path("/usr/bin/time").exists() else []) + [str(c) for c in cmd]
    t0 = time.time()
    r = subprocess.run(full, capture_output=True, text=True, timeout=3600, env={**os.environ, **(env or {})})
    dt = time.time() - t0
    Path(log).write_text(f"$ {' '.join(full)}\nrc={r.returncode}\n--stdout--\n{r.stdout}\n--stderr--\n{r.stderr}")
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", r.stderr)
    return r, round(dt, 2), (round(int(m.group(1)) / 1024) if m else None)


def text_of(stdout):
    # transcribe-cli -q still prints its audio/model header; the transcript is
    # the "text:" field, ended by "detected-language:" or "realtime:".
    m = re.search(r"^text:\s*(.*?)\s*^(?:detected-language|realtime):", stdout, re.S | re.M)
    if m:
        return " ".join(ln.strip() for ln in m.group(1).splitlines() if ln.strip())
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    lines = [ln for ln in lines if not ln.startswith(("[", "crispasr", "transcribe", "qwen_asr:"))]
    return " ".join(lines)


def main():
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.SCRATCH.mkdir(parents=True, exist_ok=True)
    res = {"runtimes": {}, "cases": {}}

    # ---- CrispASR (this checkout) ----
    cbin = C.build_crispasr()
    runners = {}  # name -> (callable(wav, log, rss) -> (proc, secs, rss_mb), model bytes)
    for q in ("f16", "q8_0", "q4_k"):
        fn, want = B.GGUF[q]
        p = C.hf(B.DEST, fn, B.GGUF_REVISION)
        if sha(p) != want:
            raise SystemExit(f"{fn}: sha256 mismatch with the published file")
        runners[f"crispasr {q}"] = (
            lambda wav, log, rss, p=p: timed([cbin, "--backend", "qwen3", "-m", p, "-f", wav, "-nt", "-np", "-t", B.NT],
                                             log, rss), p.stat().st_size)
    # candidate recipe from r2t2_quant_ab.py: LLM attn_v/ffn_down Q6_K, encoder front F16
    C.run(["cmake", "--build", C.SCRATCH / "build", "-j", B.NT, "--target", "crispasr-quantize"],
          C.OUT / "build-quantize.log", timeout=3600)
    cand = C.SCRATCH / "r2t2-q4_k_m-front_f16.gguf"
    C.run([C.SCRATCH / "build" / "bin" / "crispasr-quantize", C.hf(B.DEST, B.GGUF["f16"][0], B.GGUF_REVISION), cand,
           "q4_k", "--tensor-type", r"^blk\.\d+\.(attn_v|ffn_down)\.weight$=q6_k",
           "--tensor-type", r"^audio\.(conv_out|proj1|proj2)\.weight$=f16"], C.OUT / "quantize-candidate.log",
          timeout=3600)
    runners["crispasr q4_k_m+front_f16"] = (
        lambda wav, log, rss: timed([cbin, "--backend", "qwen3", "-m", cand, "-f", wav, "-nt", "-np", "-t", B.NT],
                                    log, rss), cand.stat().st_size)
    res["runtimes"]["crispasr"] = {"commit": C.run(["git", "-C", C.ROOT, "rev-parse", "HEAD"]).stdout.strip()}

    # ---- upstream checkpoint (also the reference and antirez's input) ----
    from huggingface_hub import snapshot_download
    md = Path(snapshot_download(B.REPO, revision=B.REVISION, local_dir=C.SCRATCH / "upstream"))

    # ---- transcribe.cpp ----
    td = C.SCRATCH / "transcribe.cpp"
    tc = git_clone("https://github.com/handy-computer/transcribe.cpp", TRANSCRIBE_REF, td)
    res["runtimes"]["transcribe.cpp"] = {"commit": tc}
    C.run(["cmake", "-S", td, "-B", td / "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
           "-DTRANSCRIBE_BUILD_TOOLS=ON", "-DGGML_NATIVE=OFF"], C.OUT / "tc-cmake.log", timeout=1800)
    C.run(["cmake", "--build", td / "build", "-j", B.NT], C.OUT / "tc-build.log", timeout=5400)
    tbin = lambda n: next(p for p in (td / "build" / "bin" / n, td / "build" / n) if p.exists())  # noqa: E731
    bf16 = C.SCRATCH / "tc-r2t2-BF16.gguf"
    C.run([sys.executable, td / "scripts/convert-qwen3_asr.py", md, bf16, "--repo-id", B.REPO,
           "--variant", "qwen3-asr-1.7b"],
          C.OUT / "tc-convert.log", timeout=3600)
    tc_models = {"BF16": bf16}
    for preset in ("Q8_0", "Q4_K_M"):
        out = C.SCRATCH / f"tc-r2t2-{preset}.gguf"
        C.run([tbin("transcribe-quantize"), bf16, out, "--quant", preset], C.OUT / f"tc-quant-{preset}.log",
              timeout=3600)
        tc_models[preset] = out
    for preset, p in tc_models.items():
        runners[f"transcribe.cpp {preset}"] = (
            lambda wav, log, rss, p=p: timed([tbin("transcribe-cli"), "-m", p, "--threads", B.NT, "-q", wav], log, rss),
            p.stat().st_size)

    # ---- antirez/qwen-asr ----
    ad = C.SCRATCH / "qwen-asr"
    ac = git_clone("https://github.com/antirez/qwen-asr", ANTIREZ_REF, ad)
    res["runtimes"]["antirez/qwen-asr"] = {"commit": ac}
    subprocess.run(["sudo", "apt-get", "install", "-y", "-q", "libopenblas-dev"], capture_output=True, timeout=1800)
    C.run(["make", "-C", ad, "blas"], C.OUT / "antirez-build.log", timeout=1800)
    runners["antirez BF16"] = (
        lambda wav, log, rss: timed([ad / "qwen_asr", "-d", md, "-i", wav, "-t", B.NT, "--silent"], log, rss),
        (md / "model.safetensors").stat().st_size)

    # ---- clips + reference ----
    cases = B.clips()
    for name, path, lang, gold, by_char in cases:
        res["cases"][name] = {"lang": lang, "audio_seconds": round(B.secs(path), 2), "gold": gold, "by_char": by_char}
    ref_res = {"cases": res["cases"]}
    B.reference(cases, ref_res)
    res["reference_upstream"] = ref_res["upstream"]

    # ---- run every runtime on every clip ----
    order = list(runners)
    res["model_bytes"] = {k: v[1] for k, v in runners.items()}
    for rt in order:
        fn = runners[rt][0]
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", rt)
        for name, path, *_ in cases:
            r, dt, rss = fn(path, C.OUT / f"run-{slug}-{name}.log", name == "long-en")
            c = res["cases"][name]
            text = text_of(r.stdout)
            c[rt] = {"rc": r.returncode, "text": text, "seconds": dt, "peak_rss_mb": rss,
                     "vs_gold": B.score(c["gold"], text, c["by_char"]),
                     "vs_reference": B.score(c["reference"]["text"], text, c["by_char"]),
                     "identical_to_reference": text.strip() == c["reference"]["text"].strip()}
            print(rt, name, c[rt]["vs_gold"], text[:80], flush=True)
    for c in res["cases"].values():
        c["ref_vs_gold"] = B.score(c["gold"], c["reference"]["text"], c["by_char"])
    C.save(res)

    # ---- report ----
    groups = {}
    for c in res["cases"].values():
        groups.setdefault(c["lang"], []).append(c)
    mean = lambda xs: round(sum(xs) / len(xs), 4)  # noqa: E731
    short = [c for c in res["cases"].values() if c["lang"] != "en_long"]
    aud = sum(c["audio_seconds"] for c in short)
    lg = res["cases"]["long-en"]
    lines = ["## Confucius4-R2T2 across C/C++ runtimes vs qwen_asr fp32", "",
             "Runtimes: " + ", ".join(f"{k} @ {v['commit'][:10]}" for k, v in res["runtimes"].items()), "",
             f"Threads: {B.NT}. Error rate = CER for zh/yue/ja, WER otherwise. FLEURS test first {B.N} files.", "",
             "### Summary", "",
             "| runtime | model MB | mean error vs FLEURS (short clips) | exact = reference | short clips s (RTF) | "
             f"long-form {lg['audio_seconds']:.0f} s: WER, s (RTF), peak RSS MB |", "|---|---|---|---|---|---|"]
    lines.append(f"| qwen_asr fp32 (reference) | | {mean([c['ref_vs_gold'] for c in short])} | | "
                 f"{sum(c['reference']['seconds'] for c in short):.0f} | {lg['ref_vs_gold']}, "
                 f"{lg['reference']['seconds']:.0f} |")
    for rt in order:
        t = sum(c[rt]["seconds"] for c in short)
        lines.append(f"| {rt} | {res['model_bytes'][rt] / 1e6:.0f} | {mean([c[rt]['vs_gold'] for c in short])} | "
                     f"{sum(c[rt]['identical_to_reference'] for c in short)}/{len(short)} | {t:.0f} ({t / aud:.2f}) | "
                     f"{lg[rt]['vs_gold']}, {lg[rt]['seconds']:.0f} ({lg[rt]['seconds'] / lg['audio_seconds']:.2f}), "
                     f"{lg[rt]['peak_rss_mb'] or ''} |")
    lines += ["", "### Error rate vs FLEURS by language", "",
              "| language | qwen_asr fp32 | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for lang, cs in groups.items():
        lines.append(f"| {lang} | {mean([c['ref_vs_gold'] for c in cs])} | "
                     + " | ".join(str(mean([c[rt]['vs_gold'] for c in cs])) for rt in order) + " |")
    lines += ["", "### Agreement with the reference transcript (error rate; exact matches)", "",
              "| language | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for lang, cs in groups.items():
        lines.append(f"| {lang} | " + " | ".join(
            f"{mean([c[rt]['vs_reference'] for c in cs])} ({sum(c[rt]['identical_to_reference'] for c in cs)}/{len(cs)})"
            for rt in order) + " |")
    failures = [f"{n}/{rt}" for n, c in res["cases"].items() for rt in order if c[rt]["rc"] != 0 or not c[rt]["text"]]
    lines += ["", f"empty or failed outputs: {failures or 'none'}"]
    C.summary(lines)
    print("\n".join(lines))
    shutil.rmtree(C.SCRATCH / "upstream", ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
