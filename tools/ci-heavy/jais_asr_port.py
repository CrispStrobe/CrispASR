#!/usr/bin/env python3
"""#614 Jais-ASR: convert, diff against PyTorch, quantize, gate, publish.

1. PyTorch reference (the checkpoint's own processor + generate()) per clip:
   mel, encoder, projector, step-0 logits and the raw transcript.
2. models/convert-jais-asr-to-gguf.py → F16; crispasr-quantize → Q8_0, Q4_K.
3. crispasr-diff jais-asr on the F16 for every clip; the CLI on all three files.
4. Gates: encoder/projector cos_mean >= 0.999, step-0 logits cos >= 0.99, F16 transcript CER <= 0.02 vs PyTorch (tag stripped), Q8_0
   <= 0.08 (CER is case/punctuation-free; v2 Q8_0 dropped two words of one
   34-word FLEURS clip = 0.062); Q4_K is reported. With --variants, a
   quantization sweep (encoder / LM head+embedding kept higher) is scored
   against the F16 output and FLEURS gold on extra en_us / ar_eg test clips
   — report only, never gates or publishes. With --publish and every gate passing, the
   GGUFs go to cstr/jais-asr-GGUF and are read back anonymously.

  gh workflow run heavy-cpu.yml --ref main -f script=tools/ci-heavy/jais_asr_port.py -f args=--publish \\
     -f pip="huggingface_hub safetensors gguf tokenizers soundfile torch transformers requests" \\
     -f timeout_minutes=330
"""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_controls_common as C  # noqa: E402

SRC = "IFM/Jais-ASR"
REV = "1323995fa189c479369a3929be0e95039eba5cba"
DEST = "cstr/jais-asr-GGUF"
FIX = ("cstr/crispasr-regression-fixtures", "0e0c4dfb541647af315f73c94c24c65394ccdabf")  # model repo
NT = str(os.cpu_count() or 4)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def strip_tag(t):
    m = re.match(r"(?:[ \t]*\[([^\]\n]{0,64})\])+", t)
    if not m:
        return t
    if re.match(r"\s*\[\s*if", t, re.I):
        return ""
    return t[m.end():].strip()


def swap():
    sw = Path(os.environ.get("HEAVY_SCRATCH", "/mnt")) / "swapfile"
    for cmd in (["sudo", "fallocate", "-l", "16G", str(sw)], ["sudo", "chmod", "600", str(sw)],
                ["sudo", "mkswap", str(sw)], ["sudo", "swapon", str(sw)]):
        subprocess.run(cmd, check=False)


def main():
    publish = "--publish" in sys.argv[1:]
    swap()
    from huggingface_hub import hf_hub_download, snapshot_download
    clips = {"jfk_en": C.ROOT / "samples" / "jfk.wav"}
    for k, f in (("ar_eg_1610", "fleurs-validation/ar_eg/1610.wav"), ("en_us_1620", "fleurs-validation/en_us/1620.wav")):
        clips[k] = Path(hf_hub_download(FIX[0], f, revision=FIX[1],
                                        cache_dir=str(C.SCRATCH / "hf")))
    snap = Path(snapshot_download(SRC, revision=REV, cache_dir=str(C.SCRATCH / "hf")))

    # 1. references (one process per clip keeps peak RAM to one model copy)
    refs = {}
    env = {**os.environ, "JAIS_ASR_REVISION": REV, "PYTHONPATH": str(C.ROOT / "tools")}
    for k, p in clips.items():
        out = C.SCRATCH / f"ref-{k}.gguf"
        C.run([sys.executable, C.ROOT / "tools" / "dump_reference.py", "--backend", "jais-asr", "--model-dir", snap,
               "--audio", p, "--output", out, "--max-new-tokens", "256"], C.OUT / f"ref-{k}.log", env=env,
              timeout=5400)
        txt = re.findall(r"reference raw: (.*)", (C.OUT / f"ref-{k}.log").read_text())
        refs[k] = ast.literal_eval(txt[-1]) if txt else ""  # the dumper prints repr()
    # 2. convert + quantize
    bin_ = C.build_crispasr()
    C.run(["cmake", "--build", C.SCRATCH / "build", "-j", NT, "--target", "crispasr-quantize", "crispasr-diff"],
          C.OUT / "build-tools.log")
    bdir = C.SCRATCH / "build" / "bin"
    gg = C.SCRATCH / "gguf"
    gg.mkdir(exist_ok=True)
    f16 = gg / "jais-asr-f16.gguf"
    C.run([sys.executable, C.ROOT / "models" / "convert-jais-asr-to-gguf.py", "--input", snap, "--output", f16],
          C.OUT / "convert.log", timeout=7200)
    shutil.rmtree(C.SCRATCH / "hf" / "models--IFM--Jais-ASR", ignore_errors=True)
    files = {"f16": f16}
    for q in ("q8_0", "q4_k"):
        files[q] = gg / f"jais-asr-{q}.gguf"
        C.run([bdir / "crispasr-quantize", f16, files[q], q], C.OUT / f"quant-{q}.log", timeout=7200)

    # 3. diff + CLI
    rows, diffs, ok = [], {}, True
    for k, p in clips.items():
        r = C.run([bdir / "crispasr-diff", "jais-asr", f16, C.SCRATCH / f"ref-{k}.gguf", p], C.OUT / f"diff-{k}.log",
                  check=False, timeout=5400)
        diffs[k] = r.stdout
        for stage, thr in (("encoder_output", 0.999), ("adapter_output", 0.999), ("prefill_logits_step0", 0.99)):
            m = re.search(rf"{stage}\s.*?cos_mean=([0-9.]+)", r.stdout)
            cos = float(m.group(1)) if m else -1.0
            ok &= cos >= thr
            rows.append(("diff", k, stage, cos, cos >= thr))
    for q, gate in (("f16", 0.02), ("q8_0", 0.08), ("q4_k", None)):
        for k, p in clips.items():
            r = C.cli(bin_, ["-m", files[q], "--backend", "jais-asr", "-f", p, "-np", "-t", NT],
                      C.OUT / f"cli-{q}-{k}.log", timeout=5400)
            c = C.cer(strip_tag(refs[k]), r["text"])
            passed = r["rc"] == 0 and (gate is None or c <= gate)
            ok &= passed
            rows.append((q, k, r["text"], c, passed))
    sizes = {q: dict(bytes=f.stat().st_size, sha256=sha(f)) for q, f in files.items()}
    (C.OUT / "jais_asr.json").write_text(json.dumps(dict(refs=refs, rows=rows, sizes=sizes, ok=ok),
                                                    ensure_ascii=False, indent=1))
    lines = ["## #614 Jais-ASR port", "", "| what | clip | value | metric | pass |", "|---|---|---|---|---|"]
    for a, k, v, m, ps in rows:
        lines.append(f"| {a} | {k} | {v if a != 'diff' else ''} | {m} | {'yes' if ps else '**NO**'} |")
    lines += ["", "PyTorch raw transcripts:"] + [f"- {k}: {v}" for k, v in refs.items()]
    lines += ["", "| file | MB | sha256 |", "|---|---|---|"] + \
        [f"| {files[q].name} | {s['bytes'] / 1e6:.0f} | {s['sha256']} |" for q, s in sizes.items()]
    C.summary(lines)
    sweep = "--variants" in sys.argv[1:]
    if not ok:
        if sweep:
            variants(bin_, bdir, f16, clips)
        raise SystemExit("gate failed; nothing published")
    if publish:
        publish_files(gg, files, sizes)
    if sweep:  # after the publish, so a sweep failure cannot hold it back
        variants(bin_, bdir, f16, clips)


def publish_files(gg, files, sizes):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(DEST, exist_ok=True)
    (gg / "README.md").write_text(f"""---
license: apache-2.0
base_model: {SRC}
tags: [gguf, asr, arabic, crispasr]
---
# Jais-ASR GGUF

GGUF conversions of [{SRC}](https://huggingface.co/{SRC}) (Apache-2.0, revision `{REV}`) for
[CrispASR](https://github.com/CrispStrobe/CrispASR) (`--backend jais-asr`).

| file | size | sha256 |
|---|---|---|
""" + "\n".join(f"| `{files[q].name}` | {s['bytes'] / 1e9:.2f} GB | `{s['sha256']}` |" for q, s in sizes.items()) + """

Checked against the checkpoint's own PyTorch pipeline (crispasr-diff per stage, transcripts on
Arabic and English clips). `-l EG` / `-l en` / ... prefills the language tag; the default lets the
model pick a dialect or abstain.

```bash
crispasr -m jais-asr-q8_0.gguf -f audio.wav
```
""")
    api.upload_folder(repo_id=DEST, folder_path=str(gg), allow_patterns=["*.gguf", "README.md"],
                      commit_message="Jais-ASR GGUFs (CrispASR #614)")
    import requests
    from huggingface_hub import hf_hub_url
    for q, s in sizes.items():
        se = requests.Session()
        se.trust_env = False
        h = hashlib.sha256()
        for b in se.get(hf_hub_url(DEST, files[q].name), stream=True, timeout=300).iter_content(1 << 20):
            h.update(b)
        if h.hexdigest() != s["sha256"]:
            raise SystemExit(f"readback mismatch {q}")
    C.summary(["", f"Published to {DEST}; anonymous readback matches for all files."])


# name -> (base type, --tensor-type overrides). enc.* is the Qwen3-Omni audio tower (+ its proj1/proj2 adapter).
VARIANTS = {
    "q8_0": ("q8_0", []),
    "q8_0+enc_f16": ("q8_0", [r"^enc\..*=f16"]),
    "q8_0+head_f16": ("q8_0", [r"^llm\.lm_head\..*=f16", r"^llm\.embed\..*=f16"]),
    "q8_0+enc+head_f16": ("q8_0", [r"^enc\..*=f16", r"^llm\.lm_head\..*=f16", r"^llm\.embed\..*=f16"]),
    "q4_k": ("q4_k", []),
    "q4_k+enc_f16": ("q4_k", [r"^enc\..*=f16"]),
    "q4_k+head_q8": ("q4_k", [r"^llm\.lm_head\..*=q8_0", r"^llm\.embed\..*=q8_0"]),
    "q4_k+enc_f16+head_q8": ("q4_k", [r"^enc\..*=f16", r"^llm\.lm_head\..*=q8_0", r"^llm\.embed\..*=q8_0"]),
}


def variants(bin_, bdir, f16, clips):
    """Which tensors carry the quantization drift? Score every variant against the F16 transcript (the
    PyTorch-exact proxy) and against FLEURS gold, on the gate clips plus N_FLEURS test clips per language."""
    from nemotron_613_requant import fleurs
    n = int(os.environ.get("N_FLEURS", "6"))
    gold = {k: None for k in clips}
    for lang in ("en_us", "ar_eg"):
        for f, g in fleurs(lang, n):
            k = f"{lang}_{Path(f).stem}"
            clips = {**clips, k: Path(f)}
            gold[k] = g

    def run(m, tag):
        return {k: C.cli(bin_, ["-m", m, "--backend", "jais-asr", "-f", p, "-np", "-t", NT],
                         C.OUT / f"var-{tag}-{k}.log", timeout=5400)["text"] for k, p in clips.items()}

    base = run(f16, "f16")
    res = {"f16": dict(text=base)}
    for name, (qt, ov) in VARIANTS.items():
        out = f16.parent / f"var-{name}.gguf"
        args = [bdir / "crispasr-quantize"]
        for o in ov:
            args += ["--tensor-type", o]
        r = C.run(args + [f16, out, qt], C.OUT / f"var-quant-{name}.log", check=False, timeout=7200)
        if r.returncode != 0:
            res[name] = dict(error=f"quantize rc={r.returncode}")
            continue
        mb = out.stat().st_size / 1e6
        res[name] = dict(mb=mb, text=run(out, name))
        out.unlink()
    rows = ["", "### Quantization variants (report only)", "",
            f"{len(clips)} clips: gate clips + {n} FLEURS test each for en_us / ar_eg. "
            "CER vs F16 = drift from the PyTorch-exact transcript; WER vs gold on FLEURS clips only.", "",
            "| variant | MB | mean CER vs F16 | clips differing from F16 | mean WER vs gold |", "|---|---|---|---|---|"]
    for name, r in res.items():
        if "error" in r:
            rows.append(f"| {name} | | {r['error']} | | |")
            continue
        t = r["text"]
        d = [C.cer(strip_tag(base[k]), strip_tag(t[k])) for k in clips]
        w = [C.wer(gold[k], strip_tag(t[k])) for k in clips if gold[k]]
        r.update(cer_vs_f16=d, wer_vs_gold=w)
        rows.append(f"| {name} | {r.get('mb', 0):.0f} | {sum(d) / len(d):.4f} | {sum(x > 0 for x in d)}/{len(d)} | "
                    f"{sum(w) / max(1, len(w)):.4f} |")
    (C.OUT / "jais_asr_variants.json").write_text(json.dumps(dict(gold=gold, res=res), ensure_ascii=False, indent=1))
    C.summary(rows)


if __name__ == "__main__":
    main()
