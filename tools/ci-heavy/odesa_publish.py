#!/usr/bin/env python3
"""SperoAI/odesa-1-mini: convert -> quantize -> qwen_asr stage diff -> gated export.

Odesa-1 Mini (PatientDesk AI / Spero Voice Lab, Apache-2.0) is an English
fine-tune of Qwen/Qwen3-ASR-1.7B in transformers' native qwen3_asr layout.
Its config, tokenizer, chat template and processor config are byte-identical
to oruk/oruk-fourier-2b's (the same transformers-native conversion of the
base), the hyperparameters, vocab, merges and 62 added tokens equal the base
repo's, and the safetensors carry the same 707 tensor names, shapes and
dtypes as oruk's. So the #623 Fourier-2B pipeline applies unchanged:
models/convert-qwen3-asr-to-gguf.py, crispasr-quantize to q8_0 / q4_k, and a
reference from the original qwen_asr package (the oruk-style rename into the
base repo's thinker.* layout, base config/tokenizer at a pinned revision,
tied lm_head), dumped in fp32 with tools/reference_backends/qwen3.py.

Cases: samples/jfk.wav and samples/multispeaker.wav, auto-detected language
(crispasr-diff per stage + CLI transcript), and both again with the language
forced to English (`-l en` against qwen_asr transcribe(language="English")),
which is how the model card serves it (vLLM, language=en).

Gate: every F16 diff stage passes, every F16 transcript (auto and forced)
equals the reference, JFK WER <= 0.10 on every quant. Only then, with
--export-gguf, do the GGUFs and the model card go to $HEAVY_OUT/gguf for an
upload from a machine with a write token (the runners' HF token is read-only
for cstr/); the upload must carry these exact bytes (sha256 in summary.md).

  gh workflow run heavy-cpu.yml -f script=tools/ci-heavy/odesa_publish.py -f args=--export-gguf \
     -f pip="torch numpy soundfile gguf==0.17.1 safetensors qwen-asr huggingface_hub librosa" \
     -f timeout_minutes=300 --ref <branch>
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rumble2_validate import JFK, cer, run, sha256, wer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = "SperoAI/odesa-1-mini"
REVISION = os.environ.get("ODESA_REVISION", "ccc89bf1a71db2c3f97f521a0a2b59862a6b71a7")
WEIGHTS_SHA256 = "f6409b09d7c6aaad24aebabab1bfab287a84aaa959a52ee7c1b4f8f9f6345df4"
DEST = "cstr/odesa-1-mini-GGUF"
STEM = "odesa-1-mini"
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "odesa-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "odesa-scratch"))
CASES = [("jfk", "samples/jfk.wav"), ("multi", "samples/multispeaker.wav")]
QUANTS = ["f16", "q8_0", "q4_k"]
BASE = "Qwen/Qwen3-ASR-1.7B"
BASE_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
RENAMES = [("model.audio_tower.", "thinker.audio_tower."),
           ("model.multi_modal_projector.linear_1.", "thinker.audio_tower.proj1."),
           ("model.multi_modal_projector.linear_2.", "thinker.audio_tower.proj2."),
           ("model.language_model.", "thinker.model.")]


def thinker_dir(md):
    """The checkpoint in the base repo's qwen_asr (thinker.*) layout."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    td = Path(snapshot_download(BASE, revision=BASE_REVISION, local_dir=SCR / "thinker",
                                allow_patterns=["*.json", "*.txt", "*.jinja"]))
    (td / "model.safetensors.index.json").unlink(missing_ok=True)
    sd = load_file(str(md / "model.safetensors"))
    out = {}
    for k, v in sd.items():
        new = next((n + k[len(o):] for o, n in RENAMES if k.startswith(o)), None)
        if new is None:
            raise SystemExit(f"unmapped tensor {k}")
        out[new] = v
    del sd
    out["thinker.lm_head.weight"] = out["thinker.model.embed_tokens.weight"]
    save_file({k: v.contiguous().clone() for k, v in out.items()}, str(td / "model.safetensors"))
    return td


def forced_reference(td, out_json, samples):
    """qwen_asr transcribe(language="English"), fp32, one model load for all clips."""
    import soundfile as sf
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(str(td), dtype="float32", device_map="cpu")
    res = {}
    for s in samples:
        a, sr = sf.read(s, dtype="float32")
        if a.ndim > 1:
            a = a.mean(axis=1)
        r = m.transcribe(audio=[(a, sr)], language="English")
        r = r[0] if isinstance(r, list) else r
        res[s] = {"text": getattr(r, "text", str(r)), "language": getattr(r, "language", None)}
    Path(out_json).write_text(json.dumps(res, ensure_ascii=False, indent=1))


def ref_text(path):
    import gguf
    f = gguf.GGUFReader(str(path)).fields.get("crispasr.ref.generated_text")
    return bytes(f.parts[f.data[0]]).decode("utf-8") if f else ""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    res = {"repo": REPO, "revision": REVISION, "reference": "qwen_asr fp32", "cases": {}, "quants": {}}

    bd = SCR / "build"
    run(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF"],
        OUT / "cmake.log")
    run(["cmake", "--build", bd, "-j", str(os.cpu_count() or 4), "--target", "crispasr", "crispasr-diff",
         "crispasr-quantize"], OUT / "build.log")
    binp = lambda n: next(p for p in (bd / "bin" / n, bd / n) if p.exists())  # noqa: E731

    from huggingface_hub import snapshot_download
    md = Path(snapshot_download(REPO, revision=REVISION, local_dir=SCR / "hf",
                                allow_patterns=["*.json", "*.jinja", "model.safetensors"]))
    got = sha256(md / "model.safetensors")
    res["safetensors_sha256"] = got
    if got != WEIGHTS_SHA256:
        raise SystemExit(f"safetensors sha256 {got} != pinned {WEIGHTS_SHA256}")

    gg = {"f16": SCR / f"{STEM}-f16.gguf"}
    run([sys.executable, ROOT / "models/convert-qwen3-asr-to-gguf.py", "--input", md, "--output", gg["f16"]],
        OUT / "convert.log")
    for q in QUANTS[1:]:
        gg[q] = SCR / f"{STEM}-{q}.gguf"
        run([binp("crispasr-quantize"), gg["f16"], gg[q], q], OUT / f"quantize-{q}.log")
    for q, p in gg.items():
        res["quants"][q] = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}

    td = thinker_dir(md)
    forced = SCR / "forced-ref.json"
    run([sys.executable, __file__, "--forced-ref", td, forced] + [ROOT / s for _, s in CASES],
        OUT / "forced-ref.log")
    forced_txt = {k: v["text"] for k, v in json.loads(forced.read_text()).items()}

    failures = []
    for name, sample in CASES:
        c = res["cases"].setdefault(name, {"sample": sample})
        ref = SCR / f"ref-{name}.gguf"
        run([sys.executable, ROOT / "tools/dump_reference.py", "--backend", "qwen3", "--model-dir", td,
             "--audio", ROOT / sample, "--output", ref, "--max-new-tokens", "512"],
            OUT / f"ref-{name}.log", env={"QWEN3_REF_DTYPE": "float32"})
        c["reference_text"] = ref_text(ref)
        c["reference_text_en"] = forced_txt.get(str(ROOT / sample), "")
        for k in ("reference_text", "reference_text_en"):
            if not c[k]:
                failures.append(f"{name}: empty {k}")
        for q in QUANTS:
            r = c.setdefault(q, {})
            d = run([binp("crispasr-diff"), "qwen3", gg[q], ref, ROOT / sample], OUT / f"diff-{name}-{q}.log",
                    env={"CRISPASR_DIFF_NO_GPU": "1"}, check=False)
            rows = re.findall(r"^\[(PASS|FAIL|ERR )\]\s+(\S+)\s+(.*)$", d.stdout, re.M)
            r["diff"] = [{"status": s.strip(), "stage": st, "detail": dt.strip()} for s, st, dt in rows]
            if q == "f16" and (d.returncode != 0 or any(s.strip() != "PASS" for s, _, _ in rows) or not rows):
                failures.append(f"{name}/{q}: diff")
            for mode, lang, want in (("auto", None, c["reference_text"]), ("en", "en", c["reference_text_en"])):
                cmd = [binp("crispasr"), "--backend", "qwen3", "-m", gg[q], "-f", ROOT / sample, "-nt", "-np"]
                if lang:
                    cmd += ["-l", lang]
                t = run(cmd, OUT / f"cli-{name}-{mode}-{q}.log", check=False, merge=False)
                hyp = " ".join(line.strip() for line in t.stdout.splitlines() if line.strip())
                m = r.setdefault(mode, {})
                m["cli_text"] = hyp
                m["cer_vs_ref"] = cer(hyp, want) if want else None
                if sample.endswith("jfk.wav"):
                    m["wer_vs_human"] = wer(hyp, JFK)
                    if m["wer_vs_human"] > 0.10:
                        failures.append(f"{name}/{mode}/{q}: WER {m['wer_vs_human']:.3f}")
                if q == "f16" and m["cer_vs_ref"] not in (None, 0.0):
                    failures.append(f"{name}/{mode}/f16: transcript differs from qwen_asr")
    res["failures"] = failures
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    lines = [f"## {REPO} @ {REVISION[:12]}, reference: qwen_asr fp32", "",
             "| case | lang | reference | quant | CLI | CER vs ref | WER vs human |", "|---|---|---|---|---|---|---|"]
    for name, c in res["cases"].items():
        for mode, key in (("auto", "reference_text"), ("en", "reference_text_en")):
            for q in QUANTS:
                m = c[q][mode]
                w, x = m.get("wer_vs_human"), m["cer_vs_ref"]
                lines.append(f"| {name} | {mode} | {c[key][:70]} | {q} | {m['cli_text'][:70]} | "
                             f"{'' if x is None else round(x, 4)} | {'' if w is None else round(w, 4)} |")
    lines += ["", "### crispasr-diff (auto-detect prompt)", ""]
    for name, c in res["cases"].items():
        for q in QUANTS:
            for row in c[q].get("diff", []):
                lines.append(f"- {name}/{q} [{row['status']}] {row['stage']} {row['detail']}")
    lines += ["", "| file | MB | sha256 |", "|---|---|---|"]
    lines += [f"| {v['name']} | {v['bytes'] / 1e6:.0f} | {v['sha256']} |" for v in res["quants"].values()]
    lines += ["", f"failures: {failures or 'none'}"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failures:
        return 1

    table = "\n".join(f"| `{v['name']}` | {v['bytes'] / 1e9:.2f} GB | `{v['sha256']}` |"
                      for v in res["quants"].values())
    jfk = res["cases"]["jfk"]
    wers = ", ".join(f"{q.upper()} {jfk[q]['auto']['wer_vs_human']:.3f}" for q in QUANTS)
    multi = res["cases"]["multi"]
    mcer = ", ".join(f"{q.upper()} {multi[q]['auto']['cer_vs_ref']:.4f}" for q in QUANTS)
    readme = f"""---
license: apache-2.0
base_model: {REPO}
base_model_relation: quantized
language: [en]
pipeline_tag: automatic-speech-recognition
tags: [gguf, asr, english, qwen3-asr, crispasr]
---
# Odesa-1 Mini GGUF

GGUF conversions of [{REPO}](https://huggingface.co/{REPO}) (Apache-2.0, revision `{REVISION}`) for
[CrispASR](https://github.com/CrispStrobe/CrispASR). Odesa-1 Mini is an English speech-to-text model by
**PatientDesk AI / Spero Voice Lab**, a fine-tune of Qwen3-ASR-1.7B (audio encoder 24 layers, LLM 28 layers);
all credit for the model goes to them. Licence: Apache-2.0, as the original. These files are unmodified
conversions: weights are cast or quantized, nothing is retrained.

| file | size | sha256 |
|---|---|---|
{table}

Converted with `models/convert-qwen3-asr-to-gguf.py`; Q8_0 / Q4_K with `crispasr-quantize` (Q4_K uses the
qwen3asr default recipe: LLM attn_v / ffn_down at Q6_K, audio conv_out / proj1 / proj2 at F16).

## Usage

```bash
crispasr --backend qwen3 -m {STEM}-q4_k.gguf -f audio.wav -l en
crispasr --backend odesa-1-mini -m auto -f audio.wav -l en      # downloads the Q4_K
```

`-l en` forces the English prompt, as the upstream card's vLLM example does (`language=en`); without it the
model writes its own language header first, which also works. Memory: weights take the file size, plus a few
hundred MB for activations and KV cache.

## Validation

Checked against the original `qwen_asr` package (fp32; the Odesa weights in the base Qwen3-ASR-1.7B layout)
on two English clips (JFK, 11 s; a 31 s multi-speaker clip), with CrispASR `tools/ci-heavy/odesa_publish.py`:

- every F16 `crispasr-diff` stage passes (mel, all 24 encoder blocks, prompt embedding, first-step logits);
- every F16 transcript equals the reference, both with the language auto-detected and forced to English;
- JFK WER (auto-detect): {wers}; multi-speaker CER vs the reference: {mcer}.

The upstream benchmark numbers (Open ASR Leaderboard etc.) are the original model's, measured by its authors
in BF16; they were not re-measured here.
"""
    if "--export-gguf" in sys.argv[1:]:
        import shutil
        ed = OUT / "gguf"
        ed.mkdir(exist_ok=True)
        for p in gg.values():
            shutil.move(p, ed / p.name)
        (ed / "README.md").write_text(readme)
        for v in res["quants"].values():
            if sha256(ed / v["name"]) != v["sha256"]:
                raise SystemExit(f"exported {v['name']} sha256 changed")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--forced-ref":
        forced_reference(sys.argv[2], sys.argv[3], sys.argv[4:])
        sys.exit(0)
    sys.exit(main())
