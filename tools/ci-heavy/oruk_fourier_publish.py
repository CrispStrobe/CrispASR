#!/usr/bin/env python3
"""#623 oruk/oruk-fourier-2b: convert -> quantize -> transformers stage diff -> gated publish.

Fourier-2B is an English fine-tune of Qwen/Qwen3-ASR-1.7B (audio 24L d=1024,
LLM 28L d=2048) in transformers' native qwen3_asr format, so the Rumble-2
pipeline applies unchanged: models/convert-qwen3-asr-to-gguf.py, crispasr-quantize
to q8_0 / q4_k, the native-transformers reference (tools/reference_backends/
rumble2.py, the repo's own chat template) and crispasr-diff qwen3.

Cases: jfk.wav and samples/multispeaker.wav, auto-detect. The repo's chat
template ignores the `language` kwarg, so there is no forced-language
reference to compare -l against.
Gate: every F16 diff stage passes, every F16 transcript equals transformers,
JFK WER <= 0.10 on every quant. Only with --publish and the gate passing are
the files uploaded to cstr/oruk-fourier-2b-GGUF (CC-BY-NC-4.0, as the source)
and read back anonymously, hash-checked.

  python tools/ci-heavy/oruk_fourier_publish.py --publish     # HF_TOKEN with write access to cstr/
  python tools/ci-heavy/oruk_fourier_publish.py --ref qwen3   # reference from the original qwen_asr package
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
REPO = "oruk/oruk-fourier-2b"
REVISION = os.environ.get("ORUK_REVISION", "78609f6900abefab0864699f9b8324f936ee6fac")
DEST = "cstr/oruk-fourier-2b-GGUF"
STEM = "oruk-fourier-2b"
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "oruk-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "oruk-scratch"))
CASES = [  # name, sample, language (English name for the template, ISO for the CLI)
    ("jfk-auto", "samples/jfk.wav", None, None),
    ("multi-auto", "samples/multispeaker.wav", None, None),
]
QUANTS = ["f16", "q8_0", "q4_k"]
# --ref qwen3 (or ORUK_REF=qwen3): reference from the original qwen_asr package instead of
# transformers' native qwen3_asr. The oruk weights are renamed into the base
# Qwen3-ASR-1.7B thinker layout next to the base repo's config/tokenizer files.
REF = "qwen3" if "qwen3" in sys.argv[1:] else os.environ.get("ORUK_REF", "transformers")
BASE = "Qwen/Qwen3-ASR-1.7B"
BASE_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
RENAMES = [("model.audio_tower.", "thinker.audio_tower."),
           ("model.multi_modal_projector.linear_1.", "thinker.audio_tower.proj1."),
           ("model.multi_modal_projector.linear_2.", "thinker.audio_tower.proj2."),
           ("model.language_model.", "thinker.model.")]


def thinker_dir(md):
    """The oruk checkpoint in the base repo's qwen_asr (thinker.*) layout."""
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
            raise SystemExit(f"unmapped oruk tensor {k}")
        out[new] = v
    out["thinker.lm_head.weight"] = out["thinker.model.embed_tokens.weight"]
    save_file({k: v.contiguous().clone() for k, v in out.items()}, str(td / "model.safetensors"))
    return td


def ref_text(path):
    import gguf
    f = gguf.GGUFReader(str(path)).fields.get("crispasr.ref.generated_text")
    return bytes(f.parts[f.data[0]]).decode("utf-8") if f else ""


def readback(name, expected):
    import requests
    from huggingface_hub import hf_hub_url
    import hashlib
    s = requests.Session()
    s.trust_env = False
    r = s.get(hf_hub_url(DEST, name), stream=True, timeout=120)
    if r.status_code != 200:
        raise SystemExit(f"anonymous readback {name}: HTTP {r.status_code}")
    h = hashlib.sha256()
    for b in r.iter_content(1 << 20):
        h.update(b)
    if h.hexdigest() != expected:
        raise SystemExit(f"anonymous readback {name}: sha mismatch")


def main():
    publish = "--publish" in sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    res = {"repo": REPO, "revision": REVISION, "reference": REF, "cases": {}, "quants": {}}

    bd = SCR / "build"
    run(["cmake", "-S", ROOT, "-B", bd, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF"],
        OUT / "cmake.log")
    run(["cmake", "--build", bd, "-j", str(os.cpu_count() or 4), "--target", "crispasr", "crispasr-diff",
         "crispasr-quantize"], OUT / "build.log")
    binp = lambda n: next(p for p in (bd / "bin" / n, bd / n) if p.exists())  # noqa: E731

    from huggingface_hub import HfApi, snapshot_download
    md = Path(snapshot_download(REPO, revision=REVISION, local_dir=SCR / "hf",
                                allow_patterns=["*.json", "*.txt", "*.jinja", "model.safetensors", "LICENSE"]))
    etag = None
    for f in HfApi().get_paths_info(REPO, ["model.safetensors"], revision=REVISION):
        etag = getattr(getattr(f, "lfs", None), "sha256", None)
    got = sha256(md / "model.safetensors")
    res["safetensors_sha256"] = got
    if not etag or etag != got:
        raise SystemExit(f"safetensors sha256 {got} != HF lfs sha256 {etag}")

    gg = {"f16": SCR / f"{STEM}-f16.gguf"}
    run([sys.executable, ROOT / "models/convert-qwen3-asr-to-gguf.py", "--input", md, "--output", gg["f16"]],
        OUT / "convert.log")
    for q in QUANTS[1:]:
        gg[q] = SCR / f"{STEM}-{q}.gguf"
        run([binp("crispasr-quantize"), gg["f16"], gg[q], q], OUT / f"quantize-{q}.log")
    for q, p in gg.items():
        res["quants"][q] = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}

    td = thinker_dir(md) if REF == "qwen3" else None
    failures = []
    for name, sample, lang_name, lang_iso in CASES:
        c = res["cases"].setdefault(name, {"sample": sample, "language": lang_name})
        ref = SCR / f"ref-{name}.gguf"
        if td is not None:
            run([sys.executable, ROOT / "tools/dump_reference.py", "--backend", "qwen3", "--model-dir", td,
                 "--audio", ROOT / sample, "--output", ref, "--max-new-tokens", "512"],
                OUT / f"ref-{name}.log", env={"QWEN3_REF_DTYPE": "float32"})
            ref_txt = ref_text(ref)
        else:
            p = run([sys.executable, ROOT / "tools/dump_reference.py", "--backend", "rumble2", "--model-dir", md,
                     "--audio", ROOT / sample, "--output", ref, "--max-new-tokens", "512",
                     "--stages", "mel_spectrogram,conv_out,enc_blk00_out,ln_post_out,encoder_output,"
                     "trace_input_ids,trace_audio_pad_pos,trace_inputs_embeds,trace_first_logits,generated_text"],
                    OUT / f"ref-{name}.log", env={"RUMBLE_REF_LANGUAGE": lang_name or ""})
            m = re.search(r"transcription: '(.*)'\s*$", p.stdout, re.M) or re.search(
                r'transcription: "(.*)"\s*$', p.stdout, re.M)
            ref_txt = m.group(1) if m else ""
        c["reference_text"] = ref_txt
        if not ref_txt:
            failures.append(f"{name}: empty reference")
        for q in QUANTS:
            r = c.setdefault(q, {})
            if lang_name is None:
                d = run([binp("crispasr-diff"), "qwen3", gg[q], ref, ROOT / sample], OUT / f"diff-{name}-{q}.log",
                        env={"CRISPASR_DIFF_NO_GPU": "1"}, check=False)
                rows = re.findall(r"^\[(PASS|FAIL|ERR )\]\s+(\S+)\s+(.*)$", d.stdout, re.M)
                r["diff"] = [{"status": s.strip(), "stage": st, "detail": dt.strip()} for s, st, dt in rows]
                if q == "f16" and (d.returncode != 0 or any(s.strip() != "PASS" for s, _, _ in rows) or not rows):
                    failures.append(f"{name}/{q}: diff")
            cmd = [binp("crispasr"), "--backend", "qwen3", "-m", gg[q], "-f", ROOT / sample, "-nt", "-np"]
            if lang_iso:
                cmd += ["-l", lang_iso]
            t = run(cmd, OUT / f"cli-{name}-{q}.log", check=False, merge=False)
            hyp = " ".join(line.strip() for line in t.stdout.splitlines() if line.strip())
            r["cli_text"] = hyp
            r["cer_vs_transformers"] = cer(hyp, ref_txt) if ref_txt else None
            if sample.endswith("jfk.wav"):
                r["wer_vs_human"] = wer(hyp, JFK)
                if r["wer_vs_human"] > 0.10:
                    failures.append(f"{name}/{q}: WER {r['wer_vs_human']:.3f}")
            if q == "f16" and r["cer_vs_transformers"] not in (None, 0.0):
                failures.append(f"{name}/f16: transcript differs from transformers")
    res["failures"] = failures
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    lines = [f"## {REPO} (#623) @ {REVISION[:12]}, reference: {REF}", "",
             f"| case | reference ({REF} fp32) | quant | CLI | CER vs ref | WER vs human |",
             "|---|---|---|---|---|---|"]
    for name, c in res["cases"].items():
        for q in QUANTS:
            r = c[q]
            w, x = r.get("wer_vs_human"), r["cer_vs_transformers"]
            lines.append(f"| {name} | {c['reference_text'][:70]} | {q} | {r['cli_text'][:70]} | "
                         f"{'' if x is None else round(x, 4)} | {'' if w is None else round(w, 4)} |")
    lines += ["", "### diff (auto-detect prompt)", ""]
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
    checked = ("Checked against the original qwen_asr package (fp32; the oruk weights in the base Qwen3-ASR-1.7B layout) on "
               "two English clips.\nEvery F16 stage diff passes (mel, all 24 encoder blocks, prompt embedding, first-step "
               "logits), and every F16 transcript equals the reference." if REF == "qwen3" else
               "Checked against the model in transformers (fp32, the repo's chat template) on two English clips.\nEvery F16 "
               "stage diff passes (mel, encoder, prompt embedding, first-step logits), and every F16 transcript equals "
               "transformers.")
    table = "\n".join(f"| `{v['name']}` | {v['bytes'] / 1e6:.0f} MB | `{v['sha256']}` |"
                      for v in res["quants"].values())
    jfk = res["cases"]["jfk-auto"]
    readme = f"""---
license: cc-by-nc-4.0
base_model: {REPO}
tags: [gguf, asr, english, qwen3-asr, crispasr]
---
# Fourier-2B GGUF

GGUF conversions of [{REPO}](https://huggingface.co/{REPO}) (CC-BY-NC-4.0, revision `{REVISION}`), an
English fine-tune of Qwen3-ASR-1.7B, for [CrispASR](https://github.com/CrispStrobe/CrispASR) (`--backend qwen3`).
Non-commercial use only, as the original.

| file | size | sha256 |
|---|---|---|
{table}

Converted with `models/convert-qwen3-asr-to-gguf.py`; Q8_0 / Q4_K with `crispasr-quantize`.
{checked}
JFK WER: F16 {jfk['f16']['wer_vs_human']:.3f}, Q8_0 {jfk['q8_0']['wer_vs_human']:.3f}, Q4_K {jfk['q4_k']['wer_vs_human']:.3f}.

Memory: weights take the file size (Q4_K ~1.5 GB, Q8_0 ~2.5 GB, F16 ~4.7 GB); add a few hundred MB for activations and KV cache.

```bash
crispasr --backend qwen3 -m {STEM}-q4_k.gguf -f audio.wav
crispasr --backend oruk-fourier-2b -m auto --accept-license cc-by-nc-4.0 -f audio.wav   # downloads the Q4_K
```
"""
    if "--export-gguf" in sys.argv[1:]:
        # The gate passed: ship the files and model card in the run artifact, for
        # an upload from a machine with a write token (the runners' is read-only).
        import shutil
        ed = OUT / "gguf"
        ed.mkdir(exist_ok=True)
        for p in gg.values():
            shutil.copy2(p, ed / p.name)
        (ed / "README.md").write_text(readme)
    if not publish:
        return 0
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN missing; gate passed but nothing published")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(DEST, exist_ok=True)
    gd = SCR / "publish"
    gd.mkdir(exist_ok=True)
    for p in gg.values():
        os.replace(p, gd / p.name)
    (gd / "README.md").write_text(readme)
    api.upload_folder(repo_id=DEST, folder_path=str(gd), allow_patterns=["*.gguf", "README.md"],
                      commit_message="Fourier-2B GGUFs (CrispASR #623)")
    for v in res["quants"].values():
        readback(v["name"], v["sha256"])
    rev = api.model_info(DEST).sha
    (OUT / "summary.md").write_text((OUT / "summary.md").read_text() +
                                    f"\nPublished to {DEST} @ {rev}; all files read back anonymously.\n")
    print(f"Published to {DEST} @ {rev}; all files read back anonymously.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
