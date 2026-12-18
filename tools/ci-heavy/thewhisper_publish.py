#!/usr/bin/env python3
"""TheStageAI/thewhisper-large-v3-turbo: convert -> quantize -> transformers parity -> gated export.

TheWhisper Large v3 Turbo (TheStageAI, CC-BY-4.0) is a standard Whisper
large-v3-turbo checkpoint (32 encoder layers, 4 decoder layers, d_model=1280,
128 mel bins, 51866 vocab) in transformers' WhisperForConditionalGeneration
layout. It runs on CrispASR's standard Whisper runtime (which passed the
two-clip original-reference CPU qualification after PR #625).

Pipeline:
  1. Download pinned standard checkpoint (excluding proprietary Elastic SDK
     subdirectories) and verify model.safetensors SHA-256.
  2. Convert to legacy GGML F16 (`thewhisper-large-v3-turbo-f16.bin`) via
     `models/convert-h5-to-ggml.py`.
  3. Quantize to Q8_0 and Q4_K via `crispasr-legacy-quantize`.
  4. Compare against `transformers` `WhisperForConditionalGeneration` (fp32)
     on `samples/jfk.wav` and `samples/multispeaker.wav` (auto-detect and
     forced `-l en`), verify first-step F16 logits cosine >= 0.999 via
     `tests/fixtures/thewhisper-logit-probe.cpp`, and verify the C ABI
     (`crispasr_session_open` / `crispasr_session_transcribe`) on Q4_K.
  5. With `--export-ggml`, write the gated `.bin` files + generated HuggingFace
     `README.md` (with exact byte sizes and SHA-256s) to `$HEAVY_OUT/ggml`
     for upload to `cstr/thewhisper-large-v3-turbo-GGML`.

  gh workflow run heavy-cpu.yml -f script=tools/ci-heavy/thewhisper_publish.py \
     -f args=--export-ggml \
     -f pip="torch numpy soundfile transformers==4.52.3 safetensors huggingface_hub" \
     -f timeout_minutes=300 --ref <branch>
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import urllib.request
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rumble2_validate import JFK, cer, run, sha256, wer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = "TheStageAI/thewhisper-large-v3-turbo"
REVISION = os.environ.get("THEWHISPER_REVISION", "27cace36991425c1836e6c5bc7ed1010a313c74e")
WEIGHTS_SHA256 = "e64bba564f1a50277c1731e5b7a4722a8fa6c1bde0c3da4759f642dec0533002"
DEST = "cstr/thewhisper-large-v3-turbo-GGML"
STEM = "thewhisper-large-v3-turbo"
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "thewhisper-out"))
SCR = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "thewhisper-scratch"))
CASES = [("jfk", "samples/jfk.wav"), ("multi", "samples/multispeaker.wav")]
QUANTS = ["f16", "q8_0", "q4_k"]
SOURCE_FILES = [
    "README.md", "config.json", "generation_config.json", "preprocessor_config.json",
    "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
    "added_tokens.json", "normalizer.json", "merges.txt", "vocab.json", "model.safetensors",
]


def load_wav_16k(path: Path):
    import numpy as np
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return pcm


def run_reference(model_dir: str, out_json: str, samples: list[str]) -> None:
    """Original transformers WhisperForConditionalGeneration (fp32) reference."""
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(min(4, os.cpu_count() or 2))
    proc = WhisperProcessor.from_pretrained(model_dir, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.float32, local_files_only=True
    ).eval()

    out_dir = Path(out_json).parent
    res = {}
    with torch.no_grad():
        for s in samples:
            p = Path(s)
            pcm = load_wav_16k(p)
            feats = proc.feature_extractor(pcm, sampling_rate=16000, return_tensors="pt").input_features
            # Forced English greedy decode + first-step logits for exact mel/prefill comparison
            en_ids = model.generate(
                feats, language="en", task="transcribe", do_sample=False, num_beams=1, return_timestamps=False
            )
            en_txt = proc.batch_decode(en_ids, skip_special_tokens=True)[0].strip()

            # Auto-detect greedy decode
            auto_ids = model.generate(
                feats, task="transcribe", do_sample=False, num_beams=1, return_timestamps=False
            )
            auto_txt = proc.batch_decode(auto_ids, skip_special_tokens=True)[0].strip()

            # First-step logits given [SOT, <|en|>, <|transcribe|>, <|notimestamps|>]
            tok = proc.tokenizer
            prefill = [
                tok.convert_tokens_to_ids("<|startoftranscript|>"),
                tok.convert_tokens_to_ids("<|en|>"),
                tok.convert_tokens_to_ids("<|transcribe|>"),
                tok.convert_tokens_to_ids("<|notimestamps|>"),
            ]
            dec_in = torch.tensor([prefill], dtype=torch.long)
            logits = model(input_features=feats, decoder_input_ids=dec_in).logits[0, -1].cpu().numpy().astype("<f4")
            mel_np = feats[0].cpu().numpy().astype("<f4")
            stem = p.stem
            mel_path = out_dir / f"ref-{stem}.mel.f32"
            logits_path = out_dir / f"ref-{stem}.logits.f32"
            mel_np.tofile(mel_path)
            logits.tofile(logits_path)
            res[s] = {
                "text_auto": auto_txt,
                "text_en": en_txt,
                "prefill_ids": prefill,
                "n_mels": int(mel_np.shape[0]),
                "n_frames": int(mel_np.shape[1]),
                "mel_file": str(mel_path),
                "logits_file": str(logits_path),
            }
    Path(out_json).write_text(json.dumps(res, ensure_ascii=False, indent=1))


def cosine_sim(a, b) -> float:
    import numpy as np
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0.0 else 0.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    SCR.mkdir(parents=True, exist_ok=True)
    os.environ.update(USE_TF="0", TOKENIZERS_PARALLELISM="false")
    res: dict = {"repo": REPO, "revision": REVISION, "reference": "transformers fp32", "cases": {}, "quants": {}}

    bd = SCR / "build"
    run(
        [
            "cmake", "-S", ROOT, "-B", bd, "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON",
            "-DGGML_NATIVE=OFF", "-DWHISPER_BUILD_TESTS=OFF",
        ],
        OUT / "cmake.log",
    )
    run(
        [
            "cmake", "--build", bd, "-j", str(os.cpu_count() or 4),
            "--target", "crispasr", "crispasr-legacy-quantize", "crispasr-lib",
        ],
        OUT / "build.log",
    )
    binp = lambda n: next(p for p in (bd / "bin" / n, bd / n) if p.exists())  # noqa: E731
    lib_candidates = list(bd.glob("**/libcrispasr.so*")) + list(bd.glob("**/libcrispasr.dylib"))
    lib_path = next(p for p in lib_candidates if p.is_file() and not p.is_symlink())

    # Build the existing first-step logit probe against libcrispasr
    probe_bin = SCR / "thewhisper-logit-probe"
    run(
        [
            "c++", "-std=c++17", "-O2",
            ROOT / "tests/fixtures/thewhisper-logit-probe.cpp",
            "-I", ROOT / "include", "-I", ROOT / "ggml/include",
            str(lib_path), f"-Wl,-rpath,{lib_path.parent}",
            "-o", str(probe_bin),
        ],
        OUT / "probe-build.log",
    )

    from huggingface_hub import snapshot_download
    md = Path(snapshot_download(REPO, revision=REVISION, local_dir=SCR / "hf", allow_patterns=SOURCE_FILES))
    got = sha256(md / "model.safetensors")
    res["safetensors_sha256"] = got
    if got != WEIGHTS_SHA256:
        raise SystemExit(f"safetensors sha256 {got} != pinned {WEIGHTS_SHA256}")

    # Convert F16 legacy GGML .bin via models/convert-h5-to-ggml.py
    # convert-h5-to-ggml.py only reads <dir_whisper>/whisper/assets/mel_filters.npz.
    whisper_assets_root = SCR / "whisper_assets"
    mel_filters_path = whisper_assets_root / "whisper" / "assets" / "mel_filters.npz"
    if not mel_filters_path.is_file():
        mel_filters_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/openai/whisper/ba3f3cd54b0e5b8ce1ab3de13e32122d0d5f98ab/whisper/assets/mel_filters.npz",
            str(mel_filters_path),
        )

    conv_dir = SCR / "converted"
    conv_dir.mkdir(exist_ok=True)
    run(
        [sys.executable, ROOT / "models/convert-h5-to-ggml.py", md, whisper_assets_root, conv_dir],
        OUT / "convert.log",
    )
    bins = {"f16": SCR / f"{STEM}-f16.bin"}
    shutil.move(str(conv_dir / "ggml-model.bin"), bins["f16"])
    with bins["f16"].open("rb") as f:
        hdr = struct.unpack("<12i", f.read(48))
    if hdr[0] != 0x67676D6C or hdr[10:] != (128, 1):
        raise SystemExit(f"unexpected GGML header: {hdr}")

    for q in QUANTS[1:]:
        bins[q] = SCR / f"{STEM}-{q}.bin"
        run([binp("crispasr-legacy-quantize"), bins["f16"], bins[q], q], OUT / f"quantize-{q}.log")
    for q, p in bins.items():
        res["quants"][q] = {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}

    # Reference outputs in a clean subprocess
    ref_json = SCR / "ref.json"
    run(
        [sys.executable, __file__, "--ref", str(md), str(ref_json)] + [str(ROOT / s) for _, s in CASES],
        OUT / "ref.log",
    )
    refs = json.loads(ref_json.read_text())

    import numpy as np
    failures: list[str] = []
    for name, sample in CASES:
        sample_abs = str(ROOT / sample)
        ref = refs[sample_abs]
        c = res["cases"].setdefault(name, {
            "sample": sample,
            "reference_text_auto": ref["text_auto"],
            "reference_text_en": ref["text_en"],
        })
        ref_logits = np.fromfile(ref["logits_file"], dtype="<f4")
        prefill_csv = ",".join(str(x) for x in ref["prefill_ids"])

        for q in QUANTS:
            r = c.setdefault(q, {})
            # First-step logits check on exact reference mel + prefill
            nat_logits_path = SCR / f"nat-{name}-{q}.logits.f32"
            run(
                [
                    probe_bin, bins[q], ref["mel_file"],
                    str(ref["n_mels"]), str(ref["n_frames"]),
                    prefill_csv, nat_logits_path, str(min(4, os.cpu_count() or 2)),
                ],
                OUT / f"probe-{name}-{q}.log",
            )
            nat_logits = np.fromfile(nat_logits_path, dtype="<f4")
            cos = cosine_sim(nat_logits, ref_logits)
            top1_match = int(np.argmax(nat_logits)) == int(np.argmax(ref_logits))
            r["logits_cos"] = round(cos, 6)
            r["top1_match"] = top1_match
            if q == "f16" and (cos < 0.999 or not top1_match):
                failures.append(f"{name}/f16: logits cos={cos:.6f} top1_match={top1_match}")

            for mode, lang, want in (
                ("auto", None, ref["text_auto"]),
                ("en", "en", ref["text_en"]),
            ):
                cmd = [binp("crispasr"), "--backend", "thewhisper", "-m", bins[q], "-f", ROOT / sample, "-nt", "-np", "-d", "30000"]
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
                if q == "f16" and m["cer_vs_ref"] is not None and m["cer_vs_ref"] > 0.02:
                    failures.append(f"{name}/{mode}/f16: CER vs ref {m['cer_vs_ref']:.4f}")

    # C ABI Session smoke test on Q4_K (verifies non-CLI auto-detection + binding path)
    session_out = SCR / "session-q4_k.json"
    run(
        [
            sys.executable, ROOT / "tools/ci-heavy/thewhisper_623_session.py",
            str(lib_path), str(bins["q4_k"]), str(ROOT / "samples/jfk.wav"), "en", str(session_out),
        ],
        OUT / "session-q4_k.log",
    )
    sess = json.loads(session_out.read_text())
    sess_wer = wer(sess.get("text", ""), JFK)
    res["session_q4_k"] = {"text": sess.get("text", ""), "wer_vs_human": round(sess_wer, 4)}
    if sess_wer > 0.10:
        failures.append(f"session/q4_k: WER {sess_wer:.3f}")

    res["failures"] = failures
    (OUT / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    lines = [
        f"## {REPO} @ {REVISION[:12]}, reference: transformers fp32", "",
        "| case | lang | quant | logits cos | top1 | CER vs ref | WER vs human | CLI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, c in res["cases"].items():
        for mode in ("auto", "en"):
            for q in QUANTS:
                r = c[q]
                m = r[mode]
                w, x = m.get("wer_vs_human"), m["cer_vs_ref"]
                lines.append(
                    f"| {name} | {mode} | {q} | {r['logits_cos']} | {r['top1_match']} | "
                    f"{'' if x is None else round(x, 4)} | {'' if w is None else round(w, 4)} | "
                    f"{m['cli_text'][:60]} |"
                )
    lines += [
        "",
        f"C ABI Session (Q4_K, jfk): WER={res['session_q4_k']['wer_vs_human']} — `{res['session_q4_k']['text'][:80]}`",
        "",
        "| file | MB | sha256 |", "|---|---|---|",
    ]
    lines += [f"| {v['name']} | {v['bytes'] / 1e6:.0f} | {v['sha256']} |" for v in res["quants"].values()]
    lines += ["", f"failures: {failures or 'none'}"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if failures:
        return 1

    table = "\n".join(
        f"| `{v['name']}` | {v['bytes'] / 1e9:.2f} GB | `{v['sha256']}` |"
        for v in res["quants"].values()
    )
    jfk = res["cases"]["jfk"]
    wers = ", ".join(f"{q.upper()} {jfk[q]['en']['wer_vs_human']:.3f}" for q in QUANTS)
    coss = ", ".join(f"{q.upper()} {jfk[q]['logits_cos']:.6f}" for q in QUANTS)
    readme = f"""---
license: cc-by-4.0
base_model: {REPO}
base_model_relation: quantized
language: [multilingual]
pipeline_tag: automatic-speech-recognition
tags: [ggml, whisper, asr, multilingual, crispasr]
---
# TheWhisper Large v3 Turbo GGML

GGML conversions of [{REPO}](https://huggingface.co/{REPO}) (CC-BY-4.0, revision `{REVISION}`) for
[CrispASR](https://github.com/CrispStrobe/CrispASR). TheWhisper Large v3 Turbo is a Whisper large-v3-turbo
checkpoint (32 encoder layers, 4 decoder layers, 128 mel bins) by **TheStageAI**; all credit for the model
goes to them. Licence: CC-BY-4.0, as the original. These files are unmodified conversions of the standard
root checkpoint (not the proprietary Elastic SDK engines): weights are cast or quantized, nothing is retrained.

| file | size | sha256 |
|---|---|---|
{table}

Converted with `models/convert-h5-to-ggml.py`; Q8_0 / Q4_K with `crispasr-legacy-quantize`.

## Usage

```bash
crispasr --backend whisper -m {STEM}-q4_k.bin -f audio.wav
crispasr --backend thewhisper -m auto -f audio.wav              # downloads the Q4_K
```

## Validation

Checked against `transformers` `WhisperForConditionalGeneration` (fp32) on `samples/jfk.wav` (11 s) and
`samples/multispeaker.wav` (31 s), with CrispASR `tools/ci-heavy/thewhisper_publish.py`:

- first-step logits cosine similarity on JFK: {coss};
- JFK WER (`-l en`): {wers};
- C ABI `Session` (`crispasr_session_open` + `crispasr_session_transcribe`) verified on Q4_K (WER {res['session_q4_k']['wer_vs_human']:.3f}).
"""
    if "--export-ggml" in sys.argv[1:]:
        ed = OUT / "ggml"
        ed.mkdir(exist_ok=True)
        for p in bins.values():
            shutil.move(str(p), ed / p.name)
        (ed / "README.md").write_text(readme)
        for v in res["quants"].values():
            if sha256(ed / v["name"]) != v["sha256"]:
                raise SystemExit(f"exported {v['name']} sha256 changed")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--ref":
        run_reference(sys.argv[2], sys.argv[3], sys.argv[4:])
        sys.exit(0)
    sys.exit(main())
