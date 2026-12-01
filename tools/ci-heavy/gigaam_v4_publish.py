#!/usr/bin/env python3
"""Convert, gate and publish the GigaAM-v4 GGUFs (PR #619).

For each head of ai-sage/GigaAM-v4 (revisions rnnt / ctc, heads e2e / raw)
writes an F16 and a Q8_0 GGUF with models/convert-gigaam-v4-to-gguf.py, runs
each through the real CLI on three clips (JFK, FLEURS en_us, FLEURS ru_ru) and
compares with the checkpoint's own decode (tools/reference_backends/gigaam.py).
Gate: F16 CER <= 0.02 and Q8_0 CER <= 0.10 vs PyTorch on every clip. Only
with --publish and every gate passing are the files uploaded to
cstr/gigaam-v4-GGUF, then read back anonymously and hash-checked.

  gh workflow run heavy-cpu.yml --ref main -f script=tools/ci-heavy/gigaam_v4_publish.py \\
     -f args=--publish -f pip="huggingface_hub safetensors gguf sentencepiece soundfile torch transformers" \\
     -f timeout_minutes=180
"""
import hashlib
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_controls_common as C  # noqa: E402

SRC = "ai-sage/GigaAM-v4"
REVS = {"rnnt": "9fe3ebf50c9e0cce5eed60d546938632238b6a96", "ctc": "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b"}
DEST = "cstr/gigaam-v4-GGUF"
FIX = ("cstr/crispasr-regression-fixtures", "0e0c4dfb541647af315f73c94c24c65394ccdabf")
GATE = {"f16": 0.02, "q8_0": 0.10}
NT = str(os.cpu_count() or 4)


def read_wav(p):
    with wave.open(str(p)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, p
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clips():
    from huggingface_hub import hf_hub_download
    out = {"jfk": C.ROOT / "samples" / "jfk.wav"}
    for k, f in (("en_us", "fleurs-validation/en_us/1620.wav"), ("ru_ru", "fleurs-validation/ru_ru/1554.wav")):
        out[k] = Path(hf_hub_download(FIX[0], f, revision=FIX[1], repo_type="dataset",
                                      cache_dir=str(C.SCRATCH / "hf")))
    return out


def reference(snap, head, audio):
    sys.path.insert(0, str(C.ROOT / "tools"))
    from reference_backends import gigaam as ref
    os.environ["GIGAAM_HEAD"] = head
    os.environ.pop("GIGAAM_REVISION", None)
    return ref.dump(model_dir=snap, audio=audio, stages={"generated_text"}, max_new_tokens=0)["generated_text"]


def readback(name, expected):
    import requests
    from huggingface_hub import hf_hub_url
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
    from huggingface_hub import snapshot_download
    bin_ = C.build_crispasr()
    wavs = clips()
    audio = {k: read_wav(p) for k, p in wavs.items()}
    gg = C.SCRATCH / "gguf"
    gg.mkdir(exist_ok=True)
    rows, files, ok = [], [], True
    for rev, sha_rev in REVS.items():
        snap = Path(snapshot_download(SRC, revision=sha_rev, cache_dir=str(C.SCRATCH / "hf")))
        for head in ("e2e", "raw"):
            refs = {k: reference(snap, head, a) for k, a in audio.items()}
            for q in ("f16", "q8_0"):
                name = f"gigaam-v4-{head}-{rev}-{q}.gguf"
                out = gg / name
                cmd = [sys.executable, C.ROOT / "models" / "convert-gigaam-v4-to-gguf.py", "--model", snap,
                       "--head", head, "--output", out] + (["--quant", "q8_0"] if q == "q8_0" else [])
                C.run(cmd, C.OUT / f"convert-{name}.log")
                for k, p in wavs.items():
                    r = C.cli(bin_, ["-m", out, "-f", p, "-np", "-t", NT], C.OUT / f"cli-{name}-{k}.log")
                    c = C.cer(refs[k], r["text"])
                    passed = r["rc"] == 0 and bool(r["text"]) and c <= GATE[q]
                    ok &= passed
                    rows.append(dict(file=name, clip=k, rc=r["rc"], cer=c, passed=passed, ref=refs[k], hyp=r["text"]))
                files.append(dict(name=name, bytes=out.stat().st_size, sha256=sha(out)))
    (C.OUT / "gigaam_v4.json").write_text(json.dumps(dict(rows=rows, files=files, ok=ok), ensure_ascii=False, indent=1))
    lines = ["## GigaAM-v4 GGUFs vs PyTorch", "", "| GGUF | clip | CER | pass |", "|---|---|---|---|"]
    lines += [f"| {r['file']} | {r['clip']} | {r['cer']} | {'yes' if r['passed'] else '**NO**'} |" for r in rows]
    lines += ["", "| file | MB | sha256 |", "|---|---|---|"]
    lines += [f"| {f['name']} | {f['bytes'] / 1e6:.0f} | {f['sha256']} |" for f in files]
    C.summary(lines)
    if not ok:
        raise SystemExit("gate failed; nothing published")
    if not publish:
        return
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN missing; gates passed but nothing published")
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(DEST, exist_ok=True)
    table = "\n".join(f"| `{f['name']}` | {f['bytes'] / 1e6:.0f} MB | `{f['sha256']}` |" for f in files)
    readme = f"""---
license: mit
base_model: {SRC}
tags: [gguf, asr, russian, english, crispasr]
---
# GigaAM-v4 GGUF

GGUF conversions of [{SRC}](https://huggingface.co/{SRC}) (MIT) for
[CrispASR](https://github.com/CrispStrobe/CrispASR) (`--backend gigaam`).
Source revisions: rnnt `{REVS['rnnt']}`, ctc `{REVS['ctc']}`.
One head per file: `e2e` is punctuated and cased, `raw` is lowercase without punctuation.

| file | size | sha256 |
|---|---|---|
{table}

Converted with `models/convert-gigaam-v4-to-gguf.py` (`--head e2e|raw`, `--quant q8_0`).
Every file was checked against the checkpoint's own PyTorch decode on three clips
(F16 CER <= 0.02, Q8_0 CER <= 0.10).

```bash
crispasr -m gigaam-v4-e2e-rnnt-q8_0.gguf -f audio.wav
```
"""
    (gg / "README.md").write_text(readme)
    api.upload_folder(repo_id=DEST, folder_path=str(gg), allow_patterns=["*.gguf", "README.md"],
                      commit_message="GigaAM-v4 GGUFs (CrispASR PR #619)")
    for f in files:
        readback(f["name"], f["sha256"])
    C.summary(["", f"Published to {DEST}; all {len(files)} files read back anonymously with matching sha256."])


if __name__ == "__main__":
    main()
