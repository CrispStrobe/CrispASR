#!/usr/bin/env python3
"""#743 LFM3-Audio-2B: Python-blueprint reference dumps (crispasr-diff ref.gguf).

Runs `tools/dump_reference.py --backend lfm3-audio` (the checkpoint's own
trust_remote_code model + processor, float32, eager attention, the model
card's ASR generate() recipe) on the pinned revision for each clip, one
process per clip so peak RAM is one fp32 model copy (~8-9 GB of 16 GB), and:

  * checks every contracted stage of src/lfm3_audio.h is in the archive with
    the contracted shape and dtype;
  * prints and records the reference transcripts;
  * keeps each ref.gguf in the run artifact ($HEAVY_OUT/<stem>/ref.gguf);
  * with --upload, uploads each to the HF dataset
    cstr/crispasr-regression-fixtures at lfm3-audio/<stem>/ref.gguf and checks
    an anonymous readback against the local sha256.

Clips: samples/jfk.wav (English), samples/ko-369.wav (Korean, in-repo), and
the German FLEURS clip the regression manifest already pins
(fleurs-validation/de_de/1581.wav in cstr/crispasr-regression-fixtures).

  gh workflow run heavy-cpu.yml --ref <branch> -f script=tools/ci-heavy/lfm3_audio_refdump.py \\
     -f args=--upload -f timeout_minutes=240 \\
     -f pip="torch==2.11.0 transformers==5.27.1 jinja2>=3.1.6 numpy gguf==0.17.1 huggingface_hub safetensors requests"
"""
import hashlib
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "heavy-out"))
SCRATCH = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "heavy-scratch"))
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "tools"))

from reference_backends.lfm3_audio import (DEFAULT_REVISION, MODEL_ID, N_ENC_LAYERS,  # noqa: E402
                                           N_LLM_LAYERS, contracted_stages)

FIXTURES = "cstr/crispasr-regression-fixtures"
# the German clip lives in the fixtures MODEL repo at the revision tests/regression/manifest.json pins
FLEURS = ("cstr/crispasr-regression-fixtures", "0e0c4dfb541647af315f73c94c24c65394ccdabf",
          "fleurs-validation/de_de/1581.wav")
MAX_NEW = "1024"  # the model card's value; decode stops at <|im_end|>/<|text_end|>


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def swap():
    sw = SCRATCH / "swapfile"
    for cmd in (["sudo", "fallocate", "-l", "8G", str(sw)], ["sudo", "chmod", "600", str(sw)],
                ["sudo", "mkswap", str(sw)], ["sudo", "swapon", str(sw)]):
        subprocess.run(cmd, check=False, capture_output=True)


def summary(lines):
    with open(OUT / "summary.md", "a") as f:
        f.write("\n".join(lines) + "\n")


def check_archive(path):
    import gguf
    import numpy as np
    rd = gguf.GGUFReader(str(path))
    t = {x.name: x for x in rd.tensors}

    def meta(k):
        f = rd.fields.get(f"crispasr.ref.{k}")
        return None if f is None else bytes(f.parts[f.data[0]]).decode("utf-8")

    T_prompt = int(meta("n_prompt_tokens"))
    T_mel = int(meta("n_mel_frames"))
    T_enc = -(-T_mel // 8)
    n_gen = int(meta("n_generated_tokens"))
    want = {"mel": (T_mel, 128), "enc_downsample": (T_enc, 768), "enc_out": (T_enc, 768),
            "proj_out": (T_enc, 2048), "llm_input_embeds": (T_prompt, 2048), "llm_out_norm": (T_prompt, 2048),
            "llm_logits_last": (1, 128000), "prompt_token_ids": (1, T_prompt), "generated_token_ids": (1, n_gen)}
    want.update({f"enc_layer_{i}": (T_enc, 768) for i in range(N_ENC_LAYERS)})
    want.update({f"llm_layer_{i}": (T_prompt, 2048) for i in range(N_LLM_LAYERS)})
    stages, bad, shapes = contracted_stages(N_ENC_LAYERS, N_LLM_LAYERS), [], {}
    if n_gen == 0:
        stages.remove("generated_token_ids")
        bad.append("no generated tokens")
    for name in stages:
        x = t.get(name)
        if x is None:
            bad.append(f"missing {name}")
            continue
        shape = tuple(int(v) for v in reversed(x.shape))
        typ = "I32" if name.endswith("_token_ids") else "F32"
        shapes[name] = [list(shape), x.tensor_type.name]
        if shape != want[name] or x.tensor_type.name != typ:
            bad.append(f"{name}: {shape} {x.tensor_type.name} != {want[name]} {typ}")
        elif not np.isfinite(np.asarray(x.data)).all():
            bad.append(f"{name}: non-finite")
    keys = ("generated_text", "system_prompt", "model_revision", "model_commit", "prompt_text", "stop_reason",
            "eos_token_ids", "suppress_token_ids", "attn_implementation", "self_checks", "n_prompt_tokens",
            "n_generated_tokens", "transformers_version", "torch_version")
    return bad, shapes, {k: meta(k) for k in keys}


def main():
    upload = "--upload" in sys.argv[1:]
    swap()
    from huggingface_hub import hf_hub_download, snapshot_download
    clips = [
        ("jfk", ROOT / "samples" / "jfk.wav", "Perform ASR in English."),
        ("ko-369", ROOT / "samples" / "ko-369.wav", "Perform ASR in Korean."),
        ("fleurs-de_de-1581", Path(hf_hub_download(FLEURS[0], FLEURS[2], revision=FLEURS[1])),
         "Perform ASR in German."),
    ]
    # fetch once up front so the per-clip processes only read the cache
    snapshot_download(MODEL_ID, revision=DEFAULT_REVISION)
    env = {**os.environ, "LFM3_AUDIO_REVISION": DEFAULT_REVISION, "PYTHONPATH": str(ROOT / "tools")}
    results, ok = {}, True
    for stem, wav, prompt in clips:
        d = OUT / stem
        d.mkdir(exist_ok=True)
        ref = d / "ref.gguf"
        cmd = [sys.executable, "-u", str(ROOT / "tools" / "dump_reference.py"), "--backend", "lfm3-audio",
               "--model-dir", MODEL_ID, "--audio", str(wav), "--output", str(ref),
               "--system-prompt", prompt, "--max-new-tokens", MAX_NEW]
        print("+", " ".join(cmd), flush=True)
        with open(d / "dump.log", "w") as log:
            r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True, timeout=5400)
        tail = (d / "dump.log").read_text()[-4000:]
        rss_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
        print(tail, flush=True)
        if r.returncode != 0 or not ref.exists():
            ok = False
            results[stem] = {"rc": r.returncode, "error": "dump failed"}
            continue
        bad, shapes, meta = check_archive(ref)
        ok &= not bad
        results[stem] = {"rc": 0, "sha256": sha(ref), "bytes": ref.stat().st_size, "problems": bad,
                         "shapes": shapes, "meta": meta, "peak_rss_gb_children": round(rss_gb, 2),
                         "audio_sha256": sha(wav)}
        print(f"[{stem}] transcript: {meta['generated_text']!r}  stop={meta['stop_reason']}  "
              f"problems={bad}  peak_rss~{rss_gb:.1f} GB", flush=True)

    uploaded = {}
    if upload and ok:
        import requests
        from huggingface_hub import HfApi, hf_hub_url
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        for stem, res in results.items():
            remote = f"lfm3-audio/{stem}/ref.gguf"
            info = api.upload_file(path_or_fileobj=str(OUT / stem / "ref.gguf"), path_in_repo=remote,
                                   repo_id=FIXTURES, repo_type="dataset",
                                   commit_message=f"lfm3-audio #743: {stem} reference (LFM3-Audio-2B@{DEFAULT_REVISION[:8]})")
            rev = info.oid
            s = requests.Session()
            s.trust_env = False
            h = hashlib.sha256()
            resp = s.get(hf_hub_url(FIXTURES, remote, repo_type="dataset", revision=rev), stream=True, timeout=300)
            resp.raise_for_status()
            for b in resp.iter_content(1 << 20):
                h.update(b)
            match = h.hexdigest() == res["sha256"]
            ok &= match
            uploaded[stem] = {"path": remote, "commit": rev, "anonymous_readback_sha256_match": match}
            print(f"[{stem}] uploaded {FIXTURES}:{remote} @ {rev} readback={'ok' if match else 'MISMATCH'}", flush=True)
    elif upload:
        print("not uploading: a dump or archive check failed", flush=True)

    (OUT / "lfm3_audio_refdump.json").write_text(json.dumps(
        {"model": MODEL_ID, "revision": DEFAULT_REVISION, "clips": results, "uploaded": uploaded, "ok": ok},
        ensure_ascii=False, indent=1))
    lines = ["## #743 LFM3-Audio-2B reference dumps", "",
             f"`{MODEL_ID}` @ `{DEFAULT_REVISION}`, float32, eager attention, model-card ASR recipe.", "",
             "| clip | system prompt | transcript | stop | T_prompt | n_gen | sha256 | problems |",
             "|---|---|---|---|---|---|---|---|"]
    for (stem, _, prompt) in clips:
        res = results.get(stem, {})
        m = res.get("meta") or {}
        lines.append(f"| {stem} | {prompt} | {m.get('generated_text', '')} | {m.get('stop_reason', '')} | "
                     f"{m.get('n_prompt_tokens', '')} | {m.get('n_generated_tokens', '')} | "
                     f"`{res.get('sha256', '')[:16]}` | {'; '.join(res.get('problems', [])) or res.get('error', 'none')} |")
    if uploaded:
        lines += ["", "Uploaded (dataset):"] + [f"- `{FIXTURES}:{u['path']}` @ `{u['commit']}` readback "
                                                 f"{'ok' if u['anonymous_readback_sha256_match'] else 'MISMATCH'}"
                                                 for u in uploaded.values()]
    summary(lines)
    if not ok:
        raise SystemExit("a dump, archive check or upload readback failed")


if __name__ == "__main__":
    main()
