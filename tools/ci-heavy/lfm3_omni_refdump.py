#!/usr/bin/env python3
"""#743 LFM3-Omni-2B: Python-blueprint reference dumps (crispasr-diff ref.gguf).

Runs `tools/dump_reference.py --backend lfm3-omni` (the checkpoint's own
trust_remote_code model + processor, float32, eager attention, the Omni model
card's ASR recipe: system "Perform ASR in <Language>.", generate(
max_new_tokens=1024, generation_mode="text")) on the pinned revision, one
process per clip so peak RAM is one fp32 model copy, and:

  * checks every contracted stage of src/lfm3_audio.h is in the archive with
    the contracted shape and dtype, and that the prompt has the Omni shape
    (media span around the audio run, empty think block at the end);
  * records the reference transcripts;
  * keeps each ref.gguf in $HEAVY_OUT/<stem>/ref.gguf;
  * with --upload, uploads each to the HF dataset
    cstr/crispasr-regression-fixtures at lfm3-omni/<stem>/ref.gguf and checks
    an anonymous readback against the local sha256.

Clips: samples/jfk.wav (en), samples/ko-369.wav (ko), and the German FLEURS
clip tests/regression/manifest.json pins (fleurs-validation/de_de/1581.wav).

Probe (not uploaded): the language-free system prompt "Perform ASR." that
CrispASR uses without -l. It is documented on the LFM3-Audio card only; the
transcripts Omni produces with it are recorded in the summary.

  python tools/ci-heavy/lfm3_omni_refdump.py [--upload]
"""
import hashlib
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "heavy-out")) / "refdump"
SCRATCH = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "heavy-scratch"))
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "ci-heavy"))

from lfm3_audio_refdump import check_archive, sha  # noqa: E402
from reference_backends.lfm3_omni import DEFAULT_REVISION, MODEL_ID  # noqa: E402

FIXTURES = "cstr/crispasr-regression-fixtures"
FLEURS = ("cstr/crispasr-regression-fixtures", "0e0c4dfb541647af315f73c94c24c65394ccdabf",
          "fleurs-validation/de_de/1581.wav")
MAX_NEW = "1024"  # the Omni model card's value
OMNI_PROMPT_IDS = {"media_start": 125009, "media_end": 125010, "think": [124901, 124902], "audio": 125031}


def clips():
    from huggingface_hub import hf_hub_download
    de = Path(hf_hub_download(FLEURS[0], FLEURS[2], revision=FLEURS[1]))
    return [
        ("jfk", ROOT / "samples" / "jfk.wav", "Perform ASR in English."),
        ("ko-369", ROOT / "samples" / "ko-369.wav", "Perform ASR in Korean."),
        ("fleurs-de_de-1581", de, "Perform ASR in German."),
    ]


def prompt_shape_problems(path):
    import gguf
    import numpy as np
    rd = gguf.GGUFReader(str(path))
    t = {x.name: x for x in rd.tensors}
    ids = np.asarray(t["prompt_token_ids"].data).astype(int).reshape(-1).tolist()
    a = [i for i, v in enumerate(ids) if v == OMNI_PROMPT_IDS["audio"]]
    bad = []
    if not a or a != list(range(a[0], a[-1] + 1)):
        bad.append("audio placeholders not one contiguous run")
    elif ids[a[0] - 1] != OMNI_PROMPT_IDS["media_start"] or ids[a[-1] + 1] != OMNI_PROMPT_IDS["media_end"]:
        bad.append(f"audio run not wrapped in media span: {ids[a[0] - 1]} .. {ids[a[-1] + 1]}")
    if ids[-2:] != OMNI_PROMPT_IDS["think"]:
        bad.append(f"prompt does not end with <think></think>: {ids[-4:]}")
    return bad


def dump_one(stem, wav, prompt, env, d):
    d.mkdir(parents=True, exist_ok=True)
    ref = d / "ref.gguf"
    cmd = [sys.executable, "-u", str(ROOT / "tools" / "dump_reference.py"), "--backend", "lfm3-omni",
           "--model-dir", MODEL_ID, "--audio", str(wav), "--output", str(ref),
           "--system-prompt", prompt, "--max-new-tokens", MAX_NEW]
    print("+", " ".join(cmd), flush=True)
    with open(d / "dump.log", "w") as log:
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True, timeout=7200)
    print((d / "dump.log").read_text()[-3000:], flush=True)
    return r.returncode, ref


def main():
    upload = "--upload" in sys.argv[1:]
    from huggingface_hub import snapshot_download
    cl = clips()
    snapshot_download(MODEL_ID, revision=DEFAULT_REVISION)  # once, up front; the dumps read the cache
    env = {**os.environ, "LFM3_OMNI_REVISION": DEFAULT_REVISION, "PYTHONPATH": str(ROOT / "tools")}
    results, ok = {}, True
    for stem, wav, prompt in cl:
        rc, ref = dump_one(stem, wav, prompt, env, OUT / stem)
        rss_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
        if rc != 0 or not ref.exists():
            ok = False
            results[stem] = {"rc": rc, "error": "dump failed"}
            continue
        bad, shapes, meta = check_archive(ref)
        bad += prompt_shape_problems(ref)
        if meta.get("system_prompt") != prompt:
            bad.append(f"system_prompt {meta.get('system_prompt')!r} != {prompt!r}")
        ok &= not bad
        results[stem] = {"rc": 0, "sha256": sha(ref), "bytes": ref.stat().st_size, "problems": bad,
                         "shapes": shapes, "meta": meta, "peak_rss_gb_children": round(rss_gb, 2),
                         "audio": str(wav), "audio_sha256": sha(wav), "system_prompt": prompt}
        print(f"[{stem}] transcript: {meta['generated_text']!r}  stop={meta['stop_reason']}  problems={bad}",
              flush=True)

    # probe: the language-free prompt (documented on the LFM3-Audio card only)
    probes = {}
    for stem, wav, _ in (cl[0], cl[2]):
        rc, ref = dump_one(stem, wav, "Perform ASR.", env, OUT / "probe-no-language" / stem)
        if rc == 0 and ref.exists():
            _, _, meta = check_archive(ref)
            probes[stem] = {"system_prompt": "Perform ASR.", "transcript": meta["generated_text"],
                            "stop_reason": meta["stop_reason"], "n_generated_tokens": meta["n_generated_tokens"]}
        else:
            probes[stem] = {"error": f"dump rc={rc}"}
        print(f"[probe {stem}] 'Perform ASR.' -> {probes[stem]}", flush=True)

    uploaded = {}
    if upload and ok:
        import requests
        from huggingface_hub import HfApi, hf_hub_url
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        for stem, res in results.items():
            remote = f"lfm3-omni/{stem}/ref.gguf"
            info = api.upload_file(path_or_fileobj=str(OUT / stem / "ref.gguf"), path_in_repo=remote,
                                   repo_id=FIXTURES, repo_type="dataset",
                                   commit_message=f"lfm3-omni #743: {stem} reference (LFM3-Omni-2B@{DEFAULT_REVISION[:8]})")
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
            print(f"[{stem}] uploaded {FIXTURES}:{remote} @ {rev} readback={'ok' if match else 'MISMATCH'}",
                  flush=True)
    elif upload:
        print("not uploading: a dump or archive check failed", flush=True)

    (OUT / "lfm3_omni_refdump.json").write_text(json.dumps(
        {"model": MODEL_ID, "revision": DEFAULT_REVISION, "clips": results, "probe_no_language": probes,
         "uploaded": uploaded, "ok": ok}, ensure_ascii=False, indent=1))
    lines = ["## #743 LFM3-Omni-2B reference dumps", "",
             f"`{MODEL_ID}` @ `{DEFAULT_REVISION}`, float32, eager attention, Omni model-card ASR recipe "
             "(generation_mode=\"text\").", "",
             "| clip | system prompt | transcript | stop | T_prompt | n_gen | sha256 | problems |",
             "|---|---|---|---|---|---|---|---|"]
    for stem, _, prompt in cl:
        res = results.get(stem, {})
        m = res.get("meta") or {}
        lines.append(f"| {stem} | {prompt} | {m.get('generated_text', '')} | {m.get('stop_reason', '')} | "
                     f"{m.get('n_prompt_tokens', '')} | {m.get('n_generated_tokens', '')} | "
                     f"`{res.get('sha256', '')[:16]}` | {'; '.join(res.get('problems', [])) or res.get('error', 'none')} |")
    lines += ["", "Probe, system prompt `Perform ASR.` (not uploaded):"]
    lines += [f"- {k}: {v}" for k, v in probes.items()]
    if uploaded:
        lines += ["", "Uploaded (dataset):"] + [f"- `{FIXTURES}:{u['path']}` @ `{u['commit']}` readback "
                                                 f"{'ok' if u['anonymous_readback_sha256_match'] else 'MISMATCH'}"
                                                 for u in uploaded.values()]
    with open(OUT.parent / "summary.md", "a") as f:
        f.write("\n".join(lines) + "\n\n")
    print("\n".join(lines), flush=True)
    if not ok:
        raise SystemExit("a dump, archive check or upload readback failed")


if __name__ == "__main__":
    main()
