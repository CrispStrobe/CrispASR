#!/usr/bin/env python3
"""#744 Haas-ja-v1.5: Python-blueprint reference dumps (crispasr-diff ref.gguf), per mode.

Runs `tools/dump_haas_reference.py --nemo ... --mode <m>`, i.e. the checkpoint
through third-intelligence/Haas-ASR's own `haas_asr.load_model` (NeMo restore +
haas_asr's KDA prediction network, modes and speaker condition; float32, CPU,
torch KDA backend) and `haas_asr.transcribe` (NeMo greedy_batch), for each clip
and each mode (verbatim = the default, zero mode vector; intended = the learned
vector). One process per dump. Then:

  * verifies the .nemo against its HF LFS sha256 before use;
  * checks every stage is in the archive with the expected shape, finite, and
    that decoder_mode_term is zero for verbatim and non-zero for intended;
  * prints and records both transcripts per clip (and whether they differ);
  * keeps each archive in the run artifact ($HEAVY_OUT/<stem>/ref-<mode>.gguf);
  * with --upload, uploads each to the HF dataset cstr/crispasr-regression-fixtures
    at haas-ja-v1.5/<stem>/ref-<mode>.gguf and checks an anonymous readback
    against the local sha256.

Clip: the Japanese fixture the regression manifest pins for haas-ja-v1.0
(parakeet-tdt-0.6b-ja/reazon_baseball_14s/audio.wav in the fixtures MODEL repo at
the manifest's fixtures revision). The repo has no in-tree Japanese sample and the
manifest pins no FLEURS ja clip.

  gh workflow run heavy-cpu.yml --ref <branch> -f script=tools/ci-heavy/haas_ja_v15_refdump.py \\
     -f args=--upload -f timeout_minutes=240 \\
     -f pip="torch==2.14.0 git+https://github.com/third-intelligence/Haas-ASR.git@e8764a8b01a3db66b1260eb43b424c3a3536828a gguf==0.17.1 huggingface_hub soundfile requests"
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("HEAVY_OUT", ROOT / "heavy-out"))
SCRATCH = Path(os.environ.get("HEAVY_SCRATCH", ROOT / "heavy-scratch"))
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH.mkdir(parents=True, exist_ok=True)

MODEL_ID = "third-intelligence/Haas-ja-v1.5"
MODEL_REVISION = "47249ad0723ee1c8863f5c992325f7e83c69c6d0"
NEMO_FILE = "Haas-ja-v1.5.nemo"
NEMO_SHA256 = "1c1f202b7d832883c6e12e4866ef90cf3d4c1e30a46ce4f0a4616b5b7c81289d"  # HF LFS oid
HAAS_ASR_COMMIT = "e8764a8b01a3db66b1260eb43b424c3a3536828a"
FIXTURES = "cstr/crispasr-regression-fixtures"
CLIPS = [
    # (stem, repo, repo_type, revision, path) - revision = tests/regression/manifest.json fixtures.revision
    ("reazon_baseball_14s", FIXTURES, "model", "70853acda3351e3456f7ed53bd5845a221a6de69",
     "parakeet-tdt-0.6b-ja/reazon_baseball_14s/audio.wav"),
]
MODES = ("verbatim", "intended")
N_LAYERS, D_MODEL, PRED_HIDDEN, JOINT_HIDDEN, N_JOINT_OUT = 24, 1024, 640, 640, 3072 + 1 + 5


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


def check_archive(path, mode):
    import gguf
    import numpy as np
    rd = gguf.GGUFReader(str(path))
    t = {x.name: x for x in rd.tensors}

    def meta(k):
        f = rd.fields.get(f"crispasr.reference.{k}")
        return None if f is None else bytes(f.parts[f.data[0]]).decode("utf-8")

    bad, shapes = [], {}

    def shape_of(name):
        return tuple(int(v) for v in reversed(t[name].shape))

    for need in ("mel_spectrogram", "encoder_output"):
        if need not in t:
            return [f"missing {need}"], {}, {}
    T_mel = shape_of("mel_spectrogram")[0]
    T_enc = shape_of("encoder_output")[0]
    want = {"mel_spectrogram": (T_mel, 128), "encoder_output": (T_enc, D_MODEL),
            "pre_encode_output": (T_enc, D_MODEL), "encoder_output_projected": (T_enc, JOINT_HIDDEN),
            "decoder_sos": (PRED_HIDDEN,), "joint_sos_t0": (N_JOINT_OUT,), "decoder_mode_term": (PRED_HIDDEN,)}
    want.update({f"encoder_layer_{i}": (T_enc, D_MODEL) for i in range(N_LAYERS)})
    if T_enc != -(-T_mel // 8):
        bad.append(f"T_enc {T_enc} != ceil(T_mel {T_mel} / 8)")
    for name, shp in want.items():
        if name not in t:
            bad.append(f"missing {name}")
            continue
        got = shape_of(name)
        shapes[name] = [list(got), t[name].tensor_type.name]
        data = np.asarray(t[name].data)
        if got != shp or t[name].tensor_type.name != "F32":
            bad.append(f"{name}: {got} {t[name].tensor_type.name} != {shp} F32")
        elif not np.isfinite(data).all():
            bad.append(f"{name}: non-finite")
    if "decoder_mode_term" in t:
        norm = float(np.linalg.norm(np.asarray(t["decoder_mode_term"].data)))
        if (mode == "verbatim") != (norm == 0.0):
            bad.append(f"decoder_mode_term |m|={norm} for mode {mode}")
        shapes["decoder_mode_term_norm"] = norm
    if "token_ids" not in t:
        bad.append("missing token_ids")
    m = {k: meta(k) for k in ("transcript", "mode", "model_class", "haas_asr_version", "nemo_version",
                              "torch_version", "recipe")}
    if m["mode"] != mode:
        bad.append(f"archive mode {m['mode']!r} != {mode!r}")
    if not m["transcript"]:
        bad.append("empty transcript")
    return bad, shapes, m


def main():
    upload = "--upload" in sys.argv[1:]
    swap()
    from huggingface_hub import hf_hub_download
    nemo = Path(hf_hub_download(MODEL_ID, NEMO_FILE, revision=MODEL_REVISION))
    nemo_sha = sha(nemo)
    if nemo_sha != NEMO_SHA256:
        raise SystemExit(f"{NEMO_FILE} sha256 {nemo_sha} != LFS oid {NEMO_SHA256}")
    print(f"{NEMO_FILE} sha256 ok ({nemo.stat().st_size} bytes)", flush=True)
    try:
        from importlib.metadata import version
        print(f"haas-asr {version('haas-asr')}  nemo-toolkit {version('nemo-toolkit')}  "
              f"torch {version('torch')}  flash-linear-attention {version('flash-linear-attention')}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"version query failed: {e}", flush=True)

    env = {**os.environ, "HAAS_KDA_BACKEND": "torch", "PYTHONPATH": str(ROOT / "tools")}
    results, ok = {}, True
    clips = []
    for stem, repo, rtype, rev, path in CLIPS:
        wav = Path(hf_hub_download(repo, path, revision=rev, repo_type=rtype))
        clips.append((stem, wav))
    for stem, wav in clips:
        d = OUT / stem
        d.mkdir(exist_ok=True)
        for mode in MODES:
            key = f"{stem}/{mode}"
            ref = d / f"ref-{mode}.gguf"
            cmd = [sys.executable, "-u", str(ROOT / "tools" / "dump_haas_reference.py"), "--nemo", str(nemo),
                   "--mode", mode, "--audio", str(wav), "--output", str(ref)]
            print("+", " ".join(cmd), flush=True)
            with open(d / f"dump-{mode}.log", "w") as log:
                r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True, timeout=5400)
            print((d / f"dump-{mode}.log").read_text()[-4000:], flush=True)
            if r.returncode != 0 or not ref.exists():
                ok = False
                results[key] = {"rc": r.returncode, "error": "dump failed"}
                continue
            bad, shapes, meta = check_archive(ref, mode)
            ok &= not bad
            results[key] = {"rc": 0, "sha256": sha(ref), "bytes": ref.stat().st_size, "problems": bad,
                            "shapes": shapes, "meta": meta, "audio_sha256": sha(wav)}
            print(f"[{key}] transcript: {meta.get('transcript')!r}  problems={bad}", flush=True)

    texts = {stem: {m: (results.get(f"{stem}/{m}", {}).get("meta") or {}).get("transcript") for m in MODES}
             for stem, _ in clips}

    uploaded = {}
    if upload and ok:
        import requests
        from huggingface_hub import HfApi, hf_hub_url
        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        for key, res in results.items():
            stem, mode = key.split("/")
            remote = f"haas-ja-v1.5/{stem}/ref-{mode}.gguf"
            info = api.upload_file(path_or_fileobj=str(OUT / stem / f"ref-{mode}.gguf"), path_in_repo=remote,
                                   repo_id=FIXTURES, repo_type="dataset",
                                   commit_message=f"haas-ja-v1.5 #744: {stem} {mode} reference "
                                                  f"(Haas-ja-v1.5@{MODEL_REVISION[:8]}, Haas-ASR@{HAAS_ASR_COMMIT[:8]})")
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
            uploaded[key] = {"path": remote, "commit": rev, "anonymous_readback_sha256_match": match}
            print(f"[{key}] uploaded {FIXTURES}:{remote} @ {rev} readback={'ok' if match else 'MISMATCH'}", flush=True)
    elif upload:
        print("not uploading: a dump or archive check failed", flush=True)

    (OUT / "haas_ja_v15_refdump.json").write_text(json.dumps(
        {"model": MODEL_ID, "revision": MODEL_REVISION, "nemo_sha256": nemo_sha, "haas_asr_commit": HAAS_ASR_COMMIT,
         "clips": results, "transcripts": texts, "uploaded": uploaded, "ok": ok}, ensure_ascii=False, indent=1))
    lines = ["## #744 Haas-ja-v1.5 reference dumps", "",
             f"`{MODEL_ID}` @ `{MODEL_REVISION}` (nemo sha256 `{nemo_sha[:16]}`), Haas-ASR `{HAAS_ASR_COMMIT[:8]}`, "
             "float32 CPU, `haas_asr.transcribe` (NeMo greedy_batch).", "",
             "| clip | mode | transcript | sha256 | problems |", "|---|---|---|---|---|"]
    for key, res in results.items():
        stem, mode = key.split("/")
        m = res.get("meta") or {}
        lines.append(f"| {stem} | {mode} | {m.get('transcript', '')} | `{res.get('sha256', '')[:16]}` | "
                     f"{'; '.join(res.get('problems', [])) or res.get('error', 'none')} |")
    for stem, t in texts.items():
        lines.append(f"\n{stem}: verbatim and intended transcripts "
                     f"{'are identical' if t['verbatim'] == t['intended'] else 'differ'}.")
    if uploaded:
        lines += ["", "Uploaded (dataset):"] + [f"- `{FIXTURES}:{u['path']}` @ `{u['commit']}` readback "
                                                 f"{'ok' if u['anonymous_readback_sha256_match'] else 'MISMATCH'}"
                                                 for u in uploaded.values()]
    summary(lines)
    if not ok:
        raise SystemExit("a dump, archive check or upload readback failed")


if __name__ == "__main__":
    main()
