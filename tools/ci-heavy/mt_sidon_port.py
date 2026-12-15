#!/usr/bin/env python3
"""MT-Sidon port (#675): convert, quantize, dump the reference, check parity.

Runs upstream's own Python code (github.com/sarulab-speech/Sidon, pinned) and the
native runtime on the same recordings and reports per stage and per speaker
track. Uploads nothing; the GGUFs and reference archives are in the artifact.

  gh workflow run heavy-cpu.yml --ref <branch> -f script=tools/ci-heavy/mt_sidon_port.py \\
    -f pip="torch==2.8.0 torchaudio==2.8.0 transformers==4.56.1 lightning descript-audio-codec==1.0.0 scipy \\
            safetensors huggingface_hub gguf soundfile omegaconf hydra-core peft torchmetrics"

On a CUDA machine, `--cuda` builds with CUDA and runs every check on both devices.

`--recipes` instead measures mixed-precision Q4_K recipes (crispasr-quantize --tensor-type rules) on the two
short recordings, to find what has to stay at higher precision: uniform Q4_K fails the predictor latents (cosine
0.971, SI-SDR -10 to 6 dB) while Q8_0 passes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ["HEAVY_OUT"])
SCRATCH = Path(os.environ["HEAVY_SCRATCH"])
SIDON_COMMIT = "9477054"
MODEL_REVISION = "ef5b08a3e1847e0fe448c3ea4ded6627c6c959b8"
DIARIZER_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
QUANTS = ("q8_0", "q4_k")
SR = 24000
CUDA = "--cuda" in sys.argv  # also build with CUDA and run every check on the GPU
RECIPES_MODE = "--recipes" in sys.argv

# name -> (base type, [--tensor-type rules, first match wins]). The quantizer already keeps the relative-position
# table, the feature projection and readout.head.2 at source precision for this arch.
_IO = [r"^(kernels|readout)\..*=q8_0", r"\.depthwise_conv\..*=q8_0"]
_EDGE = r"^predictor\.layers\.({first}|{last})\..*=q8_0"
_ATTN = r"\.self_attn\..*=q8_0"
_FFN = r"\.ffn[12]\..*"
RECIPES = {
    "q4_k": ("q4_k", []),
    "q4k-io": ("q4_k", [*_IO, _EDGE]),
    "q4k-io-attn": ("q4_k", [*_IO, _EDGE, _ATTN]),
    "q8-ffn-q4k": ("q8_0", [_FFN + "=q4_k"]),
    "q8-ffn-q6k": ("q8_0", [_FFN + "=q6_k"]),
    "q6_k": ("q6_k", []),
    "q5_k": ("q5_k", []),
    "q8_0": ("q8_0", []),
}
summary: list[str] = []


def say(text: str) -> None:
    print(text, flush=True)
    summary.append(text)
    (OUT / "summary.md").write_text("\n".join(summary) + "\n")


def run(*cmd, env=None, check=True, log: Path | None = None) -> subprocess.CompletedProcess:
    print("+", *map(str, cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], env={**os.environ, **(env or {})}, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log:
        log.write_text(r.stdout)
    print(r.stdout[-12000:], flush=True)
    if check and r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {cmd[0]}")
    return r


def load16(name: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(ROOT / "samples" / name, dtype="float32")
    assert sr == 16000 and x.ndim == 1
    return x


def make_audio(folder: Path) -> dict[str, Path]:
    """24 kHz mono PCM16 files, so neither side resamples the file itself."""
    import soundfile as sf
    import torch
    import torchaudio

    talk, jfk, zh = load16("multispeaker.wav"), load16("jfk.wav"), load16("paraformer_zh.wav")
    start = 3 * 16000
    overlap = np.zeros(max(len(jfk), start + len(zh)), np.float32)
    overlap[: len(jfk)] += 0.45 * jfk / np.abs(jfk).max()
    overlap[start: start + len(zh)] += 0.45 * zh / np.abs(zh).max()
    gap = np.zeros(10 * 16000, np.float32)
    long = np.concatenate([talk / np.abs(talk).max() * 0.9, overlap, gap] * 2 + [talk])
    files = {}
    for name, x in {"talk": talk, "overlap": overlap, "long": long}.items():
        y = torchaudio.functional.resample(torch.from_numpy(x), 16000, SR).clamp(-1, 1).numpy()
        files[name] = folder / f"{name}.wav"
        sf.write(files[name], y, SR, subtype="PCM_16")
        print(f"{name}: {len(y) / SR:.2f} s")
    return files


def reference(files: dict[str, Path], model_dir: Path, folder: Path) -> None:
    """Child process: stage archives for the short cases, upstream's tracks for all."""
    import soundfile as sf
    import torch

    sys.path.insert(0, str(ROOT / "tools"))
    import dump_reference
    from reference_backends import mt_sidon

    model = mt_sidon.load(model_dir)
    from sidon.dialoguesidon2.infer import prepare
    from sidon.mtsidon.infer import separate

    for name, path in files.items():
        x, sr = sf.read(path, dtype="float32")
        wave = torch.from_numpy(x)
        if name != "long":
            stages = mt_sidon.dump_24k(model, prepare(wave, sr)[0])
            for key, value in stages.items():
                print(name, key, value.shape, f"{np.linalg.norm(value):.6g}")
            dump_reference.write_gguf_archive(stages, {"backend": "mtsidon", "case": name},
                                              folder / f"mtsidon-ref-{name}.gguf")
        t = time.time()
        tracks = separate(model, wave, sr).numpy()
        print(f"{name}: {len(tracks)} speakers, {time.time() - t:.1f} s")
        np.save(folder / f"{name}.npy", tracks)


def sisdr(x: np.ndarray, ref: np.ndarray) -> float:
    n = min(len(x), len(ref))
    x, ref = x[:n].astype(np.float64), ref[:n].astype(np.float64)
    target = (x @ ref) / max(ref @ ref, 1e-30) * ref
    return 10 * np.log10(max(target @ target, 1e-30) / max(((x - target) ** 2).sum(), 1e-30))


def main() -> int:
    import soundfile as sf
    from huggingface_hub import hf_hub_download, snapshot_download

    work = SCRATCH / "mtsidon"
    models = OUT / "models"
    for d in (work, models):
        d.mkdir(parents=True, exist_ok=True)
    src = work / "Sidon"
    if not src.exists():
        run("git", "clone", "-q", "https://github.com/sarulab-speech/Sidon", src)
    run("git", "-C", src, "checkout", "-q", SIDON_COMMIT)
    model_dir = Path(snapshot_download("sarulab-speech/MT-Sidon", revision=MODEL_REVISION,
                                       allow_patterns=["*.json", "*.safetensors", "README*", "LICENSE*"]))
    diar_repo = "nvidia/Nemotron-3-Diarization"
    nemo = hf_hub_download(diar_repo, "Nemotron-3-Diarization.nemo", revision=DIARIZER_REVISION)
    diar_gguf = hf_hub_download(diar_repo, "Nemotron-3-Diarization.q8_0.gguf", revision=DIARIZER_REVISION)
    env = {"MT_SIDON_SRC": str(src / "src"), "MT_SIDON_DIARIZER": nemo, "CRISPASR_MTSIDON_DIARIZER": diar_gguf}

    f16 = models / "mt-sidon-f16.gguf"
    run(sys.executable, ROOT / "models/convert-mt-sidon-to-gguf.py", "--model", model_dir, "--sidon-src", src / "src",
        "--output", f16, log=OUT / "convert.log")

    audio = work / "audio"
    audio.mkdir(exist_ok=True)
    files = make_audio(audio)
    if RECIPES_MODE:  # the 147 s recording costs ~30 min per model on CPU; the short two show the effect
        files.pop("long")
    (work / "files.json").write_text(json.dumps({k: str(v) for k, v in files.items()}))
    run(sys.executable, __file__, "--reference", work / "files.json", model_dir, OUT, env=env, log=OUT / "reference.log")

    build = work / "build"
    run("cmake", "-S", ROOT, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
        "-DCRISPASR_BUILD_TESTS=OFF", "-DGGML_NATIVE=ON", "-DGGML_BLAS=OFF",
        *(["-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=native"] if CUDA else []), log=OUT / "cmake.log")
    run("cmake", "--build", build, "--target", "crispasr-cli", "crispasr-diff", "crispasr-quantize", "-j", str(os.cpu_count()),
        log=OUT / "build.log")

    def tool(name: str) -> Path:
        hits = [p for p in (build / "bin").rglob(name) if p.is_file()]
        if not hits:
            raise SystemExit(f"{name} was not built")
        return hits[0]

    failed = []
    import gguf

    n_layers = int(gguf.GGUFReader(f16).fields["mtsidon.predictor.layers"].parts[-1][0])
    edges = {"first": "0|1", "last": f"{n_layers - 2}|{n_layers - 1}"}
    say("| model | MB | device | case | speakers (ref) | SI-SDR vs upstream, dB | s |\n|---|---|---|---|---|---|---|")
    for dtype in (RECIPES if RECIPES_MODE else ("f16", *QUANTS)):
        path = models / f"mt-sidon-{dtype}.gguf"
        if RECIPES_MODE:
            base, rules = RECIPES[dtype]
            args = [a for r in rules for a in ("--tensor-type", r.format(**edges))]
            run(tool("crispasr-quantize"), f16, path, base, *args, log=OUT / f"quantize-{dtype}.log")
        elif dtype != "f16":
            run(tool("crispasr-quantize"), f16, path, dtype, log=OUT / f"quantize-{dtype}.log")
        for device in (("cuda", "cpu") if CUDA else ("cpu",)):
            gpu = device == "cuda"
            for case in ("talk", "overlap"):
                r = run(tool("crispasr-diff"), "mtsidon", path, OUT / f"mtsidon-ref-{case}.gguf", files[case],
                        env={**env, **({"CRISPASR_DIFF_GPU": "1"} if gpu else {})}, check=False,
                        log=OUT / f"diff-{dtype}-{device}-{case}.log")
                if r.returncode:
                    failed.append(f"diff {dtype} {device} {case}")
            for case, wav in files.items():
                stems = OUT / "tracks" / f"{dtype}-{device}"
                stems.mkdir(parents=True, exist_ok=True)
                t = time.time()
                r = run(tool("crispasr"), "--separate", "--backend", "mtsidon", "-m", path, "--diarize-model",
                        diar_gguf, "-f", wav, "--sep-output-dir", stems, *([] if gpu else ["--no-gpu"]), env=env,
                        check=False, log=OUT / f"cli-{dtype}-{device}-{case}.log")
                seconds = time.time() - t
                want = np.load(OUT / f"{case}.npy")
                got = sorted(stems.glob(f"{case}_speaker*.wav"))
                scores = [sisdr(sf.read(p, dtype="float32")[0], ref) for p, ref in zip(got, want)]
                say(f"| {dtype} | {path.stat().st_size / 1e6:.0f} | {device} | {case} | {len(got)} ({len(want)}) | "
                    f"{', '.join(f'{s:.1f}' for s in scores)} | {seconds:.0f} |")
                if r.returncode or len(got) != len(want):
                    failed.append(f"cli {dtype} {device} {case}")
    for case, wav in files.items():
        shutil.copy(wav, OUT / f"input-{case}.wav")
    run("sh", "-c", f"cd {models} && sha256sum *.gguf", log=OUT / "sha256.txt")
    say("\nFailed: " + (", ".join(failed) or "none"))
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--reference"]:
        reference({k: Path(v) for k, v in json.loads(Path(sys.argv[2]).read_text()).items()}, Path(sys.argv[3]),
                  Path(sys.argv[4]))
    else:
        sys.exit(main())
