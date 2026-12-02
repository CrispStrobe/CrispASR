"""Hosted producer for the pinned ordinary Whisper checkpoint, not Elastic SDK.

The guarded orchestrator calls prepare; this module has no local execution entry.
Only COMPLETE.json certifies a finished producer. It does not certify native
parity, the vendor's optimized engines, other audio, hardware or performance.
"""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import wave

REPO = "TheStageAI/thewhisper-large-v3-turbo"
REVISION = "27cace36991425c1836e6c5bc7ed1010a313c74e"
WEIGHT_BYTES = 3235581408
WEIGHT_SHA256 = "e64bba564f1a50277c1731e5b7a4722a8fa6c1bde0c3da4759f642dec0533002"
SOURCE_FILES = (
    "README.md", "config.json", "generation_config.json", "preprocessor_config.json",
    "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
    "added_tokens.json", "normalizer.json", "merges.txt", "vocab.json", "model.safetensors",
)
RUNTIME_FILES = ("src/crispasr.cpp", "src/crispasr_c_api.cpp", "include/crispasr.h",
                 "include/crispasr_session.h")


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(root, scratch, out, run):
    """Produce model.bin, two original-reference cases, and a hashed manifest.

    run(argv, label, timeout=seconds) must log the child and raise on failure.
    Its caller sets cwd=root and enforces hosted CPU/resource admission.
    """
    root, scratch, out = Path(root).resolve(), Path(scratch).resolve(), Path(out).resolve()
    prepared = out / "prepared"
    _require(not prepared.exists(), "Refusing an existing prepared tree or stale completion marker")
    prepared.mkdir(parents=True)
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.update(USE_TF="0", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    _require(importlib.metadata.version("transformers") == "4.52.3", "Transformers4.52.3 required")
    packages = {name: importlib.metadata.version(name) for name in
                ("transformers", "torch", "numpy", "huggingface-hub", "safetensors", "openai-whisper",
                 "accelerate", "imageio-ffmpeg")}
    _require(packages["imageio-ffmpeg"] == "0.6.0", "Pinned imageio-ffmpeg0.6.0 required")
    import imageio_ffmpeg
    decoder = Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
    _require(decoder.is_file(), "Pinned audio decoder executable unavailable")
    run([str(decoder), "-version"], "audio-decoder-preflight", timeout=30)
    from huggingface_hub import snapshot_download

    source = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=list(SOURCE_FILES),
                                    cache_dir=str(scratch / "hf-cache")))
    _require(source.name == REVISION, "Snapshot path does not identify the pinned immutable revision")
    for name in SOURCE_FILES:
        _require((source / name).is_file() and (source / name).stat().st_size > 0,
                 f"Missing or empty pinned source file: {name}")
    weights = source / "model.safetensors"
    _require(weights.stat().st_size == WEIGHT_BYTES and _sha(weights) == WEIGHT_SHA256,
             "Source tensor bytes do not match retained HF API LFS size/SHA256")
    config = json.loads((source / "config.json").read_text())
    expected = {"model_type": "whisper", "num_mel_bins": 128, "d_model": 1280,
                "encoder_layers": 32, "decoder_layers": 4, "decoder_start_token_id": 50258}
    _require(all(config.get(k) == v for k, v in expected.items()), "Unexpected checkpoint architecture")
    card = (source / "README.md").read_text()
    _require("license: cc-by-4.0" in card, "Pinned card license identity changed")
    metadata_dir = prepared / "source_metadata"
    metadata_dir.mkdir()
    source_files = {}
    for name in SOURCE_FILES:
        source_files[name] = {"size": (source / name).stat().st_size, "sha256": _sha(source / name)}
        if name != "model.safetensors":
            shutil.copyfile(source / name, metadata_dir / name)

    # Conversion must finish and release its model before importing/loading ours.
    spec = importlib.util.find_spec("whisper")
    _require(spec is not None and spec.submodule_search_locations, "openai-whisper package missing")
    package_dir = Path(next(iter(spec.submodule_search_locations)))
    assets = package_dir / "assets" / "mel_filters.npz"
    _require(assets.is_file(), "Installed openai-whisper mel filters missing")
    converted = scratch / "converted"
    converted.mkdir(exist_ok=True)
    _require(not (converted / "ggml-model.bin").exists(), "Stale converter output")
    converter = root / "models/convert-h5-to-ggml.py"
    run([sys.executable, str(converter), str(source), str(package_dir.parent), str(converted)],
        "convert-f16", timeout=1800)
    model_path = prepared / "model.bin"
    shutil.move(str(converted / "ggml-model.bin"), model_path)
    with model_path.open("rb") as stream:
        header = struct.unpack("<12i", stream.read(48))
    _require(header[0] == 0x67676D6C and header[10:] == (128, 1), "Wrong converted model format")

    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(2)
    processor = WhisperProcessor.from_pretrained(str(source), local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        str(source), local_files_only=True, torch_dtype=torch.float32,
        attn_implementation="eager", low_cpu_mem_usage=True).to("cpu").eval()
    cases = []
    inputs = prepared / "inputs"
    inputs.mkdir()
    for name, language, fixture in (("jfk", "en", "jfk.mp3"), ("ko369", "ko", "ko-369.wav")):
        original = root / "samples" / fixture
        _require(original.is_file(), f"Missing repository audio fixture: {fixture}")
        audio = inputs / f"{name}.wav"
        run([str(decoder), "-v", "error", "-nostdin", "-y", "-i", str(original),
             "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(audio)],
            f"decode-{name}", timeout=120)
        with wave.open(str(audio), "rb") as wav:
            _require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000),
                     "Audio fixture is not16kHz mono signed16 PCM")
            pcm_bytes = wav.readframes(wav.getnframes())
        _require(len(pcm_bytes) > 0 and len(pcm_bytes) % 2 == 0, "Empty or invalid PCM")
        pcm = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        features = processor(pcm, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        mel = features.input_features.to(dtype=torch.float32, device="cpu")
        _require(tuple(mel.shape) == (1, 128, 3000) and bool(torch.isfinite(mel).all()),
                 "Unexpected/nonfinite reference feature tensor")
        prompt_pairs = processor.get_decoder_prompt_ids(language=language, task="transcribe", no_timestamps=True)
        _require([int(p[0]) for p in prompt_pairs] == list(range(1, len(prompt_pairs) + 1)),
                 "Noncontiguous decoder prompt positions")
        prefill = [int(model.config.decoder_start_token_id)] + [int(p[1]) for p in prompt_pairs]
        decoder_input = torch.tensor([prefill], dtype=torch.long, device="cpu")
        case_dir = prepared / "cases" / name
        case_dir.mkdir(parents=True)
        mel_path, logits_path = case_dir / "mel.f32", case_dir / "logits.f32"
        mel[0].numpy().astype("<f4").tofile(mel_path)
        flags = {"language": language, "task": "transcribe", "return_timestamps": False,
                 "do_sample": False, "num_beams": 1, "max_new_tokens": 128,
                 "forced_decoder_ids": None, "return_dict_in_generate": True, "output_scores": False}
        with torch.inference_mode():
            forward = model(input_features=mel, decoder_input_ids=decoder_input, use_cache=False, return_dict=True)
            logits = forward.logits[0, -1].float().cpu().numpy()
            _require(logits.shape == (int(model.config.vocab_size),) and np.isfinite(logits).all(),
                     "Nonfinite or wrong-shaped teacher-forced logits")
            logits.astype("<f4").tofile(logits_path)
            del forward
            generated = model.generate(input_features=mel, attention_mask=features.attention_mask,
                                       decoder_input_ids=decoder_input, **flags)
        ids = [int(x) for x in generated.sequences[0].cpu().tolist()]
        new_ids = ids[len(prefill):] if ids[:len(prefill)] == prefill else ids
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
        _require(all(isinstance(x, int) for x in eos_ids), "Invalid/missing EOS configuration")
        eos_observed = any(token in eos_ids for token in new_ids)
        hit_cap = len(new_ids) >= flags["max_new_tokens"] and not eos_observed
        _require(not hit_cap, "Reference hit max_new_tokens without EOS; refusing truncated acceptance")
        transcript = processor.batch_decode([ids], skip_special_tokens=True)[0].strip()
        _require(ids and transcript, "Empty reference generation")
        case = {"name": name, "language": language, "audio": audio.relative_to(prepared).as_posix(),
                "mel": mel_path.relative_to(prepared).as_posix(), "n_mels": 128, "n_frames": 3000,
                "prefill_tokens": prefill, "logits": logits_path.relative_to(prepared).as_posix(),
                "reference_text": transcript, "generated_ids": ids, "generation_flags": flags,
                "generated_new_tokens": len(new_ids), "eos_token_ids": eos_ids,
                "eos_observed": eos_observed, "hit_max_new_tokens_without_eos": hit_cap,
                "prompt_positions": prompt_pairs, "logits_shape": list(logits.shape),
                "source_audio": f"samples/{fixture}", "source_audio_sha256": _sha(original),
                "wav_sha256": _sha(audio), "pcm_sha256": hashlib.sha256(pcm_bytes).hexdigest(),
                "pcm_samples": len(pcm), "sample_rate": 16000, "pcm_format": "s16le"}
        _json(case_dir / "reference.json", case)
        cases.append(case)
        print(f"REFERENCE {name}/{language}: tokens={len(ids)} text={transcript!r}", flush=True)
    del model
    source_commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    ggml_revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD:ggml"], text=True).strip()
    runtime_hashes = {name: _sha(root / name) for name in RUNTIME_FILES}
    manifest = {"schema": "crispasr.thewhisper.reference.v1", "source_commit": source_commit,
                "model_repo": REPO, "model_revision": REVISION, "model": "model.bin",
                "model_sha256": _sha(model_path), "source_weights_sha256": WEIGHT_SHA256,
                "source_weights_bytes": WEIGHT_BYTES, "source_files": source_files,
                "license": "cc-by-4.0", "license_evidence": "source_metadata/README.md",
                "packages": packages, "device": "cpu", "dtype": "float32", "threads": 2,
                "attention_implementation": "eager", "ggml_revision": ggml_revision,
                "audio_decoder": {"package": "imageio-ffmpeg", "version": packages["imageio-ffmpeg"],
                                  "executable_sha256": _sha(decoder), "binary_name": decoder.name},
                "conversion_integrity": "Full converted binary SHA256 and format header checked; pinned "
                                        "source tensor size/SHA256 and tokenizer/config identities recorded; "
                                        "no converted tensor-payload equivalence audit claimed.",
                "runtime_source_sha256": runtime_hashes,
                "code": {"runtime_source_sha256": runtime_hashes, "converter_sha256": _sha(converter),
                         "producer_sha256": _sha(Path(__file__)), "mel_filters_sha256": _sha(assets)},
                "cases": cases,
                "scope": "Ordinary standard-checkpoint Transformers reference, not Elastic/SpeechKit SDK; "
                         "two clips only; no native, GPU, multilingual accuracy or performance acceptance."}
    _json(prepared / "metadata.json", manifest)
    manifest["files"] = {p.relative_to(prepared).as_posix(): _sha(p)
                         for p in sorted(prepared.rglob("*")) if p.is_file()}
    _json(prepared / "manifest.json", manifest)
    _json(prepared / "COMPLETE.json", {"manifest_sha256": _sha(prepared / "manifest.json"),
                                     "model_sha256": manifest["model_sha256"], "cases": len(cases)})
    return manifest
