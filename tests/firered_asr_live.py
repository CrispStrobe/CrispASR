#!/usr/bin/env python3
"""Exercise FireRed's auxiliary CTC grid and greedy device decoder with a real GGUF.

Run with PYTHONPATH=python and pass the FireRedASR2-AED model, shared library,
CLI, and the GPU backend to qualify.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import wave

import numpy as np

from crispasr import Session, set_gpu_backend


ROOT = Path(__file__).resolve().parents[1]
DECODER = "CRISPASR_FIRERED_GPU_DECODER"
EXPECTED_PHRASES = {
    "paraformer_zh.wav": ("绝对正义", "相对正义"),
    "jfk.wav": ("MY FELLOW AMERICANS", "YOUR COUNTRY"),
}


def pcm_from_wav(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768


def text(segments):
    return " ".join("".join(seg.text for seg in segments).split())


def check_session(model, lib, gpu, cases, compare=None):
    results = {}
    with Session(str(model), backend="firered-asr", n_threads=2, use_gpu=gpu,
                 verbosity=int(gpu), lib_path=str(lib)) as session:
        session.set_beam_size(1)
        vocab = session.ctc_vocab()
        assert vocab and len(vocab) == 8667 and vocab[0] == "<blank>"
        for path, pcm in cases:
            session.set_return_logits(False)
            before = session.transcribe(pcm)
            segments, logits = session.transcribe_with_logits(pcm)
            assert text(before) == text(segments) and text(segments)
            assert before[0].tokens and segments[0].tokens
            assert all(t.start is None and t.end is None for seg in segments for t in seg.tokens)
            assert all(0 < t.confidence <= 1 for seg in segments for t in seg.tokens)
            if gpu and os.environ.get(DECODER) == "1":
                assert any(t.confidence < 0.999 for seg in segments for t in seg.tokens)
            n_fbank_frames = (len(pcm) - 400) // 160 + 1
            assert logits is not None and logits.shape == ((n_fbank_frames + 3) // 4, len(vocab))
            assert logits.dtype == np.float32 and logits.flags.c_contiguous
            assert np.isfinite(logits).all() and np.ptp(logits) > 0
            peak = logits.max(axis=1)
            logsumexp = peak + np.log(np.exp(logits - peak[:, None]).sum(axis=1))
            assert np.any(np.abs(logsumexp) > 0.01)
            assert len(np.unique(np.argmax(logits, axis=1))) > 1
            transcript = text(segments)
            assert all(phrase in transcript.upper() for phrase in EXPECTED_PHRASES[path.name]), transcript
            results[path.name] = transcript, logits
            if compare is not None:
                expected_text, expected_logits = compare[path.name]
                assert transcript == expected_text, (path.name, expected_text, transcript)
                np.testing.assert_allclose(logits, expected_logits, rtol=1e-4, atol=1e-4)
            print(json.dumps({"audio": path.name, "gpu": gpu, "decoder": os.environ.get(DECODER),
                              "shape": logits.shape, "text": transcript}, ensure_ascii=False), flush=True)
    return results


def check_cli(cli, model, backend, audio):
    with tempfile.TemporaryDirectory() as output:
        transcripts = {}
        for decoder, beam in (("0", 1), ("1", 1), ("1", 3)):
            stem = Path(output) / f"decoder-{decoder}-beam-{beam}"
            start = time.monotonic()
            run = subprocess.run([
                str(cli), "--backend", "firered-asr", "--gpu-backend", backend, "-m", str(model),
                "-f", str(audio), "-t", "2", "-bs", str(beam), "-nt", "-otxt", "-of", str(stem),
            ], env={**os.environ, DECODER: decoder, "CRISPASR_FIRERED_BENCH": "1"},
                capture_output=True, text=True, timeout=600)
            assert run.returncode == 0, run.stderr[-3000:]
            marker = next((line for line in run.stderr.splitlines() if "greedy decoder ran" in line), "")
            assert bool(marker) == (decoder == "1" and beam == 1), run.stderr[-3000:]
            transcript = " ".join(stem.with_suffix(".txt").read_text().split())
            assert transcript
            transcripts[decoder, beam] = transcript
            decoder_time = next((line.strip() for line in run.stderr.splitlines()
                                 if "firered_bench: decoder " in line), "")
            assert decoder_time, run.stderr[-3000:]
            print(json.dumps({"cli_decoder": decoder, "beam": beam, "seconds": time.monotonic() - start,
                              "decoder_stage": decoder_time, "device_evidence": marker,
                              "text": transcript}, ensure_ascii=False), flush=True)
        assert transcripts["0", 1] == transcripts["1", 1], transcripts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--gpu-backend", choices=("metal", "cuda", "vulkan"), required=True)
    args = parser.parse_args()
    model, lib, cli = (p.resolve(strict=True) for p in (args.model, args.lib, args.cli))
    paths = [ROOT / "samples" / name for name in EXPECTED_PHRASES]
    cases = [(path, pcm_from_wav(path)) for path in paths]
    os.environ[DECODER] = "0"
    check_session(model, lib, False, cases)
    set_gpu_backend(args.gpu_backend, lib_path=str(lib))
    hybrid = check_session(model, lib, True, cases)
    os.environ[DECODER] = "1"
    check_session(model, lib, True, cases, compare=hybrid)
    check_cli(cli, model, args.gpu_backend, paths[0])


if __name__ == "__main__":
    main()
