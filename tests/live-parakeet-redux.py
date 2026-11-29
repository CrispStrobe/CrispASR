#!/usr/bin/env python3
"""Exercise the exact compact Redux GGUF through the CrispASR C session ABI."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import wave


MODEL_SHA256 = "74f43ba852479e86e29df92cdbc89aa8215c7e8070f711be424ff466415b6184"
MODEL_BYTES = 159_121_504
EXPECTED = "and so my fellow americans ask not what your country can do for you ask what you can do for your country"
PACKED_WITNESS = b"264 resident TQ1_G128 tensors, 132120576 packed bytes"
DEVICE_NAMES = {"vulkan": rb"Vulkan\d+", "cuda": rb"CUDA\d+", "metal": rb"MTL\d+", "hexagon": rb"HTP\d+(?::\d+)?"}
CPU_RESIDENCY = b"compact Redux CPU: " + PACKED_WITNESS
CPU_PLACEMENT = b"compact Redux packed matmuls: backend=CPU device=264 total=264"


def has_device_placement(log, gpu_backend):
    return re.search(rb"compact Redux packed matmuls: backend=" + DEVICE_NAMES[gpu_backend] +
                     rb" device=264 total=264\b", log)


def normalized(text):
    return " ".join(re.findall(r"[a-z]+", text.lower()))


def bind(lib, name, returns, *args):
    fn = getattr(lib, "crispasr_" + name)
    fn.restype = returns
    fn.argtypes = args
    return fn


def exercise(library, model, wav, gpu_backend):
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if model.stat().st_size != MODEL_BYTES or digest != MODEL_SHA256:
        raise ValueError("incorrect compact Redux fixture (size or SHA-256 mismatch)")

    dll_dir = os.add_dll_directory(str(library.parent)) if os.name == "nt" else None
    try:
        lib = ct.CDLL(str(library))
        ptr, integer, string = ct.c_void_p, ct.c_int, ct.c_char_p
        detect = bind(lib, "detect_backend_from_gguf", integer, string, ct.POINTER(ct.c_char), integer)
        open_session = bind(lib, "session_open", ptr, string, integer)
        open_explicit = bind(lib, "session_open_explicit", ptr, string, string, integer)
        close_session = bind(lib, "session_close", None, ptr)
        transcribe = bind(lib, "session_transcribe", ptr, ptr, ct.POINTER(ct.c_float), integer)
        free_result = bind(lib, "session_result_free", None, ptr)
        count = bind(lib, "session_result_n_segments", integer, ptr)
        text = bind(lib, "session_result_segment_text", string, ptr, integer)
        t0 = bind(lib, "session_result_segment_t0", ct.c_int64, ptr, integer)
        t1 = bind(lib, "session_result_segment_t1", ct.c_int64, ptr, integer)
        if gpu_backend:
            bind(lib, "set_gpu_backend", None, string)(gpu_backend.encode())

        model_path = os.fsencode(model)
        backend = ct.create_string_buffer(64)
        rc = detect(model_path, backend, len(backend))
        if rc != len(b"parakeet") or backend.value != b"parakeet":
            raise ValueError(f"expected Redux auto-detection as parakeet, got rc={rc}, name={backend.value!r}")
        check_schema_guards(detect, open_explicit, close_session, model)

        with wave.open(str(wav)) as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("expected mono 16-bit PCM at 16000 Hz")
            n = audio.getnframes()
            words = (ct.c_int16 * n).from_buffer_copy(audio.readframes(n))
        pcm = (ct.c_float * n)(*(x / 32768.0 for x in words))

        session = open_session(model_path, 4)
        if not session:
            raise ValueError("CrispASR could not open the detected Redux model")
        try:
            result = transcribe(session, pcm, n)
            if not result:
                raise ValueError("CrispASR returned no result for the JFK speech fixture")
            try:
                segments = [(t0(result, i), t1(result, i), text(result, i).decode()) for i in range(count(result))]
            finally:
                free_result(result)
        finally:
            close_session(session)
    finally:
        if dll_dir is not None:
            dll_dir.close()

    print(json.dumps({"sha256": digest, "segments_cs": segments}))
    actual = normalized(" ".join(t for _, _, t in segments))
    if actual != EXPECTED:
        raise ValueError(f"JFK lexical transcript mismatch: {actual!r}")
    last_start = -1
    for start, end, _ in segments:
        if not (last_start <= start < end <= n / 160 + 8 and start >= 0):
            raise ValueError(f"invalid timestamp range: {start}–{end} cs")
        last_start = start
    # The pinned native-packed reference returns 24–1080 cs; allow at most two encoder frames of drift.
    if abs(segments[0][0] - 24) > 16 or abs(segments[-1][1] - 1080) > 16:
        raise ValueError("JFK segment bounds differ from the reference by more than two frames")


def check_schema_guards(detect, open_explicit, close_session, model):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    def write(variant, *extra):
        fields = (("general.architecture", "parakeet"), *extra)
        data = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(fields))
        data += b"".join(string(k) + struct.pack("<I", 8) + string(v) for k, v in fields)
        model = Path(directory) / (variant + ".gguf")
        model.write_bytes(data + b"\0" * (-len(data) % 32))
        return model

    with tempfile.TemporaryDirectory(prefix="crispasr-redux-schema-") as directory:
        for kind, variant in (("tdt", "tdt-0.6b-redux"), ("ctc", "tdt-other")):
            fixture = write(kind, ("stt.variant", variant), ("stt.parakeet.head_kind", kind))
            backend = ct.create_string_buffer(64)
            rc = detect(os.fsencode(fixture), backend, len(backend))
            if rc != 0 or backend.value:
                raise ValueError(f"unsupported external {kind} layout was not rejected: {rc}, {backend.value!r}")
        # Native Parakeet remains discoverable without external-format metadata.
        native = write("native")
        backend = ct.create_string_buffer(64)
        rc = detect(os.fsencode(native), backend, len(backend))
        if rc != len(b"parakeet") or backend.value != b"parakeet":
            raise ValueError(f"native Parakeet dispatch regressed: {rc}, {backend.value!r}")

        # A real matching tensor catalog is not enough when a frontend setting contradicts the fixed profile.
        with model.open("rb") as stream:
            header = stream.read(1024 * 1024)
        xscale = string("stt.parakeet.encoder.xscaling") + struct.pack("<I", 7)
        original = xscale + b"\x00"
        if header.count(original) != 1:
            raise ValueError("fixture does not contain the expected xscaling metadata")
        variant = Path(directory) / "incompatible-frontend.gguf"
        variant.write_bytes(header.replace(original, xscale + b"\x01", 1))
        rc = detect(os.fsencode(variant), backend, len(backend))
        if rc != 0 or backend.value:
            raise ValueError(f"unsupported Redux frontend was not rejected: {rc}, {backend.value!r}")

        mixed = Path(directory) / "mixed-metadata.gguf"
        native_field = string("parakeet.att_context_left") + struct.pack("<Ii", 5, 8)
        mixed.write_bytes(header[:16] + struct.pack("<Q", struct.unpack_from("<Q", header, 16)[0] + 1)
                          + native_field + header[24:] + b"\0" * 32)
        rc = detect(os.fsencode(mixed), backend, len(backend))
        if rc != 0 or backend.value:
            raise ValueError(f"mixed native/Redux metadata was not rejected: {rc}, {backend.value!r}")

        misplaced = Path(directory) / "unrecognized-packed.gguf"
        data = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1)
        data += string("general.architecture") + struct.pack("<I", 8) + string("parakeet")
        data += string("weight") + struct.pack("<IQIQ", 1, 256, 96, 0)
        misplaced.write_bytes(data + b"\0" * (-len(data) % 32 + 64))
        rc = detect(os.fsencode(misplaced), backend, len(backend))
        if rc != 0 or backend.value:
            raise ValueError(f"unrecognized packed layout was not rejected: {rc}, {backend.value!r}")
        for path, route in ((misplaced, b"parakeet"), (model, b"phonon2")):
            session = open_explicit(os.fsencode(path), route, 1)
            if session:
                close_session(session)
                raise ValueError(f"{path.name} opened through an unsupported {route.decode()} route")


def check_cli(cli, model, wav, env, gpu_backend, expect_cpu):
    base = [str(cli), "-t", "4", "-m", str(model), "-f", str(wav), "-l", "en"]
    if gpu_backend:
        base += ["--gpu-backend", gpu_backend]
    wrong = subprocess.run(base + ["--backend", "phonon2"], env=env, stdin=subprocess.DEVNULL, capture_output=True,
                           timeout=120)
    if wrong.returncode == 0 or PACKED_WITNESS in wrong.stderr:
        raise ValueError("CLI accepted compact Redux through the Phonon-2 route")
    with tempfile.TemporaryDirectory(prefix="crispasr-redux-cli-") as directory:
        output = Path(directory) / "result"
        run = subprocess.run(
            base + ["-ojf", "-of", str(output)],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
        )
        if run.returncode or PACKED_WITNESS not in run.stderr:
            raise ValueError(f"CLI failed or did not retain packed weights: {run.stderr.decode(errors='replace')}")
        if expect_cpu and CPU_RESIDENCY not in run.stderr:
            raise ValueError("CLI did not retain the packed encoder on CPU")
        if gpu_backend in DEVICE_NAMES and not expect_cpu and not has_device_placement(run.stderr, gpu_backend):
            raise ValueError(f"CLI did not run all packed projections on {gpu_backend}: {run.stderr.decode(errors='replace')}")
        segments = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))["transcription"]
        if normalized(" ".join(s["text"] for s in segments)) != EXPECTED:
            raise ValueError("CLI JFK lexical transcript mismatch")
        times = [(s["offsets"]["from"], s["offsets"]["to"]) for s in segments]
        if abs(times[0][0] - 240) > 160 or abs(times[-1][1] - 10800) > 160:
            raise ValueError("CLI JFK segment bounds differ from the reference by more than two frames")
        print(json.dumps({"cli_segments_ms": times}))


def check_encoder(probe, model, wav, env, gpu_backend, expect_cpu):
    run = subprocess.run([str(probe), str(model), str(wav), gpu_backend], env=env, capture_output=True, timeout=180)
    _, marker, candidate = run.stderr.partition(b"encoder-parity: candidate")
    sys.stdout.buffer.write(run.stdout)
    if run.returncode or not marker or PACKED_WITNESS not in candidate:
        raise ValueError(f"Encoder parity check failed: {run.stderr.decode(errors='replace')}")
    if expect_cpu or gpu_backend == "cpu":
        if CPU_RESIDENCY not in candidate or CPU_PLACEMENT not in candidate:
            raise ValueError("Encoder parity candidate did not retain and run all packed projections on CPU")
    elif not has_device_placement(candidate, gpu_backend):
        raise ValueError(f"Encoder parity candidate did not run all packed projections on {gpu_backend}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--wav", type=Path, default=Path(__file__).resolve().parents[1] / "samples/jfk.wav")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--encoder-probe", type=Path, help="also compare full CPU and candidate encoder outputs")
    parser.add_argument("--gpu-backend", choices=("cpu", *DEVICE_NAMES))
    parser.add_argument("--expect-cpu", action="store_true", help="require CPU residency even when an accelerator is requested")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.encoder_probe and not args.gpu_backend:
        parser.error("--encoder-probe requires an explicit --gpu-backend")
    if not args.worker:
        env = {**os.environ, "CRISPASR_PARAKEET_FFN": "blas", "CRISPASR_FC_FUSED_QKV": "1",
               "CRISPASR_PARAKEET_ENC_PROBE": "1"}
        run = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker"], env=env, capture_output=True,
                             timeout=120)
        sys.stdout.buffer.write(run.stdout)
        sys.stderr.buffer.write(run.stderr)
        if run.returncode:
            return 1
        if PACKED_WITNESS not in run.stderr:
            print("No evidence that the compact Redux encoder remained packed", file=sys.stderr)
            return 1
        if args.expect_cpu and CPU_RESIDENCY not in run.stderr:
            print("C session did not retain the packed encoder on CPU", file=sys.stderr)
            return 1
        if args.gpu_backend in DEVICE_NAMES and not args.expect_cpu and not has_device_placement(run.stderr, args.gpu_backend):
            print(f"C session did not run all packed projections on {args.gpu_backend}", file=sys.stderr)
            return 1
        try:
            if args.cli:
                check_cli(args.cli.resolve(), args.model.resolve(), args.wav.resolve(), env, args.gpu_backend, args.expect_cpu)
            if args.encoder_probe:
                check_encoder(args.encoder_probe.resolve(), args.model.resolve(), args.wav.resolve(), env,
                              args.gpu_backend, args.expect_cpu)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    try:
        exercise(args.library.resolve(), args.model.resolve(), args.wav.resolve(), args.gpu_backend)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
