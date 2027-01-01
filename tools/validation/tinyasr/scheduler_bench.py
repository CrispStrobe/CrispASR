"""Pair TinyASR's CPU scheduler with the SSM arena on fixed Rust inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from bench import digest, machine, parse_graph, parse_stages, require, run, stats

ROOT = Path(__file__).resolve().parents[3]
SOURCE_SHA256 = "89df66bf07244cdb967d5dea8c944f0920bc0ade2bb429a9c602947ea102784c"
PREFIX_SHA256 = "4debe1f9725f2e34d4e9e5e930cfbdcc9689512d6b1d10594e77533bb114b773"


def prefix(source, dest):
    """Use exactly 240,000 unmodified samples from the existing 31.5 s fixture."""
    require(digest(source) == SOURCE_SHA256, "expected samples/multispeaker.wav")
    with wave.open(str(source), "rb") as wav:
        require(wav.getparams()[:4] == (1, 2, 16000, 504000), "unexpected fixture format")
        pcm = wav.readframes(240000)
    require(len(pcm) == 480000, "short fixture")
    with wave.open(str(dest), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm)
    require(digest(dest) == PREFIX_SHA256, "unexpected prefix digest")
    return hashlib.sha256(pcm).hexdigest()


def prefix_shapes():
    # 1,500 filterbank frames become 746 encoder rows. Stacks pool
    # directly from the 746 rows with repeat-last padding.
    shapes = {"encoder_input": (746, 192)}
    layer = 0
    for layers, rows, width in [
        (2, 746, 192),
        (2, 373, 256),
        (3, 187, 384),
        (3, 94, 512),
        (3, 187, 384),
        (2, 373, 256),
    ]:
        for _ in range(layers):
            shapes[f"encoder_layer_{layer}"] = (rows, width)
            layer += 1
    shapes["encoder_output"] = (373, 512)
    return shapes


def verify_capture(reference, tzf_hash):
    import gguf
    import numpy as np

    reader = gguf.GGUFReader(reference)
    for k, v in {
        "tinyasr_source_sha256": tzf_hash,
        "tinyasr_revision": "c2e03f26442ab2e4b9e14c3919a85eede2f86d84",
        "tinyasr_frontend": "packed",
        "tinyasr_language": "en",
        "audio": "multispeaker-15s.wav",
        "n_samples": 240000,
        "sample_rate": 16000,
        "aliasing_after_capture": "none",
        "backend": "tinyasr",
    }.items():
        require(reader.get_field("crispasr.ref." + k).contents() == v, "bad capture field " + k)
    require(reader.get_field("crispasr.ref.tinyasr_encoder") is None, "expected packed encoder")
    shapes = prefix_shapes()
    tensors = {t.name: t.data for t in reader.tensors}
    require(len(reader.tensors) == len(shapes) and tensors.keys() == shapes.keys(), "wrong captured tensors")
    result = {}
    for k, shape in shapes.items():
        data = tensors[k]
        require(
            data.dtype == np.float32 and data.shape == shape and np.isfinite(data).all(), "bad tensor " + k
        )
        result[k] = dict(elements=data.size, shape=list(shape), sha256=hashlib.sha256(data).hexdigest())
    return result


def capture(tzf, source, reference, tzf_hash):
    require(digest(tzf) == tzf_hash, "bad TZF model")
    require(not reference.exists(), "refusing to overwrite an existing reference")
    env = dict(
        os.environ,
        TINYASR_LANGUAGE="en",
        TINYASR_REFERENCE_FRONTEND="packed",
        TINYASR_REFERENCE_LAYER0="packed",
        TINYASR_REFERENCE_ENCODER="packed",
    )
    with tempfile.TemporaryDirectory() as work:
        wav = Path(work) / "multispeaker-15s.wav"
        pcm_hash = prefix(source, wav)
        subprocess.run(
            [
                sys.executable,
                ROOT / "tools/dump_reference.py",
                "--backend",
                "tinyasr",
                "--model-dir",
                tzf,
                "--audio",
                wav,
                "--stages",
                "encoder_input,encoder_layers,encoder_output",
                "--output",
                reference,
            ],
            env=env,
            check=True,
            timeout=240,
        )
    tensors = verify_capture(reference, tzf_hash)
    return dict(
        audio_sha256=PREFIX_SHA256,
        pcm_sha256=pcm_hash,
        source_sha256=SOURCE_SHA256,
        n_samples=240000,
        tensors=tensors,
    )


def parse_repeats(stdout, counts, arm):
    """Check all four stage sequences, including the first execution."""
    timings = []
    blocks = []
    for line in stdout.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "timing":
            require(len(timings) == len(blocks) + int(bool(timings)), "timing without previous verification")
            timings.append(line)
        elif fields[0] == "verification":
            require(
                len(timings) == len(blocks) + 2 and fields == ["verification", f"run={len(blocks)}"],
                "missing or unordered verification",
            )
            blocks.append([])
        elif fields[0].startswith("encoder_") or "cos_min=" in line:
            require(blocks and len(timings) == len(blocks) + 1, "unmarked comparison")
            blocks[-1].append(line)
    require(len(blocks) == 4 and len(timings) == 5, "incomplete executions")
    checks = [parse_graph("\n".join(timings + block), counts) for block in blocks]
    header = {k: v for k, v in checks[0].items() if k not in ("stages", "below_gate")}
    require(
        header["ctx_bytes"] > 0
        and header["sched_bytes"] >= 0
        and header["graph_bytes"] == header["ctx_bytes"] + header["sched_bytes"],
        "wrong memory accounting",
    )
    require((header["sched_bytes"] > 0) == (arm == "sched"), "wrong allocation path")
    reports = []
    indices = []
    for check in checks:
        if check["stages"] not in reports:
            reports.append(check["stages"])
        indices.append(reports.index(check["stages"]))
    return dict(
        **header,
        stage_reports=reports,
        repeat_indices=indices,
        repeatable=len(reports) == 1,
        below_gate=[c["below_gate"] for c in checks],
    )


def check_defaults(executable, model, reference, counts, affinity, case):
    options = {
        "plain": [],
        "explicit": ["--depthwise=ssm", "--allocator=sched", "--attention=materialized"],
    }
    # The per-tap graph can exceed the old 1.5 GiB arena on the longer clip.
    if case != "multispeaker-15s":
        options["legacy"] = ["--depthwise=taps", "--allocator=arena", "--attention=materialized"]
    if case == "ko":
        options["flash"] = ["--attention=flash"]
    controls = {}
    for name, flags in options.items():
        stdout, process = run([executable, model, reference, *flags], affinity)
        stages = parse_stages(stdout, counts)
        controls[name] = dict(
            flags=flags,
            process=process,
            stages=stages,
            below_gate=[k for k, v in stages.items() if v["cos_min"] < 0.999],
        )
    return controls


def compare(
    executable,
    model,
    reference,
    counts,
    affinity,
    checkpoint,
    *,
    attention=False,
    softmax_case=None,
    cpu_baseline=None,
):
    if cpu_baseline is not None:
        arms = ("ssm", "cpu")
        controls = {}
    elif softmax_case:
        arms = ("default", "fused-softmax")
        controls = check_defaults(executable, model, reference, counts, affinity, softmax_case)
    else:
        arms = ("materialized", "flash") if attention else ("arena", "sched")
        controls = {}
    runs = []
    for pair in range(-1, 4):
        for arm in (arms[::-1] if pair in (1, 3) else arms):
            cmd = [executable, model, reference, "--benchmark", "--verify-repeats"]
            if cpu_baseline is not None:
                allocator = "sched"
                cmd.extend([f"--depthwise={arm}", "--allocator=sched", "--attention=materialized"])
            elif softmax_case:
                allocator = "sched"
                if arm == "fused-softmax":
                    cmd.append("--attention=fused-softmax")
            else:
                allocator = "sched" if attention else arm
                kernel = arm if attention else "materialized"
                cmd.extend(["--depthwise=ssm", f"--allocator={allocator}", f"--attention={kernel}"])
            stdout, process = run(cmd, affinity)
            row = parse_repeats(stdout, counts, allocator)
            if cpu_baseline is not None:
                dispatch = [
                    line.split() for line in stdout.splitlines() if line.startswith("depthwise_frame")
                ]
                if arm == "cpu":
                    require(
                        len(dispatch) == 1
                        and len(dispatch[0]) == 2
                        and dispatch[0][1] in ("avx512f", "avx2_fma", "portable"),
                        "missing or invalid depthwise dispatch",
                    )
                    row["depthwise_frame"] = dispatch[0][1]
                else:
                    require(not dispatch, "unexpected CPU dispatch in the SSM arm")
            runs.append(dict(pair=pair, arm=arm, process=process, **row))
            checkpoint(runs)
    summary = {}
    for arm in arms:
        measured = [r for r in runs if r["pair"] >= 0 and r["arm"] == arm]
        require(len(measured) == 4, "incomplete pairs")
        measurements = {
            k: stats([r[k] for r in measured])
            for k in ("load_ms", "build_ms", "cold_ms", "hot_median_ms", "graph_bytes", "nodes")
        }
        measurements["peak_rss_kib"] = stats([r["process"]["peak_rss_kib"] for r in measured])
        measurements["min_cosine"] = min(
            stage["cos_min"] for r in measured for rep in r["stage_reports"] for stage in rep.values()
        )
        summary[arm] = measurements
    passed = all(r["repeatable"] and not any(r["below_gate"]) for r in runs)
    if cpu_baseline is not None:
        summary["ssm_matches_v12"] = all(
            r["stage_reports"] == [cpu_baseline] for r in runs if r["arm"] == "ssm"
        )
        frames = {r["depthwise_frame"] for r in runs if r["arm"] == "cpu"}
        require(len(frames) == 1, "inconsistent CPU dispatch")
        summary["depthwise_frame"] = frames.pop()
        passed = passed and summary["ssm_matches_v12"]
    if softmax_case:
        plain = controls["plain"]["stages"]
        summary["default_matches_explicit"] = plain == controls["explicit"]["stages"]
        summary["default_matches_benchmark"] = all(
            r["stage_reports"] == [plain] for r in runs if r["arm"] == "default"
        )
        passed = (
            passed
            and summary["default_matches_explicit"]
            and summary["default_matches_benchmark"]
            and not any(c["below_gate"] for c in controls.values())
        )
    if passed:
        pairs = [{r["arm"]: r["hot_median_ms"] for r in runs if r["pair"] == pair} for pair in range(4)]
        baseline, candidate = arms
        ratios = [pair[baseline] / pair[candidate] for pair in pairs]
        summary[f"paired_{baseline}_over_{candidate}"] = ratios
        summary["paired_ratio"] = stats(ratios)
    return dict(quality_pass=passed, runs=runs, summary=summary, controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("en-ru-uk", "ko", "multispeaker-15s"))
    for name in ("probe", "model", "reference", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tzf", type=Path, help="capture the 15 s reference using this pinned TZF model")
    parser.add_argument("--source", type=Path, default=ROOT / "samples/multispeaker.wav")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-cpu-depthwise",
        action="store_true",
        help="compare scheduled CPU depthwise convolution with the version 12 SSM baseline",
    )
    mode.add_argument(
        "--compare-softmax",
        action="store_true",
        help="verify the default CPU path and compare F32 fused relative softmax",
    )
    mode.add_argument(
        "--compare-attention",
        action="store_true",
        help="compare scheduled materialized and flash attention on the Korean clip",
    )
    args = parser.parse_args()
    require(not args.compare_attention or args.case == "ko", "attention comparison requires the Korean pack")
    english = args.case != "ko"
    name = "cpu-encoder-20270101.json" if english else "cpu-zapformer-encoder-20270101.json"
    frozen = json.loads((ROOT / "tools/tinyasr-ggml" / name).read_text())
    require(digest(args.model) == frozen["model"]["converted_sha256"], "unexpected GGUF")
    report = dict(
        case=args.case,
        machine=machine(),
        probe_sha256=digest(args.probe),
        model_sha256=frozen["model"]["converted_sha256"],
    )
    if args.case == "multispeaker-15s":
        if args.tzf is None:
            receipt = json.loads((ROOT / "tools/validation/tinyasr/cpu-scheduler-20270101.json").read_text())
            saved = receipt["fixtures"][args.case]
            require(digest(args.reference) == saved["reference_sha256"], "wrong frozen 15 s reference")
            report.update(saved)
        else:
            report.update(capture(args.tzf, args.source, args.reference, frozen["model"]["tzf_sha256"]))
        counts = {k: v["elements"] for k, v in report["tensors"].items() if k != "encoder_input"}
    else:
        require(args.tzf is None, "use retained packed references for short clips")
        trace = frozen["references"]["packed"]
        require(digest(args.reference) == trace["sha256"], "wrong packed reference")
        report.update(n_samples=frozen["n_samples"], audio_sha256=frozen["audio_sha256"])
        counts = {k: v["elements"] for k, v in trace["stages"].items()}
    report["reference_sha256"] = digest(args.reference)

    def save(runs):
        report["runs"] = runs
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    cpu_baseline = None
    if args.compare_cpu_depthwise:
        path = ROOT / "tools/validation/tinyasr/cpu-defaults-20270101.json"
        prior = json.loads(path.read_text())
        frozen_case = prior["fixtures"][args.case]
        expected = (
            frozen_case["reference_sha256"]
            if args.case == "multispeaker-15s"
            else frozen_case["packed_sha256"]
        )
        require(report["reference_sha256"] == expected, "version 12 reference mismatch")
        baseline = prior["graph"][args.case]
        cpu_baseline = baseline["stage_reports"][baseline["controls"]["plain"]["stage_report_index"]]
        report["baseline_receipt_sha256"] = digest(path)
    save([])
    report.update(
        compare(
            args.probe,
            args.model,
            args.reference,
            counts,
            report["machine"]["affinity"],
            save,
            attention=args.compare_attention,
            cpu_baseline=cpu_baseline,
            softmax_case=args.case if args.compare_softmax else None,
        )
    )
    save(report["runs"])


if __name__ == "__main__":
    main()
