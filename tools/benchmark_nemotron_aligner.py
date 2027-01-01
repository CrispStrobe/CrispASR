#!/usr/bin/env python3
"""Issue #813: capture and score paired, plain-text forced alignment.

No model or audio is downloaded by this tool. See docs/validation/issue813-nemotron-aligner.md.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
import zipfile


REVISION = "9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1"
PACKAGE_VERSION = "0.7.0"
WHEEL_BLOB = "3080621b9ae2d233b70ea59f5adefbb6657bf6fb"
MANIFEST_BLOB = "353ed52665132302245f9b8d6d5fe66fe82637b9"
MODEL_FILES = {
    "adaptive_fusion.pt": "0c4d57c5ebbeacc8acc165ff29cac26291413f15b12e05e1e1b08d38b1d8e169",
    "config.json": "671882895b3711f93b2e88149e11271f4591680e2756976a43a2967992c946c7",
    "dense_boundary.pt": "f8665ac8f696cdec449a69128f62e1cdde19f40603d7bd8ecdddbe138cb3a11d",
    "end_local_head.safetensors": "820e7e3962601aeb49d513c7d6f59e1f4678bb7e3651697a81acc6960ca47f28",
    "model.safetensors": "9539a264af1316d31e9b48baca76002acc80851bc9da1d4fd0c1ddd59d5e6eeb",
    "start_local_head.safetensors": "05b3031fabcd7a3966e8aea16a93be7d425e7882167cba494ba49088b10f6318",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def peak_rss_bytes(children=False):
    # ru_maxrss is KiB on Linux and bytes on macOS; other platforms are omitted.
    if sys.platform not in ("linux", "darwin"):
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF).ru_maxrss
    return rss * (1024 if sys.platform == "linux" else 1)


def norm(text):
    if not isinstance(text, str):
        raise ValueError("alignment text must be a string")
    # Ignore spacing/punctuation as some native aligners remove punctuation.
    # Keep letters, marks, digits and symbols; never accept an omitted content word.
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def seconds(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("timestamp must be a finite number in seconds")
    return float(value)


def load_manifest(path):
    path = Path(path).resolve()
    data = checked_json(path)
    if data.get("schema") != 1 or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError("expected a nonempty schema-1 cases list")
    seen = set()
    line_ids = set()
    cases = []
    for row in data["cases"]:
        case = dict(row)
        for key in ("id", "scene", "grouping", "audio", "language"):
            if not isinstance(case.get(key), str) or not case[key]:
                raise ValueError(f"missing {key}")
        if case["id"] in seen:
            raise ValueError("duplicate case id")
        seen.add(case["id"])
        case["audio"] = str((path.parent / case["audio"]).resolve())
        with wave.open(case["audio"], "rb") as audio:
            if audio.getnchannels() != 1 or audio.getframerate() != 16000 or audio.getsampwidth() != 2:
                raise ValueError("audio must be mono 16 kHz PCM16 WAV")
            duration = audio.getnframes() / audio.getframerate()
        if duration <= 0 or duration > 120:
            raise ValueError("case duration must be in (0, 120] seconds")
        case["duration"] = duration
        case["audio_sha256"] = sha256(case["audio"])
        if not isinstance(case.get("lines"), list) or not case["lines"]:
            raise ValueError("empty line list")
        for line in case["lines"]:
            line_id = line.get("id")
            key = (case["grouping"], case["scene"], line_id)
            if not isinstance(line_id, str) or not line_id or key in line_ids:
                raise ValueError("missing or duplicate line id within grouping and scene")
            line_ids.add(key)
            units = line.get("units")
            if not isinstance(units, list) or not units or any(not norm(u) or "<spk:" in u for u in units):
                raise ValueError("provide nonempty, plain-text presegmented alignment units")
            start, end = seconds(line["start"]), seconds(line["end"])
            if not 0 <= start < end <= duration:
                raise ValueError("reference line outside clip or empty")
        cases.append(case)
    return cases


def project_lines(case, words):
    """Map different word/character segmentations to the same subtitle lines.

    Require exact normalized content for the whole clip and exact line cuts.
    A word spanning two reference lines cannot supply both line boundaries.
    Do not guess missing timestamps or interpolate a failed alignment.
    """
    expected = ["".join(norm(u) for u in line["units"]) for line in case["lines"]]
    emitted = []
    last_end = 0.0
    # Native centisecond and upstream fractional timestamps can have very small
    # endpoint rounding error. Permit 10 ms clip overshoot; never clamp it silently.
    for word in words:
        content = norm(word["word"])
        if not content:
            continue
        start, end = seconds(word["start"]), seconds(word["end"])
        if not 0 <= start <= end <= case["duration"] + 0.010 or start < last_end - 1e-6:
            raise ValueError("invalid or nonmonotone word intervals")
        emitted.append((content, start, end))
        last_end = end
    if "".join(x[0] for x in emitted) != "".join(expected):
        raise ValueError("returned text does not match all reference units")
    result = {}
    index = 0
    for line, target in zip(case["lines"], expected):
        first = index
        count = 0
        while index < len(emitted) and count < len(target):
            count += len(emitted[index][0])
            index += 1
        if count != len(target):
            raise ValueError("returned unit crosses a reference line boundary")
        start, end = emitted[first][1], emitted[index - 1][2]
        if end > start:
            result[line["id"]] = (start, end)
    return result


def verify_model(directory):
    directory = Path(directory)
    for name, digest in MODEL_FILES.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"pinned checkpoint hash mismatch: {name}")
    manifest = (directory / "hybrid_manifest.json").read_bytes()
    if git_blob_sha(manifest) != MANIFEST_BLOB:
        raise ValueError("hybrid manifest does not match pinned revision")


def git_blob_sha(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def verify_wheel(path):
    raw = Path(path).read_bytes()
    # This is the Git blob ID of the small, non-LFS wheel in the pinned Hub
    # revision, rather than a SHA-1 over only the file bytes.
    if git_blob_sha(raw) != WHEEL_BLOB:
        raise ValueError("companion wheel does not match pinned revision")
    return hashlib.sha256(raw).hexdigest()


def verified_installed_package(wheel):
    wheel_sha = verify_wheel(wheel)
    dist = importlib.metadata.distribution("nemotron-fa-ultra")
    if dist.version != PACKAGE_VERSION:
        raise ValueError(f"install the pinned companion {PACKAGE_VERSION}")
    with zipfile.ZipFile(wheel) as archive:
        sources = [name for name in archive.namelist() if name.endswith(".py") and ".dist-info/" not in name]
        if not sources:
            raise ValueError("pinned wheel has no Python sources")
        for name in sources:
            if archive.read(name) != Path(dist.locate_file(name)).read_bytes():
                raise ValueError(f"installed package differs from pinned wheel: {name}")
    return wheel_sha


def safetensors_inventory(path):
    """Inventory shapes/dtypes without materializing tensors or unpickling heads."""
    path = Path(path)
    with path.open("rb") as file:
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated safetensors length")
        length = struct.unpack("<Q", prefix)[0]
        if length == 0 or length > 100_000_000 or length > path.stat().st_size - 8:
            raise ValueError("invalid safetensors header length")
        header = json.loads(file.read(length))
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    return {name: {"dtype": value["dtype"], "shape": value["shape"], "data_offsets": value["data_offsets"]}
            for name, value in sorted(header.items()) if name != "__metadata__"}


def inventory(args):
    root = Path(args.model)
    verify_model(root)
    wheel_sha = verify_wheel(args.wheel)
    with zipfile.ZipFile(args.wheel) as archive:
        members = [{"path": name, "sha256": hashlib.sha256(archive.read(name)).hexdigest()}
                   for name in archive.namelist() if not name.endswith("/")]
    return {"revision": REVISION, "wheel_sha256": wheel_sha, "wheel_members": members,
            "model_sha256": MODEL_FILES, "safetensors": {name: safetensors_inventory(root / name)
                for name in MODEL_FILES if name.endswith(".safetensors")},
            "pytorch_heads": [name for name in MODEL_FILES if name.endswith(".pt")]}


def units(case):
    return [word for line in case["lines"] for word in line["units"]]


def fingerprint(cases):
    # Do not publish private absolute audio paths; include all inputs that can
    # change inference or scoring, including audio bytes and grouping.
    canonical = [{k: v for k, v in case.items() if k != "audio"} for case in cases]
    return hashlib.sha256(json.dumps(canonical, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def capture(cases, run, metadata):
    rows = []
    for case in cases:
        start = time.perf_counter()
        row = {"id": case["id"]}
        try:
            row.update(run(case))
            # Retain serializable raw predictions even on mapping failure.
            json.dumps(row, allow_nan=False)
            project_lines(case, row["words"])
        except Exception as error:
            try:
                json.dumps(row, allow_nan=False)
            except (TypeError, ValueError):
                row.pop("words", None)
            row["error"] = f"{type(error).__name__}: {error}"
        row["wall_seconds"] = time.perf_counter() - start
        rows.append(row)
    return {"schema": 1, "manifest_sha256": fingerprint(cases), "metadata": metadata, "cases": rows}


def run_nemotron(args, cases):
    wheel_sha = verified_installed_package(args.wheel)
    verify_model(args.model)
    import torch
    from nemotron_fa_ultra import NemotronForcedAligner

    device = torch.device(args.device)
    hybrid = args.mode == "v2"
    if device.type == "cuda":
        if not torch.cuda.is_available() or device.index is None:
            raise ValueError("select an available explicit CUDA device, e.g. cuda:0")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    if hybrid and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("V2 reference arm needs CUDA with BF16 support")
    started = time.perf_counter()
    aligner = NemotronForcedAligner.from_pretrained(
        str(Path(args.model).resolve()), device=args.device, local_files_only=True,
        hybrid=hybrid, start_local_head=True, end_local_head=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started

    def run(case):
        result = aligner.align(audio=case["audio"], text=units(case))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return {"words": [{"word": w.text, "start": float(w.start_time), "end": float(w.end_time)} for w in result]}

    result = capture(cases, run, {"engine": "nemotron-fa-ultra", "revision": REVISION,
                                  "package_version": PACKAGE_VERSION, "wheel_sha256": wheel_sha, "device": args.device,
                                  "requested_mode": args.mode, "hybrid_requested": hybrid,
                                  "actual_hybrid_verified": False, "load_seconds": load_seconds,
                                  "torch_version": str(torch.__version__),
                                  "timing_scope": "resident model; includes alignment and file decode"})
    result["metadata"]["process_peak_rss_bytes"] = peak_rss_bytes()
    if device.type == "cuda":
        result["metadata"]["torch_peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        result["metadata"]["cuda_device_name"] = torch.cuda.get_device_name(device)
    return result


def run_crispasr(args, cases):
    model = str(Path(args.model).resolve())
    binary = str(Path(args.binary).resolve())
    head = str(Path(args.head).resolve()) if args.head else None

    def run(case):
        with tempfile.TemporaryDirectory(prefix="align813-") as temp:
            output = Path(temp) / "words.json"
            cmd = [binary, "--align-only", "-am", model, "-f", case["audio"],
                   "--ref-text", " ".join(units(case)), "--align-format", "json",
                   "--align-output", str(output), "-l", case["language"], "-t", str(args.threads)]
            if head:
                cmd.extend(["--ultra-head", head])
            if args.cpu:
                cmd.append("-ng")
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            if run.returncode != 0:
                raise RuntimeError(f"CrispASR exit {run.returncode}: {run.stderr[-2000:]}")
            return {"words": checked_json(output),
                    "collapse_warnings": run.stderr.count("alignment collapse suspected")}

    result = capture(cases, run, {"engine": "crispasr", "binary_sha256": sha256(binary),
                                "model_sha256": sha256(model), "head_sha256": sha256(head) if head else None,
                                "cpu_requested": args.cpu, "threads": args.threads,
                                "timing_scope": "cold subprocess per clip; includes model load"})
    result["metadata"]["children_peak_rss_bytes"] = peak_rss_bytes(children=True)
    return result


def summarize(errors):
    if not errors:
        return {"count": 0, "mae_ms": None, "p95_ms": None, "within_250ms": 0, "over_500ms": 0}
    ordered = sorted(abs(x) for x in errors)
    return {"count": len(ordered), "mae_ms": 1000 * statistics.mean(ordered),
            "p95_ms": 1000 * ordered[math.ceil(0.95 * len(ordered)) - 1],
            "within_250ms": sum(x <= 0.25 + 1e-9 for x in ordered),
            "over_500ms": sum(x > 0.5 + 1e-9 for x in ordered)}


def score(cases, records):
    """Report fixed, common denominators and original coverage separately."""
    if len(records) < 2:
        raise ValueError("score at least two arms")
    reference = {}
    scene_of = {}
    predictions = {}
    failures = {}
    wall_times = {}
    known = {c["id"]: c for c in cases}
    for case in cases:
        for line in case["lines"]:
            key = (case["id"], line["id"])
            reference[key] = (line["start"], line["end"])
            scene_of[key] = (case["grouping"], case["scene"])
    for name, record in records.items():
        if record.get("schema") != 1 or record.get("manifest_sha256") != fingerprint(cases):
            raise ValueError(f"{name}: manifest or audio mismatch")
        indexed = {}
        predictions[name] = {}
        failures[name] = {}
        wall_times[name] = {}
        for row in record["cases"]:
            case_id = row["id"]
            if case_id not in known or case_id in indexed:
                raise ValueError(f"{name}: unknown or duplicate case {case_id}")
            indexed[case_id] = row
            if "wall_seconds" in row:
                elapsed = seconds(row["wall_seconds"])
                if elapsed < 0:
                    raise ValueError(f"{name}: negative wall time")
                wall_times[name][case_id] = elapsed
        for case_id, case in known.items():
            row = indexed.get(case_id, {})
            try:
                if "error" in row or "words" not in row:
                    raise ValueError(row.get("error", "missing case"))
                mapped = project_lines(case, row["words"])
                for line_id, interval in mapped.items():
                    predictions[name][(case_id, line_id)] = interval
                if len(mapped) < len(case["lines"]):
                    failures[name][case_id] = "zero-duration reference line prediction"
            except (ValueError, KeyError, TypeError) as error:
                failures[name][case_id] = str(error)
    groups = {}
    for grouping in sorted({s[0] for s in scene_of.values()}):
        members = {k for k in reference if scene_of[k][0] == grouping}
        common = set.intersection(members, *(set(p) for p in predictions.values()))
        arms = {}
        case_ids = {k[0] for k in members}
        for name, pred in predictions.items():
            covered = members & set(pred)
            arms[name] = {"covered": len(covered), "missing": len(members - covered),
                          "timed_cases": len(case_ids & set(wall_times[name])),
                          "total_wall_seconds": sum(wall_times[name][k] for k in sorted(case_ids & set(wall_times[name]))),
                          "start": summarize([pred[k][0] - reference[k][0] for k in sorted(common)]),
                          "end": summarize([pred[k][1] - reference[k][1] for k in sorted(common)])}
        scenes = []
        for scene in sorted({scene_of[k][1] for k in members}):
            keys = sorted(k for k in common if scene_of[k][1] == scene)
            scenes.append({"scene": scene, "common_count": len(keys), "arms": {
                name: {"start": summarize([pred[k][0] - reference[k][0] for k in keys]),
                       "end": summarize([pred[k][1] - reference[k][1] for k in keys])}
                for name, pred in predictions.items()}})
        groups[grouping] = {"reference_count": len(members), "common_count": len(common),
                            "arms": arms, "scenes": scenes}
    paired = [{"case": k[0], "line": k[1], "grouping": scene_of[k][0], "scene": scene_of[k][1],
               "reference": reference[k], "predictions": {n: p.get(k) for n, p in predictions.items()}}
              for k in sorted(reference)]
    return {"schema": 1, "manifest_sha256": fingerprint(cases), "groups": groups,
            "failures": failures, "paired_lines": paired,
            "capture_metadata": {name: record.get("metadata", {}) for name, record in records.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    inspect = sub.add_parser("inventory")
    inspect.add_argument("--model", required=True)
    inspect.add_argument("--wheel", required=True)
    inspect.add_argument("--output", required=True)
    for operation in ("nemotron", "crispasr", "score"):
        p = sub.add_parser(operation)
        p.add_argument("--manifest", required=True)
        p.add_argument("--output", required=True)
        if operation != "score":
            p.add_argument("--model", required=True)
        if operation == "nemotron":
            p.add_argument("--wheel", required=True)
            p.add_argument("--device", required=True)
            p.add_argument("--mode", choices=("original", "v2"), required=True)
        elif operation == "crispasr":
            p.add_argument("--binary", required=True)
            p.add_argument("--head")
            p.add_argument("--cpu", action="store_true")
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--timeout", type=int, default=900)
        else:
            p.add_argument("--arm", action="append", nargs=2, metavar=("NAME", "CAPTURE"), required=True)
    args = parser.parse_args()
    if args.operation == "inventory":
        write_json(args.output, inventory(args))
        return
    cases = load_manifest(args.manifest)
    if args.operation == "nemotron":
        result = run_nemotron(args, cases)
    elif args.operation == "crispasr":
        if args.threads <= 0 or args.timeout <= 0:
            parser.error("threads and timeout must be positive")
        result = run_crispasr(args, cases)
    else:
        if len({name for name, _ in args.arm}) != len(args.arm):
            parser.error("duplicate arm name")
        result = score(cases, {name: checked_json(path) for name, path in args.arm})
    write_json(args.output, result)
    # Capture failures are retained and make the process visibly unsuccessful.
    if args.operation != "score" and any("error" in row for row in result["cases"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
