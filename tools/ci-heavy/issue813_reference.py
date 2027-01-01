#!/usr/bin/env python3
"""Capture actual pinned Nemotron reference activations for a model parity fixture.

No optional head or stage is inferred to have run merely because it was requested.
The capture intentionally contains only inference outputs, not model parameters.
"""
import argparse
import ast
import json
from pathlib import Path
import re
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_nemotron_aligner as bench

# This is a discovery filter, not an assertion about the upstream implementation.
DEFAULT_STAGES = (r"mel|filterbank|frontend|preprocess|encoder|subsampl|featurestacking|transformerblock|"
                  r"adapter|ctc|upsample|boundary|fusion|local.?head|end.?head|start.?head|dense|repair|timestamp")


def source_inventory(wheel):
    bench.verify_wheel(wheel)
    with zipfile.ZipFile(wheel) as archive:
        result = {}
        for name in archive.namelist():
            if name.endswith(".py") and ".dist-info/" not in name:
                source = ast.parse(archive.read(name), filename=name)
                result[name] = [
                    {"name": node.name, "line": node.lineno, "kind": type(node).__name__}
                    for node in ast.walk(source)
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                ]
        return result


def read_units(path):
    value = bench.checked_json(path)
    if not isinstance(value, list) or not value or any(not bench.norm(x) or "<spk:" in x for x in value):
        raise ValueError("expected a nonempty JSON list of plain-text units")
    return value


def audio_duration(info):
    if (info.channels, info.samplerate, info.format) != (1, 16000, "WAV") or info.subtype not in ("PCM_16", "FLOAT"):
        raise ValueError("use mono 16 kHz PCM16 or IEEE float32 WAV")
    duration = info.frames / 16000
    if not 0 < duration <= 120:
        raise ValueError("fixture duration must be in (0, 120] seconds")
    return duration


def tensors(value, tensor_type, path="output"):
    if isinstance(value, tensor_type):
        yield path, value
    elif isinstance(value, (tuple, list)):
        for i, element in enumerate(value):
            yield from tensors(element, tensor_type, f"{path}.{i}")
    elif isinstance(value, dict):
        for key, element in value.items():
            yield from tensors(element, tensor_type, f"{path}.{key}")


def module_paths(aligner, torch):
    """Discover registered modules, including modules on a non-Module wrapper."""
    found = {}
    visited = set()

    def walk(obj, path, depth):
        if id(obj) in visited:
            return
        visited.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            for name, child in obj.named_modules():
                full = ".".join(part for part in (path, name) if part)
                found.setdefault(id(child), (full or "aligner", child))
        elif depth and isinstance(obj, (tuple, list)):
            for i, value in enumerate(obj):
                walk(value, f"{path}.{i}", depth - 1)
        elif depth and isinstance(obj, dict):
            for key, value in obj.items():
                walk(value, f"{path}.{key}", depth - 1)
        elif depth and hasattr(obj, "__dict__"):
            for name, value in vars(obj).items():
                if isinstance(value, (torch.nn.Module, tuple, list, dict)) or type(value).__module__.startswith("nemotron_fa_ultra"):
                    walk(value, f"{path}.{name}", depth - 1)

    walk(aligner, "aligner", 4)
    return found


class Trace:
    def __init__(self, torch, np, roots, pattern, byte_budget):
        self.torch = torch
        self.np = np
        self.pattern = re.compile(pattern, re.I)
        self.byte_budget = byte_budget
        self.used = 0
        self.events = []
        self.arrays = {}
        self.paths = roots
        self.counts = {}

    def record(self, module, _inputs, output):
        name = self.paths[id(module)][0]
        call = self.counts.get(name, 0)
        self.counts[name] = call + 1
        # Match the module itself, not every descendant of e.g. encoder.
        selected = self.pattern.search(name.rsplit(".", 1)[-1] + " " + type(module).__qualname__)
        self.record_outputs(name, type(module).__qualname__, call, output, selected)

    def record_outputs(self, name, class_name, call, output, selected):
        event = {"name": name, "class": class_name, "call": call, "outputs": []}
        self.events.append(event)
        for label, value in tensors(output, self.torch.Tensor):
            shape = list(value.shape)
            info = {"output": label, "shape": shape, "dtype": str(value.dtype), "device": str(value.device)}
            event["outputs"].append(info)
            if not selected:
                continue
            # Losslessly widen BF16/F16 to F32 for NumPy interchange.
            dtype = self.torch.float32 if value.dtype in (self.torch.bfloat16, self.torch.float16) else value.dtype
            size = value.numel() * (4 if dtype == self.torch.float32 else value.element_size())
            if size > self.byte_budget - self.used:
                info["omitted"] = "byte_budget"
                continue
            array = value.detach().to(device="cpu", dtype=dtype).contiguous().numpy().copy()
            info["finite"] = bool(self.np.isfinite(array).all())
            key = f"tensor_{len(self.arrays):05d}"
            info["array"] = key
            self.arrays[key] = array
            self.used += array.nbytes


def capture(args):
    import numpy as np
    import soundfile as sf
    import torch

    model = Path(args.model).resolve()
    bench.verify_model(model)
    wheel_sha = bench.verified_installed_package(args.wheel)
    from nemotron_fa_ultra import NemotronForcedAligner

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available() or device.index is None:
            raise ValueError("specify an available explicit CUDA device")
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("reference capture supports only CPU or CUDA")
    hybrid = args.mode == "v2"
    if hybrid and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("full V2 reference needs BF16-capable CUDA")
    if args.threads <= 0 or args.max_mib <= 0:
        raise ValueError("threads and max-mib must be positive")
    torch.set_num_threads(args.threads)
    audio = Path(args.audio).resolve()
    units = read_units(args.units_json)
    info = sf.info(str(audio))
    duration = audio_duration(info)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    report = {"schema": 1, "revision": bench.REVISION, "wheel_sha256": wheel_sha,
              "model_sha256": bench.MODEL_FILES, "torch_version": str(torch.__version__),
              "device": args.device, "requested_mode": args.mode, "actual_hybrid_verified": False,
              "audio_sha256": bench.sha256(audio), "audio_subtype": info.subtype, "duration": duration, "units": units,
              "stage_filter": args.stages, "max_mib": args.max_mib}
    trace = None
    hooks = []
    try:
        start = time.perf_counter()
        aligner = NemotronForcedAligner.from_pretrained(
            str(model), device=args.device, local_files_only=True, hybrid=hybrid,
            start_local_head=True, end_local_head=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            report["cuda_device_name"] = torch.cuda.get_device_name(device)
        report["load_seconds"] = time.perf_counter() - start
        roots = module_paths(aligner, torch)
        report["modules"] = [
            {"name": name, "class": type(module).__qualname__} for name, module in roots.values()
        ]
        if not roots:
            raise RuntimeError("no registered modules found; inspect pinned source")
        trace = Trace(torch, np, roots, args.stages, args.max_mib * 1024 * 1024)
        for _, module in roots.values():
            hooks.append(module.register_forward_hook(trace.record))
        # Source-reviewed 0.7.0: the functional second log-softmax and
        # clipping occur in _encode; stacked mel enters the projection.
        original_encode = aligner._encode
        encoded = {}

        def audited_encode(*pos, **kw):
            value = original_encode(*pos, **kw)
            encoded["logp"] = value[0]
            trace.record_outputs("functional.encode", "pinned_runtime", 0, value[:2], True)
            return value

        aligner._encode = audited_encode
        projection = aligner.model.encoder.pre_encode.proj

        def stacked_mel(_module, inputs):
            trace.record_outputs("functional.stacked_mel", "pinned_feature_stacking", 0, inputs, True)

        hooks.append(projection.register_forward_pre_hook(stacked_mel))
        hybrid_calls = []
        if hybrid:
            if (aligner.hybrid is None or aligner.model.dtype != torch.bfloat16 or
                    aligner.head is None or aligner.end_head is None):
                raise RuntimeError("pinned full hybrid prerequisites not met")
            original_hybrid = aligner.hybrid.align

            def audited_hybrid(*pos, **kw):
                result = original_hybrid(*pos, **kw)
                hybrid_calls.append(True)
                return result

            aligner.hybrid.align = audited_hybrid
        start = time.perf_counter()
        with torch.inference_mode():
            aligned = aligner.align(audio=str(audio), text=units)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        report["capture_seconds_including_hooks"] = time.perf_counter() - start
        report["words"] = [
            {"word": w.text, "start": float(w.start_time), "end": float(w.end_time),
             "ctc_start": float(w.ctc_start_time), "ctc_end": float(w.ctc_end_time),
             "refined_start": float(w.refined_start_time), "repaired": bool(w.repaired)} for w in aligned
        ]
        ids, spans, first = aligner._tokenize(units)
        report["tokenization"] = {"ids": ids, "word_spans": spans, "first_content": first, "blank": aligner.blank}
        if "logp" not in encoded:
            raise RuntimeError("pinned runtime _encode was not observed")
        if not hybrid:
            from nemotron_fa_ultra.ctc import viterbi_ctc
            starts, ends = viterbi_ctc(encoded["logp"].cpu().numpy(), ids, aligner.blank)
            report["coarse_token_path"] = list(zip(starts.tolist(), ends.tolist()))
        else:
            report["actual_hybrid_verified"] = len(hybrid_calls) == 1
            if not report["actual_hybrid_verified"]:
                raise RuntimeError("pinned hybrid dispatch not observed")
        expected = "".join(bench.norm(x) for x in units)
        emitted = "".join(bench.norm(w["word"]) for w in report["words"])
        if emitted != expected:
            raise ValueError("upstream output did not preserve the complete reference text")
        previous_end = 0.0
        for word in report["words"]:
            a, b = bench.seconds(word["start"]), bench.seconds(word["end"])
            if not 0 <= a <= b <= duration + .010 or a < previous_end - 1e-6:
                raise ValueError("invalid upstream word interval")
            previous_end = b
        if not trace.arrays or any(not np.isfinite(a).all() for a in trace.arrays.values()):
            raise ValueError("no usable finite stage outputs captured")
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        # Preserve a usable failure report even if the upstream emitted NaN.
        try:
            json.dumps(report.get("words"), allow_nan=False)
        except (ValueError, TypeError):
            report.pop("words", None)
        raise
    finally:
        for hook in hooks:
            hook.remove()
        if trace is not None:
            report["events"] = trace.events
            report["captured_bytes"] = trace.used
            np.savez_compressed(out / "stage_arrays.npz", **trace.arrays)
        report["peak_rss_bytes"] = bench.peak_rss_bytes()
        bench.write_json(out / "reference.json", report)
    # Full V2 dispatch is asserted only on the source-reviewed pinned path.
    # Semantic stage coverage and device/native parity remain separate gates.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("inventory")
    inventory.add_argument("--wheel", required=True)
    inventory.add_argument("--output", required=True)
    run = sub.add_parser("capture")
    for option in ("model", "wheel", "device", "mode", "audio", "units-json", "output-dir"):
        run.add_argument("--" + option, required=True,
                         choices=("original", "v2") if option == "mode" else None)
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--max-mib", type=int, default=128)
    run.add_argument("--stages", default=DEFAULT_STAGES)
    args = parser.parse_args()
    if args.command == "inventory":
        bench.write_json(args.output, source_inventory(args.wheel))
    else:
        capture(args)


if __name__ == "__main__":
    main()
