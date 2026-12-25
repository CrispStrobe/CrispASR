#!/usr/bin/env python3
"""Compare a trained GGUF head with the NumPy reference on the first val row.

Test archives stay unopened. This is a numerical check, not a held-out score.
The native probe uses the synthetic fixture's per-logit F32 tolerance
|native - reference| <= 5e-5 * (1 + |reference|). Different F32 reduction
orders can perturb small logits. The additive term controls error near zero,
where ordinary relative error is ill-conditioned. Report both the largest
nonzero-reference relative error and the largest error scaled by 1+|reference|.
Any out-of-tolerance logit or differing collapsed CTC ID fails the check.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

import cohere_spec_draft as draft

TOLERANCE = 5e-5  # Matches near() in test-cohere-spec-head.cpp.


def check_metrics(run, count, ids, steps):
    draft.require(run.returncode in (0, 1) and run.stdout, "native probe failed before comparison")
    result = json.loads(run.stdout)
    errors = {"max_abs", "max_relative_nonzero", "max_scaled"}
    draft.require(isinstance(result, dict) and
                  set(result) == errors | {"logits", "outside_tolerance", "native_ids", "ids_exact"} and
                  all(type(result[k]) in (int, float) and math.isfinite(result[k]) and result[k] >= 0
                      for k in errors) and
                  type(result["logits"]) is int and result["logits"] == count and
                  type(result["outside_tolerance"]) is int and 0 <= result["outside_tolerance"] <= count and
                  type(result["native_ids"]) is int and 0 <= result["native_ids"] <= steps and
                  type(result["ids_exact"]) is bool and
                  (not result["ids_exact"] or result["native_ids"] == len(ids)),
                  "malformed native probe result")
    result["pass"] = (run.returncode == 0 and result["outside_tolerance"] == 0 and
                      result["max_scaled"] <= TOLERANCE and result["ids_exact"])
    return result


def compare(manifest, manifest_sha256, training_dir, probe):
    draft.require(draft.valid_digest(manifest_sha256), "invalid manifest digest")
    dataset = draft.manifest_dataset(manifest, validate_arrays=False)
    draft.require(dataset.sha256 == manifest_sha256, "manifest digest mismatch")
    directory, probe = Path(training_dir), Path(probe).resolve(strict=True)
    draft.require(probe.is_file(), "missing native probe")
    dataset, c, weights, pins = draft.verified_checkpoint(dataset, directory)
    sample = next(s for s in dataset.samples if s.split == "val")
    features, _ = draft.read_sample(dataset, sample)
    logits = draft.reference(c, weights, features)
    ids = np.asarray(draft.ctc_collapse(logits.argmax(-1), c.vocab_size), dtype="<i4")
    head = directory / "head.gguf"
    probe_sha256 = draft.digest_file(probe)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        features.astype("<f4", copy=False).tofile(path / "features.f32")
        logits.astype("<f4", copy=False).tofile(path / "logits.f32")
        ids.tofile(path / "ids.i32")
        run = subprocess.run([str(probe), "--parity", tmp, str(head), c.teacher_sha256, c.tokenizer_sha256,
                              c.language, str(c.input_dim), str(c.vocab_size), str(len(features))],
                             capture_output=True, timeout=120)
    metrics = check_metrics(run, logits.size, ids, len(logits))
    for file, pin in ((dataset.path, manifest_sha256), (sample.path, sample.feature_sha256),
                      (probe, probe_sha256), (head, pins["head_sha256"]),
                      (directory / "weights.npz", pins["weights_sha256"]),
                      (directory / "training-report.json", pins["training_report_sha256"])):
        draft.require(draft.digest_file(file) == pin, "parity input changed during comparison")
    return dict(schema_version=1, split="val", selection="first_in_manifest", language=c.language,
                teacher_sha256=c.teacher_sha256, tokenizer_sha256=c.tokenizer_sha256,
                manifest_sha256=manifest_sha256, feature_sha256=sample.feature_sha256,
                audio_sha256=sample.audio_sha256, probe_sha256=probe_sha256, numpy_version=np.__version__,
                input_frames=len(features), input_dim=c.input_dim, vocab_size=c.vocab_size,
                reference_ids=len(ids), reference_ids_i32le_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                blank_only=len(ids) == 0, atol=TOLERANCE, rtol=TOLERANCE, **pins, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True, help="test-cohere-spec-head executable")
    parser.add_argument("--output", type=Path, help="create a new parity report")
    args = parser.parse_args()
    try:
        report = compare(args.manifest, args.manifest_sha256, args.training_dir, args.probe)
        if args.output:
            draft.write_json(args.output, report)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, zipfile.BadZipFile,
            subprocess.SubprocessError) as exc:
        # Keep local paths, private manifest rows and native diagnostics out of reports.
        print(f"Head parity check failed ({type(exc).__name__}). Check inputs and probe.", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
