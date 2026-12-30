#!/usr/bin/env python3
"""Offline, original Cohere draft-head trainer/exporter; no model downloads.

The runtime contract is a standalone F32 GGUF v3 with a hash-bound teacher and
ordered tokenizer. PyTorch is imported only by `train`; NumPy is sufficient
for manifest validation, GGUF export, and a deterministic synthetic fixture.
"""

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import random
import re
import struct
import sys
import zipfile

import numpy as np

ARCH = "cohere-spec-draft"
PREFIX = ARCH + "."
RMS_EPS = 1e-5
UPSAMPLE = 2
MODEL_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"})
DATA_LICENSES = MODEL_LICENSES | {
    "CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "LicenseRef-Public-Domain",
    "LicenseRef-Commercial-Clearance", "LicenseRef-Owner-Commercial",
}
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
MAX_DIM = 4096
MAX_VOCAB = 65536
MAX_HIDDEN = 2048
MAX_LAYERS = 8
MAX_KERNEL = 15
MAX_FRAMES = 1024
MAX_LOGITS = 32 * 1024 * 1024
MAX_GGUF_BYTES = 512 * 1024 * 1024
MAX_PARAMS = 128_000_000
MAX_ABS_VALUE = 1024.0  # native v1 guard against intermediate RMS/conv overflow


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_digest(x):
    return isinstance(x, str) and HEX64.fullmatch(x) is not None


def tokenizer_sha256(tokens):
    """Ordered decoder vocabulary: u32 LE count, then u32 LE length + UTF-8 bytes."""
    h = hashlib.sha256(struct.pack("<I", len(tokens)))
    for token in tokens:
        payload = token if isinstance(token, bytes) else token.encode("utf-8")
        h.update(struct.pack("<I", len(payload)))
        h.update(payload)
    return h.hexdigest()


def checked_int(x, lo, hi, name):
    require(type(x) is int and lo <= x <= hi, f"invalid {name}: {x!r}")
    return x


@dataclasses.dataclass(frozen=True)
class Contract:
    input_dim: int
    hidden_dim: int
    layers: int
    kernel_size: int
    vocab_size: int
    teacher_sha256: str
    tokenizer_sha256: str
    provenance_sha256: str
    license: str
    language: str = "en"  # Legacy contracts are English only.

    def validate(self):
        checked_int(self.input_dim, 1, MAX_DIM, "input_dim")
        checked_int(self.hidden_dim, 1, MAX_HIDDEN, "hidden_dim")
        checked_int(self.layers, 1, MAX_LAYERS, "layers")
        checked_int(self.kernel_size, 1, MAX_KERNEL, "kernel_size")
        require(self.kernel_size % 2 == 1, "kernel_size must be odd")
        checked_int(self.vocab_size, 1, MAX_VOCAB, "vocab_size")
        for name in ("teacher_sha256", "tokenizer_sha256", "provenance_sha256"):
            require(valid_digest(getattr(self, name)), f"invalid {name}")
        require(self.language in ("en", "de"), "unsupported draft language")
        require(self.license in MODEL_LICENSES, "unapproved output checkpoint license")
        require(sum(math.prod(s) for s in self.shapes().values()) <= MAX_PARAMS,
                "head parameter count exceeds limit")
        return self

    def shapes(self):
        h, d, k, v = self.hidden_dim, self.input_dim, self.kernel_size, self.vocab_size
        shapes = {"input.weight": (2 * h, d), "input.bias": (2 * h,)}
        for i in range(self.layers):
            b = f"blk.{i}."
            shapes.update({b + "norm.weight": (h,), b + "dw.weight": (h, k),
                           b + "dw.bias": (h,), b + "pw.weight": (h, h), b + "pw.bias": (h,)})
        shapes.update({"output.weight": (v + 1, h), "output.bias": (v + 1,)})
        return shapes

    def metadata(self):
        self.validate()
        return {"general.architecture": ARCH, "general.license": self.license,
                "general.alignment": 32,
                **{PREFIX + k: v for k, v in {
                    "version": 1, "input_dim": self.input_dim, "hidden_dim": self.hidden_dim,
                    "layers": self.layers, "kernel_size": self.kernel_size, "upsample": UPSAMPLE,
                    "vocab_size": self.vocab_size, "blank_id": self.vocab_size,
                    "rms_eps": RMS_EPS, "teacher_sha256": self.teacher_sha256,
                    "tokenizer_sha256": self.tokenizer_sha256, "provenance_sha256": self.provenance_sha256,
                    "tap": "final_norm", "language": self.language, "mode": "verbatim",
                }.items()}}


def validate_weights(c, weights):
    c.validate()
    shapes = c.shapes()
    require(set(weights) == set(shapes), "missing or unexpected tensors")
    clean = {}
    for key, shape in shapes.items():
        w = np.asarray(weights[key])
        require(w.shape == shape and w.dtype.kind == "f" and w.dtype.itemsize == 4,
                f"tensor {key} must have F32 shape {shape}, got {w.dtype} {w.shape}")
        require(np.isfinite(w).all() and (np.abs(w) <= MAX_ABS_VALUE).all(),
                f"nonfinite or excessive-magnitude tensor {key}")
        clean[key] = np.ascontiguousarray(w, dtype="<f4")
    return clean


def _string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _align32(x):
    return (x + 31) & ~31


def write_gguf(path, c, weights, synthetic=False):
    """Minimal deterministic GGUF v3 writer for this closed F32 schema only."""
    weights = validate_weights(c, weights)
    metadata = c.metadata()
    if synthetic:
        metadata["general.name"] = "Synthetic draft head fixture (not trained)"
        metadata[PREFIX + "synthetic_only"] = 1
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(weights), len(metadata)))
    # GGUF value types: UINT32=4, FLOAT32=6, STRING=8.
    for k, v in metadata.items():
        header.extend(_string(k))
        if isinstance(v, str):
            header.extend(struct.pack("<I", 8) + _string(v))
        elif type(v) is int:
            header.extend(struct.pack("<II", 4, v))
        elif type(v) is float:
            header.extend(struct.pack("<If", 6, v))
        else:
            raise TypeError(k)
    offsets = {}
    offset = 0
    for k, w in weights.items():
        offsets[k] = offset
        header.extend(_string(k) + struct.pack("<I", w.ndim))
        for dim in reversed(w.shape):  # GGML dimensions fastest first
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<IQ", 0, offset))  # GGML_TYPE_F32
        offset = _align32(offset + w.nbytes)
    require(_align32(len(header)) + offset <= MAX_GGUF_BYTES, "GGUF file exceeds native size limit")
    path = Path(path)
    with path.open("xb") as f:
        f.write(header)
        f.write(b"\0" * (_align32(len(header)) - len(header)))
        position = 0
        for k, w in weights.items():
            assert position <= offsets[k]
            f.write(b"\0" * (offsets[k] - position))
            f.write(memoryview(w).cast("B"))
            position = offsets[k] + w.nbytes
        # All GGUF tensor offsets and total payload are aligned.
        f.write(b"\0" * (offset - position))


def reference(c, weights, features):
    """Independent NumPy forward reference for exact unpadded frame lengths."""
    w = validate_weights(c, weights)
    features = np.asarray(features, dtype=np.float32)
    require(features.ndim == 2 and features.shape[1] == c.input_dim and
            1 <= features.shape[0] <= MAX_FRAMES and np.isfinite(features).all() and
            (np.abs(features) <= MAX_ABS_VALUE).all(), "invalid feature array")
    require(UPSAMPLE * len(features) * (c.vocab_size + 1) <= MAX_LOGITS, "native logits bound exceeded")
    x = (features @ w["input.weight"].T + w["input.bias"]).reshape(-1, c.hidden_dim)
    pad = c.kernel_size // 2
    for i in range(c.layers):
        b = f"blk.{i}."
        z = x / np.sqrt(np.mean(x * x, axis=1, keepdims=True) + np.float32(RMS_EPS))
        z = z * w[b + "norm.weight"]
        zp = np.pad(z, ((pad, pad), (0, 0)))
        out = np.zeros_like(z)
        for k in range(c.kernel_size):
            out += zp[k:k + len(z)] * w[b + "dw.weight"][:, k]
        out += w[b + "dw.bias"]
        # Stable sigmoid: exp(-abs(x)) cannot overflow for finite inputs.
        u = np.exp(-np.abs(out))
        sig = np.where(out >= 0, 1 / (1 + u), u / (1 + u))
        x = x + ((out * sig) @ w[b + "pw.weight"].T + w[b + "pw.bias"])
    logits = x @ w["output.weight"].T + w["output.bias"]
    require(np.isfinite(logits).all(), "nonfinite reference output")
    return logits.astype(np.float32, copy=False)


def ctc_collapse(ids, blank):
    out = []
    last = -1
    for value in ids:
        value = int(value)
        if value != blank and value != last:
            out.append(value)
        last = value
    return out


def write_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n")


def fixture(output_dir):
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=False)
    c = Contract(4, 3, 2, 3, 5, "11" * 32, "22" * 32, "33" * 32, "MIT")
    rng = np.random.default_rng(20261223)
    w = {k: rng.normal(0, .35, size=s).astype(np.float32) for k, s in c.shapes().items()}
    for i in range(c.layers):
        w[f"blk.{i}.norm.weight"] += 1
    x = rng.normal(0, 1, size=(5, c.input_dim)).astype(np.float32)
    logits = reference(c, w, x)
    ids = ctc_collapse(np.argmax(logits, axis=1), c.vocab_size)
    write_gguf(p / "head.gguf", c, w, synthetic=True)
    np.savez(p / "weights.npz", **w)
    x.astype("<f4").tofile(p / "features.f32")
    logits.astype("<f4").tofile(p / "logits.f32")
    (p / "ids.txt").write_text(" ".join(map(str, ids)) + "\n", encoding="ascii")
    write_json(p / "fixture.json", {"contract": dataclasses.asdict(c), "metadata": c.metadata(),
                                    "frames": len(x), "output_frames": len(logits), "ids": ids,
                                    "head_sha256": digest_file(p / "head.gguf"), "synthetic_only": True})
    return p


@dataclasses.dataclass(frozen=True)
class Sample:
    id: str
    split: str
    path: Path
    feature_sha256: str
    audio_sha256: str


@dataclasses.dataclass(frozen=True)
class Dataset:
    path: Path
    sha256: str
    teacher_sha256: str
    tokenizer_sha256: str
    input_dim: int
    vocab_size: int
    forbidden_ids: frozenset
    samples: tuple
    total_frames: int
    total_tokens: int
    language: str = "en"


def _npy_header(archive, name):
    info = archive.getinfo(name)
    with archive.open(info) as f:
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f, max_header_size=10000)
        elif ver == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f, max_header_size=10000)
        else:
            raise ValueError(f"unsupported array header version {ver}")
        require(not fortran and not dtype.hasobject and not dtype.fields,
                "require C-order numeric arrays, not objects/records")
        require(info.file_size - f.tell() == math.prod(shape) * dtype.itemsize,
                "array header/payload size mismatch")
        return shape, dtype


def _load_features(path, input_dim, vocab, forbidden_ids):
    # Inspect untrusted archive headers before NumPy allocates any arrays.
    with zipfile.ZipFile(path) as a:
        require(sorted(a.namelist()) == ["features.npy", "target_ids.npy"], "unexpected NPZ members")
        shape, dtype = _npy_header(a, "features.npy")
        require(len(shape) == 2 and 1 <= shape[0] <= MAX_FRAMES and shape[1] == input_dim and
                dtype.kind == "f" and dtype.itemsize == 4, "bad feature shape/dtype")
        require(UPSAMPLE * shape[0] * (vocab + 1) <= MAX_LOGITS, "native logits bound exceeded")
        n, ids_dtype = _npy_header(a, "target_ids.npy")
        require(len(n) == 1 and 1 <= n[0] <= UPSAMPLE * shape[0] and
                ids_dtype.kind in ("i", "u") and ids_dtype.itemsize in (4, 8), "bad target shape/dtype")
    with np.load(path, allow_pickle=False) as a:
        x = np.ascontiguousarray(a["features"], dtype=np.float32)
        y = a["target_ids"]
        require(np.isfinite(x).all() and (np.abs(x) <= MAX_ABS_VALUE).all(),
                "nonfinite or excessive-magnitude feature values")
        require((y >= 0).all() and (y < vocab).all(), "invalid target ID/CTC blank")
        y = np.ascontiguousarray(y, dtype=np.int64)
    require(not forbidden_ids.intersection(map(int, y)), "forbidden prompt/EOS/control target ID")
    # CTC needs a blank between adjacent identical labels.
    required_frames = len(y) + int(np.count_nonzero(y[1:] == y[:-1]))
    require(required_frames <= UPSAMPLE * len(x), "CTC infeasible adjacent repeated labels")
    return x, y


def _within(base, relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute(), "expected relative path")
    p = (base / relative).resolve()
    require(p.is_relative_to(base) and p.is_file() and p.suffix.lower() == ".npz", "unsafe/missing feature path")
    return p


def manifest_dataset(path, validate_arrays=True):
    """Strict provenance and shape gate; never infer commercial clearance."""
    path = Path(path).resolve()
    require(path.is_file() and path.stat().st_size <= 64 * 1024 * 1024, "missing or oversized manifest")
    raw = path.read_bytes()
    obj = json.loads(raw)
    require(isinstance(obj, dict) and type(obj.get("schema_version")) is int and obj["schema_version"] == 1,
            "manifest schema_version=1 required")
    require("complete" not in obj or obj["complete"] is True, "incomplete feature dataset")
    require(obj.get("tap") == "final_norm" and obj.get("language") in ("en", "de") and obj.get("mode") == "verbatim",
            "manifest must declare final_norm, en or de and verbatim")
    for key in ("teacher_sha256", "tokenizer_sha256"):
        require(valid_digest(obj.get(key)), f"invalid {key}")
    dim = checked_int(obj.get("input_dim"), 1, MAX_DIM, "input_dim")
    vocab = checked_int(obj.get("vocab_size"), 1, MAX_VOCAB, "vocab_size")
    forbidden = obj.get("forbidden_ids")
    require(isinstance(forbidden, list) and forbidden and len(forbidden) <= vocab and
            all(type(x) is int and 0 <= x < vocab for x in forbidden) and
            len(set(forbidden)) == len(forbidden), "manifest must declare unique forbidden_ids")
    forbidden = frozenset(forbidden)
    rows = obj.get("samples")
    require(isinstance(rows, list) and 2 <= len(rows) <= 200_000, "expected bounded list of train/val/test samples")
    has_test = any(isinstance(row, dict) and row.get("split") == "test" for row in rows)
    samples = []
    seen_ids, seen_audio, seen_feature, seen_paths, seen_pcm = set(), set(), set(), set(), set()
    group_splits = {}
    frames = tokens = 0
    for row in rows:
        require(isinstance(row, dict), "invalid sample row")
        sample_id = row.get("id")
        require(isinstance(sample_id, str) and sample_id.strip() and sample_id not in seen_ids, "duplicate/empty ID")
        seen_ids.add(sample_id)
        split = row.get("split")
        require(split in ("train", "val", "test"), f"invalid split for {sample_id}")
        if has_test or "group" in row:
            group = row.get("group")
            require(isinstance(group, str) and group.strip(), f"invalid recording/speaker group for {sample_id}")
            require(group_splits.setdefault(group, split) == split, f"recording/speaker group split leakage for {sample_id}")
        if has_test or "pcm_sha256" in row:
            pcm_sha = row.get("pcm_sha256")
            require(valid_digest(pcm_sha) and pcm_sha not in seen_pcm, f"duplicate/invalid decoded PCM SHA for {sample_id}")
            seen_pcm.add(pcm_sha)
        require(row.get("language") == obj["language"] and row.get("mode") == "verbatim", f"wrong scope for {sample_id}")
        require(row.get("license") in DATA_LICENSES, f"uncleared/noncommercial data license for {sample_id}")
        for key in ("source", "rights"):
            require(isinstance(row.get(key), str) and row[key].strip(), f"missing {key} evidence for {sample_id}")
        audio_sha, feature_sha = row.get("audio_sha256"), row.get("feature_sha256")
        require(valid_digest(audio_sha) and audio_sha not in seen_audio, f"duplicate/invalid audio SHA for {sample_id}")
        require(valid_digest(feature_sha) and feature_sha not in seen_feature,
                f"duplicate/invalid feature SHA for {sample_id}")
        seen_audio.add(audio_sha)
        seen_feature.add(feature_sha)
        p = _within(path.parent, row.get("path"))
        require(p not in seen_paths, f"duplicate feature path for {sample_id}")
        seen_paths.add(p)
        if validate_arrays:
            require(digest_file(p) == feature_sha, f"feature digest mismatch for {sample_id}")
            x, y = _load_features(p, dim, vocab, forbidden)
            if "frames" in row:
                require(type(row["frames"]) is int and row["frames"] == len(x), f"frame count mismatch for {sample_id}")
            if "tokens" in row:
                require(type(row["tokens"]) is int and row["tokens"] == len(y), f"token count mismatch for {sample_id}")
            frames += len(x)
            tokens += len(y)
        samples.append(Sample(sample_id, split, p, feature_sha, audio_sha))
    require({"train", "val"} <= {s.split for s in samples}, "both train and held-out val splits are required")
    return Dataset(path, hashlib.sha256(raw).hexdigest(), obj["teacher_sha256"], obj["tokenizer_sha256"],
                   dim, vocab, forbidden, tuple(samples), frames, tokens, obj["language"])


def read_sample(dataset, sample):
    require(digest_file(sample.path) == sample.feature_sha256, f"changed feature file: {sample.id}")
    return _load_features(sample.path, dataset.input_dim, dataset.vocab_size, dataset.forbidden_ids)


@dataclasses.dataclass(frozen=True)
class CompactVocabulary:
    """Train in a smaller ID space, retaining the teacher's order for argmax ties."""
    rows: np.ndarray  # compact IDs -> teacher IDs, including the final blank
    inverse: np.ndarray  # teacher IDs -> compact ID or -1 (blank excluded)

    @classmethod
    def from_train(cls, dataset):
        seen = np.zeros(dataset.vocab_size, dtype=bool)
        for sample in dataset.samples:
            if sample.split == "train":
                _, ids = read_sample(dataset, sample)
                seen[ids] = True
        rows = np.flatnonzero(seen)
        require(len(rows) and not dataset.forbidden_ids.intersection(rows), "invalid compact training IDs")
        inverse = np.full(dataset.vocab_size, -1, dtype=np.int64)
        inverse[rows] = np.arange(len(rows))
        return cls(np.append(rows, dataset.vocab_size), inverse)

    def targets(self, ids):
        mapped = self.inverse[ids]
        require((mapped >= 0).all(), "unseen training ID in compact vocabulary")
        return mapped

    def expand_weights(self, c, weights):
        # Preserve the teacher ABI. All unseen rows, including forbidden IDs,
        # have a constant logit at the most negative bias permitted by v1.
        full = dict(weights)
        for name, fill in (("output.weight", 0.), ("output.bias", -MAX_ABS_VALUE)):
            full[name] = np.full(c.shapes()[name], fill, dtype=np.float32)
            full[name][self.rows] = weights[name]
        return validate_weights(c, full)

    def receipt(self):
        return dict(compact_vocab=True, training_classes=len(self.rows),
                    training_rows_sha256=hashlib.sha256(self.rows.astype("<u4").tobytes()).hexdigest(),
                    unused_logit=-MAX_ABS_VALUE)



def compact_validation(logits, ids, compact, active):
    """CPU validation without expanding all unused output columns.

    CTC's forward recurrence reads only the reference labels and blank.
    Keep each distinct unseen reference label separate (including repeats),
    and normalize over *all* omitted columns, even forbidden IDs. Greedy
    argmax compares against the first omitted teacher ID for exact ties.
    Returns normalized sparse log probabilities, mapped labels, and full IDs.
    """
    import torch

    omitted = len(compact.inverse) + 1 - len(compact.rows)
    if not omitted:
        return torch.log_softmax(logits, dim=-1), compact.targets(ids), active[logits.argmax(dim=-1)]
    unseen = np.unique(ids[compact.inverse[ids] < 0])
    mapped = compact.inverse[ids].copy()
    mask = mapped < 0
    mapped[mask] = len(compact.rows) - 1 + np.searchsorted(unseen, ids[mask])
    # Shift first to avoid cancellation when all learned logits are very low.
    maxima, winners = logits.max(dim=-1)
    shift = maxima.clamp_min(-MAX_ABS_VALUE).unsqueeze(1)
    shifted = logits - shift
    constant = -MAX_ABS_VALUE - shift
    log_z = torch.logaddexp(torch.logsumexp(shifted, dim=-1, keepdim=True),
                            constant + math.log(omitted))
    lp = torch.cat((shifted[:, :-1], constant.expand(-1, len(unseen)), shifted[:, -1:]), dim=-1) - log_z
    greedy = active[winners]
    first = int(np.flatnonzero(compact.inverse < 0)[0])
    greedy = torch.where((maxima < -MAX_ABS_VALUE) |
                         ((maxima == -MAX_ABS_VALUE) & (greedy > first)), first, greedy)
    return lp, mapped, greedy


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def metrics_totals(targets, drafts):
    counts = dict(samples=0, exact=0, target_tokens=0, draft_tokens=0, edit_operations=0,
                  matching_prefix_tokens=0)
    for target, draft in zip(targets, drafts, strict=True):
        target, draft = list(target), list(draft)
        counts["samples"] += 1
        counts["exact"] += int(target == draft)
        counts["target_tokens"] += len(target)
        counts["draft_tokens"] += len(draft)
        counts["edit_operations"] += edit_distance(target, draft)
        prefix = 0
        for x, y in zip(target, draft):
            if x != y:
                break
            prefix += 1
        counts["matching_prefix_tokens"] += prefix
    require(counts["samples"] and counts["target_tokens"], "empty evaluation")
    return {**counts, "exact_rate": counts["exact"] / counts["samples"],
            "token_error_rate": counts["edit_operations"] / counts["target_tokens"],
            "matching_prefix_fraction": counts["matching_prefix_tokens"] / counts["target_tokens"]}


def _contract_for(dataset, hidden, layers, kernel, license):
    return Contract(dataset.input_dim, hidden, layers, kernel, dataset.vocab_size,
                    dataset.teacher_sha256, dataset.tokenizer_sha256, dataset.sha256, license, dataset.language).validate()


def synthetic_head(manifest, output):
    # Identity-only input is sufficient: no training data or model weights are read.
    p = Path(manifest)
    require(p.is_file() and p.stat().st_size <= 64 * 1024 * 1024, "missing or oversized identity/manifest")
    raw = p.read_bytes()
    obj = json.loads(raw)
    require(isinstance(obj, dict) and type(obj.get("schema_version")) is int and obj["schema_version"] == 1 and
            obj.get("tap") == "final_norm" and obj.get("language") in ("en", "de") and obj.get("mode") == "verbatim",
            "identity/manifest must declare schema 1, final_norm, en or de and verbatim")
    c = Contract(obj.get("input_dim"), 4, 1, 3, obj.get("vocab_size"), obj.get("teacher_sha256"),
                 obj.get("tokenizer_sha256"), hashlib.sha256(raw).hexdigest(), "MIT", obj["language"]).validate()
    w = {k: np.zeros(s, dtype=np.float32) for k, s in c.shapes().items()}
    w["output.bias"][c.vocab_size] = 1
    write_gguf(output, c, w, synthetic=True)
    return {"head_sha256": digest_file(output), "synthetic_only": True, "description": "all blank, not trained"}


def correction_fixture(identity, targets, output):
    """Emit [seed, match, mismatch] for one known probe, independent of audio."""
    require(len(targets) >= 3 and identity["frames"] >= 3, "probe needs at least three tokens and frames")
    v = identity["vocab_size"]
    forbidden = set(identity["forbidden_ids"])
    prefix = [int(x) for x in targets[:3]]
    require(all(0 <= x < v and x not in forbidden for x in prefix), "invalid probe prefix")
    wrong = next((x for x in range(v) if x not in forbidden and x not in prefix), None)
    require(wrong is not None, "no distinct allowed correction test token")
    ids = prefix[:2] + [wrong]
    provenance = json.dumps([identity, ids], sort_keys=True).encode()
    c = Contract(identity["input_dim"], 4, 1, 11, v, identity["teacher_sha256"],
                 identity["tokenizer_sha256"], hashlib.sha256(provenance).hexdigest(), "MIT",
                 identity.get("language", "en")).validate()
    w = {k: np.zeros(s, dtype=np.float32) for k, s in c.shapes().items()}
    # A constant input with left zero padding has a single rising edge.
    # Delay that edge by 0, 2 and 4 rows, keeping blanks between repeated IDs.
    w["input.bias"].fill(1)
    w["blk.0.norm.weight"].fill(1)
    w["blk.0.pw.bias"].fill(-1)  # cancel residual
    w["output.bias"][v] = 1
    for channel, token in enumerate(ids):
        center = c.kernel_size // 2 - 2 * channel
        w["blk.0.dw.weight"][channel, center - 1:center + 1] = [-1, 1]
        w["blk.0.pw.weight"][channel, channel] = 4
        w["output.weight"][token, channel] = 1
    write_gguf(output, c, w, synthetic=True)
    return {"head_sha256": digest_file(output), "synthetic_only": True, "pattern": "seed-match-mismatch"}


def read_weights_npz(path, c):
    # Exact expected names and headers, no untrusted pickle.
    expected = c.validate().shapes()
    with zipfile.ZipFile(path) as a:
        require(sorted(a.namelist()) == sorted(k + ".npy" for k in expected), "unexpected tensor archive entries")
        for key, shape in expected.items():
            actual, dtype = _npy_header(a, key + ".npy")
            require(actual == shape and dtype.kind == "f" and dtype.itemsize == 4,
                    f"invalid tensor archive entry {key}")
    with np.load(path, allow_pickle=False) as a:
        return validate_weights(c, {k: a[k] for k in expected})


def torch_model(c):
    """Return a fresh PyTorch head. Import lazily so model-free tooling works without torch."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm_weight = nn.Parameter(torch.ones(c.hidden_dim))
            self.dw = nn.Conv1d(c.hidden_dim, c.hidden_dim, c.kernel_size,
                                groups=c.hidden_dim, padding=c.kernel_size // 2, bias=True)
            self.pw = nn.Linear(c.hidden_dim, c.hidden_dim, bias=True)

        def forward(self, x):
            z = x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + RMS_EPS)
            z = z * self.norm_weight
            z = self.dw(z.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)
            return x + self.pw(F.silu(z))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(c.input_dim, UPSAMPLE * c.hidden_dim)
            self.blocks = nn.ModuleList(Block() for _ in range(c.layers))
            self.output = nn.Linear(c.hidden_dim, c.vocab_size + 1)

        def forward(self, features):
            # Utterance at a time; exact length, no padded-batch boundary leakage.
            x = self.input(features).reshape(-1, c.hidden_dim)
            for block in self.blocks:
                x = block(x)
            return self.output(x)

        def export_weights(self):
            def arr(t):
                return t.detach().to("cpu", dtype=torch.float32).contiguous().numpy().copy()
            w = {"input.weight": arr(self.input.weight), "input.bias": arr(self.input.bias)}
            for i, block in enumerate(self.blocks):
                b = f"blk.{i}."
                w.update({b + "norm.weight": arr(block.norm_weight),
                          b + "dw.weight": arr(block.dw.weight.squeeze(1)),
                          b + "dw.bias": arr(block.dw.bias), b + "pw.weight": arr(block.pw.weight),
                          b + "pw.bias": arr(block.pw.bias)})
            w.update({"output.weight": arr(self.output.weight), "output.bias": arr(self.output.bias)})
            return validate_weights(c, w)

    return Head()


def train(args):
    require(args.attest_derivative_rights,
            "confirm teacher, source audio and derivative checkpoint use/distribution rights")
    dataset = manifest_dataset(args.manifest)
    c = _contract_for(dataset, args.hidden_dim, args.layers, args.kernel_size, args.license)
    checked_int(args.epochs, 1, 1000, "epochs")
    checked_int(args.seed, 0, (1 << 32) - 1, "seed")
    checked_int(args.threads, 1, 256, "threads")
    require(math.isfinite(args.lr) and 0 < args.lr <= 1, "invalid learning rate")
    require(math.isfinite(args.weight_decay) and 0 <= args.weight_decay <= 1, "invalid weight decay")
    import os
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
        from torch.nn import functional as F
    except ImportError as e:
        raise ValueError("offline training requires a separately installed PyTorch; fixture/validate/export do not") from e
    if args.device == "cuda":
        require(torch.cuda.is_available(), "CUDA requested but unavailable")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    compact = CompactVocabulary.from_train(dataset) if getattr(args, "compact_vocab", False) else None
    sparse_validation = getattr(args, "compact_validation", False)
    require(not sparse_validation or (compact is not None and args.device == "cpu"),
            "compact validation requires --compact-vocab and CPU")
    training_contract = c
    if compact is not None:
        training_contract = dataclasses.replace(c, vocab_size=len(compact.rows) - 1).validate()
        active = torch.as_tensor(compact.rows, dtype=torch.long, device=device)
    model = torch_model(training_contract).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_samples = [s for s in dataset.samples if s.split == "train"]
    val_samples = [s for s in dataset.samples if s.split == "val"]
    test_samples = [s for s in dataset.samples if s.split == "test"]
    out = Path(args.output_dir)
    checkpoint = out / "checkpoint.npz" if getattr(args, "checkpoint", False) else None
    out.mkdir(parents=True, exist_ok=checkpoint is not None and checkpoint.is_file())

    def one(sample):
        x, y = read_sample(dataset, sample)
        logits = model(torch.from_numpy(x).to(device))
        if not bool(torch.isfinite(logits).all()):
            raise ValueError(f"nonfinite logits in {sample.id}")
        if sparse_validation and sample.split == "val":
            lp, mapped, greedy = compact_validation(logits, y, compact, active)
            loss = F.ctc_loss(lp.unsqueeze(1), torch.from_numpy(mapped).to(device),
                              torch.tensor([UPSAMPLE * len(x)], dtype=torch.long),
                              torch.tensor([len(y)], dtype=torch.long),
                              blank=lp.shape[-1] - 1, reduction="mean", zero_infinity=False)
            require(bool(torch.isfinite(loss)), f"nonfinite CTC loss in {sample.id}")
            return loss, greedy, y
        if compact is not None:
            if sample.split == "train":
                y = compact.targets(y)
            else:
                # Score all validation labels in the original ID space, even
                # if absent from training. Never turn unknown targets into
                # blanks or drop those utterances from checkpoint selection.
                full = logits.new_full((len(logits), c.vocab_size + 1), -MAX_ABS_VALUE)
                logits = full.index_copy_(1, active, logits)
        lp = F.log_softmax(logits, dim=-1).unsqueeze(1)
        loss = F.ctc_loss(lp, torch.from_numpy(y).to(device),
                          torch.tensor([UPSAMPLE * len(x)], dtype=torch.long),
                          torch.tensor([len(y)], dtype=torch.long),
                          blank=logits.shape[-1] - 1, reduction="mean", zero_infinity=False)
        if not bool(torch.isfinite(loss)):
            raise ValueError(f"nonfinite CTC loss in {sample.id}")
        return loss, logits.argmax(dim=-1) if sample.split == "val" else None, y

    best = None
    best_score = None
    best_epoch = 0
    history = []
    # Not the number of epochs: the learning rate is constant, so more of them continue the same run.
    identity = {"manifest_sha256": dataset.sha256, "contract": dataclasses.asdict(c), "compact": compact is not None,
                "seed": args.seed, "device": args.device, "threads": args.threads, "lr": args.lr,
                "weight_decay": args.weight_decay, "torch_version": str(torch.__version__)}
    if sparse_validation:
        identity["validation"] = "compact-cpu-v1"
    if checkpoint is not None and checkpoint.is_file():
        progress, best = load_training_state(checkpoint, identity, model, opt)
        history, best_epoch = progress["history"], progress["best_epoch"]
        best_score = tuple(progress["best_score"])
        require(len(history) <= args.epochs, "checkpoint has more epochs than requested")
        for _ in history:
            rng.shuffle(train_samples)
    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        rng.shuffle(train_samples)
        loss_sum = 0.0
        for sample in train_samples:
            opt.zero_grad(set_to_none=True)
            loss, _, _ = one(sample)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += float(loss.detach().item())
        model.eval()
        val_loss = 0.0
        targets, drafts = [], []
        with torch.no_grad():
            for sample in val_samples:
                loss, greedy, y = one(sample)
                val_loss += float(loss.item())
                targets.append(y.tolist())
                drafts.append(ctc_collapse(greedy.cpu().tolist(), c.vocab_size))
        measured = metrics_totals(targets, drafts)
        if compact is not None:
            measured["unseen_target_tokens"] = sum(int((compact.inverse[y] < 0).sum()) for y in targets)
        measured.update(epoch=epoch, train_ctc_loss=loss_sum / len(train_samples),
                        val_ctc_loss=val_loss / len(val_samples))
        history.append(measured)
        print(json.dumps(measured, allow_nan=False), flush=True)
        score = (measured["token_error_rate"], measured["val_ctc_loss"])
        if best_score is None or score < best_score:
            best, best_score, best_epoch = model.export_weights(), score, epoch
        if checkpoint is not None:
            save_training_state(checkpoint, identity, model, opt,
                                {"history": history, "best_epoch": best_epoch, "best_score": best_score}, best)
    require(digest_file(dataset.path) == dataset.sha256, "manifest changed during training")
    require(best is not None, "no finite validated model")
    if compact is not None:
        best = compact.expand_weights(c, best)
    # The checkpoint format is NPZ (numeric arrays only), not executable pickle.
    np.savez(out / "weights.npz", **best)
    write_json(out / "contract.json", {"contract": dataclasses.asdict(c), "synthetic_only": False})
    write_gguf(out / "head.gguf", c, best)
    report = {"schema_version": 1, "teacher_sha256": c.teacher_sha256, "tokenizer_sha256": c.tokenizer_sha256,
              "manifest_sha256": dataset.sha256, "head_sha256": digest_file(out / "head.gguf"),
              "contract": dataclasses.asdict(c), "operator_attested_derivative_rights": True,
              "weights_sha256": digest_file(out / "weights.npz"), "license": c.license,
              "train_samples": len(train_samples), "val_samples": len(val_samples),
              "test_samples_reserved": len(test_samples), "epochs": history,
              "best_epoch": best_epoch, "seed": args.seed, "device": str(device), "threads": args.threads,
              "torch_version": str(torch.__version__), "numpy_version": np.__version__, "python_version": sys.version,
              "lr": args.lr, "weight_decay": args.weight_decay, "deterministic_algorithms": True,
              "note": "Held-out ID-level proxies only; no verified speculative speed or WER claim."}
    if compact is not None:
        report.update(compact.receipt())
    if sparse_validation:
        report["validation"] = "compact-cpu-v1"
    write_json(out / "training-report.json", report)
    if checkpoint is not None:
        checkpoint.unlink(missing_ok=True)
    return report


def save_training_state(path, identity, model, opt, progress, best):
    """Write the state after an epoch. NPZ with numeric arrays only, like the weights; replaces the file at once."""
    arrays = {"meta": np.frombuffer(json.dumps({"identity": identity, **progress}, allow_nan=False).encode(),
                                    dtype=np.uint8)}
    for name, value in model.state_dict().items():
        arrays["model/" + name] = value.cpu().numpy()
    for i, state in opt.state_dict()["state"].items():
        for name, value in state.items():
            arrays[f"opt/{i}/{name}"] = value.cpu().numpy()
    for name, value in best.items():
        arrays["best/" + name] = value
    partial = path.with_name("partial-" + path.name)
    np.savez(partial, **arrays)
    partial.replace(path)


def load_training_state(path, identity, model, opt):
    """Restore model and optimizer. Return the progress and the best weights so far."""
    import torch
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    progress = json.loads(arrays.pop("meta").tobytes())
    require(progress.pop("identity") == identity, "checkpoint is from a different training run")

    def group(prefix):
        return {name[len(prefix):]: value for name, value in arrays.items() if name.startswith(prefix)}

    model.load_state_dict({name: torch.from_numpy(value) for name, value in group("model/").items()})
    state = {}
    for name, value in group("opt/").items():
        i, key = name.split("/")
        state.setdefault(int(i), {})[key] = torch.from_numpy(value)
    opt.load_state_dict({"state": state, "param_groups": opt.state_dict()["param_groups"]})
    return progress, group("best/")


def verified_test_checkpoint(manifest, directory):
    """Match the exact trained checkpoint and manifest; no validation-set substitution."""
    dataset = manifest_dataset(manifest)
    test = [sample for sample in dataset.samples if sample.split == "test"]
    require(test, "independent test split required (train and val are not test)")
    return verified_checkpoint(dataset, directory)


def verified_checkpoint(dataset, directory):
    """Verify a bound checkpoint without selecting any evaluation examples."""
    import tempfile
    directory = Path(directory)
    receipt_path = directory / "training-report.json"
    require(receipt_path.stat().st_size <= 16 * 1024 * 1024, "oversized training report")
    receipt_raw = receipt_path.read_bytes()
    receipt = json.loads(receipt_raw)
    require(isinstance(receipt, dict) and receipt.get("schema_version") == 1 and
            receipt.get("operator_attested_derivative_rights") is True, "invalid training receipt")
    require(receipt.get("manifest_sha256") == dataset.sha256 and
            receipt.get("teacher_sha256") == dataset.teacher_sha256 and
            receipt.get("tokenizer_sha256") == dataset.tokenizer_sha256, "training identity mismatch")
    for split, key in (("train", "train_samples"), ("val", "val_samples"), ("test", "test_samples_reserved")):
        require(receipt.get(key) == sum(s.split == split for s in dataset.samples), "training split count mismatch")
    c = Contract(**receipt["contract"]).validate()
    require(c == _contract_for(dataset, c.hidden_dim, c.layers, c.kernel_size, c.license)
            and receipt.get("license") == c.license, "checkpoint contract mismatch")
    weights_path, head_path = directory / "weights.npz", directory / "head.gguf"
    require(digest_file(weights_path) == receipt.get("weights_sha256"), "weights digest mismatch")
    require(digest_file(head_path) == receipt.get("head_sha256"), "head digest mismatch")
    weights = read_weights_npz(weights_path, c)
    if receipt.get("compact_vocab"):
        compact = CompactVocabulary.from_train(dataset)
        require(all(receipt.get(k) == v for k, v in compact.receipt().items()), "compact vocabulary mismatch")
        unused = np.flatnonzero(compact.inverse < 0)
        require(not weights["output.weight"][unused].any() and
                (weights["output.bias"][unused] == -MAX_ABS_VALUE).all(), "unsuppressed compact output rows")
    # Bind the actual native GGUF to the independently evaluated arrays. A
    # swapped or synthetic-labeled GGUF cannot pass this byte comparison.
    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "head.gguf"
        write_gguf(regenerated, c, weights)
        require(digest_file(regenerated) == receipt["head_sha256"], "GGUF does not match trained arrays")
    require(digest_file(weights_path) == receipt["weights_sha256"] and
            digest_file(head_path) == receipt["head_sha256"] and
            digest_file(dataset.path) == dataset.sha256, "checkpoint or manifest changed")
    return dataset, c, weights, dict(training_report_sha256=hashlib.sha256(receipt_raw).hexdigest(),
                                    head_sha256=receipt["head_sha256"], weights_sha256=receipt["weights_sha256"])


def evaluate_test(manifest, directory, expected_targets=None):
    dataset, c, weights, pins = verified_test_checkpoint(manifest, directory)
    totals = dict(samples=0, exact=0, target_tokens=0, draft_tokens=0,
                  edit_operations=0, matching_prefix_tokens=0)
    forbidden_drafts = 0
    blank_drafts = 0
    for sample in dataset.samples:
        if sample.split != "test":
            continue
        x, y = read_sample(dataset, sample)
        if expected_targets is not None:
            expected_targets[sample.id] = y.tolist()
        ids = ctc_collapse(reference(c, weights, x).argmax(-1), c.vocab_size)
        # Native inference rejects the entire draft if even one ID is forbidden.
        if dataset.forbidden_ids.intersection(ids):
            forbidden_drafts += 1
            ids = []
        blank_drafts += int(not ids)
        metrics = metrics_totals([y.tolist()], [ids])
        for key in totals:
            totals[key] += metrics[key]
    require(digest_file(dataset.path) == dataset.sha256, "manifest changed during evaluation")
    return dict(schema_version=1, split="test", language=dataset.language, manifest_sha256=dataset.sha256,
                teacher_sha256=dataset.teacher_sha256, tokenizer_sha256=dataset.tokenizer_sha256,
                **pins, **totals, forbidden_drafts=forbidden_drafts, empty_drafts=blank_drafts,
                exact_rate=totals["exact"] / totals["samples"],
                token_error_rate=totals["edit_operations"] / totals["target_tokens"],
                matching_prefix_fraction=totals["matching_prefix_tokens"] / totals["target_tokens"],
                note="Independent test teacher-ID metrics using the NumPy reference and native allowed-ID policy; not WER or native acceptance/timing.")


def _dataset_summary(dataset):
    return {"language": dataset.language, "manifest_sha256": dataset.sha256, "teacher_sha256": dataset.teacher_sha256,
            "tokenizer_sha256": dataset.tokenizer_sha256, "input_dim": dataset.input_dim, "vocab_size": dataset.vocab_size,
            "train_samples": sum(s.split == "train" for s in dataset.samples),
            "val_samples": sum(s.split == "val" for s in dataset.samples),
            "test_samples_reserved": sum(s.split == "test" for s in dataset.samples),
            "total_frames": dataset.total_frames, "total_tokens": dataset.total_tokens,
            "note": "Hashes, scope, shape and user-attested data rights checked; underlying rights not independently established."}


def export(args):
    require(args.attest_derivative_rights, "confirm derivative checkpoint use/distribution rights")
    raw = json.loads(Path(args.contract).read_text(encoding="utf-8"))
    require(isinstance(raw, dict) and isinstance(raw.get("contract"), dict) and
            type(raw.get("synthetic_only")) is bool, "invalid checkpoint contract JSON")
    c = Contract(**raw["contract"]).validate()
    weights = read_weights_npz(args.weights, c)
    write_gguf(args.output, c, weights, synthetic=raw["synthetic_only"])
    return {"head_sha256": digest_file(args.output), "synthetic_only": raw["synthetic_only"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("fixture", help="write deterministic tiny synthetic parity fixture")
    p.add_argument("--output-dir", required=True)
    p = commands.add_parser("synthetic-head", help="write tiny all-blank head for an identity/manifest; never a trained model")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p = commands.add_parser("validate", help="fully validate local extracted feature dataset")
    p.add_argument("--manifest", required=True)
    p = commands.add_parser("train", help="offline PyTorch training, safe NPZ and native GGUF checkpoint export")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--license", required=True, choices=sorted(MODEL_LICENSES))
    p.add_argument("--attest-derivative-rights", action="store_true", required=True)
    p.add_argument("--hidden-dim", type=int, default=768)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--kernel-size", type=int, default=7)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--compact-vocab", action="store_true",
                   help="Train only on observed training IDs and blank. Validate and export the full v1 vocabulary.")
    p.add_argument("--compact-validation", action="store_true",
                   help="CPU compact CTC validation, retaining full-vocabulary normalization and teacher IDs.")
    p.add_argument("--checkpoint", action="store_true",
                   help="Save the state after every epoch. The same command continues an interrupted run.")
    p = commands.add_parser("evaluate-test", help="evaluate the reserved test split with the pinned trained checkpoint")
    p.add_argument("--manifest", required=True)
    p.add_argument("--training-dir", required=True)
    p = commands.add_parser("export", help="export a numeric-only NPZ according to its contract")
    p.add_argument("--weights", required=True)
    p.add_argument("--contract", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--attest-derivative-rights", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "fixture":
            result = {"fixture": str(fixture(args.output_dir)), "synthetic_only": True}
        elif args.command == "synthetic-head":
            result = synthetic_head(args.manifest, args.output)
        elif args.command == "validate":
            result = _dataset_summary(manifest_dataset(args.manifest))
        elif args.command == "train":
            result = train(args)
        elif args.command == "evaluate-test":
            result = evaluate_test(args.manifest, args.training_dir)
        else:
            result = export(args)
    except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile, RuntimeError) as e:
        parser.exit(2, f"error: {e}\n")
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
