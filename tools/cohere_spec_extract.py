#!/usr/bin/env python3
"""Extract a local, rights-cleared teacher corpus for the independent Cohere CTC draft.

Uses the native final RMSNorm encoder tap and plain greedy decoder of the pinned
GGUF. Does not download audio/models, invoke a remote service, reuse an external
CTC checkpoint, or treat a pseudo-label as human ground truth. Linux/macOS only.
"""

import argparse
from contextlib import contextmanager
import ctypes as C
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import struct
import sys
import tempfile
import wave
import zipfile

import numpy as np

RATES = 16000
MAX_SECONDS = 35
MAX_MANIFEST = 64 * 1024 * 1024
MAX_SAMPLES = 200_000
LICENSES = frozenset({
    "CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "MIT", "Apache-2.0",
    "BSD-2-Clause", "BSD-3-Clause", "LicenseRef-Public-Domain",
    "LicenseRef-Commercial-Clearance", "LicenseRef-Owner-Commercial",
})
SHA = re.compile(r"[0-9a-f]{64}\Z")
PREFIX = "CRISPASR_COHERE_V2_"
# Clear inherited shadow/real-draft flags and backend-specific tuning. The
# plain single-clip decode with logits is intentionally not an optimized loop.
ENV = {PREFIX + k: v for k, v in {
    "BATCH": "1", "KSTEP": "0", "KSTEP_PIPE": "0", "STEP_CACHE": "0",
}.items()}
BACKEND_RE = re.compile(r"^cohere_v2: encoder .*?, backend (.+)$", re.M)
BACKEND_PREFIXES = {"cpu": ("cpu",), "metal": ("mtl", "metal"),
                    "cuda": ("cuda",), "vulkan": ("vulkan",)}


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def sha256(path):
    with path.open("rb") as stream:
        return digest(stream)


def require_hash(value, label):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError(f"{label}: expected a lowercase SHA256 digest")
    return value


def require_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: expected nonempty text")
    return value


def local_file(path):
    if not path.is_file():
        raise ValueError(f"not a local regular file: {path}")
    return path.resolve(strict=True)


def check_pin(path, expected, label):
    require_hash(expected, label)
    if sha256(path) != expected:
        raise ValueError(f"{label}: SHA256 mismatch")


def read_json(path):
    def no_duplicate_keys(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key {k!r}")
            obj[k] = v
        return obj
    with path.open(encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=no_duplicate_keys)


def read_pcm(path, expected_sha):
    # Verify the exact file descriptor from which PCM is read, not a prior path
    # lookup. Restrict format instead of silently resampling or truncating.
    with path.open("rb") as stream:
        if digest(stream) != expected_sha:
            raise ValueError("audio SHA256 mismatch")
        stream.seek(0)
        with wave.open(stream, "rb") as w:
            if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (
                    RATES, 1, 2, "NONE"):
                raise ValueError("expected 16 kHz mono signed PCM16 WAV")
            count = w.getnframes()
            if not 0 < count <= RATES * MAX_SECONDS:
                raise ValueError(f"expected 1..{RATES * MAX_SECONDS} audio samples")
            raw = w.readframes(count)
            if len(raw) != count * 2:
                raise ValueError("truncated WAV")
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)


def load_input(path, teacher_sha, language="en"):
    if language not in ("en", "de"):
        raise ValueError("unsupported teacher language")
    if path.stat().st_size > MAX_MANIFEST:
        raise ValueError("input manifest is oversized")
    data = read_json(path)
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("expected input schema_version=1")
    if require_hash(data.get("teacher_sha256"), "teacher_sha256") != teacher_sha:
        raise ValueError("manifest teacher pin differs from CLI pin")
    if "tokenizer_sha256" in data:
        require_hash(data["tokenizer_sha256"], "manifest tokenizer_sha256")
    if data.get("language", language) != language:
        raise ValueError("manifest language mismatch")
    samples = data.get("samples")
    if not isinstance(samples, list) or not 2 <= len(samples) <= MAX_SAMPLES:
        raise ValueError("manifest needs 2..200000 samples")
    if data.get("complete", True) is not True:
        raise ValueError("incomplete audio manifest")
    has_test = any(isinstance(row, dict) and row.get("split") == "test" for row in samples)
    ids, audio, pcm_hashes, splits, groups = set(), set(), set(), set(), {}
    result = []
    for ix, row in enumerate(samples):
        label = f"sample {ix}"
        if not isinstance(row, dict):
            raise ValueError(f"{label}: expected object")
        ident = require_text(row.get("id"), label + " id")
        if ident in ids:
            raise ValueError(f"{label}: duplicate id")
        ids.add(ident)
        split = row.get("split")
        if split not in ("train", "val", "test"):
            raise ValueError(f"{label}: split must be train, val or test")
        splits.add(split)
        # Optional curator-supplied speaker/recording group, where available.
        # Hash checks below also guard duplicates even when groups are omitted.
        if has_test or "group" in row:
            group = require_text(row.get("group"), label + " group")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"{label}: group appears in both splits")
        if row.get("language") != language or row.get("mode") != "verbatim":
            raise ValueError(f"{label}: only {language}/verbatim is supported")
        license_ = row.get("license")
        if not isinstance(license_, str) or license_ not in LICENSES:
            raise ValueError(f"{label}: unsupported or uncleared license")
        require_text(row.get("source"), label + " source")
        require_text(row.get("rights"), label + " rights")
        audio_sha = require_hash(row.get("audio_sha256"), label + " audio_sha256")
        if audio_sha in audio:
            raise ValueError(f"{label}: duplicate source audio SHA256")
        audio.add(audio_sha)
        rel = Path(require_text(row.get("path"), label + " path"))
        if rel.is_absolute():
            raise ValueError(f"{label}: path must be relative to the input manifest")
        source = local_file(path.parent / rel)
        if path.parent.resolve() not in source.parents:  # both resolved: a symlinked manifest dir is not an escape
            raise ValueError(f"{label}: path escapes the input manifest directory")
        pcm = read_pcm(source, audio_sha)
        # Different RIFF metadata can obscure duplicate recordings in WAV
        # file hashes. Also check the normalized PCM payload across all rows.
        pcm_hash = hashlib.sha256(pcm.astype("<f4", copy=False).tobytes()).hexdigest()
        if pcm_hash in pcm_hashes:
            raise ValueError(f"{label}: duplicate decoded PCM")
        pcm_hashes.add(pcm_hash)
        result.append((row, source, pcm_hash))
    if not {"train", "val"} <= splits:
        raise ValueError("both train and val splits are required")
    return data, result


class Params(C.Structure):
    # src/cohere_v2.h
    _fields_ = [("n_threads", C.c_int), ("verbosity", C.c_int), ("use_gpu", C.c_bool),
                ("max_new_tokens", C.c_int), ("word_timestamps", C.c_bool),
                ("timestamp_mode", C.c_int), ("beam_size", C.c_int)]


@contextmanager
def teacher_env():
    saved = {k: v for k, v in os.environ.items() if k.startswith(PREFIX)}
    for k in saved:
        del os.environ[k]
    os.environ.update(ENV)
    try:
        yield
    finally:
        for k in list(os.environ):
            if k.startswith(PREFIX):
                del os.environ[k]
        os.environ.update(saved)


@contextmanager
def capture_stderr():
    """Capture native startup logs to prove the actual backend, not a request."""
    libc = C.CDLL(None)
    libc.fflush.argtypes, libc.fflush.restype = [C.c_void_p], C.c_int
    sys.stderr.flush()
    libc.fflush(None)
    saved = os.dup(2)
    try:
        with tempfile.TemporaryFile() as tmp:
            os.dup2(tmp.fileno(), 2)
            try:
                yield tmp
            finally:
                sys.stderr.flush()
                libc.fflush(None)
                os.dup2(saved, 2)
                tmp.seek(0)
                sys.stderr.write(tmp.read().decode("utf-8", errors="replace"))
    finally:
        os.close(saved)


class Excluded(ValueError):
    """Known non-training clip (capped, empty, forbidden, or CTC-infeasible)."""


class Native:
    def __init__(self, path):
        self.ctx = None
        self.lib = C.CDLL(str(path))
        self.libc = C.CDLL(None)
        self.libc.free.argtypes, self.libc.free.restype = [C.c_void_p], None
        self.libc.fflush.argtypes, self.libc.fflush.restype = [C.c_void_p], C.c_int
        lib = self.lib
        I, P, F, S = C.c_int, C.c_void_p, C.c_float, C.c_char_p
        PI, PF, PT = C.POINTER(I), C.POINTER(F), C.POINTER(C.c_int32)

        def bind(name, args, restype):
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, restype

        bind("cohere_v2_context_default_params", [], Params)
        bind("cohere_v2_init_from_file", [S, Params], P)
        bind("cohere_v2_free", [P], None)
        if hasattr(lib, "crispasr_set_gpu_backend"):
            bind("crispasr_set_gpu_backend", [S], None)
        for name in ("n_mels", "d_enc", "vocab_size", "eos_id"):
            bind("cohere_v2_" + name, [P], I)
        bind("cohere_v2_token_bytes", [P, I, PI], P)
        bind("cohere_v2_token_is_draft_allowed", [P, I], C.c_bool)
        bind("cohere_v2_compute_mel", [P, PF, I, PI], PF)
        bind("cohere_v2_run_encoder", [P, PF, I, PI, PI, C.POINTER(PF), I], PF)
        bind("cohere_v2_build_prompt", [P, S, S, PT, I], I)
        bind("cohere_v2_decode_greedy", [P, PF, I, PT, I, I, PI, C.POINTER(PF), PI], PT)

    def open(self, teacher, device, threads, cap, language="en"):
        if language not in ("en", "de"):
            raise ValueError("unsupported prompt language")
        lib = self.lib
        if hasattr(lib, "crispasr_set_gpu_backend"):
            lib.crispasr_set_gpu_backend(device.encode())
        elif device != "cpu":
            raise RuntimeError("native probe lacks explicit GPU backend selector")
        params = lib.cohere_v2_context_default_params()
        params.n_threads, params.verbosity = threads, 1
        params.use_gpu, params.word_timestamps = device != "cpu", False
        params.beam_size, params.max_new_tokens = 1, cap
        with capture_stderr() as log:
            self.ctx = lib.cohere_v2_init_from_file(os.fsencode(teacher), params)
            self.libc.fflush(None)
            log.flush()
            log.seek(0)
            init_log = log.read().decode("utf-8", errors="replace")
        if not self.ctx:
            raise RuntimeError("native Cohere v2 init failed")
        match = BACKEND_RE.search(init_log)
        if not match:
            raise RuntimeError("could not identify actual Cohere backend")
        self.observed_backend = match.group(1).strip()
        if not self.observed_backend.lower().startswith(BACKEND_PREFIXES[device]):
            raise RuntimeError(f"requested {device}, observed {self.observed_backend}")
        self.input_dim = lib.cohere_v2_d_enc(self.ctx)
        self.vocab_size = lib.cohere_v2_vocab_size(self.ctx)
        self.eos_id = lib.cohere_v2_eos_id(self.ctx)
        if not (0 < self.input_dim <= 4096 and 1 < self.vocab_size <= 65536
                and 0 <= self.eos_id < self.vocab_size):
            raise RuntimeError("unsupported native encoder dimensions or vocabulary")
        h = hashlib.sha256(struct.pack("<I", self.vocab_size))
        forbidden = []
        for i in range(self.vocab_size):
            length = C.c_int(-1)
            ptr = lib.cohere_v2_token_bytes(self.ctx, i, C.byref(length))
            if not ptr or not 0 <= length.value <= 1024 * 1024:
                raise RuntimeError(f"invalid native token byte length for id {i}")
            h.update(struct.pack("<I", length.value))
            h.update(C.string_at(ptr, length.value))
            if not lib.cohere_v2_token_is_draft_allowed(self.ctx, i):
                forbidden.append(i)
        self.tokenizer_sha256 = h.hexdigest()
        self.forbidden = frozenset(forbidden)
        if self.eos_id not in self.forbidden:
            raise RuntimeError("native vocabulary erroneously permits EOS in draft")
        prompt = (C.c_int32 * 256)()
        n = lib.cohere_v2_build_prompt(self.ctx, language.encode("ascii"), b"verbatim", prompt, len(prompt))
        if not 0 < n <= len(prompt) or any(not 0 <= t < self.vocab_size for t in prompt[:n]):
            raise RuntimeError(f"invalid or unsupported native {language}/verbatim prompt")
        self.prompt = (C.c_int32 * n)(*prompt[:n])

    def close(self):
        if self.ctx:
            self.lib.cohere_v2_free(self.ctx)
            self.ctx = None

    def identity(self):
        return {"input_dim": self.input_dim, "vocab_size": self.vocab_size,
                "tokenizer_sha256": self.tokenizer_sha256, "forbidden_ids": sorted(self.forbidden)}

    def extract(self, pcm, cap):
        lib = self.lib
        mel, enc, ids = None, None, None
        logits = C.POINTER(C.c_float)()
        try:
            tm, te, dim, n_ids, n_steps = (C.c_int() for _ in range(5))
            mel = lib.cohere_v2_compute_mel(self.ctx, pcm.ctypes.data_as(C.POINTER(C.c_float)), len(pcm), C.byref(tm))
            if not mel or not 0 < tm.value <= 4000:
                raise RuntimeError("invalid native mel output")
            enc = lib.cohere_v2_run_encoder(self.ctx, mel, tm.value, C.byref(te), C.byref(dim), None, 0)
            if not enc or not 0 < te.value <= tm.value or dim.value != self.input_dim:
                raise RuntimeError("invalid native encoder output")
            # Native header explicitly returns time-major final RMSNorm [T,D].
            features = np.ctypeslib.as_array(enc, shape=(te.value * dim.value,)).reshape(te.value, dim.value).copy()
            if not np.isfinite(features).all() or np.any(np.abs(features) > 1024.0):
                raise RuntimeError("nonfinite or excessive-magnitude encoder output")
            ids = lib.cohere_v2_decode_greedy(self.ctx, enc, te.value, self.prompt, len(self.prompt), cap,
                                             C.byref(n_ids), C.byref(logits), C.byref(n_steps))
            if not ids or not logits or not 0 <= n_ids.value <= cap or not 0 < n_steps.value <= cap:
                raise RuntimeError("invalid native greedy output")
            targets = np.ctypeslib.as_array(ids, shape=(n_ids.value,)).copy()
            if np.any((targets < 0) | (targets >= self.vocab_size)):
                raise RuntimeError("teacher returned invalid token id")
            scores = np.ctypeslib.as_array(logits, shape=(n_steps.value * self.vocab_size,)).reshape(
                n_steps.value, self.vocab_size)
            if not np.isfinite(scores).all():
                raise RuntimeError("nonfinite native decoder logits")
            maxima = np.argmax(scores, axis=1)
            if not np.array_equal(maxima[:len(targets)], targets):
                raise RuntimeError("native logits do not match the returned greedy token IDs")
            if n_steps.value == len(targets):
                raise Excluded("no_eos_before_generation_limit")
            if n_steps.value != len(targets) + 1 or maxima[-1] != self.eos_id:
                raise RuntimeError("native decode did not report the expected terminal EOS")
            if not len(targets):
                raise Excluded("empty_teacher_target")
            if any(int(t) in self.forbidden for t in targets):
                raise Excluded("forbidden_teacher_target")
            required_frames = len(targets) + np.count_nonzero(targets[1:] == targets[:-1])
            if required_frames > 2 * len(features):
                raise Excluded("ctc_infeasible_at_2x_upsampling")
            return features, targets.astype(np.int32, copy=False)
        finally:
            # Every one of these stage output buffers is malloc'd by the C ABI.
            # Free even if shape/decoder checks failed after a successful stage.
            for ptr in (logits, ids, enc, mel):
                if ptr:
                    self.libc.free(C.cast(ptr, C.c_void_p))


def write_json(path, data):
    # Publish only complete JSON files, and never overwrite an existing dataset.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    if path.name == "manifest.json" and tmp.stat().st_size > MAX_MANIFEST:
        tmp.unlink()
        raise ValueError("output manifest is oversized")
    tmp.replace(path)



def audit_row(row):
    audit = {k: row[k] for k in ("id", "split", "audio_sha256", "license", "source", "rights", "language", "mode")}
    if "group" in row:
        audit["group"] = row["group"]
    return audit


def durable_replace(path, writer):
    """Publish a complete file before its referencing journal record (POSIX)."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


def durable_json(path, data):
    payload = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if len(payload) > MAX_MANIFEST:
        raise ValueError("output JSON is oversized")
    durable_replace(path, lambda stream: stream.write(payload))


def extract_row(args, native, output, ix, entry, durable=False):
    row, source, pcm_hash = entry
    audit = audit_row(row)
    try:
        pcm = read_pcm(source, row["audio_sha256"])
        features, targets = native.extract(pcm, args.max_new_tokens)
    except Excluded as exc:
        return "excluded", dict(audit, reason=str(exc))
    relative = f"features/{ix:08d}.npz"
    file = output / relative
    if durable:
        durable_replace(file, lambda stream: np.savez(stream, features=features, target_ids=targets))
    else:
        np.savez(file, features=features, target_ids=targets)
    return "samples", dict(audit, path=relative, pcm_sha256=pcm_hash, feature_sha256=sha256(file),
                           frames=len(features), tokens=len(targets))


def pin_signature(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def verify_extraction_pins(args, base):
    check_pin(args.manifest, args.manifest_sha, "audio manifest after extraction")
    check_pin(args.teacher, base["teacher_sha256"], "teacher after extraction")
    check_pin(args.lib, base["extraction"]["library_sha256"], "library after extraction")


def resume_record(output, record, ix, entry, identity_hash, base):
    """Never adopt an archive without an exact, pinned row receipt."""
    from cohere_spec_draft import _load_features

    if (not isinstance(record, dict) or set(record) != {"identity_sha256", "index", "kind", "row"}
            or record.get("identity_sha256") != identity_hash or type(record.get("index")) is not int
            or record["index"] != ix
            or not isinstance(record.get("row"), dict)):
        raise ValueError(f"invalid extraction journal record {ix}")
    kind, saved = record["kind"], record["row"]
    row, _, pcm_hash = entry
    audit = audit_row(row)
    if any(saved.get(k) != v for k, v in audit.items()):
        raise ValueError(f"journal audio metadata mismatch at row {ix}")
    if kind == "excluded":
        if set(saved) != set(audit) | {"reason"} or saved["reason"] not in (
                "no_eos_before_generation_limit", "empty_teacher_target", "forbidden_teacher_target",
                "ctc_infeasible_at_2x_upsampling"):
            raise ValueError(f"invalid exclusion journal at row {ix}")
    elif kind == "samples":
        relative = f"features/{ix:08d}.npz"
        if (set(saved) != set(audit) | {"path", "pcm_sha256", "feature_sha256", "frames", "tokens"}
                or saved.get("path") != relative or saved.get("pcm_sha256") != pcm_hash):
            raise ValueError(f"journal feature metadata mismatch at row {ix}")
        file = output / relative
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"missing or unsafe journal feature at row {ix}")
        check_pin(file, saved["feature_sha256"], f"journal feature {ix}")
        x, y = _load_features(file, base["input_dim"], base["vocab_size"], set(base["forbidden_ids"]))
        if saved["frames"] != len(x) or saved["tokens"] != len(y):
            raise ValueError(f"journal feature shape mismatch at row {ix}")
    else:
        raise ValueError(f"unknown journal result at row {ix}")
    return kind, saved


def extract_resumable(args, native, base, rows, output):
    # The lock also protects against two workers attempting the same output.
    # An unsealed pre-journal extraction directory is deliberately not adopted.
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = output / ".extract.lock"
    with lock.open("a+b") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "manifest.json").exists():
            raise ValueError("completed feature manifest already exists")
        journal, features = output / "journal", output / "features"
        identity_path = journal / "identity.json"
        identity = dict(schema_version=1, base=base, audio_manifest_sha256=args.manifest_sha,
                        extractor_sha256=sha256(Path(__file__)),
                        platform=platform.system(), machine=platform.machine(),
                        numpy_version=np.__version__, python_version=list(sys.version_info[:3]))
        identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if not identity_path.exists():
            if any(p != lock for p in output.iterdir()):
                raise ValueError("existing output has no extraction journal identity; use a new directory")
            journal.mkdir(mode=0o700)
            features.mkdir(mode=0o700)
            durable_json(identity_path, identity)
        elif (journal.is_symlink() or features.is_symlink() or identity_path.is_symlink()
              or not features.is_dir() or read_json(identity_path) != identity):
            raise ValueError("extraction journal identity mismatch")
        if any(p.is_symlink() for p in journal.iterdir()) or any(p.is_symlink() for p in features.iterdir()):
            raise ValueError("unsafe symlink in extraction journal or features")
        # A terminated process can leave a temporary file or a single canonical
        # NPZ without a sealed row receipt. Recompute that row, never adopt it.
        for folder in (journal, features):
            for p in folder.glob(".pending-*"):
                if not p.is_file():
                    raise ValueError("invalid extraction temporary file")
                p.unlink()
        records = sorted(p for p in journal.iterdir() if p != identity_path)
        results = {"samples": [], "excluded": []}
        feature_hashes = set()

        def append(kind, saved):
            if kind == "samples":
                if saved["feature_sha256"] in feature_hashes:
                    raise RuntimeError("duplicate extracted feature file digest")
                feature_hashes.add(saved["feature_sha256"])
            results[kind].append(saved)

        if len(records) > len(rows):
            raise ValueError("journal has more records than audio rows")
        for ix, record in enumerate(records):
            if record.name != f"{ix:08d}.json" or not record.is_file() or record.stat().st_size > MAX_MANIFEST:
                raise ValueError("non-contiguous or invalid extraction journal")
            append(*resume_record(output, read_json(record), ix, rows[ix], identity_hash, base))
        start = len(records)
        expected = {Path(saved["path"]).name for saved in results["samples"]}
        orphan = features / f"{start:08d}.npz"
        observed = {p.name for p in features.iterdir()}
        if observed - expected - ({orphan.name} if start < len(rows) else set()) or expected - observed:
            raise ValueError("unexpected files in resumable feature directory")
        if start < len(rows) and orphan.exists():
            if not orphan.is_file():
                raise ValueError("invalid unsealed feature file")
            orphan.unlink()
        # Model/library bytes and audio manifest are SHA-verified at process
        # entry, resume and clean completion. Guard against live replacement
        # before each seal as well; WAV bytes are rehashed by extract_row.
        pinned = [args.manifest, args.teacher, args.lib]
        signatures = [pin_signature(p) for p in pinned]
        verify_extraction_pins(args, base)
        if signatures != [pin_signature(p) for p in pinned]:
            raise ValueError("extraction input changed during initial pin check")
        end = min(len(rows), start + args.max_new_rows) if args.max_new_rows else len(rows)
        try:
            for ix in range(start, end):
                kind, saved = extract_row(args, native, output, ix, rows[ix], durable=True)
                if signatures != [pin_signature(p) for p in pinned]:
                    raise ValueError("extraction input changed before row seal")
                record = dict(identity_sha256=identity_hash, index=ix, kind=kind, row=saved)
                append(*resume_record(output, record, ix, rows[ix], identity_hash, base))
                durable_json(journal / f"{ix:08d}.json", record)
            verify_extraction_pins(args, base)
            if end < len(rows):
                print(f"checkpointed {end}/{len(rows)} rows; no complete manifest")
                return
            if {s["split"] for s in results["samples"]} != {row["split"] for row, _, _ in rows}:
                raise RuntimeError("extraction excluded every sample in a required split")
            durable_json(output / "manifest.json", dict(base, **results,
                         audio_manifest_sha256=args.manifest_sha, complete=True))
            (output / "incomplete.json").unlink(missing_ok=True)
        except (OSError, RuntimeError, ValueError, wave.Error, EOFError) as exc:
            durable_json(output / "incomplete.json", dict(base, **results,
                         audio_manifest_sha256=args.manifest_sha, complete=False, error=str(exc)))
            raise
        print(f"wrote {len(results['samples'])} samples, excluded {len(results['excluded'])}: "
              f"{output / 'manifest.json'}")


def extract(args, native, base, loaded):
    metadata, rows = loaded
    if "tokenizer_sha256" in metadata and metadata["tokenizer_sha256"] != base["tokenizer_sha256"]:
        raise ValueError("manifest tokenizer fingerprint differs from pinned teacher")
    output = args.output.resolve()
    if args.resume:
        return extract_resumable(args, native, base, rows, output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    (output / "features").mkdir(mode=0o700)
    samples, excluded, feature_hashes = [], [], set()
    manifest_sha = args.manifest_sha
    base.update(samples=samples, excluded=excluded, audio_manifest_sha256=manifest_sha)
    try:
        for ix, entry in enumerate(rows):
            kind, saved = extract_row(args, native, output, ix, entry)
            if kind == "excluded":
                excluded.append(saved)
                continue
            feature_hash = saved["feature_sha256"]
            if feature_hash in feature_hashes:
                raise RuntimeError("duplicate extracted feature file digest")
            feature_hashes.add(feature_hash)
            samples.append(saved)
        if {s["split"] for s in samples} != {row["split"] for row, _, _ in rows}:
            raise RuntimeError("extraction excluded every sample in a required split")
        verify_extraction_pins(args, base)
        write_json(output / "manifest.json", dict(base, complete=True))
    except (OSError, RuntimeError, ValueError, wave.Error, EOFError) as exc:
        # No usable trainer manifest if any clip hard-failed or a required split
        # vanished. Keep an explicitly incomplete diagnostic for local review.
        write_json(output / "incomplete.json", dict(base, complete=False, error=str(exc)))
        raise
    print(f"wrote {len(samples)} samples, excluded {len(excluded)}: {output / 'manifest.json'}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("identity", "probe", "extract"):
        p = sub.add_parser(cmd)
        p.add_argument("--lib", type=Path, required=True, help="local native shared library with Cohere stage APIs")
        p.add_argument("--teacher", type=Path, required=True, help="local Cohere v2 GGUF")
        p.add_argument("--teacher-sha256", required=True, help="exact teacher GGUF digest (lowercase hex)")
        p.add_argument("--device", choices=BACKEND_PREFIXES, default="cpu")
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--language", choices=("en", "de"), default="en")
        p.add_argument("--max-new-tokens", type=int, default=512, help="skip clips without observed EOS at this limit")
        if cmd == "probe":
            p.add_argument("--audio", type=Path, required=True, help="local PCM WAV for qualification only")
            p.add_argument("--audio-sha256", required=True)
            p.add_argument("--correction-fixture", type=Path,
                           help="write a synthetic shadow head encoding two probe IDs and a deliberate error")
        if cmd == "extract":
            p.add_argument("--manifest", type=Path, required=True)
            p.add_argument("--output", type=Path, required=True, help="private extraction output directory")
            p.add_argument("--resume", action="store_true", help="create or continue a hash-bound extraction journal")
            p.add_argument("--max-new-rows", type=int, help="seal at most this many new inputs before pausing")
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 256 or not 1 <= args.max_new_tokens <= 1024:
        parser.error("threads must be 1..256, max-new-tokens 1..1024")
    if args.command == "extract" and args.max_new_rows is not None:
        if not args.resume or not 1 <= args.max_new_rows <= MAX_SAMPLES:
            parser.error("--max-new-rows requires --resume and must be 1..200000")
    return args


def main(argv=None):
    args = parse_args(argv)
    native = None
    try:
        if sys.platform not in ("linux", "darwin"):
            raise RuntimeError("native stage buffer ownership currently supported on Linux/macOS only")
        args.teacher, args.lib = local_file(args.teacher), local_file(args.lib)
        check_pin(args.teacher, args.teacher_sha256, "teacher")
        lib_sha = sha256(args.lib)
        loaded = None
        if args.command == "extract":
            args.manifest = local_file(args.manifest)
            args.manifest_sha = sha256(args.manifest)
            loaded = load_input(args.manifest, args.teacher_sha256, args.language)
            check_pin(args.manifest, args.manifest_sha, "audio manifest after validation")
        with teacher_env():
            native = Native(args.lib)
            native.open(args.teacher, args.device, args.threads, args.max_new_tokens, args.language)
            base = dict(schema_version=1, teacher_sha256=args.teacher_sha256, **native.identity(),
                        language=args.language, mode="verbatim", tap="final_norm",
                        extraction={"library_sha256": lib_sha, "device_requested": args.device,
                                    "backend_observed": native.observed_backend, "threads": args.threads,
                                    "max_new_tokens": args.max_new_tokens, "env": ENV,
                                    "teacher_decode": "native-greedy-stage-with-verified-eos"})
            if args.command == "identity":
                check_pin(args.teacher, args.teacher_sha256, "teacher after identity")
                check_pin(args.lib, lib_sha, "library after identity")
                print(json.dumps(base, indent=2, allow_nan=False))
            elif args.command == "probe":
                # Qualification of real native stage bindings without producing
                # any training dataset or asserting rights over the test clip.
                path = local_file(args.audio)
                pcm = read_pcm(path, args.audio_sha256)
                features, targets = native.extract(pcm, args.max_new_tokens)
                check_pin(args.teacher, args.teacher_sha256, "teacher after probe")
                check_pin(args.lib, lib_sha, "library after probe")
                check_pin(path, args.audio_sha256, "audio after probe")
                base.update(qualification_only=True, audio_sha256=args.audio_sha256,
                            frames=len(features), tokens=len(targets),
                            eos_verified=True, ctc_feasible=True)
                if args.correction_fixture:
                    from cohere_spec_draft import correction_fixture
                    base["correction_fixture"] = correction_fixture(base, targets, args.correction_fixture)
                print(json.dumps(base, indent=2, allow_nan=False))
            else:
                extract(args, native, base, loaded)
    except (AttributeError, OSError, RuntimeError, ValueError, wave.Error, EOFError, zipfile.BadZipFile) as exc:
        print(f"cohere_spec_extract: {exc}", file=sys.stderr)
        return 1
    finally:
        if native is not None:
            native.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
