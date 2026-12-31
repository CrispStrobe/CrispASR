#!/usr/bin/env python3
"""
Convert oddadmix/tiny-voca-arabic-code-switching (Apache-2.0) -> one GGUF
(arch "tiny-voca").

Source model: https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching
    model.safetensors (or tiny-voca-arabic-code-switching.pt), onnx/model.json,
    phonemizer/lexicon.tsv, tiny_voca/text.py

Tiny-Voca v2 is NOT VITS. It is a feed-forward transformer with a pitch-driven
source-filter waveform head:

    phoneme + stress + voice -> transformer encoder (4 rotary blocks)
        -> duration predictor (conv k=3 x2 + linear) -> repeat tokens by
           duration -> frame transformer A (2 blocks) -> pitch/voicing/energy
        -> frame transformer B (5 blocks) -> filter parameters (cepstra)
        -> harmonic pulse train (from F0) and gaussian noise, each shaped by
           its time-varying complex-cepstrum filter in the STFT domain
        -> 24 kHz waveform (hop 256 samples per frame)

Tensor names are kept identical to the PyTorch state_dict, so a diff harness
can compare per-stage dumps against tools/reference_backends/tiny_voca_tts.py.
GGUFWriter reverses numpy dims, so ne is ggml order; the raw bytes are PyTorch
row-major (e.g. a Linear [out, in] weight is ne = (in, out)).

Front-end data carried in the GGUF (the C++ runtime has no Python):
  * tiny_voca.symbols            - the 86-symbol phoneme inventory (id = index)
  * tiny_voca.voices             - voice names ("arcs_male", "arcs_female")
  * tiny_voca.en_lexicon         - "word<TAB>ˈphone phone ..." lines built from
                                   dizione's lexicon.tsv (CMUdict-derived IPA of
                                   the same inventory), so C++ English lookup is
                                   the reference dictionary, not a guess.
  * tiny_voca.ar_glossary        - "bare<TAB>vowelled" lines: CATT-derived
                                   vowelization of frequent Arabic words. The
                                   neural CATT diacritizer used by the reference
                                   pipeline is not part of the C++ runtime; this
                                   lexicon approximates it (see docs/tts.md).

Usage:
    python models/convert-tiny-voca-to-gguf.py \
        --input /path/to/tiny-voca-arabic-code-switching/model.safetensors \
        --dizione-data /path/to/phonemizer \
        --ar-glossary /path/to/ar_glossary.tsv \
        --output tiny-voca-arabic-code-switching-f32.gguf [--ftype f32|f16]
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import numpy as np

try:
    from gguf import GGUFWriter, GGMLQuantizationType
except ImportError:
    sys.exit("pip install gguf")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _speaker_identity_arg import add_speaker_identity_arg, stamp_speaker_identity
except ImportError:
    def add_speaker_identity_arg(ap):
        return ap

    def stamp_speaker_identity(writer, args, voice_name=None):
        return False

ARCH = "tiny-voca"

# 86-symbol inventory, identical to tiny_voca/text.py SYMBOLS and onnx/model.json.
SYMBOLS = [
    "<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
    ",", ".", "?", "!", ";", ":", "…",
    "b", "d", "dʒ", "dˤ", "f", "h", "j", "k", "l", "lˤ", "m", "n", "q", "r",
    "s", "sˤ", "t", "tˤ", "w", "x", "z", "ð", "ðˤ", "ħ", "ɣ", "ʃ", "ʔ", "ʕ",
    "θ", "p", "ɡ", "v", "ʒ", "ŋ", "ɹ", "tʃ", "ɾ",
    "a", "i", "u", "aː", "iː", "uː", "ɑ", "ɑː", "ə", "ɐ", "ɚ", "ᵻ", "ɪ",
    "ɛ", "æ", "ʌ", "ɔ", "ɔː", "ʊ", "ɜː", "eɪ", "aɪ", "ɔɪ", "oʊ", "aʊ",
    "iə", "oː", "ɑːɹ", "ɔːɹ", "oːɹ", "ɪɹ", "ɛɹ", "ʊɹ", "aɪɚ", "aɪə", "əl",
    "n̩",
]
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}

# Config defaults matching tiny_voca/config.py (the checkpoint metadata is
# authoritative; these only fill gaps in an older file).
CONFIG_DEFAULTS = {
    "sample_rate": 24000, "hop": 256, "channels": 192, "heads": 4,
    "feedforward": 640, "kernel": 7, "encoder_layers": 4, "prosody_layers": 2,
    "acoustic_layers": 5, "predictor_channels": 128, "synth_fft": 512,
    "synth_hop": 128, "noise_fft": 256, "noise_hop": 64, "cep_causal": 80,
    "cep_anti": 16, "noise_cep": 32, "harmonic_limit": 0.47, "max_tokens": 512,
    "max_frames": 3000, "f0_min": 50.0, "f0_max": 600.0,
    "pitch_reference_hz": 200.0, "vocab_size": len(SYMBOLS),
}


def read_safetensors(path):
    """-> (meta dict, {name: np.ndarray float32})."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        meta = header.pop("__metadata__", {}) or {}
        data = f.read()
    out = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        buf = data[start:end]
        dtype = info["dtype"]
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype=np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32)
        else:
            raise SystemExit(f"unsupported dtype {dtype} for {name}")
        out[name] = arr.reshape(info["shape"]).astype(np.float32, copy=False)
    return meta, out


def read_checkpoint(path):
    """-> (config dict, meta dict, {name: np.ndarray float32})."""
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 4:
        raise SystemExit("unsupported checkpoint format (expected format_version 4)")
    weights = {k: v.float().numpy().copy() for k, v in state["model"].items()}
    return state["config"], state, weights


def build_en_lexicon(directory, skipped):
    """dizione lexicon.tsv -> "word\\tˈphone phone ..." lines.

    lexicon.tsv already stores the converted inventory phones with stress
    marks (convert.from_text notation), so it can be written verbatim.
    Entries containing a phone outside the 86-symbol set are dropped (and
    counted); there should be none.
    """
    path = os.path.join(directory, "lexicon.tsv")
    if not os.path.exists(path):
        raise SystemExit(f"no lexicon.tsv in {directory}")
    lines = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            continue
        word, text = line.split("\t", 1)
        phones = []
        ok = True
        for unit in text.split():
            phone = unit[1:] if unit[0] in "ˈˌ" else unit
            if phone not in SYMBOL_TO_ID:
                ok = False
                break
            phones.append(unit)
        if not ok:
            skipped.append(word)
            continue
        lines.append(word + "\t" + " ".join(phones))
    return lines


def build_ar_glossary(path, skipped):
    """Bare -> vowelled lines. Only words whose marks-stripped output matches
    the input are kept (letters never change)."""
    marks = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670"
    lines = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if "\t" not in line:
            continue
        bare, vowelled = line.split("\t", 1)
        if "".join(c for c in vowelled if c not in marks) != bare:
            skipped.append(bare)
            continue
        lines.append(bare + "\t" + vowelled)
    return lines


def verify_gguf(path, weights, ftype):
    """Read the file back and compare every tensor against the source."""
    from gguf import GGUFReader
    reader = GGUFReader(path)
    seen = set()
    for t in reader.tensors:
        name = t.name
        if name not in weights:
            raise SystemExit(f"verify: unexpected tensor {name}")
        seen.add(name)
        ref = weights[name]
        got = np.array(t.data, dtype=np.float32).reshape(ref.shape)
        if ftype == "f16":
            ref = ref.astype(np.float16).astype(np.float32)
        err = float(np.max(np.abs(got - ref))) if ref.size else 0.0
        if err != 0.0:
            raise SystemExit(f"verify: tensor {name} differs, max_abs={err}")
    missing = set(weights) - seen
    if missing:
        raise SystemExit(f"verify: {len(missing)} tensors missing, e.g. {sorted(missing)[:3]}")
    return len(seen)


def main():
    ap = argparse.ArgumentParser(description="Tiny-Voca (Arabic code-switching) -> GGUF")
    ap.add_argument("--input", required=True, help="model.safetensors or .pt checkpoint")
    ap.add_argument("--output", required=True)
    ap.add_argument("--dizione-data", default=os.environ.get("DIZIONE_DATA", ""),
                    help="directory with lexicon.tsv (default: $DIZIONE_DATA)")
    ap.add_argument("--ar-glossary", default="",
                    help="optional TSV of bare<TAB>vowelled Arabic words")
    ap.add_argument("--ftype", choices=["f32", "f16"], default="f32")
    ap.add_argument("--no-en-lexicon", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    add_speaker_identity_arg(ap)
    args = ap.parse_args()

    if args.input.endswith(".safetensors"):
        meta, weights = read_safetensors(args.input)
        config = json.loads(meta.get("config", "{}"))
        calibration = json.loads(meta.get("duration_calibration", "{}"))
        fingerprint = json.loads(meta.get("frontend", "{}")).get("fingerprint", "")
        step = int(meta.get("step", "0") or 0)
        source_format = "safetensors"
    else:
        config, state, weights = read_checkpoint(args.input)
        calibration = state.get("duration_calibration") or {}
        fingerprint = (state.get("frontend") or {}).get("fingerprint", "")
        step = int(state.get("step", 0) or 0)
        source_format = "pt"

    cfg = dict(CONFIG_DEFAULTS)
    cfg.update(config)
    if cfg["vocab_size"] != len(SYMBOLS):
        raise SystemExit(f"vocab_size {cfg['vocab_size']} != {len(SYMBOLS)} symbols")

    # Architecture switches: absent keys are off (tiny_voca/config.py to_dict).
    voicing_gate = bool(cfg.get("voicing_gate", False))
    pulsed_noise = bool(cfg.get("pulsed_noise", False))

    speakers = list(cfg.get("speakers") or ["arcs_male", "arcs_female"])
    phone_offset = float(calibration.get("phone", 0.008))
    pause_offset = float(calibration.get("pause", 0.0))

    skipped_en, skipped_ar = [], []
    en_lines = []
    if not args.no_en_lexicon:
        if not args.dizione_data:
            raise SystemExit("--dizione-data (or $DIZIONE_DATA) is required for the English lexicon")
        en_lines = build_en_lexicon(args.dizione_data, skipped_en)
    ar_lines = build_ar_glossary(args.ar_glossary, skipped_ar) if args.ar_glossary else []

    qtype = GGMLQuantizationType.F16 if args.ftype == "f16" else GGMLQuantizationType.F32

    print(f"Writing GGUF: {args.output}")
    w = GGUFWriter(args.output, arch=ARCH)
    stamp_speaker_identity(w, args)
    w.add_name("tiny-voca-arabic-code-switching")
    w.add_file_type(qtype)
    w.add_uint32("tiny_voca.sample_rate", int(cfg["sample_rate"]))
    w.add_uint32("tiny_voca.hop", int(cfg["hop"]))
    w.add_uint32("tiny_voca.channels", int(cfg["channels"]))
    w.add_uint32("tiny_voca.heads", int(cfg["heads"]))
    w.add_uint32("tiny_voca.feedforward", int(cfg["feedforward"]))
    w.add_uint32("tiny_voca.kernel", int(cfg["kernel"]))
    w.add_uint32("tiny_voca.encoder_layers", int(cfg["encoder_layers"]))
    w.add_uint32("tiny_voca.prosody_layers", int(cfg["prosody_layers"]))
    w.add_uint32("tiny_voca.acoustic_layers", int(cfg["acoustic_layers"]))
    w.add_uint32("tiny_voca.predictor_channels", int(cfg["predictor_channels"]))
    w.add_uint32("tiny_voca.synth_fft", int(cfg["synth_fft"]))
    w.add_uint32("tiny_voca.synth_hop", int(cfg["synth_hop"]))
    w.add_uint32("tiny_voca.noise_fft", int(cfg["noise_fft"]))
    w.add_uint32("tiny_voca.noise_hop", int(cfg["noise_hop"]))
    w.add_uint32("tiny_voca.cep_causal", int(cfg["cep_causal"]))
    w.add_uint32("tiny_voca.cep_anti", int(cfg["cep_anti"]))
    w.add_uint32("tiny_voca.noise_cep", int(cfg["noise_cep"]))
    w.add_float32("tiny_voca.harmonic_limit", float(cfg["harmonic_limit"]))
    w.add_uint32("tiny_voca.max_tokens", int(cfg["max_tokens"]))
    w.add_uint32("tiny_voca.max_frames", int(cfg["max_frames"]))
    w.add_float32("tiny_voca.f0_min", float(cfg["f0_min"]))
    w.add_float32("tiny_voca.f0_max", float(cfg["f0_max"]))
    w.add_float32("tiny_voca.pitch_reference_hz", float(cfg["pitch_reference_hz"]))
    w.add_bool("tiny_voca.voicing_gate", voicing_gate)
    w.add_bool("tiny_voca.pulsed_noise", pulsed_noise)
    w.add_float32("tiny_voca.duration_phone_offset", phone_offset)
    w.add_float32("tiny_voca.duration_pause_offset", pause_offset)
    w.add_uint32("tiny_voca.n_vocab", len(SYMBOLS))
    w.add_uint32("tiny_voca.n_voices", len(speakers))
    w.add_uint32("tiny_voca.step", step)
    w.add_string("tiny_voca.source_format", source_format)
    w.add_string("tiny_voca.frontend_fingerprint", fingerprint)
    w.add_string("tiny_voca.license", "Apache-2.0")
    w.add_string("tiny_voca.upstream",
                 "https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching")
    w.add_array("tiny_voca.symbols", SYMBOLS)
    w.add_array("tiny_voca.voices", speakers)
    w.add_array("tokenizer.ggml.tokens", SYMBOLS)
    w.add_uint32("tokenizer.ggml.token_type_count", 5)
    if en_lines:
        w.add_string("tiny_voca.en_lexicon", "\n".join(en_lines) + "\n")
        w.add_uint32("tiny_voca.en_lexicon_size", len(en_lines))
    if ar_lines:
        w.add_string("tiny_voca.ar_glossary", "\n".join(ar_lines) + "\n")
        w.add_uint32("tiny_voca.ar_glossary_size", len(ar_lines))

    n_params = 0
    for name in sorted(weights):
        arr = weights[name]
        if qtype == GGMLQuantizationType.F16:
            arr = arr.astype(np.float16)
        else:
            arr = arr.astype(np.float32)
        w.add_tensor(name, np.ascontiguousarray(arr), raw_dtype=qtype)
        n_params += arr.size

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    size = os.path.getsize(args.output)
    print(f"Done: {len(weights)} tensors, {n_params/1e6:.2f}M params, {size/1024/1024:.1f} MB")
    print(f"  voices: {speakers}  symbols: {len(SYMBOLS)}  voicing_gate={voicing_gate} pulsed_noise={pulsed_noise}")
    print(f"  en lexicon: {len(en_lines)} words ({len(skipped_en)} skipped)")
    print(f"  ar glossary: {len(ar_lines)} words ({len(skipped_ar)} skipped)")
    if en_lines:
        print(f"  sample en: {en_lines[0]!r}")
    if ar_lines:
        print(f"  sample ar: {ar_lines[0]!r}")

    if not args.no_verify:
        n = verify_gguf(args.output, weights, args.ftype)
        print(f"  verify: {n} tensors match the source bit-for-bit")


if __name__ == "__main__":
    main()
