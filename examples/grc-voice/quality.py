"""Compare CFVOICE1 to pinned sanoTTS and Greek FLEURS controls. Run from repository root."""
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from sanotts import nano as front, nano_dsp as dsp

from encode import encode

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from tts_asr_roundtrip import SENTENCES, distance, greek_letters, normalize

VOICE = Path("voices/grc")
MODEL = Path("voices/grc.cfvoice")
WHISPER = Path("../whisper")
ANCIENT = SENTENCES["grc"] + [
    "ὁ παῖς τὸ βιβλίον ἀναγιγνώσκει",
    "οἱ φίλοι ἐν τῇ οἰκίᾳ εἰσίν",
    "καὶ τὸ φῶς ἐν τῇ σκοτίᾳ φαίνει",
    "ὁ δὲ Σωκράτης ἔφη",
]


def check(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unverified model: {path}")


def reference():
    metadata = front.parse_meta_header(VOICE / "nano_q8_meta.h")
    weights = front.NanoWeights((VOICE / "front_q8.bin").read_bytes(), None, metadata)
    decoder = dsp.DspWeights.load_npz(VOICE / "dsp_decoder.npz")

    def speak(text, *, stages=None):
        ids = np.array(encode(text, VOICE / "vocab.json"))
        durations = front.duration_forward(weights, ids)
        plan = front.acoustic_plan(weights, ids, durations)
        frames = front.acoustic_frames(weights, plan, 0, int(durations.sum()))
        controls = dsp.controls(decoder, frames, True, True)
        raw = dsp.render_controls(decoder, controls, seed=7)
        if stages is not None:
            stages.update(dur=durations, mel=frames, ctrl=controls, raw=raw)
        return np.clip(raw, -1, 1).astype(np.float32)

    return speak


def native():
    lib = c.CDLL("./libgrc.so")
    init = lib.mms_grc_init_from_file
    init.argtypes, init.restype = [c.c_char_p], c.c_void_p
    run = lib.mms_grc_synthesize
    run.argtypes = [c.c_void_p, c.c_char_p, c.POINTER(c.c_int)]
    run.restype = c.POINTER(c.c_float)
    close = lib.mms_grc_free
    close.argtypes, close.restype = [c.c_void_p], None
    free = c.CDLL(None).free
    free.argtypes, free.restype = [c.c_void_p], None
    model = init(bytes(MODEL))
    if not model:
        raise ValueError("CFVOICE1 initialization failed")

    def speak(text):
        size = c.c_int()
        pointer = run(model, text.encode(), c.byref(size))
        if not pointer:
            raise ValueError("CFVOICE1 synthesis failed")
        try:
            return np.ctypeslib.as_array(pointer, shape=(size.value,)).copy()
        finally:
            free(pointer)

    return speak, lambda: close(model)


def stats(text, heard):
    a, b = normalize(text, "grc"), normalize(heard, "grc")
    x, y = greek_letters(text), greek_letters(heard)
    return dict(word_errors=distance(a, b), words=len(a), letter_errors=distance(x, y), letters=len(x),
                empty=int(not b))


def verify_inputs(*, whisper=True):
    check(MODEL, "aae2cdd898f6e4f1599617e9108aeef230bb98e9d626ec0d0863cc92f5b98917")
    if whisper:
        verify_whisper()
    verify_controls()


def verify_whisper():
    check(WHISPER / "model.bin", "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671")
    for name, digest in {
        "config.json": "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
        "tokenizer.json": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
        "vocabulary.txt": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    }.items():
        check(WHISPER / name, digest)


def verify_controls():
    for name, digest in {
        "manifest.json": "114494eb1ffab16b86f976dde8407cfd60837881f297bf6a4299c5530e319305",
        "10515252308491498283.wav": "ded32a737617469447d92418846622d66a5a690a5a8421fee605a00328be04f3",
        "10973279655103868562.wav": "1b972341a39a5890c4bf0c8cb431613495cfcebff8e152ec20c3af77b92f22b1",
        "11156620843639925963.wav": "e51ed8ff71f66a2a8defd941c76c8d9659644c6e5159ba30533a211996ea46b0",
        "1189395906080797792.wav": "39488c64e6d13ea620a6fe614498c22b8f389b3c691ae5dbe759a313406c2b5e",
    }.items():
        check(Path("controls") / name, digest)


def main():
    from faster_whisper import WhisperModel

    verify_inputs()
    controls = json.loads(Path("controls/manifest.json").read_text())
    if len(controls) != 4:
        raise ValueError("Expected four Greek FLEURS controls")
    asr = WhisperModel(str(WHISPER), device="cpu", compute_type="int8", cpu_threads=2)

    def decode(pcm):
        segments, _ = asr.transcribe(pcm, language="el", beam_size=1, temperature=0.0,
                                     condition_on_previous_text=False, vad_filter=False,
                                     max_new_tokens=96)
        return " ".join(s.text.strip() for s in segments)

    rows = []
    baseline = reference()
    port, close = native()
    try:
        cases = [(f"grc-{i}", text, None) for i, text in enumerate(ANCIENT)]
        cases += [(key, item["text"], item["filename"]) for key, item in controls.items()]
        for key, text, filename in cases:
            row = {"id": key}
            if filename:
                signal, rate = sf.read(Path("controls") / filename, dtype="float32")
                if rate != 16000 or signal.ndim != 1:
                    raise ValueError("Expected 16 kHz mono FLEURS")
                row["human"] = stats(text, decode(signal))
            source, actual = baseline(text), port(text)
            if source.shape != actual.shape or not len(source):
                raise ValueError(f"Duration mismatch on {key}")
            row["samples"] = len(source)
            for name, audio in [("source", source), ("port", actual)]:
                if not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) <= 1e-4:
                    raise ValueError(f"Invalid PCM for {key}")
                heard = decode(resample_poly(audio, 2, 3))
                row[name] = stats(text, heard)
                if name == "source":
                    first = heard
                else:
                    row["asr_disagreement"] = distance(greek_letters(first), greek_letters(heard))
            row["rms_db"] = round(float(20 * np.log10(np.linalg.norm(actual) / np.sqrt(len(actual)))), 3)
            row["clipped_samples"] = int(np.count_nonzero(np.abs(actual) >= 1))
            row["correlation"] = float(np.corrcoef(source, actual)[0, 1])
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        close()
    Path("quality.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
