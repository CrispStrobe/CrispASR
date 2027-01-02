"""Pack the ampixa/sanoTTS Greek nano front and universal-mms-s128 DSP decoder."""
import argparse
import json
from pathlib import Path
import re
import unicodedata

from gguf import GGUFWriter
import numpy as np


def minphase():
    # The unclamped log-envelope has a fixed linear map to minimum phase.
    pos = 39 * np.log1p(np.linspace(0, 12000, 513) / 700) / np.log1p(12000 / 700)
    interp = np.maximum(0, 1 - np.abs(pos[:, None] - np.arange(40)))
    cep = np.fft.irfft(interp, axis=0)
    cep[1:512] *= 2
    cep[513:] = 0
    return np.fft.rfft(cep, axis=0).imag


def convert(root, dsp, output):
    header = (root / "nano_q8_meta.h").read_text()
    meta = {k: int(v) for k, v in re.findall(r"^#define (\w+) (\d+)$", header, re.M)}
    vocab = json.loads((root / "vocab.json").read_text())
    blob = (root / "front_q8.bin").read_bytes()
    expected = dict(VOCAB=123, DUR_HIDDEN=26, DUR_DEPTH=3, DUR_KERNEL=3, AC_HIDDEN=48,
                    AC_TOKEN_DEPTH=3, AC_DEPTH=3, AC_KERNEL=5, LOCAL_FEATURES=1,
                    MELS=100, DUR_MAX_DURATION=80, FRONT_BYTES=len(blob))
    if (any(meta.get("NANO_" + k) != v for k, v in expected.items()) or meta.get("NANO_WEIGHT_FORMAT", 0)
            or (vocab["iso"], vocab["bos_id"], vocab["eos_id"], vocab["id_offset"]) != ("grc", 121, 122, 1)):
        raise ValueError("Expected the Greek local-feature MMS nano Q8 front")
    ids = {k: [i + 1] for k, i in vocab["vocab"].items()}
    for k, v in list(ids.items()):
        if k != "ς" and len(k.title()) == 1:
            ids.setdefault(k.title(), v)

    for k, v in list(ids.items()):
        ids.setdefault(unicodedata.normalize("NFD", k), v)
    writer = GGUFWriter(output, arch="piper")
    writer.add_string("general.license", "cc-by-nc-4.0")
    writer.add_string("piper.frontend", "sano-mms")
    writer.add_string("piper.language_code", "grc")
    writer.add_string("piper.espeak_voice", "grc")
    writer.add_uint32("piper.sample_rate", 24000)
    writer.add_uint32("piper.n_upsample_stages", 0)
    writer.add_string("piper.phoneme_id_map", json.dumps(ids, ensure_ascii=False))

    def put(name, data):
        writer.add_tensor(name, np.ascontiguousarray(data, dtype=np.float32))

    def read(key, n, dtype="<f4"):
        return np.frombuffer(blob, dtype, n, meta["NOFF_" + key])

    def layer(key, rows, cols):
        stride = meta["NANO_" + key + "_N16"]
        q = read(key + "_W8", rows * stride, "i1").reshape(rows, stride)
        put(key + ".weight", q[:, :cols] * read(key + "_SCALE", rows)[:, None])
        put(key + ".bias", read(key + "_BIAS", rows))

    for name, width in [("DUR_EMB", 26), ("AC_EMB", 48)]:
        put(name, read(name + "_F32", 123 * width).reshape(123, width))
    layer("DUR_PROJ", 26, 29)
    layer("DUR_OUT", 1, 26)
    layer("AC_TPROJ", 48, 50)
    layer("AC_FPROJ", 48, 51)
    layer("AC_OUT", 100, 48)
    for prefix, width, kernel in [("DUR_B", 26, 3), ("AC_TB", 48, 5), ("AC_FB", 48, 5)]:
        for i in range(3):
            block = prefix + str(i)
            for conv in ("_C0", "_C1"):
                layer(block + conv, width, width * kernel)
            put(block + ".scale", read(block + "_SCALE_F32", 1))

    with np.load(dsp, allow_pickle=False) as dec:
        if (list(dec["pads"]) != [1, 1] + [3, 1] * 5 or list(dec["bands"]) != [40, 24]
                or int(dec["noise_fft"]) != 512 or not dec["minphase"] or not dec["mp_noclamp"]):
            raise ValueError("Expected universal-mms-s128 with unclamped minimum phase")
        for key in ("theta", "inp_w", "inp_b", "norm_w", "norm_b", "head_w", "head_b"):
            put(key, dec[key].reshape(128, 300) if key == "inp_w" else dec[key])
        for i in range(5):
            for key in ("dw_w", "dw_b", "n_w", "n_b", "p1_w", "p1_b", "p2_w", "p2_b", "gamma"):
                name = f"b{i}_{key}"
                put(name, dec[name].squeeze())
    put("phase", minphase())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("front", type=Path)
    parser.add_argument("dsp", type=Path)
    parser.add_argument("output")
    args = parser.parse_args()
    convert(args.front, args.dsp, args.output)
