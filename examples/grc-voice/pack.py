"""Pack a verified grc voice into the little-endian CFVOICE1 format."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import re
import struct
import tempfile

import numpy as np

from encode import load_vocab


DIGESTS = {
    "dsp_decoder.npz": "5e492bc00f8268365e10cec092abe26a99cfefe96987b9920e53d6c39675ae9c",
    "front_q8.bin": "640eca5f7b3f367d619eea6cd1ddc9ef3ec6a5e458b0515f65987d6928260fd6",
    "nano_q8_meta.h": "114dd18404a2982f9cf99cb52e3b04143be3e7ed9eb5c7d44b42d32d230f869c",
}
OMIT = {"minphase", "noise_fft", "mp_noclamp", "pads", "bands"}


def verified(directory, name):
    path = directory / name
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def frontend(data, metadata):
    definitions = re.findall(
        rb"^[ \t]*#define[ \t]+([A-Za-z_]\w*)[ \t]+([0-9]+)\b",
        metadata, re.MULTILINE,
    )
    constants = {key.decode("ascii"): int(value) for key, value in definitions}

    def read(field, shape, dtype="<f4"):
        offset = constants["NOFF_" + field]
        count = int(np.prod(shape))
        return np.frombuffer(data, dtype, count, offset).reshape(shape)

    def layer(name, outputs, inputs, kernel=None):
        stride = constants[f"NANO_{name}_N16"]
        width = inputs * (kernel or 1)
        if stride < width:
            raise ValueError(f"Invalid row width for {name}")
        rows = read(name + "_W8", (outputs, stride), "i1")
        scales = read(name + "_SCALE", (outputs, 1))
        weights = rows[:, :width] * scales
        if kernel is not None:
            weights = weights.reshape(outputs, inputs, kernel)
        yield name + "_W", weights
        yield name + "_B", read(name + "_BIAS", (outputs,))

    for name, channels in (("DUR_EMB", 26), ("AC_EMB", 48)):
        yield name, read(name + "_F32", (123, channels))

    for name, outputs, inputs in (
        ("DUR_PROJ", 26, 29),
        ("DUR_OUT", 1, 26),
        ("AC_TPROJ", 48, 50),
        ("AC_FPROJ", 48, 51),
        ("AC_OUT", 100, 48),
    ):
        yield from layer(name, outputs, inputs)

    for prefix, channels, kernel in (
        ("DUR_B", 26, 3), ("AC_TB", 48, 5), ("AC_FB", 48, 5),
    ):
        for index in range(3):
            block = f"{prefix}{index}"
            yield block + "_SCALE", read(block + "_SCALE_F32", (1,))
            for conv in range(2):
                yield from layer(f"{block}_C{conv}", channels, channels, kernel)


def vocabulary_tensor(path):
    vocab = load_vocab(path)
    codepoints = np.zeros(120, dtype="<f4")
    for char, index in vocab.items():
        if char != "<unk>":
            codepoints[index] = ord(char)
    return codepoints


def tensors(directory):
    yield "VOCAB", vocabulary_tensor(directory / "vocab.json")
    data = verified(directory, "front_q8.bin")
    metadata = verified(directory, "nano_q8_meta.h")
    decoder = verified(directory, "dsp_decoder.npz")
    yield from frontend(data, metadata)
    with np.load(io.BytesIO(decoder), allow_pickle=False) as archive:
        for name in archive.files:
            if name not in OMIT:
                yield name, archive[name]


def write_voice(stream, entries):
    def integers(*values):
        stream.write(struct.pack("<" + "I" * len(values), *values))

    stream.write(b"CFVOICE1")
    integers(0)
    names = set()
    for name, value in entries:
        if name in names:
            raise ValueError(f"Duplicate tensor {name}")
        names.add(name)
        key = name.encode("ascii")
        array = np.asarray(value, dtype="<f4", order="C")
        integers(len(key))
        stream.write(key)
        integers(array.ndim, *array.shape)
        stream.write(array.tobytes(order="C"))
    stream.seek(8)
    integers(len(names))


def pack(directory, output):
    if any(output.resolve() == (directory / name).resolve() for name in (*DIGESTS, "vocab.json")):
        raise ValueError("Output would overwrite a model input")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        try:
            write_voice(stream, tensors(directory))
            stream.close()
            os.replace(stream.name, output)
        finally:
            if not stream.closed:
                stream.close()
            if os.path.exists(stream.name):
                os.unlink(stream.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, metavar="DIRECTORY")
    parser.add_argument("output", type=Path, metavar="OUTPUT")
    args = parser.parse_args()
    try:
        pack(args.directory, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
