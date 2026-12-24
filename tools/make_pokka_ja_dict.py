#!/usr/bin/env python3
"""Package the Open JTalk / MeCab dictionary of pyopenjtalk-plus 0.4.1.post11 as pokka-ja-dict.gguf.

The Pokka Japanese frontend (src/pokka_ja) needs the compiled dictionary pyopenjtalk-plus ships (pyopenjtalk/dictionary:
NAIST-JDIC based, modified BSD -- COPYING; package MIT). The files are stored byte-for-byte as I8 tensors
`file.<name>` with their sha256 in the metadata; the runtime extracts them once into a directory and checks every
hash. The wheel is pinned by sha256.

  python tools/make_pokka_ja_dict.py --wheel pyopenjtalk_plus-0.4.1.post11-cp312-...whl --output pokka-ja-dict.gguf
"""
import argparse
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import gguf

# pyopenjtalk-plus 0.4.1.post11 pyopenjtalk/dictionary/* (identical in every wheel of that release): name -> sha256
FILE_SHA256 = {
    "char.bin": "1a3ade6a84c0e6b1cfbd04f3803f32aefe37139724359f2a6cc72abf68099b06",
    "matrix.bin": "62fd16b4f64c851d5dc352ef0d5740c5fc83ddc7c203b2b0b1fc5271969a14ce",
    "sys.dic": "672fb2ebf08f11aaa0644c792303260ccc29ca0acdea708c3f2fdb1580c8207d",
    "unk.dic": "f8ce58a6b49795680d68c4f2c5801296d4d3b047b4b7708baa1610f7e2d91f1f",
    "left-id.def": "db1adac8a7f9e5854cd82ea044c85115249206c8181b9d88cf92ae2ee5e87b84",
    "right-id.def": "db1adac8a7f9e5854cd82ea044c85115249206c8181b9d88cf92ae2ee5e87b84",
    "pos-id.def": "3460aa742053085af47cdfc889a1e0e6f557e89b406e501ba81c9ccc286de0c7",
    "rewrite.def": "7f7c8dfbfe24092e8a149a9b6e0a3a7f1c2cf37d6c3dc29d1cccc6c004da9c1c",
    "COPYING": "f4eca42ebd930e2c6e57fca58319d989bebcd1510cb7714b149c50f5425135ea",
}
FILES = list(FILE_SHA256)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", type=Path, help="a pyopenjtalk-plus 0.4.1.post11 wheel")
    ap.add_argument("--from-installed", action="store_true", help="read the installed pyopenjtalk package instead")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--expect-wheel-sha256", default=None)
    a = ap.parse_args()
    if a.from_installed:
        import pyopenjtalk
        ddir = Path(pyopenjtalk.__file__).parent / "dictionary"
        read = lambda f: (ddir / f).read_bytes()  # noqa: E731
        source = f"installed pyopenjtalk {getattr(pyopenjtalk, '__version__', '?')} ({ddir})"
    else:
        raw = a.wheel.read_bytes()
        wsha = hashlib.sha256(raw).hexdigest()
        if a.expect_wheel_sha256 and wsha != a.expect_wheel_sha256:
            sys.exit(f"wheel sha256 {wsha} != expected {a.expect_wheel_sha256}")
        z = zipfile.ZipFile(io.BytesIO(raw))
        names = {Path(n).name: n for n in z.namelist() if n.startswith("pyopenjtalk/dictionary/")}
        read = lambda f: z.read(names[f])  # noqa: E731
        source = f"{a.wheel.name} sha256 {wsha}"
    w = gguf.GGUFWriter(str(a.output), "pokka-ja-dict")
    w.add_string("pokka_ja_dict.source", source)
    w.add_string("pokka_ja_dict.package", "pyopenjtalk-plus 0.4.1.post11 (MIT); dictionary NAIST-JDIC based (BSD, COPYING)")
    w.add_array("pokka_ja_dict.files", FILES)
    shas = []
    total = 0
    for f in FILES:
        data = read(f)
        sha = hashlib.sha256(data).hexdigest()
        if sha != FILE_SHA256[f]:
            sys.exit(f"{f}: sha256 {sha} != pinned {FILE_SHA256[f]} (not pyopenjtalk-plus 0.4.1.post11)")
        shas.append(sha)
        total += len(data)
        w.add_tensor(f"file.{f}", np.frombuffer(data, dtype=np.int8).copy(), raw_dtype=gguf.GGMLQuantizationType.I8)
    w.add_array("pokka_ja_dict.sha256", shas)
    w.add_string("pokka_ja_dict.copying", read("COPYING").decode("utf-8"))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.output}: {len(FILES)} files, {total / 2**20:.1f} MiB, from {source}")


if __name__ == "__main__":
    main()
