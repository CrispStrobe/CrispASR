"""Stage the first four distinct, short, encodable Greek FLEURS test utterances."""
import json
from pathlib import Path
import re
import tarfile
from urllib.request import urlopen

from encode import encode

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
BASE = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/el_gr"


def stage():
    folder = Path("controls")
    folder.mkdir(exist_ok=True)
    records = {}
    with urlopen(f"{BASE}/test.tsv", timeout=90) as lines:
        for line in lines:
            key, filename, text, *_ = line.decode().split("\t")
            if 25 <= len(text) <= 74 and re.fullmatch(r"[0-9]+\.wav", filename):
                try:
                    encode(text, "voices/grc/vocab.json")
                except ValueError:
                    continue
                records[filename] = (key, text)
    selected = {}
    with urlopen(f"{BASE}/audio/test.tar.gz", timeout=120) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for item in archive:
                name = Path(item.name).name
                if name not in records or not item.isfile() or not 1000 < item.size < 2000000:
                    continue
                key, text = records[name]
                if key in selected:
                    continue
                (folder / name).write_bytes(archive.extractfile(item).read())
                selected[key] = {"filename": name, "text": text}
                if len(selected) == 4:
                    break
    if len(selected) != 4:
        raise ValueError("Incomplete Greek control set")
    (folder / "manifest.json").write_text(json.dumps(selected, ensure_ascii=False))
    print("FLEURS controls:", list(selected))


if __name__ == "__main__":
    stage()
