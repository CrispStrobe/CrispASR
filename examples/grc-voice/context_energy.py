"""Compare energy in the same model token span in isolated articles and phrases."""
import json

import numpy as np

from encode import encode
from quality import VOICE, native, reference, verify_inputs

PHRASES = ["ταῖς πόλεσιν", "ἡ θάλασσα", "τὰ βιβλία"]


def observe(text, baseline, port):
    stages = {}
    source = baseline(text, stages=stages)
    audio = port(text)
    word = text.split()[0]
    count = len(encode(word, VOICE / "vocab.json")) - 2
    duration = stages["dur"]
    # Each synthesized frame hops 256 samples. Exclude the two boundary IDs.
    start = int(duration[0]) * 256
    end = int(duration[:count + 1].sum()) * 256
    if not 0 <= start < end <= len(audio) or len(audio) != len(source):
        raise ValueError(f"Unusable interval for {text}")
    def level(signal):
        return float(10 * np.log10(np.mean(signal[start:end].astype(np.float64) ** 2)))
    return dict(text=text, start=start, end=end, source_db=level(source), reader_db=level(audio))


def main():
    verify_inputs(whisper=False)
    baseline = reference()
    port, close = native()
    try:
        cases = [observe(text, baseline, port) for phrase in PHRASES for text in (phrase.split()[0], phrase)]
        print(json.dumps(cases, ensure_ascii=False, indent=2, allow_nan=False))
    finally:
        close()


if __name__ == "__main__":
    main()
