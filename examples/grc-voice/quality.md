# Controlled Greek readback

Use a disposable Linux CPU worker. The standalone CFVOICE1 desktop C
API and the original sanoTTS nano runtime use the same local voice.
Keep model files and recordings outside Git.

The first four Ancient Greek prompts come from the standard round-trip
test. Four additional phrases test more running text. The Modern Greek
control uses four short utterances from the Greek test split of
[Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/el_gr)
by Conneau et al. The loader selects the first four different sentence
IDs in archive order whose text fits the voice alphabet and length range
25–74 characters. It checks the recordings and prompt manifest by digest
before inference. Each control transcript has three readings, one from
the original speaker and one from each speech engine.

[Whisper small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120)
runs with CPU INT8, explicit Greek, beam size one, zero temperature,
no transcript hints and no voice activity detector. Each utterance starts
fresh. Synthesized waveforms use the same 24 kHz to 16 kHz polyphase
resampling. The human controls are already mono 16 kHz.

## Reproduction

Use an isolated checkout with Python 3.13. Follow the [voice conversion](README.md)
through the C++ regression check to populate `voices/grc/` and
`voices/grc.cfvoice`. Run from the repository root.

```sh
set -eu
python -m pip install faster-whisper==1.2.1 ctranslate2==4.9.5 numpy==2.4.6 scipy==1.16.3 soundfile==0.14.0
mkdir -p ../sanotts ../whisper
curl -fsSL https://codeload.github.com/ampixa/sanoTTS/tar.gz/d6268eff9959f65c7a5d4e79927375ec012f2fab |
    tar -xz --strip-components=1 -C ../sanotts --wildcards '*/pypkg/*'
export PYTHONPATH="$PWD/../sanotts/pypkg"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120
for file in config.json tokenizer.json vocabulary.txt; do
    curl -fsSL "$base/$file" -o "../whisper/$file"
done
curl -fsSL "$base/model.bin" -o ../whisper/model.bin
c++ -std=c++17 -O2 -fPIC -shared -Isrc -Iexamples/grc-voice src/mms_grc.cpp -o libgrc.so
python -m unittest discover -s examples/grc-voice -p 'test_*.py'
python examples/grc-voice/fetch_controls.py
python examples/grc-voice/quality.py
python examples/grc-voice/score_quality.py quality.json
```

The scorer returns status 1 when the desktop voice exceeds 10% word
error on the eight Ancient Greek prompts. It pools edit counts across
utterances. The extra letter score ignores accents, spaces and final
sigma, as in the repository round-trip diagnostic. The pronunciation
of Ancient Greek cannot be established by a Modern Greek recognizer.
The control set helps detect problems across the recognition and
synthesis chain. It is too small to rank voices or establish a
population error rate.
