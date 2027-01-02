# Ancient Greek speech

The experimental CPU backend `mms-grc` consumes one local CFVOICE1 file.
It accepts UTF-8 Greek and emits mono 24 kHz samples. Enable it explicitly.
A successful compile does not download the voice.

## Model preparation

Check the [voice card](https://huggingface.co/ampixa/sanoTTS/blob/a72e8fba9d1e9bc84433d95403f8ab37463de577/mms-grc-nano/README.md)
before use. Ampixa Labs distilled this voice from
[Meta MMS Ancient Greek](https://huggingface.co/facebook/mms-tts-grc).
The card specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Keep attribution and the noncommercial restriction with conversions.
The converter reads verified data files without executing downloaded code.
No weights or reference sources are included.

From the repository root, with Python 3 and NumPy installed, run

```sh
set -eu
mkdir -p voices/grc
base=https://huggingface.co/ampixa/sanoTTS/resolve/a72e8fba9d1e9bc84433d95403f8ab37463de577
for file in front_q8.bin nano_q8_meta.h vocab.json; do
  curl -fL "$base/mms-grc-nano/$file" -o "voices/grc/$file"
done
curl -fL "$base/universal-mms-s128/dsp_decoder.npz" -o voices/grc/dsp_decoder.npz
python3 examples/grc-voice/pack.py voices/grc voices/grc.cfvoice
python3 -m unittest discover -s examples/grc-voice -p test_pack.py
c++ -O2 -std=c++17 -Isrc -Iexamples/grc-voice examples/grc-voice/test_voice.cpp src/mms_grc.cpp -o grc-test
./grc-test voices/grc.cfvoice
```

The pinned conversion expands per-channel int8 rows and floating point decoder
parameters to little-endian float32. Its 2,217,601 bytes have SHA-256
`aae2cdd898f6e4f1599617e9108aeef230bb98e9d626ec0d0863cc92f5b98917`.

## Build and playback

Initialize the regular project submodules before building.

```sh
cmake -S . -B build -DCRISPASR_MMS_GRC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target crispasr-cli
build/bin/crispasr --backend mms-grc -m voices/grc.cfvoice \
  --tts 'Ἐν ἀρχῇ ἦν ὁ λόγος.' --tts-output greek.wav
```

Select `mms-grc` explicitly in the shared session API as well. Use polytonic
Greek, preferably NFC. The vocabulary contains 119 characters and one
reserved entry. A newline or a period, exclamation mark or question mark
immediately followed by whitespace starts a new synthesis segment.
The reader concatenates segments without inserting silence. Longer segments
split at word boundaries to stay within 512 IDs including the two boundaries.
Write numbers as words. A single word over 254 tokens or an unsupported
letter fails the request.

## Independent comparison

The implementation team received the tensor layout, equations and numerical
observations. Reference code stayed outside the port. The standalone probe
isolates the neural stages from both tokenization and playback.

```sh
c++ -O2 -std=c++17 examples/grc-voice/voice.cpp -o grc-probe
ids=$(python3 examples/grc-voice/encode.py voices/grc/vocab.json 'Ἐν ἀρχῇ ἦν ὁ λόγος.')
./grc-probe --model voices/grc.cfvoice --ids "$ids" --output probe.wav --dump probe
```

The probe produces one signed 32-bit frame count per token in `.dur`,
100 mel values per frame in `.mel` and 66 synthesis controls per frame in
`.ctrl`. Both matrices use time-major little-endian float32. The decoder
interpolates harmonic and noise envelopes, adds minimum-phase offsets to
80 harmonics and overlap-adds seeded noise. Seed 7 is fixed.

Four reference phrases gave identical durations and a maximum absolute
mel deviation below 0.000007 against the reference runtime at
`d6268eff9959f65c7a5d4e79927375ec012f2fab`. Waveform correlations after
clipping exceeded 0.99999. The modern Greek Parakeet TDT v3 round trip
failed for both implementations. It returned no transcript for χαῖρε.
Historical pronunciation requires a separate evaluation.

## Repeat the transcription check

Use a local OmniASR model and the built-in four Greek phrases. Run from
the repository root with the backend enabled.

```sh
python3 tools/tts_asr_roundtrip.py --lang grc --backend mms-grc \
  --model voices/grc.cfvoice --asr-backend omniasr --asr-model "$OMNI_GGUF" \
  --threads 2 --json grc-roundtrip.json
```

The word score preserves accents. Case folding treats iota subscript and
adscript alike. The additional letter count ignores combining marks and
spaces and leaves the pass threshold unchanged.

CPU measurements using the C APIs with Greek CTC mapping, two threads, beam size
one and the same recognizer settings for each pair gave these edit counts
over 14 words and 64 letters. The reference column uses the original
runtime above. The port column uses the independent CPU implementation.

| Recognizer | Reference words | Port words | Reference letters | Port letters |
| --- | ---: | ---: | ---: | ---: |
| OmniASR LLM 300M v2 Q8_0 | 16 | 15 | 25 | 26 |
| OmniASR CTC 1B v2 Q4_K | 14 | 13 | 49 | 49 |

Both pairs failed the 10% word error limit. Insertions can drive the
count above 14. CTC returned Latin script for three of the four prompts.
These checks measure the combined synthesis and recognition path. A Greek
reader still needs to assess the audio.

See also the [controlled Whisper comparison](quality.md) with human Modern Greek recordings and upstream nano output.

Prepare a [local listening study](listening.md) to compare the current reader with a pre-clamp gain alternative and seven human controls. No listener approval has been recorded.
