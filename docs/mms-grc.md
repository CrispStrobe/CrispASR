# Ancient Greek speech with the Piper API

The two external MMS voices use grapheme IDs directly. Pass Greek text to
`piper_tts_synthesize`. The converters include precomposed and decomposed
Greek mappings. The two formats have different token boundaries, sample
rates and decoders. Use short phrases and split longer text before calling
the nano voice, which accepts up to 254 known graphemes per call.

Both models derive from Meta MMS. Keep these CC BY-NC 4.0 weights separate
from the software distribution. No weights or reference audio are included.

## Reproduce the CPU comparisons

Use the following external files on a CPU worker with NumPy, gguf, onnx and
onnxruntime installed. The upstream Python runtime is needed only for the
nano reference. Place each set in its own directory.

* `vits/` contains `config.json` and `model.onnx` from
  [OpenVoiceOS](https://huggingface.co/OpenVoiceOS-Model-Exports/vits-grc-mms-graphemes/tree/bccb6c5176f054328a115428b9bb5ddf9d573690).
* `nano/` contains `vocab.json`, `front_q8.bin` and `nano_q8_meta.h` from
  [mms-grc-nano](https://huggingface.co/ampixa/sanoTTS/tree/a72e8fba9d1e9bc84433d95403f8ab37463de577/mms-grc-nano)
  and `dsp_decoder.npz` from `universal-mms-s128` at the same revision.
* Set `PYTHONPATH` to the `pypkg` directory of
  [sanoTTS](https://github.com/ampixa/sanoTTS/tree/d6268eff9959f65c7a5d4e79927375ec012f2fab).

```sh
python tools/dump_mms_grc.py vits vits vits-ref.gguf
python tools/dump_mms_grc.py nano nano nano-ref.gguf
python models/convert-piper-to-gguf.py --onnx vits/model.onnx --json vits/config.json --output vits.gguf
python models/convert-sano-mms-to-gguf.py nano nano/dsp_decoder.npz nano.gguf
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCRISPASR_BUILD_TESTS=OFF
cmake --build build --target crispasr-diff-piper crispasr-quantize -j2
text='Ἐν ἀρχῇ ἦν ὁ λόγος'
for v in vits nano; do
  build/bin/crispasr-diff-piper "$v.gguf" "$v-ref.gguf" "$v-dumps" "$text"
done
build/bin/crispasr-quantize nano.gguf nano-mixed.gguf q8_0 --threads 2
build/bin/crispasr-diff-piper nano-mixed.gguf nano-ref.gguf mixed-dumps "$text"
```

The driver links `crispasr-diff-lib` and uses the public Piper synthesis API.
Pass a fresh dump directory each time. The driver requires exact duration
counts and cosine ≥ 0.999 for every reference stage. VITS uses zero noise
for both stochastic inputs. Nano uses seed 7 for the shared DSP decoder.

## Precision measurements

Colab CPU, first phrase above, one run per variant.

| Voice | Rate | Samples | PCM cosine |
|---|---:|---:|---:|
| VITS F16 | 16000 | 30720 | 0.9999942 |
| VITS with Q8 embedding | 16000 | 30720 | 0.9928889 |
| Nano F32 after expanding the shipped Q8 front | 24000 | 53760 | 0.9999998 |
| Nano with ten F16 pointwise matrices | 24000 | 53760 | 0.9999998 |
| Nano with all eleven eligible Q8 matrices | 24000 | 53760 | 0.0804464 |

A second prompt, “χαῖρε ὦ φίλε”, also produced exact durations. PCM
cosine was 0.9999678 for VITS and 0.9999999 for nano at source precision.

A sweep quantizing one nano tensor at a time failed the PCM threshold
for all eleven candidates. The best was `b2_p2_w` at 0.9984775. The
quantizer retains the VITS embedding, stores nano pointwise decoder
projections at F16 and preserves source precision elsewhere. Explicit
`--tensor-type` overrides can reproduce the sensitivity checks.

These measurements cover numerical agreement. No previous Greek Piper
build or Ancient Greek recognizer was available for an ASR round trip.
Pronunciation quality and browser performance remain unverified.
