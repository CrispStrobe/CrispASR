---
license: apache-2.0
language:
  - ar
  - en
base_model: oddadmix/tiny-voca-arabic-code-switching
pipeline_tag: text-to-speech
tags:
  - tts
  - text-to-speech
  - code-switching
  - arabic
  - multi-speaker
  - tiny-voca
  - gguf
  - crispasr
library_name: ggml
---

# Tiny-Voca Arabic + English code-switching — GGUF (CrispASR)

GGUF / ggml conversion of [`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching)
(revision `3b44d63ef4e4c81ba412dbeb81afed1ea909e807`, **Apache-2.0**, 4.54M parameters,
24 kHz, two voices `arcs_male` / `arcs_female`) for the `tiny-voca` backend in
**[CrispStrobe/CrispASR](https://github.com/CrispStrobe/CrispASR)**.

Modern Standard Arabic with English words mixed in, as people write about work,
technology and daily life (`اجتماع الـ team على Zoom`). Trained from scratch by
oddadmix on [oddadmix/tiny-voca-arabic-code-switching-dataset](https://huggingface.co/datasets/oddadmix/tiny-voca-arabic-code-switching-dataset)
(~133 h of synthetic speech), on the architecture and training code of
[`n4ze3m/tiny-voca`](https://huggingface.co/n4ze3m/tiny-voca) by Muhammed Nazeem
(Apache-2.0). Upstream `LICENSE` is included unchanged (`LICENSE`); the upstream
model card is kept as `UPSTREAM.md`. The voices are synthetic (the GGUF carries
`crispasr.voice.speaker_identity = synthetic`).

## Architecture

Tiny-Voca v2 — **not VITS**. All geometry is baked into the GGUF (184 tensors):

- Feed-forward transformer: 4 encoder / 2 prosody / 5 acoustic blocks (rotary
  attention, depthwise conv, FFN; 192 channels, 4 heads, FF 640), hop 256
  samples = 10.67 ms per frame, 86-symbol Arabic + English IPA inventory.
- Pitch-driven source-filter head: a band-limited harmonic pulse train plus
  gaussian noise, each shaped in the STFT domain by time-varying
  complex-cepstrum filters (synth FFT 512/128, noise FFT 256/64, cepstra
  80+16/32, `voicing_gate=true`, `pulsed_noise=false`).
- Text front end data: 86 symbols, 2 voices, a 124,926-word English lexicon
  (dizione, CMUdict-derived; CMUdict licence in the upstream
  `phonemizer/LICENSE.cmudict`) and a 19,829-word Arabic vowel glossary
  (CATT-derived; CATT is Apache-2.0).

## Files

| File | Bytes | SHA-256 | Recipe |
|---|---:|---|---|
| `tiny-voca-f16.gguf` | 13,222,624 | `1925f109f5be806c73bbdcc62768c97c9c9a2a2e2bcb22d068531fa2725b416e` | 67 2-D weight tensors F16, 117 F32 (biases, norms, convs, small/position tables). **Default** for `-m auto --backend tiny-voca` (`-m tiny-voca`, `-m tiny-voca-f16`). |
| `tiny-voca-q4_0.gguf` | 13,589,088 | `74e38dc7eae86ba4cd79e4bb10ce88796ff6581c3287360df33289639dbbcd7b` | **Guard recipe**: 44 block matmuls F16 + 8 small matrices (tokens, stress, voices, frame_voices, duration.out, prosody_head, vocoder.harmonic, vocoder.noise) F32, the rest F32. What `crispasr-quantize … q4_0` emits for arch `tiny-voca`; no tensor is actually Q4_0 despite the name / `general.file_type`. Closest to F32 audio (`-m tiny-voca-q4_0`). |
| `tiny-voca-f32.gguf` | 22,239,776 | `8cec8315fa61dc481e4b3eeb3ec987899308026d39af1043f54bb9c2022bf089` | Converter F32 reference, bit-exact to the upstream tensors (`-m tiny-voca-f32`). |

`manifest.json` repeats the hashes, byte counts, source revision and commands.

## Quick start

```bash
git clone https://github.com/CrispStrobe/CrispASR
cd CrispASR
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target crispasr-cli

# auto-download the default F16 into ~/.cache/crispasr and synthesize
./build/bin/crispasr --backend tiny-voca -m auto \
    --tts "اجتماع الـ team سيكون غدا على Zoom، فلا تنس مراجعة الـ slides." \
    --voice arcs_female --tts-output out.wav

# or select a published file / alias explicitly
./build/bin/crispasr --backend tiny-voca -m tiny-voca-q4_0 \
    --tts "أرسلت لك الـ link على الـ email." --tts-output probe.wav
```

`--voice arcs_male` (default, index 0) or `arcs_female` (index 1);
`--tts-speed` rescales durations; `--tts-pitch-shift` adds to log F0;
`--seed` selects the noise stream (same seed = bit-identical audio).
Output is mono 24 kHz float32. Registry aliases: `tiny-voca` (F16 default),
`tiny-voca-f16`, `tiny-voca-q4_0`, `tiny-voca-f32`; an explicit `-m <file.gguf>`
keeps working, and `--model-quant f16|q4_0|f32` selects among them.

## Conversion

Built from the upstream `model.safetensors` (revision
`3b44d63ef4e4c81ba412dbeb81afed1ea909e807`) with CrispASR `models/convert-tiny-voca-to-gguf.py`
and `examples/crispasr-quantize` on merged main `d5bdac3cd12334fa1be9bd816f847559bdc65b43`
(2026-12-31, CPU Release build):

```sh
python3 models/convert-tiny-voca-to-gguf.py \
    --input model.safetensors --dizione-data phonemizer \
    --ar-glossary tools/tiny_voca_ar_glossary.tsv \
    --speaker-identity synthetic \
    --speaker-identity-evidence "model card: All voices are synthetic" \
    --output tiny-voca-f32.gguf
build/bin/crispasr-quantize tiny-voca-f32.gguf tiny-voca-f16.gguf q8_0 --tensor-type '.*\.weight=f16'
build/bin/crispasr-quantize tiny-voca-f32.gguf tiny-voca-q4_0.gguf q4_0
```

The converter read-back verifies all 184 tensors bit-for-bit against the source
F32 weights. All three published files reproduce byte-for-byte from the upstream
`model.safetensors` with the commands above (verified 2026-12-31).

## Evidence

Measured on CPU (Apple M1), pinned probe `أرسلت لك الـ link على الـ email.`
(`arcs_male` unless noted; reference token ids and stress, noise pinned to seed 0;
177 frames / 45,312 samples), Moonshine-tiny English ASR on the six built-in
sentences, Jais-ASR on Arabic/code-switched clips. Full numbers:
[`docs/validation/tiny-voca-20261231.md`](https://github.com/CrispStrobe/CrispASR/blob/main/docs/validation/tiny-voca-20261231.md)
and [`tiny-voca-quant-20261231.json`](https://github.com/CrispStrobe/CrispASR/blob/main/docs/validation/tiny-voca-quant-20261231.json).

- **F32 vs PyTorch**: encoder hidden max abs 1.43e-06, prosody 4.77e-06,
  acoustic 9.06e-06, voicing 4.77e-07 (all cos 1.00000000); waveform max abs
  4.77e-05, cos 0.99999999; token durations and frame count exact.
- **F16 (`tiny-voca-f16.gguf`)**: exact durations both voices (177 / 212
  frames), hidden/prosody/acoustic cos 1.000000, waveform cos 0.9916 male
  (max abs 0.0443), English ASR 0/110 word errors, Jais-ASR probe transcript
  equal to F32.
- **Guard recipe (`tiny-voca-q4_0.gguf`)**: exact durations both voices,
  hidden/prosody/acoustic/voicing cos >= 0.99999998, waveform cos 0.9993 male /
  0.9998 female (max abs 0.0168 / 0.0118), English ASR 0/110, Jais-ASR
  transcripts equal to F32 on every tested clip; text-pipeline sample counts
  exact (115,200 male / 126,976 female on the mixed sentence).
- **Not published**: Q8_0 / Q6_K (9.40 MB; English 0/110 and stage cos >=
  0.99997, but small F0 differences decorrelate the raw waveform phase: male
  cos 0.707 zero-lag / 0.839 best-lag, female 0.573 and one frame less) and
  unguarded Q4_0 / Q4_K (7.22 MB; acoustic cos 0.70, 5 drifted durations,
  +0.42 s on the male mixed sentence, English 1/110, one female Jais token
  changed). Q5_K → Q5_0 (7.77 MB) is lossy as well.
- Quantized tensors are dequantised to host F32 once at load: the quantized
  files are a **disk-size win only** — compute stays on the F32 loop path.

## Limitations

- **Arabic vowelization is a glossary approximation.** The upstream pipeline
  runs the neural CATT diacritizer on every Arabic run; the C++ runtime has no
  neural diacritizer and looks words up in the baked 19,829-word glossary
  (bare word → isolated CATT output), splits common prefixes and falls back to
  a default rule. A word missing from the glossary, or one whose
  context-dependent case/mood ending differs from the isolated-word CATT
  output, is vowelized differently from the reference front end. Text that
  already carries diacritics runs the exact reference MSA rules.
- **English front-end gaps.** Dizione's sentence-level de-stressing of function
  words (`is`, `at`), homograph rules, morphology of inflected out-of-vocabulary
  words, its text normalizer (dates, money, units, chat forms, abbreviations)
  and multi-word phrase tables are not ported. Lexicon words, digits and
  letter-spelled fallbacks match the reference tokens; unknown words are
  spelled as letter names (no neural G2P).
- **Voices** are synthetic, and English is spoken with an Arabic accent, as in
  the training voices.
- **Runtime** is hand-written CPU float loops: no ggml graph, Metal or CUDA
  path.
- **Evidence scope**: one pinned probe (both voices), the six built-in English
  sentences and two Arabic/code-switched clips; no large Arabic/English WER
  sweep, no imatrix, no IQ quants, no GPU measurement.

## Licence

Upstream weights and code: Apache-2.0 (oddadmix/tiny-voca-arabic-code-switching;
`LICENSE` and `UPSTREAM.md` included). CrispASR converter and runtime: MIT.
Embedded English lexicon derived from CMUdict (BSD-style licence; see the
upstream `phonemizer/LICENSE.cmudict`); Arabic glossary derived with CATT
(Apache-2.0).
