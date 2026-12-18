---
license: cc-by-4.0
base_model: TheStageAI/thewhisper-large-v3-turbo
base_model_relation: quantized
language: [multilingual]
pipeline_tag: automatic-speech-recognition
tags: [ggml, whisper, asr, multilingual, crispasr]
---
# TheWhisper Large v3 Turbo GGML

GGML conversions of [TheStageAI/thewhisper-large-v3-turbo](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo) (CC-BY-4.0, revision `27cace36991425c1836e6c5bc7ed1010a313c74e`) for
[CrispASR](https://github.com/CrispStrobe/CrispASR). TheWhisper Large v3 Turbo is a Whisper large-v3-turbo
checkpoint (32 encoder layers, 4 decoder layers, 128 mel bins) by **TheStageAI**; all credit for the model
goes to them. Licence: CC-BY-4.0, as the original. These files are unmodified conversions of the standard
root checkpoint (not the proprietary Elastic SDK engines): weights are cast or quantized, nothing is retrained.

| file | size | sha256 |
|---|---|---|
| `thewhisper-large-v3-turbo-f16.bin` | 1.62 GB | `8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3` |
| `thewhisper-large-v3-turbo-q8_0.bin` | 0.87 GB | `7607eb47d5fe50ff9a5994cbbb3e585649ff77536471df29314a46cbac6aef2e` |
| `thewhisper-large-v3-turbo-q4_k.bin` | 0.47 GB | `b1cf45622e2ed7486d02af3480206925125b114360e0160b9639e949d198c3b9` |

Converted with `models/convert-h5-to-ggml.py`; Q8_0 / Q4_K with `crispasr-legacy-quantize`.

## Usage

```bash
crispasr --backend whisper -m thewhisper-large-v3-turbo-q4_k.bin -f audio.wav
crispasr --backend thewhisper -m auto -f audio.wav              # downloads the Q4_K
```

## Validation

Checked against `transformers` `WhisperForConditionalGeneration` (fp32) on `samples/jfk.wav` (11 s) and
`samples/multispeaker.wav` (31 s), with CrispASR `tools/ci-heavy/thewhisper_publish.py`
(GitHub Actions run [50306463311](https://github.com/CrispStrobe/CrispASR/actions/runs/50306463311); the files here are
byte-identical to that run's output):

- first-step logits cosine similarity on JFK: F16 0.999995, Q8_0 0.999988, Q4_K 0.999466;
- JFK WER (`-l en`): F16 0.000, Q8_0 0.000, Q4_K 0.000;
- C ABI `Session` (`crispasr_session_open` + `crispasr_session_transcribe`) verified on Q4_K (WER 0.000).
