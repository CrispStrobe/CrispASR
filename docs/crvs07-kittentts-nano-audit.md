# CRVS07 Candidate Audit — KittenTTS Nano 0.8 (`KittenML/kitten-tts-nano-0.8-fp32`)

## 1. Pinned Source & Licence Audit

| Field | Value |
|---|---|
| Repository | `KittenML/kitten-tts-nano-0.8-fp32` |
| Pinned revision | `e73cfb095bd949c786ccdcf3b8ab04eb36c47442` |
| Licence | **Apache-2.0** (commercial-safe, permissive) |
| Model artifact | `kitten_tts_nano_v0_8.onnx` (55 MB FP32 ONNX) |
| Voice pack artifact | `voices.npz` (3.2 MB, 8 fixed English voices) |
| Voice aliases (`config.json`) | `Bella` (`expr-voice-2-f`), `Jasper` (`expr-voice-2-m`), `Luna` (`expr-voice-3-f`), `Bruno` (`expr-voice-3-m`), `Rosie` (`expr-voice-4-f`), `Hugo` (`expr-voice-4-m`), `Kiki` (`expr-voice-5-f`), `Leo` (`expr-voice-5-m`) |
| EU AI Act / Provenance | Fixed preset voices only (no voice cloning); standard CrispASR watermarking and C2PA provenance apply. No emotion-recognition or affect-classification heads. |

## 2. Architecture Compatibility with CrispASR `kokoro` Runtime

Inspection of the 698 ONNX initializers in `kitten_tts_nano_v0_8.onnx` confirms that KittenTTS Nano 0.8 is a **compact Kokoro / StyleTTS2 `KModel`**:

- **`kmodel.bert.*`** (16 named tensors + transposed `onnx::MatMul_*` projections): ALBERT-base phoneme encoder (`vocab_size=178`, `embedding_size=128`, `hidden_size=768`, `intermediate_size=2048`).
- **`kmodel.bert_encoder.*`**: Linear `768 -> 128` (`hidden_dim = 128`, vs `512` in Kokoro-82M).
- **`kmodel.predictor.*`** (67 named tensors + 4 bidirectional `onnx::LSTM_*` blocks): 2-layer DurationEncoder (`n_layer = 2`), `duration_proj (128 -> 50)`, `F0` and `N` `AdainResBlk1d` stacks (`128 -> 64`).
- **`kmodel.decoder.*`** (340 tensors): iSTFTNet decoder (`encode`, `decode.0..3`, `generator` with `m_source`, `ups`, `resblocks`, `noise_convs`, `noise_res`, `conv_post`).
- **`kmodel.text_encoder.*`** (9 tensors + 1 bidirectional LSTM): Phoneme `Embedding(178, 128)` + 3x Conv1d + BiLSTM.
- **`voices.npz`**: 8 arrays of shape `(400, 256)` FP32 — identical `style_dim = 256` (`[predictor_style(0:128), decoder_style(128:256)]`) to `hexgrad/Kokoro-82M` voice packs (`[max_phonemes, 1, 256]`).

Because `src/kokoro.cpp` already reads `kokoro.hidden_dim`, `kokoro.style_dim`, `kokoro.n_layer`, `kokoro.plbert.*`, and `kokoro.istft.*` dynamically from GGUF KV metadata, **no separate C++ TTS backend is needed** for KittenTTS Nano.

## 3. Delivered & Remaining Steps

- [x] Pinned licence, revision, ONNX tensor inventory, and Kokoro-runtime compatibility audit.
- [x] Zero-PyTorch voice-pack converter (`models/convert-kittentts-voices-to-gguf.py` + `tests/test_kittentts_converter.py`) producing native `kokoro-voice` GGUF files from `voices.npz`.
- [ ] ONNX-graph `onnx::MatMul_*` / `onnx::LSTM_*` weight-to-module mapping and F16 GGUF parity verification against `onnxruntime` on `samples/` before registry publication.
