# Arabic vowels and Tiny‑Voca reference check

Ichkil is the first vowel model to try for a CrispASR Tiny‑Voca backend. The current CrispEmbed diacritizer can feed Bayan's existing Arabic phonemizer, and the resulting tokens already run through the pinned speech graph. Keep an option for text with editor-supplied vowels. Contextual ambiguity and spoken endings still need their own checks.

## What the projects provide

- **CrispEmbed** has an existing GGUF diacritizer with a C API and CLI. Ichkil is its preferred Arabic model. Crisp Tashkeel is the smaller experimental BiLSTM trained on selected classical works. The engine can preserve whole partially marked words and report candidate readings for doubtful words. Its reported certainty needs calibration on the intended domain. [CrispEmbed guide](https://github.com/CrispStrobe/CrispEmbed/blob/7ecf0e26f30a5676e80e1c01bc057865cb117a0e/docs/diacritics.md) · [Crisp Tashkeel evaluation](https://github.com/CrispStrobe/CrispEmbed/blob/7ecf0e26f30a5676e80e1c01bc057865cb117a0e/docs/validation/nlp/vowels/README.md)
- **crisp-diacritics** provides a Prose font that suggests glyphs and an export that writes actual Unicode marks. Its optional browser neural comparison uses the CrispEmbed engine. Crisp Arud scans already vowelled verse. The contextual CLI is a separate, opt-in line of work for prose endings and name chains. Its speech study found 1,073/1,133 internal positions and 199/274 final positions recovered by its retained CLI. Agreed marks at prompt endings were scarce, and a text boundary alone cannot establish an audible pause. Fatḥatan can also appear on either of two positions for the same reading. [Crisp Diacritics](https://github.com/CrispStrobe/crisp-diacritics/tree/eca51fee066d65bfac9ac5b975b65e78211ffba4) · [Speech study](https://github.com/CrispStrobe/crisp-diacritics/blob/eca51fee066d65bfac9ac5b975b65e78211ffba4/experiments/arabic-context/speech.md)
- **Bayan** plans a reading using CATT, Rawi and optional Qwen context, then converts the marked text into Tiny‑Voca phonemes and stress. Its speech wrapper applies voice-specific adjustments at synthesis time. The 4.5M-parameter voice model includes waveform generation and offers eight fixed MSA voices. [Bayan model inventory](https://github.com/Amawawdeh/bayan-arabic-tts/blob/d97a3640e05f588f6c92aed44385b9d02e76864a/docs/MODELS.md) · [Speech wrapper](https://github.com/Amawawdeh/bayan-arabic-tts/blob/d97a3640e05f588f6c92aed44385b9d02e76864a/bayan/speech.py) · [Tiny‑Voca Arabic](https://huggingface.co/oddadmix/tiny-voca-arabic-v2.1/tree/4f367b2eaa60e9c6670cbd808b931d793bbcc983)

## Actual practice-set result

Ran the published crisp-diacritics WebAssembly engine under Node 24.22.1 with each Q8_0 file in turn. Bayan's practice export at `d97a3640e05f588f6c92aed44385b9d02e76864a` has fingerprint `389521ccc0ebb698`. Each reader received the 12 Market lines together and each half of a meaning pair independently. All 78 lines preserved base text, punctuation and whitespace. The scorer rejected zero lines for either reader. Both readers also preserved the exact supplied marks in the partial-input control `قَال محمد، عَلَم وعلم.`

| Reader | Exact Market word readings | Internal / ending-only misses | Both sides right | Individual targets right |
|---|---:|---:|---:|---:|
| Ichkil Q8_0 | 90/97 | 5 / 2 | 10/33 | 41/66 |
| Crisp Tashkeel Q8_0 | 58/97 | 31 / 8 | 0/33 | 22/66 |
| Bayan saved CATT-EO | 87/97 | 6 / 4 | — | — |
| Bayan saved specialist vote | 92/97 | 3 / 2 | — | — |
| Bayan saved final readings | 93/97 | 3 / 1 | — | — |

Bayan's saved Market predictions were rescored with the same `score_line` function. Its paired practice predictions were outside the saved Market data. This is a published practice set with a provisional answer key. Treat the results as evidence for which integration to try first. In particular, Ichkil and Bayan both picked Oman where the key intended Amman in the first Market line. The font and the contextual exporter have their own results above. [Bayan scoring protocol](https://github.com/Amawawdeh/bayan-arabic-tts/blob/d97a3640e05f588f6c92aed44385b9d02e76864a/bench/fair/README.md)

## Actual synthesis smoke check

Fed Ichkil's `market:0` prediction through the upstream `PM2.write` path with ONNX Runtime 1.24.4 and `CPUExecutionProvider`. The mono 24 kHz PCM16 result has 107,609 samples including wrapper padding, with peak magnitude 15,651. The check demonstrates that the marked text reaches the acoustic graph and produces a finite, non-silent waveform. The Amman/Oman error remains in the input. Listening, ASR readback, native C++ comparison and physical-M1 measurement remain open.

| Artifact | SHA-256 |
|---|---|
| Browser `vowel.mjs` | `ef507e50b64a03595b6110d0be93ea372c481eaebb2f34c6b4cdfc7868995c44` |
| Browser `vowel.wasm` | `2bc843a8eb77de06c922513f000e5b95121ddeabca76dea80dcecff07400665b` |
| [Ichkil Q8_0](https://huggingface.co/cstr/ichkil-GGUF/tree/e34a516ccb4105939ac611bb1b665117f8563358) | `58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd` |
| [Crisp Tashkeel Q8_0](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77) | `9f4d5564611149d8f062fb1580c5e6bda22ef7e105ae34f1e5c9408c1c4b73ae` |
| Tiny‑Voca `onnx/model.onnx` | `5e4d26c9188345142080dd84f1382678e8ec066798bdf36607a42ad23ab2d1ca` |
| Exported practice TSV | `3c2458141ea3150a7d74213a819a6d8189b9fe2e0762f3039dbab1f2ac344b7b` |
| Ichkil output TSV | `feee71ccfd44445c16653b0442b97ff3d0157b69c39c34db3a520b4d1a7160b5` |
| Crisp Tashkeel output TSV | `254d7bbe43cfc3c92fa67a76ece5591bdaafe57d3595254be6e3a8cb830acf01` |
| PM2 smoke WAV | `e9a7e6468ca4970cbfcfd77ae99b668a4acfff590811b0740da56b7a50176586` |

The first Node launch tried browser-only streaming and stopped before inference. Instantiating the same pinned WASM bytes through the module callback resolved it. The first audio setup also hit an unsupported symlink on the scratch mount, then a Python invocation with the installed ONNX Runtime hidden by `PYTHONNOUSERSITE`. A verified copy and the existing Python user installation resolved those setup failures. The completed vowel and audio processes peaked at 119,928 and 116,816 KiB RSS, respectively. These are resource observations for the two bounded checks.

## First native comparison fixture

Captured the exact inputs used by the PM2 wrapper for `market:0`, including
66 phoneme IDs and 66 stress values, plus the 66 duration values and 107,520
raw float audio samples before trimming or level scaling. Two calls with the
same inputs produced identical durations and different waveforms. The opset
17 graph contains one `RandomNormalLike` operator. This establishes that
repeated stock ONNX audio is unsuitable for a bitwise waveform gate. The
captured NPZ has SHA-256
`c2c03c4fd754275cfba492e845640b7b185ec51329f94d97757b0461512058e1`.
The next diagnostic should supply identical excitation to the reference and
native synthesizer. A separate fixed-excitation ONNX check was held before
execution when the shared memory cgroup exceeded the admitted usage.

## Port boundary

Start the native voice path with marked text and compare identical phoneme IDs, stress, duration rounding, frame expansion, pitch and source-filter output against the reference. For automatic marks, use the existing CrispEmbed C API or an explicitly configured local adapter first. The checked CrispASR and CrispEmbed heads carry different ggml pins. Treat a combined in-process build as a separate linkage and ABI task. Keep the Arabic front end shared by CLI, Session and server. Retain the Prose font/export for editing and comparison. Any context reranker should earn its place on separate, human-reviewed MSA and listening data, with connected forms, pausal forms and names scored separately.
