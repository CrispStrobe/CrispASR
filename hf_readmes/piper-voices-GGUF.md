---
license: other
license_name: "Mixed per-voice dataset terms; see model card"
license_link: README.md
language:
- de
- en
base_model:
- rhasspy/piper-voices
pipeline_tag: text-to-speech
tags:
- tts
- text-to-speech
- piper
- vits
- gguf
- crispasr
library_name: ggml
---

# Piper voices — GGUF bundle

Format conversions of [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) for [CrispASR](https://github.com/CrispStrobe/CrispASR). The upstream collection declares MIT; each individual MODEL_CARD documents its own dataset and pretraining lineage. A dataset licence is not automatically a grant over trained weights or synthesized output. No blanket CC BY, CC0, MIT or commercial-clearance claim is made for this mixed bundle.

## Per-file review (2026-12-31)

The reviewed GGUF payload revision is [e1c43ca8](https://huggingface.co/cstr/piper-voices-GGUF/tree/e1c43ca8996facbc317bc8f058f27c09e6d4a5fa). Four reconversions on 2026-12-28 have an [exact pinned conversion receipt](https://github.com/CrispStrobe/CrispASR/blob/db8330c70808ae45604ec3e0139fdade5289c7a4/tools/ci-heavy/publish_g2p_and_piper.py) from upstream 21413ff6fd1e18dd66ab111ba5f0b111d8a7f55c. The other files date from May 2026; the exact ONNX revision was not logged. The contemporaneous upstream snapshot b710b0ba0740da88dc36e1ab8fa6b310d43a3a48 is evidence of likely lineage, not proof of byte-identical input.

| File (piper-…-f16.gguf) | Language | Dataset / training lineage | Managed catalogue |
|---|---|---|---|
| de_DE-thorsten-medium | de | [CC0; May checkpoint fine-tuned from Lessac medium](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/de/de_DE/thorsten/medium/MODEL_CARD) | Hold: old weight bytes; newer rdh-derived upstream checkpoint does not change this GGUF |
| de_DE-thorsten-high | de | [CC0; Lessac high base](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/de/de_DE/thorsten/high/MODEL_CARD) | Hold |
| de_DE-thorsten_emotional-medium | de | [CC0; retrained from Thorsten medium / rdh CC0 base](https://huggingface.co/rhasspy/piper-voices/blob/21413ff6fd1e18dd66ab111ba5f0b111d8a7f55c/de/de_DE/thorsten_emotional/medium/MODEL_CARD) | Retain only exact December payload |
| de_DE-kerstin-low | de | [CC0; Ryan low (CC BY-NC-SA 4.0) base](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/de/de_DE/kerstin/low/MODEL_CARD) | Hold |
| de_DE-mls-medium | de | [CC BY 4.0; trained from scratch](https://huggingface.co/rhasspy/piper-voices/blob/21413ff6fd1e18dd66ab111ba5f0b111d8a7f55c/de/de_DE/mls/medium/MODEL_CARD) | Retain exact December payload; attribution |
| en_GB-cori-medium | en | [CC BY 4.0 Hi-Fi TTS; same-recording Hi-Fi base](https://huggingface.co/rhasspy/piper-voices/blob/21413ff6fd1e18dd66ab111ba5f0b111d8a7f55c/en/en_GB/cori/medium/MODEL_CARD) | Retain exact December payload; attribution |
| en_US-libritts_r-medium | en | [CC BY 4.0; Lessac medium base](https://huggingface.co/rhasspy/piper-voices/blob/21413ff6fd1e18dd66ab111ba5f0b111d8a7f55c/en/en_US/libritts_r/medium/MODEL_CARD) | Hold |
| de_DE-eva_k-x_low | de | [M-AILABS; scratch](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/de/de_DE/eva_k/x_low/MODEL_CARD) | Hold pending exact source and notice |
| de_DE-karlsson-low | de | [M-AILABS; Ryan low base](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/de/de_DE/karlsson/low/MODEL_CARD) | Hold |
| de_DE-ramona-low | de | [M-AILABS; scratch](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/de/de_DE/ramona/low/MODEL_CARD) | Hold pending exact source and notice |

Lessac dataset: [Blizzard 2013 research agreement](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html); Ryan low: [voice card](https://huggingface.co/rhasspy/piper-voices/blob/b710b0ba0740da88dc36e1ab8fa6b310d43a3a48/en/en_US/ryan/low/MODEL_CARD). M-AILABS: [historical dataset notice](https://github.com/i-celeste-aurora/m-ailabs-dataset#license) describes BSD-style conditions including retention of copyright notice and no endorsement; original German source and exact conversion provenance still need confirmation. Do not infer model-weight rights from a dataset label alone.

The three retained downloads have a permissive upstream collection tag and documented permissive dataset ancestry. That is a catalogue review, not independent legal clearance. Cite Thorsten Müller / [Thorsten-Voice](https://github.com/thorstenMueller/Thorsten-Voice) and [rdh](https://github.com/r-dh/dutch-vl-tts) for emotional; for MLS cite [Pratap et al., Multilingual LibriSpeech, SLR94](https://www.openslr.org/94/) under CC BY 4.0; for Cori cite Cori Samuel and [Bakhturina et al., Hi-Fi TTS, SLR109](https://www.openslr.org/109/) under CC BY 4.0. Preserve upstream notices and the conversion provenance when redistributing. No new weight grant is created by this card.

The legacy files remain available for provenance/compatibility pending clarification; they are not recommended managed downloads. Explicit local GGUF usage is unaffected. Do not substitute cached May audio weights for the distinct December payloads.

## Speaker provenance

Voice cards identify single-speaker voices, 236 MLS speakers, 904 LibriTTS-R speakers and eight Thorsten emotion indices. Synthetic speech disclosure remains applicable independently of the dataset/weight rights review. Conversion does not establish donor consent.
