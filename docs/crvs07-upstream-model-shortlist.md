# CRVS07 — Gap-Only Upstream Model Shortlist (Desk Audit)

> **Scope & Guardrails**: Desk audit only. No automatic downloads, no model registration, no new runtime dependencies, and no comparator wrappers or conversion recipes. All entries below are checked against the actual native CrispASR registry (`docs/feature-matrix.md` / `src/crispasr_model_registry.cpp`) as of 2026-12-20.

## 1. Existing Native Coverage (Already Shipped — Not Gaps)

The following families referenced in comparator catalogs are **already native in CrispASR** and must not be duplicated:

| Family | Native CrispASR Backend(s) | Status |
|---|---|---|
| Kokoro-82M | `kokoro` | Shipped (fixed voices, speed control) |
| Phonon-31M-EN | `pocket-tts` (`phonon-31m-en`) | Shipped (Apache-2.0, 82.5 MB F16 GGUF) |
| Supertonic | `supertonic`, `supertonic-tts` | Shipped |
| OmniVoice | `omnivoice`, `omnivoice-singing` | Shipped |
| CosyVoice3 | `cosyvoice3-tts`, `cosyvoice3-tts-rl` | Shipped |
| MOSS-TTS v1.5 | `moss-tts`, `moss-tts-local`, `moss-transcribe`, `moss-diarize` | Shipped |
| dots-tts | `dots-tts` | Shipped |
| Confucius4 | `confucius4-tts` | Shipped |
| VoxCPM2 | `voxcpm2-tts`, `voxcpm2-vae` | Shipped |
| IndexTTS | `indextts` | Shipped (future IndexTTS updates stay on the existing TTS roadmap with the **EU AI Act no-emotion-inference guardrail** — never expose affect/emotion classification) |

## 2. Candidate Gap Triage

| Candidate | Category | Upstream License / Rights Audit | Footprint (est.) | Platform & Use-Case | Parity Fixture Feasibility | Verdict |
|---|---|---|---|---|---|---|
| **KittenTTS** (nano fixed-voice) | Tiny fixed-voice English TTS | **Apache-2.0** (upstream `KittenML/KittenTTS`); fixed preset speaker embeddings only (no zero-shot voice cloning). Confirm exact checkpoint + G2P/espeak-free phonemizer rights before any conversion. | ~15M params (~30 MB F16 / ~15 MB Q8) | CPU / edge / WASM ultra-low-footprint English TTS where even `kokoro` (82M) or `phonon-31m-en` (31M) is tight. | High — small single-pass StyleTTS2/ISTFTNet-style graph; easy pinned F16 oracle on CPU. | **PROPOSED (single scoped candidate)** — gate on pinned upstream license/commit verification + F16 oracle before any GGUF port. |
| **Ming-TTS** | Multimodal / omni TTS | Upstream multimodal stack (`inclusionAI/Ming-*`); large multimodal backbone + custom tokenizer/codec licensing and multi-stage weights require separate audit. | Multi-B params (several GB) | Heavy GPU; high overlap with existing `qwen3-tts`, `voxcpm2-tts`, `cosyvoice3-tts`, `moss-tts`. | Low — heavy reference environment, high maintenance cost for marginal gap coverage. | **REJECT** for this cycle (high overlap, heavy footprint). |
| **GPT-SoVITS** | Voice-cloning TTS | **MIT** code, but upstream pipeline relies on heterogeneous third-party pretrained checkpoints (HuBERT, RoBERTa, BigVGAN/VITS) with mixed/unverified training-data provenance and multi-model orchestration. | Multi-component (~1–2 GB total) | Niche anime/CJK voice cloning; already covered by cleaner single-stack native backends (`cosyvoice3-tts`, `moss-tts`, `voxcpm2-tts`). | Medium-low — fragmented upstream weights and inconsistent checkpoint provenance. | **REJECT** for production registry (mixed checkpoint provenance + existing native coverage). |
| **MOSS-SoundEffect** | Non-speech audio / SFX generation | Separate non-speech lane (OpenMOSS family); verify exact checkpoint license & non-speech codec weights independently before any port. | ~1–2B params | Non-speech sound-effect synthesis (distinct from ASR/TTS). | Medium — requires separate SFX evaluation harness (not ASR round-trip). | **DEFER** to a separate non-speech audio epic; out of scope for voice/TTS core. |

## 3. Single Scoped Port Proposal (Gated)

- **Only proposed candidate**: **KittenTTS (nano, fixed-voice English, Apache-2.0)** — fills the sub-20M ultra-tiny CPU/edge fixed-voice gap without voice-cloning or emotion-inference risk.
- **Required gates before any code or weight registration**:
  1. Pin exact upstream repo commit, model card, and Apache-2.0 license text (including bundled preset voice embeddings and phonemizer).
  2. Build an isolated pinned **F16** numerical oracle comparison (no quantization until F16 parity passes).
  3. Separate approval for quantization + real CPU/Metal/WASM runtime qualification before adding to `src/crispasr_model_registry.cpp`.
