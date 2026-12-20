# Permissive Generative Audio — Pre-Port Size, Quality & Licence Review

> **Policy Reference**: `PLAN.md` § *Permissive generative audio policy and future CrispASR model ports (2026-12-20)*.
> **Hard Gate**: Commercial-safe weights only (`MIT`, `Apache-2.0`, `BSD`, `CC-BY-4.0` with complete notices). **No** `CC-BY-NC`, **no** `OpenRAIL-M`, **no** research-only or unknown weights, **no** vendored `audio.cpp`, and **no** bundled generative-audio weights.

## 1. Rejected / Deferred Candidates (Out of Registry)

| Candidate | Code Licence | Weight Licence | Disposition |
|---|---|---|---|
| **AudioCraft / MusicGen** | MIT | `CC-BY-NC-4.0` | **REFUSED** — non-commercial weights |
| **YuE / YuE2** | Apache-2.0 | `CC-BY-NC-4.0` | **REFUSED** — non-commercial weights |
| **Riffusion-hobby** | MIT / custom | `CreativeML-OpenRAIL-M` / research intent | **REFUSED** — OpenRAIL-M / research-only |
| **`audio.cpp`** (third-party runtime) | MIT | Mixed / several NC or unclear | **REFUSED** — never vendor; CrispASR owns its own C++/ggml graphs |
| **`ace-step-ui`** | Unreliable badge / no verified licence file | N/A | **IGNORED** — consult only upstream ACE-Step terms |

## 2. Commercially Clean Candidates for Step 2 (Desktop-Only Optional Download)

| Candidate | Code Licence | Weight Licence | Footprint (est.) | Graph Portability to CrispASR `ggml` | Risk / Gate Notes |
|---|---|---|---|---|---|
| **ACE-Step 1.5 Turbo** | **MIT** | **MIT** (verify exact pinned commit & model card) | Desktop-class (multi-GB F16; ~1.5–2.5 GB Q8_0/Q4_K) | High — DiT / flow-matching transformer + audio VAE + text encoder; all standard ops already exist in CrispASR's `ggml` fork (`flash_attn`, `conv_1d`, `conv_transpose_1d`, RoPE, RMSNorm). | Cleanest commercial licence (MIT end-to-end). Requires desktop-only optional download, explicit user acceptance, declared output length, deterministic seed, cancellation, and provenance marking. |
| **Magenta RealTime 2** (small variant) | **Apache-2.0** | **CC-BY-4.0** (verify official model-card terms & attribution text) | Desktop-class (~800 MB–1.6 GB quantized) | Medium-high — streaming AR codec transformer + audio codec decoder (SpectroStream / SoundStream-like). | Commercial use permitted with attribution; must carry mandatory `CC-BY-4.0` attribution notice (`core_license::LicenseClass::AttributionCommercial`) and confirm official model-card terms before any registry entry. |

## 3. Recommended First Port Sequence (Steps 2–4)

1. **First candidate to prototype**: **ACE-Step 1.5 Turbo** (MIT code + MIT weights — zero attribution-term ambiguity, clean DiT + VAE ggml graph). Evaluate a small **Magenta RealTime 2** variant as a separate second candidate once its official CC-BY-4.0 model-card terms are pinned.
2. **Pre-registration qualification gate (Step 4)**:
   - Pin exact upstream commit/revision, licence text, and attribution notice.
   - Stage-by-stage F16 numerical parity against the upstream reference on CPU/Metal (no synthetic-only claims).
   - Separate quantization qualification (Q8_0 / Q4_K) with real CPU/Metal peak RSS, RTF, deterministic seed, cancellation, declared duration bounds, and audio provenance marking.
   - Enforce independent generative-audio licence acceptance via `src/core/crispasr_license_policy.h` (`ModelDomain::GenerativeAudio`) before any download or execution.
