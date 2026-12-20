# Engine and Model-Bundle Suitability Contract (`crispasr.suitability.v1`)

> Implements **CRVS01** from `PLAN.md`. Single versioned discovery & readiness contract shared across CLI, C ABI (Dart/Flutter/CrisperWeaver), and HTTP.

## Design Guarantees

1. **Single source of truth (no parallel registry):**
   - Static backend capabilities come directly from `src/core/backend_caps_table.h` (generated from `--list-backends-json`).
   - Bundle artifacts, sizes, URLs, revisions, and license restrictions come directly from `src/crispasr_model_registry.cpp` (`crispasr_registry_default_bundle` / `crispasr_registry_lookup`).
2. **Side-effect free:**
   - Never loads a model, never performs network I/O, and never creates a GPU context.
3. **No local path leakage:**
   - Artifact entries and readiness lists contain **basenames only** (e.g. `ggml-base.bin`). Local cache directories, home paths, and temporary paths are never serialized into JSON output.
4. **Explicit unknowns (`null`, never `0`):**
   - Unknown numeric limits, sample rates, language counts, or expected byte sizes are serialized as JSON `null`, never `0` or empty string.
5. **Explicit license gate for restricted models:**
   - Restricted models (e.g. `cc-by-nc-*`, `omnivoice-terms`, `qwen-research`, `nvidia-open-model-license`, `gemma`, `llama*`) report `license.restricted: true`, `license.requires_acceptance: true`, and `readiness.status: "license_required"` (`can_download: false`) until the caller explicitly passes acceptance (`accepted_license` or `CRISPASR_ACCEPT_LICENSE`).

## Entry Points

| Surface | Invocation | Notes |
|---|---|---|
| **CLI** | `crispasr --suitability-json` | All backends (`{"schema_version": "crispasr.suitability.v1", "backends": [...]}`). Add `--backend <name>`, `--cache-dir <dir>`, `--accept-license <tag>` for one backend. |
| **C ABI / Dart** | `crispasr_suitability_json_abi(backend, cache_dir, accepted_license, out, cap)` | Pass `(NULL, 0)` for `out, cap` to size-probe (returns negative required bytes). `backend == NULL` returns all backends. |
| **C ABI preflight** | `crispasr_suitability_check_abi(backend, request_json, cache_dir, accepted_license, out, cap)` | Validates requested controls (`voice_cloning`, `tts_speed`, `temperature`, `steps`, `streaming`, `word_timestamps`, `voice`, `output_format`) against static declarations. |
| **HTTP** | `GET /v1/suitability` | Protected by existing `--api-keys` auth. Optional query params: `backend`, `accept_license`, `quant`, `output_format`. |

## Schema (`crispasr.suitability.v1`)

Each backend record separates static **`declaration`** from local **`readiness`**:

```json
{
  "schema_version": "crispasr.suitability.v1",
  "backend": "whisper",
  "requested_backend": "whisper",
  "declaration": {
    "known": true,
    "caps_bitmask": 31807,
    "caps": ["timestamps-native", "word-timestamps", "language-detect", "..."],
    "speech_modes": ["translate", "asr"],
    "timestamps": {"kind": "native", "word_timestamps": true},
    "streaming": {"supported": false, "kind": "none"},
    "languages": {"detect": true, "src_tgt": false, "translate": true, "known_count": null},
    "controls": {
      "temperature": {"supported": true, "min": 0.0, "max": 2.0, "default": null},
      "beam_search": {"supported": true},
      "tts_speed": {"supported": false, "min": null, "max": null, "default": null},
      "steps": {"supported": false, "min": null, "max": null, "default": null},
      "voice_cloning": {"supported": false},
      "punctuation_toggle": {"supported": false},
      "grammar": {"supported": true},
      "flash_attn": {"supported": true},
      "parallel_processors": {"supported": true}
    },
    "audio_format": {"native_sample_rate_hz": 16000, "channels": 1, "sample_format": "f32"},
    "reference_clip": {"supported": false, "min_duration_s": null, "max_duration_s": null, "preferred_sample_rate_hz": null},
    "bundle": {
      "registered": true,
      "canonical_backend": "whisper",
      "quantization": null,
      "expected_bytes": 148897792,
      "license": {"tag": "", "restricted": false, "requires_acceptance": false, "verified_state": "verified_permissive"},
      "revision": {"pinned": false, "value": "main"},
      "artifacts": [
        {"kind": "primary", "filename": "ggml-base.bin", "expected_bytes": 148897792, "approx_size": "~142 MB", "revision_pinned": false}
      ]
    }
  },
  "readiness": {
    "status": "missing_assets",
    "can_run_offline": false,
    "can_download": true,
    "license_accepted": true,
    "installed_bytes": 0,
    "installed_assets": [],
    "missing_assets": ["ggml-base.bin"],
    "missing_companions": [],
    "malformed_assets": [],
    "reasons": ["missing_primary_asset"]
  }
}
```

### Readiness Status Values

| `readiness.status` | Meaning |
|---|---|
| `ready` | Known backend, registered bundle, all primary + companion assets present locally and non-corrupt, all requested controls supported. |
| `missing_assets` | Primary and/or companion assets are not yet in the local cache (`can_download` indicates whether auto-download is allowed). |
| `license_required` | Assets are missing and the model has a restricted license that has not been explicitly accepted (`can_download: false`). |
| `malformed_bundle` | One or more local assets exist on disk as 0-byte files or `.gguf` files lacking a valid `GGUF` magic header. |
| `unsupported` | Unknown backend or one or more requested controls/output formats are unsupported or out of range (see `reasons`). |
| `unverified` | Known backend without a registered default bundle in `crispasr_model_registry`. |

## Compatibility Mapping for Older Clients

Older discovery surfaces remain intact and map directly to `crispasr.suitability.v1`:

| Legacy Surface | CRVS01 Equivalent |
|---|---|
| `crispasr --list-backends-json` (`backends[].{name,caps_bitmask,caps}`) | `backends[].backend`, `backends[].declaration.caps_bitmask`, `backends[].declaration.caps` |
| `crispasr_backend_caps_abi` / `crispasr_backend_caps_list_abi` | `crispasr_suitability_json_abi` (`declaration.caps`) |
| `crispasr_registry_default_bundle_info_abi` / `*_artifact_abi` | `declaration.bundle` |
| `GET /v1/models` (OpenAI-compatible) | Unchanged; studio clients call `GET /v1/suitability` for full declaration + readiness |

## CrisperWeaver Discovery Contract

1. CrisperWeaver queries `crispasr_suitability_json_abi(NULL, cache_dir, accepted_license, ...)` (native FFI) or `GET /v1/suitability` (local HTTP) on startup or settings refresh — zero model loading, zero network traffic, zero GPU init.
2. UI badges map directly from `readiness.status` (`ready`, `missing_assets`, `license_required`, `malformed_bundle`, `unverified`, `unsupported`).
3. Before enabling restricted models for download, CrisperWeaver displays `declaration.bundle.license.tag` and requires explicit user consent before passing `accepted_license`.
4. Before invoking synthesis/transcription with advanced controls (`voice_cloning`, `tts_speed`, `steps`, `streaming`, `word_timestamps`, `output_format`), CrisperWeaver can call `crispasr_suitability_check_abi` to reject unsupported combinations upfront.
