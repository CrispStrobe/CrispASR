// crispasr_suitability.h — Versioned engine and model-bundle suitability contract (CRVS01).
//
// Builds directly on the existing single sources of truth:
//   - src/core/backend_caps_table.h (generated from `--list-backends-json`)
//   - src/crispasr_model_registry.h (default bundle, license, artifact metadata)
//   - src/core/crispasr_cache.h     (local cache existence/header inspection)
//
// Guarantees:
//   - Never loads a model, never touches the network, never creates a GPU context.
//   - Never leaks local filesystem paths in serialized JSON output.
//   - Unknown numeric/string metadata is emitted as JSON `null` (never `0` or empty).
//   - Deterministic JSON schema (`crispasr.suitability.v1`) shared across CLI, C ABI, and HTTP.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct CrispasrSuitabilityRequest {
    std::string preferred_quant;          // optional quant profile (e.g. "q8_0", "q4_k")
    std::string accepted_license;         // explicit license tag or "all" (empty -> env fallback)
    std::string cache_dir_override;       // optional cache dir (never serialized into output)
    bool request_voice_cloning = false;   // true if caller intends voice cloning
    bool request_streaming = false;       // true if caller intends streaming
    bool request_word_timestamps = false; // true if caller intends word-level timestamps
    bool request_beam_search = false;     // true if caller intends beam search
    std::optional<double> tts_speed;      // requested TTS speed multiplier
    std::optional<double> temperature;    // requested sampling temperature
    std::optional<int> steps;             // requested diffusion/flow steps
    std::string voice;                    // requested named voice / speaker
    std::string output_format;            // requested output format (wav, pcm16, f32, txt, srt, vtt, json)
};

/// Schema identifier emitted in every CRVS01 payload.
constexpr const char* CRISPASR_SUITABILITY_SCHEMA_V1 = "crispasr.suitability.v1";

/// Serialize the suitability contract for a single backend (canonical or alias).
/// Never performs network I/O, model loading, or GPU initialization.
/// Local paths (including cache_dir_override) are never included in the output.
/// Returns a deterministic JSON object with `"schema_version": "crispasr.suitability.v1"`.
std::string crispasr_suitability_one_json(const std::string& backend,
                                          const CrispasrSuitabilityRequest& req = CrispasrSuitabilityRequest{});

/// Serialize the suitability contract for all known backends in deterministic order.
/// Returns a JSON object: `{"schema_version": "crispasr.suitability.v1", "backends": [...]}`.
std::string crispasr_suitability_all_json(const std::string& cache_dir_override = "",
                                          const std::string& accepted_license = "");

/// Parse a minimal JSON request object (for C ABI / HTTP preflight) into `out`.
/// Unknown keys are ignored cleanly; malformed JSON returns false.
bool crispasr_suitability_parse_request_json(const std::string& json_str, CrispasrSuitabilityRequest& out);
