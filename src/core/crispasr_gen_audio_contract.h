// core/crispasr_gen_audio_contract.h — Reusable generative-audio runtime
// contract (`crispasr.gen_audio.v1`, Step 3 of permissive generative-audio policy).
//
// Zero external dependencies beyond C++17 standard headers + core/crispasr_license_policy.h.
// Enforces:
//   - Independent GenerativeAudio licence gate (refuses NC/OpenRAIL/unknown/bundled)
//   - Declared bounded output duration (`duration_s`)
//   - Deterministic seed handling
//   - Bounded peak memory budget check before allocation
//   - Explicit cancellation before/during generation
//   - Watertight generated-audio provenance marking policy (watermark and/or C2PA)

#pragma once

#include "core/crispasr_license_policy.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace core_gen_audio {

inline constexpr const char* kGenAudioContractVersion = "crispasr.gen_audio.v1";

struct GenAudioLimits {
    double min_duration_s = 1.0;
    double max_duration_s = 240.0;
    uint64_t max_memory_bytes = 6ull * 1024ull * 1024ull * 1024ull; // 6 GiB default desktop budget
    size_t max_prompt_bytes = 4096;
};

struct GenAudioRequest {
    std::string prompt;
    double duration_s = 10.0;
    uint64_t seed = 0; // 0 = caller must supply or normalize via resolve_seed()
    int sample_rate = 48000;
    int channels = 2;
    int steps = 8; // e.g., 8 for ACE-Step 1.5 Turbo
    uint64_t estimated_peak_bytes = 0;
    bool require_watermark = true;
    bool require_c2pa = true;
};

enum class GenAudioStatus {
    Ok = 0,
    RefusedLicense = 1,
    InvalidDuration = 2,
    PromptTooLarge = 3,
    MemoryBudgetExceeded = 4,
    Cancelled = 5,
    MissingProvenance = 6,
    InvalidParams = 7,
};

struct GenAudioPreflightResult {
    GenAudioStatus status = GenAudioStatus::Ok;
    core_license::LicenseGateDecision license_decision;
    uint64_t effective_seed = 0;
    uint64_t expected_samples_per_channel = 0;
    std::string reason;

    bool allowed() const { return status == GenAudioStatus::Ok; }
};

struct GenAudioProvenanceReceipt {
    bool watermark_applied = false;
    bool c2pa_manifest_embedded = false;
    std::string attribution_record;
    uint64_t seed_used = 0;
    double actual_duration_s = 0.0;
};

// Deterministic SplitMix64 fallback seed if caller passes 0.
inline uint64_t resolve_deterministic_seed(uint64_t requested_seed, const std::string& prompt) {
    if (requested_seed != 0)
        return requested_seed;
    uint64_t h = 0xCBF29CE484222325ull;
    for (unsigned char c : prompt) {
        h ^= (uint64_t)c;
        h *= 0x100000001B3ull;
    }
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    h ^= (h >> 31);
    return h == 0 ? 1ull : h;
}

// Compute exact latent frame count for strided audio VAEs/codecs
// (e.g., ACE-Step 1.5 Oobleck VAE: 48000 Hz, hop = 1920 -> 25 frames/s).
inline uint64_t compute_latent_frames(double duration_s, int sample_rate, int hop_samples) {
    if (duration_s <= 0.0 || sample_rate <= 0 || hop_samples <= 0)
        return 0;
    const uint64_t total_samples = (uint64_t)std::llround(duration_s * (double)sample_rate);
    return (total_samples + (uint64_t)hop_samples - 1u) / (uint64_t)hop_samples;
}

inline GenAudioPreflightResult preflight_gen_audio(const core_license::ModelLicenseMetadata& model_meta,
                                                   const core_license::LicenseGatePolicy& license_policy,
                                                   const GenAudioRequest& req, const GenAudioLimits& limits = {},
                                                   const std::function<bool()>& is_cancelled = nullptr) {
    GenAudioPreflightResult out;

    // 1. Cancellation check before any work.
    if (is_cancelled && is_cancelled()) {
        out.status = GenAudioStatus::Cancelled;
        out.reason = "request cancelled before preflight";
        return out;
    }

    // 2. Enforce independent GenerativeAudio domain licence gate.
    auto enforced_meta = model_meta;
    enforced_meta.domain = core_license::ModelDomain::GenerativeAudio;
    out.license_decision = core_license::evaluate_license_gate(enforced_meta, license_policy);
    if (!out.license_decision.allowed()) {
        out.status = GenAudioStatus::RefusedLicense;
        out.reason = out.license_decision.reason;
        return out;
    }

    // 3. Declared duration, prompt, and audio parameter bounds.
    if (std::isnan(req.duration_s) || std::isinf(req.duration_s) || req.duration_s < limits.min_duration_s ||
        req.duration_s > limits.max_duration_s) {
        out.status = GenAudioStatus::InvalidDuration;
        out.reason = "declared duration outside allowed bounds";
        return out;
    }
    if (req.prompt.size() > limits.max_prompt_bytes) {
        out.status = GenAudioStatus::PromptTooLarge;
        out.reason = "prompt exceeds maximum allowed length";
        return out;
    }
    if (req.sample_rate <= 0 || req.channels <= 0 || req.channels > 2 || req.steps <= 0) {
        out.status = GenAudioStatus::InvalidParams;
        out.reason = "invalid sample rate, channel count, or step count";
        return out;
    }

    // 4. Bounded memory budget check before allocation.
    if (limits.max_memory_bytes > 0 && req.estimated_peak_bytes > limits.max_memory_bytes) {
        out.status = GenAudioStatus::MemoryBudgetExceeded;
        out.reason = "estimated peak memory exceeds configured budget";
        return out;
    }

    // 5. Watertight provenance floor: at least one provenance mechanism must be enabled.
    if (!req.require_watermark && !req.require_c2pa) {
        out.status = GenAudioStatus::MissingProvenance;
        out.reason = "generated audio must retain watermark and/or C2PA provenance marking";
        return out;
    }

    out.status = GenAudioStatus::Ok;
    out.effective_seed = resolve_deterministic_seed(req.seed, req.prompt);
    out.expected_samples_per_channel = (uint64_t)std::llround(req.duration_s * (double)req.sample_rate);
    out.reason = "ok";
    return out;
}

// Post-generation check verifying that at least one provenance signal was applied.
inline bool verify_provenance_floor(const GenAudioProvenanceReceipt& receipt) {
    return receipt.watermark_applied || receipt.c2pa_manifest_embedded;
}

} // namespace core_gen_audio
