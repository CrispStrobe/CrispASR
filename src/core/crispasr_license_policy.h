// core/crispasr_license_policy.h — Permissive generative-audio & commercial-safe
// licence metadata gate (`crispasr.license_policy.v1`).
//
// Zero external dependencies beyond C++17 standard headers.
// Enforces the hard licence gate from PLAN.md ("Permissive generative audio
// policy and future CrispASR model ports", 2026-12-20):
//   - Fail-closed: empty or unknown licence strings are NEVER treated as permissive.
//   - Refuses non-commercial (CC-BY-NC*), OpenRAIL-M, research-only, and unknown
//     weights BEFORE download OR execution.
//   - Records attribution & third-party notices (mandatory for CC-BY-4.0, etc.).
//   - Distinguishes bundled vs registry-optional vs user-supplied models
//     (generative audio weights are never bundled).
//   - Independently gates ASR/TTS vs GenerativeAudio licences so accepting one
//     domain never silently unlocks the other.

#pragma once

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

namespace core_license {

inline constexpr const char* kLicensePolicyVersion = "crispasr.license_policy.v1";

enum class ModelDomain {
    Asr = 0,
    Tts = 1,
    GenerativeAudio = 2,
};

enum class ModelOrigin {
    Bundled = 0,
    RegistryOptional = 1,
    UserSupplied = 2,
};

enum class LicenseClass {
    PermissiveCommercial = 0,  // MIT, Apache-2.0, BSD-2/3-Clause, ISC, CC0-1.0, Unlicense
    AttributionCommercial = 1, // CC-BY-4.0, CC-BY-3.0 (commercial OK, attribution required)
    RestrictedNonCommercial = 2,
    OpenRailOrResearch = 3,
    Unknown = 4, // Fail-closed
};

struct ModelLicenseMetadata {
    std::string model_id;
    ModelDomain domain = ModelDomain::Asr;
    ModelOrigin origin = ModelOrigin::RegistryOptional;
    std::string spdx_or_raw_license; // e.g. "MIT", "Apache-2.0", "CC-BY-4.0", "CC-BY-NC-4.0"
    std::string source_url;          // upstream model card / licence URL
    std::string attribution_notice;  // required notice text when AttributionCommercial or upstream requires it
};

struct LicenseGatePolicy {
    bool commercial_only = true;                     // hard gate: refuse NC / OpenRAIL / research / unknown
    bool require_explicit_acceptance_for_gen = true; // generative audio requires explicit user acceptance
    std::string accepted_asr_tts_tag;                // independent acceptance for ASR/TTS
    std::string accepted_gen_audio_tag;              // independent acceptance for GenerativeAudio
};

enum class LicenseGateStatus {
    Allowed = 0,
    RefusedNonCommercial = 1,
    RefusedOpenRailOrResearch = 2,
    RefusedUnknownLicense = 3,
    RefusedMissingNotice = 4,
    RefusedBundledGenAudio = 5,
    RefusedAcceptanceRequired = 6,
};

struct LicenseGateDecision {
    LicenseGateStatus status = LicenseGateStatus::RefusedUnknownLicense;
    LicenseClass license_class = LicenseClass::Unknown;
    std::string normalized_tag;
    std::string reason;
    std::string attribution_record;

    bool allowed() const { return status == LicenseGateStatus::Allowed; }
};

inline std::string normalize_spdx_tag(const std::string& raw) {
    size_t i = 0;
    while (i < raw.size() && std::isspace((unsigned char)raw[i]))
        ++i;
    std::string out;
    while (i < raw.size()) {
        unsigned char c = (unsigned char)raw[i];
        if (std::isspace(c) || c == '(' || c == ',' || c == ';')
            break;
        // Stop at UTF-8 em-dash (0xE2 0x80 0x94) or en-dash (0xE2 0x80 0x93).
        if (c == 0xE2 && i + 2 < raw.size() && (unsigned char)raw[i + 1] == 0x80 &&
            ((unsigned char)raw[i + 2] == 0x93 || (unsigned char)raw[i + 2] == 0x94)) {
            break;
        }
        out.push_back((char)std::tolower(c));
        ++i;
    }
    while (!out.empty() && (out.back() == '-' || out.back() == '.'))
        out.pop_back();
    return out;
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s)
        out.push_back((char)std::tolower((unsigned char)c));
    return out;
}

inline LicenseClass classify_license_spdx(const std::string& raw_license) {
    const std::string tag = normalize_spdx_tag(raw_license);
    if (tag.empty())
        return LicenseClass::Unknown;

    const std::string low = to_lower_copy(raw_license);

    // Explicit non-commercial / copyleft-NC markers (checked before anything else).
    if (tag.rfind("cc-by-nc", 0) == 0 || low.find("non-commercial") != std::string::npos ||
        low.find("noncommercial") != std::string::npos) {
        return LicenseClass::RestrictedNonCommercial;
    }

    // OpenRAIL / research-only / conditionally restricted community licences.
    if (tag.find("openrail") != std::string::npos || low.find("openrail") != std::string::npos ||
        low.find("research only") != std::string::npos || low.find("research-only") != std::string::npos ||
        tag.find("research") != std::string::npos || tag.rfind("llama", 0) == 0 || tag.rfind("gemma", 0) == 0 ||
        tag == "other") {
        return LicenseClass::OpenRailOrResearch;
    }

    // Explicitly vetted commercially-usable permissive licences.
    if (tag == "mit" || tag == "apache-2.0" || tag == "bsd-2-clause" || tag == "bsd-3-clause" || tag == "isc" ||
        tag == "cc0-1.0" || tag == "unlicense") {
        return LicenseClass::PermissiveCommercial;
    }

    // Commercially-usable attribution licences (require complete notice + URL).
    if (tag == "cc-by-4.0" || tag == "cc-by-3.0") {
        return LicenseClass::AttributionCommercial;
    }

    // Fail-closed on all unrecognized or unverified licences.
    return LicenseClass::Unknown;
}

inline bool is_commercial_safe(LicenseClass cls) {
    return cls == LicenseClass::PermissiveCommercial || cls == LicenseClass::AttributionCommercial;
}

inline bool tag_accepted_for_domain(const std::string& required_tag, const std::string& accepted_list) {
    if (required_tag.empty() || accepted_list.empty())
        return false;
    const std::string acc_norm = normalize_spdx_tag(accepted_list);
    if (acc_norm == "all" || acc_norm == "*")
        return true;
    return acc_norm == required_tag;
}

inline std::string format_attribution_notice(const ModelLicenseMetadata& meta, const std::string& normalized_tag) {
    std::string rec = meta.model_id + " [" + (normalized_tag.empty() ? "unknown" : normalized_tag) + "]";
    if (!meta.source_url.empty())
        rec += " (" + meta.source_url + ")";
    if (!meta.attribution_notice.empty())
        rec += " — " + meta.attribution_notice;
    return rec;
}

// Evaluate whether a model may be downloaded OR executed under `policy`.
inline LicenseGateDecision evaluate_license_gate(const ModelLicenseMetadata& meta, const LicenseGatePolicy& policy) {
    LicenseGateDecision d;
    d.normalized_tag = normalize_spdx_tag(meta.spdx_or_raw_license);
    d.license_class = classify_license_spdx(meta.spdx_or_raw_license);

    // 1. Generative audio models are desktop-only optional downloads — never bundled.
    if (meta.domain == ModelDomain::GenerativeAudio && meta.origin == ModelOrigin::Bundled) {
        d.status = LicenseGateStatus::RefusedBundledGenAudio;
        d.reason = "generative audio weights must not be bundled; use optional desktop download";
        return d;
    }

    // 2. Hard commercial-safe / fail-closed licence gate.
    if (d.license_class == LicenseClass::Unknown) {
        d.status = LicenseGateStatus::RefusedUnknownLicense;
        d.reason = "unknown or missing licence metadata; refusing before download/execution";
        return d;
    }
    if (d.license_class == LicenseClass::RestrictedNonCommercial &&
        (policy.commercial_only || meta.domain == ModelDomain::GenerativeAudio ||
         meta.origin == ModelOrigin::Bundled)) {
        d.status = LicenseGateStatus::RefusedNonCommercial;
        d.reason = "non-commercial weights are refused under commercial-safe policy";
        return d;
    }
    if (d.license_class == LicenseClass::OpenRailOrResearch &&
        (policy.commercial_only || meta.domain == ModelDomain::GenerativeAudio ||
         meta.origin == ModelOrigin::Bundled)) {
        d.status = LicenseGateStatus::RefusedOpenRailOrResearch;
        d.reason = "OpenRAIL / research-only weights are refused under commercial-safe policy";
        return d;
    }

    // 3. Attribution & notice completeness check (mandatory for CC-BY-* and all GenerativeAudio).
    if (d.license_class == LicenseClass::AttributionCommercial || meta.domain == ModelDomain::GenerativeAudio) {
        if (meta.source_url.empty() || meta.attribution_notice.empty()) {
            d.status = LicenseGateStatus::RefusedMissingNotice;
            d.reason = "complete upstream source URL and attribution notice required";
            return d;
        }
    }

    // 4. Independent domain acceptance check:
    //    - GenerativeAudio requires explicit acceptance via `accepted_gen_audio_tag`
    //      (never unlocked by `accepted_asr_tts_tag`).
    //    - Non-commercial/OpenRAIL ASR/TTS (when commercial_only == false) requires
    //      `accepted_asr_tts_tag` (never unlocked by `accepted_gen_audio_tag`).
    if (meta.domain == ModelDomain::GenerativeAudio && policy.require_explicit_acceptance_for_gen) {
        if (!tag_accepted_for_domain(d.normalized_tag, policy.accepted_gen_audio_tag)) {
            d.status = LicenseGateStatus::RefusedAcceptanceRequired;
            d.reason = "generative audio model requires explicit generative-audio licence acceptance";
            return d;
        }
    } else if (!is_commercial_safe(d.license_class)) {
        if (!tag_accepted_for_domain(d.normalized_tag, policy.accepted_asr_tts_tag)) {
            d.status = LicenseGateStatus::RefusedAcceptanceRequired;
            d.reason = "restricted ASR/TTS model requires explicit ASR/TTS licence acceptance";
            return d;
        }
    }

    d.status = LicenseGateStatus::Allowed;
    d.reason = "ok";
    d.attribution_record = format_attribution_notice(meta, d.normalized_tag);
    return d;
}

} // namespace core_license
