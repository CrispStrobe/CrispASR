#pragma once

#include <string>

namespace core_backend {

// Architecture detection, explicit backend dispatch and model-registry lookup
// are separate paths. Keep the Haas spellings shared by all explicit callers.
inline bool is_haas_alias(const std::string& name) {
    return name == "haas" || name == "haas-ja" || name == "haas_ja" || name == "haas-asr" || name == "haas_asr";
}

inline bool is_csm_backend(const std::string& name) {
    return name == "csm" || name == "csm-tts" || name == "csm_tts" || name == "sesame" || name == "sesame-csm";
}

inline bool is_zonos3_backend(const std::string& name) {
    return name == "zonos3" || name == "zonos3-mini" || name == "zonos3_mini";
}

inline std::string canonical_runtime_name(const std::string& name) {
    return is_haas_alias(name) ? "parakeet" : name;
}

} // namespace core_backend
