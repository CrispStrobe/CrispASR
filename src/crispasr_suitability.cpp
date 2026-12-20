// crispasr_suitability.cpp — Versioned engine and model-bundle suitability contract (CRVS01).

#include "crispasr_suitability.h"

#include "core/backend_aliases.h"
#include "core/backend_caps_table.h"
#include "crispasr_cache.h"
#include "crispasr_model_registry.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                out += buf;
            } else {
                out.push_back((char)c);
            }
            break;
        }
    }
    return out;
}

std::string to_lower(std::string s) {
    for (char& c : s)
        c = (char)std::tolower((unsigned char)c);
    return s;
}

std::vector<std::string> split_csv(const char* csv) {
    std::vector<std::string> out;
    if (!csv || !*csv)
        return out;
    std::string cur;
    for (const char* p = csv; *p; ++p) {
        if (*p == ',') {
            if (!cur.empty())
                out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(*p);
        }
    }
    if (!cur.empty())
        out.push_back(cur);
    return out;
}

bool has_cap(const std::vector<std::string>& caps, const char* slug) {
    return std::find(caps.begin(), caps.end(), slug) != caps.end();
}

std::string basename_only(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size())
        return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower((unsigned char)s[off + i]) != std::tolower((unsigned char)suffix[i]))
            return false;
    }
    return true;
}

// Parse human-readable registry approx_size ("~467 MB", "~1.5 GB", "~500 KB") into bytes.
// Returns std::nullopt when unknown/unparseable (never 0 for unknown).
std::optional<int64_t> parse_approx_size_bytes(const std::string& text) {
    if (text.empty())
        return std::nullopt;
    size_t i = 0;
    while (i < text.size() && !std::isdigit((unsigned char)text[i]) && text[i] != '.')
        ++i;
    if (i >= text.size())
        return std::nullopt;
    char* end = nullptr;
    const double val = std::strtod(text.c_str() + i, &end);
    if (end == text.c_str() + i || !std::isfinite(val) || val <= 0.0)
        return std::nullopt;
    while (*end && std::isspace((unsigned char)*end))
        ++end;
    std::string unit;
    while (*end && std::isalpha((unsigned char)*end)) {
        unit.push_back((char)std::toupper((unsigned char)*end));
        ++end;
    }
    double mul = 1.0;
    if (unit == "KB" || unit == "KIB" || unit == "K")
        mul = 1024.0;
    else if (unit == "MB" || unit == "MIB" || unit == "M")
        mul = 1024.0 * 1024.0;
    else if (unit == "GB" || unit == "GIB" || unit == "G")
        mul = 1024.0 * 1024.0 * 1024.0;
    else if (unit == "B" || unit.empty())
        mul = 1.0;
    else
        return std::nullopt;
    return (int64_t)std::llround(val * mul);
}

// Infer quantization slug from a model filename (e.g. "...-q8_0.gguf" -> "q8_0").
std::optional<std::string> infer_quant_from_filename(const std::string& filename) {
    const std::string lo = to_lower(basename_only(filename));
    static const char* kQuants[] = {
        "q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q6_k", "q5_k", "q4_k", "q3_k", "q2_k",
        "q8_0",   "q5_1",   "q5_0",   "q4_1",   "q4_0", "bf16", "f16",  "fp16", "f32",
    };
    for (const char* q : kQuants) {
        const std::string pat1 = std::string("-") + q + ".";
        const std::string pat2 = std::string("_") + q + ".";
        const std::string pat3 = std::string("-") + q + "-";
        const std::string pat4 = std::string("_") + q + "_";
        if (lo.find(pat1) != std::string::npos || lo.find(pat2) != std::string::npos ||
            lo.find(pat3) != std::string::npos || lo.find(pat4) != std::string::npos) {
            return std::string(q);
        }
    }
    return std::nullopt;
}

bool is_hex_sha40(const std::string& s) {
    if (s.size() != 40)
        return false;
    for (unsigned char c : s) {
        if (!std::isxdigit(c))
            return false;
    }
    return true;
}

struct RevisionInfo {
    bool pinned = false;
    std::optional<std::string> value;
};

RevisionInfo extract_hf_revision(const std::string& url) {
    RevisionInfo info;
    const std::string marker = "/resolve/";
    const size_t pos = url.find(marker);
    if (pos == std::string::npos)
        return info;
    const size_t rev_start = pos + marker.size();
    const size_t rev_end = url.find('/', rev_start);
    if (rev_end == std::string::npos || rev_end <= rev_start)
        return info;
    const std::string rev = url.substr(rev_start, rev_end - rev_start);
    info.value = rev;
    info.pinned = is_hex_sha40(rev);
    return info;
}

// Inspect a local asset without loading any model or creating GPU contexts.
// Returns: 0 = missing, 1 = ok, 2 = malformed (empty), 3 = malformed (bad GGUF magic).
int inspect_local_asset(const std::string& cache_dir, const std::string& filename, int64_t& out_size) {
    out_size = 0;
    if (cache_dir.empty() || filename.empty())
        return 0;
    const std::string full = cache_dir + "/" + basename_only(filename);
    struct stat st {};
#ifdef _WIN32
    if (stat(full.c_str(), &st) != 0 || (st.st_mode & _S_IFREG) == 0)
#else
    if (stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
#endif
        return 0;
    out_size = (int64_t)st.st_size;
    if (out_size <= 0)
        return 2;
    if (ends_with_ci(filename, ".gguf")) {
        std::ifstream f(full, std::ios::binary);
        char magic[4] = {};
        if (!f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0)
            return 3;
    }
    return 1;
}

// Backend-specific native audio output sample rate when statically known;
// returns std::nullopt when unknown (serialized as JSON `null`, never 0).
std::optional<int> known_native_sample_rate_hz(const std::string& backend, const std::vector<std::string>& caps) {
    if (!has_cap(caps, "tts") && !has_cap(caps, "s2s") && !has_cap(caps, "separate"))
        return 16000; // ASR front-end standard input sample rate
    if (backend == "kokoro" || backend == "qwen3-tts" || backend == "qwen3-tts-customvoice" ||
        backend == "qwen3-tts-1.7b-base" || backend == "qwen3-tts-1.7b-customvoice" ||
        backend == "qwen3-tts-1.7b-voicedesign" || backend == "orpheus" || backend == "chatterbox" ||
        backend == "chatterbox-turbo" || backend == "chatterbox-nano" || backend == "chatterbox-finnish-nano" ||
        backend == "f5-tts" || backend == "indextts" || backend == "csm" || backend == "csm-tts" || backend == "bark" ||
        backend == "bark-tts" || backend == "outetts" || backend == "omnivoice" || backend == "omnivoice-singing" ||
        backend == "voxcpm2-tts")
        return 24000;
    if (backend == "dia" || backend == "dia-tts" || backend == "zonos" || backend == "zonos-tts" ||
        backend == "supertonic" || backend == "supertonic-tts")
        return 44100;
    return std::nullopt;
}

// Whether a backend exposes an explicit diffusion/flow step count control.
bool backend_supports_steps(const std::string& backend) {
    return backend == "f5-tts" || backend == "supertonic" || backend == "supertonic-tts" || backend == "voxcpm2-tts" ||
           backend == "chatterbox" || backend == "chatterbox-turbo" || backend == "chatterbox-nano";
}

void write_str_or_null(std::ostringstream& js, const std::optional<std::string>& v) {
    if (v.has_value())
        js << "\"" << json_escape(*v) << "\"";
    else
        js << "null";
}

void write_i64_or_null(std::ostringstream& js, const std::optional<int64_t>& v) {
    if (v.has_value())
        js << *v;
    else
        js << "null";
}

void write_int_or_null(std::ostringstream& js, const std::optional<int>& v) {
    if (v.has_value())
        js << *v;
    else
        js << "null";
}

void write_string_array(std::ostringstream& js, const std::vector<std::string>& items) {
    js << "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i)
            js << ", ";
        js << "\"" << json_escape(items[i]) << "\"";
    }
    js << "]";
}

const core_backend_caps::BackendCaps* find_caps_entry(const std::string& canonical_name) {
    for (int i = 0; i < core_backend_caps::k_backend_caps_count; ++i) {
        if (canonical_name == core_backend_caps::k_backend_caps[i].name)
            return &core_backend_caps::k_backend_caps[i];
    }
    return nullptr;
}

void append_unique(std::vector<std::string>& v, const std::string& item) {
    if (std::find(v.begin(), v.end(), item) == v.end())
        v.push_back(item);
}

void serialize_backend_entry(std::ostringstream& js, const std::string& requested_backend,
                             const CrispasrSuitabilityRequest& req, bool include_schema_version) {
    const std::string canonical = core_backend::canonical_runtime_name(requested_backend);
    const auto* cap_entry = find_caps_entry(canonical);
    const bool known_backend = (cap_entry != nullptr);
    const uint32_t caps_bitmask = known_backend ? cap_entry->bits : 0u;
    const std::vector<std::string> caps = known_backend ? split_csv(cap_entry->caps_csv) : std::vector<std::string>{};

    // Derive speech modes directly from capability flags (never a parallel table).
    std::vector<std::string> speech_modes;
    const bool is_tts = has_cap(caps, "tts");
    const bool is_s2s = has_cap(caps, "s2s");
    const bool is_sep = has_cap(caps, "separate");
    const bool is_music = has_cap(caps, "pitch") || has_cap(caps, "chords") || has_cap(caps, "beats") ||
                          has_cap(caps, "tab") || has_cap(caps, "piano");
    const bool is_translate = has_cap(caps, "translate");
    const bool is_voice_cloning = has_cap(caps, "voice-cloning");
    if (known_backend) {
        if (is_tts)
            speech_modes.push_back("tts");
        if (is_voice_cloning)
            speech_modes.push_back("voice_cloning");
        if (is_s2s)
            speech_modes.push_back("s2s");
        if (is_sep)
            speech_modes.push_back("separate");
        if (is_music)
            speech_modes.push_back("music_analysis");
        if (is_translate)
            speech_modes.push_back("translate");
        if (!is_tts && !is_s2s && !is_sep && !is_music)
            speech_modes.push_back("asr");
    }

    // Timestamp & streaming declarations.
    const bool ts_native = has_cap(caps, "timestamps-native");
    const bool ts_ctc = has_cap(caps, "timestamps-ctc");
    const bool ts_words = has_cap(caps, "word-timestamps");
    const std::string ts_kind = (ts_native && ts_ctc) ? "native+ctc" : ts_native ? "native" : ts_ctc ? "ctc" : "none";
    const bool streaming_ok = has_cap(caps, "streaming");
    const std::string streaming_kind = streaming_ok ? "native" : "none";

    // Registry lookup (default bundle or preferred quant override).
    CrispasrRegistryBundle bundle;
    bool registered = false;
    if (known_backend) {
        if (req.preferred_quant.empty()) {
            registered = crispasr_registry_default_bundle(canonical, bundle);
        } else {
            CrispasrRegistryEntry entry;
            if (crispasr_registry_lookup(canonical, entry, req.preferred_quant)) {
                registered = true;
                bundle.backend = entry.backend;
                bundle.license = entry.license;
                bundle.requires_license_acceptance = crispasr_license_requires_acceptance(entry.license);
                bundle.artifacts.push_back(
                    {CrispasrRegistryArtifactKind::Primary, entry.filename, entry.url, entry.approx_size});
                if (!entry.companion_filename.empty()) {
                    bundle.artifacts.push_back({CrispasrRegistryArtifactKind::Companion, entry.companion_filename,
                                                entry.companion_url, entry.companion_approx_size});
                }
                // Preserve any extra companions declared in the default bundle.
                CrispasrRegistryBundle def_bundle;
                if (crispasr_registry_default_bundle(canonical, def_bundle)) {
                    for (const auto& a : def_bundle.artifacts) {
                        if (a.kind == CrispasrRegistryArtifactKind::Extra)
                            bundle.artifacts.push_back(a);
                    }
                }
            }
        }
    }

    // License & revision metadata.
    const std::string lic_tag = registered ? crispasr_license_tag(bundle.license) : "";
    const bool lic_restricted = registered && bundle.requires_license_acceptance;
    const std::string lic_verified_state = !registered      ? "unverified"
                                           : lic_restricted ? "verified_restricted"
                                                            : "verified_permissive";

    RevisionInfo bundle_rev;
    if (registered && !bundle.artifacts.empty())
        bundle_rev = extract_hf_revision(bundle.artifacts[0].url);

    std::optional<std::string> quant;
    if (registered && !bundle.artifacts.empty())
        quant = infer_quant_from_filename(bundle.artifacts[0].filename);

    std::optional<int64_t> total_expected_bytes;
    int64_t expected_sum = 0;
    bool all_sizes_known = registered && !bundle.artifacts.empty();
    for (const auto& a : bundle.artifacts) {
        auto b = parse_approx_size_bytes(a.approx_size);
        if (b.has_value())
            expected_sum += *b;
        else
            all_sizes_known = false;
    }
    if (all_sizes_known && expected_sum > 0)
        total_expected_bytes = expected_sum;

    // Local readiness inspection (NEVER serialized with local directory paths!).
    const std::string cache_dir = crispasr_cache::dir(req.cache_dir_override);
    std::vector<std::string> installed_assets;
    std::vector<std::string> missing_assets;
    std::vector<std::string> missing_companions;
    std::vector<std::string> malformed_assets;
    std::vector<std::string> reasons;
    int64_t installed_bytes = 0;

    if (registered) {
        for (const auto& a : bundle.artifacts) {
            const std::string base = basename_only(a.filename);
            int64_t sz = 0;
            const int st = inspect_local_asset(cache_dir, base, sz);
            if (st == 1) {
                installed_assets.push_back(base);
                installed_bytes += sz;
            } else if (st == 2 || st == 3) {
                malformed_assets.push_back(base);
                installed_bytes += sz;
                append_unique(reasons, st == 2 ? "malformed_empty_asset" : "malformed_gguf_header");
            } else {
                missing_assets.push_back(base);
                if (a.kind == CrispasrRegistryArtifactKind::Primary) {
                    append_unique(reasons, "missing_primary_asset");
                } else {
                    missing_companions.push_back(base);
                    append_unique(reasons, "missing_companion_asset");
                }
            }
        }
    }

    const bool license_accepted = !registered ? false : crispasr_license_accepted(bundle.license, req.accepted_license);

    // Request-level control validation (returns explicit unsupported reasons rather than ignoring).
    bool control_unsupported = false;
    const bool supports_steps = known_backend && backend_supports_steps(canonical);
    const bool supports_tts_speed = has_cap(caps, "tts-speed");
    const bool supports_temp = has_cap(caps, "temperature");
    const bool supports_beam = has_cap(caps, "beam-search");
    if (known_backend) {
        if (req.request_voice_cloning && !is_voice_cloning) {
            control_unsupported = true;
            append_unique(reasons, "unsupported_control:voice_cloning");
        }
        if (req.request_streaming && !streaming_ok) {
            control_unsupported = true;
            append_unique(reasons, "unsupported_control:streaming");
        }
        if (req.request_word_timestamps && !ts_words) {
            control_unsupported = true;
            append_unique(reasons, "unsupported_control:word_timestamps");
        }
        if (req.request_beam_search && !supports_beam) {
            control_unsupported = true;
            append_unique(reasons, "unsupported_control:beam_search");
        }
        if (req.tts_speed.has_value()) {
            if (!supports_tts_speed) {
                control_unsupported = true;
                append_unique(reasons, "unsupported_control:tts_speed");
            } else if (*req.tts_speed < 0.25 || *req.tts_speed > 4.0) {
                control_unsupported = true;
                append_unique(reasons, "out_of_range:tts_speed");
            }
        }
        if (req.temperature.has_value()) {
            if (!supports_temp) {
                control_unsupported = true;
                append_unique(reasons, "unsupported_control:temperature");
            } else if (*req.temperature < 0.0 || *req.temperature > 2.0) {
                control_unsupported = true;
                append_unique(reasons, "out_of_range:temperature");
            }
        }
        if (req.steps.has_value()) {
            if (!supports_steps) {
                control_unsupported = true;
                append_unique(reasons, "unsupported_control:steps");
            } else if (*req.steps <= 0 || *req.steps > 200) {
                control_unsupported = true;
                append_unique(reasons, "out_of_range:steps");
            }
        }
        if (!req.voice.empty() && !is_tts && !is_s2s) {
            control_unsupported = true;
            append_unique(reasons, "unsupported_control:voice");
        }
        if (!req.output_format.empty()) {
            const std::string fmt = to_lower(req.output_format);
            const bool audio_fmt = (fmt == "wav" || fmt == "pcm16" || fmt == "f32");
            const bool text_fmt = (fmt == "txt" || fmt == "srt" || fmt == "vtt" || fmt == "json");
            const bool valid_for_backend =
                (is_tts || is_s2s || is_sep) ? audio_fmt : (is_music ? (fmt == "json" || fmt == "txt") : text_fmt);
            if (!valid_for_backend) {
                control_unsupported = true;
                append_unique(reasons, "unsupported_output_format:" + fmt);
            }
        }
    }

    // Determine overall readiness status.
    std::string status;
    if (!known_backend) {
        status = "unsupported";
        append_unique(reasons, "unknown_backend");
    } else if (control_unsupported) {
        status = "unsupported";
    } else if (!malformed_assets.empty()) {
        status = "malformed_bundle";
    } else if (!registered) {
        status = "unverified";
        append_unique(reasons, "unregistered_bundle");
    } else if (missing_assets.empty()) {
        status = "ready";
    } else if (lic_restricted && !license_accepted) {
        status = "license_required";
        append_unique(reasons, "restricted_license_not_accepted");
    } else {
        status = "missing_assets";
    }

    const bool can_run_offline = (status == "ready");
    const bool can_download =
        known_backend && registered && has_cap(caps, "auto-download") && (!lic_restricted || license_accepted);

    const auto native_sr = known_backend ? known_native_sample_rate_hz(canonical, caps) : std::nullopt;
    const std::optional<int> native_ch = known_backend ? std::optional<int>(1) : std::nullopt;
    const std::optional<std::string> sample_fmt = known_backend ? std::optional<std::string>("f32") : std::nullopt;

    // Emit deterministic JSON object.
    js << "{";
    if (include_schema_version)
        js << "\"schema_version\": \"" << CRISPASR_SUITABILITY_SCHEMA_V1 << "\", ";
    js << "\"backend\": \"" << json_escape(canonical) << "\", ";
    js << "\"requested_backend\": \"" << json_escape(requested_backend) << "\", ";

    // Static declaration block.
    js << "\"declaration\": {";
    js << "\"known\": " << (known_backend ? "true" : "false") << ", ";
    js << "\"caps_bitmask\": " << caps_bitmask << ", ";
    js << "\"caps\": ";
    write_string_array(js, caps);
    js << ", \"speech_modes\": ";
    write_string_array(js, speech_modes);
    js << ", \"timestamps\": {\"kind\": \"" << ts_kind << "\", \"word_timestamps\": " << (ts_words ? "true" : "false")
       << "}";
    js << ", \"streaming\": {\"supported\": " << (streaming_ok ? "true" : "false") << ", \"kind\": \"" << streaming_kind
       << "\"}";
    js << ", \"languages\": {" << "\"detect\": " << (has_cap(caps, "language-detect") ? "true" : "false")
       << ", \"src_tgt\": " << (has_cap(caps, "src-tgt-language") ? "true" : "false")
       << ", \"translate\": " << (is_translate ? "true" : "false") << ", \"known_count\": null}";
    js << ", \"controls\": {" << "\"temperature\": {\"supported\": " << (supports_temp ? "true" : "false")
       << ", \"min\": " << (supports_temp ? "0.0" : "null") << ", \"max\": " << (supports_temp ? "2.0" : "null")
       << ", \"default\": null}" << ", \"beam_search\": {\"supported\": " << (supports_beam ? "true" : "false") << "}"
       << ", \"tts_speed\": {\"supported\": " << (supports_tts_speed ? "true" : "false")
       << ", \"min\": " << (supports_tts_speed ? "0.25" : "null")
       << ", \"max\": " << (supports_tts_speed ? "4.0" : "null")
       << ", \"default\": " << (supports_tts_speed ? "1.0" : "null") << "}"
       << ", \"steps\": {\"supported\": " << (supports_steps ? "true" : "false")
       << ", \"min\": " << (supports_steps ? "1" : "null") << ", \"max\": " << (supports_steps ? "200" : "null")
       << ", \"default\": null}" << ", \"voice_cloning\": {\"supported\": " << (is_voice_cloning ? "true" : "false")
       << "}"
       << ", \"punctuation_toggle\": {\"supported\": " << (has_cap(caps, "punctuation-toggle") ? "true" : "false")
       << "}" << ", \"grammar\": {\"supported\": " << (has_cap(caps, "grammar") ? "true" : "false") << "}"
       << ", \"flash_attn\": {\"supported\": " << (has_cap(caps, "flash-attn") ? "true" : "false") << "}"
       << ", \"parallel_processors\": {\"supported\": " << (has_cap(caps, "parallel-processors") ? "true" : "false")
       << "}" << "}";
    js << ", \"audio_format\": {\"native_sample_rate_hz\": ";
    write_int_or_null(js, native_sr);
    js << ", \"channels\": ";
    write_int_or_null(js, native_ch);
    js << ", \"sample_format\": ";
    write_str_or_null(js, sample_fmt);
    js << "}";
    js << ", \"reference_clip\": {\"supported\": " << (is_voice_cloning ? "true" : "false")
       << ", \"min_duration_s\": null, \"max_duration_s\": null, \"preferred_sample_rate_hz\": ";
    write_int_or_null(js, is_voice_cloning ? native_sr : std::nullopt);
    js << "}";

    // Bundle declaration.
    js << ", \"bundle\": {\"registered\": " << (registered ? "true" : "false") << ", \"canonical_backend\": ";
    write_str_or_null(js, registered ? std::optional<std::string>(bundle.backend) : std::nullopt);
    js << ", \"quantization\": ";
    write_str_or_null(js, quant);
    js << ", \"expected_bytes\": ";
    write_i64_or_null(js, total_expected_bytes);
    js << ", \"license\": {\"tag\": ";
    write_str_or_null(js, registered ? std::optional<std::string>(lic_tag) : std::nullopt);
    js << ", \"restricted\": " << (lic_restricted ? "true" : "false")
       << ", \"requires_acceptance\": " << (lic_restricted ? "true" : "false") << ", \"verified_state\": \""
       << lic_verified_state << "\"}";
    js << ", \"revision\": {\"pinned\": " << (bundle_rev.pinned ? "true" : "false") << ", \"value\": ";
    write_str_or_null(js, bundle_rev.value);
    js << "}, \"artifacts\": [";
    for (size_t i = 0; i < bundle.artifacts.size(); ++i) {
        if (i)
            js << ", ";
        const auto& a = bundle.artifacts[i];
        const char* kind_str = (a.kind == CrispasrRegistryArtifactKind::Primary)     ? "primary"
                               : (a.kind == CrispasrRegistryArtifactKind::Companion) ? "companion"
                                                                                     : "extra";
        const auto a_bytes = parse_approx_size_bytes(a.approx_size);
        const auto a_rev = extract_hf_revision(a.url);
        js << "{\"kind\": \"" << kind_str << "\", \"filename\": \"" << json_escape(basename_only(a.filename))
           << "\", \"expected_bytes\": ";
        write_i64_or_null(js, a_bytes);
        js << ", \"approx_size\": ";
        write_str_or_null(js, a.approx_size.empty() ? std::nullopt : std::optional<std::string>(a.approx_size));
        js << ", \"revision_pinned\": " << (a_rev.pinned ? "true" : "false") << "}";
    }
    js << "]}}";

    // Local readiness block (strictly path-free).
    js << ", \"readiness\": {";
    js << "\"status\": \"" << status << "\", ";
    js << "\"can_run_offline\": " << (can_run_offline ? "true" : "false") << ", ";
    js << "\"can_download\": " << (can_download ? "true" : "false") << ", ";
    js << "\"license_accepted\": " << (license_accepted ? "true" : "false") << ", ";
    js << "\"installed_bytes\": " << installed_bytes << ", ";
    js << "\"installed_assets\": ";
    write_string_array(js, installed_assets);
    js << ", \"missing_assets\": ";
    write_string_array(js, missing_assets);
    js << ", \"missing_companions\": ";
    write_string_array(js, missing_companions);
    js << ", \"malformed_assets\": ";
    write_string_array(js, malformed_assets);
    js << ", \"reasons\": ";
    write_string_array(js, reasons);
    js << "}}";
}

// Minimal, safe JSON-object parser for CrispasrSuitabilityRequest (no external deps).
bool skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace((unsigned char)s[i]))
        ++i;
    return i < s.size();
}

bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    if (!skip_ws(s, i) || s[i] != '"')
        return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"')
            return true;
        if (c == '\\') {
            if (i >= s.size())
                return false;
            char esc = s[i++];
            switch (esc) {
            case '"':
            case '\\':
            case '/':
                out.push_back(esc);
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            default:
                out.push_back(esc);
                break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool parse_json_value_skip(const std::string& s, size_t& i) {
    if (!skip_ws(s, i))
        return false;
    if (s[i] == '"') {
        std::string dummy;
        return parse_json_string(s, i, dummy);
    }
    if (s[i] == '{' || s[i] == '[') {
        const char open = s[i];
        const char close = (open == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        while (i < s.size()) {
            char c = s[i++];
            if (in_str) {
                if (c == '\\' && i < s.size())
                    ++i;
                else if (c == '"')
                    in_str = false;
            } else {
                if (c == '"')
                    in_str = true;
                else if (c == open)
                    ++depth;
                else if (c == close && --depth == 0)
                    return true;
            }
        }
        return false;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && !std::isspace((unsigned char)s[i]))
        ++i;
    return true;
}

} // namespace

std::string crispasr_suitability_one_json(const std::string& backend, const CrispasrSuitabilityRequest& req) {
    std::ostringstream js;
    serialize_backend_entry(js, backend, req, /*include_schema_version=*/true);
    return js.str();
}

std::string crispasr_suitability_all_json(const std::string& cache_dir_override, const std::string& accepted_license) {
    CrispasrSuitabilityRequest req;
    req.cache_dir_override = cache_dir_override;
    req.accepted_license = accepted_license;
    std::ostringstream js;
    js << "{\"schema_version\": \"" << CRISPASR_SUITABILITY_SCHEMA_V1 << "\", \"backends\": [";
    for (int i = 0; i < core_backend_caps::k_backend_caps_count; ++i) {
        if (i)
            js << ", ";
        serialize_backend_entry(js, core_backend_caps::k_backend_caps[i].name, req, /*include_schema_version=*/false);
    }
    js << "]}";
    return js.str();
}

bool crispasr_suitability_parse_request_json(const std::string& json_str, CrispasrSuitabilityRequest& out) {
    size_t i = 0;
    if (!skip_ws(json_str, i) || json_str[i] != '{')
        return false;
    ++i;
    if (!skip_ws(json_str, i))
        return false;
    if (json_str[i] == '}')
        return true;
    while (i < json_str.size()) {
        std::string key;
        if (!parse_json_string(json_str, i, key))
            return false;
        if (!skip_ws(json_str, i) || json_str[i] != ':')
            return false;
        ++i;
        if (!skip_ws(json_str, i))
            return false;

        auto parse_bool = [&](bool& dst) -> bool {
            if (json_str.compare(i, 4, "true") == 0) {
                dst = true;
                i += 4;
                return true;
            }
            if (json_str.compare(i, 5, "false") == 0) {
                dst = false;
                i += 5;
                return true;
            }
            return false;
        };
        auto parse_num = [&](double& dst) -> bool {
            char* end = nullptr;
            dst = std::strtod(json_str.c_str() + i, &end);
            if (end == json_str.c_str() + i || !std::isfinite(dst))
                return false;
            i = (size_t)(end - json_str.c_str());
            return true;
        };

        if (key == "preferred_quant" || key == "quant") {
            if (!parse_json_string(json_str, i, out.preferred_quant))
                return false;
        } else if (key == "voice") {
            if (!parse_json_string(json_str, i, out.voice))
                return false;
        } else if (key == "output_format") {
            if (!parse_json_string(json_str, i, out.output_format))
                return false;
        } else if (key == "voice_cloning") {
            if (!parse_bool(out.request_voice_cloning))
                return false;
        } else if (key == "streaming") {
            if (!parse_bool(out.request_streaming))
                return false;
        } else if (key == "word_timestamps") {
            if (!parse_bool(out.request_word_timestamps))
                return false;
        } else if (key == "beam_search") {
            if (!parse_bool(out.request_beam_search))
                return false;
        } else if (key == "tts_speed") {
            double v = 0.0;
            if (!parse_num(v))
                return false;
            out.tts_speed = v;
        } else if (key == "temperature") {
            double v = 0.0;
            if (!parse_num(v))
                return false;
            out.temperature = v;
        } else if (key == "steps") {
            double v = 0.0;
            if (!parse_num(v))
                return false;
            out.steps = (int)v;
        } else {
            if (!parse_json_value_skip(json_str, i))
                return false;
        }

        if (!skip_ws(json_str, i))
            return false;
        if (json_str[i] == ',') {
            ++i;
            continue;
        }
        if (json_str[i] == '}') {
            ++i;
            return true;
        }
        return false;
    }
    return false;
}
