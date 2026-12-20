// Pure unit tests for CRVS01: Versioned engine and model-bundle suitability contract.
// No model downloads, no GPU context creation, no network calls.

#include "crispasr_suitability.h"

#include "core/backend_caps_table.h"
#include "crispasr_model_registry.h"

#include <catch2/catch_test_macros.hpp>
#include "json.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct TempCacheDir {
    fs::path path;
    explicit TempCacheDir(const std::string& tag) {
        path = fs::temp_directory_path() / ("crispasr-crvs01-secretpath-" + tag);
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempCacheDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    void write_valid_file(const std::string& filename, bool is_gguf = true) const {
        std::ofstream f(path / filename, std::ios::binary);
        if (is_gguf)
            f.write("GGUF\x03\x00\x00\x00\x00\x00\x00\x00", 12);
        else
            f.write("BINARY_PAYLOAD_OK", 17);
    }
    void write_empty_file(const std::string& filename) const { std::ofstream f(path / filename, std::ios::binary); }
    void write_corrupt_gguf(const std::string& filename) const {
        std::ofstream f(path / filename, std::ios::binary);
        f.write("NOPE1234", 8);
    }
};

std::string find_restricted_multifile_backend() {
    for (int i = 0; i < core_backend_caps::k_backend_caps_count; ++i) {
        const std::string name = core_backend_caps::k_backend_caps[i].name;
        CrispasrRegistryBundle b;
        if (crispasr_registry_default_bundle(name, b) && b.requires_license_acceptance && b.artifacts.size() >= 2)
            return name;
    }
    return "";
}

} // namespace

TEST_CASE("CRVS01 deterministic schema snapshot and zero local path leakage", "[unit][crvs01]") {
    TempCacheDir cache("snapshot");
    const std::string j1 = crispasr_suitability_all_json(cache.path.string(), "");
    const std::string j2 = crispasr_suitability_all_json(cache.path.string(), "");
    REQUIRE(j1 == j2);

    // Must never leak the local cache directory path into serialized output.
    CHECK(j1.find("crispasr-crvs01-secretpath") == std::string::npos);
    CHECK(j1.find(cache.path.string()) == std::string::npos);

    const json parsed = json::parse(j1);
    REQUIRE(parsed.at("schema_version") == CRISPASR_SUITABILITY_SCHEMA_V1);
    REQUIRE(parsed.at("backends").is_array());
    REQUIRE(parsed.at("backends").size() == (size_t)core_backend_caps::k_backend_caps_count);
}

TEST_CASE("CRVS01 parity with registry and capability flags for Whisper, Parakeet, Kokoro, Qwen3-TTS",
          "[unit][crvs01]") {
    TempCacheDir cache("parity");
    const std::vector<std::string> targets = {"whisper", "parakeet", "kokoro", "qwen3-tts"};
    for (const auto& name : targets) {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        const json doc = json::parse(crispasr_suitability_one_json(name, req));
        CHECK(doc.at("schema_version") == CRISPASR_SUITABILITY_SCHEMA_V1);
        CHECK(doc.at("backend") == name);
        CHECK(doc.at("declaration").at("known") == true);

        // Verify parity with backend_caps_table.h bitmask.
        uint32_t expected_bits = 0;
        bool found_cap = false;
        for (int i = 0; i < core_backend_caps::k_backend_caps_count; ++i) {
            if (name == core_backend_caps::k_backend_caps[i].name) {
                expected_bits = core_backend_caps::k_backend_caps[i].bits;
                found_cap = true;
                break;
            }
        }
        REQUIRE(found_cap);
        CHECK(doc.at("declaration").at("caps_bitmask").get<uint32_t>() == expected_bits);

        // Verify parity with crispasr_registry_default_bundle.
        CrispasrRegistryBundle bundle;
        const bool reg = crispasr_registry_default_bundle(name, bundle);
        CHECK(doc.at("declaration").at("bundle").at("registered") == reg);
        if (reg) {
            CHECK(doc.at("declaration").at("bundle").at("artifacts").size() == bundle.artifacts.size());
            CHECK(doc.at("declaration").at("bundle").at("license").at("requires_acceptance") ==
                  bundle.requires_license_acceptance);
        }
        // Unknown values must be null, never 0.
        CHECK(doc.at("declaration").at("languages").at("known_count").is_null());
    }

    // Specific capability semantics check.
    CrispasrSuitabilityRequest req;
    req.cache_dir_override = cache.path.string();
    const json kokoro = json::parse(crispasr_suitability_one_json("kokoro", req));
    CHECK(kokoro.at("declaration").at("controls").at("tts_speed").at("supported") == true);
    CHECK(kokoro.at("declaration").at("audio_format").at("native_sample_rate_hz") == 24000);

    const json qwen3 = json::parse(crispasr_suitability_one_json("qwen3-tts", req));
    CHECK(qwen3.at("declaration").at("controls").at("voice_cloning").at("supported") == true);
    CHECK(qwen3.at("declaration").at("streaming").at("supported") == true);
}

TEST_CASE("CRVS01 restricted multi-file model requires explicit license acceptance and detects missing companions",
          "[unit][crvs01]") {
    const std::string restricted_backend = find_restricted_multifile_backend();
    REQUIRE_FALSE(restricted_backend.empty());

    CrispasrRegistryBundle bundle;
    REQUIRE(crispasr_registry_default_bundle(restricted_backend, bundle));
    REQUIRE(bundle.requires_license_acceptance);
    REQUIRE(bundle.artifacts.size() >= 2);

    TempCacheDir cache("restricted");

    // 1. Empty cache, no license acceptance -> license_required, can_download == false.
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        req.accepted_license = "none-matching";
        const json doc = json::parse(crispasr_suitability_one_json(restricted_backend, req));
        CHECK(doc.at("declaration").at("bundle").at("license").at("restricted") == true);
        CHECK(doc.at("declaration").at("bundle").at("license").at("verified_state") == "verified_restricted");
        CHECK(doc.at("readiness").at("status") == "license_required");
        CHECK(doc.at("readiness").at("can_download") == false);
        CHECK(doc.at("readiness").at("can_run_offline") == false);
        CHECK(doc.at("readiness").at("license_accepted") == false);
    }

    // 2. Explicit license acceptance with missing assets -> missing_assets, can_download == true.
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        req.accepted_license = crispasr_license_tag(bundle.license);
        const json doc = json::parse(crispasr_suitability_one_json(restricted_backend, req));
        CHECK(doc.at("readiness").at("license_accepted") == true);
        CHECK(doc.at("readiness").at("status") == "missing_assets");
        CHECK(doc.at("readiness").at("missing_companions").size() == bundle.artifacts.size() - 1);
    }

    // 3. Install primary only -> missing companion still detected.
    const auto is_gguf = [](const std::string& fn) { return fn.size() >= 5 && fn.substr(fn.size() - 5) == ".gguf"; };
    cache.write_valid_file(bundle.artifacts[0].filename, is_gguf(bundle.artifacts[0].filename));
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        req.accepted_license = crispasr_license_tag(bundle.license);
        const json doc = json::parse(crispasr_suitability_one_json(restricted_backend, req));
        CHECK(doc.at("readiness").at("status") == "missing_assets");
        CHECK(doc.at("readiness").at("installed_assets").size() == 1);
        CHECK(doc.at("readiness").at("missing_companions").size() == bundle.artifacts.size() - 1);
    }

    // 4. Install all companions -> ready.
    for (size_t i = 1; i < bundle.artifacts.size(); ++i)
        cache.write_valid_file(bundle.artifacts[i].filename, is_gguf(bundle.artifacts[i].filename));
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        const json doc = json::parse(crispasr_suitability_one_json(restricted_backend, req));
        CHECK(doc.at("readiness").at("status") == "ready");
        CHECK(doc.at("readiness").at("can_run_offline") == true);
        CHECK(doc.at("readiness").at("missing_assets").empty());
        CHECK(doc.at("readiness").at("missing_companions").empty());
    }
}

TEST_CASE("CRVS01 malformed bundle detection (empty file and invalid GGUF header)", "[unit][crvs01]") {
    TempCacheDir cache("malformed");
    CrispasrRegistryBundle kokoro_bundle;
    REQUIRE(crispasr_registry_default_bundle("kokoro", kokoro_bundle));
    REQUIRE_FALSE(kokoro_bundle.artifacts.empty());

    // 1. Corrupt GGUF header on primary.
    cache.write_corrupt_gguf(kokoro_bundle.artifacts[0].filename);
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        const json doc = json::parse(crispasr_suitability_one_json("kokoro", req));
        CHECK(doc.at("readiness").at("status") == "malformed_bundle");
        CHECK(doc.at("readiness").at("can_run_offline") == false);
        CHECK(doc.at("readiness").at("malformed_assets").size() == 1);
    }

    // 2. Empty (0-byte) primary file.
    cache.write_empty_file(kokoro_bundle.artifacts[0].filename);
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        const json doc = json::parse(crispasr_suitability_one_json("kokoro", req));
        CHECK(doc.at("readiness").at("status") == "malformed_bundle");
        CHECK(doc.at("readiness").at("malformed_assets").size() == 1);
    }
}

TEST_CASE("CRVS01 unsupported controls, output format, and unknown backend handling", "[unit][crvs01]") {
    TempCacheDir cache("controls");

    // Whisper does not support voice_cloning, steps, voice, or wav audio output.
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        req.request_voice_cloning = true;
        req.steps = 16;
        req.voice = "af_heart";
        req.output_format = "wav";
        const json doc = json::parse(crispasr_suitability_one_json("whisper", req));
        CHECK(doc.at("readiness").at("status") == "unsupported");
        const auto reasons = doc.at("readiness").at("reasons").get<std::vector<std::string>>();
        CHECK(std::find(reasons.begin(), reasons.end(), "unsupported_control:voice_cloning") != reasons.end());
        CHECK(std::find(reasons.begin(), reasons.end(), "unsupported_control:steps") != reasons.end());
        CHECK(std::find(reasons.begin(), reasons.end(), "unsupported_control:voice") != reasons.end());
        CHECK(std::find(reasons.begin(), reasons.end(), "unsupported_output_format:wav") != reasons.end());
    }

    // Request JSON parser round-trip.
    {
        CrispasrSuitabilityRequest parsed_req;
        REQUIRE(crispasr_suitability_parse_request_json(
            R"({"voice_cloning":true,"steps":8,"tts_speed":1.25,"output_format":"wav"})", parsed_req));
        CHECK(parsed_req.request_voice_cloning == true);
        CHECK(parsed_req.steps == 8);
        CHECK(parsed_req.tts_speed == 1.25);
        CHECK(parsed_req.output_format == "wav");
        CHECK_FALSE(crispasr_suitability_parse_request_json("{bad json", parsed_req));
    }

    // Unknown backend returns unsupported + null unknown fields (never 0).
    {
        CrispasrSuitabilityRequest req;
        req.cache_dir_override = cache.path.string();
        const json doc = json::parse(crispasr_suitability_one_json("totally-unknown-backend-xyz", req));
        CHECK(doc.at("declaration").at("known") == false);
        CHECK(doc.at("declaration").at("audio_format").at("native_sample_rate_hz").is_null());
        CHECK(doc.at("declaration").at("bundle").at("expected_bytes").is_null());
        CHECK(doc.at("readiness").at("status") == "unsupported");
    }
}
