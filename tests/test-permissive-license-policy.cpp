// test-permissive-license-policy.cpp — Catch2 unit tests for the permissive
// generative-audio & commercial-safe licence metadata gate (`crispasr.license_policy.v1`).

#include <catch2/catch_test_macros.hpp>

#include "core/crispasr_license_policy.h"

TEST_CASE("Permissive licence gate: fail-closed classification", "[unit][license-policy]") {
    REQUIRE(core_license::classify_license_spdx("MIT") == core_license::LicenseClass::PermissiveCommercial);
    REQUIRE(core_license::classify_license_spdx("Apache-2.0 — upstream") ==
            core_license::LicenseClass::PermissiveCommercial);
    REQUIRE(core_license::classify_license_spdx("BSD-3-Clause") == core_license::LicenseClass::PermissiveCommercial);
    REQUIRE(core_license::classify_license_spdx("CC-BY-4.0") == core_license::LicenseClass::AttributionCommercial);

    REQUIRE(core_license::classify_license_spdx("CC-BY-NC-4.0 — NON-COMMERCIAL use only") ==
            core_license::LicenseClass::RestrictedNonCommercial);
    REQUIRE(core_license::classify_license_spdx("CreativeML OpenRAIL-M") ==
            core_license::LicenseClass::OpenRailOrResearch);
    REQUIRE(core_license::classify_license_spdx("Custom Research-Only License") ==
            core_license::LicenseClass::OpenRailOrResearch);
    REQUIRE(core_license::classify_license_spdx("other — custom terms") ==
            core_license::LicenseClass::OpenRailOrResearch);

    // Fail-closed on empty or unrecognized strings.
    REQUIRE(core_license::classify_license_spdx("") == core_license::LicenseClass::Unknown);
    REQUIRE(core_license::classify_license_spdx("SomeMadeUpLicense-1.0") == core_license::LicenseClass::Unknown);
}

TEST_CASE("Permissive licence gate: refuses NC, OpenRAIL, unknown, and bundled gen-audio", "[unit][license-policy]") {
    core_license::LicenseGatePolicy pol;
    pol.commercial_only = true;
    pol.require_explicit_acceptance_for_gen = true;
    pol.accepted_gen_audio_tag = "all";

    SECTION("AudioCraft / YuE2 CC-BY-NC-4.0 refused even with acceptance") {
        core_license::ModelLicenseMetadata meta{"musicgen-small",
                                                core_license::ModelDomain::GenerativeAudio,
                                                core_license::ModelOrigin::RegistryOptional,
                                                "CC-BY-NC-4.0",
                                                "https://huggingface.co/facebook/musicgen-small",
                                                "Meta"};
        auto d = core_license::evaluate_license_gate(meta, pol);
        REQUIRE_FALSE(d.allowed());
        REQUIRE(d.status == core_license::LicenseGateStatus::RefusedNonCommercial);
    }

    SECTION("Riffusion OpenRAIL-M refused") {
        core_license::ModelLicenseMetadata meta{"riffusion-hobby",
                                                core_license::ModelDomain::GenerativeAudio,
                                                core_license::ModelOrigin::RegistryOptional,
                                                "CreativeML-OpenRAIL-M",
                                                "https://example.invalid",
                                                "Riffusion"};
        auto d = core_license::evaluate_license_gate(meta, pol);
        REQUIRE_FALSE(d.allowed());
        REQUIRE(d.status == core_license::LicenseGateStatus::RefusedOpenRailOrResearch);
    }

    SECTION("Unknown / empty user-supplied licence refused before execution") {
        core_license::ModelLicenseMetadata meta{"mystery.gguf",
                                                core_license::ModelDomain::GenerativeAudio,
                                                core_license::ModelOrigin::UserSupplied,
                                                "",
                                                "",
                                                ""};
        auto d = core_license::evaluate_license_gate(meta, pol);
        REQUIRE_FALSE(d.allowed());
        REQUIRE(d.status == core_license::LicenseGateStatus::RefusedUnknownLicense);
    }

    SECTION("Bundled generative audio is always refused") {
        core_license::ModelLicenseMetadata meta{"ace-step-1.5-turbo",
                                                core_license::ModelDomain::GenerativeAudio,
                                                core_license::ModelOrigin::Bundled,
                                                "MIT",
                                                "https://github.com/ace-step/ACE-Step",
                                                "ACE-Step MIT"};
        auto d = core_license::evaluate_license_gate(meta, pol);
        REQUIRE_FALSE(d.allowed());
        REQUIRE(d.status == core_license::LicenseGateStatus::RefusedBundledGenAudio);
    }
}

TEST_CASE("Permissive licence gate: attribution notices and independent domain gating", "[unit][license-policy]") {
    core_license::ModelLicenseMetadata magenta{"magenta-rt-2",
                                               core_license::ModelDomain::GenerativeAudio,
                                               core_license::ModelOrigin::RegistryOptional,
                                               "CC-BY-4.0",
                                               "https://huggingface.co/google/magenta-realtime",
                                               "Google Magenta RealTime (CC-BY-4.0 weights, Apache-2.0 code)"};

    SECTION("Missing attribution notice or URL is refused") {
        auto no_notice = magenta;
        no_notice.attribution_notice.clear();
        core_license::LicenseGatePolicy pol;
        pol.accepted_gen_audio_tag = "cc-by-4.0";
        auto d = core_license::evaluate_license_gate(no_notice, pol);
        REQUIRE_FALSE(d.allowed());
        REQUIRE(d.status == core_license::LicenseGateStatus::RefusedMissingNotice);
    }

    SECTION("ASR/TTS acceptance does NOT unlock GenerativeAudio") {
        core_license::LicenseGatePolicy pol;
        pol.accepted_asr_tts_tag = "all";
        pol.accepted_gen_audio_tag = "";
        auto d = core_license::evaluate_license_gate(magenta, pol);
        REQUIRE_FALSE(d.allowed());
        REQUIRE(d.status == core_license::LicenseGateStatus::RefusedAcceptanceRequired);

        pol.accepted_gen_audio_tag = "cc-by-4.0";
        auto ok = core_license::evaluate_license_gate(magenta, pol);
        REQUIRE(ok.allowed());
        REQUIRE(ok.attribution_record.find("magenta-rt-2") != std::string::npos);
        REQUIRE(ok.attribution_record.find("cc-by-4.0") != std::string::npos);
    }

    SECTION("Commercial-safe MIT ASR model passes without gen-audio acceptance") {
        core_license::ModelLicenseMetadata whisper{"whisper-tiny-en",
                                                   core_license::ModelDomain::Asr,
                                                   core_license::ModelOrigin::Bundled,
                                                   "MIT",
                                                   "https://huggingface.co/openai/whisper-tiny.en",
                                                   "OpenAI MIT"};
        core_license::LicenseGatePolicy pol;
        auto d = core_license::evaluate_license_gate(whisper, pol);
        REQUIRE(d.allowed());
        REQUIRE(d.license_class == core_license::LicenseClass::PermissiveCommercial);
    }
}
