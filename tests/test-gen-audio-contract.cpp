// test-gen-audio-contract.cpp — Catch2 unit tests for Step 3 generative-audio
// runtime contract (`crispasr.gen_audio.v1`).

#include <catch2/catch_test_macros.hpp>

#include "core/crispasr_gen_audio_contract.h"

TEST_CASE("GenAudio contract: preflight enforces licence, duration, memory, cancellation, and provenance",
          "[unit][gen-audio]") {
    core_license::ModelLicenseMetadata ace_meta{
        "acestep-v15-turbo",
        core_license::ModelDomain::GenerativeAudio,
        core_license::ModelOrigin::RegistryOptional,
        "MIT",
        "https://huggingface.co/ACE-Music/Ace-Step1.5",
        "ACE Studio & StepFun (MIT)",
    };
    core_license::LicenseGatePolicy pol;
    pol.commercial_only = true;
    pol.require_explicit_acceptance_for_gen = true;
    pol.accepted_gen_audio_tag = "mit";

    core_gen_audio::GenAudioRequest req;
    req.prompt = "calm acoustic guitar underscore, 90 bpm";
    req.duration_s = 12.0;
    req.seed = 12345;
    req.sample_rate = 48000;
    req.channels = 2;
    req.steps = 8;
    req.estimated_peak_bytes = 2ull * 1024ull * 1024ull * 1024ull;

    SECTION("Valid ACE-Step 1.5 Turbo request passes preflight") {
        auto r = core_gen_audio::preflight_gen_audio(ace_meta, pol, req);
        REQUIRE(r.allowed());
        REQUIRE(r.effective_seed == 12345);
        REQUIRE(r.expected_samples_per_channel == 12ull * 48000ull);
        REQUIRE(core_gen_audio::compute_latent_frames(12.0, 48000, 1920) == 300);
    }

    SECTION("Zero seed resolves deterministically from prompt") {
        auto r0 = req;
        r0.seed = 0;
        auto a = core_gen_audio::preflight_gen_audio(ace_meta, pol, r0);
        auto b = core_gen_audio::preflight_gen_audio(ace_meta, pol, r0);
        REQUIRE(a.allowed());
        REQUIRE(a.effective_seed != 0);
        REQUIRE(a.effective_seed == b.effective_seed);
    }

    SECTION("Independent licence gate blocks unaccepted or NC models") {
        auto no_acc = pol;
        no_acc.accepted_asr_tts_tag = "all";
        no_acc.accepted_gen_audio_tag = "";
        auto r1 = core_gen_audio::preflight_gen_audio(ace_meta, no_acc, req);
        REQUIRE_FALSE(r1.allowed());
        REQUIRE(r1.status == core_gen_audio::GenAudioStatus::RefusedLicense);

        auto nc_meta = ace_meta;
        nc_meta.spdx_or_raw_license = "CC-BY-NC-4.0";
        auto r2 = core_gen_audio::preflight_gen_audio(nc_meta, pol, req);
        REQUIRE_FALSE(r2.allowed());
        REQUIRE(r2.status == core_gen_audio::GenAudioStatus::RefusedLicense);
    }

    SECTION("Duration bounds, memory budget, cancellation, and provenance floor enforced") {
        auto bad_dur = req;
        bad_dur.duration_s = 600.0;
        REQUIRE(core_gen_audio::preflight_gen_audio(ace_meta, pol, bad_dur).status ==
                core_gen_audio::GenAudioStatus::InvalidDuration);

        auto oom = req;
        oom.estimated_peak_bytes = 16ull * 1024ull * 1024ull * 1024ull;
        REQUIRE(core_gen_audio::preflight_gen_audio(ace_meta, pol, oom).status ==
                core_gen_audio::GenAudioStatus::MemoryBudgetExceeded);

        auto r_can = core_gen_audio::preflight_gen_audio(ace_meta, pol, req, {}, []() { return true; });
        REQUIRE(r_can.status == core_gen_audio::GenAudioStatus::Cancelled);

        auto unmarked = req;
        unmarked.require_watermark = false;
        unmarked.require_c2pa = false;
        REQUIRE(core_gen_audio::preflight_gen_audio(ace_meta, pol, unmarked).status ==
                core_gen_audio::GenAudioStatus::MissingProvenance);

        core_gen_audio::GenAudioProvenanceReceipt rec;
        REQUIRE_FALSE(core_gen_audio::verify_provenance_floor(rec));
        rec.watermark_applied = true;
        REQUIRE(core_gen_audio::verify_provenance_floor(rec));
    }
}
