// CRVS02: Runtime/device truth and per-request resource telemetry
// (`crispasr.telemetry.v1`).
#include "core/crispasr_runtime_telemetry.h"

#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <string>

using namespace core_telemetry;

TEST_CASE("CRVS02: overlapping requests stay isolated and guard idle model unload", "[unit][crvs02]") {
    RequestTelemetryRegistry reg(8);
    CHECK(reg.can_safely_release_idle_resident());

    DeviceTruth metal_dev;
    metal_dev.selected_device = "metal";
    metal_dev.executed_device = "metal";
    metal_dev.gpu_compute_witness = true;

    DeviceTruth cpu_fallback_dev;
    cpu_fallback_dev.selected_device = "vulkan";
    cpu_fallback_dev.executed_device = "cpu";
    cpu_fallback_dev.gpu_compute_witness = false;
    cpu_fallback_dev.cpu_fallback = true;
    cpu_fallback_dev.fallback_reason = "device_unavailable";

    REQUIRE(reg.begin_request("req-1", 0, metal_dev, /*warm_start=*/false, /*model_resident=*/true));
    REQUIRE(reg.begin_request("req-2", 1, cpu_fallback_dev, /*warm_start=*/true, /*model_resident=*/true));
    CHECK(reg.active_count() == 2);
    CHECK_FALSE(reg.can_safely_release_idle_resident());

    REQUIRE(reg.update_progress("req-1", RequestPhase::Load, 10, 42.5));
    REQUIRE(reg.update_progress("req-1", RequestPhase::Inference, 60, 120.0));
    REQUIRE(reg.update_progress("req-2", RequestPhase::Preprocess, 25, 5.0));

    RequestSnapshot s1, s2;
    REQUIRE(reg.get_request("req-1", s1));
    REQUIRE(reg.get_request("req-2", s2));
    CHECK(s1.progress_pct == 60);
    CHECK(s1.phase == RequestPhase::Inference);
    CHECK(std::fabs(s1.durations.load_ms - 42.5) < 1e-6);
    CHECK(std::fabs(s1.durations.inference_ms - 120.0) < 1e-6);
    CHECK(s1.device.is_accelerated());

    CHECK(s2.progress_pct == 25);
    CHECK(s2.phase == RequestPhase::Preprocess);
    CHECK(s2.warm_start);
    CHECK_FALSE(s2.device.is_accelerated());
    CHECK(s2.device.cpu_fallback);
    CHECK(s2.device.fallback_reason == "device_unavailable");

    // Finish both -> idle unload becomes safe again.
    REQUIRE(reg.finish_request("req-1", RequestPhase::Completed));
    CHECK_FALSE(reg.can_safely_release_idle_resident());
    REQUIRE(reg.finish_request("req-2", RequestPhase::Completed));
    CHECK(reg.active_count() == 0);
    CHECK(reg.can_safely_release_idle_resident());
}

TEST_CASE("CRVS02: GPU acceleration requires compute witness and cancellation suppresses late results",
          "[unit][crvs02]") {
    DeviceTruth unwitnessed;
    unwitnessed.selected_device = "cuda";
    unwitnessed.executed_device = "cuda";
    unwitnessed.gpu_compute_witness = false; // no compute witness -> MUST NOT claim accelerated
    CHECK_FALSE(unwitnessed.is_accelerated());

    RequestTelemetryRegistry reg(4);
    REQUIRE(reg.begin_request("req-cancel", 0, unwitnessed, true, true));
    REQUIRE(reg.update_progress("req-cancel", RequestPhase::Inference, 40, 15.0));
    REQUIRE(reg.finish_request("req-cancel", RequestPhase::Cancelled, "client_abort"));

    // Late worker updates after cancellation must be rejected.
    CHECK_FALSE(reg.update_progress("req-cancel", RequestPhase::Finalize, 99, 1.0));
    CHECK_FALSE(reg.finish_request("req-cancel", RequestPhase::Completed));

    RequestSnapshot snap;
    REQUIRE(reg.get_request("req-cancel", snap));
    CHECK(snap.phase == RequestPhase::Cancelled);
    CHECK(snap.progress_pct == 40);
    CHECK(snap.terminal_reason == "client_abort");
}

TEST_CASE("CRVS02: bounded retention and privacy-preserving performance history", "[unit][crvs02]") {
    RequestTelemetryRegistry reg(3);
    DeviceTruth dev;
    for (int i = 0; i < 6; ++i) {
        const std::string id = "r" + std::to_string(i);
        REQUIRE(reg.begin_request(id, 0, dev, true, true));
        REQUIRE(reg.finish_request(id, RequestPhase::Completed));
    }
    CHECK(reg.list_snapshots().size() == 3);

    PerfHistoryStore hist(2);
    // Reject local paths or secret-like strings with slashes/colons/spaces.
    PerfHistoryEntry bad;
    bad.model_hash = "/Users/alice/secret-model.gguf";
    bad.quant = "Q8_0";
    bad.hardware_tag = "apple-m2";
    bad.build_tag = "v0.8.61";
    CHECK_FALSE(hist.record(bad));

    PerfHistoryEntry ok1{"sha256-abc123", "Q8_0", "apple-m2", "v0.8.61",           false,
                         210.0,           0.08,   450000000,  MetricKind::Measured};
    PerfHistoryEntry ok2{"sha256-def456",     "Q4_K", "apple-m2", "v0.8.61", true, 4.0, 0.05, 300000000,
                         MetricKind::Measured};
    PerfHistoryEntry ok3{"sha256-ghi789",      "F16", "apple-m2", "v0.8.61", true, 5.0, 0.06, 600000000,
                         MetricKind::Estimated};
    CHECK(hist.record(ok1));
    CHECK(hist.record(ok2));
    CHECK(hist.record(ok3));
    CHECK(hist.size() == 2); // bounded FIFO eviction

    const std::string json = build_telemetry_json(reg, &hist);
    CHECK(json.find("\"schema_version\": \"crispasr.telemetry.v1\"") != std::string::npos);
    CHECK(json.find("\"can_release_idle_resident\": true") != std::string::npos);
    CHECK(json.find("\"history_count\": 2") != std::string::npos);
}
