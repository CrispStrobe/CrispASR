// test-crvs06-mcp-contract.cpp — Catch2 unit tests for CRVS06 native
// local-service and agent integration contract (`crispasr.mcp.v1`).

#include <catch2/catch_test_macros.hpp>

#include "core/crispasr_mcp_contract.h"

#include <string>

TEST_CASE("CRVS06: client/agent boundary policy and tool discovery", "[unit][crvs06]") {
    REQUIRE_FALSE(core_mcp::kAgentBoundaryPolicy.engine_activates_microphone);
    REQUIRE_FALSE(core_mcp::kAgentBoundaryPolicy.engine_reads_clipboard);
    REQUIRE_FALSE(core_mcp::kAgentBoundaryPolicy.engine_injects_keyboard);
    REQUIRE_FALSE(core_mcp::kAgentBoundaryPolicy.automatic_cloud_delegation);
    REQUIRE_FALSE(core_mcp::kAgentBoundaryPolicy.infer_privileged_file_access);

    const auto tools = core_mcp::list_native_tools();
    REQUIRE(tools.size() == 3);
    REQUIRE(tools[0].name == "crispasr_transcribe_file");
    REQUIRE(tools[1].name == "crispasr_synthesize_text");
    REQUIRE(tools[2].name == "crispasr_translate_file");
    for (const auto& t : tools) {
        REQUIRE(t.requires_model);
        REQUIRE(t.supports_cancellation);
        REQUIRE(t.max_payload_bytes > 0);
    }
}

TEST_CASE("CRVS06: loopback-first and untrusted remote rejection", "[unit][crvs06]") {
    SECTION("Loopback hosts are allowed without remote opt-in") {
        for (const char* host : {"127.0.0.1", "localhost", "::1", "[::1]"}) {
            core_mcp::ServiceEndpointPolicy ep;
            ep.bind_host = host;
            const auto r = core_mcp::validate_service_endpoint(ep, false);
            REQUIRE(r.allowed);
            REQUIRE(r.is_loopback);
        }
    }

    SECTION("Remote host rejected without opt-in, TLS, or auth") {
        core_mcp::ServiceEndpointPolicy ep;
        ep.bind_host = "0.0.0.0";
        REQUIRE_FALSE(core_mcp::validate_service_endpoint(ep, false).allowed);

        ep.allow_remote_opt_in = true;
        REQUIRE_FALSE(core_mcp::validate_service_endpoint(ep, true).allowed); // no TLS

        ep.tls_enabled = true;
        REQUIRE_FALSE(core_mcp::validate_service_endpoint(ep, true).allowed); // auth not configured

        ep.auth_configured = true;
        REQUIRE_FALSE(core_mcp::validate_service_endpoint(ep, false).allowed); // request unauthenticated
        REQUIRE(core_mcp::validate_service_endpoint(ep, true).allowed);        // all three satisfied
    }
}

TEST_CASE("CRVS06: preflight, flags, consent, bounds, cancellation, and reconciliation", "[unit][crvs06]") {
    core_mcp::ServiceEndpointPolicy local_ep;
    core_mcp::McpPreflightInfo ok_pre{true, true, true};

    core_mcp::McpToolCallRequest base_req;
    base_req.tool_name = "crispasr_transcribe_file";
    base_req.model_id = "whisper-tiny-en";
    base_req.payload_bytes = 256;

    SECTION("Valid local request succeeds") {
        const auto r = core_mcp::evaluate_tool_call(local_ep, false, base_req, ok_pre);
        REQUIRE(r.status == core_mcp::McpStatus::Ok);
        REQUIRE(r.jsonrpc_error_code == 0);
        REQUIRE(r.is_final);
    }

    SECTION("Missing model, unsupported flag, and unsupported capability fail truthfully") {
        core_mcp::McpPreflightInfo missing{false, true, true};
        const auto r_missing = core_mcp::evaluate_tool_call(local_ep, false, base_req, missing);
        REQUIRE(r_missing.status == core_mcp::McpStatus::MissingModel);
        REQUIRE(r_missing.jsonrpc_error_code == -32002);

        auto bad_flag = base_req;
        bad_flag.unsupported_flags = {"--fake-flag"};
        const auto r_flag = core_mcp::evaluate_tool_call(local_ep, false, bad_flag, ok_pre);
        REQUIRE(r_flag.status == core_mcp::McpStatus::UnsupportedCapability);

        core_mcp::McpPreflightInfo no_cap{true, true, false};
        const auto r_cap = core_mcp::evaluate_tool_call(local_ep, false, base_req, no_cap);
        REQUIRE(r_cap.status == core_mcp::McpStatus::UnsupportedCapability);
    }

    SECTION("Voice cloning requires explicit consent and payload is bounded") {
        auto clone_req = base_req;
        clone_req.tool_name = "crispasr_synthesize_text";
        clone_req.uses_voice_cloning = true;
        clone_req.i_have_rights = false;
        const auto r_no_rights = core_mcp::evaluate_tool_call(local_ep, false, clone_req, ok_pre);
        REQUIRE(r_no_rights.status == core_mcp::McpStatus::ConsentRequired);

        clone_req.i_have_rights = true;
        REQUIRE(core_mcp::evaluate_tool_call(local_ep, false, clone_req, ok_pre).status == core_mcp::McpStatus::Ok);

        clone_req.payload_bytes = 1024 * 1024;
        REQUIRE(core_mcp::evaluate_tool_call(local_ep, false, clone_req, ok_pre).status ==
                core_mcp::McpStatus::PayloadTooLarge);
    }

    SECTION("Cancellation and untrusted remote request are rejected") {
        auto cancel_req = base_req;
        cancel_req.cancelled = true;
        const auto r_cancel = core_mcp::evaluate_tool_call(local_ep, false, cancel_req, ok_pre);
        REQUIRE(r_cancel.status == core_mcp::McpStatus::Cancelled);
        REQUIRE(r_cancel.jsonrpc_error_code == -32800);

        core_mcp::ServiceEndpointPolicy remote_ep;
        remote_ep.bind_host = "192.168.1.50";
        const auto r_remote = core_mcp::evaluate_tool_call(remote_ep, false, base_req, ok_pre);
        REQUIRE(r_remote.status == core_mcp::McpStatus::UntrustedRemote);
        REQUIRE(r_remote.safe_message.find("192.168.1.50") == std::string::npos); // no path/host leakage
    }

    SECTION("Stream preview vs final reconciliation never claims premature final") {
        auto preview_req = base_req;
        preview_req.stream_preview_only = true;
        const auto r_prev = core_mcp::evaluate_tool_call(local_ep, false, preview_req, ok_pre);
        REQUIRE(r_prev.status == core_mcp::McpStatus::Ok);
        REQUIRE_FALSE(r_prev.is_final);

        core_mcp::StreamReconciliation sr;
        sr.on_preview("hello wor");
        REQUIRE_FALSE(sr.has_final);
        REQUIRE(sr.effective_text() == "hello wor");
        sr.on_final("Hello, world.");
        REQUIRE(sr.has_final);
        REQUIRE(sr.effective_text() == "Hello, world.");
        sr.on_preview("stale preview ignored");
        REQUIRE(sr.effective_text() == "Hello, world.");
    }
}
