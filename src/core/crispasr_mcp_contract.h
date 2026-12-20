// core/crispasr_mcp_contract.h — CRVS06 native local-service and agent
// integration contract (`crispasr.mcp.v1`).
//
// Zero external dependencies beyond C++17 standard headers.
// Preserves all existing CLI, C ABI, HTTP OpenAI-compatible, and WS routes.
// Enforces:
//   - Loopback-first service policy; explicit opt-in + auth + TLS required for remote
//   - Client/editor owns microphone, clipboard, keyboard, and file picking
//   - No credential, path, or user-content logging in error messages
//   - Model/license/capability preflight, bounded payloads, cancellation, and
//     explicit voice-cloning consent enforcement

#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace core_mcp {

inline constexpr const char* kMcpContractVersion = "crispasr.mcp.v1";
inline constexpr const char* kMcpProtocolVersion = "2024-11-05";

// Hard client/agent boundary: the local inference engine never captures
// client microphone, clipboard, or keyboard, and never infers privileged
// filesystem access from agent tool calls.
struct AgentBoundaryPolicy {
    bool engine_activates_microphone = false;
    bool engine_reads_clipboard = false;
    bool engine_injects_keyboard = false;
    bool automatic_cloud_delegation = false;
    bool infer_privileged_file_access = false;
};

inline constexpr AgentBoundaryPolicy kAgentBoundaryPolicy{};

// Loopback-first endpoint policy. Remote access is denied unless ALL three
// conditions hold: explicit opt-in, non-empty auth token, and protected TLS.
struct ServiceEndpointPolicy {
    std::string bind_host = "127.0.0.1";
    bool allow_remote_opt_in = false;
    bool tls_enabled = false;
    bool auth_configured = false;
};

struct EndpointCheckResult {
    bool allowed = false;
    bool is_loopback = false;
    std::string reason; // safe for logs: never includes tokens or paths
};

inline bool is_loopback_host(const std::string& host) {
    std::string lo;
    lo.reserve(host.size());
    for (char c : host)
        lo.push_back((char)std::tolower((unsigned char)c));
    return lo == "127.0.0.1" || lo == "localhost" || lo == "::1" || lo == "[::1]";
}

inline EndpointCheckResult validate_service_endpoint(const ServiceEndpointPolicy& policy, bool request_authenticated) {
    EndpointCheckResult r;
    r.is_loopback = is_loopback_host(policy.bind_host);
    if (r.is_loopback) {
        r.allowed = true;
        r.reason = "loopback endpoint allowed";
        return r;
    }
    if (!policy.allow_remote_opt_in) {
        r.allowed = false;
        r.reason = "remote access denied: explicit remote opt-in required";
        return r;
    }
    if (!policy.tls_enabled) {
        r.allowed = false;
        r.reason = "remote access denied: protected transport (TLS) required";
        return r;
    }
    if (!policy.auth_configured || !request_authenticated) {
        r.allowed = false;
        r.reason = "remote access denied: valid authentication required";
        return r;
    }
    r.allowed = true;
    r.reason = "authenticated remote TLS endpoint allowed";
    return r;
}

struct McpToolDescriptor {
    std::string name;
    std::string description;
    bool requires_model = true;
    bool supports_cancellation = true;
    size_t max_payload_bytes = 64 * 1024;
};

inline std::vector<McpToolDescriptor> list_native_tools() {
    return {
        {"crispasr_transcribe_file",
         "Transcribe a client-provided local audio file with an installed CrispASR backend.", true, true, 64 * 1024},
        {"crispasr_synthesize_text",
         "Synthesize bounded text with an installed CrispASR TTS backend (consent required for voice cloning).", true,
         true, 16 * 1024},
        {"crispasr_translate_file",
         "Translate speech from a client-provided audio file when supported by the selected model.", true, true,
         64 * 1024},
    };
}

enum class McpStatus {
    Ok = 0,
    UnknownTool = 1,
    MissingModel = 2,
    UnsupportedCapability = 3,
    LicenseNotAccepted = 4,
    ConsentRequired = 5,
    PayloadTooLarge = 6,
    UntrustedRemote = 7,
    Cancelled = 8,
    InvalidRequest = 9,
};

struct McpPreflightInfo {
    bool model_available = false;
    bool license_accepted = true;
    bool capability_supported = true;
};

struct McpToolCallRequest {
    std::string tool_name;
    std::string model_id;
    size_t payload_bytes = 0;
    bool uses_voice_cloning = false;
    bool i_have_rights = false;
    bool cancelled = false;
    bool stream_preview_only = false;
    std::vector<std::string> unsupported_flags;
};

struct McpToolCallResult {
    McpStatus status = McpStatus::Ok;
    int jsonrpc_error_code = 0; // 0 on success
    bool is_final = true;       // false when stream preview only (never claims final)
    std::string safe_message;   // guaranteed free of credentials, paths, or raw user text
};

// Reconcile streaming preview vs final result honestly: a preview-only output
// must never be marked final, and a final result replaces prior preview state.
struct StreamReconciliation {
    std::string preview_text;
    std::string final_text;
    bool has_final = false;

    void on_preview(const std::string& partial) {
        if (!has_final)
            preview_text = partial;
    }

    void on_final(const std::string& definitive) {
        final_text = definitive;
        preview_text.clear();
        has_final = true;
    }

    std::string effective_text() const { return has_final ? final_text : preview_text; }
};

inline McpToolCallResult evaluate_tool_call(const ServiceEndpointPolicy& endpoint, bool request_authenticated,
                                            const McpToolCallRequest& req, const McpPreflightInfo& preflight) {
    McpToolCallResult res;

    // 1. Endpoint trust gate (loopback-first, remote opt-in + TLS + auth).
    const auto ep = validate_service_endpoint(endpoint, request_authenticated);
    if (!ep.allowed) {
        res.status = McpStatus::UntrustedRemote;
        res.jsonrpc_error_code = -32001;
        res.safe_message = ep.reason;
        return res;
    }

    // 2. Cancellation gate.
    if (req.cancelled) {
        res.status = McpStatus::Cancelled;
        res.jsonrpc_error_code = -32800;
        res.safe_message = "request cancelled by client";
        return res;
    }

    // 3. Tool discovery lookup.
    const auto tools = list_native_tools();
    const McpToolDescriptor* found = nullptr;
    for (const auto& t : tools) {
        if (t.name == req.tool_name) {
            found = &t;
            break;
        }
    }
    if (!found) {
        res.status = McpStatus::UnknownTool;
        res.jsonrpc_error_code = -32601;
        res.safe_message = "unknown tool requested";
        return res;
    }

    // 4. Bounded payload check.
    if (req.payload_bytes == 0) {
        res.status = McpStatus::InvalidRequest;
        res.jsonrpc_error_code = -32602;
        res.safe_message = "empty request payload";
        return res;
    }
    if (req.payload_bytes > found->max_payload_bytes) {
        res.status = McpStatus::PayloadTooLarge;
        res.jsonrpc_error_code = -32602;
        res.safe_message = "request payload exceeds tool safety limit";
        return res;
    }

    // 5. Unsupported flag check.
    if (!req.unsupported_flags.empty()) {
        res.status = McpStatus::UnsupportedCapability;
        res.jsonrpc_error_code = -32602;
        res.safe_message = "one or more requested flags are unsupported by this backend";
        return res;
    }

    // 6. Voice-cloning consent gate (never bypassed by agent tool calls).
    if (req.uses_voice_cloning && !req.i_have_rights) {
        res.status = McpStatus::ConsentRequired;
        res.jsonrpc_error_code = -32003;
        res.safe_message = "voice cloning requires explicit consent attestation";
        return res;
    }

    // 7. Model / license / capability preflight.
    if (found->requires_model && (req.model_id.empty() || !preflight.model_available)) {
        res.status = McpStatus::MissingModel;
        res.jsonrpc_error_code = -32002;
        res.safe_message = "requested model is not installed or unavailable";
        return res;
    }
    if (!preflight.license_accepted) {
        res.status = McpStatus::LicenseNotAccepted;
        res.jsonrpc_error_code = -32004;
        res.safe_message = "model license acceptance required before execution";
        return res;
    }
    if (!preflight.capability_supported) {
        res.status = McpStatus::UnsupportedCapability;
        res.jsonrpc_error_code = -32005;
        res.safe_message = "selected model does not support the requested capability";
        return res;
    }

    res.status = McpStatus::Ok;
    res.jsonrpc_error_code = 0;
    res.is_final = !req.stream_preview_only;
    res.safe_message = res.is_final ? "ok" : "preview";
    return res;
}

} // namespace core_mcp
