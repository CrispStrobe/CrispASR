// core/crispasr_runtime_telemetry.h — CRVS02 runtime/device truth and
// per-request resource telemetry (`crispasr.telemetry.v1`).
//
// Zero external dependencies beyond C++17 standard headers and core/utf8.h.
// Provides:
//   1. `RequestTelemetryRegistry`: thread-safe per-request progress, phase
//      durations (load, preprocess, inference, postprocess, finalize),
//      selected vs actually executed device truth, explicit GPU compute witness,
//      cancellation/late-result isolation, idle-only safe unload guard, and
//      bounded retention.
//   2. `PerfHistoryStore`: privacy-preserving, bounded local performance
//      history keyed strictly by opaque metadata (model_hash, quant, hardware,
//      build) — never retaining audio, text, references, secrets, or paths.
//   3. Deterministic JSON serializers for `GET /progress?request_id=...` and
//      `GET /v1/telemetry`.

#pragma once

#include "utf8.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace core_telemetry {

inline constexpr const char* kTelemetrySchemaVersion = "crispasr.telemetry.v1";

enum class RequestPhase {
    Queued = 0,
    Load = 1,
    Preprocess = 2,
    Inference = 3,
    Postprocess = 4,
    Finalize = 5,
    Completed = 6,
    Cancelled = 7,
    Failed = 8,
};

enum class MetricKind {
    Unknown = 0,
    Estimated = 1,
    Measured = 2,
};

inline const char* request_phase_str(RequestPhase p) {
    switch (p) {
    case RequestPhase::Queued:
        return "queued";
    case RequestPhase::Load:
        return "load";
    case RequestPhase::Preprocess:
        return "preprocess";
    case RequestPhase::Inference:
        return "inference";
    case RequestPhase::Postprocess:
        return "postprocess";
    case RequestPhase::Finalize:
        return "finalize";
    case RequestPhase::Completed:
        return "completed";
    case RequestPhase::Cancelled:
        return "cancelled";
    case RequestPhase::Failed:
        return "failed";
    }
    return "queued";
}

inline const char* metric_kind_str(MetricKind k) {
    switch (k) {
    case MetricKind::Unknown:
        return "unknown";
    case MetricKind::Estimated:
        return "estimated";
    case MetricKind::Measured:
        return "measured";
    }
    return "unknown";
}

inline bool is_terminal_phase(RequestPhase p) {
    return p == RequestPhase::Completed || p == RequestPhase::Cancelled || p == RequestPhase::Failed;
}

struct PhaseDurationsMs {
    double load_ms = 0.0;
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
    double finalize_ms = 0.0;
};

struct DeviceTruth {
    std::string selected_device = "auto";
    std::string executed_device = "cpu";
    bool gpu_compute_witness = false; // MUST be true before labeling accelerated
    bool cpu_fallback = false;
    std::string fallback_reason; // e.g. "device_unavailable", "intentional_policy", ""

    bool is_accelerated() const {
        return gpu_compute_witness && !cpu_fallback && executed_device != "cpu" && !executed_device.empty();
    }
};

struct RequestSnapshot {
    std::string request_id;
    int worker_id = 0;
    RequestPhase phase = RequestPhase::Queued;
    int progress_pct = 0; // 0..100
    bool warm_start = false;
    bool model_resident = false;
    PhaseDurationsMs durations;
    DeviceTruth device;
    int64_t peak_rss_bytes = -1; // -1 if unavailable
    MetricKind memory_metric_kind = MetricKind::Unknown;
    std::string terminal_reason; // cancellation or failure reason when applicable
};

class RequestTelemetryRegistry {
public:
    explicit RequestTelemetryRegistry(size_t max_retained = 64) : max_retained_(std::max<size_t>(1, max_retained)) {}

    bool begin_request(const std::string& request_id, int worker_id, const DeviceTruth& device, bool warm_start,
                       bool model_resident) {
        if (request_id.empty())
            return false;
        std::lock_guard<std::mutex> lk(mu_);
        RequestSnapshot snap;
        snap.request_id = request_id;
        snap.worker_id = worker_id;
        snap.phase = RequestPhase::Queued;
        snap.progress_pct = 0;
        snap.warm_start = warm_start;
        snap.model_resident = model_resident;
        snap.device = device;
        entries_[request_id] = snap;
        order_.push_back(request_id);
        prune_locked();
        return true;
    }

    // Update phase & progress for a non-terminal request.
    // Returns false if unknown or already terminal (late-result isolation).
    bool update_progress(const std::string& request_id, RequestPhase phase, int progress_pct,
                         double phase_duration_ms = -1.0) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(request_id);
        if (it == entries_.end() || is_terminal_phase(it->second.phase))
            return false;
        it->second.phase = phase;
        it->second.progress_pct = std::max(0, std::min(100, progress_pct));
        if (phase_duration_ms >= 0.0)
            record_phase_ms(it->second.durations, phase, phase_duration_ms);
        return true;
    }

    bool update_device_and_memory(const std::string& request_id, const DeviceTruth& device, int64_t peak_rss_bytes,
                                  MetricKind kind) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(request_id);
        if (it == entries_.end() || is_terminal_phase(it->second.phase))
            return false;
        it->second.device = device;
        it->second.peak_rss_bytes = peak_rss_bytes;
        it->second.memory_metric_kind = kind;
        return true;
    }

    // Mark request completed/cancelled/failed. Once terminal, late updates are ignored.
    bool finish_request(const std::string& request_id, RequestPhase terminal_phase, const std::string& reason = "") {
        if (!is_terminal_phase(terminal_phase))
            return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(request_id);
        if (it == entries_.end() || is_terminal_phase(it->second.phase))
            return false;
        it->second.phase = terminal_phase;
        if (terminal_phase == RequestPhase::Completed)
            it->second.progress_pct = 100;
        it->second.terminal_reason = reason;
        prune_locked();
        return true;
    }

    bool get_request(const std::string& request_id, RequestSnapshot& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(request_id);
        if (it == entries_.end())
            return false;
        out = it->second;
        return true;
    }

    size_t active_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& kv : entries_) {
            if (!is_terminal_phase(kv.second.phase))
                ++n;
        }
        return n;
    }

    // Safe idle-release guard: never unload resident models while any request is active.
    bool can_safely_release_idle_resident() const { return active_count() == 0; }

    std::vector<RequestSnapshot> list_snapshots() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<RequestSnapshot> out;
        out.reserve(order_.size());
        for (const auto& id : order_) {
            auto it = entries_.find(id);
            if (it != entries_.end())
                out.push_back(it->second);
        }
        return out;
    }

private:
    static void record_phase_ms(PhaseDurationsMs& d, RequestPhase p, double ms) {
        switch (p) {
        case RequestPhase::Load:
            d.load_ms += ms;
            break;
        case RequestPhase::Preprocess:
            d.preprocess_ms += ms;
            break;
        case RequestPhase::Inference:
            d.inference_ms += ms;
            break;
        case RequestPhase::Postprocess:
            d.postprocess_ms += ms;
            break;
        case RequestPhase::Finalize:
            d.finalize_ms += ms;
            break;
        default:
            break;
        }
    }

    void prune_locked() {
        while (entries_.size() > max_retained_ && !order_.empty()) {
            // Evict oldest terminal entry first; never evict an active request.
            bool evicted = false;
            for (auto it = order_.begin(); it != order_.end(); ++it) {
                auto mit = entries_.find(*it);
                if (mit != entries_.end() && is_terminal_phase(mit->second.phase)) {
                    entries_.erase(mit);
                    order_.erase(it);
                    evicted = true;
                    break;
                }
            }
            if (!evicted)
                break;
        }
    }

    size_t max_retained_ = 64;
    mutable std::mutex mu_;
    std::map<std::string, RequestSnapshot> entries_;
    std::deque<std::string> order_;
};

// Privacy-preserving bounded local performance history (no paths, secrets, text, or audio).
struct PerfHistoryEntry {
    std::string model_hash;
    std::string quant;
    std::string hardware_tag;
    std::string build_tag;
    bool warm_start = false;
    double startup_ms = 0.0;
    double rtf = 0.0;
    int64_t peak_rss_bytes = -1;
    MetricKind kind = MetricKind::Measured;
};

inline bool is_safe_opaque_tag(const std::string& s) {
    if (s.empty() || s.size() > 128)
        return false;
    for (unsigned char c : s) {
        // Reject path separators, whitespace, quotes, or control chars.
        if (c <= 0x20 || c == '/' || c == '\\' || c == ':' || c == '"' || c == '\'')
            return false;
    }
    return true;
}

class PerfHistoryStore {
public:
    explicit PerfHistoryStore(size_t max_entries = 128) : max_entries_(std::max<size_t>(1, max_entries)) {}

    // Rejects entries whose keys look like file paths or unsafe strings.
    bool record(const PerfHistoryEntry& e) {
        if (!is_safe_opaque_tag(e.model_hash) || !is_safe_opaque_tag(e.quant) || !is_safe_opaque_tag(e.hardware_tag) ||
            !is_safe_opaque_tag(e.build_tag)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        entries_.push_back(e);
        while (entries_.size() > max_entries_)
            entries_.pop_front();
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }

    std::vector<PerfHistoryEntry> snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        return std::vector<PerfHistoryEntry>(entries_.begin(), entries_.end());
    }

private:
    size_t max_entries_ = 128;
    mutable std::mutex mu_;
    std::deque<PerfHistoryEntry> entries_;
};

inline std::string json_escape(const std::string& raw) {
    std::string s = raw;
    core_utf8::replace_invalid(s);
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

inline std::string format_f2(double v) {
    if (std::isnan(v) || std::isinf(v))
        return "0.00";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f", v);
    return buf;
}

inline std::string build_request_snapshot_json(const RequestSnapshot& s) {
    std::string out;
    out.reserve(512);
    out += "{";
    out += "\"request_id\": \"" + json_escape(s.request_id) + "\", ";
    out += "\"worker_id\": " + std::to_string(s.worker_id) + ", ";
    out += "\"phase\": \"" + std::string(request_phase_str(s.phase)) + "\", ";
    out += "\"progress\": " + std::to_string(s.progress_pct) + ", ";
    out += "\"warm_start\": " + std::string(s.warm_start ? "true" : "false") + ", ";
    out += "\"model_resident\": " + std::string(s.model_resident ? "true" : "false") + ", ";
    out += "\"durations_ms\": {\"load\": " + format_f2(s.durations.load_ms) +
           ", \"preprocess\": " + format_f2(s.durations.preprocess_ms) +
           ", \"inference\": " + format_f2(s.durations.inference_ms) +
           ", \"postprocess\": " + format_f2(s.durations.postprocess_ms) +
           ", \"finalize\": " + format_f2(s.durations.finalize_ms) + "}, ";
    out += "\"device\": {\"selected\": \"" + json_escape(s.device.selected_device) + "\", \"executed\": \"" +
           json_escape(s.device.executed_device) +
           "\", \"gpu_compute_witness\": " + (s.device.gpu_compute_witness ? "true" : "false") +
           ", \"accelerated\": " + (s.device.is_accelerated() ? "true" : "false") +
           ", \"cpu_fallback\": " + (s.device.cpu_fallback ? "true" : "false") + ", \"fallback_reason\": \"" +
           json_escape(s.device.fallback_reason) + "\"}, ";
    out += "\"peak_rss_bytes\": " + std::to_string(s.peak_rss_bytes) + ", ";
    out += "\"memory_metric_kind\": \"" + std::string(metric_kind_str(s.memory_metric_kind)) + "\", ";
    out += "\"terminal_reason\": \"" + json_escape(s.terminal_reason) + "\"";
    out += "}";
    return out;
}

inline std::string build_telemetry_json(const RequestTelemetryRegistry& reg,
                                        const PerfHistoryStore* history = nullptr) {
    const auto snaps = reg.list_snapshots();
    std::string out;
    out.reserve(512 + snaps.size() * 256);
    out += "{\n";
    out += "  \"schema_version\": \"" + std::string(kTelemetrySchemaVersion) + "\",\n";
    out += "  \"active_requests\": " + std::to_string(reg.active_count()) + ",\n";
    out +=
        "  \"can_release_idle_resident\": " + std::string(reg.can_safely_release_idle_resident() ? "true" : "false") +
        ",\n";
    out += "  \"requests\": [\n";
    for (size_t i = 0; i < snaps.size(); ++i) {
        out += "    " + build_request_snapshot_json(snaps[i]);
        if (i + 1 < snaps.size())
            out += ",";
        out += "\n";
    }
    out += "  ]";
    if (history != nullptr) {
        const auto h = history->snapshot();
        out += ",\n  \"history_count\": " + std::to_string(h.size());
    }
    out += "\n}\n";
    return out;
}

} // namespace core_telemetry
