// Validation-only Linux interposer, linked with --no-as-needed -ltinyasr and
// an $ORIGIN rpath. Pass it as CRISPASR_TINYASR_LIBRARY to the surface check.
// Preserve the original provider clock and defer writes until session_free.
#include "tinyasr.h"
#include "json.hpp"

#include <chrono>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <unistd.h>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Call {
    size_t samples;
    Clock::time_point begin;
    Clock::time_point end;
    const char* kind;
    Json context;
    std::string events;
    bool has_events;
};

struct Trace {
    Json config;
    Clock::time_point opened;
    std::vector<float> pcm;
    std::vector<Call> calls;
    unsigned id;
};

std::mutex registry_mutex;
std::unordered_map<const tinyasr_models*, uint32_t> model_threads;
std::unordered_map<tinyasr_session*, Trace> traces;
unsigned next_id = 0;

#define PROVIDER(name) \
    static const auto real = reinterpret_cast<decltype(&name)>(dlsym(RTLD_NEXT, #name)); \
    if (!real) std::abort()

Json nullable(const char* value) {
    return value ? Json(value) : Json();
}

void save(const Trace& trace) {
    const char* directory = std::getenv("CRISPASR_TINYASR_TRACE_DIR");
    const char* surface = std::getenv("CRISPASR_TINYASR_TRACE_SURFACE");
    if (!directory || !surface)
        std::abort();
    const auto base = std::filesystem::path(directory) /
        (std::string(surface) + "-" + std::to_string(getpid()) + "-" + std::to_string(trace.id));
    Json calls = Json::array();
    size_t offset = 0;
    for (const auto& call : trace.calls) {
        const auto us = [&](Clock::time_point t) {
            return std::chrono::duration_cast<std::chrono::microseconds>(t - trace.opened).count();
        };
        calls.push_back({{"kind", call.kind}, {"offset", offset}, {"samples", call.samples},
                         {"begin_us", us(call.begin)}, {"end_us", us(call.end)},
                         {"raw_events", call.has_events ? Json(call.events) : Json()},
                         {"context", call.context}});
        offset += call.samples;
    }
    auto config = trace.config;
    config["surface"] = surface;
    config["sample_format"] = "native-f32";
    std::ofstream pcm(base.string() + ".f32", std::ios::binary);
    if (!trace.pcm.empty())
        pcm.write(reinterpret_cast<const char*>(trace.pcm.data()), trace.pcm.size() * sizeof(float));
    pcm.close();
    std::ofstream log(base.string() + ".json");
    log << Json{{"config", config}, {"calls", calls}}.dump(2) << '\n';
    log.close();
    if (!pcm || !log)
        std::abort();
}
} // namespace

void tinyasr_set_threads(tinyasr_models* model, uint32_t threads) {
    PROVIDER(tinyasr_set_threads);
    real(model, threads);
    std::lock_guard lock(registry_mutex);
    model_threads[model] = threads;
}

void tinyasr_free(tinyasr_models* model) {
    PROVIDER(tinyasr_free);
    {
        std::lock_guard lock(registry_mutex);
        model_threads.erase(model);
    }
    real(model);
}

tinyasr_session* tinyasr_session_new(const tinyasr_models* model, const char* lang, double (*clock)(),
                                    uint32_t beam, int low_cpu, char* error, size_t error_len) {
    PROVIDER(tinyasr_session_new);
    const auto opened = Clock::now();
    auto* session = real(model, lang, clock, beam, low_cpu, error, error_len);
    if (session) {
        std::lock_guard lock(registry_mutex);
        const auto threads = model_threads.find(model);
        auto& trace = traces[session];
        trace.config = {{"lang", nullable(lang)}, {"clock", clock ? "caller" : "default"},
                        {"beam", beam}, {"low_cpu", low_cpu},
                        {"threads", threads == model_threads.end() ? Json() : Json(threads->second)}};
        trace.opened = opened;
        trace.id = ++next_id;
        trace.pcm.reserve(30 * 16000);
        trace.calls.reserve(302);
    }
    return session;
}

void tinyasr_session_set_context(tinyasr_session* session, const char* title, const char* description,
                                const char* caption, float score) {
    PROVIDER(tinyasr_session_set_context);
    const auto begin = Clock::now();
    real(session, title, description, caption, score);
    const auto end = Clock::now();
    std::lock_guard lock(registry_mutex);
    traces.at(session).calls.push_back({0, begin, end, "context",
                                       {{"title", nullable(title)}, {"description", nullable(description)},
                                        {"caption", nullable(caption)}, {"score", score}}, {}, false});
}

const char* tinyasr_session_push(tinyasr_session* session, const float* pcm, size_t samples) {
    PROVIDER(tinyasr_session_push);
    const auto begin = Clock::now();
    const char* events = real(session, pcm, samples);
    const auto end = Clock::now();
    std::lock_guard lock(registry_mutex);
    auto& trace = traces.at(session);
    if (samples)
        trace.pcm.insert(trace.pcm.end(), pcm, pcm + samples);
    trace.calls.push_back({samples, begin, end, "push", {}, events ? events : "", events != nullptr});
    return events;
}

const char* tinyasr_session_finish(tinyasr_session* session) {
    PROVIDER(tinyasr_session_finish);
    const auto begin = Clock::now();
    const char* events = real(session);
    const auto end = Clock::now();
    std::lock_guard lock(registry_mutex);
    traces.at(session).calls.push_back({0, begin, end, "finish", {}, events ? events : "", events != nullptr});
    return events;
}

void tinyasr_session_free(tinyasr_session* session) {
    PROVIDER(tinyasr_session_free);
    real(session);
    std::unique_lock lock(registry_mutex);
    auto trace = traces.extract(session);
    lock.unlock();
    save(trace.mapped());
}
