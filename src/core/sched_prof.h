#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

// Opt-in wall-clock profiler for ggml scheduler graphs. The eval callback asks
// the scheduler to materialise every node, so timings include per-node dispatch
// overhead and are intended for finding relative hotspots, not benchmarking.
//
// CRISPASR_SCHED_PROFILE=1 enables every call site wired through compute(). A
// runtime may also pass its old environment variable as legacy_env.
//
// CRISPASR_SCHED_PROFILE=sections only stops at nodes the runtime named with the
// "prof:" prefix (see section()), so everything between two such nodes runs as one
// batch. On a GPU backend the per-node mode measures mostly the forced sync after
// every node (Metal: ~1-3 ms per node, so views and reshapes look expensive);
// sections give real per-block GPU time plus one sync per section.
//
// CRISPASR_SCHED_PROFILE=shapes times every node like 1 and lists each operation by the
// shapes of its inputs, to see which of the many ADD or MUL nodes cost the time.
namespace core_sched_prof {

inline bool env_enabled(const char* name) {
    if (!name || !*name)
        return false;
    const char* value = std::getenv(name);
    return value && *value && *value != '0';
}

inline bool enabled(const char* legacy_env = nullptr) {
    return env_enabled("CRISPASR_SCHED_PROFILE") || env_enabled(legacy_env);
}

inline bool sections_mode() {
    const char* value = std::getenv("CRISPASR_SCHED_PROFILE");
    return value && std::string(value) == "sections";
}

inline bool shapes_mode() {
    const char* value = std::getenv("CRISPASR_SCHED_PROFILE");
    return value && std::string(value) == "shapes";
}

// Name a block's output as a section boundary (only while the sections profile is on,
// so normal runs are untouched). Graph outputs are always boundaries too, so the tail
// after the last named block is timed under the output's name. Returns t for chaining.
inline ggml_tensor* section(ggml_tensor* t, const char* name) {
    static const bool on = sections_mode();
    if (on && t)
        ggml_format_name(t, "prof:%s", name);
    return t;
}

inline bool is_section(const ggml_tensor* t) {
    return std::strncmp(t->name, "prof:", 5) == 0 || (t->flags & GGML_TENSOR_FLAG_OUTPUT);
}

struct State {
    std::map<std::string, std::pair<double, int64_t>> aggregate;
    std::chrono::steady_clock::time_point last;
    const char* label = "sched";
    bool sections = false;

    void dump() const {
        std::vector<std::pair<std::string, std::pair<double, int64_t>>> rows(aggregate.begin(), aggregate.end());
        std::sort(rows.begin(), rows.end(),
                  [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        double total = 0.0;
        for (const auto& row : rows)
            total += row.second.first;
        std::fprintf(stderr, "  sched_profile[%s]: %-58s %9s %6s %6s\n", label, "op", "ms", "%", "n");
        for (const auto& row : rows) {
            const double share = total > 0.0 ? 100.0 * row.second.first / total : 0.0;
            std::fprintf(stderr, "  sched_profile[%s]: %-58s %9.2f %5.1f%% %6lld\n", label, row.first.c_str(),
                         row.second.first, share, (long long)row.second.second);
        }
        std::fprintf(stderr, "  sched_profile[%s]: total %.2f ms\n", label, total);
    }
};

inline bool callback(ggml_tensor* tensor, bool ask, void* user_data) {
    auto* state = static_cast<State*>(user_data);
    if (ask)
        return !state->sections || is_section(tensor);

    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - state->last).count();
    state->last = now;

    char key[256];
    if (state->sections) {
        std::snprintf(key, sizeof(key), "%s",
                      std::strncmp(tensor->name, "prof:", 5) == 0 ? tensor->name + 5 : tensor->name);
    } else if (tensor->op == GGML_OP_MUL_MAT && tensor->src[0] && tensor->src[1]) {
        std::snprintf(
            key, sizeof(key), "MUL_MAT %s [%lldx%lldx%lld] @ [%lldx%lldx%lld]", ggml_type_name(tensor->src[0]->type),
            (long long)tensor->src[0]->ne[0], (long long)tensor->src[0]->ne[1], (long long)tensor->src[0]->ne[2],
            (long long)tensor->src[1]->ne[0], (long long)tensor->src[1]->ne[1], (long long)tensor->src[1]->ne[2]);
    } else if ((tensor->op == GGML_OP_CPY || tensor->op == GGML_OP_CONT || tensor->op == GGML_OP_DUP) &&
               tensor->src[0]) {
        std::snprintf(key, sizeof(key), "%s %s->%s [%lldx%lldx%lld]", ggml_op_name(tensor->op),
                      ggml_type_name(tensor->src[0]->type), ggml_type_name(tensor->type), (long long)tensor->ne[0],
                      (long long)tensor->ne[1], (long long)tensor->ne[2]);
    } else {
        const bool unary = tensor->op == GGML_OP_UNARY;
        int len = std::snprintf(key, sizeof(key), "%s",
                                unary && shapes_mode() ? ggml_unary_op_name(ggml_get_unary_op(tensor))
                                                       : ggml_op_name(tensor->op));
        for (int i = 0; i < 2 && shapes_mode() && tensor->src[i]; ++i) {
            const int64_t* ne = tensor->src[i]->ne;
            len += std::snprintf(key + len, sizeof(key) - len, "%s[%lldx%lldx%lldx%lld]", i ? " , " : " ",
                                 (long long)ne[0], (long long)ne[1], (long long)ne[2], (long long)ne[3]);
        }
    }
    auto& row = state->aggregate[key];
    row.first += ms;
    row.second++;
    return true;
}

inline ggml_status compute(ggml_backend_sched_t sched, ggml_cgraph* graph, const char* label,
                           const char* legacy_env = nullptr) {
    if (!enabled(legacy_env))
        return ggml_backend_sched_graph_compute(sched, graph);

    State state;
    state.label = label && *label ? label : "sched";
    state.sections = sections_mode();
    state.last = std::chrono::steady_clock::now();
    ggml_backend_sched_set_eval_callback(sched, callback, &state);
    const ggml_status status = ggml_backend_sched_graph_compute(sched, graph);
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    state.dump();
    return status;
}

} // namespace core_sched_prof
