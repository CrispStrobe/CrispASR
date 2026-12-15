// core/backend_status.h — notice a GPU failure that was reported as success (#683).
//
// On Metal, ggml_backend_sched_graph_compute only commits the command buffers
// and returns GGML_STATUS_SUCCESS. A failure, such as the GPU running out of
// memory, surfaces later in ggml_metal_synchronize, which runs inside
// ggml_backend_tensor_get and returns nothing. The values read are then not
// the results (voxtral_tts returned 160 s of zeros as a successful synthesis),
// and the backend refuses every later compute until it is recreated.
//
// ggml exposes no query for that state, but a backend in it refuses any graph,
// even an empty one, before looking at the nodes. Call
// core_backend::sched_results_valid after reading a graph's outputs: false means
// what was read is not the result, and the caller must report an error.
//
// Only Metal backends are probed. CPU work finishes inside the compute call,
// CUDA aborts on errors, and other backends do not all accept an empty graph.

#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <cstring>

namespace core_backend {

inline bool is_metal(ggml_backend_t backend) {
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    const char* name = reg ? ggml_backend_reg_name(reg) : nullptr;
    return name && std::strcmp(name, "MTL") == 0;
}

// True when every Metal backend of `sched` is still able to compute, so that
// the outputs just read from it are real. Synchronizes first, so it can also
// be called before reading.
inline bool sched_results_valid(ggml_backend_sched_t sched) {
    if (!sched)
        return false;
    ggml_backend_sched_synchronize(sched);
    ggml_context* ctx = nullptr;
    ggml_cgraph* empty = nullptr;
    bool ok = true;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); i++) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
        if (!is_metal(backend))
            continue;
        if (!empty) {
            ggml_init_params params = {ggml_graph_overhead(), nullptr, /*no_alloc*/ true};
            ctx = ggml_init(params);
            if (!ctx)
                return false;
            empty = ggml_new_graph(ctx);
        }
        if (ggml_backend_graph_compute(backend, empty) != GGML_STATUS_SUCCESS)
            ok = false;
    }
    if (ctx)
        ggml_free(ctx);
    return ok;
}

} // namespace core_backend
