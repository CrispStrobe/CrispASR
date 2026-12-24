// Test-only shared-library anchor for the resident Python benchmark. Linking
// this reference pulls the single cohere_v2 translation unit (and all its
// C entry points) from the backend archive without building unrelated models.
#include "../src/cohere_v2.h"
#include "../src/core/gpu_backend_pref.h"

extern "C" cohere_v2_context_params cohere_v2_spec_probe_defaults() {
    return cohere_v2_context_default_params();
}

extern "C" void crispasr_set_gpu_backend(const char* name) {
    crispasr_set_gpu_backend_pref(name);
}
