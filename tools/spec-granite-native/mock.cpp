// SPDX-License-Identifier: MIT
// ABI fixture only; not a model or runtime.
#include <transcribe.h>

#include <cstdlib>
#include <string>

struct transcribe_model {};
struct transcribe_session {
    std::string text;
};

extern "C" {
void transcribe_model_load_params_init(transcribe_model_load_params *p) {
    *p = {};
    p->struct_size = sizeof(*p);
}
void transcribe_session_params_init(transcribe_session_params *p) {
    *p = {};
    p->struct_size = sizeof(*p);
}
void transcribe_run_params_init(transcribe_run_params *p) {
    *p = {};
    p->struct_size = sizeof(*p);
}
transcribe_status transcribe_model_load_file(const char *path, const transcribe_model_load_params *p,
                                             transcribe_model **out) {
    if (std::string(path) == "fail" || p->backend != TRANSCRIBE_BACKEND_CPU || p->struct_size != sizeof(*p)) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    *out = new transcribe_model;
    return TRANSCRIBE_OK;
}
void transcribe_model_free(transcribe_model *p) {
    delete p;
}
const char *transcribe_model_arch_string(const transcribe_model *) {
    return std::getenv("MOCK_WRONG_ARCH") ? "wrong" : "granite_speech5_ctc";
}
const char *transcribe_model_backend(const transcribe_model *) {
    return std::getenv("MOCK_WRONG_BACKEND") ? "cuda" : "cpu";
}
transcribe_status transcribe_session_init(transcribe_model *, const transcribe_session_params *p,
                                          transcribe_session **out) {
    if (p->struct_size != sizeof(*p) || p->n_threads != 2) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    *out = new transcribe_session;
    return TRANSCRIBE_OK;
}
void transcribe_session_free(transcribe_session *p) {
    delete p;
}
transcribe_status transcribe_run(transcribe_session *p, const float *pcm, int n,
                                 const transcribe_run_params *params) {
    if (n != 2 || params->struct_size != sizeof(*params) || std::getenv("MOCK_INFER_FAIL")) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    p->text = pcm[0] > 0 ? "Hello!" : "Grüße\tWelt.";
    return TRANSCRIBE_OK;
}
const char *transcribe_full_text(const transcribe_session *p) {
    return p->text.c_str();
}
}
