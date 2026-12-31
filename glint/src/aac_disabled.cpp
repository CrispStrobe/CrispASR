// glint - the AAC C ABI of a library built without AAC (GLINT_AAC=OFF).
// MIT License - Clean-room implementation
//
// The symbols stay, so one set of bindings loads either build: creating an
// encoder or decoder returns NULL, everything else reports failure. Empty
// unless GLINT_NO_AAC is defined, for builds that compile every src/*.cpp.
#ifdef GLINT_NO_AAC

#include "glint/glint.h"

extern "C" {

int glint_version(void) { return GLINT_VERSION_CODE; }
int glint_has_aac(void) { return 0; }

glint_aac_t glint_aac_create(const struct glint_aac_config*) { return nullptr; }
int glint_aac_samples_per_frame(glint_aac_t) { return 0; }
const uint8_t* glint_aac_encode(glint_aac_t, const int16_t**, int* out_size) {
    if (out_size) *out_size = 0;
    return nullptr;
}
const uint8_t* glint_aac_encode_float(glint_aac_t, const float**, int* out_size) {
    if (out_size) *out_size = 0;
    return nullptr;
}
const uint8_t* glint_aac_flush(glint_aac_t, int* out_size) {
    if (out_size) *out_size = 0;
    return nullptr;
}
void glint_aac_destroy(glint_aac_t) {}

int glint_aac_frame_info(const uint8_t*, int, glint_dec_frame_info*) { return -1; }
glint_aac_dec_t glint_aac_dec_create(void) { return nullptr; }
int glint_aac_decode(glint_aac_dec_t, const uint8_t*, int, float*,
                     glint_dec_frame_info*) {
    return -1;
}
void glint_aac_dec_destroy(glint_aac_dec_t) {}

}  // extern "C"

#endif  // GLINT_NO_AAC
