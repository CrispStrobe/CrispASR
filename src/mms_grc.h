#pragma once

#ifdef __cplusplus
extern "C" {
#endif

enum { MMS_GRC_SAMPLE_RATE = 24000 };
struct mms_grc_context;

struct mms_grc_context* mms_grc_init_from_file(const char* path);
void mms_grc_free(struct mms_grc_context* ctx);

// Returns malloc-owned mono PCM, or NULL for invalid input or synthesis failure.
float* mms_grc_synthesize(const struct mms_grc_context* ctx, const char* text, int* out_n_samples);

#ifdef __cplusplus
}
#endif
